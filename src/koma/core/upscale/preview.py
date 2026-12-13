"""固定样本、不可变比较结果与无覆盖的实际 PNG 导出。"""

import copy
import hashlib
import os
import random
import shutil
import tempfile
import threading
import uuid
import weakref
from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import dataclass, field, replace
from pathlib import Path

from natsort import natsorted

from koma.config import GlobalConfig, is_upscale_device
from koma.core.file_safety import (
    available_directory,
    move_no_replace,
    probe_directory_publication,
    publish_directory_no_replace,
)
from koma.core.operation_models import UpscaleOptions, validate_options
from koma.core.results import Status
from koma.core.task import Issue, OperationResult, TaskCancelled, TaskControl, TaskEvent
from koma.core.upscale.catalog import catalog
from koma.core.upscale.cli import CliBackend
from koma.core.upscale.engine import (
    PageRequest,
    UpscaleEngine,
    decode_page,
    group_page_requests,
)
from koma.core.upscale.models import ModelStore, _ensure_plain_path
from koma.core.upscale.png import open_result_png
from koma.core.upscale.source import SourceInventory, SourcePage, SourceStamp, stamp


class _Files:
    """只引用本次独占目录；最后一位使用者释放才清理。"""

    def __init__(self, path: Path, store: ModelStore):
        self.path = path
        self._lock = threading.RLock()
        self._count = 1
        self._lease = store.retain_cache(path)
        self._lease.__enter__()

    def retain(self):
        with self._lock:
            if self._count == 0:
                raise RuntimeError("预览快照已经释放")
            self._count += 1
        return self

    def close(self):
        with self._lock:
            self._count -= 1
            if self._count:
                return
            try:
                _ensure_plain_path(self.path, directory=True)
                if self.path.exists():
                    shutil.rmtree(self.path)
                try:
                    self.path.parent.rmdir()
                except OSError:
                    pass
            finally:
                self._lease.__exit__(None, None, None)


@dataclass(frozen=True)
class PreviewGroup:
    id: str
    label: str
    pages: tuple[SourcePage, ...]


@dataclass(frozen=True)
class PreviewParameters:
    bw_model: str
    color_model: str
    scale: int
    device: str
    revisions: tuple[tuple[str, str], ...] = ()
    preprocessing: str = "rgb8-exif-v1"
    color_network: str = "fdat_m"
    bw_denoise_level: int = -1
    color_denoise_level: int = -1

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(repr(self).encode()).hexdigest()


@dataclass(frozen=True)
class PreviewRequest:
    session_id: str
    generation: int
    sample_set_id: str
    pages: tuple[SourcePage, ...]
    parameters: PreviewParameters


@dataclass(frozen=True)
class PreviewPage:
    page_id: str
    key: str
    label: str
    original_path: Path
    detected_type: str
    effective_type: str
    model_id: str
    revision: str
    weight_id: str
    input_size: tuple[int, int]
    output_size: tuple[int, int]
    duration_ms: int
    result_path: Path | None
    status: Status
    error: str = ""
    network: str = ""

    @property
    def exportable(self) -> bool:
        return self.status == Status.SUCCEEDED and self.result_path is not None

    @property
    def export_name(self) -> str:
        scale = self.output_size[0] // self.input_size[0]
        network = f"__{self.network}" if self.network else ""
        return f"{Path(self.label).stem}__{self.model_id}__{self.revision}{network}__{scale}x.png"


@dataclass(frozen=True)
class PreviewSnapshot:
    snapshot_id: str
    sample_set_id: str
    pages: tuple[PreviewPage, ...]
    parameters: PreviewParameters
    forbidden_roots: tuple[Path, ...]
    _files: tuple[_Files, ...] = field(repr=False, compare=False)
    _closed: list[bool] = field(
        default_factory=lambda: [False], repr=False, compare=False
    )
    complete: bool = True

    def retain(self) -> "PreviewSnapshot":
        if self._closed[0]:
            raise RuntimeError("预览快照已经释放")
        return replace(
            self, _files=tuple(item.retain() for item in self._files), _closed=[False]
        )

    def close(self) -> None:
        if not self._closed[0]:
            self._closed[0] = True
            for item in reversed(self._files):
                item.close()

    @property
    def successful(self) -> tuple[PreviewPage, ...]:
        return tuple(page for page in self.pages if page.exportable)


class PreviewSession:
    """后台枚举与串行生成；切参数不抽样，固定窗口不持有模型。"""

    def __init__(
        self,
        config: GlobalConfig,
        model_store: ModelStore | None = None,
        engine: UpscaleEngine | None = None,
        *,
        seed: int | None = None,
    ):
        self.config = copy.deepcopy(config)
        self.store = model_store or ModelStore(config.config_dir)
        self.engine = engine or UpscaleEngine(
            self.store.root,
            cli_backend=CliBackend(config.config_dir),
        )
        self.session_id = uuid.uuid4().hex
        self.root = self.store.cache_root / "previews" / self.session_id
        self.seed = seed if seed is not None else random.SystemRandom().getrandbits(64)
        self._random = random.Random(self.seed)
        self.generation = 0
        self.groups: tuple[PreviewGroup, ...] = ()
        self.group_id = ""
        self.samples: tuple[SourcePage, ...] = ()
        self.sample_set_id = ""
        self.current: PreviewSnapshot | None = None
        self.inventory: SourceInventory | None = None
        self._inventory_files: _Files | None = None
        self._sample_files: _Files | None = None
        self._originals: tuple[PreviewPage, ...] = ()
        self._original_stamps: dict[str, SourceStamp] = {}
        self.publication_roots: tuple[Path, ...] = ()
        self._closed = False

    def load(
        self,
        source: Path,
        options: UpscaleOptions,
        *,
        control: TaskControl,
        emit: Callable,
    ) -> OperationResult:
        validate_options(options)
        if self.inventory is not None:
            raise RuntimeError("切输入必须建立新的预览会话")
        self.store._ensure_layout()
        _ensure_plain_path(self.root, directory=True)
        workspace = self.root / "inventory"
        workspace.mkdir(parents=True)
        self._inventory_files = _Files(workspace, self.store)
        try:
            self.inventory = SourceInventory(
                self.config,
                source,
                workspace,
                include_archives=options.include_archives,
                preserve_whitelist=options.preserve_whitelist,
                control=control,
            )
            grouped: dict[str, list[SourcePage]] = {}
            for page in self.inventory.pages:
                key = (
                    str(page.source)
                    if page.member is not None
                    else str(page.relative.parent)
                )
                grouped.setdefault(key, []).append(page)
            self.groups = tuple(
                PreviewGroup(
                    key,
                    key if key != "." else "输入目录",
                    tuple(natsorted(pages, key=lambda p: p.relative.as_posix())),
                )
                for key, pages in natsorted(grouped.items(), key=lambda item: item[0])
            )
            if self.groups:
                self.select_group(self._random.choice(self.groups).id)
                self._capture(control)
            emit(
                TaskEvent(
                    control.task_id,
                    None,
                    "upscale_sources",
                    "预览样本已固定；尚未推理",
                    payload={"session_id": self.session_id},
                )
            )
            return OperationResult(
                "succeeded",
                stats={"groups": len(self.groups), "pages": len(self.inventory.pages)},
            )
        except Exception:
            self.close()
            raise

    def _invalidate(self) -> None:
        self.generation += 1
        if self.current is not None:
            self.current.close()
            self.current = None

    def select_group(self, group_id: str) -> None:
        group = next(group for group in self.groups if group.id == group_id)
        self.group_id = group.id
        # 末页常为广告；只有排除后不足封面加三页时才纳入候选。
        body = group.pages[1:-1] if len(group.pages) > 4 else group.pages[1:]
        self.samples = (
            group.pages[0],
            *self._random.sample(body, min(3, len(body))),
        )
        self._new_samples()

    def resample(self) -> None:
        self.select_group(self.group_id)

    def replace_page(self, page_id: str, replacement_id: str) -> None:
        group = next(group for group in self.groups if group.id == self.group_id)
        replacement = next(
            page for page in group.pages if page.page_id == replacement_id
        )
        if any(page.page_id == replacement_id for page in self.samples):
            raise ValueError("样本不可重复")
        if not any(page.page_id == page_id for page in self.samples):
            raise ValueError("未知样本")
        self.samples = tuple(
            replacement if page.page_id == page_id else page for page in self.samples
        )
        self._new_samples()

    def _new_samples(self) -> None:
        self._invalidate()
        self._release_originals()
        self.sample_set_id = uuid.uuid4().hex

    def _release_originals(self) -> None:
        if self._sample_files:
            self._sample_files.close()
            self._sample_files = None
        self._originals = ()
        self._original_stamps.clear()

    def request(self, options: UpscaleOptions, *, device: str) -> PreviewRequest:
        validate_options(options)
        if not is_upscale_device(device):
            raise ValueError("device: 运行设备参数无效")
        if not self.samples or self._closed:
            raise ValueError("没有可用样本或预览已关闭")
        self.generation += 1
        return PreviewRequest(
            self.session_id,
            self.generation,
            self.sample_set_id,
            tuple(self.samples),
            PreviewParameters(
                options.bw_model,
                options.color_model,
                options.scale,
                device,
                revisions=tuple(
                    (model_id, catalog()[model_id].revision)
                    for model_id in dict.fromkeys(
                        (options.bw_model, options.color_model)
                    )
                    if model_id != "none"
                ),
                color_network=options.color_network,
                bw_denoise_level=options.bw_denoise_level,
                color_denoise_level=options.color_denoise_level,
            ),
        )

    def _capture(self, control: TaskControl) -> None:
        """在后台固定整组原图，排队窗口和各轮推理只读同一份样本。"""
        if self.inventory is None:
            raise RuntimeError("尚未枚举来源")
        rows = []
        for page in self.samples:
            control.checkpoint()
            page_id = page.page_id
            if page.member is not None:
                original = page.path
                self._original_stamps[page_id] = self.inventory.extracted_stamp(
                    original
                )
            else:
                if self._sample_files is None:
                    path = self.root / f"samples-{self.sample_set_id}"
                    path.mkdir()
                    self._sample_files = _Files(path, self.store)
                before = stamp(page.source)
                if before != page.snapshot:
                    raise RuntimeError(f"来源已改变：{page.source}")
                original = self._sample_files.path / f"{page_id}{page.path.suffix}"
                _copy(page.path, original, control)
                if stamp(page.source) != before:
                    raise RuntimeError(f"建立预览快照时来源已改变：{page.source}")
                self._original_stamps[page_id] = stamp(original)
            rows.append(
                PreviewPage(
                    page_id,
                    page.key,
                    page.relative.as_posix(),
                    original,
                    "",
                    "",
                    "",
                    "",
                    "",
                    (0, 0),
                    (0, 0),
                    0,
                    None,
                    Status.PENDING,
                )
            )
        self._originals = tuple(rows)

    def _pending_snapshot(
        self, request: PreviewRequest, generation_files: _Files | None = None
    ) -> PreviewSnapshot:
        if (
            self.inventory is None
            or request.sample_set_id != self.sample_set_id
            or not self._originals
        ):
            raise ValueError("当前预览样本尚未就绪")
        files = (self._inventory_files, self._sample_files, generation_files)
        return PreviewSnapshot(
            uuid.uuid4().hex,
            request.sample_set_id,
            self._originals,
            request.parameters,
            (
                self.inventory.source,
                self.store.root,
                self.store.cache_root,
                *self.publication_roots,
            ),
            tuple(owner for owner in files if owner is not None),
            complete=False,
        )

    def pin_originals(self, request: PreviewRequest) -> PreviewSnapshot:
        """只持有原图和本次请求的参数，调用方负责释放。"""
        return self._pending_snapshot(request).retain()

    def generate(
        self, request: PreviewRequest, *, control: TaskControl, emit: Callable
    ) -> OperationResult:
        if (
            request.session_id != self.session_id
            or request.sample_set_id != self.sample_set_id
            or self._closed
        ):
            return OperationResult("cancelled")
        generation_files = None
        inventory = self.inventory
        release_registered = False
        if inventory is None:
            return OperationResult("failed", (Issue(None, "尚未枚举来源"),))
        try:
            inventory.verify()
            if not self._originals:
                # 重新抽样后首次生成才固定原图，取消时清理未完成的副本。
                with ExitStack() as rollback:
                    rollback.callback(self._release_originals)
                    self._capture(control)
                    rollback.pop_all()
            folder = self.root / f"generation-{request.generation}-{uuid.uuid4().hex}"
            folder.mkdir()
            generation_files = _Files(folder, self.store)
            params = request.parameters
            snapshot = self._pending_snapshot(request, generation_files)
            rows = list(snapshot.pages)

            def notify_page(message: str, kind: str, completed: int, **payload) -> None:
                update = replace(snapshot, pages=tuple(rows)).retain()
                event = TaskEvent(
                    control.task_id,
                    None,
                    kind,
                    message,
                    completed,
                    len(rows),
                    {
                        **payload,
                        "session_id": self.session_id,
                        "generation": request.generation,
                        "snapshot": update,
                    },
                )
                # Qt 可能在任务结束后才消费排队事件，事件本身持有文件引用。
                weakref.finalize(event, update.close)
                emit(event)

            notify_page("样本已就绪，正在生成模型结果", "upscale_preview_started", 0)
            issues = []
            leased: set[str] = set()
            prepared: set[tuple[str, str]] = set()
            with ExitStack() as leases, ExitStack() as runtime:
                runtime.callback(self.engine.release)
                release_registered = True
                requests = {}
                # 先固定全部来源和路由，解码后立即释放像素。
                for index in range(len(request.pages)):
                    control.checkpoint()
                    original = rows[index].original_path
                    decoded = decode_page(original)
                    info = decoded.info
                    del decoded
                    detected = effective = "bw" if info.grayscale else "color"
                    model_id = (
                        params.bw_model if effective == "bw" else params.color_model
                    )
                    model = catalog().get(model_id)
                    network = (
                        params.color_network or model.default_network(params.scale)
                        if effective == "color" and model is not None and model.networks
                        else ""
                    )
                    rows[index] = replace(
                        rows[index],
                        detected_type=detected,
                        effective_type=effective,
                        model_id=model_id,
                        input_size=info.input_size,
                        output_size=info.input_size,
                        network=network,
                    )
                    if info.reason or model is None:
                        rows[index] = replace(
                            rows[index],
                            status=Status.WARNING if info.reason else Status.COPIED,
                            error=info.reason,
                        )
                        continue
                    height = info.input_size[1]
                    level = (
                        params.bw_denoise_level
                        if effective == "bw"
                        else params.color_denoise_level
                    )
                    weight = model.weight(params.scale, height, network, level)
                    if model_id not in leased:
                        leases.enter_context(
                            self.store.lease(
                                (model_id,), include_cli=params.device != "cpu"
                            )
                        )
                        leased.add(model_id)
                    if (model_id, weight.id) not in prepared:
                        self.store.verify_files(model_id, (weight.id,))
                        self.engine.prepare(
                            model_id,
                            scale=params.scale,
                            device=params.device,
                            height=height,
                            network=network,
                            denoise_level=weight.denoise_level,
                        )
                        prepared.add((model_id, weight.id))
                    requests[index] = (model_id, network, info, weight.denoise_level)
                indexed_requests = {}
                for index, (model_id, network, info, level) in requests.items():
                    temporary = folder / f".koma-upscale-page-{index}"
                    temporary.mkdir()
                    indexed_requests[index] = PageRequest(
                        rows[index].original_path,
                        temporary / f"{rows[index].page_id}.png",
                        model_id,
                        params.scale,
                        network,
                        info,
                        source_stamp=self._original_stamps[rows[index].page_id],
                        denoise_level=level,
                    )
                indices_by_target = {
                    page_request.target_png: index
                    for index, page_request in indexed_requests.items()
                }
                completed = 0

                def finish_page(index: int) -> None:
                    nonlocal completed
                    row = rows[index]
                    if row.error:
                        issues.append(Issue(row.key, row.error))
                    completed += 1
                    emit(
                        TaskEvent(
                            control.task_id,
                            None,
                            "progress",
                            f"正在处理第 {completed}/{len(rows)} 页：{row.label}",
                            completed,
                            len(rows),
                        )
                    )
                    notify_page(
                        f"第 {completed}/{len(rows)} 页 · {row.label}：{row.status.value}",
                        "upscale_preview",
                        completed,
                        **{
                            name: getattr(row, name)
                            for name in row.__dataclass_fields__
                        },
                    )

                for batch in group_page_requests(tuple(indexed_requests.values())):
                    with ExitStack() as batch_stack:
                        results = batch_stack.enter_context(
                            closing(
                                self.engine.process_batch(
                                    batch, device=params.device, control=control
                                )
                            )
                        )
                        for page_request in batch:
                            control.checkpoint()
                            index = indices_by_target[page_request.target_png]
                            result = next(results)
                            control.checkpoint()
                            destination = None
                            if result.status == Status.SUCCEEDED:
                                staged = page_request.target_png
                                with open_result_png(
                                    staged,
                                    tuple(
                                        value * params.scale
                                        for value in rows[index].input_size
                                    ),
                                ):
                                    pass
                                destination = folder / f"{rows[index].page_id}.png"
                                move_no_replace(staged, destination)
                            rows[index] = replace(
                                rows[index],
                                model_id=result.model_id,
                                revision=result.revision,
                                weight_id=result.weight_id,
                                input_size=result.input_size,
                                output_size=result.output_size,
                                duration_ms=result.duration_ms,
                                result_path=destination,
                                status=result.status,
                                error=result.error,
                            )
                            finish_page(index)
                        try:
                            next(results)
                        except StopIteration:
                            pass
                        else:
                            raise RuntimeError("高清化批次返回了多余的页面结果")
                    for page_request in batch:
                        page_request.target_png.parent.rmdir()
                for index in range(len(rows)):
                    if index not in indexed_requests:
                        control.checkpoint()
                        finish_page(index)
            inventory.verify()
            control.checkpoint()
            if request.sample_set_id != self.sample_set_id or self._closed:
                return OperationResult("cancelled")
            snapshot = replace(snapshot, pages=tuple(rows), complete=True).retain()
            generation_files.close()
            generation_files = None
            if self.current:
                self.current.close()
            self.current = snapshot
            status = (
                "succeeded"
                if not issues
                else "partial"
                if snapshot.successful
                else "failed"
            )
            return OperationResult(
                status,
                tuple(issues),
                stats={"generated": len(snapshot.successful), "samples": len(rows)},
            )
        except TaskCancelled:
            return OperationResult("cancelled")
        except Exception as error:
            return OperationResult("failed", (Issue(None, str(error)),))
        finally:
            if not release_registered:
                self.engine.release()
            if generation_files:
                generation_files.close()

    def pin(self) -> PreviewSnapshot:
        if self.current is None or not self.current.successful:
            raise ValueError("至少需要一个成功生成的模型结果才能固定")
        return self.current.retain()

    def invalidate_model(self, model_id: str) -> None:
        if self.current and any(
            page.model_id == model_id for page in self.current.pages
        ):
            self._invalidate()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._invalidate()
        self._release_originals()
        if self._inventory_files:
            self._inventory_files.close()
            self._inventory_files = None
        self.inventory = None


def _copy(source: Path, target: Path, control: TaskControl) -> None:
    before = stamp(source)
    with source.open("rb") as incoming, target.open("xb") as output:
        while block := incoming.read(1024 * 1024):
            control.checkpoint()
            output.write(block)
        output.flush()
        os.fsync(output.fileno())
    if stamp(source) != before or target.stat().st_size != before.size:
        raise OSError(f"复制预览时来源变化：{source}")


def _export_target(snapshot: PreviewSnapshot, target: Path) -> Path:
    target = Path(os.path.abspath(target.expanduser()))
    _ensure_plain_path(target.parent, directory=True)
    for root in snapshot.forbidden_roots:
        if target == root or target.is_relative_to(root):
            raise ValueError(
                f"保存位置不能位于来源、受管缓存或正在发布的结果树：{root}"
            )
    if not target.parent.is_dir():
        raise ValueError(f"保存位置的父目录不存在：{target.parent}")
    return target


def export_preview(
    snapshot: PreviewSnapshot,
    destination: Path,
    page_ids: tuple[str, ...],
    *,
    control: TaskControl,
    emit: Callable,
) -> OperationResult:
    """复制真实缓存 PNG；调用方在排队前 retain，终态后释放。"""
    owned = snapshot.retain()
    try:
        requested = set(page_ids)
        if len(requested) != len(page_ids) or not requested:
            raise ValueError("请选择不重复的已生成页面")
        pages = tuple(page for page in owned.pages if page.page_id in requested)
        if len(pages) != len(requested) or any(not page.exportable for page in pages):
            raise ValueError("失败、未生成和原样保留页不能导出为模型 PNG")
        target = _export_target(owned, destination)
        control.checkpoint()
        single = not target.is_dir()
        if single and (len(pages) != 1 or target.suffix.lower() != ".png"):
            raise ValueError("保存当前页仅接受 .png 后缀；保存本组请选择现有父目录")
        parent = target.parent if single else target
        _ensure_plain_path(parent, directory=True)
        if not parent.is_dir():
            raise ValueError(f"保存位置不存在：{parent}")
        sources = {
            page.page_id: page.result_path
            for page in pages
            if page.result_path is not None
        }
        if shutil.disk_usage(parent).free < sum(
            path.stat().st_size for path in sources.values()
        ):
            raise OSError(f"保存位置空间不足：{parent}")
        with tempfile.TemporaryDirectory(
            prefix=".koma-preview-export-", dir=parent
        ) as work:
            staged = Path(work) / "result"
            if single:
                _copy(sources[pages[0].page_id], staged, control)
                control.checkpoint()
                base = target
                index = 2
                with control.commit_section():
                    while True:
                        try:
                            move_no_replace(staged, target)
                            break
                        except FileExistsError:
                            target = base.with_name(f"{base.stem} ({index}).png")
                            index += 1
            else:
                probe_directory_publication(parent)
                staged.mkdir()
                names = set()
                for page in pages:
                    name = page.export_name
                    if name.casefold() in names:
                        name = f"{Path(name).stem}__{page.page_id[:8]}.png"
                    names.add(name.casefold())
                    _copy(sources[page.page_id], staged / name, control)
                control.checkpoint()
                base = parent / f"预览对比_{owned.snapshot_id}"
                target = available_directory(base)
                with control.commit_section():
                    while True:
                        try:
                            publish_directory_no_replace(staged, target)
                            break
                        except FileExistsError:
                            target = available_directory(base)
        result = OperationResult(
            "succeeded",
            published_paths=(target,),
            stats={"exported": len(pages), "samples": len(owned.pages)},
        )
        control.results.append(result)
        emit(
            TaskEvent(
                control.task_id,
                None,
                "progress",
                f"已保存 {len(pages)}/{len(owned.pages)} 页：{target}",
            )
        )
        return result
    except TaskCancelled:
        return OperationResult("cancelled")
    except Exception as error:
        return OperationResult("failed", (Issue(str(destination), str(error)),))
    finally:
        owned.close()
