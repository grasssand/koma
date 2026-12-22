"""按实际权重滚动组批，逐包校验并回收临时文件，全部完成后统一发布。"""

import contextlib
import copy
import filecmp
import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from itertools import chain
from pathlib import Path
from typing import NamedTuple

from natsort import natsorted

from koma.config import GlobalConfig, is_upscale_device
from koma.core.archive import ArchiveHandler
from koma.core.cleanup import delete_owned_path
from koma.core.file_safety import (
    available_directory,
    move_no_replace,
    output_name,
    probe_directory_publication,
    publish_directory_no_replace,
    publish_staged_contents,
)
from koma.core.operation_models import UpscaleOptions, validate_options
from koma.core.report import write_report
from koma.core.results import (
    ConversionResult,
    Status,
    format_size,
    format_space_shortage,
)
from koma.core.task import (
    Issue,
    OperationResult,
    PathChange,
    TaskCancelled,
    TaskControl,
    TaskEvent,
)
from koma.core.upscale.catalog import catalog
from koma.core.upscale.cli import CLI_BATCH_SIZE, CliBackend
from koma.core.upscale.engine import (
    PageInfo,
    PageRequest,
    PageResult,
    UpscaleEngine,
    decode_page,
)
from koma.core.upscale.models import ModelStore
from koma.core.upscale.png import open_result_png
from koma.core.upscale.source import (
    SourceBatch,
    SourceInventory,
    SourcePage,
    SourceStamp,
    _Namespace,
    _plain_path,
    stamp,
)

logger = logging.getLogger(__name__)

OUTPUT_SIZE_FACTORS = {2: 5, 4: 18}
_SPACE_RESERVE = 1024 * 1024
_MAX_OPEN_ARCHIVES = 32
# 同时保留的解压副本和组装内容的估算上限。单本可超过，仍须通过可用空间检查。
_ARCHIVE_WINDOW_BYTES = 8 * 1024**3


@dataclass(frozen=True)
class _PlannedPage:
    page: SourcePage
    relative: Path
    original: SourceStamp
    info: PageInfo | None = None
    model_id: str = "none"
    network: str = ""
    denoise_level: int = -1

    @property
    def action(self) -> str:
        return "copy" if self.model_id == "none" else "upscale"

    def verify_source(self) -> None:
        if stamp(self.page.path) != self.original or (
            self.page.member is not None
            and stamp(self.page.source) != self.page.snapshot
        ):
            raise RuntimeError(f"来源发生变化：{self.page.key}")

    def output_bytes(self, scale: int) -> int:
        if self.model_id == "none":
            return self.original.size
        return self.original.size * OUTPUT_SIZE_FACTORS[scale]


@dataclass
class _PendingBook:
    """散图或一本归档的独占组装区，取消时仅保留已登记结果。"""

    archive: Path | None
    root: Path
    batch: SourceBatch
    planned: list[_PlannedPage] = field(default_factory=list)
    enqueued: bool = False
    remaining: int = 0
    pending_bytes: int = 0
    written_bytes: int = 0
    results: dict[Path, SourceStamp] = field(default_factory=dict)


class _QueuedPage(NamedTuple):
    book: _PendingBook
    entry: _PlannedPage
    request: PageRequest


class UpscaleProcessor:
    def __init__(
        self,
        config: GlobalConfig,
        model_store: ModelStore | None = None,
        engine: UpscaleEngine | None = None,
    ) -> None:
        self.config = copy.deepcopy(config)
        self.model_store = model_store or ModelStore(config.config_dir)
        self.engine = engine or UpscaleEngine(
            self.model_store.root,
            cli_backend=CliBackend(config.config_dir),
        )

    @staticmethod
    def _archive_destination(source: Path, root: Path, pack_format: str) -> Path:
        relative = source.relative_to(root) if root.is_dir() else Path(source.name)
        return relative.with_suffix(f".{pack_format}")

    def _destination(self, source: Path, target: Path) -> Path:
        source = _plain_path(source)
        target = _plain_path(target)
        for managed_root in (self.model_store.root, self.model_store.cache_root):
            managed = _plain_path(managed_root)
            for path in (source, target):
                if (
                    path == managed
                    or managed in path.parents
                    or path in managed.parents
                ):
                    raise ValueError(
                        f"来源和目标不能包含或位于受管模型或缓存目录：{path}"
                    )
        if source == target or source in target.parents or target in source.parents:
            raise ValueError("输入输出路径不能相同或互相包含")
        target.parent.mkdir(parents=True, exist_ok=True)
        _plain_path(target.parent)
        return available_directory(target, create=True)

    @staticmethod
    def _copy(source: Path, target: Path, control: TaskControl | None) -> None:
        """在目标目录暂存并以独占移动发布，失败只清理本次暂存文件。"""
        before = stamp(source)
        staged: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=".koma-upscale-copy-",
                suffix=".part",
                dir=target.parent,
                delete=False,
            ) as outgoing:
                staged = Path(outgoing.name)
                with source.open("rb") as incoming:
                    while chunk := incoming.read(1024 * 1024):
                        if control is not None:
                            control.checkpoint()
                        outgoing.write(chunk)
            if stamp(source) != before:
                raise RuntimeError(f"复制时来源发生变化：{source}")
            if control is not None:
                control.checkpoint()
            move_no_replace(staged, target)
        except BaseException:
            if staged is not None:
                with contextlib.suppress(OSError):
                    staged.unlink()
            raise

    def _publish_report(self, staged: Path, directory: Path, source: Path) -> Path:
        """报告在目标卷独占暂存并编号发布；失败保留原始报告。"""
        directory = _plain_path(directory)
        if (
            directory == source
            or source in directory.parents
            or any(
                directory == managed or managed in directory.parents
                for managed in (self.model_store.root, self.model_store.cache_root)
            )
        ):
            raise ValueError("报告目录不能位于来源或受管模型目录中")
        directory.mkdir(parents=True, exist_ok=True)
        _plain_path(directory)
        with tempfile.TemporaryDirectory(
            prefix=".koma-upscale-report-", dir=directory
        ) as folder:
            local = Path(folder) / staged.name
            with staged.open("rb") as incoming, local.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
            candidate = directory / staged.name
            index = 2
            while True:
                _plain_path(directory)
                try:
                    move_no_replace(local, candidate)
                    return candidate
                except FileExistsError:
                    candidate = directory / f"{staged.stem} ({index}).csv"
                    index += 1

    @staticmethod
    def _log_page(
        root: Path,
        page: SourcePage,
        input_size: tuple[int, int],
        output_size: tuple[int, int],
        status: Status,
        error: str = "",
    ) -> None:
        relative = page.source.relative_to(root).as_posix()
        if page.member is not None:
            relative += f"!/{page.member}"
        original = f"{input_size[0]}×{input_size[1]}" if all(input_size) else "-"
        output = f"{output_size[0]}×{output_size[1]}" if all(output_size) else "-"
        log = (
            logger.error
            if status == Status.FAILED
            else logger.warning
            if status == Status.WARNING
            else logger.info
        )
        problem = "；问题：" + "；".join(error.splitlines()) if error else ""
        log("%s | %s | %s | %s%s", relative, original, output, status.value, problem)

    @staticmethod
    def _log_summary(
        stats: dict[str, int],
        started: float,
        status: str,
        original_size: int,
        output_size: int,
        published: Path | None,
        reports: list[Path],
    ) -> None:
        upscaled = stats["upscaled_bw"] + stats["upscaled_color"]
        copied = stats["copied_pages"] + stats["whitelist_copied"]
        warnings = stats["retained_unsupported"]
        failed = stats["failed"]
        label = {
            "succeeded": "完成",
            "partial": "部分完成",
            "cancelled": "已取消",
            "failed": "失败",
        }[status]
        logger.info("=" * 100)
        logger.info(
            "🏁 高清化%s！总计: %d | 成功: %d | 复制: %d | 警告: %d | 跳过: %d | 失败: %d",
            label,
            upscaled + copied + warnings + failed,
            upscaled,
            copied,
            warnings,
            stats["ignored_files"],
            failed,
        )
        logger.info("⏱️ 总耗时: %.1fs", time.monotonic() - started)
        logger.info("📈 总原体积: %s", format_size(original_size))
        logger.info(
            "📉 %s: %s",
            "总新体积" if published is not None else "暂存新体积",
            format_size(output_size),
        )
        if published is not None:
            saved = original_size - output_size
            ratio = saved / original_size * 100 if original_size else 0
            if saved >= 0:
                logger.info("♻️ 节省空间: %s (-%.1f%%)", format_size(saved), ratio)
            else:
                logger.info("⚠️ 体积增加: %s (+%.1f%%)", format_size(-saved), -ratio)
            logger.info("📁 输出目录: %s", published.as_posix())
        else:
            logger.info("结果未发布；来源未改动。")
        for report in reports:
            logger.info("📊 详细 CSV 报告已生成: %s", report.as_posix())

    def run(
        self,
        source: Path,
        target: Path,
        options: UpscaleOptions,
        *,
        control: TaskControl,
        emit: Callable,
        report_dir: Path | None = None,
        owned_source: bool = False,
    ) -> OperationResult:
        job = _UpscaleRun(self, copy.deepcopy(options), control, emit, owned_source)
        return job.run(source, target, report_dir)


class _UpscaleRun:
    """一次任务独占输出目录，跨包复用权重，当前包完成后只留下待发布归档。"""

    def __init__(
        self,
        processor: UpscaleProcessor,
        options: UpscaleOptions,
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
        owned_source: bool,
    ) -> None:
        self.processor = processor
        self.owned_source = owned_source
        self.active: dict[Path | None, _PendingBook] = {}
        self.queues: dict[tuple[bool, str, int, str, str], list[_QueuedPage]] = {}
        self.options = options
        self.control = control
        self.emit = emit
        self.device = processor.config.upscaler.device
        self.handler = ArchiveHandler(processor.config.extensions)
        self.leases = contextlib.ExitStack()
        self.leased: set[str] = set()
        self.prepared: set[tuple[str, str]] = set()
        self.owned: dict[Path, os.stat_result] = {}
        self.workspace: Path | None = None
        self.published: Path | None = None
        self.report_stage: Path | None = None
        self.reports: list[Path] = []
        self.issues: list[Issue] = []
        self.rows: list[ConversionResult] = []
        self.changes: dict[str, PathChange] = {}
        self.recovery: dict[str, dict] = {}
        self.staged: dict[Path, SourceStamp] = {}
        self.stats = dict.fromkeys(
            (
                "upscaled_bw",
                "upscaled_color",
                "copied_pages",
                "retained_unsupported",
                "whitelist_copied",
                "ignored_files",
                "failed",
            ),
            0,
        )
        self.phase = "预检"
        self.total = 0
        self.classified = 0
        self.batch_number = 0
        self.current: _PlannedPage | None = None
        self.archive: Path | None = None
        self.report_name = ""
        self.keep_workspace = False

    def _remember(self, path: Path) -> None:
        self.owned[path] = _plain_path(path).lstat()

    def _check_owned(self) -> None:
        for path, identity in self.owned.items():
            if not os.path.samestat(identity, _plain_path(path).lstat()):
                raise RuntimeError(f"运行目录已被替换，停止写入和清理：{path}")

    def _discard(self, directory: Path, parent: Path) -> None:
        self._check_owned()
        delete_owned_path(directory, parent)
        for path in tuple(self.owned):
            if path.is_relative_to(directory):
                del self.owned[path]

    def _verify(
        self, files: dict[Path, SourceStamp], label: str, *, cancellable: bool = True
    ) -> None:
        self._check_owned()
        for path, expected in files.items():
            if cancellable:
                self.control.checkpoint()
            if stamp(path) != expected:
                raise RuntimeError(f"{label}发生变化：{path}")

    def _reserve_space(self, required: int) -> None:
        """每次只检查即将新增的占用，已写出的结果已从可用空间扣除。"""
        self.control.checkpoint()
        free = shutil.disk_usage(self.target).free
        needed = required + _SPACE_RESERVE
        if free < needed:
            raise OSError(
                f"目标空间不足，{format_space_shortage(needed, free)}"
                f"（{self.target.as_posix()}）"
            )

    def _check_input_space(self, image_and_archive_size: int, copy_size: int) -> None:
        scale = self.options.scale
        estimated = image_and_archive_size * OUTPUT_SIZE_FACTORS[scale] + copy_size
        logger.info(
            "高清放大空间预检：输入 %s，%d× 预计输出 %s",
            format_size(image_and_archive_size + copy_size),
            scale,
            format_size(estimated),
        )
        self._reserve_space(estimated)

    def _make_room_for_archive(self, size: int | None) -> None:
        """临时占用只决定何时收批。打包及复验逐本进行，只计最大一本。"""
        while self.active:
            self.control.checkpoint()
            if size is not None and len(self.active) < _MAX_OPEN_ARCHIVES:
                largest = size * OUTPUT_SIZE_FACTORS[self.options.scale]
                window = needed = size + largest
                for book in self.active.values():
                    output = book.pending_bytes + book.written_bytes
                    window += (book.batch.unpacked_size or 0) + output
                    needed += book.pending_bytes
                    largest = max(largest, output)
                if (
                    window <= _ARCHIVE_WINDOW_BYTES
                    and needed + 2 * largest + _SPACE_RESERVE
                    <= shutil.disk_usage(self.target).free
                ):
                    break
            self._flush_oldest()

    def _progress(self, message: str) -> None:
        self.emit(
            TaskEvent(
                self.control.task_id,
                None,
                "progress",
                message,
                len(self.changes),
                self.total or None,
            )
        )

    def _plan(self, batch: SourceBatch, archive: Path | None) -> Iterator[_PlannedPage]:
        namespace = _Namespace()
        for directory in batch.directories:
            namespace.add(directory, directory=True)
        if archive is None:
            for destination in self.archives.values():
                namespace.add(destination)
            if self.report_name and self.report_dir is None:
                namespace.add(Path(self.report_name))
        for page in batch.carried:
            self.control.checkpoint()
            namespace.add(page.relative.relative_to(batch.prefix))
        options = self.options
        models = catalog()
        for page, reason in batch.ignored:
            self.control.checkpoint()
            self.rows.append(
                ConversionResult(
                    page.key,
                    in_size=stamp(page.path).size,
                    status=Status.SKIPPED,
                    error=reason,
                    action="skip",
                )
            )
            self.processor._log_page(
                self.source_root, page, (0, 0), (0, 0), Status.SKIPPED, reason
            )

        def route(page: SourcePage) -> _PlannedPage:
            self.control.checkpoint()
            if not self.classified:
                logger.info("正在判色……")
            self._progress(f"判色 {self.classified + 1}/{self.image_count} 页")
            before = stamp(page.path)
            if page.member is None and before != page.snapshot:
                raise RuntimeError(f"来源发生变化：{page.key}")
            info = decode_page(page.path).info
            self.classified += 1
            model_id = options.bw_model if info.grayscale else options.color_model
            relative = page.relative.relative_to(batch.prefix)
            level = -1
            network = ""
            if info.reason or model_id == "none":
                model_id = "none"
            else:
                model = models[model_id]
                if not info.grayscale and model.networks:
                    network = options.color_network or model.default_network(
                        options.scale
                    )
                level = model.denoise_for(
                    options.bw_denoise_level
                    if info.grayscale
                    else options.color_denoise_level
                )
                relative = relative.with_suffix(".png")
            namespace.add(relative)
            return _PlannedPage(page, relative, before, info, model_id, network, level)

        # 原文件名已由来源清单校验。只有可能撞名的 PNG 需要提前判色，
        # 因为原样保留的 JPG 与同名 PNG 可以共存。
        targets: dict[str, SourcePage] = {}
        checked: dict[Path, _PlannedPage] = {}
        for page in batch.pages:
            self.control.checkpoint()
            relative = page.relative.relative_to(batch.prefix)
            key = relative.with_suffix(".png").as_posix().casefold()
            first = targets.setdefault(key, page)
            if first is not page or key in namespace.entries:
                if first is not page and first.path not in checked:
                    checked[first.path] = route(first)
                checked[page.path] = route(page)
        del targets
        for page in batch.pages:
            yield checked.pop(page.path, None) or route(page)
        for page in batch.carried:
            self.control.checkpoint()
            relative = page.relative.relative_to(batch.prefix)
            yield _PlannedPage(page, relative, stamp(page.path))

    def _prepare(self) -> None:
        resources: dict[str, set[str]] = {}
        prepares = {}
        for (_, model_id, _, _, weight_id), queue in self.queues.items():
            key = (model_id, weight_id)
            if key in self.prepared:
                continue
            entry = queue[0].entry
            assert entry.info is not None
            resources.setdefault(model_id, set()).add(weight_id)
            prepares[key] = (
                entry.info.input_size[1],
                entry.network,
                entry.denoise_level,
            )
        if not resources:
            return
        if not self.prepared:
            logger.info("正在准备推理……")
            self._progress("正在准备推理……")
        self.control.checkpoint()
        store = self.processor.model_store
        new_models = tuple(sorted(resources.keys() - self.leased))
        if new_models:
            self.leases.enter_context(
                store.lease(new_models, include_cli=self.device != "cpu")
            )
            self.leased.update(new_models)
        for model_id, weights in resources.items():
            self.control.checkpoint()
            store.verify_files(model_id, tuple(sorted(weights)))
        for key, (height, network, level) in prepares.items():
            self.control.checkpoint()
            self.processor.engine.prepare(
                key[0],
                scale=self.options.scale,
                device=self.device,
                height=height,
                network=network,
                denoise_level=level,
            )
            self.prepared.add(key)

    def _record(
        self,
        entry: _PlannedPage,
        output: Path,
        result: PageResult | None = None,
        batch_progress: str = "",
    ) -> None:
        page, info = entry.page, entry.info
        size = info.input_size if info else (0, 0)
        new_size = result.output_size if result else size
        error = info.reason if info else ""
        detected = "bw" if info and info.grayscale else "color"
        if result:
            category, status = f"upscaled_{detected}", Status.SUCCEEDED
        elif error:
            category, status = "retained_unsupported", Status.WARNING
        else:
            category = "copied_pages" if info else "whitelist_copied"
            status = Status.COPIED
        member = entry.relative.as_posix() if page.member is not None else None
        final = self.target / (self.archives[page.source] if member else entry.relative)
        self.rows.append(
            ConversionResult(
                page.key,
                entry.original.size,
                output.stat().st_size,
                status,
                error,
                final,
                entry.action,
            )
        )
        self.changes[page.key] = PathChange(page.source, final, page.member, member)
        self.stats[category] += 1
        self.processor._log_page(self.source_root, page, size, new_size, status, error)
        self.current = None
        self.emit(
            TaskEvent(
                self.control.task_id,
                None,
                "upscale_page" if info else "progress",
                f"{batch_progress}已处理 {len(self.changes)}/{self.total} · "
                f"{page.relative.as_posix()}：{status.value}，等待保存"
                if info
                else f"携带白名单文件：{page.relative.as_posix()}",
                len(self.changes),
                self.total,
                {
                    "page_id": page.page_id,
                    "detected_type": detected,
                    "effective_type": detected,
                    "model_id": entry.model_id,
                    "network": entry.network,
                    "revision": result.revision if result else "",
                    "weight_id": result.weight_id if result else "",
                    "input_size": size,
                    "output_size": new_size,
                    "duration_ms": result.duration_ms if result else 0,
                    "result_path": output,
                    "status": status,
                    "error": error,
                }
                if info
                else None,
            )
        )

    def _enqueue(self, archive: Path | None, batch: SourceBatch, root: Path) -> None:
        self.phase = "预检"
        self.archive = archive
        scale = self.options.scale
        # 判色途中就可能凑满一批，取消时也要能找到这本书已完成的页。
        book = self.active[archive] = _PendingBook(archive, root, batch)
        results = root / ("contents" if archive is not None else "results")
        for entry in self._plan(batch, archive):
            self.control.checkpoint()
            book.planned.append(entry)
            book.pending_bytes += entry.output_bytes(scale)
            page = entry.page
            self.recovery[page.key] = {
                "source": page.key,
                "relative": (batch.prefix / entry.relative).as_posix(),
                "input": page.path.as_posix(),
                "result": None,
                "model_id": entry.model_id,
                "network": entry.network,
                "scale": scale,
                "denoise_level": entry.denoise_level,
            }
            if entry.model_id == "none":
                continue
            book.remaining += 1
            request = PageRequest(
                entry.page.path,
                results / entry.relative,
                entry.model_id,
                scale,
                entry.network,
                entry.info,
                source_stamp=entry.original,
                denoise_level=entry.denoise_level,
                owned_source=archive is not None or self.owned_source,
            )
            key = request.batch_key()
            queue = self.queues.setdefault(key, [])
            queue.append(_QueuedPage(book, entry, request))
            if len(queue) == CLI_BATCH_SIZE:
                self._prepare()
                self._infer(self.queues.pop(key))
                self.phase = "预检"
                self.archive = archive

        if not book.planned and archive is None:
            self.assembly.mkdir()
            del self.active[archive]
            return
        self.inventory.verify(archive)
        self._prepare()
        book.enqueued = True
        if not book.remaining:
            self._finish_book(book)

    def _flush_oldest(self) -> None:
        # 各队列按开包顺序追加，队首属于最早一本时才需要提前收批。
        oldest = next(iter(self.active.values()))
        for key in tuple(self.queues):
            if self.queues[key][0].book is oldest:
                self._infer(self.queues.pop(key))

    def _infer(self, queue: list[_QueuedPage]) -> None:
        self.phase = "分组推理"
        self.batch_number += 1
        name = catalog()[queue[0].entry.model_id].display_name
        self._progress(f"第 {self.batch_number} 批 · {name} · 0/{len(queue)} 页")
        self._check_owned()
        self._reserve_space(
            sum(item.entry.output_bytes(self.options.scale) for item in queue)
        )
        for item in queue:
            self.current = item.entry
            self.control.checkpoint()
            item.entry.verify_source()
            item.request.target_png.parent.mkdir(parents=True, exist_ok=True)
        self.current = queue[0].entry
        completed = []
        requests = tuple(item.request for item in queue)
        with contextlib.closing(
            self.processor.engine.process_batch(
                requests, device=self.device, control=self.control
            )
        ) as stream:
            for index, (book, entry, request) in enumerate(queue, 1):
                self.archive = book.archive
                self.current = entry
                self.control.checkpoint()
                result = next(stream)
                if result.status != Status.SUCCEEDED:
                    raise RuntimeError(result.error or f"高清化失败：{entry.page.key}")
                assert entry.info is not None
                output = request.target_png
                with open_result_png(
                    output, tuple(v * self.options.scale for v in entry.info.input_size)
                ):
                    pass
                self.recovery[entry.page.key]["result"] = output.as_posix()
                entry.verify_source()
                book.results[output] = stamp(output)
                book.pending_bytes -= entry.output_bytes(self.options.scale)
                book.written_bytes += book.results[output].size
                self._record(
                    entry,
                    output,
                    result,
                    batch_progress=f"第 {self.batch_number} 批 {index}/{len(queue)} · ",
                )
                book.remaining -= 1
                if not book.remaining and book.enqueued:
                    completed.append(book)
            # 最后一次 yield 后仍可能报告进程失败，不得提前打包或删掉 CLI 输入。
            if next(stream, None) is not None:
                raise RuntimeError("高清化批次返回了多余的页面结果")
        for book in completed:
            self._finish_book(book)

    def _finish_book(self, book: _PendingBook) -> None:
        self.phase = "结果组装"
        self.archive = archive = book.archive
        self.inventory.verify(archive)
        self._verify(book.results, "推理结果")
        # 推理已结束，尚未落盘的只有原样复制的文件。
        if book.pending_bytes:
            self._reserve_space(book.pending_bytes)
        contents = book.root / "contents" if archive is not None else self.assembly
        contents.mkdir(exist_ok=True)
        for entry in book.planned:
            self.current = entry
            self.control.checkpoint()
            if stamp(entry.page.path) != entry.original:
                raise RuntimeError(f"输入快照发生变化：{entry.page.key}")
            output = contents / entry.relative
            record = self.recovery[entry.page.key]
            if entry.model_id == "none":
                output.parent.mkdir(parents=True, exist_ok=True)
                self.processor._copy(entry.page.path, output, self.control)
                record["result"] = output.as_posix()
                files = self.staged if archive is None else book.results
                files[output] = stamp(output)
                self._record(entry, output)
            elif archive is None:
                self._stage_page(book, entry, output)
            self.current = None
        if archive is not None:
            self.phase = "归档处理"
            self._progress(f"打包并校验 · {archive.name}")
            for directory in book.batch.directories:
                self.control.checkpoint()
                (contents / directory).mkdir(parents=True, exist_ok=True)
            destination = self.assembly / self.archives[archive]
            destination.parent.mkdir(parents=True, exist_ok=True)
            package = self._pack_archive(
                contents, book.written_bytes + book.pending_bytes
            )
            self.inventory.verify(archive)
            self._verify(book.results, "推理结果")
            for entry in book.planned:
                self.control.checkpoint()
                if stamp(entry.page.path) != entry.original:
                    raise RuntimeError(f"输入快照发生变化：{entry.page.key}")
            self._check_owned()
            move_no_replace(package, destination)
            self.staged[destination] = stamp(destination)
            for entry in book.planned:
                record = self.recovery[entry.page.key]
                record["input"] = entry.page.key
                record["result"] = (
                    f"{destination.as_posix()}!/{entry.relative.as_posix()}"
                )
            assert self.workspace is not None
            self._discard(book.root, self.workspace)
        del self.active[archive]
        self.archive = None

    def _stage_page(
        self, book: _PendingBook, entry: _PlannedPage, output: Path
    ) -> None:
        record = self.recovery[entry.page.key]
        source = Path(record["result"])
        expected = book.results[source]
        if stamp(source) != expected:
            raise RuntimeError(f"待组装结果发生变化：{source}")
        _plain_path(output.parent).mkdir(parents=True, exist_ok=True)
        move_no_replace(source, output)
        record["result"] = output.as_posix()
        self.staged[output] = expected

    def _pack_archive(self, contents: Path, size: int) -> Path:
        self._reserve_space(size)
        fmt = self.options.pack_format
        package = contents.parent / f"package.{fmt}"
        if not self.handler.pack(
            contents, package, fmt=fmt, include_directories=True, control=self.control
        ):
            raise RuntimeError(f"归档重新打包失败：{self.archive}")
        if not package.is_file() or not package.stat().st_size:
            raise RuntimeError(f"重新打包的归档为空：{self.archive}")

        def members(root: Path) -> dict[Path, Path]:
            return {
                path.relative_to(root): path
                for path in self.handler._iter_files(
                    root, include_directories=True, control=self.control
                )
            }

        self._reserve_space(size)
        with tempfile.TemporaryDirectory(
            prefix="verify-", dir=contents.parent
        ) as directory:
            restored = self.handler.extract(
                package,
                Path(directory),
                unwrap_single_directory=False,
                control=self.control,
            )
            expected, actual = members(contents), members(restored.root)
            if expected.keys() != actual.keys():
                raise RuntimeError(f"重新打包的归档成员不完整：{self.archive}")
            for name, original in expected.items():
                self.control.checkpoint()
                other = actual[name]
                if original.is_dir() != other.is_dir() or (
                    original.is_file()
                    and not filecmp.cmp(original, other, shallow=False)
                ):
                    raise RuntimeError(
                        f"重新打包的归档成员内容不一致：{self.archive}!/{name}"
                    )
        return package

    def _retain_completed(self) -> None:
        """只移动已登记且可复核的结果。"""
        self.phase = "取消收尾"
        self.current = None
        self.archive = None
        self._check_owned()
        self.assembly.mkdir(exist_ok=True)
        for book in self.active.values():
            folder = None
            for entry in book.planned:
                key = entry.page.key
                if key not in self.changes:
                    continue
                if book.archive is None:
                    output = self.assembly / entry.relative
                    if output in self.staged:
                        continue
                else:
                    if folder is None:
                        package = self.assembly / self.archives[book.archive]
                        base = package.with_name(output_name("未完成", package.stem))
                        folder = available_directory(_plain_path(base), create=True)
                    if stamp(entry.page.path) != entry.original:
                        raise RuntimeError(f"输入快照发生变化：{key}")
                    output = folder / entry.relative
                    self.changes[key] = replace(
                        self.changes[key],
                        new_path=self.target / output.relative_to(self.assembly),
                        new_member=None,
                    )
                self._stage_page(book, entry, output)
        self._mark_incomplete_folders()
        self._publish(cancelled=True)

    def _mark_incomplete_folders(self) -> None:
        """按完整来源清单判断，不能只看取消前已经判色或入队的图片。"""
        completed: set[Path] = set()
        missing: set[Path] = set()
        loose = self.inventory.batches[None]
        for page in chain(loose.pages, loose.carried):
            folder = (
                Path(page.relative.parts[0]) if len(page.relative.parts) > 1 else Path()
            )
            (completed if page.key in self.changes else missing).add(folder)
        for relative in natsorted(
            completed & missing, key=lambda path: path.as_posix()
        ):
            if relative == Path():
                previous = self.target
                self.target_base = previous.with_name(
                    output_name("未完成", previous.name)
                )
                self.target = available_directory(_plain_path(self.target_base))
                for key, change in self.changes.items():
                    self.changes[key] = replace(
                        change,
                        new_path=self.target / change.new_path.relative_to(previous),
                    )
                continue
            folder = self.assembly / relative
            marked = available_directory(
                _plain_path(folder.with_name(output_name("未完成", folder.name)))
            )
            files = {
                path: expected
                for path, expected in self.staged.items()
                if path.is_relative_to(folder)
            }
            self._verify(files, "待保留结果", cancellable=False)
            self._check_owned()
            publish_directory_no_replace(folder, marked)
            for path, expected in files.items():
                del self.staged[path]
                self.staged[marked / path.relative_to(folder)] = expected
            original = self.target / relative
            destination = self.target / marked.relative_to(self.assembly)
            for key, change in self.changes.items():
                if change.new_path.is_relative_to(original):
                    new_path = destination / change.new_path.relative_to(original)
                    self.changes[key] = replace(change, new_path=new_path)
                    staged = self.assembly / new_path.relative_to(self.target)
                    self.recovery[key]["result"] = staged.as_posix() + (
                        f"!/{change.new_member}" if change.new_member else ""
                    )

    def _publish(self, *, cancelled: bool = False) -> None:
        assert self.workspace is not None
        self.rows = natsorted(self.rows, key=lambda row: str(row.file))
        control = None if cancelled else self.control
        report = self.assembly / self.report_name
        while True:
            self._check_owned()
            for row in self.rows:
                if row.output_path is not None:
                    change = self.changes[str(row.file)]
                    row.output_path = change.new_path.as_posix() + (
                        f"!/{change.new_member}" if change.new_member else ""
                    )
            # 取消可能发生在 CSV 已放入组装区、尚未提交的间隙。
            if self.report_name and report not in self.staged:
                self.phase = "报告写入"
                self.report_stage = self.workspace / self.report_name
                write_report(self.report_stage, self.rows)
                if self.report_dir is None:
                    self.processor._copy(self.report_stage, report, control)
                    self.staged[report] = stamp(report)
            self.phase = "发布前复核"
            if cancelled:
                for source in dict.fromkeys(c.old_path for c in self.changes.values()):
                    self.inventory.verify_file(source)
            else:
                self.inventory.verify()
            self._verify(self.staged, "待发布结果", cancellable=not cancelled)
            self.phase = "结果发布"
            try:
                with control.commit_section() if control else contextlib.nullcontext():
                    self._check_owned()
                    if self.target == self.reserved:
                        if any(p != self.workspace for p in self.target.iterdir()):
                            raise FileExistsError(f"输出目录已被占用：{self.target}")
                        publish_staged_contents(
                            self.assembly, self.target, check_owned=self._check_owned
                        )
                    else:
                        publish_directory_no_replace(self.assembly, self.target)
                    self.published = self.target
                break
            except FileExistsError:
                # 运行中有人放入文件，原位置不合并，重新编号并同步报告路径。
                if report in self.staged:
                    if stamp(report) != self.staged[report]:
                        raise RuntimeError(f"待发布报告发生变化：{report}") from None
                    report.unlink()
                    del self.staged[report]
                candidate = available_directory(self.target_base)
                for key, change in self.changes.items():
                    new_path = candidate / change.new_path.relative_to(self.target)
                    self.changes[key] = replace(change, new_path=new_path)
                self.target = candidate
        if self.report_stage is not None:
            if self.report_dir is None:
                self.reports.append(self.target / self.report_name)
            else:
                self.phase = "报告发布"
                self.reports.append(
                    self.processor._publish_report(
                        self.report_stage, self.report_dir, self.source
                    )
                )

    def _recover(self) -> None:
        assert self.workspace is not None
        self.keep_workspace = True
        try:
            self._check_owned()
            with (self.workspace / "recovery-pages.jsonl").open(
                "x", encoding="utf-8"
            ) as manifest:
                for key, record in self.recovery.items():
                    if self.published is not None and key in self.changes:
                        change = self.changes[key]
                        record["result"] = change.new_path.as_posix() + (
                            f"!/{change.new_member}" if change.new_member else ""
                        )
                    json.dump(record, manifest, ensure_ascii=False)
                    manifest.write("\n")
            if self.report_name and self.rows and not self.phase.startswith("报告"):
                write_report(self.workspace / self.report_name, self.rows)
        except (OSError, ValueError, RuntimeError) as error:
            self.issues.append(Issue(str(self.workspace), f"写入恢复信息失败：{error}"))
        self.issues.append(
            Issue(self.workspace.as_posix(), "任务恢复区已保留（来源映射及待发布内容）")
        )

    def _failure(self, error: Exception) -> str:
        cancelled = isinstance(error, TaskCancelled) and self.published is None
        failure = str(error) if cancelled else f"{self.phase}失败：{error}"
        entry = self.current
        path = (
            self.report_stage.as_posix()
            if self.phase.startswith("报告") and self.report_stage is not None
            else entry.page.key
            if entry
            else str(self.archive or self.source)
        )
        if not cancelled:
            self.issues.append(Issue(path, failure))
        if self.published is not None:
            self.issues.append(
                Issue(
                    str(self.published), "结果目录已发布；外部报告失败不影响已发布数据"
                )
            )
        else:
            status = Status.CANCELLED if cancelled else Status.FAILED
            if entry and entry.page.key not in self.changes:
                self.rows.append(
                    ConversionResult(
                        entry.page.key,
                        entry.original.size,
                        status=status,
                        error=failure,
                        action=entry.action,
                    )
                )
                self.processor._log_page(
                    self.source_root,
                    entry.page,
                    entry.info.input_size if entry.info else (0, 0),
                    (0, 0),
                    status,
                    "" if cancelled else failure,
                )
            if cancelled and self.changes and not self.owned_source:
                # 工作流的中间副本由工作流统一回收，独立工具才保留未完成的书。
                self._retain_completed()
                return "cancelled"
            for row in self.rows:
                if row.output_path is not None:
                    row.status = status
                    row.output_path = None
                    row.error = "；".join(
                        filter(None, (row.error, f"整批未发布：{failure}"))
                    )
            if not cancelled:
                self.stats["failed"] = max(
                    1, sum(row.status == Status.FAILED for row in self.rows)
                )
        self.rows = natsorted(self.rows, key=lambda row: str(row.file))
        if cancelled:
            return "cancelled"
        # 入队时就会登记恢复映射，只有实际产出了结果才值得保留工作区。
        if self.workspace in self.owned and (
            self.staged or any(page["result"] for page in self.recovery.values())
        ):
            self._recover()
        return "partial" if self.published is not None else "failed"

    def run(
        self, source: Path, target: Path, report_dir: Path | None
    ) -> OperationResult:
        started = time.monotonic()
        self.source = source
        self.report_dir = report_dir
        try:
            self.control.checkpoint()
            if not self.owned_source:
                logger.info("正在预检……")
                self._progress("正在预检……")
            validate_options(self.options)
            if not is_upscale_device(self.device):
                raise ValueError("device: 运行设备参数无效")
            if self.options.export_csv:
                self.report_name = (
                    f"upscale_report_{int(time.time())}_{uuid.uuid4().hex[:8]}.csv"
                )
            self.source = _plain_path(source)
            self.source_root = (
                self.source if self.source.is_dir() else self.source.parent
            )
            self.target_base = _plain_path(target)
            self.target = self.reserved = self.processor._destination(
                self.source, self.target_base
            )
            self._remember(self.reserved)
            self.workspace = Path(
                tempfile.mkdtemp(prefix=".koma-upscale-", dir=self.reserved)
            )
            self._remember(self.workspace)
            probe_directory_publication(self.workspace)
            self.assembly = self.workspace / "publish"
            self.inventory = SourceInventory(
                self.processor.config,
                self.source,
                self.workspace,
                include_archives=self.options.include_archives,
                preserve_whitelist=self.options.preserve_whitelist,
                control=self.control,
                check_space=None if self.owned_source else self._check_input_space,
            )
            self.stats["ignored_files"] = self.inventory.ignored_files
            batches = self.inventory.batches
            self.archives = {
                archive: self.processor._archive_destination(
                    archive, self.source, self.options.pack_format
                )
                for archive in batches
                if archive is not None
            }
            if (
                self.archives
                and self.options.pack_format in {"7z", "cb7"}
                and not self.handler.seven_zip
            ):
                raise RuntimeError("缺少 7-Zip，无法创建 .7z/.cb7 格式归档")
            self.image_count = sum(len(batch.pages) for batch in batches.values())
            self.total = self.image_count + sum(
                len(b.carried) for b in batches.values()
            )
            self._enqueue(None, batches[None], self.workspace)
            if not self.total and not self.archives:
                raise ValueError("来源没有可处理图片或可携带的白名单文件")
            if self.active:
                self._flush_oldest()
            for archive in self.archives:
                size = batches[archive].unpacked_size
                self._make_room_for_archive(size)
                self.archive = archive
                self.phase = "归档解压"
                self._progress(f"解压 · {archive.name}")
                self._reserve_space(size or 0)
                self._check_owned()
                root = Path(tempfile.mkdtemp(prefix="archive-", dir=self.workspace))
                self._remember(root)
                batch = self.inventory.extract(archive, root)
                self._enqueue(archive, batch, root)
                if size is None and self.active:
                    self._flush_oldest()
            while self.active:
                self._flush_oldest()
            self._publish()
            outcome = "succeeded"
        except TaskCancelled as error:
            try:
                outcome = self._failure(error)
            except (OSError, ValueError, RuntimeError) as publish_error:
                outcome = self._failure(publish_error)
        except Exception as error:
            outcome = self._failure(error)
        finally:
            self.processor.engine.release()
            self.leases.close()
        if self.owned and not self.keep_workspace:
            try:
                if self.workspace in self.owned:
                    self._discard(self.workspace, self.reserved)
                self._check_owned()
                if self.reserved != self.published and not any(self.reserved.iterdir()):
                    self.reserved.rmdir()
            except (OSError, ValueError, RuntimeError) as error:
                self.issues.append(
                    Issue(str(self.workspace), f"清理暂存目录失败：{error}")
                )
                if self.published is not None:
                    outcome = "partial"
        self.processor._log_summary(
            self.stats,
            started,
            outcome,
            sum(
                row.in_size
                for row in self.rows
                if row.status not in {Status.SKIPPED, Status.CANCELLED}
            ),
            sum(row.out_size for row in self.rows),
            self.published,
            self.reports,
        )
        return OperationResult(
            outcome,
            tuple(self.issues),
            tuple(self.changes[key] for key in natsorted(self.changes))
            if self.published
            else (),
            tuple(self.reports),
            (self.published,) if self.published else (),
            self.stats,
            tuple(self.rows),
        )
