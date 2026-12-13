"""全量判型与快照后分组推理，完整组装并原子发布新目录，来源始终只读。"""

import contextlib
import copy
import filecmp
import json
import logging
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from natsort import natsorted

from koma.config import GlobalConfig, is_upscale_device
from koma.core.archive import ArchiveHandler
from koma.core.file_safety import (
    available_directory,
    move_no_replace,
    probe_directory_publication,
    publish_directory_no_replace,
)
from koma.core.operation_models import UpscaleOptions, validate_options
from koma.core.report import write_report
from koma.core.results import ConversionResult, Status, format_size
from koma.core.task import (
    Issue,
    OperationResult,
    PathChange,
    TaskCancelled,
    TaskControl,
    TaskEvent,
)
from koma.core.upscale.catalog import catalog
from koma.core.upscale.cli import CliBackend
from koma.core.upscale.engine import (
    PageInfo,
    PageRequest,
    UpscaleEngine,
    decode_page,
    group_page_requests,
)
from koma.core.upscale.models import ModelStore
from koma.core.upscale.png import open_result_png
from koma.core.upscale.source import (
    SourceInventory,
    SourcePage,
    SourceStamp,
    _Namespace,
    _plain_path,
    stamp,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PlannedPage:
    page: SourcePage
    info: PageInfo
    effective_type: str
    model_id: str
    network: str
    relative: Path
    supported: bool
    denoise_level: int


@dataclass(frozen=True)
class _CompletedPage:
    page: SourcePage
    row: ConversionResult
    change: PathChange
    output: Path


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

    @staticmethod
    def _final_path(
        target: Path,
        page: SourcePage,
        relative: Path,
        archives: dict[Path, tuple[Path, Path]],
    ) -> tuple[Path, str | None]:
        if page.member is not None:
            archive_path, stage_root = archives[page.source]
            member = relative.relative_to(stage_root).as_posix()
            return target / archive_path, member
        return target / relative, None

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
        return available_directory(target)

    @staticmethod
    def _copy(source: Path, target: Path, control: TaskControl) -> None:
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
                        control.checkpoint()
                        outgoing.write(chunk)
            if stamp(source) != before:
                raise RuntimeError(f"复制时来源发生变化：{source}")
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
    ) -> OperationResult:
        options = copy.deepcopy(options)
        started = time.monotonic()
        outcome = "failed"
        stats = dict.fromkeys(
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
        rows: list[ConversionResult] = []
        completed: dict[str, _CompletedPage] = {}
        changes: list[PathChange] = []
        issues: list[Issue] = []
        reports: list[Path] = []
        workspace: Path | None = None
        inventory: SourceInventory | None = None
        published: Path | None = None
        report_stage: Path | None = None
        current_page: SourcePage | None = None
        current_info: PageInfo | None = None
        current_size = 0
        current_action = "copy"
        current_archive: Path | None = None
        phase = "预检"
        keep_workspace = False
        release_registered = False
        report_name = ""
        snapshots: dict[Path, SourceStamp] = {}
        result_snapshots: dict[Path, SourceStamp] = {}

        def verify_snapshots() -> None:
            for records, label in (
                (snapshots, "输入快照"),
                (result_snapshots, "推理结果"),
            ):
                for path, expected in records.items():
                    control.checkpoint()
                    if stamp(path) != expected:
                        raise RuntimeError(f"{label}发生变化：{path}")

        def record(
            page: SourcePage,
            relative: Path,
            output: Path,
            input_size: tuple[int, int],
            output_size: tuple[int, int],
            status: Status,
            error: str,
            category: str,
        ) -> None:
            final_path, final_member = self._final_path(
                target, page, relative, archives
            )
            row = ConversionResult(
                page.key,
                current_size,
                output.stat().st_size,
                status,
                error,
                final_path.as_posix()
                + (f"!/{final_member}" if final_member is not None else ""),
                current_action,
            )
            rows.append(row)
            completed[page.key] = _CompletedPage(
                page,
                row,
                PathChange(
                    page.source,
                    final_path,
                    source_member=page.member,
                    new_member=final_member,
                ),
                output,
            )
            stats[category] += 1
            # 推理结果一到即记录，不能延后到整本推理或归档完成。
            self._log_page(source_root, page, input_size, output_size, status, error)

        try:
            try:
                control.checkpoint()
                validate_options(options)
                report_name = (
                    f"upscale_report_{int(time.time())}_{uuid.uuid4().hex[:8]}.csv"
                    if options.export_csv
                    else ""
                )
                device = self.config.upscaler.device
                if not is_upscale_device(device):
                    raise ValueError("device: 运行设备参数无效")
                source = _plain_path(source)
                source_root = source if source.is_dir() else source.parent
                target_base = _plain_path(target)
                target = self._destination(source, target)
                probe_directory_publication(target.parent)
                # 工作区与最终目录同卷；推理时绝不创建公开目标目录。
                workspace = Path(
                    tempfile.mkdtemp(prefix=".koma-upscale-", dir=target.parent)
                )
                inventory = SourceInventory(
                    self.config,
                    source,
                    workspace,
                    include_archives=options.include_archives,
                    preserve_whitelist=options.preserve_whitelist,
                    control=control,
                )
                stats["ignored_files"] = inventory.ignored_files
                for page, reason in inventory.ignored:
                    rows.append(
                        ConversionResult(
                            page.key,
                            in_size=page.path.stat().st_size,
                            status=Status.SKIPPED,
                            error=reason,
                            action="skip",
                        )
                    )
                    self._log_page(
                        source_root, page, (0, 0), (0, 0), Status.SKIPPED, reason
                    )
                planned: list[_PlannedPage] = []
                archives = {
                    archive: (
                        self._archive_destination(archive, source, options.pack_format),
                        prefix,
                    )
                    for archive, (prefix, _directories) in inventory.archives.items()
                }
                archive_roots = {
                    archive: workspace / "archives" / str(index)
                    for index, archive in enumerate(archives)
                }
                archive_namespaces = {archive: _Namespace() for archive in archives}
                archive_handler = ArchiveHandler(self.config.extensions)
                if (
                    archives
                    and options.pack_format in {"7z", "cb7"}
                    and not archive_handler.seven_zip
                ):
                    raise RuntimeError("缺少 7-Zip，无法创建 .7z/.cb7 格式归档")
                namespace = _Namespace()
                for directory in inventory.directories:
                    namespace.add(directory, directory=True)
                for archive, (_prefix, directories) in inventory.archives.items():
                    for directory in directories:
                        archive_namespaces[archive].add(directory, directory=True)
                resources: dict[str, set[str]] = {}
                prepares: dict[tuple[str, str, str, int], int] = {}
                models = catalog()
                required_bytes = archive_bytes = snapshot_bytes = 0
                # 第一遍固定所有页面元信息和路由，不保留整本像素。
                for page in inventory.pages:
                    current_page = page
                    current_info = None
                    current_size = page.path.stat().st_size
                    control.checkpoint()
                    decoded = decode_page(page.path)
                    current_info = info = decoded.info
                    supported = decoded.pixels is not None
                    del decoded
                    effective_type = "bw" if info.grayscale else "color"
                    model_id = (
                        options.bw_model
                        if effective_type == "bw"
                        else options.color_model
                    )
                    network = (
                        options.color_network
                        or models[model_id].default_network(options.scale)
                        if effective_type == "color"
                        and model_id != "none"
                        and models[model_id].networks
                        else ""
                    )
                    process = supported and model_id != "none"
                    current_action = "upscale" if process else "copy"
                    relative = (
                        page.relative.with_suffix(".png") if process else page.relative
                    )
                    if page.member is None:
                        namespace.add(relative)
                    else:
                        archive_namespaces[page.source].add(
                            relative.relative_to(archives[page.source][1])
                        )
                    level = -1
                    if process:
                        level = models[model_id].denoise_for(
                            options.bw_denoise_level
                            if effective_type == "bw"
                            else options.color_denoise_level
                        )
                    planned.append(
                        _PlannedPage(
                            page,
                            info,
                            effective_type,
                            model_id,
                            network,
                            relative,
                            supported,
                            level,
                        )
                    )
                    if process:
                        weight = models[model_id].weight(
                            options.scale, info.input_size[1], network, level
                        )
                        resources.setdefault(model_id, set()).add(weight.id)
                        prepares.setdefault(
                            (model_id, weight.id, network, level), info.input_size[1]
                        )
                        snapshot_bytes += current_size
                        size = (
                            info.input_size[0]
                            * info.input_size[1]
                            * options.scale**2
                            * 4
                        )
                    else:
                        size = current_size
                    required_bytes += size
                    if page.member is not None:
                        archive_bytes += size
                for page in inventory.carried:
                    if page.member is None:
                        namespace.add(page.relative)
                    else:
                        archive_namespaces[page.source].add(
                            page.relative.relative_to(archives[page.source][1])
                        )
                        archive_bytes += page.path.stat().st_size
                    required_bytes += page.path.stat().st_size
                for destination, _stage_root in archives.values():
                    namespace.add(destination)
                if not planned and not inventory.carried and not archives:
                    raise ValueError("来源没有可处理图片或可携带的白名单文件")
                if report_name and report_dir is None:
                    namespace.add(Path(report_name))
                # 输入快照、推理结果、组装副本以及归档打包/复验均计入同卷峰值。
                output_required = (
                    snapshot_bytes + required_bytes * 2 + archive_bytes * 3
                )
                if (
                    shutil.disk_usage(target.parent).free
                    < output_required + 1024 * 1024
                ):
                    raise OSError(
                        f"目标空间不足：{target.parent}，至少需要 {output_required} 字节"
                    )
                inventory.verify()
                current_page = None
                current_info = None
                with contextlib.ExitStack() as lease_stack:
                    lease_stack.enter_context(
                        self.model_store.lease(
                            tuple(sorted(resources)), include_cli=device != "cpu"
                        )
                    )
                    lease_stack.callback(self.engine.release)
                    release_registered = True
                    for model_id, weights in resources.items():
                        control.checkpoint()
                        self.model_store.verify_files(model_id, tuple(sorted(weights)))
                    for (model_id, _weight_id, network, level), height in sorted(
                        prepares.items()
                    ):
                        control.checkpoint()
                        self.engine.prepare(
                            model_id,
                            scale=options.scale,
                            device=device,
                            height=height,
                            network=network,
                            denoise_level=level,
                        )
                    phase = "输入快照"
                    requests: list[PageRequest] = []
                    entries: dict[Path, _PlannedPage] = {}
                    # 所有待处理页先完整复制，再启动任何模型推理。
                    for index, entry in enumerate(planned):
                        if not entry.supported or entry.model_id == "none":
                            continue
                        current_page = page = entry.page
                        current_info = entry.info
                        current_size = page.path.stat().st_size
                        current_action = "upscale"
                        control.checkpoint()
                        if stamp(page.source) != page.snapshot:
                            raise RuntimeError(f"来源发生变化：{page.source}")
                        snapshot = workspace / "inputs" / str(index) / page.path.name
                        snapshot.parent.mkdir(parents=True)
                        self._copy(page.path, snapshot, control)
                        snapshots[snapshot] = stamp(snapshot)
                        if stamp(page.source) != page.snapshot:
                            raise RuntimeError(f"来源发生变化：{page.source}")
                        output = (
                            workspace / "results" / str(index) / entry.relative.name
                        )
                        output.parent.mkdir(parents=True)
                        requests.append(
                            PageRequest(
                                snapshot,
                                output,
                                entry.model_id,
                                options.scale,
                                entry.network,
                                entry.info,
                                source_stamp=snapshots[snapshot],
                                denoise_level=entry.denoise_level,
                            )
                        )
                        entries[output] = entry
                    inventory.verify()
                    verify_snapshots()
                    current_page = None
                    current_info = None
                    phase = "分组推理"
                    total = len(planned) + len(inventory.carried)
                    progress = 0
                    for group in group_page_requests(requests):
                        # close 必须先排空管道并等待 CLI 自然退出，之后才允许清理。
                        with contextlib.closing(
                            self.engine.process_batch(
                                group, device=device, control=control
                            )
                        ) as results:
                            for request in group:
                                entry = entries[request.target_png]
                                current_page = page = entry.page
                                current_info = entry.info
                                current_size = page.path.stat().st_size
                                current_action = "upscale"
                                control.checkpoint()
                                result = next(results)
                                if result.status != Status.SUCCEEDED:
                                    raise RuntimeError(
                                        result.error or f"高清化失败：{page.key}"
                                    )
                                with open_result_png(
                                    request.target_png,
                                    tuple(
                                        value * options.scale
                                        for value in entry.info.input_size
                                    ),
                                ):
                                    pass
                                if stamp(request.source) != snapshots[request.source]:
                                    raise RuntimeError(
                                        f"输入快照发生变化：{request.source}"
                                    )
                                if stamp(page.source) != page.snapshot:
                                    raise RuntimeError(f"来源发生变化：{page.source}")
                                result_snapshots[request.target_png] = stamp(
                                    request.target_png
                                )
                                record(
                                    page,
                                    entry.relative,
                                    request.target_png,
                                    entry.info.input_size,
                                    result.output_size,
                                    Status.SUCCEEDED,
                                    "",
                                    f"upscaled_{entry.effective_type}",
                                )
                                current_page = None
                                current_info = None
                                progress += 1
                                emit(
                                    TaskEvent(
                                        control.task_id,
                                        None,
                                        "upscale_page",
                                        f"{page.relative.as_posix()}：{Status.SUCCEEDED.value}，等待整批发布",
                                        progress,
                                        total,
                                        {
                                            "page_id": page.page_id,
                                            "detected_type": "bw"
                                            if entry.info.grayscale
                                            else "color",
                                            "effective_type": entry.effective_type,
                                            "model_id": entry.model_id,
                                            "network": entry.network,
                                            "revision": result.revision,
                                            "weight_id": result.weight_id,
                                            "input_size": entry.info.input_size,
                                            "output_size": result.output_size,
                                            "duration_ms": result.duration_ms,
                                            "result_path": request.target_png,
                                            "status": Status.SUCCEEDED,
                                            "error": "",
                                        },
                                    )
                                )
                            # 最后一次 yield 后仍需检查退出状态，不把晚到错误当成功。
                            try:
                                next(results)
                            except StopIteration:
                                pass
                            else:
                                raise RuntimeError("高清化批次返回了多余的页面结果")
                    control.checkpoint()
                    inventory.verify()
                    verify_snapshots()
                    phase = "结果组装"
                    assembly = workspace / "publish"
                    assembly.mkdir()
                    for entry in planned:
                        current_page = page = entry.page
                        current_info = entry.info
                        current_size = page.path.stat().st_size
                        processed = entry.supported and entry.model_id != "none"
                        current_action = "upscale" if processed else "copy"
                        control.checkpoint()
                        if stamp(page.source) != page.snapshot:
                            raise RuntimeError(f"来源发生变化：{page.source}")
                        _final_path, member = self._final_path(
                            target, page, entry.relative, archives
                        )
                        output = (
                            archive_roots[page.source] / member
                            if member is not None
                            else assembly / entry.relative
                        )
                        output.parent.mkdir(parents=True, exist_ok=True)
                        if processed:
                            self._copy(completed[page.key].output, output, control)
                            with open_result_png(
                                output,
                                tuple(
                                    value * options.scale
                                    for value in entry.info.input_size
                                ),
                            ):
                                pass
                        else:
                            self._copy(page.path, output, control)
                            status = (
                                Status.COPIED if entry.supported else Status.WARNING
                            )
                            error = "" if entry.supported else entry.info.reason
                            record(
                                page,
                                entry.relative,
                                output,
                                entry.info.input_size,
                                entry.info.input_size,
                                status,
                                error,
                                "copied_pages"
                                if entry.supported
                                else "retained_unsupported",
                            )
                            progress += 1
                            emit(
                                TaskEvent(
                                    control.task_id,
                                    None,
                                    "upscale_page",
                                    f"{page.relative.as_posix()}：{status.value}，等待整批发布",
                                    progress,
                                    total,
                                    {
                                        "page_id": page.page_id,
                                        "detected_type": "bw"
                                        if entry.info.grayscale
                                        else "color",
                                        "effective_type": entry.effective_type,
                                        "model_id": "none",
                                        "network": entry.network,
                                        "revision": "",
                                        "weight_id": "",
                                        "input_size": entry.info.input_size,
                                        "output_size": entry.info.input_size,
                                        "duration_ms": 0,
                                        "result_path": output,
                                        "status": status,
                                        "error": error,
                                    },
                                )
                            )
                        current_page = None
                        current_info = None
                    for page in inventory.carried:
                        current_page = page
                        current_info = None
                        current_action = "copy"
                        current_size = page.path.stat().st_size
                        control.checkpoint()
                        if stamp(page.source) != page.snapshot:
                            raise RuntimeError(f"来源发生变化：{page.source}")
                        _final_path, member = self._final_path(
                            target, page, page.relative, archives
                        )
                        output = (
                            archive_roots[page.source] / member
                            if member is not None
                            else assembly / page.relative
                        )
                        output.parent.mkdir(parents=True, exist_ok=True)
                        self._copy(page.path, output, control)
                        record(
                            page,
                            page.relative,
                            output,
                            (0, 0),
                            (0, 0),
                            Status.COPIED,
                            "",
                            "whitelist_copied",
                        )
                        current_page = None
                        progress += 1
                        emit(
                            TaskEvent(
                                control.task_id,
                                None,
                                "progress",
                                f"携带白名单文件：{page.relative.as_posix()}",
                                progress,
                                total,
                            )
                        )
                    phase = "归档处理"
                    for archive_index, (
                        archive_source,
                        (archive_relative, _prefix),
                    ) in enumerate(archives.items()):
                        current_archive = archive_source
                        control.checkpoint()
                        archive_root = archive_roots[archive_source]
                        archive_root.mkdir(parents=True, exist_ok=True)
                        for directory in inventory.archives[archive_source][1]:
                            (archive_root / directory).mkdir(
                                parents=True, exist_ok=True
                            )
                        package_root = workspace / "packages"
                        package_root.mkdir(exist_ok=True)
                        archive_output = (
                            package_root / f"{archive_index}.{options.pack_format}"
                        )
                        if not archive_handler.pack(
                            archive_root,
                            archive_output,
                            fmt=options.pack_format,
                            include_directories=True,
                            control=control,
                        ):
                            raise RuntimeError(f"归档重新打包失败：{archive_source}")
                        if (
                            not archive_output.is_file()
                            or not archive_output.stat().st_size
                        ):
                            raise RuntimeError(f"重新打包的归档为空：{archive_source}")
                        with tempfile.TemporaryDirectory(
                            prefix="upscale-verify-", dir=workspace
                        ) as verification:
                            restored = archive_handler.extract(
                                archive_output,
                                Path(verification),
                                unwrap_single_directory=False,
                                control=control,
                            )
                            expected = {
                                path.relative_to(archive_root): path
                                for path in archive_handler._iter_files(
                                    archive_root,
                                    include_directories=True,
                                    control=control,
                                )
                            }
                            actual = {
                                path.relative_to(restored.root): path
                                for path in archive_handler._iter_files(
                                    restored.root,
                                    include_directories=True,
                                    control=control,
                                )
                            }
                            if expected.keys() != actual.keys():
                                raise RuntimeError(
                                    f"重新打包的归档成员不完整：{archive_source}"
                                )
                            for name, original in expected.items():
                                control.checkpoint()
                                other = actual[name]
                                if original.is_dir() != other.is_dir() or (
                                    original.is_file()
                                    and not filecmp.cmp(original, other, shallow=False)
                                ):
                                    raise RuntimeError(
                                        f"重新打包的归档成员内容不一致：{archive_source}!/{name}"
                                    )
                        destination = assembly / archive_relative
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        self._copy(archive_output, destination, control)
                        current_archive = None
                    rows = natsorted(rows, key=lambda row: str(row.file))
                    ordered = natsorted(
                        completed.values(), key=lambda entry: entry.page.key
                    )
                    phase = "来源复核"
                    inventory.verify()
                    verify_snapshots()
                    # 并发占用目标时整目录改名发布，CSV 和 PathChange 同步重建。
                    while True:
                        candidate = available_directory(target_base)
                        if candidate != target:
                            for entry in ordered:
                                new_path = (
                                    candidate
                                    / entry.change.new_path.relative_to(target)
                                )
                                entry.row.output_path = new_path.as_posix() + (
                                    f"!/{entry.change.new_member}"
                                    if entry.change.new_member is not None
                                    else ""
                                )
                                completed[entry.page.key] = replace(
                                    entry,
                                    change=replace(entry.change, new_path=new_path),
                                )
                            target = candidate
                            ordered = natsorted(
                                completed.values(), key=lambda entry: entry.page.key
                            )
                        if report_name:
                            phase = "报告写入"
                            report_stage = workspace / report_name
                            write_report(report_stage, rows)
                            if report_dir is None:
                                self._copy(
                                    report_stage, assembly / report_name, control
                                )
                        phase = "发布前复核"
                        inventory.verify()
                        verify_snapshots()
                        phase = "结果发布"
                        try:
                            with control.commit_section():
                                _plain_path(target.parent)
                                publish_directory_no_replace(assembly, target)
                                published = target
                        except FileExistsError:
                            if report_dir is None and report_name:
                                (assembly / report_name).unlink()
                            continue
                        break
                    changes = [entry.change for entry in ordered]
                    if report_name and report_dir is None:
                        reports.append(target / report_name)
                    # 整目录已经提交；此后的取消不能撤销成功，也不能跳过外部报告。
                    if report_stage is not None and report_dir is not None:
                        phase = "报告发布"
                        reports.append(
                            self._publish_report(report_stage, report_dir, source)
                        )
                    outcome = "succeeded"
            except Exception as error:
                cancelled = isinstance(error, TaskCancelled) and published is None
                outcome = (
                    "partial"
                    if published is not None
                    else "cancelled"
                    if cancelled
                    else "failed"
                )
                failure = str(error) if cancelled else f"{phase}失败：{error}"
                issues.append(
                    Issue(
                        report_stage.as_posix()
                        if phase.startswith("报告") and report_stage is not None
                        else current_page.key
                        if current_page
                        else str(current_archive or source),
                        failure,
                    )
                )
                if published is None:
                    status = Status.CANCELLED if cancelled else Status.FAILED
                    if current_page is not None and current_page.key not in completed:
                        rows.append(
                            ConversionResult(
                                current_page.key,
                                current_size,
                                status=status,
                                error=failure,
                                action=current_action,
                            )
                        )
                        self._log_page(
                            source_root,
                            current_page,
                            current_info.input_size if current_info else (0, 0),
                            (0, 0),
                            status,
                            failure,
                        )
                    # 已完成数据只存在于恢复区，报告不得冒充已发布的完整结果。
                    for entry in completed.values():
                        entry.row.status = status
                        entry.row.output_path = None
                        entry.row.error = "；".join(
                            part
                            for part in (entry.row.error, f"整批未发布：{failure}")
                            if part
                        )
                    stats["failed"] = sum(row.status == Status.FAILED for row in rows)
                    if not cancelled and not stats["failed"]:
                        stats["failed"] = 1
                rows = natsorted(rows, key=lambda row: str(row.file))
                keep_workspace = workspace is not None and (
                    bool(snapshots)
                    or bool(completed)
                    or current_archive is not None
                    or phase.startswith("报告")
                )
                if keep_workspace and workspace is not None:
                    try:
                        # 自然序索引与 inputs/results 一一对应，归档成员仍绑定原包身份。
                        with (workspace / "recovery-pages.jsonl").open(
                            "w", encoding="utf-8"
                        ) as manifest:
                            for index, entry in enumerate(planned):
                                json.dump(
                                    {
                                        "source": entry.page.key,
                                        "relative": entry.relative.as_posix(),
                                        "input": (
                                            workspace
                                            / "inputs"
                                            / str(index)
                                            / entry.page.path.name
                                        ).as_posix()
                                        if entry.supported and entry.model_id != "none"
                                        else entry.page.path.as_posix(),
                                        "result": (
                                            workspace
                                            / "results"
                                            / str(index)
                                            / entry.relative.name
                                        ).as_posix()
                                        if entry.supported and entry.model_id != "none"
                                        else None,
                                        "model_id": entry.model_id,
                                        "network": entry.network,
                                        "scale": options.scale,
                                        "denoise_level": entry.denoise_level,
                                    },
                                    manifest,
                                    ensure_ascii=False,
                                )
                                manifest.write("\n")
                            for page in inventory.carried:
                                json.dump(
                                    {
                                        "source": page.key,
                                        "relative": page.relative.as_posix(),
                                        "input": page.path.as_posix(),
                                        "model_id": "none",
                                    },
                                    manifest,
                                    ensure_ascii=False,
                                )
                                manifest.write("\n")
                    except Exception as recovery_error:
                        issues.append(
                            Issue(str(workspace), f"恢复映射写入失败：{recovery_error}")
                        )
                    if (
                        report_name
                        and rows
                        and (cancelled or not phase.startswith("报告"))
                    ):
                        try:
                            report_stage = workspace / report_name
                            write_report(report_stage, rows)
                        except Exception as report_error:
                            issues.append(
                                Issue(
                                    str(report_stage),
                                    f"恢复报告写入失败：{report_error}",
                                )
                            )
                    issues.append(
                        Issue(
                            workspace.as_posix(),
                            "任务恢复区已保留（输入快照、推理结果及待发布内容）",
                        )
                    )
                if published is not None:
                    issues.append(
                        Issue(
                            published.as_posix(),
                            "结果目录已发布；外部报告失败不影响已发布数据",
                        )
                    )
            return OperationResult(
                outcome,
                tuple(issues),
                tuple(changes),
                tuple(reports),
                (published,) if published is not None else (),
                stats,
                tuple(rows),
            )
        finally:
            if not release_registered:
                self.engine.release()
            if inventory is not None and not keep_workspace:
                inventory.close()
            if workspace is not None and not keep_workspace:
                shutil.rmtree(workspace)
            self._log_summary(
                stats,
                started,
                outcome,
                sum(row.in_size for row in rows if row.status != Status.SKIPPED),
                sum(row.out_size for row in rows),
                published,
                reports,
            )
