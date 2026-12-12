"""两遍逐页高清化；散页直接输出，归档校验后单独发布，来源始终只读。"""

import contextlib
import copy
import filecmp
import logging
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from natsort import natsorted

from koma.config import GlobalConfig, is_upscale_device
from koma.core.archive import ArchiveHandler
from koma.core.file_safety import available_directory, move_no_replace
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
from koma.core.upscale.engine import PageInfo, PageRequest, UpscaleEngine, decode_page
from koma.core.upscale.models import ModelStore
from koma.core.upscale.png import open_result_png
from koma.core.upscale.source import (
    SourceInventory,
    SourcePage,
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


@dataclass(frozen=True)
class _PendingArchivePage:
    page: SourcePage
    row: ConversionResult
    change: PathChange
    input_size: tuple[int, int]
    output_size: tuple[int, int]
    category: str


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
    def _prepare_output_parent(target: Path, output: Path, created: list[Path]) -> None:
        """逐层创建普通目录，记录本次新建目录供终态清理空目录。"""
        _plain_path(target)
        relative = output.relative_to(target)
        parent = target
        for part in relative.parts[:-1]:
            parent = parent / part
            _plain_path(parent)
            try:
                parent.mkdir()
            except FileExistsError:
                if not parent.is_dir():
                    raise FileExistsError(f"输出路径被文件占用：{parent}") from None
            else:
                created.append(parent)
            _plain_path(parent)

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
        changes: list[PathChange] = []
        issues: list[Issue] = []
        reports: list[Path] = []
        created_directories: list[Path] = []
        pending_archives: dict[Path, list[_PendingArchivePage]] = {}
        workspace: Path | None = None
        inventory: SourceInventory | None = None
        published: Path | None = None
        report_stage: Path | None = None
        report_name = ""
        current_page: SourcePage | None = None
        current_info: PageInfo | None = None
        current_size = 0
        current_action = "copy"
        current_output: Path | None = None
        current_archive: Path | None = None
        phase = "预检"
        failure = ""
        keep_workspace = False
        release_registered = False

        def record(
            page: SourcePage,
            row: ConversionResult,
            change: PathChange,
            input_size: tuple[int, int],
            output_size: tuple[int, int],
            category: str,
        ) -> None:
            nonlocal published
            rows.append(row)
            if page.member is None:
                changes.append(change)
                stats[category] += 1
                published = target
                self._log_page(
                    source_root, page, input_size, output_size, row.status, row.error
                )
            else:
                pending_archives.setdefault(page.source, []).append(
                    _PendingArchivePage(
                        page, row, change, input_size, output_size, category
                    )
                )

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
                target = self._destination(source, target)
                temporary_root = Path(tempfile.gettempdir())
                if source.is_dir() and temporary_root.is_relative_to(source):
                    temporary_root = target.parent
                workspace = Path(
                    tempfile.mkdtemp(prefix="koma-upscale-", dir=temporary_root)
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
                prepares: dict[tuple[str, str, str], int] = {}
                models = catalog()
                required_bytes = archive_bytes = 0
                # 第一遍只保存判型、尺寸及来源身份，不保留整本像素。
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
                    planned.append(
                        _PlannedPage(
                            page,
                            info,
                            effective_type,
                            model_id,
                            network,
                            relative,
                            supported,
                        )
                    )
                    if process:
                        weight = models[model_id].weight(
                            options.scale, info.input_size[1], network=network
                        )
                        resources.setdefault(model_id, set()).add(weight.id)
                        prepares.setdefault(
                            (model_id, weight.id, network), info.input_size[1]
                        )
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
                # 散页只占输出卷；归档处理、重打包和复验另计临时卷。
                temporary_bytes = archive_bytes * 3
                same_volume = workspace.stat().st_dev == target.parent.stat().st_dev
                output_required = required_bytes + (
                    temporary_bytes if same_volume else 0
                )
                if (
                    shutil.disk_usage(target.parent).free
                    < output_required + 1024 * 1024
                ):
                    raise OSError(
                        f"目标空间不足：{target.parent}，至少需要 {output_required} 字节"
                    )
                if (
                    archives
                    and not same_volume
                    and (
                        shutil.disk_usage(workspace).free
                        < temporary_bytes + 1024 * 1024
                    )
                ):
                    raise OSError(
                        f"归档临时空间不足：{workspace}，至少需要 {temporary_bytes} 字节"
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
                    # 先释放 ORT/GPU 引用，再允许删除权重。
                    lease_stack.callback(self.engine.release)
                    release_registered = True
                    for model_id, weights in resources.items():
                        control.checkpoint()
                        self.model_store.verify_files(model_id, tuple(sorted(weights)))
                    for (model_id, _weight_id, network), height in sorted(
                        prepares.items()
                    ):
                        control.checkpoint()
                        self.engine.prepare(
                            model_id,
                            scale=options.scale,
                            device=device,
                            height=height,
                            network=network,
                        )
                    control.checkpoint()
                    target = available_directory(target, create=True)
                    created_directories.append(target)
                    _plain_path(target)
                    phase = "页面处理"
                    total = len(planned) + len(inventory.carried)
                    batch_stack = lease_stack.enter_context(contextlib.ExitStack())
                    batch_results = None
                    batch_remaining = 0
                    for index, entry in enumerate(planned, 1):
                        current_page = page = entry.page
                        current_info = entry.info
                        current_size = page.path.stat().st_size
                        processed = entry.supported and entry.model_id != "none"
                        current_action = "upscale" if processed else "copy"
                        control.checkpoint()
                        if stamp(page.source) != page.snapshot:
                            raise RuntimeError(f"来源发生变化：{page.source}")
                        final_path, final_member = self._final_path(
                            target, page, entry.relative, archives
                        )
                        output = (
                            archive_roots[page.source] / final_member
                            if final_member is not None
                            else final_path
                        )
                        if final_member is None:
                            self._prepare_output_parent(
                                target, output, created_directories
                            )
                        else:
                            output.parent.mkdir(parents=True, exist_ok=True)
                        input_size = output_size = entry.info.input_size
                        duration = 0
                        revision = weight_id = ""
                        if processed:
                            if batch_results is None:
                                requests = []
                                # 仅暂存连续四页的路径与元信息，不持有解码像素。
                                for upcoming in planned[index - 1 : index + 3]:
                                    if (
                                        not upcoming.supported
                                        or upcoming.model_id == "none"
                                    ):
                                        break
                                    control.checkpoint()
                                    if (
                                        stamp(upcoming.page.source)
                                        != upcoming.page.snapshot
                                    ):
                                        raise RuntimeError(
                                            f"来源发生变化：{upcoming.page.source}"
                                        )
                                    destination, member = self._final_path(
                                        target,
                                        upcoming.page,
                                        upcoming.relative,
                                        archives,
                                    )
                                    destination = (
                                        archive_roots[upcoming.page.source] / member
                                        if member is not None
                                        else destination
                                    )
                                    if member is None:
                                        self._prepare_output_parent(
                                            target, destination, created_directories
                                        )
                                    else:
                                        destination.parent.mkdir(
                                            parents=True, exist_ok=True
                                        )
                                    page_workspace = batch_stack.enter_context(
                                        tempfile.TemporaryDirectory(
                                            prefix=".koma-upscale-page-",
                                            dir=destination.parent,
                                        )
                                    )
                                    requests.append(
                                        PageRequest(
                                            upcoming.page.path,
                                            Path(page_workspace) / destination.name,
                                            upcoming.model_id,
                                            options.scale,
                                            upcoming.network,
                                            upcoming.info,
                                        )
                                    )
                                batch_results = self.engine.process_batch(
                                    tuple(requests), device=device, control=control
                                )
                                # 关闭生成器必须先于暂存清理，等待当前 CLI 自然结束。
                                batch_stack.callback(batch_results.close)
                                batch_remaining = len(requests)
                            result = next(batch_results)
                            batch_remaining -= 1
                            if result.status != Status.SUCCEEDED:
                                raise RuntimeError(
                                    result.error or f"高清化失败：{page.key}"
                                )
                            staged_output = requests[
                                len(requests) - batch_remaining - 1
                            ].target_png
                            with open_result_png(
                                staged_output,
                                tuple(value * options.scale for value in input_size),
                            ):
                                pass
                            control.checkpoint()
                            move_no_replace(staged_output, output)
                            current_output = output
                            if stamp(page.source) != page.snapshot:
                                raise RuntimeError(f"来源发生变化：{page.source}")
                            status, error = Status.SUCCEEDED, ""
                            revision, weight_id = result.revision, result.weight_id
                            output_size, duration = (
                                result.output_size,
                                result.duration_ms,
                            )
                            category = f"upscaled_{entry.effective_type}"
                        else:
                            self._copy(page.path, output, control)
                            current_output = output
                            status = (
                                Status.COPIED if entry.supported else Status.WARNING
                            )
                            error = "" if entry.supported else entry.info.reason
                            category = (
                                "copied_pages"
                                if entry.supported
                                else "retained_unsupported"
                            )
                        if stamp(page.source) != page.snapshot:
                            raise RuntimeError(f"来源发生变化：{page.source}")
                        record(
                            page,
                            ConversionResult(
                                page.key,
                                current_size,
                                output.stat().st_size,
                                status,
                                error,
                                final_path.as_posix() if final_member is None else None,
                                current_action,
                            ),
                            PathChange(
                                page.source,
                                final_path,
                                source_member=page.member,
                                new_member=final_member,
                            ),
                            input_size,
                            output_size,
                            category,
                        )
                        current_output = None
                        current_page = None
                        current_info = None
                        emit(
                            TaskEvent(
                                control.task_id,
                                None,
                                "upscale_page",
                                f"{page.relative.as_posix()}：{status.value}"
                                + (
                                    "，等待归档发布" if final_member is not None else ""
                                ),
                                index,
                                total,
                                {
                                    "page_id": page.page_id,
                                    "detected_type": "bw"
                                    if entry.info.grayscale
                                    else "color",
                                    "effective_type": entry.effective_type,
                                    "model_id": entry.model_id if processed else "none",
                                    "network": entry.network,
                                    "revision": revision,
                                    "weight_id": weight_id,
                                    "input_size": input_size,
                                    "output_size": output_size,
                                    "duration_ms": duration,
                                    "result_path": final_path
                                    if final_member is None
                                    else None,
                                    "status": status,
                                    "error": error,
                                },
                            )
                        )
                        if batch_results is not None and batch_remaining == 0:
                            # 最后一次 yield 后仍需等待进程并检查退出状态。
                            try:
                                next(batch_results)
                            except StopIteration:
                                pass
                            else:
                                raise RuntimeError("高清化批次返回了多余的页面结果")
                            batch_stack.close()
                            batch_results = None
                    for index, page in enumerate(inventory.carried, len(planned) + 1):
                        current_page = page
                        current_action = "copy"
                        current_size = page.path.stat().st_size
                        control.checkpoint()
                        if stamp(page.source) != page.snapshot:
                            raise RuntimeError(f"来源发生变化：{page.source}")
                        final_path, final_member = self._final_path(
                            target, page, page.relative, archives
                        )
                        output = (
                            archive_roots[page.source] / final_member
                            if final_member is not None
                            else final_path
                        )
                        if final_member is None:
                            self._prepare_output_parent(
                                target, output, created_directories
                            )
                        else:
                            output.parent.mkdir(parents=True, exist_ok=True)
                        self._copy(page.path, output, control)
                        current_output = output
                        if stamp(page.source) != page.snapshot:
                            raise RuntimeError(f"来源发生变化：{page.source}")
                        record(
                            page,
                            ConversionResult(
                                page.key,
                                current_size,
                                output.stat().st_size,
                                Status.COPIED,
                                "",
                                final_path.as_posix() if final_member is None else None,
                                "copy",
                            ),
                            PathChange(
                                page.source,
                                final_path,
                                source_member=page.member,
                                new_member=final_member,
                            ),
                            (0, 0),
                            (0, 0),
                            "whitelist_copied",
                        )
                        current_output = None
                        current_page = None
                        emit(
                            TaskEvent(
                                control.task_id,
                                None,
                                "progress",
                                f"携带白名单文件：{page.relative.as_posix()}",
                                index,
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
                        destination = target / archive_relative
                        self._prepare_output_parent(
                            target, destination, created_directories
                        )
                        with contextlib.ExitStack() as publication:
                            local_archive = archive_output
                            if (
                                archive_output.stat().st_dev
                                != destination.parent.stat().st_dev
                            ):
                                folder = publication.enter_context(
                                    tempfile.TemporaryDirectory(
                                        prefix=".koma-upscale-publish-",
                                        dir=destination.parent,
                                    )
                                )
                                local_archive = Path(folder) / destination.name
                                self._copy(archive_output, local_archive, control)
                            inventory.verify()
                            with control.commit_section():
                                move_no_replace(local_archive, destination)
                                published = target
                                for entry in pending_archives.pop(archive_source, ()):
                                    entry.row.output_path = f"{destination.as_posix()}!/{entry.change.new_member}"
                                    changes.append(entry.change)
                                    stats[entry.category] += 1
                                    self._log_page(
                                        source_root,
                                        entry.page,
                                        entry.input_size,
                                        entry.output_size,
                                        entry.row.status,
                                        entry.row.error,
                                    )
                        shutil.rmtree(archive_root)
                        current_archive = None
                    rows = natsorted(rows, key=lambda row: str(row.file))
                    if report_name:
                        phase = "报告写入"
                        report_stage = workspace / report_name
                        write_report(report_stage, rows)
                    phase = "来源复核"
                    control.checkpoint()
                    inventory.verify()
                    with control.commit_section():
                        if report_stage is not None:
                            phase = "报告发布"
                            reports.append(
                                self._publish_report(
                                    report_stage,
                                    report_dir if report_dir is not None else target,
                                    source,
                                )
                            )
                            if report_dir is None:
                                published = target
                    outcome = "succeeded"
            except Exception as error:
                cancelled = isinstance(error, TaskCancelled)
                outcome = (
                    "cancelled" if cancelled else "partial" if published else "failed"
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
                if current_output is not None:
                    try:
                        _plain_path(current_output)
                        current_output.unlink()
                    except (OSError, ValueError) as cleanup_error:
                        issues.append(
                            Issue(str(current_output), f"残页清理失败：{cleanup_error}")
                        )
                if current_page is not None:
                    status = Status.CANCELLED if cancelled else Status.FAILED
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
                keep_workspace = (
                    bool(pending_archives)
                    or current_archive is not None
                    or phase.startswith("报告")
                )
                for entries in pending_archives.values():
                    for entry in entries:
                        entry.row.status = (
                            Status.CANCELLED if cancelled else Status.FAILED
                        )
                        entry.row.error = "；".join(
                            part
                            for part in (entry.row.error, f"归档成员未发布：{failure}")
                            if part
                        )
                        entry.row.output_path = None
                        entry.row.out_size = 0
                        self._log_page(
                            source_root,
                            entry.page,
                            entry.input_size,
                            (0, 0),
                            entry.row.status,
                            entry.row.error,
                        )
                stats["failed"] = sum(row.status == Status.FAILED for row in rows)
                if (
                    not cancelled
                    and not stats["failed"]
                    and not phase.startswith("报告")
                ):
                    stats["failed"] = 1
                rows = natsorted(rows, key=lambda row: str(row.file))
                # 取消后仍写出已知结果；不再通过 checkpoint 丢掉已完成散页的报告。
                if (
                    report_name
                    and workspace is not None
                    and rows
                    and created_directories
                    and not phase.startswith("报告")
                ):
                    report_stage = workspace / report_name
                    try:
                        write_report(report_stage, rows)
                        report = self._publish_report(
                            report_stage,
                            report_dir if report_dir is not None else target,
                            source,
                        )
                        reports.append(report)
                        if report_dir is None:
                            published = target
                    except Exception as report_error:
                        keep_workspace = True
                        issues.append(
                            Issue(
                                str(report_stage), f"报告生成或发布失败：{report_error}"
                            )
                        )
                if published is not None:
                    issues.append(
                        Issue(published.as_posix(), "已完成结果保留在输出目录中")
                    )
                if keep_workspace and workspace is not None:
                    issues.append(Issue(workspace.as_posix(), "归档或报告恢复区已保留"))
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
            if inventory is not None:
                inventory.close()
            if workspace is not None and not keep_workspace:
                shutil.rmtree(workspace)
            # 只尝试移除本次创建且仍为空的普通目录，绝不递归删除输出。
            for directory in reversed(created_directories):
                with contextlib.suppress(OSError, ValueError):
                    _plain_path(directory)
                    directory.rmdir()
            self._log_summary(
                stats,
                started,
                outcome,
                sum(row.in_size for row in rows if row.status != Status.SKIPPED),
                sum(row.out_size for row in rows),
                published,
                reports,
            )
