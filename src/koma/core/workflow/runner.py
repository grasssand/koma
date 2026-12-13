"""源只读快照、串行节点、安全发布与单一 CSV 结果报告。"""

import copy
import importlib.util
import os
import re
import shutil
import stat
import sys
import time
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from natsort import natsorted

from koma.config import GlobalConfig, is_upscale_device
from koma.core.archive import ArchiveHandler
from koma.core.cleanup import delete_owned_path
from koma.core.command_generator import CommandGenerator
from koma.core.deduplicator import Deduplicator
from koma.core.file_safety import (
    available_directory,
    move_no_replace,
    output_directory,
    probe_directory_publication,
    publish_directory_no_replace,
    validate_prefix,
)
from koma.core.operation_models import (
    BindOptions,
    CleanOptions,
    ConvertOptions,
    DedupeOptions,
    RenameOptions,
    UpscaleOptions,
    validate_options,
)
from koma.core.report import write_report
from koma.core.results import ConversionResult, Status, conversion_status
from koma.core.task import (
    Issue,
    PathChange,
    RunResult,
    TaskCancelled,
    TaskControl,
    TaskEvent,
)
from koma.core.workflow.execution import NodeExecutionError, WorkflowExecution
from koma.core.workflow.input import SourceEntry, archive_size
from koma.core.workflow.model import (
    Dataset,
    ValidationIssue,
    WorkflowDefinition,
    WorkflowNode,
    validate_node_structure,
    validate_structure,
)
from koma.core.workflow.nodes import validate_ffmpeg_params
from koma.core.workflow.storage import ensure_space


def _stamp(path: Path) -> tuple[int, int, int, int]:
    value = path.lstat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _no_links(path: Path) -> None:
    for item in (path, *path.parents):
        if item.is_symlink() or item.is_junction():
            raise ValueError(f"路径不能经过符号链接或 junction: {item}")


def _manifest(root: Path, control: TaskControl | None = None) -> list[SourceEntry]:
    result = []

    def visit(path: Path):
        if control:
            control.checkpoint()
        value = path.lstat()
        if (
            path.is_symlink()
            or path.is_junction()
            or not (stat.S_ISREG(value.st_mode) or stat.S_ISDIR(value.st_mode))
        ):
            raise ValueError(f"输入含链接或非普通文件: {path}")
        if not os.access(path, os.R_OK):
            raise PermissionError(f"输入不可读: {path}")
        directory = stat.S_ISDIR(value.st_mode)
        result.append(
            SourceEntry(
                path.relative_to(root).as_posix(),
                directory,
                (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns),
            )
        )
        if directory:
            with os.scandir(path) as entries:
                children = natsorted(list(entries), key=lambda entry: entry.name)
            for entry in children:
                visit(Path(entry.path))

    visit(root)
    return result


class WorkflowRunner:
    def __init__(self, config: GlobalConfig):
        self.config = config
        self._owned: dict[Path, tuple[int, int]] = {}

    def validate(self, definition: WorkflowDefinition) -> list[ValidationIssue]:
        return self._validate(definition, copy.deepcopy(self.config))

    def _validate(
        self, definition: WorkflowDefinition, config: GlobalConfig
    ) -> list[ValidationIssue]:
        issues = []
        try:
            validate_structure(definition)
        except (ValueError, TypeError, AttributeError) as error:
            for node in getattr(definition, "nodes", ()):
                if not isinstance(node, WorkflowNode):
                    continue
                try:
                    validate_node_structure(node)
                except (ValueError, TypeError) as node_error:
                    field = (
                        "kind"
                        if str(node_error).startswith("未知节点类型")
                        else str(node_error).split(":", 1)[0].split(".")[-1]
                    )
                    return [ValidationIssue(node.id, field, str(node_error))]
            return [ValidationIssue(None, "definition", str(error))]
        source = None
        output = None
        manifest = []
        input_node, output_node = definition.nodes[0], definition.nodes[-1]
        try:
            if not input_node.params["path"]:
                raise ValueError("请选择输入文件夹")
            raw = Path(input_node.params["path"]).expanduser()
            _no_links(raw)
            source = raw.resolve(strict=True)
            if not source.is_dir():
                raise ValueError("输入必须是文件夹")
            manifest = _manifest(source)
            if len(manifest) < 2:
                raise ValueError("输入文件夹不能为空")
        except (OSError, ValueError) as error:
            issues.append(ValidationIssue(input_node.id, "path", str(error)))
        try:
            output_dir = output_node.params["output_dir"]
            if not output_dir and source is None:
                raise ValueError("自动输出位置需要有效的输入目录")
            raw = (
                Path(output_dir).expanduser()
                if output_dir
                else output_directory(
                    f"工作流-{definition.name.strip()}", source, unique=False
                )
            )
            _no_links(raw)
            output = raw.resolve(strict=False)
            ancestor = output.parent
            while not ancestor.exists():
                ancestor = ancestor.parent
            if not ancestor.is_dir() or not os.access(ancestor, os.W_OK):
                raise ValueError("输出目录的父级不可写或其祖先不是目录")
            if source is not None and output.is_relative_to(source):
                raise ValueError("输出目录不能是输入目录本身或其子目录")
        except (OSError, ValueError) as error:
            issues.append(ValidationIssue(output_node.id, "output_dir", str(error)))
        if source is not None:
            workflow_path = config.config_dir / "workflows"
            if workflow_path.resolve(strict=False).is_relative_to(source):
                issues.append(
                    ValidationIssue(None, "config_dir", "工作流定义不得位于输入树内")
                )
        if any(node.kind == "dedupe" for node in definition.nodes):
            try:
                re.compile(config.deduplicator.comic_dir_regex)
            except re.error as error:
                issues.append(
                    ValidationIssue(None, "deduplicator.comic_dir_regex", str(error))
                )
        for node in definition.nodes[1:-1]:
            try:
                input_params = definition.nodes[0].params
                params = node.params
                if node.kind == "scan_clean":
                    options = CleanOptions(
                        enable_ad_scan=params["enable_ad_scan"],
                        enable_custom_ad_scan=(
                            params["enable_ad_scan"] and params["enable_custom_ad_scan"]
                        ),
                        custom_ad_dir=str(config.custom_ad_dir),
                        include_archives=input_params["include_archives"],
                        cleanup_policy="auto",
                    )
                elif node.kind == "rename":
                    options = RenameOptions(
                        **{
                            **params,
                            "include_archives": input_params["include_archives"],
                        }
                    )
                elif node.kind == "convert":
                    options = ConvertOptions(
                        **{
                            **params,
                            "include_archives": input_params["include_archives"],
                            "preserve_whitelist": input_params["preserve_whitelist"],
                        }
                    )
                elif node.kind == "upscale":
                    options = UpscaleOptions(
                        bw_model=params["bw_model"],
                        color_model=params["color_model"],
                        color_network=params["color_network"],
                        bw_denoise_level=params["bw_denoise_level"],
                        color_denoise_level=params["color_denoise_level"],
                        scale=params["scale"],
                        include_archives=input_params["include_archives"],
                        preserve_whitelist=input_params["preserve_whitelist"],
                        export_csv=False,
                    )
                elif node.kind == "bind":
                    options = BindOptions(
                        **{
                            **params,
                            "preserve_whitelist": input_params["preserve_whitelist"],
                        }
                    )
                elif node.kind == "dedupe":
                    options = DedupeOptions(**params, policy="keep_newest")
                else:
                    issues.append(ValidationIssue(node.id, "kind", "未知节点类型"))
                    continue
                for field_name in ("prefix", "custom_ext"):
                    value = params.get(field_name, "")
                    if value:
                        try:
                            validate_prefix(value)
                        except ValueError as error:
                            raise ValueError(f"{field_name}: {error}") from error
                validate_options(options)
                if node.kind == "upscale":
                    from koma.core.upscale.models import ModelStore

                    store = ModelStore(config.config_dir)
                    for field in ("bw_model", "color_model"):
                        model_id = params[field]
                        if model_id == "none":
                            continue
                        model_status = store.status(model_id)
                        if model_status.state not in {"ready", "in_use"}:
                            issues.append(
                                ValidationIssue(
                                    node.id,
                                    field,
                                    model_status.message or "所选高清化模型未就绪",
                                )
                            )
                if node.kind == "convert":
                    validate_ffmpeg_params(options.custom_params)
                    if options.custom_params and not options.custom_ext:
                        raise ValueError("custom_ext: 高级编码参数必须显式指定扩展名")
                    if options.custom_ext and not options.custom_ext.startswith("."):
                        raise ValueError("custom_ext: 扩展名必须以点开头")
                    CommandGenerator(
                        options.format,
                        options.quality,
                        options.lossless,
                        options.custom_params,
                        options.custom_ext,
                        webp_compression_level=options.webp_compression_level,
                        webp_preset=options.webp_preset,
                    )
                if node.kind == "dedupe" and options.mode == "cover":
                    if importlib.util.find_spec("onnxruntime") is None:
                        raise ValueError("mode: 未安装 ONNX Runtime")
                    base = (
                        Path(sys._MEIPASS) / "koma"
                        if getattr(sys, "frozen", False)
                        else Path(__file__).resolve().parents[2]
                    )
                    model = (
                        base
                        / "resources"
                        / "onnx"
                        / "mobilenet"
                        / "mobilenet_v3_small_features.onnx"
                    )
                    if (
                        not model.is_file()
                        or not model.with_suffix(".onnx.data").is_file()
                    ):
                        raise ValueError("mode: 封面模型或外部权重缺失")
            except (OSError, ValueError, TypeError) as error:
                message = str(error)
                field = (
                    message.split(":", 1)[0]
                    if ":" in message and message.split(":", 1)[0] in node.params
                    else "params"
                )
                if node.params.get("start_index", 0) < 0:
                    field = "start_index"
                if "quality" in node.params and not 1 <= node.params["quality"] <= 100:
                    field = "quality"
                issues.append(ValidationIssue(node.id, field, message))
        try:
            handler = ArchiveHandler(config.extensions)
            needs_extract = definition.nodes[0].params["include_archives"]
            needs_7z = needs_extract and any(
                not entry.directory
                and Path(entry.relative).suffix.lower()
                in config.extensions.archive - {".zip", ".cbz"}
                for entry in manifest
            )
            if output_node.params["archive_mode"] == "pack" and output_node.params[
                "pack_format"
            ] in {"7z", "cb7"}:
                needs_7z = True
            if needs_7z and not handler.seven_zip:
                issues.append(
                    ValidationIssue(
                        None, "dependencies.7z", "当前链需要 7-Zip，但未找到可执行文件"
                    )
                )
        except (OSError, ValueError) as error:
            issues.append(ValidationIssue(None, "dependencies", str(error)))
        return issues

    def _prepare_upscale(
        self,
        definition: WorkflowDefinition,
        config: GlobalConfig,
        resources: ExitStack,
        control: TaskControl,
    ) -> list[ValidationIssue]:
        """复制来源前占用、验权重并准备实际后端；全程不下载资源。"""
        nodes = [node for node in definition.nodes if node.kind == "upscale"]
        if not nodes:
            return []
        from koma.core.upscale.cli import CliBackend
        from koma.core.upscale.engine import UpscaleEngine
        from koma.core.upscale.models import ModelStore

        store = ModelStore(config.config_dir)
        engine = UpscaleEngine(store.root, cli_backend=CliBackend(config.config_dir))
        leased = set()
        prepared = set()
        try:
            for node in nodes:
                device = node.params["device"]
                if not is_upscale_device(device):
                    return [ValidationIssue(node.id, "device", "运行设备参数无效")]
                for route in ("bw", "color"):
                    field = f"{route}_model"
                    model_id = node.params[field]
                    if model_id == "none":
                        continue
                    control.checkpoint()
                    try:
                        lease_key = (model_id, device != "cpu")
                        if lease_key not in leased:
                            resources.enter_context(
                                store.lease((model_id,), include_cli=device != "cpu")
                            )
                            leased.add(lease_key)
                        model = store.catalog()[model_id]
                        network = (
                            node.params["color_network"]
                            or model.default_network(node.params["scale"])
                            if route == "color" and model.networks
                            else ""
                        )
                        level = model.denoise_for(node.params[f"{route}_denoise_level"])
                        key = model_id, node.params["scale"], network, device, level
                        if key in prepared:
                            continue
                        first = model.weight(node.params["scale"], 1, network, level)
                        # 仅按页高分档的模型需预检多个权重，NCNN 参数文件由模型库配对。
                        weights = (first,)
                        if first.height_max is not None:
                            weights = tuple(
                                weight
                                for weight in model.weights
                                if weight.scale == first.scale
                                and weight.network == first.network
                            )
                        store.verify_files(
                            model_id, tuple(weight.id for weight in weights)
                        )
                        height = 1
                        for weight in weights:
                            engine.prepare(
                                model_id,
                                scale=node.params["scale"],
                                device=device,
                                height=height,
                                network=network,
                                denoise_level=level,
                            )
                            height = (
                                (weight.height_max + 1) if weight.height_max else height
                            )
                        prepared.add(key)
                    except (OSError, ValueError, RuntimeError, ImportError) as error:
                        return [ValidationIssue(node.id, field, str(error))]
            return []
        finally:
            # 预检会话不带入节点；lease 则一直持有到工作流终态。
            engine.release()

    def _assert_owned(self, run_dir: Path) -> None:
        _no_links(run_dir)
        value = run_dir.stat()
        if self._owned.get(run_dir) != (value.st_dev, value.st_ino):
            raise RuntimeError(f"运行目录所有权已变化，停止写入/发布: {run_dir}")

    def _report_rows(
        self,
        dataset: Dataset | None,
        source_sizes: dict[str, int],
        output_root: Path,
        work_root: Path,
        control: TaskControl,
        *,
        config: GlobalConfig,
        committed: bool,
        status: str,
        error: str,
        converted_sources: set[str],
        emit: Callable[[TaskEvent], None],
        conversion_results: tuple[ConversionResult, ...] = (),
    ) -> list[ConversionResult]:
        mapped: dict[str, list[tuple[str, int]]] = {}

        def add_output(source: str, path: str, size: int) -> None:
            outputs = mapped.setdefault(source, [])
            if all(existing != path for existing, _ in outputs):
                outputs.append((path, size))

        if committed and dataset is not None:
            handler = ArchiveHandler(config.extensions)
            scratch = work_root / "_report"
            scratch.mkdir(parents=True, exist_ok=True)
            for path in handler._iter_files(dataset.root, control=control):
                control.checkpoint()
                relative = path.relative_to(dataset.root).as_posix()
                member_origins = dataset.archive_origins.get(relative)
                if member_origins:
                    declared_size = archive_size(path, handler, control)
                    if declared_size is not None:
                        ensure_space(scratch, declared_size, control, emit)
                    extracted = handler.extract(
                        path,
                        scratch,
                        unwrap_single_directory=False,
                        control=control,
                    )
                    try:
                        for member, origin in member_origins.items():
                            control.checkpoint()
                            actual = extracted.members.get(member)
                            if actual is None or not actual.is_file():
                                raise RuntimeError(
                                    f"报告归档成员失联: {path}!/{member}"
                                )
                            member_path = f"{output_root / relative}!/{member}"
                            for source in origin.source_paths:
                                add_output(source, member_path, actual.stat().st_size)
                    finally:
                        if extracted.workspace is not None:
                            shutil.rmtree(extracted.workspace)
                    continue
                origin = dataset.origins.get(relative)
                if origin is None:
                    raise RuntimeError(f"报告产物缺少来源映射: {relative}")
                for source in origin.source_paths:
                    add_output(source, str(output_root / relative), path.stat().st_size)

        messages_by_source: dict[str, list[str]] = {}
        exceptional_status = {}
        upscaled_sources = set()
        copied_sources = set()
        priority = {Status.WARNING: 1, Status.CANCELLED: 2, Status.FAILED: 3}
        for page in conversion_results:
            source = str(page.file)
            if page.action == "upscale" and page.status == Status.SUCCEEDED:
                upscaled_sources.add(source)
            elif (
                not page.action
                and source in converted_sources
                and page.status != Status.COPIED
            ):
                upscaled_sources.discard(source)
            elif page.action == "copy":
                copied_sources.add(source)
            if page.status in priority and source in mapped:
                previous = exceptional_status.get(source)
                if previous is None or priority[page.status] > priority[previous]:
                    exceptional_status[source] = page.status
                messages_by_source.setdefault(source, []).append(page.error)
        error_text = {
            source: "\n".join(dict.fromkeys(messages))
            for source, messages in messages_by_source.items()
        }
        volume_sources = converted_sources - upscaled_sources

        archive_suffixes = {suffix.casefold() for suffix in config.extensions.archive}
        rows = []
        for source in natsorted(source_sizes):
            # 容器仅作为输入载体；CSV 与任务统计始终按包内成员列行。
            if (
                "!/" not in source
                and Path(source).suffix.casefold() in archive_suffixes
            ):
                continue
            original_size = source_sizes[source]
            outputs = mapped.get(source, ())
            if not committed:
                row_status = (
                    Status.CANCELLED if status == "cancelled" else Status.FAILED
                )
                new_path = ""
                new_size = 0
                row_error = error
            elif outputs:
                new_path = "; ".join(path for path, _ in outputs)
                new_size = sum(size for _, size in outputs)
                row_status = (
                    exceptional_status[source]
                    if source in exceptional_status
                    else conversion_status(original_size, new_size)
                    if source in volume_sources
                    else Status.SUCCEEDED
                    if source in upscaled_sources
                    else Status.COPIED
                )
                row_error = error_text.get(source, "")
            else:
                new_path = ""
                new_size = 0
                row_status = Status.DELETED
                row_error = ""
            rows.append(
                ConversionResult(
                    file=source,
                    output_path=new_path,
                    in_size=original_size,
                    out_size=new_size,
                    status=row_status,
                    error=row_error,
                    action=(
                        "upscale"
                        if committed
                        and source in upscaled_sources
                        and source not in volume_sources
                        else "copy"
                        if committed
                        and source in copied_sources
                        and source not in volume_sources
                        else ""
                    ),
                )
            )
        return rows

    def run(
        self,
        definition: WorkflowDefinition,
        *,
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
    ) -> RunResult:
        definition = copy.deepcopy(definition)
        config = copy.deepcopy(self.config)
        run_id = uuid.uuid4().hex
        output_node = definition.nodes[-1]
        source = Path(definition.nodes[0].params.get("path") or ".")
        source = source.expanduser().absolute()
        output_dir = output_node.params.get("output_dir")
        run_dir = (
            Path(output_dir).expanduser().absolute()
            if output_dir
            else output_directory(
                f"工作流-{definition.name.strip()}", source, unique=False
            )
        )
        report_name = f"workflow_report_{int(time.time())}_{run_id[:8]}.csv"
        report_path = run_dir / report_name
        validation = self._validate(definition, config)
        if validation:
            return RunResult(
                "failed",
                run_id,
                None,
                report_path,
                issues=tuple(Issue(issue.field, issue.message) for issue in validation),
            )
        resources = ExitStack()
        try:
            resource_issues = self._prepare_upscale(
                definition, config, resources, control
            )
        except TaskCancelled:
            resources.close()
            return RunResult("cancelled", run_id, None, report_path)
        except Exception:
            resources.close()
            raise
        if resource_issues:
            resources.close()
            return RunResult(
                "failed",
                run_id,
                None,
                report_path,
                issues=tuple(
                    Issue(issue.field, issue.message) for issue in resource_issues
                ),
            )

        manifest: list[SourceEntry] = []
        initial_sizes: dict[str, int] = {}
        work = None
        created_run_dir = False
        dataset = None
        results = {}
        problems = []
        converted_sources: set[str] = set()
        report_rows = None
        staged_report: Path | None = None
        committed = False
        status = "failed"

        def emit_state(node: WorkflowNode, state: str, message: str) -> None:
            emit(
                TaskEvent(
                    control.task_id,
                    node.id,
                    "state",
                    message,
                    payload=state,
                )
            )

        def stage_report(rows: list[ConversionResult]) -> Path:
            staged = run_dir / f".workflow-report-{uuid.uuid4().hex}"
            self._assert_owned(run_dir)
            _no_links(staged)
            write_report(staged, rows)
            self._assert_owned(run_dir)
            return staged

        def publish_report(staged: Path) -> None:
            self._assert_owned(run_dir)
            _no_links(staged)
            self._assert_owned(report_path.parent)
            _no_links(report_path)
            move_no_replace(staged, report_path)

        try:
            control.checkpoint()
            source = source.resolve(strict=True)
            if not output_dir:
                run_dir = output_directory(
                    f"工作流-{definition.name.strip()}", source, unique=False
                )
            _no_links(run_dir)
            run_dir = run_dir.resolve(strict=False)
            parent = run_dir.parent
            parent.mkdir(parents=True, exist_ok=True)
            _no_links(parent)
            probe_directory_publication(parent)
            if run_dir.is_relative_to(source):
                raise ValueError("运行目录不能位于输入目录内")
            output_root = available_directory(run_dir)
            # 独占暂存根从创建起保持原路径，避免最终整体改名时被 Windows 占用。
            run_dir = parent / f".koma-workflow-{run_id}"
            run_dir.mkdir()
            identity = run_dir.stat()
            self._owned[run_dir] = (identity.st_dev, identity.st_ino)
            created_run_dir = True
            report_path = run_dir / report_name
            work = run_dir / ".work"
            work.mkdir()

            manifest = _manifest(source, control)
            initial_sizes.update(
                {
                    str(source / entry.relative): entry.stamp[2]
                    for entry in manifest
                    if not entry.directory
                }
            )

            prepared = None
            if any(
                node.kind == "dedupe" and node.params["mode"] == "cover"
                for node in definition.nodes
            ):
                # 功能节点只读取已规范化目录，封面模型在处理来源前准备。
                extensions = replace(config.extensions, archive=set(), document=set())
                prepared = Deduplicator(extensions, config.deduplicator)
                prepared._init_onnx()

            execution = WorkflowExecution(
                config,
                run_dir,
                control,
                emit,
                lambda: self._assert_owned(run_dir),
                results,
                initial_sizes,
                converted_sources,
                prepared,
            )
            dataset = execution.run(definition, source, manifest)
            # 惰性装入后再次核对整棵来源树，未装入条目也不得悄然变化。
            if _manifest(source, control) != manifest:
                raise RuntimeError("输入树在运行期间发生变化，未发布任何结果")
            current = output_node
            output_result = results[current.id]
            original_dataset_root = dataset.root
            report_stem = Path(report_name).stem
            report_index = 2
            while (dataset.root / report_name).exists():
                report_name = f"{report_stem} ({report_index}).csv"
                report_index += 1
            report_path = run_dir / report_name
            report_rows = self._report_rows(
                dataset,
                dataset.source_sizes,
                output_root,
                work,
                control,
                config=config,
                committed=True,
                status="succeeded",
                error="",
                converted_sources=converted_sources,
                conversion_results=tuple(
                    converted
                    for node_result in results.values()
                    for converted in node_result.conversion_results
                ),
                emit=emit,
            )
            report_stage = stage_report(report_rows)
            staged_report = report_stage
            control.checkpoint()
            self._assert_owned(run_dir)
            with control.commit_section():
                self._assert_owned(run_dir)
                if any(
                    child not in (work, report_stage) for child in run_dir.iterdir()
                ):
                    raise FileExistsError(
                        f"运行目录出现额外内容，未发布或移动: {run_dir}"
                    )
                # 只原子发布已完成的数据集；暂存根不移动，失败副本仍在独占目录内。
                for attempt in range(4):
                    self._assert_owned(run_dir)
                    _no_links(dataset.root)
                    _no_links(output_root)
                    try:
                        publish_directory_no_replace(dataset.root, output_root)
                        break
                    except PermissionError as error:
                        if getattr(error, "winerror", None) not in {5, 32, 33}:
                            raise
                        if output_root.exists():
                            raise FileExistsError(
                                f"发布目标已存在，未覆盖: {output_root}"
                            ) from error
                        if attempt == 3:
                            raise RuntimeError(
                                f"Windows 拒绝发布结果（目录或其中的文件被占用，或权限不足）。"
                                f"未覆盖任何目录；处理后的副本保留在 {dataset.root}。原始错误: {error}"
                            ) from error
                        control.wait_retry(1.0 * 2**attempt)
                identity = output_root.stat()
                self._owned[output_root] = (identity.st_dev, identity.st_ino)
                committed = True
                report_path = output_root / report_name
                try:
                    publish_report(report_stage)
                    staged_report = None
                except (OSError, ValueError, RuntimeError) as error:
                    problems.append(
                        Issue(str(report_path), f"发布 CSV 报告失败: {error}")
                    )
                    status = "partial"
            if committed:
                output_changes = tuple(
                    PathChange(
                        change.old_path,
                        output_root
                        / change.new_path.relative_to(original_dataset_root),
                        change.source_member,
                    )
                    for change in output_result.path_changes
                )
                results[current.id] = replace(
                    output_result,
                    path_changes=output_changes,
                    published_paths=(
                        output_root,
                        *dict.fromkeys(change.new_path for change in output_changes),
                    ),
                )
                if status != "partial":
                    status = "succeeded"
                try:
                    control.checkpoint()
                except TaskCancelled:
                    problems.append(
                        Issue(None, "结果已经提交；晚到的取消不会撤销已发布结果")
                    )
                try:
                    delete_owned_path(work, run_dir)
                except OSError as error:
                    problems.append(Issue(str(work), f"清理临时工作区失败: {error}"))
                    status = "partial"
                emit_state(current, "succeeded", "结果与 CSV 报告已安全发布")
        except NodeExecutionError as error:
            status = error.result.status
            problems.extend(error.result.issues)
        except TaskCancelled:
            status = "succeeded" if committed else "cancelled"
            if committed:
                problems.append(
                    Issue(None, "结果已经提交；晚到的取消不会撤销已发布结果")
                )
        except Exception as error:
            problems.append(Issue(None, str(error)))
            status = "partial" if committed else "failed"
        finally:
            resources.close()

        all_source_sizes = dict(initial_sizes)
        if dataset is not None:
            all_source_sizes.update(dataset.source_sizes)
        if created_run_dir and run_dir.exists():
            try:
                self._assert_owned(run_dir)
                _no_links(report_path)
                if staged_report is not None and staged_report.exists():
                    _no_links(staged_report)
                    if not staged_report.is_file():
                        raise RuntimeError(
                            f"临时 CSV 报告不是普通文件: {staged_report}"
                        )
                    if committed:
                        publish_report(staged_report)
                    else:
                        staged_report.unlink()
                    staged_report = None
                if not report_path.is_file():
                    if committed and report_rows is not None:
                        rows = report_rows
                    else:
                        message = "; ".join(
                            f"{issue.path}: {issue.message}"
                            if issue.path
                            else issue.message
                            for issue in problems
                        )
                        if status == "cancelled" and not message:
                            message = "任务已取消，未发布输出"
                        rows = self._report_rows(
                            None,
                            all_source_sizes,
                            run_dir,
                            work or run_dir,
                            control,
                            config=config,
                            committed=False,
                            status=status,
                            error=message,
                            converted_sources=converted_sources,
                            emit=emit,
                        )
                    staged_report = stage_report(rows)
                    publish_report(staged_report)
                    staged_report = None
            except Exception as error:
                problems.append(Issue(str(report_path), f"生成 CSV 报告失败: {error}"))
                if committed:
                    status = "partial"

        if staged_report is not None and staged_report.exists():
            try:
                self._assert_owned(run_dir)
                _no_links(staged_report)
                staged_report.unlink()
            except (OSError, ValueError, RuntimeError) as error:
                problems.append(
                    Issue(str(staged_report), f"清理临时 CSV 报告失败: {error}")
                )
                if committed:
                    status = "partial"
        if committed and work is not None and not work.exists():
            try:
                self._assert_owned(run_dir)
                run_dir.rmdir()
                self._owned.pop(run_dir, None)
            except (OSError, ValueError, RuntimeError) as error:
                problems.append(Issue(str(run_dir), f"清理暂存目录失败: {error}"))
                status = "partial"
        recovery_path = None
        if work is not None and work.is_dir():
            try:
                self._assert_owned(run_dir)
                _no_links(work)
                recovery_path = work
            except (OSError, ValueError, RuntimeError):
                recovery_path = None
        return RunResult(
            status,
            run_id,
            output_root if committed else None,
            report_path,
            recovery_path,
            tuple(problems),
            results,
        )
