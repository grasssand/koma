"""源只读快照、串行节点、双记录和无覆盖结果发布。"""

import copy
import datetime
import importlib.util
import json
import os
import re
import shutil
import stat
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from natsort import natsorted

from koma.config import (
    DeduplicatorConfig,
    ExtensionsConfig,
    GlobalConfig,
    ScannerConfig,
)
from koma.core.archive import ArchiveHandler
from koma.core.cleanup import delete_owned_path
from koma.core.command_generator import CommandGenerator
from koma.core.deduplicator import Deduplicator
from koma.core.file_safety import (
    atomic_output,
    probe_directory_publication,
    publish_directory_no_replace,
    validate_prefix,
)
from koma.core.operation_models import validate_options
from koma.core.task import (
    Issue,
    OperationResult,
    RunResult,
    TaskCancelled,
    TaskControl,
    TaskEvent,
)
from koma.core.workflow.model import (
    NODE_OPTIONS,
    Dataset,
    Origin,
    ValidationIssue,
    WorkflowDefinition,
    WorkflowNode,
    to_dict,
    validate_node_structure,
    validate_structure,
)
from koma.core.workflow.nodes import NodeExecutor, validate_ffmpeg_params


@dataclass(frozen=True)
class _SourceEntry:
    relative: str
    directory: bool
    stamp: tuple[int, int, int, int]


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def _stamp(path: Path) -> tuple[int, int, int, int]:
    value = path.lstat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _no_links(path: Path) -> None:
    for item in (path, *path.parents):
        if item.is_symlink() or item.is_junction():
            raise ValueError(f"路径不能经过符号链接或 junction: {item}")


def _manifest(root: Path, control: TaskControl | None = None) -> list[_SourceEntry]:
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
            _SourceEntry(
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


def _business_config(
    definition: WorkflowDefinition, base: GlobalConfig
) -> GlobalConfig:
    # 不读当日业务默认；定义的 settings 是完整字段快照。
    return GlobalConfig(
        app=copy.deepcopy(base.app),
        extensions=ExtensionsConfig(**copy.deepcopy(definition.settings["extensions"])),
        scanner=ScannerConfig(**copy.deepcopy(definition.settings["scanner"])),
        deduplicator=DeduplicatorConfig(
            **copy.deepcopy(definition.settings["deduplicator"])
        ),
        config_dir=base.config_dir.absolute(),
    )


class WorkflowRunner:
    def __init__(self, config: GlobalConfig):
        self.config = copy.deepcopy(config)
        self.config.config_dir = self.config.config_dir.absolute()
        self._owned: dict[Path, tuple[int, int]] = {}

    def validate(self, definition: WorkflowDefinition) -> list[ValidationIssue]:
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
                    field = str(node_error).split(":", 1)[0].split(".")[-1]
                    return [ValidationIssue(node.id, field, str(node_error))]
            return [ValidationIssue(None, "definition", str(error))]
        source = None
        output = None
        manifest = []
        input_node, output_node = definition.nodes[0], definition.nodes[-1]
        try:
            if not input_node.params["path"]:
                raise ValueError("请选择输入文件夹")
            raw = Path(input_node.params["path"])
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
            if not output_node.params["parent_dir"]:
                raise ValueError("请选择输出父目录")
            raw = Path(output_node.params["parent_dir"])
            _no_links(raw)
            output = raw.resolve(strict=False)
            ancestor = output
            while not ancestor.exists():
                ancestor = ancestor.parent
            if not ancestor.is_dir() or not os.access(ancestor, os.W_OK):
                raise ValueError("输出父目录不可写或其祖先不是目录")
            if source is not None and (
                source == output
                or source.is_relative_to(output)
                or output.is_relative_to(source)
            ):
                raise ValueError("输入与输出父目录不能相同或互为祖先")
        except (OSError, ValueError) as error:
            issues.append(ValidationIssue(output_node.id, "parent_dir", str(error)))
        if source is not None:
            for path in (
                self.config.config_dir / "runs",
                self.config.config_dir / "workflows" / f"{definition.id}.json",
            ):
                if path.resolve(strict=False).is_relative_to(source):
                    issues.append(
                        ValidationIssue(
                            None, "config_dir", "工作流定义与运行记录不得位于输入树内"
                        )
                    )
        try:
            re.compile(definition.settings["deduplicator"]["comic_dir_regex"])
        except re.error as error:
            issues.append(
                ValidationIssue(
                    None, "settings.deduplicator.comic_dir_regex", str(error)
                )
            )
        for node in definition.nodes[1:-1]:
            try:
                options = NODE_OPTIONS[node.kind](**node.params)
                for field_name in ("prefix", "custom_ext"):
                    value = node.params.get(field_name, "")
                    if value:
                        try:
                            validate_prefix(value)
                        except ValueError as error:
                            raise ValueError(f"{field_name}: {error}") from error
                validate_options(options)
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
                        base / "resources" / "onnx" / "mobilenet_v3_small_features.onnx"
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
                if node.params.get("max_workers", 0) < 0:
                    field = "max_workers"
                issues.append(ValidationIssue(node.id, field, message))
        try:
            config = _business_config(definition, self.config)
            handler = ArchiveHandler(config.extensions)
            needs_extract = input_node.params["archive_mode"] == "extract" or any(
                node.kind == "bind" or node.params.get("enable_archive_scan", False)
                for node in definition.nodes
            )
            needs_7z = needs_extract and any(
                not entry.directory
                and Path(entry.relative).suffix.lower()
                in config.extensions.archive - {".zip", ".cbz"}
                for entry in manifest
            )
            for node in definition.nodes:
                if (
                    node.params.get("enable_archive_scan")
                    and node.params.get("repack", True)
                    and node.params.get("pack_format") in {"7z", "cb7"}
                ):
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

    def _assert_owned(self, run_dir: Path) -> None:
        _no_links(run_dir)
        value = run_dir.stat()
        if self._owned.get(run_dir) != (value.st_dev, value.st_ino):
            raise RuntimeError(f"运行目录所有权已变化，停止写入/发布: {run_dir}")

    def _write_record(self, record: dict) -> None:
        run_dir = Path(record["run_dir"])
        self._assert_owned(run_dir)
        directory = self.config.config_dir / "runs"
        _no_links(directory)
        directory.mkdir(parents=True, exist_ok=True)
        content = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
        for target in (run_dir / "run.json", directory / f"{record['run_id']}.json"):
            _no_links(target)
            with atomic_output(target) as staged:
                with staged.open("w", encoding="utf-8", newline="\n") as file:
                    file.write(content + "\n")
                    file.flush()
                    os.fsync(file.fileno())
                self._assert_owned(run_dir)
                _no_links(target)

    def _copy_input(
        self,
        source: Path,
        target: Path,
        manifest: list[_SourceEntry],
        control: TaskControl,
        emit,
    ) -> Dataset:
        origins = {}
        for index, entry in enumerate(manifest):
            control.checkpoint()
            current = source / entry.relative
            _no_links(current)
            if _stamp(current) != entry.stamp:
                raise RuntimeError(f"输入在复制前已变化: {current}")
            output = target / entry.relative
            if entry.directory:
                output.mkdir(parents=True, exist_ok=False)
            else:
                shutil.copy2(current, output)
                if _stamp(current) != entry.stamp:
                    raise RuntimeError(f"输入在复制期间已变化: {current}")
            origins[entry.relative] = Origin((str(current),), entry.stamp[3])
            emit(index + 1, len(manifest), f"复制输入: {entry.relative}")
        if _manifest(source, control) != manifest:
            raise RuntimeError("输入树在复制期间发生变化，未发布任何结果")
        for entry in reversed(manifest):
            if entry.directory:
                shutil.copystat(
                    source / entry.relative,
                    target / entry.relative,
                    follow_symlinks=False,
                )
        return Dataset(target, origins)

    def run(
        self,
        definition: WorkflowDefinition,
        *,
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
    ) -> RunResult:
        definition = copy.deepcopy(definition)
        run_id = uuid.uuid4().hex
        report_path = self.config.config_dir / "runs" / f"{run_id}.json"
        validation = self.validate(definition)
        if validation:
            return RunResult(
                "failed",
                run_id,
                None,
                report_path,
                issues=tuple(Issue(issue.field, issue.message) for issue in validation),
            )
        source = Path(definition.nodes[0].params["path"]).resolve(strict=True)
        parent = Path(definition.nodes[-1].params["parent_dir"]).absolute()
        record = None
        run_dir = None
        dataset = None
        results = {}
        committed = False
        current = None
        problems = []
        status = "failed"
        config = _business_config(definition, self.config)

        def relative(path):
            return Path(path).absolute().relative_to(run_dir).as_posix()

        def issue_dict(issue):
            path = issue.path
            if path:
                try:
                    path = relative(Path(path))
                except ValueError:
                    pass
            return {"path": path, "message": issue.message}

        def node_event(event):
            if record is not None and event.kind == "state" and event.node_id:
                row = next(
                    item for item in record["nodes"] if item["id"] == event.node_id
                )
                if event.payload in {"waiting_review", "running"}:
                    row["status"] = event.payload
                    record["status"] = event.payload
                    record["current_node_id"] = event.node_id
                    self._write_record(record)
            emit(event)

        def node_status(node, value, message):
            row = next(item for item in record["nodes"] if item["id"] == node.id)
            row["status"] = value
            record["current_node_id"] = node.id
            self._write_record(record)
            emit(TaskEvent(control.task_id, node.id, "state", message, payload=value))

        try:
            control.checkpoint()
            manifest = _manifest(source, control)
            _no_links(parent)
            parent.mkdir(parents=True, exist_ok=True)
            _no_links(parent)
            while True:
                label = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
                run_dir = parent / f"koma-run-{label}-{run_id}"
                try:
                    run_dir.mkdir()
                    break
                except FileExistsError:
                    run_id = uuid.uuid4().hex
            identity = run_dir.stat()
            self._owned[run_dir] = (identity.st_dev, identity.st_ino)
            report_path = run_dir / "run.json"
            record = {
                "schema_version": 1,
                "run_id": run_id,
                "workflow_id": definition.id,
                "definition": to_dict(definition),
                "source_path": str(source),
                "run_dir": str(run_dir),
                "status": "running",
                "started_at": _now(),
                "ended_at": None,
                "current_node_id": None,
                "nodes": [
                    {
                        "id": node.id,
                        "kind": node.kind,
                        "params": copy.deepcopy(node.params),
                        "status": "pending",
                        "counts": {},
                        "issues": [],
                        "report_paths": [],
                        "path_changes": [],
                    }
                    for node in definition.nodes
                ],
                "output_path": None,
                "recovery_path": ".work",
                "issues": [],
            }
            self._write_record(record)
            emit(
                TaskEvent(
                    control.task_id,
                    None,
                    "progress",
                    "运行记录已创建",
                    payload={"run_id": run_id, "run_dir": str(run_dir)},
                )
            )
            work = run_dir / ".work"
            work.mkdir()
            (run_dir / "reports").mkdir()
            probe_directory_publication(parent)
            multiplier = (
                2
                if any(node.kind in {"convert", "bind"} for node in definition.nodes)
                else 1
            )
            required = (
                sum(entry.stamp[2] for entry in manifest if not entry.directory)
                * multiplier
                + 64 * 1024 * 1024
            )
            if shutil.disk_usage(parent).free < required:
                raise OSError(28, f"输出卷空间不足：预估至少需要 {required} 字节")
            executor = NodeExecutor(config, run_dir, control, node_event)
            if any(
                node.kind == "dedupe" and node.params["mode"] == "cover"
                for node in definition.nodes
            ):
                prepared = Deduplicator(config.extensions, config.deduplicator)
                prepared._init_onnx()
                executor.cover_deduplicator = prepared
            for node in definition.nodes[:-1]:
                control.checkpoint()
                current = node
                record["status"] = "running"
                node_status(node, "running", f"执行节点: {node.kind}")
                if node.kind == "input":
                    input_parent = work / "input"
                    input_parent.mkdir()
                    target = input_parent / source.name
                    dataset = self._copy_input(
                        source,
                        target,
                        manifest,
                        control,
                        lambda count, total, message, node_id=node.id: node_event(
                            TaskEvent(
                                control.task_id,
                                node_id,
                                "progress",
                                message,
                                count,
                                total,
                            )
                        ),
                    )
                before_root = dataset.root
                result_start = len(control.results)
                try:
                    following, result = executor.execute(node, dataset)
                except TaskCancelled:
                    partials = control.results[result_start:]
                    if partials:
                        result = OperationResult(
                            "cancelled",
                            tuple(issue for part in partials for issue in part.issues),
                            tuple(
                                change
                                for part in partials
                                for change in part.path_changes
                            ),
                            tuple(
                                path for part in partials for path in part.report_paths
                            ),
                            stats={
                                key: sum(part.stats.get(key, 0) for part in partials)
                                for key in {
                                    key for part in partials for key in part.stats
                                }
                            },
                        )
                        results[node.id] = result
                        self._save_node_result(
                            record, node, result, before_root, before_root
                        )
                    raise
                results[node.id] = result
                self._save_node_result(
                    record, node, result, before_root, following.root
                )
                if result.status != "succeeded":
                    problems.extend(result.issues)
                    status = result.status
                    node_status(
                        node,
                        "cancelled" if status == "cancelled" else "failed",
                        f"节点停止: {status}",
                    )
                    break
                dataset = following
                node_status(node, "succeeded", f"节点完成: {node.kind}")
            else:
                current = definition.nodes[-1]
                control.checkpoint()
                node_status(current, "running", "准备发布独立结果")
                self._assert_owned(run_dir)
                record["status"] = "publishing"
                self._write_record(record)
                with control.commit_section():
                    self._assert_owned(run_dir)
                    publish_directory_no_replace(dataset.root, run_dir / "result")
                    committed = True
                    record["output_path"] = "result"
                    record["nodes"][-1]["status"] = "succeeded"
                    record["status"] = "succeeded"
                    record["ended_at"] = _now()
                    record["recovery_path"] = None
                    self._write_record(record)
                status = "succeeded"
                try:
                    control.checkpoint()
                except TaskCancelled:
                    problems.append(
                        Issue(None, "结果已经提交；晚到的取消不会撤销已发布结果")
                    )
                delete_owned_path(work, run_dir)
                results[current.id] = OperationResult(
                    "succeeded", published_paths=(run_dir / "result",)
                )
                emit(
                    TaskEvent(
                        control.task_id,
                        current.id,
                        "state",
                        "结果已安全发布",
                        payload="succeeded",
                    )
                )
        except TaskCancelled:
            status = "succeeded" if committed else "cancelled"
        except Exception as error:
            problems.append(Issue(None, str(error)))
            status = "partial" if committed else "failed"
        if record is not None:
            record["status"] = status
            record["ended_at"] = _now()
            record["issues"] = [issue_dict(issue) for issue in problems]
            if not committed:
                if current is not None:
                    row = next(
                        item for item in record["nodes"] if item["id"] == current.id
                    )
                    if row["status"] in {"running", "waiting_review"}:
                        row["status"] = (
                            "cancelled" if status == "cancelled" else "failed"
                        )
                for row in record["nodes"]:
                    if row["status"] == "pending":
                        row["status"] = "skipped"
            recovery = run_dir / ".work"
            record["recovery_path"] = ".work" if recovery.exists() else None
            try:
                self._write_record(record)
            except Exception as error:
                problems.append(Issue(str(report_path), f"保存运行记录失败: {error}"))
                if committed:
                    status = "partial"
            try:
                self._assert_owned(run_dir)
                _no_links(recovery)
                recovery_path = recovery if recovery.is_dir() else None
            except (OSError, ValueError, RuntimeError):
                recovery_path = None
        else:
            recovery_path = None
        return RunResult(
            status,
            run_id,
            run_dir / "result" if committed else None,
            report_path,
            recovery_path,
            tuple(problems),
            results,
        )

    def _save_node_result(self, record, node, result, before_root, after_root):
        run_dir = Path(record["run_dir"])
        row = next(item for item in record["nodes"] if item["id"] == node.id)
        row["counts"] = dict(result.stats)

        def path_string(path, root):
            path = Path(path).absolute()
            try:
                return path.relative_to(root).as_posix()
            except ValueError:
                return path.relative_to(run_dir).as_posix()

        row["issues"] = [
            {"path": issue.path, "message": issue.message} for issue in result.issues
        ]
        row["report_paths"] = [
            path.relative_to(run_dir).as_posix() for path in result.report_paths
        ]
        row["path_changes"] = [
            {
                "old_path": path_string(change.old_path, before_root),
                "new_path": path_string(change.new_path, after_root),
                "source_member": change.source_member,
            }
            for change in result.path_changes
        ]
        self._write_record(record)
