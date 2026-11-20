"""单链节点的数据集适配；所有写入仅针对本次运行的独占副本。"""

import json
import math
import os
import re
import shlex
import shutil
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath

from natsort import natsorted

from koma.config import GlobalConfig
from koma.core.archive import ArchiveHandler
from koma.core.cleanup import delete_owned_path, require_owned_path
from koma.core.command_generator import CommandGenerator
from koma.core.file_safety import (
    atomic_output,
    move_no_replace,
    publish_directory_no_replace,
)
from koma.core.operation_models import (
    BindOptions,
    CleanOptions,
    ConvertOptions,
    DedupeOptions,
    RenameOptions,
    validate_options,
)
from koma.core.operations import OperationService
from koma.core.scanner import Scanner
from koma.core.selection import build_duplicate_plan, path_stamp, select_newest
from koma.core.task import (
    Issue,
    OperationResult,
    PathChange,
    ReviewDecision,
    ReviewRequest,
    TaskCancelled,
    TaskControl,
    TaskEvent,
)
from koma.core.workflow.model import Dataset, Origin, WorkflowNode, validate_id

_CODECS = {"libsvtav1", "libaom-av1", "libwebp", "libwebp_anim", "libjxl"}
_INTEGER_OPTIONS = {"-lossless", "-effort", "-cpu-used", "-still-picture", "-threads"}
_NUMBER_OPTIONS = {"-crf", "-b:v", "-q:v", "-distance"}
_IDENTIFIER_OPTIONS = {"-preset", "-pix_fmt"}
_PRIVATE_OPTIONS = {"-svtav1-params", "-aom-params"}


def _number(value: str, *, integer: bool = False) -> bool:
    if integer:
        return re.fullmatch(r"[0-9]+", value) is not None
    if re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", value) is None:
        return False
    return math.isfinite(float(value))


def validate_ffmpeg_params(params: str) -> list[str]:
    """工作流只允许不访问额外路径的编码键值对，不执行或初始化 FFmpeg。"""
    if not isinstance(params, str) or "\0" in params:
        raise ValueError("custom_params: 必须是不含 NUL 的字符串")
    try:
        args = shlex.split(params)
    except ValueError as error:
        raise ValueError(f"custom_params: {error}") from error
    allowed = (
        {"-c:v"}
        | _INTEGER_OPTIONS
        | _NUMBER_OPTIONS
        | _IDENTIFIER_OPTIONS
        | _PRIVATE_OPTIONS
    )
    if len(args) % 2:
        raise ValueError("custom_params: 每个编码选项必须恰好有一个值")
    for key, value in zip(args[::2], args[1::2], strict=True):
        if key not in allowed:
            raise ValueError(f"custom_params: 不允许的编码选项 {key}")
        if not value or value.startswith("-") or any(c in value for c in "/\\\0"):
            raise ValueError(f"custom_params: {key} 的值不允许路径或额外选项")
        valid = False
        if key == "-c:v":
            valid = value in _CODECS
        elif key in _INTEGER_OPTIONS:
            valid = _number(value, integer=True)
        elif key in _NUMBER_OPTIONS:
            valid = _number(value)
        elif key in _IDENTIFIER_OPTIONS:
            valid = re.fullmatch(r"[A-Za-z0-9_]+", value) is not None
            if key == "-preset" and value.isdecimal():
                valid = _number(value, integer=True)
        elif key in _PRIVATE_OPTIONS:
            entries = value.split(":")
            seen = set()
            valid = True
            for entry in entries:
                name, sep, item = entry.partition("=")
                if not sep or name in seen:
                    valid = False
                    break
                seen.add(name)
                if key == "-svtav1-params":
                    valid = name in {"tune", "lp", "avif", "lossless"} and _number(item)
                else:
                    valid = (
                        name == "tune"
                        and re.fullmatch(r"[A-Za-z0-9_]+", item) is not None
                    )
                if not valid:
                    break
        if not valid:
            raise ValueError(f"custom_params: {key} 的编码值无效")
    return args


def _key(path: Path) -> str:
    return os.path.normcase(str(path.absolute()))


def _inventory(root: Path) -> list[Path]:
    """完整枚举副本，不把读取错误或链接当作可忽略条目。"""

    def fail(error):
        raise error

    if not root.is_dir():
        raise ValueError(f"数据集目录不存在: {root}")
    paths = [root]
    for folder, dirs, files in root.walk(on_error=fail):
        paths.extend(folder / name for name in dirs + files)
    for path in paths:
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"工作副本不能包含链接: {path}")
        if not path.is_file() and not path.is_dir():
            raise ValueError(f"工作副本包含非常规文件: {path}")
    return natsorted(paths, key=lambda path: path.relative_to(root).as_posix())


def _origin(dataset: Dataset, path: Path) -> Origin:
    relative = path.absolute().relative_to(dataset.root.absolute()).as_posix()
    try:
        return dataset.origins[relative]
    except KeyError as error:
        raise ValueError(f"缺少源快照映射: {relative}") from error


def _member_origin(origin: Origin, member: str) -> Origin:
    return Origin(
        tuple(f"{source}!/{member}" for source in origin.source_paths),
        origin.mtime_ns,
    )


class NodeExecutor:
    def __init__(
        self,
        config: GlobalConfig,
        run_dir: Path,
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
    ):
        self.run_dir = run_dir.absolute()
        self.control = control
        self.emit = emit
        self.service = OperationService(config, control, emit)
        self.config = self.service.config
        self.cover_deduplicator = None
        self._active_result: OperationResult | None = None

    def execute(
        self, node: WorkflowNode, dataset: Dataset
    ) -> tuple[Dataset, OperationResult]:
        self._active_result = None
        result_start = len(self.control.results)
        self.service.node_id = node.id
        try:
            validate_id(node.id)
            self.control.checkpoint()
            require_owned_path(dataset.root, self.run_dir / ".work")
            for path in _inventory(dataset.root):
                self.control.checkpoint()
                _origin(dataset, path)
            handler = {
                "input": self._input,
                "scan_clean": self._clean,
                "rename": self._rename,
                "convert": self._convert,
                "dedupe": self._dedupe,
                "bind": self._bind,
            }.get(node.kind)
            if handler is None:
                raise ValueError(f"不支持执行此节点: {node.kind}")
            return handler(node, dataset)
        except TaskCancelled:
            if self._active_result is not None:
                self.control.results[result_start:] = [
                    replace(self._active_result, status="cancelled")
                ]
            raise
        except Exception as error:
            result = self._active_result or OperationResult("failed")
            return dataset, replace(
                result,
                status="partial"
                if result.path_changes
                or result.published_paths
                or result.stats.get("removed", 0)
                else "failed",
                issues=(*result.issues, Issue(None, str(error))),
            )

    def _mkdir(self, path: Path, *, exist_ok: bool = False) -> None:
        for ancestor in (path, *path.parents):
            if ancestor.is_symlink() or ancestor.is_junction():
                raise ValueError(f"节点输出目录不能经过链接: {ancestor}")
        path.mkdir(parents=True, exist_ok=exist_ok)
        require_owned_path(path, self.run_dir)

    def _scratch(self, node: WorkflowNode) -> Path:
        path = self.run_dir / ".work" / "_scratch" / node.id
        self._mkdir(path)
        return path

    def _target(self, node: WorkflowNode, dataset: Dataset) -> Path:
        parent = self.run_dir / ".work" / node.id
        self._mkdir(parent)
        return parent / dataset.root.name

    def _reports(self, node: WorkflowNode) -> Path:
        path = self.run_dir / "reports" / node.id
        self._mkdir(path, exist_ok=True)
        return path

    def _review(self, node, candidates, groups, message) -> ReviewDecision:
        self.emit(
            TaskEvent(
                self.control.task_id,
                node.id,
                "state",
                message,
                payload="waiting_review",
            )
        )
        decision = self.control.request_review(
            ReviewRequest(
                uuid.uuid4().hex, node.id, "workflow", candidates, groups, message
            )
        )
        self.emit(
            TaskEvent(
                self.control.task_id, node.id, "state", "继续执行", payload="running"
            )
        )
        self.control.checkpoint()
        return decision

    def _retained(self, dataset: Dataset, origins: dict[str, Origin]) -> Dataset:
        kept = {}
        for path in _inventory(dataset.root):
            relative = path.relative_to(dataset.root).as_posix()
            if relative not in origins:
                raise ValueError(f"节点产物缺少来源: {relative}")
            kept[relative] = origins[relative]
        return Dataset(dataset.root, kept)

    def _extracted_origins(self, root, members, origin) -> dict[str, Origin]:
        reverse = {path.absolute(): name for name, path in members.items()}
        origins = {".": origin}
        for path in _inventory(root):
            if path == root:
                continue
            relative = path.relative_to(root).as_posix()
            member = reverse.get(path.absolute())
            if member is None:
                if not path.is_dir() or not any(
                    actual.is_relative_to(path) for actual in reverse
                ):
                    raise ValueError(f"解压产物缺少正式成员映射: {relative}")
                # 隐式目录没有归档条目，其路径由正式成员的实际祖先确定。
                names = {
                    PurePosixPath(name)
                    .parents[len(actual.relative_to(path).parts) - 1]
                    .as_posix()
                    for actual, name in reverse.items()
                    if actual != path and actual.is_relative_to(path)
                }
                if len(names) != 1:
                    raise ValueError(f"隐式目录的成员来源不唯一: {relative}")
                member = next(iter(names))
            origins[relative] = _member_origin(origin, member.rstrip("/"))
        return origins

    def _input(self, node, dataset):
        mode = node.params["archive_mode"]
        if mode == "preserve":
            return dataset, OperationResult("succeeded")
        if mode != "extract":
            raise ValueError("archive_mode: 无效的归档输入模式")
        # 固定原始列表，只展开一次，内层归档保持不透明。
        archives = [
            path
            for path in _inventory(dataset.root)
            if path.is_file() and path.suffix.lower() in self.config.extensions.archive
        ]
        if not archives:
            return dataset, OperationResult("succeeded")
        scratch = self._scratch(node)
        handler = ArchiveHandler(self.config.extensions)
        origins = dict(dataset.origins)
        changes = []
        published = []
        for source in archives:
            self.control.checkpoint()
            origin = _origin(dataset, source)
            stamp = path_stamp(source)
            extracted = handler.extract(
                source, scratch, unwrap_single_directory=False, control=self.control
            )
            additions = self._extracted_origins(
                extracted.root, extracted.members, origin
            )
            target = source.with_suffix("")
            index = 0
            with self.control.commit_section():
                if path_stamp(source) != stamp:
                    raise RuntimeError(f"解压期间工作包已变化: {source}")
                while True:
                    try:
                        publish_directory_no_replace(extracted.root, target)
                        break
                    except FileExistsError:
                        index += 1
                        target = source.with_name(f"{source.stem}__archive_{index}")
                published.append(target)
                changes.append(PathChange(source, target))
                self._active_result = OperationResult(
                    "succeeded",
                    path_changes=tuple(changes),
                    published_paths=tuple(published),
                    stats={"extracted": len(changes)},
                )
                delete_owned_path(source, dataset.root)
            origins.pop(source.relative_to(dataset.root).as_posix())
            for relative, item_origin in additions.items():
                path = target if relative == "." else target / relative
                origins[path.relative_to(dataset.root).as_posix()] = item_origin
        return self._retained(dataset, origins), self._active_result

    def _clean(self, node, dataset):
        options = CleanOptions(**node.params)
        validate_options(options)
        scratch = self._scratch(node)
        workspace = scratch / "analysis"
        workspace.mkdir()
        archive_output = scratch / "published"
        plan = self.service.analyze_clean(
            dataset.root, options, workspace, archive_output=archive_output
        )
        if not plan.candidates:
            return dataset, OperationResult("succeeded", stats={"removed": 0})
        decision = (
            ReviewDecision("apply", tuple(item.id for item in plan.candidates))
            if options.cleanup_policy == "auto"
            else self._review(
                node, plan.candidates, {}, "审核工作副本清理候选；未选项全部保留"
            )
        )
        result = self.service.apply_clean(plan, decision, owned_root=dataset.root)
        self._active_result = result
        if result.status != "succeeded":
            return dataset, result
        origins = dict(dataset.origins)
        archives = {archive.source: archive for archive in plan.archives}
        changes = []
        published = []
        for change in result.path_changes:
            source, staged = change.old_path, change.new_path
            archive = archives[source]
            origin = _origin(dataset, source)
            member_origins = None
            if not options.repack:
                member_origins = self._extracted_origins(
                    archive.extracted_root, archive.members, origin
                )
            same_suffix = (
                options.repack and source.suffix.lower() == staged.suffix.lower()
            )
            target = source if same_suffix else source.with_name(staged.name)
            with self.control.commit_section():
                require_owned_path(source, dataset.root)
                require_owned_path(staged, scratch)
                if path_stamp(source) != archive.stamp:
                    raise RuntimeError(f"清理后原工作包已变化: {source}")
                if same_suffix:
                    os.replace(staged, source)
                else:
                    index = 0
                    while True:
                        try:
                            if options.repack:
                                move_no_replace(staged, target)
                            else:
                                publish_directory_no_replace(staged, target)
                            break
                        except FileExistsError:
                            index += 1
                            suffix = staged.suffix if options.repack else ""
                            target = source.with_name(
                                f"{source.stem}__archive_{index}{suffix}"
                            )
                changes.append(PathChange(source, target))
                published.append(target)
                self._active_result = replace(
                    result,
                    path_changes=tuple(changes)
                    + tuple(
                        pending
                        for pending in result.path_changes
                        if pending.new_path.exists()
                    ),
                    published_paths=tuple(published)
                    + tuple(path for path in result.published_paths if path.exists()),
                )
                if not same_suffix:
                    # 发布已完成；清理旧副本失败时保留双方并停链。
                    delete_owned_path(source, dataset.root)
            origins.pop(source.relative_to(dataset.root).as_posix())
            if member_origins is None:
                origins[target.relative_to(dataset.root).as_posix()] = origin
            else:
                for relative, item_origin in member_origins.items():
                    path = target if relative == "." else target / relative
                    origins[path.relative_to(dataset.root).as_posix()] = item_origin
        result = replace(
            result, path_changes=tuple(changes), published_paths=tuple(published)
        )
        self._active_result = result
        return self._retained(dataset, origins), result

    def _rename(self, node, dataset):
        result = self.service.rename(
            dataset.root,
            RenameOptions(**node.params),
            report_dir=self._reports(node),
            include_system_junk=True,
            owned_root=dataset.root,
        )
        self._active_result = result
        if result.status != "succeeded":
            return dataset, result
        origins = dict(dataset.origins)
        moved = {}
        # 两阶段改名可能交换已有名字，所有来源必须先从旧快照读取。
        for change in result.path_changes:
            old_relative = change.old_path.relative_to(dataset.root).as_posix()
            new_relative = change.new_path.relative_to(dataset.root).as_posix()
            origin = _origin(dataset, change.old_path)
            moved[new_relative] = (
                _member_origin(origin, change.source_member)
                if change.source_member is not None
                else origin
            )
            origins.pop(old_relative, None)
        origins.update(moved)
        return self._retained(dataset, origins), result

    def _convert(self, node, dataset):
        options = ConvertOptions(**node.params)
        validate_options(options)
        validate_ffmpeg_params(options.custom_params)
        target = self._target(node, dataset)
        scanner = Scanner(dataset.root, self.config.extensions, self.service.processor)
        convert = set()
        copied = set()
        ads = set()
        for _, scan in scanner.run(
            {
                "enable_ad_scan": options.skip_ads,
                "enable_custom_ad_scan": options.enable_custom_ad_scan,
                "custom_ad_dir": options.custom_ad_dir,
            },
            control=self.control,
        ):
            convert.update(scan.to_convert)
            copied.update(scan.to_copy)
            ads.update(scan.ads)
        generator = CommandGenerator(
            options.format,
            options.quality,
            options.lossless,
            options.custom_params,
            options.custom_ext,
        )
        extension = generator.get_ext()
        if not extension.startswith("."):
            raise ValueError("custom_ext: 输出扩展名必须以点开头")
        paths = _inventory(dataset.root)
        directories = [path for path in paths if path.is_dir()]
        files = [path for path in paths if path.is_file()]
        destinations = {}
        targets = {}
        for source in files:
            self.control.checkpoint()
            if source in ads:
                continue
            relative = source.relative_to(dataset.root)
            destination = target / relative
            if source in convert:
                destination = destination.with_name(source.stem + extension)
            key = _key(destination)
            if key in destinations:
                raise ValueError(
                    f"转换输出与携带文件重名: {source}, {destinations[key]}"
                )
            destinations[key] = source
            targets[source] = destination
        directory_keys = {
            _key(target / path.relative_to(dataset.root)) for path in directories
        }
        if directory_keys & destinations.keys():
            raise ValueError("转换输出与保留目录重名")
        result = self.service.convert(
            dataset.root, target, options, report_dir=self._reports(node)
        )
        self._active_result = result
        if result.status != "succeeded":
            return dataset, result
        actual = {change.old_path: change.new_path for change in result.path_changes}
        if set(actual) != convert | copied or any(
            actual[source] != targets[source] for source in actual
        ):
            raise RuntimeError("转换正式路径映射与预检计划不一致")
        origins = {}
        target.mkdir(exist_ok=True)
        for source in directories:
            destination = target / source.relative_to(dataset.root)
            destination.mkdir(parents=True, exist_ok=True)
            origins[destination.relative_to(target).as_posix()] = _origin(
                dataset, source
            )
        carried = []
        try:
            for source, destination in targets.items():
                self.control.checkpoint()
                if source not in actual:
                    if destination.exists():
                        raise FileExistsError(f"携带目标已存在: {destination}")
                    shutil.copy2(source, destination)
                    carried.append(PathChange(source, destination))
                elif not destination.is_file():
                    raise FileNotFoundError(f"转换成功但产物失联: {destination}")
                origins[destination.relative_to(target).as_posix()] = _origin(
                    dataset, source
                )
            # 目录沿用源时间；来源决策绝不读取工作 mtime。
            for source in reversed(directories):
                shutil.copystat(source, target / source.relative_to(dataset.root))
        finally:
            result = replace(
                result,
                path_changes=(*result.path_changes, *carried),
                stats={
                    **result.stats,
                    "carried": len(carried),
                    "ads_removed": len(ads),
                },
            )
            self._active_result = result
        return self._retained(Dataset(target, origins), origins), result

    def _dedupe(self, node, dataset):
        options = DedupeOptions(**node.params)
        validate_options(options)
        if options.mode == "cover" and self.cover_deduplicator is not None:
            groups = self.cover_deduplicator.run(
                [dataset.root],
                options.mode,
                options.threshold,
                self.service._progress,
                control=self.control,
            )
            plan = build_duplicate_plan(groups)
        else:
            plan = self.service.analyze_duplicates([dataset.root], options)
        if not plan.candidates:
            return dataset, OperationResult("succeeded", stats={"removed": 0})
        modified = {
            candidate.id: _origin(dataset, candidate.path).mtime_ns
            for candidate in plan.candidates
        }
        # 审核界面同样显示输入快照时间，而不是整理后的副本时间。
        plan = replace(
            plan,
            candidates=tuple(
                replace(candidate, mtime_ns=modified[candidate.id])
                for candidate in plan.candidates
            ),
        )
        decision = (
            ReviewDecision("apply", tuple(natsorted(select_newest(plan, modified))))
            if options.policy == "keep_newest"
            else self._review(
                node,
                plan.candidates,
                plan.groups,
                "审核重复项；删除仅作用于工作副本，每组至少保留一项",
            )
        )
        result = self.service.apply_duplicates(plan, decision, owned_root=dataset.root)
        self._active_result = result
        report = self._reports(node) / "duplicates.json"
        with atomic_output(report) as staged:
            staged.write_text(
                json.dumps(
                    {
                        "policy": options.policy,
                        "selected_ids": list(decision.selected_ids),
                        "candidates": [
                            {
                                "id": item.id,
                                "path": item.path.relative_to(dataset.root).as_posix(),
                                "mtime_ns": modified[item.id],
                            }
                            for item in plan.candidates
                        ],
                        "issues": [
                            {"path": issue.path, "message": issue.message}
                            for issue in result.issues
                        ],
                        "counts": result.stats,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        result = replace(result, report_paths=(*result.report_paths, report))
        self._active_result = result
        if result.status != "succeeded":
            return dataset, result
        return self._retained(dataset, dataset.origins), result

    def _bind(self, node, dataset):
        options = BindOptions(**node.params)
        validate_options(options)
        if options.items:
            inputs = []
            for item in options.items:
                path = dataset.root / PurePosixPath(item)
                if not path.exists():
                    raise ValueError(f"items: 输入已失联: {item}")
                if path != dataset.root:
                    require_owned_path(path, dataset.root)
                if any(
                    path == other
                    or path.is_relative_to(other)
                    or other.is_relative_to(path)
                    for other in inputs
                ):
                    raise ValueError("items: 重复或包含的输入会产生重复页")
                inputs.append(path)
        else:
            inputs = [
                path
                for path in _inventory(dataset.root)
                if path.is_file()
                and path.suffix.lower()
                in (
                    self.config.extensions.all_supported_img
                    | self.config.extensions.archive
                )
            ]
        target = self._target(node, dataset)
        result = self.service.bind(inputs, target, options)
        self._active_result = result
        if result.status != "succeeded":
            return dataset, result
        if not result.path_changes:
            raise ValueError("装订未产生图片；不发布空合集")
        origins = {}
        for change in result.path_changes:
            origin = _origin(dataset, change.old_path)
            if change.source_member is not None:
                origin = _member_origin(origin, change.source_member)
            relative = change.new_path.relative_to(target).as_posix()
            if relative in origins:
                raise ValueError(f"装订路径映射重复: {relative}")
            origins[relative] = origin
        page_origins = tuple(origins.values())
        origins["."] = Origin(
            tuple(
                dict.fromkeys(
                    source for origin in page_origins for source in origin.source_paths
                )
            ),
            max(origin.mtime_ns for origin in page_origins),
        )
        return self._retained(Dataset(target, origins), origins), result
