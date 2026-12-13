"""单链节点的数据集适配；所有写入仅针对本次运行的独占副本。"""

import copy
import filecmp
import logging
import math
import os
import re
import shlex
import shutil
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from natsort import natsorted

from koma.config import ARCHIVE_OUTPUT_FORMATS, GlobalConfig
from koma.core.archive import ArchiveHandler
from koma.core.cleanup import delete_owned_path, require_owned_path
from koma.core.command_generator import CommandGenerator
from koma.core.deduplicator import Deduplicator, DuplicateItem
from koma.core.file_safety import move_no_replace
from koma.core.operation_models import (
    BindOptions,
    CleanOptions,
    ConvertOptions,
    DedupeOptions,
    RenameOptions,
    UpscaleOptions,
    validate_options,
)
from koma.core.operations import OperationService
from koma.core.scanner import Scanner
from koma.core.selection import build_duplicate_plan, select_newest
from koma.core.task import (
    Issue,
    OperationResult,
    PathChange,
    ReviewDecision,
    TaskCancelled,
    TaskControl,
    TaskEvent,
)
from koma.core.workflow.model import Dataset, Origin, WorkflowNode, validate_id
from koma.core.workflow.storage import ensure_space, tree_size

logger = logging.getLogger(__name__)

_CODECS = {"libsvtav1", "libaom-av1", "libwebp", "libwebp_anim", "libjxl"}
_INTEGER_OPTIONS = {
    "-lossless",
    "-effort",
    "-cpu-used",
    "-still-picture",
    "-threads",
    "-compression_level",
}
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
            if key == "-compression_level" and valid:
                valid = int(value) <= 6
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


def _combined_origin(origins: list[Origin]) -> Origin:
    return Origin(
        tuple(
            dict.fromkeys(
                source for origin in origins for source in origin.source_paths
            )
        ),
        max((origin.mtime_ns for origin in origins), default=0),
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
        self.service.workflow_mode = True
        self.service.workflow_scan_options = {"clean_non_images": True}
        self.config = self.service.config
        # 归档和文档仅由输入规范化；独立工具继续使用原配置。
        self.service.config = replace(
            self.config,
            extensions=replace(self.config.extensions, archive=set(), document=set()),
        )
        self.pack_root = True
        self.cover_deduplicator = None
        self.reserved_output_paths: set[str] = set()
        self._active_result: OperationResult | None = None

    def execute(
        self, node: WorkflowNode, dataset: Dataset
    ) -> tuple[Dataset, OperationResult]:
        self._active_result = None
        result_start = len(self.control.results)
        self.service.node_id = node.id
        self.service.describe_path = lambda path: " | ".join(
            _origin(dataset, path).source_paths
        )
        try:
            validate_id(node.id)
            self.control.checkpoint()
            require_owned_path(dataset.root, self.run_dir / ".work")
            if "." not in dataset.origins:
                dataset.origins["."] = _combined_origin(list(dataset.origins.values()))
            for path in _inventory(dataset.root):
                self.control.checkpoint()
                _origin(dataset, path)
                if path.is_file():
                    for source in _origin(dataset, path).source_paths:
                        dataset.source_sizes.setdefault(source, path.stat().st_size)
            if dataset.archive_origins:
                raise ValueError("已打包的输出不能作为中间数据集")
            if dataset.include_archives:
                dataset = replace(dataset, include_archives=False)
            handler = {
                "scan_clean": self._clean,
                "rename": self._rename,
                "convert": self._convert,
                "upscale": self._upscale,
                "dedupe": self._dedupe,
                "bind": self._bind,
                "output": self._output,
            }.get(node.kind)
            if handler is None:
                raise ValueError(f"不支持执行此节点: {node.kind}")
            result = handler(node, dataset)
            self.control.checkpoint()
            return result
        except TaskCancelled:
            if self._active_result is not None:
                self.control.results[result_start:] = [
                    replace(self._active_result, status="cancelled")
                ]
            raise
        except Exception as error:
            logger.exception("工作流节点适配失败: %s", node.kind)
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

    def reclaim_completed(
        self,
        node: WorkflowNode,
        before: Dataset | None,
        following: Dataset,
    ) -> None:
        """仅在节点完整成功、当前数据集已切换后回收旧副本和节点临时内容。"""
        work = self.run_dir / ".work"
        current = following.root.absolute()
        require_owned_path(current, work)
        obsolete = [work / "_scratch" / node.id]
        if before is not None and before.root.absolute() != current:
            obsolete.append(before.root.absolute())
        for path in obsolete:
            if current.is_relative_to(path) or path.is_relative_to(current):
                raise ValueError(f"不能回收当前数据集或其祖先/子目录: {path}")
            if path.exists() or path.is_symlink() or path.is_junction():
                delete_owned_path(path, work)

    def _scratch(self, node: WorkflowNode) -> Path:
        path = self.run_dir / ".work" / "_scratch" / node.id
        self._mkdir(path, exist_ok=True)
        return path

    def _target(self, node: WorkflowNode, dataset: Dataset) -> Path:
        parent = self.run_dir / ".work" / node.id
        self._mkdir(parent)
        return parent / dataset.root.name

    def _node_result(self, result: OperationResult) -> OperationResult:
        cleaned = replace(result, report_paths=())
        for index, recorded in enumerate(self.control.results):
            if recorded is result:
                self.control.results[index] = cleaned
        self._active_result = cleaned
        return cleaned

    def _retained(self, dataset: Dataset, origins: dict[str, Origin]) -> Dataset:
        kept = {}
        for path in _inventory(dataset.root):
            relative = path.relative_to(dataset.root).as_posix()
            if relative not in origins:
                raise ValueError(f"节点产物缺少来源: {relative}")
            kept[relative] = origins[relative]
        archive_origins = {
            relative: {
                member: origin
                for member, origin in dataset.archive_origins[relative].items()
                if member
            }
            for relative in kept
            if relative in dataset.archive_origins
        }
        return replace(dataset, origins=kept, archive_origins=archive_origins)

    def _keep_file(self, path: Path, preserve_whitelist: bool) -> bool:
        suffix = path.suffix.lower()
        return suffix in self.config.extensions.all_supported_img or (
            preserve_whitelist
            and suffix not in self.config.extensions.archive
            and path.name.lower() in self.config.extensions.misc_whitelist
        )

    def _verify_archive(self, content_root: Path, staged: Path, scratch: Path) -> None:
        handler = ArchiveHandler(self.config.extensions)
        ensure_space(
            scratch,
            tree_size(content_root, self.control),
            self.control,
            self.emit,
            self.service.node_id,
        )
        verify_root = scratch / f"verify-{uuid.uuid4().hex}"
        self._mkdir(verify_root)
        try:
            verified = handler.extract(
                staged,
                verify_root,
                unwrap_single_directory=False,
                control=self.control,
            )
            expected = {
                path.relative_to(content_root).as_posix(): path
                for path in handler._iter_files(
                    content_root, include_directories=True, control=self.control
                )
            }
            actual = {
                path.relative_to(verified.root).as_posix(): path
                for path in handler._iter_files(
                    verified.root, include_directories=True, control=self.control
                )
            }
            if expected.keys() != actual.keys():
                raise RuntimeError(f"归档内容验证失败: {staged}")
            for name, original in expected.items():
                self.control.checkpoint()
                restored = actual[name]
                if original.is_dir() != restored.is_dir() or (
                    original.is_file()
                    and not filecmp.cmp(original, restored, shallow=False)
                ):
                    raise RuntimeError(f"归档内容验证失败: {staged}!/{name}")
        finally:
            shutil.rmtree(verify_root, ignore_errors=True)

    def _filter_dataset(self, node, dataset):
        """输出前过滤杂项并自底向上移除空目录；只操作本次独占副本。"""
        removed = 0
        self._active_result = OperationResult("succeeded", stats={"removed": 0})
        inventory = _inventory(dataset.root)
        for path in inventory:
            self.control.checkpoint()
            if path.is_file() and not self._keep_file(path, dataset.preserve_whitelist):
                delete_owned_path(path, self.run_dir / ".work")
                removed += 1
                self._active_result = OperationResult(
                    "succeeded", stats={"removed": removed}
                )
        for path in reversed(inventory):
            self.control.checkpoint()
            if path == dataset.root or not path.is_dir() or any(path.iterdir()):
                continue
            require_owned_path(path, self.run_dir / ".work")
            path.rmdir()
            removed += 1
            self._active_result = OperationResult(
                "succeeded", stats={"removed": removed}
            )
        return self._retained(dataset, dataset.origins), self._active_result

    def _output(self, node, dataset):
        mode = node.params["archive_mode"]
        if mode not in {"preserve", "pack"}:
            raise ValueError("archive_mode: 无效的输出方式")
        fmt = node.params["pack_format"]
        if mode == "pack" and fmt not in ARCHIVE_OUTPUT_FORMATS:
            raise ValueError("pack_format: 无效的归档格式")
        dataset, filtered = self._filter_dataset(node, dataset)
        if mode == "preserve":
            result = replace(
                filtered,
                path_changes=tuple(
                    PathChange(path, path)
                    for path in _inventory(dataset.root)
                    if path.is_file()
                ),
            )
            self._active_result = result
            return dataset, result
        inventory = _inventory(dataset.root)
        file_parents = {path.parent for path in inventory if path.is_file()}
        non_leaves = set()
        for folder in file_parents:
            self.control.checkpoint()
            for ancestor in folder.parents:
                if not ancestor.is_relative_to(dataset.root):
                    break
                non_leaves.add(ancestor)
        leaves = file_parents - non_leaves
        if not self.pack_root:
            leaves.discard(dataset.root)
        # 输入阶段按归档类型标记展开根；输出打包时复用原归档基名。
        archive_roots = {}
        for relative, origin in dataset.origins.items():
            path = dataset.root / relative
            if (
                relative == "."
                or not path.is_dir()
                or len(origin.source_paths) != 1
                or "!/" in origin.source_paths[0]
            ):
                continue
            source = Path(origin.source_paths[0])
            expanded_name = f"{source.stem} ({source.suffix[1:].lower()})"
            if (
                source.suffix.lower() in self.config.extensions.archive
                and expanded_name.casefold() == path.name.casefold()
            ):
                archive_roots[path] = source
        for archive_root in archive_roots:
            leaves = {leaf for leaf in leaves if not leaf.is_relative_to(archive_root)}
            leaves.add(archive_root)
        target = self._target(node, dataset)
        retained = []
        members = {folder: [] for folder in leaves}
        for path in inventory:
            self.control.checkpoint()
            owner = next(
                (folder for folder in (path, *path.parents) if folder in leaves), None
            )
            if path == dataset.root or owner is None:
                retained.append(path)
            if owner is not None and path.is_file():
                members[owner].append(path)
        retained_destinations = [
            target / path.relative_to(dataset.root) for path in retained
        ]
        planned = set()
        for destination in retained_destinations:
            key = _key(destination)
            if key in planned or destination.exists():
                raise FileExistsError(f"输出目标冲突: {destination}")
            planned.add(key)
        archives = {}
        ordered_leaves = [
            *natsorted(archive_roots, key=lambda path: path.as_posix()),
            *natsorted(leaves - archive_roots.keys(), key=lambda path: path.as_posix()),
        ]
        for folder in ordered_leaves:
            relative_parent = folder.relative_to(dataset.root).parent
            base_name = (
                archive_roots[folder].stem if folder in archive_roots else folder.name
            )
            destination = target / relative_parent / f"{base_name}.{fmt}"
            relative_key = destination.relative_to(target).as_posix().casefold()
            suffix = 2
            while (
                _key(destination) in planned
                or relative_key in self.reserved_output_paths
                or destination.exists()
            ):
                destination = target / relative_parent / f"{base_name} ({suffix}).{fmt}"
                relative_key = destination.relative_to(target).as_posix().casefold()
                suffix += 1
            planned.add(_key(destination))
            self.reserved_output_paths.add(relative_key)
            archives[folder] = destination
        self._mkdir(target)
        scratch = self._scratch(node)
        origins = {".": _origin(dataset, dataset.root)}
        archive_origins = {}
        changes = []
        self._active_result = OperationResult(
            "succeeded", stats={"archives": 0, "removed": filtered.stats["removed"]}
        )
        for source in retained:
            self.control.checkpoint()
            relative = source.relative_to(dataset.root)
            destination = target / relative
            if source.is_dir():
                if source != dataset.root:
                    self._mkdir(destination)
            else:
                with self.control.commit_section():
                    move_no_replace(source, destination)
                    changes.append(PathChange(source, destination))
                    self._active_result = replace(
                        self._active_result, path_changes=tuple(changes)
                    )
            origins[relative.as_posix()] = _origin(dataset, source)
        handler = ArchiveHandler(self.config.extensions)
        for count, (folder, destination) in enumerate(archives.items(), 1):
            self.control.checkpoint()
            content_size = tree_size(folder, self.control)
            # 同时容纳待发布包和校验解压副本；目录项和容器头另计估算。
            overhead = sum(
                256 + 4 * len(path.relative_to(folder).as_posix().encode("utf-8"))
                for path in _inventory(folder)
            )
            ensure_space(
                scratch,
                2 * content_size + overhead,
                self.control,
                self.emit,
                node.id,
            )
            staged = scratch / f"{uuid.uuid4().hex}.{fmt}"
            if not handler.pack(
                folder, staged, fmt=fmt, include_directories=True, control=self.control
            ):
                raise RuntimeError(f"归档输出打包失败: {folder}")
            if not staged.is_file() or staged.stat().st_size == 0:
                raise RuntimeError(f"归档输出为空: {folder}")
            self._verify_archive(folder, staged, scratch)
            self.control.checkpoint()
            member_map = {
                path.relative_to(folder).as_posix(): _origin(dataset, path)
                for path in members[folder]
            }
            relative = destination.relative_to(target).as_posix()
            with self.control.commit_section():
                move_no_replace(staged, destination)
                origins[relative] = _combined_origin(list(member_map.values()))
                archive_origins[relative] = member_map
                changes.extend(
                    PathChange(path, destination, path.relative_to(folder).as_posix())
                    for path in members[folder]
                )
                self._active_result = OperationResult(
                    "succeeded",
                    path_changes=tuple(changes),
                    stats={"archives": count, "removed": filtered.stats["removed"]},
                )
                # 校验并发布后逐包回收旧散图，不让整批输入一直占用磁盘。
                delete_owned_path(folder, self.run_dir / ".work")
        for source in reversed(retained):
            self.control.checkpoint()
            if source.is_dir():
                shutil.copystat(source, target / source.relative_to(dataset.root))
        output = self._retained(
            replace(
                dataset, root=target, origins=origins, archive_origins=archive_origins
            ),
            origins,
        )
        return output, self._active_result

    def _clean(self, node, dataset):
        options = CleanOptions(
            enable_ad_scan=node.params["enable_ad_scan"],
            enable_custom_ad_scan=(
                node.params["enable_ad_scan"] and node.params["enable_custom_ad_scan"]
            ),
            custom_ad_dir=str(self.config.custom_ad_dir),
            include_archives=False,
            cleanup_policy="auto",
        )
        validate_options(options)
        workspace = self._scratch(node) / "analysis"
        self._mkdir(workspace)
        service = self.service
        if not dataset.preserve_whitelist:
            service = copy.copy(service)
            service.config = replace(
                service.config,
                extensions=replace(service.config.extensions, misc_whitelist=set()),
            )
        plan = service.analyze_clean(dataset.root, options, workspace)
        if not plan.candidates:
            return dataset, OperationResult("succeeded", stats={"removed": 0})
        decision = ReviewDecision("apply", tuple(item.id for item in plan.candidates))
        result = self._node_result(
            service.apply_clean(plan, decision, owned_root=dataset.root)
        )
        if result.status != "succeeded":
            return dataset, result
        return self._retained(dataset, dataset.origins), result

    def _rename(self, node, dataset):
        options = RenameOptions(**{**node.params, "include_archives": False})
        result = self._node_result(
            self.service.rename(
                dataset.root,
                options,
                report_dir=None,
                owned_root=dataset.root,
            )
        )
        if result.status != "succeeded":
            return dataset, result
        origins = dict(dataset.origins)
        moved = {}
        for change in result.path_changes:
            old_relative = change.old_path.relative_to(dataset.root).as_posix()
            new_relative = change.new_path.relative_to(dataset.root).as_posix()
            moved[new_relative] = _origin(dataset, change.old_path)
            origins.pop(old_relative, None)
        origins.update(moved)
        return self._retained(replace(dataset, origins=origins), origins), result

    def _convert(self, node, dataset):
        options = ConvertOptions(
            **{
                **node.params,
                "include_archives": False,
                "preserve_whitelist": dataset.preserve_whitelist,
            }
        )
        validate_options(options)
        validate_ffmpeg_params(options.custom_params)
        target = self._target(node, dataset)
        scanner = Scanner(
            dataset.root, self.service.config.extensions, self.service.processor
        )
        convert = set()
        copied = set()
        misc = set()
        for _, scan in scanner.run({"clean_non_images": True}, control=self.control):
            convert.update(scan.to_convert)
            misc.update(scan.misc)
            copied.update(scan.to_copy)
        generator = CommandGenerator(
            options.format,
            options.quality,
            options.lossless,
            options.custom_params,
            options.custom_ext,
            webp_compression_level=options.webp_compression_level,
            webp_preset=options.webp_preset,
        )
        extension = generator.get_ext()
        if not extension.startswith("."):
            raise ValueError("custom_ext: 输出扩展名必须以点开头")
        paths = _inventory(dataset.root)
        directories = [path for path in paths if path.is_dir()]
        files = [path for path in paths if path.is_file()]
        destinations = {}
        targets = {}
        expected = convert | copied
        if dataset.preserve_whitelist:
            expected.update(
                path
                for path in misc
                if path.name.lower() in self.config.extensions.misc_whitelist
            )
        for source in files:
            self.control.checkpoint()
            if source not in expected:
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
        ensure_space(
            target,
            2 * tree_size(dataset.root, self.control),
            self.control,
            self.emit,
            node.id,
        )
        scratch = self._scratch(node)
        reports = scratch / "reports"
        self._mkdir(reports)
        try:
            result = self._node_result(
                self.service.convert(dataset.root, target, options, report_dir=reports)
            )
        finally:
            shutil.rmtree(reports)
        if result.status != "succeeded":
            return dataset, result
        actual = {change.old_path: change.new_path for change in result.path_changes}
        if expected != set(actual) or any(
            actual[source] != targets[source] for source in actual
        ):
            raise RuntimeError("转换正式路径映射与预检计划不一致")
        origins = {".": dataset.origins["."]}
        target.mkdir(exist_ok=True)
        for source in directories:
            destination = target / source.relative_to(dataset.root)
            destination.mkdir(parents=True, exist_ok=True)
            origins[destination.relative_to(target).as_posix()] = _origin(
                dataset, source
            )
        for source, destination in targets.items():
            self.control.checkpoint()
            if not destination.is_file():
                raise FileNotFoundError(f"转换成功但产物失联: {destination}")
            origins[destination.relative_to(target).as_posix()] = _origin(
                dataset, source
            )
        # 目录沿用源时间；来源决策绝不读取工作 mtime。
        for source in reversed(directories):
            shutil.copystat(source, target / source.relative_to(dataset.root))
        return self._retained(
            replace(
                dataset,
                root=target,
                origins=origins,
                archive_origins={},
            ),
            origins,
        ), result

    def _upscale(self, node, dataset):
        options = UpscaleOptions(
            bw_model=node.params["bw_model"],
            color_model=node.params["color_model"],
            color_network=node.params["color_network"],
            bw_denoise_level=node.params["bw_denoise_level"],
            color_denoise_level=node.params["color_denoise_level"],
            scale=node.params["scale"],
            include_archives=False,
            preserve_whitelist=dataset.preserve_whitelist,
            export_csv=False,
        )
        validate_options(options)
        paths = _inventory(dataset.root)
        files = {path for path in paths if path.is_file()}
        target = self._target(node, dataset)
        ensure_space(
            target,
            tree_size(dataset.root, self.control),
            self.control,
            self.emit,
            node.id,
        )
        # 白名单准入只属于输入节点；不能用中间节点重新过滤已接纳元数据。
        service = copy.copy(self.service)
        service.config = replace(
            service.config,
            upscaler=replace(service.config.upscaler, device=node.params["device"]),
            extensions=replace(
                service.config.extensions,
                archive=set(),
                misc_whitelist={
                    path.name.lower()
                    for path in files
                    if path.suffix.lower()
                    not in self.config.extensions.all_supported_img
                },
            ),
        )
        result = self._node_result(
            service.upscale(dataset.root, target, options, report_dir=None)
        )
        if result.status != "succeeded":
            return dataset, result
        actual = {}
        destinations = set()
        for change in result.path_changes:
            self.control.checkpoint()
            if change.source_member is not None or change.old_path not in files:
                raise RuntimeError("高清化返回了不属于当前普通副本的来源映射")
            source = change.old_path
            destination = change.new_path
            relative = source.relative_to(dataset.root)
            if destination not in {
                target / relative,
                target / relative.with_suffix(".png"),
            }:
                raise RuntimeError("高清化正式路径映射与来源层级不一致")
            key = destination.relative_to(target).as_posix().casefold()
            if source in actual or key in destinations:
                raise RuntimeError("高清化正式路径映射重复")
            actual[source] = destination
            destinations.add(key)
        if set(actual) != files:
            raise RuntimeError("高清化正式路径映射未完整保留输入数据")
        inventory = _inventory(target)
        if {path for path in inventory if path.is_file()} != set(actual.values()):
            raise RuntimeError("高清化产物与正式路径映射不一致")
        origins = {".": _origin(dataset, dataset.root)}
        for source, destination in actual.items():
            origins[destination.relative_to(target).as_posix()] = _origin(
                dataset, source
            )
        directories = [path for path in inventory if path.is_dir()]
        for destination in directories:
            relative = destination.relative_to(target)
            origins[relative.as_posix()] = _origin(dataset, dataset.root / relative)
        for destination in reversed(directories):
            shutil.copystat(dataset.root / destination.relative_to(target), destination)
        return self._retained(
            replace(dataset, root=target, origins=origins, archive_origins={}), origins
        ), result

    def _dedupe(self, node, dataset):
        options = DedupeOptions(**node.params, policy="keep_newest")
        validate_options(options)
        deduplicator = self.cover_deduplicator
        if options.mode != "cover" or deduplicator is None:
            extensions = replace(self.config.extensions, archive=set(), document=set())
            deduplicator = Deduplicator(extensions, self.config.deduplicator)
        else:
            # 复用已加载的封面模型，但不复用独立工具的归档扫描范围。
            deduplicator = copy.copy(deduplicator)
            deduplicator.ext_config = replace(
                self.config.extensions, archive=set(), document=set()
            )
        groups = deduplicator.run(
            [dataset.root],
            options.mode,
            options.threshold,
            self.service._progress,
            control=self.control,
        )
        if options.mode != "cover":
            for relative, origin in dataset.origins.items():
                path = dataset.root / relative
                if relative != "." and path.is_dir() and len(origin.source_paths) == 1:
                    source = Path(origin.source_paths[0])
                    expanded_name = f"{source.stem} ({source.suffix[1:].lower()})"
                    if (
                        "!/" not in origin.source_paths[0]
                        and source.suffix.lower() in self.config.extensions.archive
                        and expanded_name.casefold() == path.name.casefold()
                    ):
                        group = f"workflow-expanded:{source.stem.casefold()}"
                        groups.setdefault(group, []).append(DuplicateItem(path, False))
        plan = build_duplicate_plan(groups)
        if not plan.candidates:
            return dataset, OperationResult("succeeded", stats={"removed": 0})
        modified = {
            candidate.id: _origin(dataset, candidate.path).mtime_ns
            for candidate in plan.candidates
        }
        # 自动保留策略使用输入快照时间，而不是整理后的副本时间。
        plan = replace(
            plan,
            candidates=tuple(
                replace(candidate, mtime_ns=modified[candidate.id])
                for candidate in plan.candidates
            ),
        )
        decision = ReviewDecision(
            "apply", tuple(natsorted(select_newest(plan, modified)))
        )
        result = self._node_result(
            self.service.apply_duplicates(
                plan,
                decision,
                owned_root=dataset.root,
                verify_content=options.mode == "cover",
            )
        )
        if result.status != "succeeded":
            return dataset, result
        return self._retained(dataset, dataset.origins), result

    def _bind(self, node, dataset):
        options = BindOptions(
            **{**node.params, "preserve_whitelist": dataset.preserve_whitelist}
        )
        validate_options(options)
        target = self._target(node, dataset)
        ensure_space(
            target,
            tree_size(dataset.root, self.control),
            self.control,
            self.emit,
            node.id,
        )
        result = self._node_result(self.service.bind([dataset.root], target, options))
        if result.status != "succeeded":
            return dataset, result
        if not result.path_changes:
            raise ValueError("装订未产生图片；不发布空合集")
        origins = {}
        for change in result.path_changes:
            if change.source_member is not None:
                raise RuntimeError("目录装订不能产生归档成员映射")
            origin = _origin(dataset, change.old_path)
            relative = change.new_path.relative_to(target).as_posix()
            if relative in origins:
                raise ValueError(f"装订路径映射重复: {relative}")
            origins[relative] = origin
        origins["."] = _combined_origin(list(origins.values()))
        return self._retained(
            replace(
                dataset,
                root=target,
                origins=origins,
                archive_origins={},
            ),
            origins,
        ), result
