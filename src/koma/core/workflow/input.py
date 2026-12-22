"""按顶层单元惰性读取源快照，只向工作数据集接纳图片和可选白名单。"""

import logging
import os
import shutil
import stat
import subprocess
import tempfile
import zipfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from koma.config import GlobalConfig
from koma.core.archive import ArchiveHandler
from koma.core.cleanup import require_owned_path
from koma.core.file_safety import move_no_replace
from koma.core.task import TaskControl, TaskEvent
from koma.core.upscale.cli import CLI_BATCH_SIZE
from koma.core.upscale.processor import OUTPUT_SIZE_FACTORS
from koma.core.workflow.model import Dataset, Origin, WorkflowNode
from koma.core.workflow.storage import (
    UPSCALE_WINDOW_BYTES,
    UPSCALE_WINDOW_UNITS,
    ensure_space,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceEntry:
    relative: str
    directory: bool
    stamp: tuple[int, int, int, int]


@dataclass(frozen=True)
class InputUnit:
    """一个顶层目录、归档或根目录散文件组；相对路径始终相对于源根。"""

    relative: str
    entries: tuple[SourceEntry, ...]


@dataclass(frozen=True)
class _Member:
    name: str
    directory: bool
    size: int | None
    link: bool = False
    original_name: str | None = None


def _archive_members(
    path: Path, handler: ArchiveHandler, control: TaskControl
) -> tuple[_Member, ...] | None:
    control.checkpoint()
    if path.suffix.lower() in {".zip", ".cbz"}:
        with zipfile.ZipFile(path) as archive:
            members = []
            for info in archive.infolist():
                control.checkpoint()
                # 与解压使用同一 Unicode 名称，原始名称仍保留作安全校验。
                members.append(
                    _Member(
                        info.filename,
                        info.is_dir(),
                        info.file_size,
                        stat.S_ISLNK(info.external_attr >> 16),
                        info.orig_filename
                        if info.orig_filename != info.filename
                        else None,
                    )
                )
        control.checkpoint()
        return tuple(members)
    if not handler.seven_zip:
        logger.warning("归档展开大小未知（未找到 7-Zip）: %s", path)
        return None
    try:
        result = subprocess.run(
            [handler.seven_zip, "l", "-slt", "-ba", "-sccUTF-8", str(path.resolve())],
            check=True,
            capture_output=True,
            creationflags=handler._get_creation_flags(),
        )
        control.checkpoint()
        listing = result.stdout.decode("utf-8", errors="strict").replace("\r\n", "\n")
        members = []
        for block in listing.split("\n\n"):
            control.checkpoint()
            fields = dict(
                line.split(" = ", 1) for line in block.splitlines() if " = " in line
            )
            if "Path" not in fields:
                continue
            name = fields["Path"].replace("\\", "/")
            directory = (
                fields.get("Folder") == "+"
                or fields.get("Attributes", "").startswith("D")
                or fields.get("Mode", "").startswith("d")
                or name.endswith("/")
            )
            raw_size = fields.get("Size", "")
            size = int(raw_size) if raw_size.isascii() and raw_size.isdigit() else None
            link = (
                any(
                    key in fields
                    for key in ("Symbolic Link", "Hard Link", "Reparse Point")
                )
                or "l" in fields.get("Attributes", "")
                or "L" in fields.get("Attributes", "")
                or fields.get("Mode", "").startswith("l")
            )
            members.append(_Member(name, directory, size, link))
        if not members and listing.strip():
            logger.warning("归档展开大小未知（无法识别 7-Zip 清单）: %s", path)
            return None
        return tuple(members)
    except (OSError, subprocess.SubprocessError, UnicodeError) as error:
        control.checkpoint()
        logger.warning("归档展开大小未知（7-Zip 清单不可用）: %s: %s", path, error)
        return None


def _declared_size(members: tuple[_Member, ...] | None) -> int | None:
    if members is None:
        return None
    total = 0
    for member in members:
        if not member.directory:
            if member.size is None:
                return None
            total += member.size
    return total


def archive_size(
    path: Path, handler: ArchiveHandler, control: TaskControl
) -> int | None:
    """仅按 ZIP 声明/7-Zip 清单求展开文件总量；未知时记录诊断并返回 None。"""
    size = _declared_size(_archive_members(Path(path), handler, control))
    if size is None:
        logger.warning("归档展开大小未知，不能以压缩大小推导上限: %s", path)
    return size


def _no_links(path: Path) -> None:
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink() or ancestor.is_junction():
            raise ValueError(f"输入或工作路径不能经过链接: {ancestor}")


def _stamp(path: Path) -> tuple[int, int, int, int]:
    value = path.lstat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


class InputLoader:
    def __init__(
        self,
        source: Path,
        manifest: list[SourceEntry],
        config: GlobalConfig,
        input_node: WorkflowNode,
        work: Path,
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
    ):
        self.source = Path(source).absolute()
        self.work = Path(work).absolute()
        self.config = config
        self.node = input_node
        self.control = control
        self.emit = emit
        self.handler = ArchiveHandler(config.extensions)
        self.include_archives = input_node.params["include_archives"]
        self.preserve_whitelist = input_node.params["preserve_whitelist"]
        self._images = {value.lower() for value in config.extensions.all_supported_img}
        self._archives = {value.lower() for value in config.extensions.archive}
        self._whitelist = {value.lower() for value in config.extensions.misc_whitelist}
        _no_links(self.source)
        _no_links(self.work)
        if self.work == self.source or self.work.is_relative_to(self.source):
            raise ValueError("工作目录不能位于只读输入目录内")
        self._entries = {}
        for entry in manifest:
            control.checkpoint()
            relative = PurePosixPath(entry.relative)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or "\\" in entry.relative
                or ":" in entry.relative
                or "\x00" in entry.relative
                or relative.as_posix() != entry.relative
            ):
                raise ValueError(f"无效的源快照路径: {entry.relative}")
            if entry.relative in self._entries:
                raise ValueError(f"重复的源快照路径: {entry.relative}")
            self._entries[entry.relative] = entry
        if "." not in self._entries or not self._entries["."].directory:
            raise ValueError("输入快照缺少根目录")
        self.source_sizes = {
            str(self.source / entry.relative): entry.stamp[2]
            for entry in manifest
            if not entry.directory
        }
        self._expansion_paths = self._preflight_expansions()
        top_level_directories = {
            entry.relative.casefold(): entry.relative
            for entry in self._entries.values()
            if entry.directory and len(PurePosixPath(entry.relative).parts) == 1
        }
        grouped: dict[str, list[SourceEntry]] = {}
        for entry in manifest:
            if entry.relative == ".":
                continue
            relative = PurePosixPath(entry.relative)
            first = relative.parts[0]
            if len(relative.parts) > 1 or entry.directory:
                key = first
            elif self.include_archives and self._is_archive(relative):
                key = entry.relative
                if len(relative.parts) == 1:
                    directory = top_level_directories.get(
                        relative.with_suffix("").as_posix().casefold()
                    )
                    if directory is not None:
                        key = directory
            else:
                key = "."
            grouped.setdefault(key, []).append(entry)
        self.units = [
            InputUnit(key, tuple(entries)) for key, entries in grouped.items()
        ]
        if not self.units:
            self.units = [InputUnit(".", ())]

    def estimate_space(self, nodes: list[WorkflowNode]) -> int:
        """估算累计结果加最大临时副本；不读取图片或归档内容。

        归档仅以压缩文件大小作为输入参考，不是展开上限；加载时另按声明
        大小检查。高清系数逐节点相乘，转换沿用两倍体积预算，清理/查重不
        预先假定能省空间。已完成节点及时回收，不累计所有历史副本。
        """
        # 每项为图片字节、携带字节、已知图片数；归档内容未知，不猜页数。
        units: list[tuple[int, int, int]] = []
        for unit in self.units:
            images = carried = pages = 0
            for entry in unit.entries:
                self.control.checkpoint()
                if entry.directory:
                    continue
                path = PurePosixPath(entry.relative)
                if self._is_archive(path):
                    if self.include_archives:
                        images += entry.stamp[2]
                elif self._admit(path):
                    if path.suffix.lower() in self._images:
                        images += entry.stamp[2]
                        pages += 1
                    else:
                        carried += entry.stamp[2]
            units.append((images, carried, pages))

        extra = 0
        for node in nodes:
            self.control.checkpoint()
            if node.kind not in {"upscale", "convert", "bind", "output"} or (
                node.kind == "output" and node.params["archive_mode"] != "pack"
            ):
                continue
            sizes = [images + carried for images, carried, _ in units]
            if node.kind == "upscale":
                # 覆盖所有可能的相邻窗口：归档实际页数可能让收批位置提前。
                # 最后一单元可以越过界限，大单本不再拆分。
                window: deque[tuple[int, int]] = deque()
                window_bytes = window_pages = 0
                for size, (_, _, pages) in zip(sizes, units, strict=True):
                    window.append((size, pages))
                    window_bytes += size
                    window_pages += pages
                    while (
                        len(window) > UPSCALE_WINDOW_UNITS
                        or window_pages - pages >= CLI_BATCH_SIZE
                        or window_bytes - size >= UPSCALE_WINDOW_BYTES
                    ):
                        old_size, old_pages = window.popleft()
                        window_bytes -= old_size
                        window_pages -= old_pages
                    extra = max(extra, window_bytes)
                factor = OUTPUT_SIZE_FACTORS[node.params["scale"]]
                units = [
                    (images * factor, carried, pages)
                    for images, carried, pages in units
                ]
            elif node.kind == "convert":
                extra = max(extra, max(sizes, default=0))
                units = [
                    (2 * images, carried, pages) for images, carried, pages in units
                ]
            elif node.kind == "bind":
                # 装订要等全库齐备，新合集与旧副本同时存在。
                extra = max(extra, sum(sizes))
                units = [
                    (
                        sum(images for images, _, _ in units),
                        sum(carried for _, carried, _ in units),
                        sum(pages for _, _, pages in units),
                    )
                ]
            elif node.kind == "output" and node.params["archive_mode"] == "pack":
                # 打包后逐包复验：原内容之外，还需要新包和解压校验副本。
                overhead = sum(
                    256 + 4 * len(entry.relative.encode("utf-8"))
                    for entry in self._entries.values()
                )
                extra = max(extra, 2 * max(sizes, default=0) + overhead)
        return sum(images + carried for images, carried, _ in units) + extra

    def _log(self, message: str) -> None:
        self.emit(TaskEvent(self.control.task_id, self.node.id, "log", message))

    def _is_archive(self, path: PurePosixPath) -> bool:
        return path.suffix.lower() in self._archives

    def _admit(self, path: PurePosixPath) -> bool:
        if self._is_archive(path):
            return False
        return path.suffix.lower() in self._images or (
            self.preserve_whitelist and path.name.lower() in self._whitelist
        )

    def _preflight_expansions(self) -> dict[str, str]:
        if not self.include_archives:
            return {}
        occupied = {
            entry.relative.casefold()
            for entry in self._entries.values()
            if entry.directory or not self._is_archive(PurePosixPath(entry.relative))
        }
        targets = {}
        archives = sorted(
            (
                entry
                for entry in self._entries.values()
                if not entry.directory
                and self._is_archive(PurePosixPath(entry.relative))
            ),
            key=lambda entry: (entry.relative.casefold(), entry.relative),
        )
        for entry in archives:
            self.control.checkpoint()
            path = PurePosixPath(entry.relative)
            name = f"{path.stem} ({path.suffix[1:].lower()})"
            target = path.with_name(name)
            duplicate_suffix = 2
            while target.as_posix().casefold() in occupied:
                target = path.with_name(f"{name} ({duplicate_suffix})")
                duplicate_suffix += 1
            target_name = target.as_posix()
            occupied.add(target_name.casefold())
            targets[entry.relative] = target_name
            if target != path:
                self._log(f"归档展开目录: {entry.relative} -> {target_name}")
        return targets

    def _verify(self, entry: SourceEntry) -> None:
        self.control.checkpoint()
        path = self.source / entry.relative
        _no_links(path)
        info = path.lstat()
        directory = stat.S_ISDIR(info.st_mode)
        if (
            directory != entry.directory
            or not (directory or stat.S_ISREG(info.st_mode))
            or _stamp(path) != entry.stamp
        ):
            raise RuntimeError(f"源快照已变化: {path}")

    def _origin(self, entry: SourceEntry) -> Origin:
        return Origin((str(self.source / entry.relative),), entry.stamp[3])

    def _copy(self, entry: SourceEntry, target: Path) -> None:
        self._verify(entry)
        ensure_space(target, entry.stamp[2], self.control, self.emit, self.node.id)
        _no_links(target)
        require_owned_path(target.parent, self.work)
        self._verify(entry)
        with (
            (self.source / entry.relative).open("rb") as source,
            target.open("xb") as output,
        ):
            while True:
                self.control.checkpoint()
                block = source.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
        self._verify(entry)

    def _validate_members(self, members: tuple[_Member, ...], root: Path) -> None:
        occupied: dict[str, tuple[str, bool]] = {}
        for member in members:
            self.control.checkpoint()
            if member.original_name is not None and not self.handler._is_safe_member(
                root, member.original_name
            ):
                raise ValueError(f"压缩包含越界路径或链接: {member.original_name}")
            if (
                "\\" in member.name
                or member.link
                or not self.handler._is_safe_member(root, member.name)
            ):
                raise ValueError(f"压缩包含越界路径或链接: {member.name}")
            path = PurePosixPath(member.name)
            if not path.parts:
                if not member.directory:
                    raise ValueError("归档包含空文件名")
                continue
            if os.name == "nt" and any(
                part.rstrip(" .") != part or any(char in '<>"|?*' for char in part)
                for part in path.parts
            ):
                raise ValueError(f"归档成员名不能原样保留: {member.name}")
            paths = [
                (parent, True) for parent in reversed(path.parents) if parent.parts
            ]
            paths.append((path, member.directory))
            for current, directory in paths:
                name = current.as_posix()
                key = name.casefold()
                previous = occupied.get(key)
                if previous is not None and (
                    previous != (name, directory) or not directory
                ):
                    raise FileExistsError(f"归档成员路径冲突: {member.name}")
                occupied[key] = (name, directory)

    def _extract(self, entry: SourceEntry, dataset: Dataset, scratch: Path) -> None:
        self._verify(entry)
        require_owned_path(dataset.root, self.work)
        require_owned_path(scratch, self.work)
        source = self.source / entry.relative
        if source.suffix.lower() not in {".zip", ".cbz"} and not self.handler.seven_zip:
            raise RuntimeError(f"未找到 7-Zip，无法解压: {source.name}")
        members = _archive_members(source, self.handler, self.control)
        self._verify(entry)
        sizes = {}
        if members is not None:
            for member in members:
                if not member.directory and member.size is not None:
                    sizes[f"{source}!/{member.name}"] = member.size
            self.source_sizes.update(sizes)
            dataset.source_sizes.update(sizes)
        required = _declared_size(members)
        if required is None:
            self._log(
                f"归档展开大小未知，不能以压缩大小推导上限；仅检查安全余量: {source}"
            )
        ensure_space(scratch, required or 0, self.control, self.emit, self.node.id)
        scratch.mkdir(parents=True, exist_ok=True)
        workspace = Path(tempfile.mkdtemp(prefix="archive-", dir=scratch))
        extracted = workspace / source.stem
        extracted.mkdir()
        if members is not None:
            self._validate_members(members, extracted)
        # 复用归档处理器的路径/链接检查，但不使用会自动删除失败现场的 extract()。
        require_owned_path(dataset.root, self.work)
        require_owned_path(extracted, self.work)
        self._verify(entry)
        if source.suffix.lower() in {".zip", ".cbz"}:
            success = self.handler._extract_zipfile(
                source, extracted, control=self.control
            )
        else:
            success = self.handler._extract_7z(source, extracted, control=self.control)
        if not success:
            raise RuntimeError(f"解压失败: {source.name}")
        self._verify(entry)
        paths = []

        def fail(error: OSError) -> None:
            raise error

        for folder, directories, files in extracted.walk(on_error=fail):
            self.control.checkpoint()
            paths.extend(folder / name for name in directories + files)
        for path in paths:
            self.control.checkpoint()
            info = path.lstat()
            if (
                path.is_symlink()
                or path.is_junction()
                or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode))
            ):
                raise ValueError(f"解压结果包含链接或非常规文件: {path}")
            require_owned_path(path, self.work)
            path.chmod(stat.S_IMODE(info.st_mode) | stat.S_IWUSR)
            if path.is_file():
                member = path.relative_to(extracted).as_posix()
                key = f"{source}!/{member}"
                self.source_sizes[key] = info.st_size
                dataset.source_sizes[key] = info.st_size
        content_root = extracted
        top_level = list(extracted.iterdir())
        if len(top_level) == 1 and top_level[0].is_dir():
            content_root = top_level[0]
        if content_root != extracted:
            paths.remove(content_root)
        relative = PurePosixPath(self._expansion_paths[entry.relative])
        destination = dataset.root / relative
        destination.mkdir()
        origin = self._origin(entry)
        dataset.origins[relative.as_posix()] = origin
        # 所有目录（含空目录）保留；文件只接纳选中类型，绝不递归解开归档成员。
        paths.sort(
            key=lambda item: (
                len(item.relative_to(content_root).parts),
                item.as_posix(),
            )
        )
        for path in paths:
            self.control.checkpoint()
            output_relative = path.relative_to(content_root)
            member = path.relative_to(extracted)
            target = destination / output_relative
            if path.is_dir():
                target.mkdir()
            elif self._admit(PurePosixPath(member.as_posix())):
                move_no_replace(path, target)
            else:
                continue
            dataset.origins[target.relative_to(dataset.root).as_posix()] = Origin(
                tuple(f"{name}!/{member.as_posix()}" for name in origin.source_paths),
                origin.mtime_ns,
            )
        self._verify(entry)
        self.control.checkpoint()
        # 只有全部接纳成功后，才移除垃圾和该归档的提取现场。
        shutil.rmtree(workspace)

    def materialize(self, unit: InputUnit, target: Path) -> Dataset:
        """将一个单元装入全新工作根；任何失败均保留目标和解压现场。"""
        self.control.checkpoint()
        if not any(unit is candidate for candidate in self.units):
            raise ValueError("输入单元不属于此加载器")
        target = Path(target).absolute()
        _no_links(target)
        if (
            target.name != self.source.name
            or target == self.work
            or not target.is_relative_to(self.work)
            or target.is_relative_to(self.source)
            or self.source.is_relative_to(target)
        ):
            raise ValueError("输入目标必须是独占工作目录内、保持源根名称的全新目录")
        root_entry = self._entries["."]
        self._verify(root_entry)
        for entry in unit.entries:
            self._verify(entry)
        target.mkdir(parents=True, exist_ok=False)
        dataset = Dataset(
            target,
            {".": self._origin(root_entry)},
            include_archives=False,
            preserve_whitelist=self.preserve_whitelist,
            source_sizes={
                str(self.source / entry.relative): entry.stamp[2]
                for entry in unit.entries
                if not entry.directory
            },
        )
        for entry in sorted(
            unit.entries, key=lambda item: len(PurePosixPath(item.relative).parts)
        ):
            self.control.checkpoint()
            if entry.directory:
                path = target / entry.relative
                path.mkdir()
                dataset.origins[entry.relative] = self._origin(entry)
        scratch = None
        for entry in unit.entries:
            self.control.checkpoint()
            if entry.directory:
                continue
            relative = PurePosixPath(entry.relative)
            if self.include_archives and self._is_archive(relative):
                if scratch is None:
                    scratch = Path(
                        tempfile.mkdtemp(prefix="_input-extract-", dir=target.parent)
                    )
                self._extract(entry, dataset, scratch)
            elif self._admit(relative):
                self._copy(entry, target / entry.relative)
                dataset.origins[entry.relative] = self._origin(entry)
        for entry in unit.entries:
            self._verify(entry)
        self._verify(root_entry)
        if scratch is not None:
            shutil.rmtree(scratch)
        return dataset
