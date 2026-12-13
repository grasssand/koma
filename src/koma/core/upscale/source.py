"""预览和正式处理共用的只读来源清单与稳定页面身份。"""

import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from itertools import chain
from pathlib import Path, PurePosixPath

from natsort import natsorted

from koma.config import GlobalConfig
from koma.core.archive import ArchiveHandler
from koma.core.task import TaskControl


@dataclass(frozen=True)
class SourceStamp:
    size: int
    mtime_ns: int
    device: int
    inode: int


def _plain_path(path: Path) -> Path:
    """先检查原路径链，不能先 resolve 抹掉链接身份。"""
    path = Path(os.path.abspath(path))
    for part in (path, *path.parents):
        if part.is_symlink() or part.is_junction():
            raise ValueError(f"路径不能包含链接或 junction：{part}")
    return path


def stamp(path: Path) -> SourceStamp:
    path = _plain_path(path)
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"来源不是普通文件：{path}")
    return SourceStamp(info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino)


@dataclass(frozen=True)
class SourcePage:
    source: Path
    member: str | None
    path: Path
    relative: Path
    snapshot: SourceStamp

    @property
    def key(self) -> str:
        return self.source.as_posix() + ("!/" + self.member if self.member else "")

    @property
    def page_id(self) -> str:
        value = f"{self.key}\0{self.snapshot.size}:{self.snapshot.mtime_ns}:{self.snapshot.device}:{self.snapshot.inode}"
        return hashlib.sha256(value.encode("utf-8")).hexdigest()


class _Namespace:
    """同时检查大小写别名、文件重复和文件/目录前缀冲突。"""

    def __init__(self) -> None:
        self.entries: dict[str, tuple[str, bool]] = {}

    def add(self, relative: Path, *, directory: bool = False) -> None:
        parts = relative.parts
        if (
            relative.is_absolute()
            or not parts
            or any(
                part in {"", ".", ".."} or any(c in part for c in "\\:\0")
                for part in parts
            )
        ):
            raise ValueError(f"不安全的相对路径：{relative}")
        for index in range(1, len(parts) + 1):
            name = "/".join(parts[:index])
            is_dir = index < len(parts) or directory
            key = name.casefold()
            previous = self.entries.get(key)
            if previous is not None:
                if previous != (name, is_dir) or not is_dir:
                    raise ValueError(f"目标路径冲突：{previous[0]} 与 {name}")
            else:
                self.entries[key] = (name, is_dir)


class SourceInventory:
    def __init__(
        self,
        config: GlobalConfig,
        source: Path,
        workspace: Path,
        *,
        include_archives: bool,
        preserve_whitelist: bool,
        control: TaskControl,
    ) -> None:
        self.source = _plain_path(source)
        parent = _plain_path(workspace)
        if parent == self.source or self.source in parent.parents:
            raise ValueError("解压工作区不能位于来源目录中")
        parent.mkdir(parents=True, exist_ok=True)
        self._workspace = Path(tempfile.mkdtemp(prefix="upscale-source-", dir=parent))
        self._config = config
        self._control = control
        self._include_archives = include_archives
        self._preserve_whitelist = preserve_whitelist
        self._handler = ArchiveHandler(config.extensions)
        self._files: dict[Path, SourceStamp] = {}
        self._extracted: dict[Path, SourceStamp] = {}
        self._tree: tuple[str, ...] = ()
        self.pages: tuple[SourcePage, ...] = ()
        self.carried: tuple[SourcePage, ...] = ()
        self.ignored: tuple[tuple[SourcePage, str], ...] = ()
        self.archives: dict[Path, tuple[Path, tuple[Path, ...]]] = {}
        self.directories: tuple[Path, ...] = ()
        self.ignored_files = 0
        try:
            self._scan()
        except BaseException:
            self.close()
            raise

    def _walk(self) -> tuple[tuple[Path, ...], tuple[str, ...]]:
        files: list[Path] = []
        tree: list[str] = []
        namespace = _Namespace()

        def visit(directory: Path) -> None:
            for entry in natsorted(directory.iterdir(), key=lambda p: p.name):
                self._control.checkpoint()
                _plain_path(entry)
                relative = entry.relative_to(self.source)
                is_dir = entry.is_dir()
                namespace.add(relative, directory=is_dir)
                tree.append(relative.as_posix() + ("/" if is_dir else ""))
                if is_dir:
                    visit(entry)
                else:
                    stamp(entry)
                    files.append(entry)

        visit(self.source)
        return tuple(files), tuple(tree)

    def _archive_members(self, archive: Path) -> None:
        """在提取前检查成员命名，避免大小写不敏感磁盘上先覆盖再发现。"""
        namespace = _Namespace()
        if archive.suffix.casefold() in {".zip", ".cbz"}:
            with zipfile.ZipFile(archive) as stream:
                entries = []
                for info in stream.infolist():
                    self._control.checkpoint()
                    mode = info.external_attr >> 16
                    if info.flag_bits & 1:
                        raise ValueError(f"加密压缩包需要口令：{archive}")
                    if stat.S_IFMT(mode) not in {0, stat.S_IFREG, stat.S_IFDIR}:
                        raise ValueError(f"压缩包包含链接或特殊文件：{info.filename}")
                    entries.append((info.filename, info.is_dir()))
        else:
            if not self._handler.seven_zip:
                raise RuntimeError(f"缺少 7-Zip，无法解压：{archive}")
            result = subprocess.run(
                [
                    self._handler.seven_zip,
                    "l",
                    "-slt",
                    "-ba",
                    "-sccUTF-8",
                    "-p",
                    "--",
                    str(archive),
                ],
                capture_output=True,
                stdin=subprocess.DEVNULL,
                creationflags=self._handler._get_creation_flags(),
            )
            self._control.checkpoint()
            if result.returncode:
                raise RuntimeError(f"无法读取归档（可能损坏或需要口令）：{archive}")
            entries = []
            for block in (
                result.stdout.decode("utf-8").replace("\r\n", "\n").split("\n\n")
            ):
                fields = dict(
                    line.split(" = ", 1) for line in block.splitlines() if " = " in line
                )
                if "Path" not in fields:
                    continue
                if (
                    fields.get("Encrypted") == "+"
                    or any(
                        field in fields
                        for field in ("Symbolic Link", "Hard Link", "Reparse Point")
                    )
                    or "l" in fields.get("Attributes", "").lower()
                    or fields.get("Mode", "").startswith("l")
                ):
                    raise ValueError(f"归档包含加密或链接成员：{archive}")
                entries.append(
                    (
                        fields["Path"].replace("\\", "/"),
                        fields.get("Folder") == "+"
                        or "D" in fields.get("Attributes", ""),
                    )
                )
        # Windows 临时目录可能使用 8.3 短名，校验基准需与成员路径一样展开。
        base = self._workspace.resolve(strict=True)
        for name, directory in entries:
            if not self._handler._is_safe_member(base, name):
                raise ValueError(f"归档包含越界路径：{name}")
            namespace.add(Path(*PurePosixPath(name).parts), directory=directory)

    def _scan(self) -> None:
        self._control.checkpoint()
        if self.source.is_dir():
            files, self._tree = self._walk()
        else:
            stamp(self.source)
            if self.source.suffix.casefold() not in {
                extension.casefold() for extension in self._config.extensions.archive
            }:
                raise ValueError("输入必须是文件夹或支持的压缩包")
            files = (self.source,)
        pages: list[SourcePage] = []
        carried: list[SourcePage] = []
        ignored: list[tuple[SourcePage, str]] = []
        images = {ext.casefold() for ext in self._config.extensions.all_supported_img}
        archives = {ext.casefold() for ext in self._config.extensions.archive}
        whitelist = {name.casefold() for name in self._config.extensions.misc_whitelist}

        def accept(
            path: Path, source: Path, member: str | None, relative: Path
        ) -> None:
            self._control.checkpoint()
            page = SourcePage(source, member, path, relative, self._files[source])
            if path.suffix.casefold() in images:
                pages.append(page)
            elif (
                self._preserve_whitelist
                and path.suffix.casefold() not in archives
                and path.name.casefold() in whitelist
            ):
                carried.append(page)
            else:
                self.ignored_files += 1
                if member is not None or path.suffix.casefold() not in archives:
                    reason = (
                        "白名单文件携带已关闭"
                        if path.name.casefold() in whitelist
                        else "非图片且不在白名单中"
                    )
                    ignored.append((page, reason))

        for file in files:
            self._control.checkpoint()
            self._files[file] = stamp(file)
            relative = (
                file.relative_to(self.source)
                if self.source.is_dir()
                else Path(file.name)
            )
            if file.suffix.casefold() in archives and (
                self._include_archives or file == self.source
            ):
                prefix = (
                    relative.parent / f"{file.stem}({file.suffix[1:]})"
                    if file != self.source
                    else Path()
                )
                self._archive_members(file)
                result = self._handler.extract(
                    file,
                    self._workspace,
                    unwrap_single_directory=False,
                    control=self._control,
                )
                if stamp(file) != self._files[file]:
                    raise RuntimeError(f"来源归档在读取时发生变化：{file}")
                directories: list[Path] = []
                extracted_files: set[Path] = set()
                for path in self._handler._iter_files(
                    result.root, include_directories=True, control=self._control
                ):
                    if path.is_dir():
                        directories.append(path.relative_to(result.root))
                    else:
                        extracted_files.add(path)
                self.archives[file] = (prefix, tuple(directories))
                mapped_files: set[Path] = set()
                for member, path in natsorted(
                    result.members.items(), key=lambda item: item[0]
                ):
                    _plain_path(path)
                    if not path.is_relative_to(result.root) or not path.exists():
                        raise ValueError(f"归档内容映射不完整或越界：{file}!/{member}")
                    if path.is_dir():
                        continue
                    mapped_files.add(path)
                    self._extracted[path] = stamp(path)
                    member = PurePosixPath(member.replace("\\", "/")).as_posix()
                    accept(
                        path, file, member, prefix / Path(*PurePosixPath(member).parts)
                    )
                if mapped_files != extracted_files:
                    raise ValueError(f"归档内容映射与解压内容不一致：{file}")
            else:
                accept(file, file, None, relative)
        self.directories = tuple(
            Path(name[:-1]) for name in self._tree if name.endswith("/")
        )
        self.pages = tuple(natsorted(pages, key=lambda page: page.relative.as_posix()))
        self.carried = tuple(
            natsorted(carried, key=lambda page: page.relative.as_posix())
        )
        self.ignored = tuple(natsorted(ignored, key=lambda item: item[0].key))
        self.verify()

    def extracted_stamp(self, path: Path) -> SourceStamp:
        """返回解压时记录的成员指纹；SourcePage.snapshot 标识原归档。"""
        return self._extracted[path]

    def verify(self) -> None:
        self._control.checkpoint()
        _plain_path(self.source)
        if self.source.is_dir():
            files, tree = self._walk()
            if tree != self._tree or set(files) != self._files.keys():
                raise RuntimeError(f"来源文件集合发生变化：{self.source}")
        for path, expected in chain(self._files.items(), self._extracted.items()):
            self._control.checkpoint()
            if stamp(path) != expected:
                raise RuntimeError(f"来源发生变化：{path}")

    def close(self) -> None:
        """仅删除本清单独占的解压区，不删除调用方工作区或来源。"""
        if self._workspace.exists():
            shutil.rmtree(self._workspace)
