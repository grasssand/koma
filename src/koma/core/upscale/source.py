"""预览和正式处理共用的只读来源清单与稳定页面身份。"""

import hashlib
import os
import stat
import subprocess
import zipfile
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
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


def archive_members(
    archive: Path,
    workspace: Path,
    handler: ArchiveHandler,
    control: TaskControl,
    stream: zipfile.ZipFile | None,
) -> tuple[list[tuple[str, bool]], int | None]:
    """校验归档清单，同时统计展开字节数，未知时只能单包处理。"""
    control.checkpoint()
    entries = []
    unpacked: int | None = 0
    if stream is not None:
        for info in stream.infolist():
            control.checkpoint()
            mode = info.external_attr >> 16
            if info.flag_bits & 1:
                raise ValueError(f"加密压缩包需要口令：{archive}")
            if stat.S_IFMT(mode) not in {0, stat.S_IFREG, stat.S_IFDIR}:
                raise ValueError(f"压缩包包含链接或特殊文件：{info.filename}")
            entries.append((info.filename, info.is_dir()))
            unpacked += info.file_size
    else:
        if not handler.seven_zip:
            raise RuntimeError(f"缺少 7-Zip，无法解压：{archive}")
        result = subprocess.run(
            [
                handler.seven_zip,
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
            creationflags=handler._get_creation_flags(),
        )
        control.checkpoint()
        if result.returncode:
            raise RuntimeError(f"无法读取归档（可能损坏或需要口令）：{archive}")
        listing = result.stdout.decode("utf-8").replace("\r\n", "\n")
        for block in listing.split("\n\n"):
            control.checkpoint()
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
            directory = fields.get("Folder") == "+" or "D" in fields.get(
                "Attributes", ""
            )
            entries.append((fields["Path"].replace("\\", "/"), directory))
            if not directory and unpacked is not None:
                size = fields.get("Size", "")
                unpacked = (
                    unpacked + int(size) if size.isascii() and size.isdigit() else None
                )
    # Windows 临时目录可能使用 8.3 短名，校验基准需与成员路径一样展开。
    base = workspace.resolve(strict=True)
    namespace = _Namespace()
    for name, directory in entries:
        control.checkpoint()
        if not handler._is_safe_member(base, name):
            raise ValueError(f"归档包含越界路径：{name}")
        namespace.add(Path(*PurePosixPath(name).parts), directory=directory)
    return entries, unpacked


def open_zip(archive: Path | None) -> zipfile.ZipFile | nullcontext[None]:
    """ZIP 的清单和选页共用一个打开的文件，其他格式由 7-Zip 处理。"""
    if archive is not None and archive.suffix.casefold() in {".zip", ".cbz"}:
        return zipfile.ZipFile(archive)
    return nullcontext()


def extract_7z_samples(
    handler: ArchiveHandler,
    samples: tuple[SourcePage, ...],
    folder: Path,
    control: TaskControl,
) -> None:
    """只向空白快照目录提取校验过的样本，固实归档只启动一次解压。"""
    archive = samples[0].source
    if not handler.seven_zip:
        raise RuntimeError(f"缺少 7-Zip，无法解压：{archive}")
    control.checkpoint()
    result = subprocess.run(
        [
            handler.seven_zip,
            "x",
            "-spd",
            "-ssc",
            "-r-",
            "-p",
            "-aos",
            f"-o{folder}",
            *(f"-i!{page.path}" for page in samples),
            "--",
            str(archive),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=handler._get_creation_flags(),
    )
    control.checkpoint()
    if result.returncode:
        raise RuntimeError(f"无法提取选中的预览图片：{archive}")
    extracted = {
        path.relative_to(folder)
        for path in handler._iter_files(folder, control=control)
    }
    if extracted != {page.path for page in samples}:
        raise ValueError(f"归档内容与预览样本不一致：{archive}")


@dataclass
class SourceBatch:
    """散图或一本归档的来源清单。归档路径在解压前为包内相对路径。"""

    prefix: Path = Path()
    directories: list[Path] = field(default_factory=list)
    pages: list[SourcePage] = field(default_factory=list)
    carried: list[SourcePage] = field(default_factory=list)
    ignored: list[tuple[SourcePage, str]] = field(default_factory=list)
    unpacked_size: int | None = 0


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
        check_space: Callable[[int, int], None] | None = None,
    ) -> None:
        self.source = _plain_path(source)
        parent = _plain_path(workspace)
        if parent == self.source or self.source in parent.parents:
            raise ValueError("解压工作区不能位于来源目录中")
        parent.mkdir(parents=True, exist_ok=True)
        self._workspace = parent
        self._config = config
        self._control = control
        self._include_archives = include_archives
        self._preserve_whitelist = preserve_whitelist
        self._handler = ArchiveHandler(config.extensions)
        self._files: dict[Path, SourceStamp] = {}
        self._tree: tuple[str, ...] = ()
        self.batches: dict[Path | None, SourceBatch] = {None: SourceBatch()}
        self.ignored_files = 0
        self._scan(check_space)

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
                    files.append(entry)

        visit(self.source)
        return tuple(files), tuple(tree)

    def extract(self, source: Path, directory: Path) -> SourceBatch:
        """在当前包的独占工作区展开，逐项核对清单和实际落盘路径。"""
        self.verify(source)
        batch = self.batches[source]
        result = self._handler.extract(
            source, directory, unwrap_single_directory=False, control=self._control
        )
        self.verify(source)
        if not result.root.is_relative_to(directory.resolve(strict=True)):
            raise ValueError(f"解压路径越界：{source}")
        directories = []
        files = set()
        for path in self._handler._iter_files(
            result.root, include_directories=True, control=self._control
        ):
            if path.is_dir():
                directories.append(path.relative_to(result.root))
            else:
                files.add(path)

        def materialize(page: SourcePage) -> SourcePage:
            self._control.checkpoint()
            path = result.root / page.path
            if path not in files:
                raise ValueError(f"归档内容映射不完整或越界：{page.key}")
            files.remove(path)
            return replace(page, path=path)

        extracted = SourceBatch(
            batch.prefix,
            directories,
            [materialize(page) for page in batch.pages],
            [materialize(page) for page in batch.carried],
            [(materialize(page), reason) for page, reason in batch.ignored],
            batch.unpacked_size,
        )
        if files or not set(batch.directories).issubset(directories):
            raise ValueError(f"归档内容映射与解压内容不一致：{source}")
        return extracted

    def _scan(self, check_space: Callable[[int, int], None] | None) -> None:
        self._control.checkpoint()
        is_directory = self.source.is_dir()
        if is_directory:
            files, self._tree = self._walk()
        else:
            if self.source.suffix.casefold() not in {
                extension.casefold() for extension in self._config.extensions.archive
            }:
                raise ValueError("输入必须是文件夹或支持的压缩包")
            files = (self.source,)
        loose = self.batches[None]
        loose.directories = [
            Path(name[:-1]) for name in self._tree if name.endswith("/")
        ]
        images = {ext.casefold() for ext in self._config.extensions.all_supported_img}
        archives = {ext.casefold() for ext in self._config.extensions.archive}
        whitelist = {name.casefold() for name in self._config.extensions.misc_whitelist}

        def accept(
            batch: SourceBatch,
            path: Path,
            source: Path,
            member: str | None,
            relative: Path,
        ) -> None:
            self._control.checkpoint()
            page = SourcePage(source, member, path, relative, self._files[source])
            if path.suffix.casefold() in images:
                batch.pages.append(page)
            elif (
                self._preserve_whitelist
                and path.suffix.casefold() not in archives
                and path.name.casefold() in whitelist
            ):
                batch.carried.append(page)
            else:
                self.ignored_files += 1
                if member is not None or path.suffix.casefold() not in archives:
                    reason = (
                        "白名单文件携带已关闭"
                        if path.name.casefold() in whitelist
                        else "非图片且不在白名单中"
                    )
                    batch.ignored.append((page, reason))

        archive_size = 0
        for file in files:
            self._control.checkpoint()
            self._files[file] = stamp(file)
            relative = (
                file.relative_to(self.source) if is_directory else Path(file.name)
            )
            if file.suffix.casefold() in archives and (
                self._include_archives or file == self.source
            ):
                prefix = (
                    relative.parent / f"{file.stem}({file.suffix[1:]})"
                    if is_directory
                    else Path()
                )
                self.batches[file] = SourceBatch(prefix)
                archive_size += self._files[file].size
            else:
                accept(loose, file, file, None, relative)

        # 预检只用目录快照，归档按原包计一次，空间不足时连成员清单也不读。
        if check_space is not None:
            check_space(
                archive_size + sum(page.snapshot.size for page in loose.pages),
                sum(page.snapshot.size for page in loose.carried),
            )
        for file, batch in self.batches.items():
            if file is None:
                continue
            self.verify(file)
            with open_zip(file) as stream:
                entries, batch.unpacked_size = archive_members(
                    file, self._workspace, self._handler, self._control, stream
                )
            for name, directory in natsorted(entries, key=lambda item: item[0]):
                member = PurePosixPath(name)
                path = Path(*member.parts)
                if directory:
                    batch.directories.append(path)
                else:
                    accept(batch, path, file, member.as_posix(), batch.prefix / path)
        self.verify()

    def verify_file(self, path: Path) -> None:
        """复核一个已登记的来源，取消收尾只需核对实际保留的文件。"""
        if stamp(path) != self._files[path]:
            kind = "来源归档" if path in self.batches else "来源"
            raise RuntimeError(f"{kind}发生变化：{path}")

    def verify(self, archive: Path | None = None) -> None:
        self._control.checkpoint()
        if archive is not None:
            self.verify_file(archive)
            return
        _plain_path(self.source)
        if self.source.is_dir():
            files, tree = self._walk()
            if tree != self._tree or set(files) != self._files.keys():
                raise RuntimeError(f"来源文件集合发生变化：{self.source}")
        for path in self._files:
            self._control.checkpoint()
            self.verify_file(path)
