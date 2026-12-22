"""文件操作的暂存、发布与文件名边界。"""

import ctypes
import errno
import os
import re
import stat
import sys
import tempfile
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

from natsort import natsorted


def validate_prefix(prefix: str) -> None:
    """前缀只能组成单一文件名，不能引入路径或 Windows 特殊字符。"""
    if not isinstance(prefix, str) or any(
        char in '<>:"/\\|?*' or ord(char) < 32 for char in prefix
    ):
        raise ValueError("文件名前缀不能包含路径分隔符或非法文件名字符")


def output_name(kind: str, input_name: str) -> str:
    """以工具标识和输入名称生成单一安全名称，保留中文和内部空格。"""
    return re.sub(
        r'[<>:"/\\|?*\x00-\x1f\x7f-\x9f]', "_", f"({kind.strip()}) {input_name}"
    ).rstrip(" .")


def available_directory(path: Path, *, create: bool = False) -> Path:
    """预览或独占创建空闲目录；重名从 (2) 递增，不合并已有内容。"""
    candidate = path
    index = 2
    while True:
        if create:
            try:
                candidate.mkdir(parents=True)
            except FileExistsError:
                if not os.path.lexists(candidate):
                    raise
            else:
                return candidate
        elif not os.path.lexists(candidate):
            return candidate
        candidate = path.with_name(f"{path.name} ({index})")
        index += 1


def output_directory(kind: str, source: Path, *, unique: bool = True) -> Path:
    """由工具标识与输入生成同级输出目录；unique=False 仅生成稳定基名。"""
    source = source.expanduser().absolute()
    input_name = source.stem if source.is_file() else source.name
    base = source.parent / output_name(kind, input_name or "结果")
    return available_directory(base) if unique else base


@contextmanager
def atomic_output(target: Path) -> Generator[Path, None, None]:
    """在目标所在文件系统写入，成功后替换；失败保留原目标。"""
    target = Path(target).absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".koma-", dir=target.parent) as folder:
        staged = Path(folder) / target.name
        yield staged
        os.replace(staged, target)


def move_no_replace(source: Path, target: Path) -> None:
    """发布同一文件系统上的文件，不覆盖已有对象。"""
    if os.name == "nt":
        os.rename(source, target)
        return

    os.link(source, target)
    try:
        source.unlink()
    except OSError:
        try:
            if os.path.samefile(source, target):
                target.unlink()
        except OSError:
            pass
        raise


def publish_directory_no_replace(source: Path, target: Path) -> None:
    """原子发布同卷目录；平台不支持时明确失败，绝不覆盖或合并。"""
    source, target = Path(source), Path(target)
    if source.is_symlink() or source.is_junction() or not source.is_dir():
        raise OSError(errno.EINVAL, "发布源必须是普通目录", str(source))
    if os.name == "nt":
        os.rename(source, target)
        return

    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux"):
        rename = getattr(libc, "renameat2", None)
        args = (-100, os.fsencode(source), -100, os.fsencode(target), 1)
        argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
    elif sys.platform == "darwin":
        rename = getattr(libc, "renamex_np", None)
        args = (os.fsencode(source), os.fsencode(target), 4)
        argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    else:
        raise OSError(errno.ENOTSUP, "此平台不支持目录无覆盖原子发布")
    if rename is None:
        raise OSError(errno.ENOTSUP, "系统缺少目录无覆盖原子发布接口")
    rename.argtypes = argtypes
    rename.restype = ctypes.c_int
    if rename(*args) != 0:
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(errno.EEXIST, "发布目标已存在", str(target))
        if error in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP):
            raise OSError(error, "此文件系统不支持目录无覆盖原子发布", str(target))
        raise OSError(error, os.strerror(error), str(target))


def publish_staged_contents(
    staged: Path, target: Path, *, check_owned: Callable[[], None]
) -> None:
    """向已独占的输出目录发布顶层条目；失败只撤回本次移动且未被替换的条目。"""
    check_owned()
    if any(p.is_symlink() or p.is_junction() for p in (staged, *staged.parents)):
        raise ValueError(f"待发布目录不能经过链接：{staged}")
    root = staged.stat()
    moved: list[tuple[Path, Path, os.stat_result]] = []

    def check_roots() -> None:
        check_owned()
        if not os.path.samestat(root, staged.lstat()):
            raise RuntimeError(f"待发布目录已被替换：{staged}")

    def move(source: Path, destination: Path, info: os.stat_result) -> None:
        if stat.S_ISDIR(info.st_mode):
            publish_directory_no_replace(source, destination)
        else:
            move_no_replace(source, destination)

    try:
        for source in natsorted(staged.iterdir(), key=lambda item: item.name):
            check_roots()
            info = source.lstat()
            if source.is_junction() or not (
                stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)
            ):
                raise ValueError(f"不能发布链接或特殊文件：{source}")
            destination = target / source.name
            move(source, destination, info)
            moved.append((source, destination, info))
        check_roots()
    except BaseException as error:
        failures = []
        for source, destination, info in reversed(moved):
            try:
                check_roots()
                if not os.path.samestat(info, destination.lstat()):
                    raise RuntimeError(f"已发布条目被替换：{destination}")
                move(destination, source, info)
            except (OSError, ValueError, RuntimeError) as rollback_error:
                failures.append(f"{destination}：{rollback_error}")
        if failures:
            raise RuntimeError(
                f"发布失败：{error}，部分结果未能撤回：{'；'.join(failures)}"
            ) from error
        raise


def probe_directory_publication(parent: Path) -> None:
    """在目标卷的独占临时目录验证空目标不可覆盖及正常发布能力。"""
    with tempfile.TemporaryDirectory(
        prefix=".koma-publish-probe-", dir=parent
    ) as folder:
        root = Path(folder)
        source, target = root / "source", root / "target"
        source.mkdir()
        target.mkdir()
        marker = source / "marker"
        marker.write_bytes(b"koma")
        before = target.stat()
        try:
            publish_directory_no_replace(source, target)
        except (FileExistsError, PermissionError):
            after = target.stat()
            if (
                not marker.is_file()
                or (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino)
                or any(target.iterdir())
            ):
                raise OSError(errno.ENOTSUP, "目录发布探测改变了已存在目标") from None
        else:
            raise OSError(errno.ENOTSUP, "目录发布接口未拒绝已存在空目录")
        target.rmdir()
        publish_directory_no_replace(source, target)
        if source.exists() or (target / "marker").read_bytes() != b"koma":
            raise OSError(errno.ENOTSUP, "目录发布接口未完成原子移动")
