"""按实际工作卷检查增量空间；不把源数据大小当作新增副本。"""

import errno
import os
import shutil
import stat
from collections.abc import Callable
from pathlib import Path

from koma.core.results import format_size, format_space_shortage
from koma.core.task import TaskControl, TaskEvent

_RESERVE = 64 * 1024 * 1024
UPSCALE_WINDOW_UNITS = 32
UPSCALE_WINDOW_BYTES = 8 * 1024**3


def ensure_space(
    path: Path,
    required: int,
    control: TaskControl,
    emit: Callable[[TaskEvent], None],
    node_id: str | None = None,
    *,
    announce: bool = False,
) -> None:
    """检查目标所在卷，保留 64 MiB；不存在的目标使用最近现存祖先。"""
    control.checkpoint()
    if required < 0:
        raise ValueError("所需工作空间不能为负数")
    target = Path(path).absolute()
    ancestor = target
    while not ancestor.exists():
        control.checkpoint()
        if ancestor.parent == ancestor:
            raise FileNotFoundError(f"找不到工作卷: {target}")
        ancestor = ancestor.parent
    free = shutil.disk_usage(ancestor).free
    total = required + _RESERVE
    if announce:
        emit(
            TaskEvent(
                control.task_id,
                node_id,
                "log",
                f"正在检查空间…预计需要 {format_size(required)}，"
                f"可用 {format_size(free)}，另留 {format_size(_RESERVE)} 安全余量"
                f"（{ancestor.as_posix()}）",
                payload={
                    "path": str(target),
                    "required": required,
                    "reserve": _RESERVE,
                    "free": free,
                },
            )
        )
    control.checkpoint()
    if free < total:
        raise OSError(
            errno.ENOSPC,
            f"工作空间不足（含 {format_size(_RESERVE)} 安全余量），"
            f"{format_space_shortage(total, free)}",
            target.as_posix(),
        )


def tree_size(root: Path, control: TaskControl) -> int:
    """统计普通文件大小；读取失败、链接及非常规对象必须明确失败。"""
    control.checkpoint()
    root = Path(root)
    info = root.lstat()
    if root.is_symlink() or root.is_junction():
        raise ValueError(f"工作目录不能包含链接: {root}")
    if stat.S_ISREG(info.st_mode):
        return info.st_size
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"工作目录包含非常规对象: {root}")
    size = 0
    with os.scandir(root) as entries:
        for entry in entries:
            control.checkpoint()
            size += tree_size(Path(entry.path), control)
    return size
