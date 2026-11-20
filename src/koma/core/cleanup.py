"""清理候选及归档发布；分析不修改来源，应用不扩大已审核集合。"""

import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from koma.config import ExtensionsConfig
from koma.core.archive import ArchiveHandler
from koma.core.file_safety import move_no_replace, publish_directory_no_replace
from koma.core.operation_models import CleanOptions
from koma.core.task import TaskControl


@dataclass(frozen=True)
class CleanupCandidate:
    id: str
    category: str
    path: Path
    source_path: Path
    member_path: str | None
    stamp: tuple[int, int, int, int]


@dataclass(frozen=True)
class ArchivePlan:
    source: Path
    extracted_root: Path
    candidate_ids: tuple[str, ...]
    stamp: tuple[int, int, int, int]
    members: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class CleanPlan:
    root: Path
    workspace: Path
    options: CleanOptions
    archive_output: Path | None
    candidates: tuple[CleanupCandidate, ...]
    archives: tuple[ArchivePlan, ...]


def require_owned_path(path: Path, root: Path) -> Path:
    """仅允许独占根内的普通副本；拒绝根、链接及链接祖先。"""
    root = root.absolute()
    path = path.absolute()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"拒绝删除独占根或外部路径: {path}")
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink() or ancestor.is_junction():
            raise ValueError(f"拒绝链接路径: {ancestor}")
    if not path.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
        raise ValueError(f"路径逃出独占根: {path}")
    return path


def delete_owned_path(path: Path, root: Path) -> None:
    path = require_owned_path(path, root)
    if path.is_dir():
        # 避免在审核后替换的目录内跟随链接。
        for base, dirs, files in path.walk(
            on_error=lambda error: (_ for _ in ()).throw(error)
        ):
            for name in dirs + files:
                require_owned_path(base / name, root)
        shutil.rmtree(path)
    elif path.is_file():
        path.unlink()
    else:
        raise ValueError(f"不是普通文件或目录: {path}")


def publish_cleaned_archive(
    content_root: Path,
    source_archive: Path,
    input_root: Path,
    output_root: Path,
    *,
    repack: bool,
    pack_format: str,
    include_system_junk: bool = False,
    control: TaskControl | None = None,
) -> Path:
    """在目标卷暂存并无覆盖发布；绝不处理原包。"""
    if pack_format not in {"zip", "cbz", "7z", "cb7"}:
        raise ValueError("不支持的归档格式")
    relative = source_archive.absolute().parent.relative_to(input_root.absolute())
    parent = output_root.absolute() / relative
    for ancestor in (parent, *parent.parents):
        if ancestor.is_symlink() or ancestor.is_junction():
            raise ValueError(f"归档输出目录不能经过链接: {ancestor}")
    parent.mkdir(parents=True, exist_ok=True)
    if control:
        control.checkpoint()
    with tempfile.TemporaryDirectory(prefix=".koma-publish-", dir=parent) as folder:
        suffix = f".{pack_format}" if repack else ""
        name = source_archive.stem + suffix
        staged = Path(folder) / name
        if repack:
            handler = ArchiveHandler(ExtensionsConfig())
            if not handler.pack(
                content_root,
                staged,
                fmt=pack_format,
                include_system_junk=include_system_junk,
                control=control,
            ):
                raise RuntimeError("清理归档重打包失败")
            if not staged.is_file() or staged.stat().st_size == 0:
                raise RuntimeError("清理归档输出为空")
        else:
            shutil.copytree(content_root, staged, copy_function=shutil.copy2)
        if control:
            control.checkpoint()
        target = parent / name
        while True:
            try:
                if repack:
                    move_no_replace(staged, target)
                else:
                    publish_directory_no_replace(staged, target)
                return target
            except FileExistsError:
                target = parent / f"{source_archive.stem}_{uuid.uuid4().hex}{suffix}"
