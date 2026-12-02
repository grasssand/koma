"""清理候选及归档发布；分析不修改来源，应用不扩大已审核集合。"""

import shutil
import stat
import subprocess
import tempfile
import uuid
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from send2trash import send2trash

from koma.config import ARCHIVE_OUTPUT_FORMATS, ExtensionsConfig
from koma.core.archive import ArchiveHandler
from koma.core.file_safety import move_no_replace
from koma.core.operation_models import CleanOptions
from koma.core.selection import path_stamp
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
    extraction_workspace: Path | None = None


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


def _zip_file_members(
    handler: ArchiveHandler,
    content_root: Path,
    control: TaskControl | None,
) -> set[str]:
    return {
        path.relative_to(content_root).as_posix()
        for path in handler._iter_files(content_root, control=control)
    }


def _verify_zip_archive(
    path: Path, expected_members: set[str], control: TaskControl | None
) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            members = [info.filename for info in infos if not info.is_dir()]
            if len(members) != len(set(members)) or set(members) != expected_members:
                raise RuntimeError("清理归档内容与待发布内容不一致")
            for info in infos:
                if control:
                    control.checkpoint()
                with archive.open(info) as stream:
                    while stream.read(1024 * 1024):
                        if control:
                            control.checkpoint()
    except (
        OSError,
        EOFError,
        NotImplementedError,
        RuntimeError,
        zlib.error,
        zipfile.BadZipFile,
    ) as error:
        raise RuntimeError(f"清理归档完整性验证失败：{error}") from error


def _verify_7z_archive(
    handler: ArchiveHandler, path: Path, control: TaskControl | None
) -> None:
    if not handler.seven_zip:
        raise RuntimeError("缺少 7-Zip，无法验证清理归档")
    if control:
        control.checkpoint()
    try:
        subprocess.run(
            [handler.seven_zip, "t", "-bsp0", "-bso0", str(path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=handler._get_creation_flags(),
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"清理归档 7-Zip 完整性验证失败：{error}") from error
    if control:
        control.checkpoint()


def publish_cleaned_archive(
    content_root: Path,
    source_archive: Path,
    input_root: Path,
    output_root: Path,
    *,
    pack_format: str,
    control: TaskControl | None = None,
) -> Path:
    """重打包到目标卷后无覆盖发布；绝不处理原包。"""
    if pack_format not in ARCHIVE_OUTPUT_FORMATS:
        raise ValueError("不支持的归档格式")
    relative = source_archive.absolute().parent.relative_to(input_root.absolute())
    parent = output_root.absolute() / relative
    for ancestor in (parent, *parent.parents):
        if ancestor.is_symlink() or ancestor.is_junction():
            raise ValueError(f"归档输出目录不能经过链接: {ancestor}")
    parent.mkdir(parents=True, exist_ok=True)
    if control:
        control.checkpoint()
    suffix = f".{pack_format}"
    with tempfile.TemporaryDirectory(prefix=".koma-publish-", dir=parent) as folder:
        name = source_archive.stem + suffix
        staged = Path(folder) / name
        handler = ArchiveHandler(ExtensionsConfig())
        if not handler.pack(content_root, staged, fmt=pack_format, control=control):
            raise RuntimeError("清理归档重打包失败")
        if not staged.is_file() or staged.stat().st_size == 0:
            raise RuntimeError("清理归档输出为空")
        if pack_format in {"zip", "cbz"}:
            expected_members = _zip_file_members(handler, content_root, control)
            _verify_zip_archive(staged, expected_members, control)
        else:
            _verify_7z_archive(handler, staged, control)
        if control:
            control.checkpoint()
        target = parent / name
        while True:
            try:
                move_no_replace(staged, target)
                return target
            except FileExistsError:
                target = parent / f"{source_archive.stem}_{uuid.uuid4().hex}{suffix}"


def replace_cleaned_archive_in_place(
    content_root: Path,
    source_archive: Path,
    input_root: Path,
    *,
    expected_stamp: tuple[int, int, int, int],
    pack_format: str = "zip",
    control: TaskControl | None = None,
) -> Path:
    """从原路径回收旧包以保留还原位置，发布失败时从独立备份恢复。"""
    source = source_archive.absolute()
    root = input_root.resolve(strict=True)
    suffix = source.suffix.lower().lstrip(".")
    if pack_format not in ARCHIVE_OUTPUT_FORMATS:
        raise ValueError("不支持的归档格式")
    target = source if pack_format == suffix else source.with_suffix(f".{pack_format}")
    if target != source and (target.exists() or target.is_symlink()):
        raise FileExistsError(f"清理归档目标已存在: {target}")
    if not source.resolve(strict=True).is_relative_to(root):
        raise ValueError("归档原件不在输入目录中")
    for ancestor in (source, *source.parents):
        if ancestor.is_symlink() or ancestor.is_junction():
            raise ValueError(f"拒绝通过链接处理原包: {ancestor}")
        if ancestor == root:
            break
    parent = source.parent
    if control:
        control.checkpoint()

    with tempfile.TemporaryDirectory(prefix=".koma-clean-stage-", dir=parent) as folder:
        staged = Path(folder) / target.name
        handler = ArchiveHandler(ExtensionsConfig())
        if not handler.pack(content_root, staged, fmt=pack_format, control=control):
            raise RuntimeError("清理归档重打包失败")
        if not staged.is_file() or staged.stat().st_size == 0:
            raise RuntimeError("清理归档输出为空")
        if pack_format in {"zip", "cbz"}:
            _verify_zip_archive(
                staged, _zip_file_members(handler, content_root, control), control
            )
        else:
            _verify_7z_archive(handler, staged, control)
        if control:
            control.checkpoint()
        if path_stamp(source) != expected_stamp:
            raise RuntimeError("原包在分析后已变化")

        # 备份不进回收站；旧包必须从原路径回收，才能保留系统的还原位置。
        # 不自动清理恢复目录：原路径被抢占时，不能丢弃此处的原始字节。
        backup_root = Path(tempfile.mkdtemp(prefix=".koma-original-", dir=parent))
        backup = backup_root / source.name
        cleanup_backup = True
        try:
            shutil.copy2(source, backup)
            if source.is_symlink() or path_stamp(source) != expected_stamp:
                raise RuntimeError("原包在备份期间已变化")
            if control:
                control.checkpoint()
            cleanup_backup = False
            try:
                # 回收与发布之间不响应取消，保证原路径尽快恢复为有效归档。
                send2trash(str(source))
                move_no_replace(staged, target)
            except Exception as error:
                try:
                    if not source.exists() and not source.is_symlink():
                        move_no_replace(backup, source)
                    elif source.is_symlink() or path_stamp(source) != expected_stamp:
                        raise FileExistsError(f"原路径已被其他文件占用: {source}")
                    cleanup_backup = True
                except OSError as rollback_error:
                    raise RuntimeError(
                        f"归档回收或发布失败且恢复失败；原件保留在 {backup}: "
                        f"{rollback_error}"
                    ) from error
                raise
            cleanup_backup = True
        finally:
            if cleanup_backup:
                if backup.exists():
                    backup.chmod(backup.stat().st_mode | stat.S_IWUSR)
                    backup.unlink()
                backup_root.rmdir()
    return target
