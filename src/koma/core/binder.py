import logging
import os
import shutil
import tempfile
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from natsort import natsorted

from koma.config import ExtensionsConfig
from koma.core.archive import ArchiveHandler
from koma.core.file_safety import move_no_replace, validate_prefix
from koma.core.task import PathChange, TaskControl

logger = logging.getLogger(__name__)


@dataclass
class BindResult:
    """只记录实际发布的文件；白名单仅含最终来源，不为被取代项生成映射。"""

    path_changes: list[PathChange] = field(default_factory=list)
    report_paths: list[Path] = field(default_factory=list)


class Binder:
    def __init__(
        self,
        output_dir: Path,
        ext_config: ExtensionsConfig,
        archive_handler: ArchiveHandler,
    ):
        """
        初始化合集装订器

        Args:
            output_dir: 输出目录
            ext_config: 扩展名配置
            archive_handler: 归档处理器
        """
        self.output_dir = Path(output_dir)
        self.ext_config = ext_config
        self.archive_handler = archive_handler

    def run(
        self,
        ordered_paths: list[Path],
        options: dict[str, Any] | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
        *,
        control: TaskControl | None = None,
    ) -> BindResult:
        if control:
            control.checkpoint()
        if not ordered_paths:
            logger.warning("合集列表为空")
            return BindResult()

        options = options or {}
        prefix = options.get("prefix", "")
        validate_prefix(prefix)
        start_index = options.get("start_index", 0)
        if (
            isinstance(start_index, bool)
            or not isinstance(start_index, int)
            or start_index < 0
        ):
            raise ValueError("起始序号必须是非负整数")
        preserve_whitelist = options.get("preserve_whitelist", True)
        if type(preserve_whitelist) is not bool:
            raise ValueError("preserve_whitelist: 必须是布尔值")

        with tempfile.TemporaryDirectory(prefix="koma_binder_") as temp_root_str:
            temp_root = Path(temp_root_str)
            final_sequence: list[Path] = []
            preserved: list[tuple[Path, Path]] = []
            sources: dict[Path, tuple[Path, str | None]] = {}
            protected_inputs: list[Path] = []

            def collect_archive(
                archive_path: Path, source_prefix: Path = Path()
            ) -> list[Path]:
                if progress_callback:
                    progress_callback(0, 0, f"正在解压: {archive_path.name}...")
                extracted = self.archive_handler.extract(
                    archive_path, temp_root, control=control
                )
                member_names = {
                    actual: name for name, actual in extracted.members.items()
                }
                images = []
                for candidate in extracted.root.rglob("*"):
                    if control:
                        control.checkpoint()
                    if (
                        preserve_whitelist
                        and candidate.is_file()
                        and self._is_preserved(candidate)
                    ):
                        actual = candidate.resolve()
                        if actual not in member_names:
                            raise RuntimeError(f"缺少归档内容来源: {actual}")
                        preserved.append(
                            (actual, source_prefix / Path(member_names[actual]))
                        )
                        sources[actual] = (archive_path, member_names[actual])
                    if candidate.is_file() and self._is_image(candidate):
                        actual = candidate.resolve()
                        if actual not in member_names:
                            raise RuntimeError(f"缺少归档内容来源: {actual}")
                        images.append(actual)
                        sources[actual] = (archive_path, member_names[actual])
                return images

            logger.info("📦 开始收集文件序列...")

            for original_path in ordered_paths:
                if control:
                    control.checkpoint()
                preserved_start = len(preserved)
                path = Path(original_path).resolve()
                if not path.exists():
                    logger.warning(f"跳过不存在的路径: {path}")
                    continue

                if path.is_file():
                    # 原始文件（尤其是归档本身）也不能被输出结果覆盖。
                    protected_inputs.append(path)
                    if self._is_image(path):
                        final_sequence.append(path)
                        sources[path] = (path, None)
                        logger.info(f"添加图片: {path.name}")
                    elif preserve_whitelist and self._is_preserved(path):
                        preserved.append((path, Path(path.name)))
                        sources[path] = (path, None)
                    elif self._is_archive(path):
                        images = collect_archive(path)
                        final_sequence.extend(
                            natsorted(
                                images,
                                key=lambda image: sources[image][1] or "",
                            )
                        )
                        logger.info(f"从归档添加 {len(images)} 张图片: {path.name}")
                elif path.is_dir():
                    # 保护所选目录内全部文件，避免输出覆盖尚未读取的素材。
                    for candidate in path.rglob("*"):
                        if control:
                            control.checkpoint()
                        if candidate.is_file():
                            protected_inputs.append(candidate)
                            relative = candidate.relative_to(path)
                            if preserve_whitelist and self._is_preserved(candidate):
                                preserved.append((candidate, relative))
                                sources[candidate] = (candidate.resolve(), None)
                    direct_images = self._scan_folder_images(path, control=control)
                    sources.update(
                        (image, (image.resolve(), None)) for image in direct_images
                    )
                    image_entries = [
                        (image.relative_to(path).as_posix(), image)
                        for image in direct_images
                    ]
                    nested_archives = natsorted(
                        candidate
                        for candidate in path.rglob("*")
                        if candidate.is_file()
                        and self._is_archive(candidate)
                        and not any(
                            part.startswith(".")
                            for part in candidate.relative_to(path).parts
                        )
                    )
                    for archive_path in nested_archives:
                        if control:
                            control.checkpoint()
                        source_prefix = archive_path.relative_to(path)
                        for image in collect_archive(archive_path, source_prefix):
                            member = sources[image][1]
                            image_entries.append(
                                (
                                    f"{archive_path.relative_to(path).as_posix()}!/{member}",
                                    image,
                                )
                            )
                    ordered_images = [
                        image
                        for _, image in natsorted(
                            image_entries, key=lambda item: item[0]
                        )
                    ]
                    final_sequence.extend(ordered_images)
                    logger.info(
                        f"从文件夹添加 {len(ordered_images)} 张图片: {path.name}"
                    )
                # 队列顺序优先；目录及归档内按原始相对路径自然序选择最后来源。
                preserved[preserved_start:] = natsorted(
                    preserved[preserved_start:], key=lambda item: item[1].as_posix()
                )

            total_count = len(final_sequence)
            if total_count == 0 and not preserved:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                logger.warning("⚠️ 未找到任何有效图片，任务终止。")
                return BindResult()

            logger.info(f"✅ 收集完成，共 {total_count} 张图片")

            # 先规划全部名称，拒绝别名目标及对未读取输入的覆盖。
            num_digits = max(3, len(str(total_count + start_index - 1)))
            protected_keys = {self._path_key(path) for path in protected_inputs}
            protected_keys.update(self._path_key(path) for path in final_sequence)
            target_keys: dict[tuple, Path] = {}
            targets: list[tuple[Path, Path]] = []
            planned: list[tuple[Path, Path]] = []
            for index, src_path in enumerate(final_sequence, start=start_index):
                if control:
                    control.checkpoint()
                new_stem = f"{prefix}{index:0{num_digits}d}"
                new_name = f"{new_stem}{src_path.suffix}"
                validate_prefix(new_name)
                planned.append((src_path, self.output_dir / new_name))
            metadata_targets: dict[str, tuple[Path, Path]] = {}
            for src_path, relative in preserved:
                name = relative.name
                validate_prefix(name)
                if not name or name in {".", ".."}:
                    raise ValueError(f"白名单文件路径无效: {relative}")
                # 白名单按完整文件名（不区分大小写）去重并扁平输出，最后来源胜出。
                metadata_targets[name.casefold()] = (src_path, self.output_dir / name)
            planned.extend(metadata_targets.values())
            for src_path, dest_path in planned:
                parent = dest_path.parent
                while parent != self.output_dir:
                    if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                        raise ValueError(f"输出父目录不能是链接或文件: {parent}")
                    parent = parent.parent
                key = self._path_key(dest_path)
                if key in protected_keys:
                    raise ValueError(f"输出目标与输入文件冲突: {dest_path}")
                if dest_path.is_symlink() or dest_path.is_dir():
                    raise ValueError(f"输出目标不能是链接或目录: {dest_path}")
                if dest_path.exists():
                    raise FileExistsError(f"输出目标已存在: {dest_path}")
                if key in target_keys:
                    raise ValueError(
                        f"多个输入映射到同一输出文件: {target_keys[key]} 和 {src_path}"
                    )
                target_keys[key] = src_path
                targets.append((src_path, dest_path))
            planned_keys = {self._path_key(dest) for _, dest in targets}
            for _, dest_path in targets:
                parent = dest_path.parent
                while parent != self.output_dir:
                    if self._path_key(parent) in planned_keys:
                        raise ValueError(f"输出文件与目录冲突: {parent}")
                    parent = parent.parent
            total_count = len(targets)
            self.output_dir.mkdir(parents=True, exist_ok=True)

            # 只暂存最终选中的来源；已有输出一律不覆盖，发布失败回滚本次新文件。
            stage_root = Path(
                tempfile.mkdtemp(prefix=".koma-binder-", dir=self.output_dir)
            )
            keep_stage = False
            try:
                staged_targets: list[tuple[Path, Path]] = []

                for index, (src_path, dest_path) in enumerate(targets, start=1):
                    if control:
                        control.checkpoint()
                    if progress_callback:
                        progress_callback(
                            index - 1, total_count, f"暂存: {dest_path.name}"
                        )
                    staged_path = stage_root / f"{index:08d}{dest_path.suffix}"
                    shutil.copy2(src_path, staged_path)
                    if not staged_path.is_file():
                        raise FileNotFoundError(f"暂存文件未生成: {src_path}")
                    staged_targets.append((staged_path, dest_path))

                    if control:
                        control.checkpoint()

                with control.commit_section() if control else nullcontext():
                    self._publish_staged(
                        staged_targets,
                        total_count,
                        progress_callback,
                        stage_root,
                    )
            except _RollbackIncompleteError:
                keep_stage = True
                raise
            finally:
                if not keep_stage:
                    try:
                        shutil.rmtree(stage_root)
                    except OSError as e:
                        logger.warning(f"清理装订暂存目录失败 {stage_root}: {e}")

            for source_path, destination in targets:
                original, member = sources[source_path]
                source_name = original.as_posix()
                if member is not None:
                    source_name += f"!/{member}"
                logger.info("装订: %s -> %s", source_name, destination.as_posix())

            if progress_callback:
                progress_callback(total_count, total_count, "装订整理完成")
            logger.info(f"🎉 合集整理完成！输出目录: {self.output_dir}")
            return BindResult(
                [
                    PathChange(sources[src][0], dest.resolve(), sources[src][1])
                    for src, dest in targets
                ]
            )

    def _publish_staged(
        self,
        staged_targets: list[tuple[Path, Path]],
        total_count: int,
        progress_callback: Callable[[int, int, str], None] | None,
        stage_root: Path,
    ) -> None:
        """发布和回滚期间不响应取消，先保证目标处于完整状态。"""
        published: list[Path] = []
        try:
            for index, (staged_path, dest_path) in enumerate(staged_targets, start=1):
                move_no_replace(staged_path, dest_path)
                published.append(dest_path)
                if progress_callback:
                    progress_callback(index, total_count, f"导出: {dest_path.name}")
        except Exception as e:
            rollback_errors = []
            for dest_path in reversed(published):
                try:
                    dest_path.unlink()
                except OSError as rollback_error:
                    rollback_errors.append(f"{dest_path}: {rollback_error}")
            if rollback_errors:
                raise _RollbackIncompleteError(
                    f"发布失败且回滚未完成；暂存文件保留在 {stage_root}: "
                    + "; ".join(rollback_errors)
                ) from e
            raise

    @staticmethod
    def _path_key(path: Path) -> tuple:
        """按路径及文件实体检测符号链接、硬链接和大小写别名。"""
        try:
            resolved = path.resolve(strict=False)
        except (OSError, RuntimeError):
            resolved = Path(os.path.abspath(path))
        try:
            stat = resolved.stat()
        except OSError:
            return ("path", os.path.normcase(str(resolved)).casefold())
        if stat.st_ino:
            return ("stat", stat.st_dev, stat.st_ino)
        return ("path", os.path.normcase(str(resolved)).casefold())

    def _is_preserved(self, path: Path) -> bool:
        """白名单按文件名保留非图片、非归档文件。"""
        return (
            path.name.lower() in self.ext_config.misc_whitelist
            and not self._is_image(path)
            and not self._is_archive(path)
        )

    def _is_image(self, path: Path) -> bool:
        return path.suffix.lower() in self.ext_config.all_supported_img

    def _is_archive(self, path: Path) -> bool:
        return path.suffix.lower() in self.ext_config.archive

    def _scan_folder_images(
        self, folder: Path, *, control: TaskControl | None = None
    ) -> list[Path]:
        """递归读取图片，保留完整来源路径并按目录自然序装订。"""
        if not folder.exists():
            return []

        images = []
        for path in folder.rglob("*"):
            if control:
                control.checkpoint()
            relative_parts = path.relative_to(folder).parts
            if (
                path.is_file()
                and not any(part.startswith(".") for part in relative_parts)
                and self._is_image(path)
            ):
                images.append(path)
        return natsorted(images)


class _RollbackIncompleteError(RuntimeError):
    """发布回滚未完成，必须保留暂存备份。"""
