import logging
import os
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from natsort import natsorted

from koma.config import ARCHIVE_OUTPUT_FORMATS, ExtensionsConfig
from koma.core.archive import ArchiveHandler
from koma.core.cleanup import replace_cleaned_archive_in_place, require_owned_path
from koma.core.file_safety import move_no_replace, validate_prefix
from koma.core.image_processor import ImageProcessor
from koma.core.report import write_report
from koma.core.results import ConversionResult, Status
from koma.core.scanner import Scanner
from koma.core.selection import path_stamp
from koma.core.task import (
    Issue,
    OperationResult,
    PathChange,
    TaskCancelled,
    TaskControl,
)

logger = logging.getLogger(__name__)

KOMA_TMP_PREFIX = "koma_tmp_"


@dataclass
class RenameResult:
    """已提交的重命名映射及报告。"""

    rows: list[list[str]]
    path_changes: list[PathChange]
    report_paths: list[Path]


class RenameBatchError(RuntimeError):
    """批次存在失败；保留已提交操作的映射，供报告和界面展示。"""

    def __init__(
        self,
        failures: list[str],
        rows: list[list[str]],
        path_changes: list[PathChange] | None = None,
        report_paths: list[Path] | None = None,
    ):
        self.failures = failures
        self.rows = rows
        self.path_changes = path_changes if path_changes is not None else []
        self.report_paths = report_paths if report_paths is not None else []
        super().__init__("重命名未全部完成：" + "；".join(failures))


class Renamer:
    def __init__(
        self,
        target_dir: Path,
        ext_config: ExtensionsConfig,
        image_processor: ImageProcessor,
    ):
        """
        初始化重命名器

        Args:
            target_dir: 输入文件夹
            ext_config: 扩展名配置
            image_processor: 图片处理器
        """
        self.target_dir = Path(target_dir)
        self.ext_config = ext_config
        self.image_processor = image_processor
        self.archive_handler = ArchiveHandler(self.ext_config)

    def run(
        self,
        options: dict[str, Any] | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
        *,
        report_dir: Path | None = None,
        preserve_archive_structure: bool = False,
        control: TaskControl | None = None,
        owned_root: Path | None = None,
    ) -> RenameResult:
        logger.info(f"⚒️ 开始重命名整理: {self.target_dir}")

        options = options or {}
        export_csv = options.get("export_csv", False)
        prefix = options.get("prefix", "")
        start_index = options.get("start_index", 0)
        include_archives = options.get("include_archives", False)
        pack_format = options.get("pack_format", "zip")
        if pack_format not in ARCHIVE_OUTPUT_FORMATS:
            raise ValueError("不支持的归档格式")
        validate_prefix(prefix)
        if (
            isinstance(start_index, bool)
            or not isinstance(start_index, int)
            or start_index < 0
        ):
            raise ValueError("起始序号必须是非负整数")
        if control:
            control.checkpoint()

        scan_opts = options.copy()
        scan_opts["include_archives"] = False
        scanner = Scanner(
            input_dir=self.target_dir,
            ext_config=self.ext_config,
            image_processor=self.image_processor,
        )
        all_csv_rows: list[list[str]] = []
        report_results: list[ConversionResult] | None = [] if export_csv else None
        path_changes: list[PathChange] = []
        report_paths: list[Path] = []
        failures: list[str] = []
        cancelled: TaskCancelled | None = None

        def record_failure(error: Exception) -> None:
            logger.error(f"重命名任务失败: {error}")
            if isinstance(error, RenameBatchError):
                all_csv_rows.extend(error.rows)
                path_changes.extend(error.path_changes)
                report_paths.extend(error.report_paths)
                failures.extend(error.failures)
            else:
                failures.append(str(error))

        try:
            for root, result in scanner.run(options=scan_opts, control=control):
                if control:
                    control.checkpoint()
                all_images = result.to_convert + result.to_copy
                if all_images:
                    try:
                        all_csv_rows.extend(
                            self._rename_files_in_dir(
                                root,
                                all_images,
                                True,
                                prefix,
                                start_index,
                                progress_callback,
                                path_changes=path_changes,
                                control=control,
                                report_results=report_results,
                            )
                        )
                    except TaskCancelled:
                        raise
                    except Exception as e:
                        record_failure(e)

                if include_archives:
                    for arc_path in result.archives:
                        if control:
                            control.checkpoint()
                        try:
                            all_csv_rows.extend(
                                self._process_archive(
                                    arc_path,
                                    prefix,
                                    start_index,
                                    progress_callback,
                                    path_changes=path_changes,
                                    report_results=report_results,
                                    preserve_archive_structure=preserve_archive_structure,
                                    control=control,
                                    owned_root=owned_root,
                                    pack_format=(
                                        arc_path.suffix.lower().lstrip(".")
                                        if owned_root is not None
                                        else pack_format
                                    ),
                                )
                            )
                        except TaskCancelled:
                            raise
                        except Exception as e:
                            record_failure(e)
            if control:
                control.checkpoint()
        except TaskCancelled as e:
            cancelled = e
        except Exception as e:
            record_failure(e)

        # 已提交的事务即使取消也要保留报告和映射。
        if report_results:
            try:
                report_paths.append(self._write_csv_report(report_results, report_dir))
            except TaskCancelled:
                raise
            except Exception as e:
                record_failure(e)
        if cancelled is not None:
            if control:
                control.results.append(
                    OperationResult(
                        status="cancelled",
                        issues=tuple(Issue(None, failure) for failure in failures),
                        path_changes=tuple(path_changes),
                        report_paths=tuple(report_paths),
                        stats={"renamed": len(path_changes)},
                    )
                )
            raise cancelled
        if failures:
            raise RenameBatchError(failures, all_csv_rows, path_changes, report_paths)
        if progress_callback:
            progress_callback(1, 1, "重命名任务完成")
        logger.info("🎉 所有重命名任务完成！")
        return RenameResult(all_csv_rows, path_changes, report_paths)

    def _process_archive(
        self,
        archive_path: Path,
        prefix: str = "",
        start_index: int = 0,
        progress_callback: Callable | None = None,
        *,
        path_changes: list[PathChange] | None = None,
        preserve_archive_structure: bool = False,
        control: TaskControl | None = None,
        owned_root: Path | None = None,
        pack_format: str = "zip",
        report_results: list[ConversionResult] | None = None,
    ) -> list[list[str]]:
        """重命名包内图片并按所选格式发布；旧包从原路径回收。"""
        validate_prefix(prefix)
        source_format = archive_path.suffix.lower().lstrip(".")
        if pack_format not in ARCHIVE_OUTPUT_FORMATS:
            raise ValueError(f"无法按指定格式重建归档，保留原包: {archive_path}")
        if owned_root is not None and pack_format != source_format:
            raise ValueError("工作流归档格式由输出节点指定")
        if control:
            control.checkpoint()
        if progress_callback:
            progress_callback(0, 0, f"正在处理压缩包: {archive_path.name}")
        if owned_root is not None:
            require_owned_path(archive_path, owned_root)
            if archive_path.stat().st_nlink > 1:
                raise ValueError(f"独占工作包不能是硬链接: {archive_path}")
        source_stamp = path_stamp(archive_path)

        published_rows: list[list[str]] = []
        published_changes: list[PathChange] = []
        archive_results: list[ConversionResult] | None = (
            [] if report_results is not None else None
        )

        def log_members(
            final_path: Path, rows: list[list[str]], *, unchanged: bool = False
        ) -> None:
            if not logger.isEnabledFor(logging.INFO):
                return
            renamed = {row[1]: row[2] for row in rows}
            for image in natsorted(images):
                source = (
                    f"{archive_path.absolute().as_posix()}!/{source_members[image]}"
                )
                relative = str(image.relative_to(content_root))
                member = (
                    source_members[image]
                    if unchanged
                    else Path(renamed.get(relative, relative)).as_posix()
                )
                target = f"{final_path.absolute().as_posix()}!/{member}"
                if source == target:
                    logger.info("⏩ 无需重命名: %s -> %s", source, target)
                else:
                    logger.info("🔁 %s -> %s", source, target)

        def record_publication(final_path: Path, rows: list[list[str]]) -> None:
            nonlocal published_rows, published_changes
            for row in rows:
                row[0] = f"📦 {archive_path} -> {final_path}"
            published_rows = rows
            published_changes = [
                PathChange(archive_path.absolute(), final_path.absolute())
            ]
            if report_results is not None and archive_results is not None:
                for result in archive_results:
                    result.output_path = (
                        f"{final_path.absolute().as_posix()}!/{result.output_path}"
                    )
                    if result.file != result.output_path:
                        result.status = Status.SUCCEEDED
                report_results.extend(archive_results)
            # 解压副本改名不代表用户文件已提交，只在实际发布后记录成功。
            log_members(final_path, rows)

        try:
            with tempfile.TemporaryDirectory(prefix="koma_rename_") as temp_dir:
                extracted = self.archive_handler.extract(
                    archive_path,
                    Path(temp_dir),
                    unwrap_single_directory=not preserve_archive_structure,
                    control=control,
                )
                content_root = extracted.root
                source_members = {
                    path: member.replace("\\", "/")
                    for member, path in extracted.members.items()
                }
                images = []
                for path in self.archive_handler._iter_files(
                    content_root, control=control
                ):
                    if control:
                        control.checkpoint()
                    if path.suffix.lower() in self.ext_config.all_supported_img:
                        images.append(path)
                try:
                    changed_rows = self._rename_files_in_dir(
                        content_root,
                        images,
                        True,
                        prefix,
                        start_index,
                        None,
                        control=control,
                        report_results=archive_results,
                        log_results=False,
                    )
                except RenameBatchError as e:
                    # 解压副本的未提交修改不能进入用户文件映射报告。
                    raise RuntimeError(
                        f"压缩包内重命名失败: {archive_path}: {e}"
                    ) from e
                if archive_results is not None:
                    for result in archive_results:
                        source_member = source_members[cast(Path, result.file)]
                        result.file = (
                            f"{archive_path.absolute().as_posix()}!/{source_member}"
                        )
                        result.output_path = (
                            cast(Path, result.output_path)
                            .relative_to(content_root)
                            .as_posix()
                        )
                if not changed_rows and pack_format == source_format:
                    if report_results is not None and archive_results is not None:
                        for result in archive_results:
                            result.output_path = result.file
                        report_results.extend(archive_results)
                    log_members(archive_path, [], unchanged=True)
                    logger.info(
                        "⏩ 压缩包内无需重命名，跳过: %s",
                        archive_path.absolute().as_posix(),
                    )
                    return []

                if owned_root is None:
                    # 复用清理工具的格式验证、原路径回收与失败回滚事务。
                    final_path = replace_cleaned_archive_in_place(
                        content_root,
                        archive_path,
                        archive_path.parent,
                        expected_stamp=source_stamp,
                        pack_format=pack_format,
                        control=control,
                    )
                    record_publication(final_path, changed_rows)
                else:
                    # 工作流仅替换独占副本，真实原件不进入回收站。
                    pack_dir = Path(
                        tempfile.mkdtemp(
                            prefix=KOMA_TMP_PREFIX, dir=archive_path.parent
                        )
                    )
                    keep_staged = False
                    try:
                        staged = pack_dir / archive_path.name
                        if not self.archive_handler.pack(
                            content_root,
                            staged,
                            fmt=pack_format,
                            level="normal",
                            control=control,
                        ):
                            raise RuntimeError(f"重打包失败: {archive_path}")
                        if control:
                            control.checkpoint()
                        if path_stamp(archive_path) != source_stamp:
                            raise RuntimeError(f"归档在处理期间已变化: {archive_path}")
                        require_owned_path(archive_path, owned_root)
                        original_mode = stat.S_IMODE(archive_path.stat().st_mode)
                        readonly = not original_mode & stat.S_IWUSR
                        if readonly:
                            archive_path.chmod(original_mode | stat.S_IWUSR)
                        try:
                            for attempt in range(5):
                                if control:
                                    control.checkpoint()
                                require_owned_path(archive_path, owned_root)
                                require_owned_path(staged, owned_root)
                                if (
                                    archive_path.stat().st_nlink > 1
                                    or path_stamp(archive_path) != source_stamp
                                ):
                                    raise RuntimeError(
                                        f"归档在等待替换期间已变化，停止覆盖: {archive_path}"
                                    )
                                try:
                                    os.replace(staged, archive_path)
                                    break
                                except PermissionError as error:
                                    if getattr(error, "winerror", None) not in {
                                        5,
                                        32,
                                        33,
                                    }:
                                        raise
                                    if attempt == 4:
                                        keep_staged = True
                                        raise RuntimeError(
                                            f"Windows 拒绝替换工作包；原工作包未覆盖。"
                                            f"已重命名的新包保留在 {staged}。原始错误: {error}"
                                        ) from error
                                    delay = 0.2 * 2**attempt
                                    if control:
                                        control.wait_retry(delay)
                                    else:
                                        time.sleep(delay)
                        except (OSError, RuntimeError, TaskCancelled):
                            if readonly and path_stamp(archive_path) == source_stamp:
                                require_owned_path(archive_path, owned_root)
                                archive_path.chmod(original_mode)
                            raise
                        final_path = archive_path
                        record_publication(final_path, changed_rows)
                    finally:
                        if not keep_staged:
                            shutil.rmtree(pack_dir)
            logger.info(f"✅ 压缩包处理完成: {final_path.name}")

        except TaskCancelled:
            if path_changes is not None:
                path_changes.extend(published_changes)
            raise
        except Exception as e:
            if published_changes:
                raise RenameBatchError(
                    [f"新包已生成，但后续清理失败 {archive_path}: {e}"],
                    published_rows,
                    published_changes,
                ) from e
            raise
        if path_changes is not None:
            path_changes.extend(published_changes)
        return published_rows

    def _rename_files_in_dir(
        self,
        root_path: Path,
        files: list[Path],
        return_csv: bool = False,
        prefix: str = "",
        start_index: int = 0,
        progress_callback: Callable[[int, int, str], None] | None = None,
        *,
        path_changes: list[PathChange] | None = None,
        control: TaskControl | None = None,
        report_results: list[ConversionResult] | None = None,
        log_results: bool = True,
    ) -> list:
        """核心重命名逻辑"""
        validate_prefix(prefix)
        if (
            isinstance(start_index, bool)
            or not isinstance(start_index, int)
            or start_index < 0
        ):
            raise ValueError("起始序号必须是非负整数")
        if control:
            control.checkpoint()
        if not files:
            return []

        folder_csv_rows = []

        all_images = natsorted(files)

        if len(all_images) == 1 and all_images[0].stem.lower() == "cover":
            if log_results:
                logger.info(f"⏩ {root_path.name} 仅含封面图，跳过")
            if report_results is not None:
                source = all_images[0].absolute()
                size = source.stat().st_size
                report_results.append(
                    ConversionResult(
                        source, size, size, Status.SKIPPED, output_path=source
                    )
                )
            return []

        # 封面置顶
        cover_idx = -1
        for i, p in enumerate(all_images):
            if p.stem.lower() == "cover":
                cover_idx = i
                break
        if cover_idx > -1:
            all_images.insert(0, all_images.pop(cover_idx))

        total_count = len(all_images)
        dir_name = (
            f"{'📦' if 'koma_rename_' not in str(root_path) else '📁'} {root_path.name}"
        )
        if progress_callback:
            progress_callback(0, total_count, f"正在处理: {dir_name}")

        num_digits = max(3, len(str(total_count + start_index - 1)))
        pending_ops = []
        pending_results: list[ConversionResult] | None = (
            [] if report_results is not None else None
        )

        for index, src_path in enumerate(all_images, start=start_index):
            new_stem = f"{prefix}{index:0{num_digits}d}"
            new_name = f"{new_stem}{src_path.suffix}"
            if report_results is not None:
                source = src_path.absolute()
                size = source.stat().st_size
                result = ConversionResult(
                    source,
                    size,
                    size,
                    Status.SKIPPED if src_path.name == new_name else Status.SUCCEEDED,
                    output_path=source.with_name(new_name),
                )
                if result.status == Status.SKIPPED:
                    report_results.append(result)
                elif pending_results is not None:
                    pending_results.append(result)
            if src_path.name == new_name:
                continue
            pending_ops.append((src_path, new_name))

        if not pending_ops:
            return []

        if log_results:
            logger.info(f"{dir_name}")

        # 保存完整原路径，嵌套目录回滚时不能把文件恢复到根目录。
        staged: list[tuple[Path, Path, Path]] = []
        done = 0
        source_paths = {source.absolute() for source, _ in pending_ops}
        for source, name in pending_ops:
            target = source.absolute().with_name(name)
            if (target.exists() or target.is_symlink()) and target not in source_paths:
                raise FileExistsError(f"重命名目标已存在: {target}")

        if control:
            control.checkpoint()
        # 两阶段提交及回滚内不响应取消，完整收尾后由调用者检查。
        try:
            for source, target_name in pending_ops:
                source = source.absolute()
                temp_path = source.with_name(
                    f"{KOMA_TMP_PREFIX}{uuid.uuid4().hex}{source.suffix}"
                )
                move_no_replace(source, temp_path)
                staged.append((temp_path, source.with_name(target_name), source))

            for i, (temp_path, final_path, original_path) in enumerate(staged):
                move_no_replace(temp_path, final_path)
                staged[i] = (final_path, final_path, original_path)
                done = i + 1
                if log_results:
                    logger.info(f"🔁 {original_path} -> {final_path.name}")
                if progress_callback:
                    progress_callback(
                        done,
                        len(staged),
                        f"重命名: {original_path} -> {final_path.name}",
                    )
        except TaskCancelled:
            self._rollback_rename(staged, done, root_path)
            raise
        except Exception as e:
            remaining = self._rollback_rename(staged, done, root_path)
            rows = [
                [str(root_path), str(original), str(current)]
                for current, _, original in remaining
                if current != original and current.exists()
            ]
            changes = [
                PathChange(original, current)
                for current, _, original in remaining
                if current != original and current.exists()
            ]
            if report_results is not None and pending_results is not None:
                current_paths = {
                    original: current for current, _, original in remaining
                }
                for result in pending_results:
                    current = current_paths.get(result.file, result.file)
                    result.status = Status.FAILED
                    result.output_path = current
                    result.error = str(e)
                    if current != result.file:
                        result.error += f"；回滚未完成，文件保留在 {current}"
                report_results.extend(pending_results)
            raise RenameBatchError([f"文件夹 {root_path}: {e}"], rows, changes) from e

        if path_changes is not None:
            path_changes.extend(
                PathChange(original, final) for _, final, original in staged
            )
        if return_csv:
            folder_csv_rows = [
                [
                    str(root_path),
                    str(original.relative_to(root_path.absolute())),
                    str(final.relative_to(root_path.absolute())),
                ]
                for _, final, original in staged
            ]
        if report_results is not None and pending_results is not None:
            report_results.extend(pending_results)
        return folder_csv_rows

    def _rollback_rename(
        self, staged: list[tuple[Path, Path, Path]], done: int, root_path: Path
    ) -> list[tuple[Path, Path, Path]]:
        """先腾空已发布名称，再按完整原路径恢复，绝不覆盖冲突文件。"""
        logger.warning(f"↩️ 正在回滚 {root_path} 中的重命名操作...")
        for i in range(done):
            current, target, original = staged[i]
            temporary = current.with_name(
                f"{KOMA_TMP_PREFIX}{uuid.uuid4().hex}{current.suffix}"
            )
            try:
                move_no_replace(current, temporary)
                staged[i] = (temporary, target, original)
            except OSError as e:
                logger.critical(f"⛔ 回滚暂存失败，保留 {current}: {e}")

        for i, (current, target, original) in enumerate(staged):
            try:
                move_no_replace(current, original)
                staged[i] = (original, target, original)
            except OSError as e:
                logger.critical(
                    f"⛔ 回滚受阻，文件保留在 {current}，未覆盖 {original}: {e}"
                )
        return staged

    def _write_csv_report(
        self, results: list[ConversionResult], report_dir: Path | None = None
    ) -> Path:
        """原子生成独立映射报告，失败时保留旧报告并给出准确路径。"""
        directory = self.target_dir if report_dir is None else Path(report_dir)
        csv_path = directory.absolute() / (
            f"rename_report_{int(time.time())}_{uuid.uuid4().hex[:8]}.csv"
        )
        try:
            write_report(csv_path, results)
            logger.info(f"📊 CSV 映射报告已生成: {csv_path}")
        except TaskCancelled:
            raise
        except Exception as e:
            raise OSError(f"生成 CSV 报告失败 {csv_path}: {e}") from e
        return csv_path
