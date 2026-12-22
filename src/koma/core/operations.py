"""任务独占配置的操作服务；不读取界面状态。"""

import copy
import uuid
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from natsort import natsorted
from send2trash import send2trash

from koma.config import ARCHIVE_OUTPUT_FORMATS, GlobalConfig
from koma.core.archive import ArchiveHandler
from koma.core.binder import Binder
from koma.core.cleanup import (
    ArchivePlan,
    CleanPlan,
    CleanupCandidate,
    delete_owned_path,
    publish_cleaned_archive,
    replace_cleaned_archive_in_place,
    require_owned_path,
)
from koma.core.converter import ConversionReportError, Converter
from koma.core.deduplicator import Deduplicator
from koma.core.duplicate_verification import verify_duplicate_selection
from koma.core.image_processor import ImageProcessor
from koma.core.operation_models import (
    BindOptions,
    CleanOptions,
    ConvertOptions,
    DedupeOptions,
    RenameOptions,
    UpscaleOptions,
    validate_options,
)
from koma.core.renamer import RenameBatchError, Renamer
from koma.core.results import Status
from koma.core.scanner import Scanner
from koma.core.selection import (
    DuplicatePlan,
    build_duplicate_plan,
    path_stamp,
    plan_deletions,
)
from koma.core.task import (
    Issue,
    OperationResult,
    PathChange,
    ReviewDecision,
    TaskCancelled,
    TaskControl,
    TaskEvent,
)
from koma.utils import logger


def _validated_archive_stamp(
    source: Path, root: Path, expected: tuple[int, int, int, int] | None = None
) -> tuple[int, int, int, int]:
    source = source.absolute()
    root = root.resolve(strict=True)
    for ancestor in (source, *source.parents):
        if ancestor.is_symlink() or ancestor.is_junction():
            raise RuntimeError("拒绝通过链接处理原包")
        if ancestor == root:
            break
    resolved = source.resolve(strict=True)
    if not resolved.is_file() or not resolved.is_relative_to(root):
        raise RuntimeError("原包已移出输入目录或不再是普通文件")
    stamp = path_stamp(source)
    if expected is not None and stamp != expected:
        raise RuntimeError("原包在审核后已变化")
    return stamp


class OperationService:
    def __init__(
        self,
        config: GlobalConfig,
        control: TaskControl,
        emit: Callable[[TaskEvent], None],
    ):
        self.config = copy.deepcopy(config)
        self.control = control
        self.emit = emit
        self.processor = ImageProcessor(self.config.scanner)
        self.workflow_mode = False
        self.node_id: str | None = None
        self.describe_path: Callable[[Path], str] = str

    def _progress(self, current: int, total: int, message: str) -> None:
        self.emit(
            TaskEvent(
                self.control.task_id,
                self.node_id,
                "progress",
                message,
                current,
                total or None,
            )
        )

    def _finish(self, result: OperationResult) -> OperationResult:
        self.control.results.append(result)
        return result

    def upscale(
        self,
        source: Path,
        target: Path,
        options: UpscaleOptions,
        *,
        report_dir: Path | None = None,
    ) -> OperationResult:
        """独立工具与工作流共用逐页输出、归档校验和来源只读契约。"""
        from koma.core.upscale.processor import UpscaleProcessor

        return self._finish(
            UpscaleProcessor(self.config).run(
                source,
                target,
                copy.deepcopy(options),
                control=self.control,
                emit=self.emit,
                report_dir=report_dir,
                owned_source=self.workflow_mode,
            )
        )

    def analyze_clean(
        self,
        root: Path,
        options: CleanOptions,
        workspace: Path,
        *,
        archive_output: Path | None = None,
    ) -> CleanPlan:
        validate_options(options)
        root = root.resolve(strict=True)
        workspace = workspace.absolute()
        if not root.is_dir():
            raise ValueError("扫描输入必须是文件夹")
        if (
            not workspace.is_dir()
            or any(workspace.iterdir())
            or workspace.is_symlink()
            or workspace.is_junction()
        ):
            raise ValueError("workspace 必须是调用者持有的独占空临时目录")
        if workspace.is_relative_to(root):
            raise ValueError("扫描临时目录不能在输入树内")
        opts = asdict(options)
        opts["clean_non_images"] = True
        opts["include_archives"] = False
        if options.include_archives and archive_output is not None:
            opts["archive_out_path"] = str(archive_output)
        candidates = []
        archives = []
        handler = ArchiveHandler(self.config.extensions)

        def collect(
            folder: Path,
            source: Path | None = None,
            members: dict[str, Path] | None = None,
            display_source: Path | None = None,
        ):
            ids = []
            scanner = Scanner(folder, self.config.extensions, self.processor)
            reverse = {path: name for name, path in (members or {}).items()}
            scan_options = opts.copy()
            scan_options["display_archive_source"] = display_source
            for _, result in scanner.run(
                scan_options, self._progress, control=self.control
            ):
                self.control.checkpoint()
                for category, paths in (("ad", result.ads), ("junk", result.junk)):
                    for path in paths:
                        path = path.absolute()
                        member = reverse.get(path)
                        if source is not None and member is None and path.is_dir():
                            relative = path.relative_to(folder).as_posix()
                            if any(
                                name.startswith(relative + "/")
                                for name in (members or {})
                            ):
                                member = relative
                        candidate = CleanupCandidate(
                            uuid.uuid4().hex,
                            category,
                            path,
                            source or path,
                            member if source else None,
                            path_stamp(path),
                        )
                        if source is not None and candidate.member_path is None:
                            raise ValueError(f"归档候选缺少原成员映射: {path}")
                        candidates.append(candidate)
                        ids.append(candidate.id)
                if source is None and options.include_archives:
                    archives.extend(result.archives)
            return tuple(ids)

        self._progress(0, 0, "正在扫描输入目录")
        collect(root)
        archive_count = len(archives)
        self._progress(0, 0, "输入目录扫描完成")
        archive_plans = []
        for index, source in enumerate(natsorted(archives), start=1):
            self.control.checkpoint()
            self._progress(
                0,
                0,
                f"正在分析归档 ({index}/{archive_count})：{source.name}",
            )
            stamp = _validated_archive_stamp(source, root)
            extracted = handler.extract(
                source, workspace, unwrap_single_directory=False, control=self.control
            )
            ids = collect(
                extracted.root,
                source.absolute(),
                extracted.members,
                display_source=source.absolute(),
            )
            _validated_archive_stamp(source, root, stamp)
            archive_plans.append(
                ArchivePlan(
                    source.absolute(),
                    extracted.root,
                    ids,
                    stamp,
                    dict(extracted.members),
                    extracted.workspace,
                )
            )
            self._progress(
                0,
                0,
                f"已分析归档 ({index}/{archive_count})：{source.name}",
            )
        self._progress(0, 0, "候选分析完成")
        return CleanPlan(
            root,
            workspace,
            copy.deepcopy(options),
            archive_output,
            tuple(
                natsorted(
                    candidates,
                    key=lambda candidate: (
                        str(candidate.source_path) + (candidate.member_path or "")
                    ),
                )
            ),
            tuple(archive_plans),
        )

    def apply_clean(
        self,
        plan: CleanPlan,
        decision: ReviewDecision,
        *,
        owned_root: Path | None = None,
        delete_source_archive: bool = False,
    ) -> OperationResult:
        if type(delete_source_archive) is not bool:
            raise ValueError("原包回收选项必须是布尔值")
        if delete_source_archive and owned_root is not None:
            raise ValueError("工作流只允许处理独占副本，不能回收原包")
        self.control.checkpoint()
        if decision.action == "cancel":
            self.control.cancel()
            self.control.checkpoint()
        valid = {candidate.id for candidate in plan.candidates}
        selected = set(decision.selected_ids) if decision.action == "apply" else set()
        if not selected <= valid:
            raise ValueError("清理审核包含未知候选")
        issues = []
        published = []
        changes = []
        removed = 0
        archive_by_source = {archive.source: archive for archive in plan.archives}
        changed_archives = set()
        failed_archives = set()

        cancel_result_recorded = False

        def checkpoint():
            nonlocal cancel_result_recorded
            try:
                self.control.checkpoint()
            except TaskCancelled:
                if not cancel_result_recorded:
                    self._finish(
                        OperationResult(
                            "cancelled",
                            tuple(issues),
                            tuple(changes),
                            published_paths=tuple(published),
                            stats={"removed": removed},
                        )
                    )
                    cancel_result_recorded = True
                raise

        for candidate in plan.candidates:
            if candidate.id not in selected:
                continue
            checkpoint()
            try:
                archive = (
                    archive_by_source.get(candidate.source_path)
                    if candidate.member_path is not None
                    else None
                )
                if archive:
                    _validated_archive_stamp(archive.source, plan.root, archive.stamp)
                if path_stamp(candidate.path) != candidate.stamp:
                    raise RuntimeError("候选在审核后已替换或修改")
                if archive:
                    delete_owned_path(candidate.path, plan.workspace)
                    changed_archives.add(archive.source)
                elif owned_root is not None:
                    delete_owned_path(candidate.path, owned_root)
                else:
                    send2trash(str(candidate.path))
                if not archive:
                    removed += 1
                    logger.info("已删除清理项: %s", self.describe_path(candidate.path))
                    self.emit(
                        TaskEvent(
                            self.control.task_id,
                            self.node_id,
                            "progress",
                            "已删除候选",
                            payload={"removed_ids": (candidate.id,)},
                        )
                    )
            except TaskCancelled:
                raise
            except (OSError, ValueError, RuntimeError) as error:
                issues.append(Issue(str(candidate.source_path), str(error)))
                if candidate.member_path is not None:
                    failed_archives.add(candidate.source_path)
        for source in natsorted(changed_archives - failed_archives):
            checkpoint()
            archive = archive_by_source[source]
            try:
                _validated_archive_stamp(source, plan.root, archive.stamp)
                if plan.archive_output is None:
                    if owned_root is not None:
                        raise ValueError("工作流归档清理必须使用独占暂存输出")
                    output = replace_cleaned_archive_in_place(
                        archive.extracted_root,
                        source,
                        plan.root,
                        expected_stamp=archive.stamp,
                        pack_format=plan.options.pack_format,
                        control=self.control,
                    )
                else:
                    suffix = source.suffix.lower().lstrip(".")
                    pack_format = plan.options.pack_format
                    if owned_root is not None:
                        pack_format = (
                            suffix if suffix in ARCHIVE_OUTPUT_FORMATS else "zip"
                        )
                    output = publish_cleaned_archive(
                        archive.extracted_root,
                        source,
                        plan.root,
                        plan.archive_output,
                        pack_format=pack_format,
                        control=self.control,
                    )
                published.append(output)
                changes.append(PathChange(source, output))
                completed_ids = tuple(
                    value for value in archive.candidate_ids if value in selected
                )
                removed += len(completed_ids)
                for candidate in plan.candidates:
                    if candidate.id in completed_ids:
                        logger.info(
                            "已删除归档内容: %s!/%s",
                            self.describe_path(source),
                            candidate.member_path,
                        )
                self.emit(
                    TaskEvent(
                        self.control.task_id,
                        self.node_id,
                        "progress",
                        "已发布清理归档",
                        payload={"removed_ids": completed_ids},
                    )
                )
                if delete_source_archive and plan.archive_output is not None:
                    # 发布成功后检查取消、来源与输出身份，最后才回收原包。
                    checkpoint()
                    _validated_archive_stamp(source, plan.root, archive.stamp)
                    if output.resolve(strict=True) == source.resolve(strict=True):
                        raise RuntimeError("清理结果与原包相同；保留原包")
                    if source.samefile(output):
                        raise RuntimeError("清理结果与原包是同一文件；保留原包")
                    send2trash(str(source))
                    logger.info("已回收原归档: %s", self.describe_path(source))
            except TaskCancelled:
                checkpoint()
                raise
            except (OSError, ValueError, RuntimeError) as error:
                issues.append(Issue(str(source), str(error)))
        checkpoint()
        return self._finish(
            OperationResult(
                "partial"
                if issues and (removed or published)
                else "failed"
                if issues
                else "succeeded",
                tuple(issues),
                tuple(changes),
                published_paths=tuple(published),
                stats={"removed": removed},
            )
        )

    def rename(
        self,
        root: Path,
        options: RenameOptions,
        *,
        report_dir: Path | None = None,
        preserve_archive_structure: bool = False,
        owned_root: Path | None = None,
    ) -> OperationResult:
        validate_options(options)
        self.control.checkpoint()
        try:
            result = Renamer(root, self.config.extensions, self.processor).run(
                asdict(options),
                self._progress,
                report_dir=report_dir,
                preserve_archive_structure=preserve_archive_structure,
                control=self.control,
                owned_root=owned_root,
            )
            return self._finish(
                OperationResult(
                    "succeeded",
                    path_changes=tuple(result.path_changes),
                    report_paths=tuple(result.report_paths),
                    stats={"renamed": len(result.path_changes)},
                )
            )
        except RenameBatchError as error:
            return self._finish(
                OperationResult(
                    "partial" if error.path_changes else "failed",
                    tuple(Issue(None, message) for message in error.failures),
                    tuple(error.path_changes),
                    tuple(error.report_paths),
                )
            )

    def convert(
        self,
        source: Path,
        target: Path,
        options: ConvertOptions,
        *,
        report_dir: Path | None = None,
    ) -> OperationResult:
        validate_options(options)
        self.control.checkpoint()
        config = copy.deepcopy(self.config.converter)
        for key, value in asdict(options).items():
            if key in config.__dataclass_fields__:
                setattr(config, key, value)
        scanner = Scanner(source, self.config.extensions, self.processor)
        converter = Converter(
            source,
            target,
            config,
            self.processor,
            include_archives=options.include_archives,
            pack_format=options.pack_format,
            ext_config=self.config.extensions,
            preserve_whitelist=options.preserve_whitelist,
        )
        reports = ()
        report_issue = []
        try:
            results = converter.run(
                scanner.run(
                    getattr(self, "workflow_scan_options", {}),
                    control=self.control,
                    track_all_files=True,
                ),
                self._progress,
                report_dir=report_dir,
                control=self.control,
                export_report=not self.workflow_mode,
            )
            reports = tuple(converter.report_paths)
        except ConversionReportError as error:
            results = error.results
            report_issue.append(Issue(str(error.report_path), str(error)))
        issues = tuple(
            report_issue
            + converter.issues
            + [
                Issue(str(result.file), result.error)
                for result in results
                if result.status == Status.FAILED
            ]
        )
        changes = tuple(converter.path_changes)
        return self._finish(
            OperationResult(
                "partial"
                if issues and changes
                else "failed"
                if issues
                else "succeeded",
                issues,
                changes,
                reports,
                stats={
                    "converted": sum(
                        result.output_path is not None for result in results
                    ),
                    "failed": sum(result.status == Status.FAILED for result in results),
                },
                conversion_results=tuple(results),
            )
        )

    def analyze_duplicates(
        self, roots: list[Path], options: DedupeOptions
    ) -> DuplicatePlan:
        validate_options(options)
        self.control.checkpoint()
        groups = Deduplicator(self.config.extensions, self.config.deduplicator).run(
            roots, options.mode, options.threshold, self._progress, control=self.control
        )
        return build_duplicate_plan(groups)

    def apply_duplicates(
        self,
        plan: DuplicatePlan,
        decision: ReviewDecision,
        *,
        owned_root: Path | None = None,
        verify_content: bool = False,
    ) -> OperationResult:
        self.control.checkpoint()
        if decision.action == "cancel":
            self.control.cancel()
            self.control.checkpoint()
        selected = set(decision.selected_ids) if decision.action == "apply" else set()
        if not selected <= {candidate.id for candidate in plan.candidates}:
            raise ValueError("选择包含不属于本次查重的候选")
        verification = None
        content_blocked = set()
        if verify_content and selected:
            verification = verify_duplicate_selection(
                plan,
                selected,
                ArchiveHandler(self.config.extensions),
                self.control,
                self._progress,
            )
            content_blocked = selected - verification.selected_ids
            selected = verification.selected_ids
        deletion = plan_deletions(
            plan.candidates, selected, require_survivor=owned_root is not None
        )
        issues = [
            Issue(None, f"保留项保护，未删除: {value}")
            for value in deletion.blocked_ids
        ]
        if verification is not None:
            issues.extend(verification.issues)
            for issue in verification.issues:
                logger.warning("%s：%s", issue.message, issue.path)
                self._progress(0, 0, f"{issue.message}：{issue.path}")
        candidates = {candidate.id: candidate for candidate in plan.candidates}
        removed = 0
        failures = 0

        def checkpoint():
            try:
                self.control.checkpoint()
            except TaskCancelled:
                self._finish(
                    OperationResult(
                        "cancelled", tuple(issues), stats={"removed": removed}
                    )
                )
                raise

        for operation in deletion.operations:
            checkpoint()
            try:
                if verification is not None:
                    verification.check(operation.candidate_ids, self.control)
                for value in operation.candidate_ids:
                    candidate = candidates[value]
                    if path_stamp(candidate.path) != candidate.stamp:
                        raise RuntimeError(f"候选已替换或修改: {candidate.path}")
                    if owned_root is not None:
                        require_owned_path(candidate.path, owned_root)
                if owned_root is None:
                    send2trash(str(operation.path))
                else:
                    delete_owned_path(operation.path, owned_root)
                removed += len(operation.candidate_ids)
                logger.info("已删除重复项: %s", self.describe_path(operation.path))
                self.emit(
                    TaskEvent(
                        self.control.task_id,
                        self.node_id,
                        "progress",
                        "已删除重复项",
                        payload={"removed_ids": operation.candidate_ids},
                    )
                )
            except TaskCancelled:
                self._finish(
                    OperationResult(
                        "cancelled", tuple(issues), stats={"removed": removed}
                    )
                )
                raise
            except (OSError, ValueError, RuntimeError) as error:
                issues.append(Issue(str(operation.path), str(error)))
                failures += 1
        checkpoint()
        return self._finish(
            OperationResult(
                "partial"
                if failures and removed
                else "failed"
                if failures
                else "succeeded",
                tuple(issues),
                stats={
                    "removed": removed,
                    "blocked": len(content_blocked | set(deletion.blocked_ids)),
                },
            )
        )

    def bind(
        self, inputs: list[Path], target: Path, options: BindOptions
    ) -> OperationResult:
        validate_options(options)
        self.control.checkpoint()
        result = Binder(
            target, self.config.extensions, ArchiveHandler(self.config.extensions)
        ).run(inputs, asdict(options), self._progress, control=self.control)
        return self._finish(
            OperationResult(
                "succeeded",
                path_changes=tuple(result.path_changes),
                report_paths=tuple(result.report_paths),
                stats={
                    "pages": sum(
                        change.new_path.suffix.lower()
                        in self.config.extensions.all_supported_img
                        for change in result.path_changes
                    )
                },
            )
        )
