"""任务独占配置的操作服务；不读取界面状态。"""

import copy
import uuid
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from natsort import natsorted
from send2trash import send2trash

from koma.config import ConverterConfig, GlobalConfig
from koma.core.archive import ArchiveHandler
from koma.core.binder import Binder
from koma.core.cleanup import (
    ArchivePlan,
    CleanPlan,
    CleanupCandidate,
    delete_owned_path,
    publish_cleaned_archive,
    require_owned_path,
)
from koma.core.converter import ConversionReportError, Converter, Status
from koma.core.deduplicator import Deduplicator
from koma.core.image_processor import ImageProcessor
from koma.core.operation_models import (
    BindOptions,
    CleanOptions,
    ConvertOptions,
    DedupeOptions,
    RenameOptions,
    validate_options,
)
from koma.core.renamer import RenameBatchError, Renamer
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
        self.node_id: str | None = None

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
        if options.enable_archive_scan and archive_output is None:
            raise ValueError("归档分析必须指定独立输出目录")
        opts = asdict(options)
        opts["enable_archive_scan"] = False
        candidates = []
        archives = []
        handler = ArchiveHandler(self.config.extensions)

        def collect(
            folder: Path,
            source: Path | None = None,
            members: dict[str, Path] | None = None,
        ):
            ids = []
            scanner = Scanner(folder, self.config.extensions, self.processor)
            reverse = {path: name for name, path in (members or {}).items()}
            for _, result in scanner.run(opts, self._progress, control=self.control):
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
                if source is None and options.enable_archive_scan:
                    archives.extend(result.archives)
            return tuple(ids)

        collect(root)
        archive_plans = []
        for source in natsorted(archives):
            self.control.checkpoint()
            stamp = path_stamp(source)
            extracted = handler.extract(
                source, workspace, unwrap_single_directory=False, control=self.control
            )
            ids = collect(extracted.root, source.absolute(), extracted.members)
            if path_stamp(source) != stamp:
                raise RuntimeError(f"分析期间原包已变化: {source}")
            archive_plans.append(
                ArchivePlan(
                    source.absolute(),
                    extracted.root,
                    ids,
                    stamp,
                    dict(extracted.members),
                )
            )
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
    ) -> OperationResult:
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

        def checkpoint():
            try:
                self.control.checkpoint()
            except TaskCancelled:
                self._finish(
                    OperationResult(
                        "cancelled",
                        tuple(issues),
                        tuple(changes),
                        published_paths=tuple(published),
                        stats={"removed": removed},
                    )
                )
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
                if archive and path_stamp(archive.source) != archive.stamp:
                    raise RuntimeError("原包在审核后已变化")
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
                if path_stamp(source) != archive.stamp:
                    raise RuntimeError("发布前原包已变化")
                if plan.archive_output is None:
                    raise ValueError("归档输出目录缺失")
                output = publish_cleaned_archive(
                    archive.extracted_root,
                    source,
                    plan.root,
                    plan.archive_output,
                    repack=plan.options.repack,
                    pack_format=plan.options.pack_format,
                    include_system_junk=True,
                    control=self.control,
                )
                published.append(output)
                changes.append(PathChange(source, output))
                completed_ids = tuple(
                    value for value in archive.candidate_ids if value in selected
                )
                removed += len(completed_ids)
                self.emit(
                    TaskEvent(
                        self.control.task_id,
                        self.node_id,
                        "progress",
                        "已发布清理归档",
                        payload={"removed_ids": completed_ids},
                    )
                )
            except TaskCancelled:
                checkpoint()
                raise
            except (OSError, ValueError, RuntimeError) as error:
                issues.append(Issue(str(source), str(error)))
        checkpoint()
        return self._finish(
            OperationResult(
                "partial"
                if issues and removed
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
        include_system_junk: bool = False,
        owned_root: Path | None = None,
    ) -> OperationResult:
        validate_options(options)
        self.control.checkpoint()
        try:
            result = Renamer(root, self.config.extensions, self.processor).run(
                asdict(options),
                self._progress,
                report_dir=report_dir,
                include_system_junk=include_system_junk,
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
        config = ConverterConfig(
            **{
                key: value
                for key, value in asdict(options).items()
                if key in ConverterConfig.__dataclass_fields__
            }
        )
        scanner = Scanner(source, self.config.extensions, self.processor)
        converter = Converter(source, target, config, self.processor)
        reports = ()
        report_issue = []
        try:
            results = converter.run(
                scanner.run(
                    {
                        "enable_ad_scan": options.skip_ads,
                        "enable_custom_ad_scan": options.enable_custom_ad_scan,
                        "custom_ad_dir": options.custom_ad_dir,
                    },
                    control=self.control,
                ),
                self._progress,
                report_dir=report_dir,
                control=self.control,
            )
            reports = tuple(converter.report_paths)
        except ConversionReportError as error:
            results = error.results
            report_issue.append(Issue(str(error.report_path), str(error)))
        issues = tuple(
            report_issue
            + [
                Issue(str(result.file), result.error)
                for result in results
                if result.status == Status.ERROR
            ]
        )
        changes = tuple(
            PathChange(result.file.absolute(), result.output_path.absolute())
            for result in results
            if result.output_path is not None
        )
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
                stats={"converted": len(changes), "failed": len(issues)},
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
    ) -> OperationResult:
        self.control.checkpoint()
        if decision.action == "cancel":
            self.control.cancel()
            self.control.checkpoint()
        selected = set(decision.selected_ids) if decision.action == "apply" else set()
        deletion = plan_deletions(
            plan.candidates, selected, require_survivor=owned_root is not None
        )
        issues = [
            Issue(None, f"保留项保护，未删除: {value}")
            for value in deletion.blocked_ids
        ]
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
                stats={"removed": removed, "blocked": len(deletion.blocked_ids)},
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
                stats={"pages": len(result.path_changes)},
            )
        )
