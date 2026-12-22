"""漫画高清化独立工具页：统一参数、预览会话和串行文件任务。"""

from __future__ import annotations

import copy
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from koma.config import GlobalConfig
from koma.core.file_safety import output_directory
from koma.core.operation_models import UpscaleOptions
from koma.core.operations import OperationService
from koma.core.task import OperationResult, TaskEvent
from koma.core.upscale.devices import device_choices
from koma.core.upscale.models import ModelStore
from koma.core.upscale.preview import (
    PreviewRequest,
    PreviewSession,
    PreviewSnapshot,
    export_preview,
)
from koma.ui.description import DescriptionLabel
from koma.ui.forms import OptionsForm, UpscaleDeviceCombo
from koma.ui.results import format_operation_result
from koma.ui.tasks import TaskManager
from koma.ui.upscale import PreviewComparisonWindow
from koma.ui.widgets import PathInput, StatusLabel, confirm_cancel, open_path
from koma.utils import logger


@dataclass
class _Job:
    kind: str
    session: PreviewSession | None = None
    request: PreviewRequest | None = None
    snapshot: PreviewSnapshot | None = None
    options: UpscaleOptions | None = None
    window: PreviewComparisonWindow | None = None
    path: Path | None = None
    resources: ExitStack | None = None
    title: str = ""
    device: str = "auto"


class UpscalePage(QWidget):
    """固定四页样本；模型安装和推理均经唯一 TaskManager 串行化。"""

    def __init__(
        self,
        config: GlobalConfig,
        tasks: TaskManager,
        model_store: ModelStore,
        parent: QWidget | None = None,
        *,
        manager_opener=None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.tasks = tasks
        self.model_store = model_store
        self.manager_opener = manager_opener
        self._jobs: dict[str, _Job] = {}
        self._active_job: str | None = None
        self._cancelling: set[str] = set()
        self._preview_requested = False
        self._submitting = False
        self._submission_events: list[TaskEvent] = []
        self._submission_results: list[tuple[str, OperationResult]] = []
        self._closing = False
        self._sample_session: PreviewSession | None = None
        self.preview_windows: list[PreviewComparisonWindow] = []
        self._suggested_output = ""
        self._output_path: Path | None = None
        self._publication_paths: list[Path] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)
        title = QLabel("高清放大")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        description = DescriptionLabel(
            "递归遍历文件夹和归档内图片，自动识别黑白／彩色并使用对应模型放大。"
        )
        layout.addWidget(description)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget()
        form_layout = QVBoxLayout(content)
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(8)
        self.input = PathInput()
        self.input.setPlaceholderText("拖入或选择输入文件夹")
        form_layout.addWidget(self.input)
        self.output = PathInput()
        self.output.setPlaceholderText("拖入或选择输出文件夹，不得位于输入文件夹内")
        form_layout.addWidget(self.output)
        self.input.changed.connect(self._input_changed)
        self.options = OptionsForm(
            UpscaleOptions(
                bw_model=config.upscaler.bw_model,
                color_model=config.upscaler.color_model,
                scale=config.upscaler.scale,
                include_archives=True,
                pack_format="zip",
                preserve_whitelist=True,
                export_csv=True,
            )
        )
        self.pack_format = self.options.controls["pack_format"]
        form_layout.addWidget(self.options)
        self.device = UpscaleDeviceCombo(device_choices(), config.upscaler.device)
        options_layout = self.options.layout()
        assert isinstance(options_layout, QFormLayout)
        scale_field = self.options.controls["scale"].parentWidget()
        scale_row = next(
            row
            for row in range(options_layout.rowCount())
            if (
                (item := options_layout.itemAt(row, QFormLayout.ItemRole.FieldRole))
                is not None
                and item.widget() is scale_field
            )
        )
        options_layout.insertRow(scale_row + 1, "运行设备", self.device)
        self.manage_models = QPushButton("管理模型")
        self.manage_models.clicked.connect(self._open_manager)
        form_layout.addWidget(self.manage_models)
        form_layout.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        actions = QHBoxLayout()
        self.preview_button = QPushButton("预览效果")
        self.preview_button.setMinimumHeight(32)
        self.preview_button.clicked.connect(self._generate)
        actions.addWidget(self.preview_button)
        self.start = QPushButton("开始高清化")
        self.start.setMinimumHeight(32)
        self.start.clicked.connect(self._run)
        actions.addWidget(self.start, 2)
        self.cancel = QPushButton("安全取消")
        self.cancel.setMinimumHeight(32)
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self._cancel)
        actions.addWidget(self.cancel)
        layout.addLayout(actions)
        report_row = QHBoxLayout()
        self.reports = QComboBox()
        self.reports.setEnabled(False)
        self.reports.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.reports.setMinimumContentsLength(12)
        report_row.addWidget(self.reports, 1)
        self.report = QPushButton("打开 CSV 报告")
        self.report.setEnabled(False)
        self.report.clicked.connect(self._open_report)
        self.open_output = QPushButton("打开输出文件夹")
        self.open_output.setEnabled(False)
        self.open_output.clicked.connect(self._open_output)
        report_row.addWidget(self.report)
        report_row.addWidget(self.open_output)
        layout.addLayout(report_row)
        self.status = StatusLabel("就绪；首次运行前请主动安装所需模型。")
        layout.addWidget(self.status)
        self.details = QLabel("")
        self.details.setTextFormat(Qt.TextFormat.PlainText)
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        self._refresh_models()
        self.options.changed.connect(self._mark_stale)
        self.tasks.event.connect(self._event)
        self.tasks.finished.connect(self._finished)
        self.output.changed.connect(lambda _value: self._update_controls())
        self._update_controls()

    def load_preferences(self) -> None:
        self.options.load_upscale_preferences(self.config.upscaler)
        self.device.set_device(self.config.upscaler.device)

    def _options(self) -> UpscaleOptions:
        return self.options.value()

    def _input_changed(self, value: str) -> None:
        self._suggested_output = ""
        self._output_path = None
        self.reports.clear()
        self.reports.setEnabled(False)
        self.open_output.setEnabled(False)
        self.report.setEnabled(False)
        self.details.clear()
        suggestion = (
            output_directory("高清化", Path(value), unique=False).as_posix()
            if value.strip()
            else ""
        )
        self.output.setText(suggestion)
        self._suggested_output = suggestion
        self._discard_current_session()
        self._update_controls()

    def _discard_current_session(self) -> None:
        old, self._sample_session = self._sample_session, None
        if old is None:
            return
        for task_id, job in tuple(self._jobs.items()):
            if job.session is old:
                self.tasks.cancel(task_id)
        if not any(job.session is old for job in self._jobs.values()):
            old.close()

    def _runtime_config(self, options: UpscaleOptions) -> GlobalConfig:
        """为本次任务捕获页面参数，不写入共享配置或配置文件。"""
        config = copy.deepcopy(self.config)
        config.upscaler = replace(
            config.upscaler,
            bw_model=options.bw_model,
            color_model=options.color_model,
            scale=options.scale,
            device=self.device.currentData(),
        )
        return config

    def _submit(self, work, *, title: str, job: _Job, model_ids=()) -> bool:
        resources = ExitStack()
        self._submitting = True
        submitted = False
        try:
            ready = tuple(
                model_id
                for model_id in dict.fromkeys(model_ids)
                if model_id != "none"
                and self.model_store.status(model_id).state in {"ready", "in_use"}
            )
            if ready:
                resources.enter_context(
                    self.model_store.lease(ready, include_cli=job.device != "cpu")
                )
            job.resources = resources
            task_id = self.tasks.submit(
                work, title=title, show_in_tasks=job.kind == "run"
            )
            job.title = title
            if job.kind != "run":
                logger.info("%s：已排队", title)
            self._jobs[task_id] = job
            if self._active_job is None:
                self._active_job = task_id
            submitted = True
            self.status.setText(
                "已排队保存。"
                if job.kind == "export"
                else "已排队；任务由共享队列串行执行。"
            )
        except Exception as error:
            if job.kind != "run":
                logger.error("%s：无法提交任务：%s", title, error)
            resources.close()
            if job.snapshot is not None:
                job.snapshot.close()
            if job.window is not None and not job.window.is_closed:
                job.window.set_status("无法提交任务")
                job.window.set_problem(str(error))
            QMessageBox.warning(self, "无法提交任务", str(error))
        finally:
            self._submitting = False
        events, self._submission_events = self._submission_events, []
        results, self._submission_results = self._submission_results, []
        for event in events:
            self._event(event)
        for task_id, result in results:
            self._finished(task_id, result)
        self._refresh_models()
        self._update_controls()
        return submitted

    def _generate(self) -> None:
        if self._closing:
            return
        if self._active_job is not None:
            job = self._jobs.get(self._active_job)
            if (
                self._active_job in self._cancelling
                and job is not None
                and job.kind in {"load", "preview"}
            ):
                self._preview_requested = True
                self.status.setText("当前预览正在取消……")
                return
            if job is None or job.kind != "preview":
                return
        try:
            options = self._options()
            session = self._sample_session
            if session is None or not session.samples:
                self._discard_current_session()
                source = Path(self.input.text().strip()).expanduser().absolute()
                if not self.input.text().strip() or not source.is_dir():
                    raise ValueError("请选择现存输入文件夹")
                session = PreviewSession(copy.deepcopy(self.config), self.model_store)
                self._sample_session = session
            device = self.device.currentData()
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "无法生成预览", str(error))
            return
        window = PreviewComparisonWindow(
            None, self._queue_export_from_window, self.window()
        )
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.preview_windows.append(window)
        window.finished.connect(lambda _result: self._preview_closed(window))
        window.show()
        if session.samples:
            self._submit_preview(session, options, window, device=device)
            return

        def work(control, emit):
            return session.load(source, options, control=control, emit=emit)

        if not self._submit(
            work,
            title="读取预览样本",
            job=_Job(
                "load", session=session, options=options, window=window, device=device
            ),
        ):
            self._discard_current_session()

    def _submit_preview(self, session, options, window, *, device: str) -> None:
        if window is None or window.is_closed or self._closing:
            return
        try:
            request = session.request(options, device=device)
            with closing(session.pin_originals(request)) as originals:
                window.set_snapshot(originals)
        except (ValueError, KeyError) as error:
            window.set_status("无法生成预览")
            window.set_problem(str(error))
            logger.error("高清化预览：无法生成预览：%s", error)
            return

        def work(control, emit):
            return session.generate(request, control=control, emit=emit)

        self._submit(
            work,
            title="高清化预览",
            job=_Job(
                "preview",
                session=session,
                request=request,
                window=window,
                device=device,
            ),
            model_ids=(options.bw_model, options.color_model),
        )

    def _preview_closed(self, window) -> None:
        if window in self.preview_windows:
            self.preview_windows.remove(window)
        if not self.preview_windows:
            self._preview_requested = False
        for task_id, job in tuple(self._jobs.items()):
            if job.window is window:
                self.tasks.cancel(task_id)
        if not self.preview_windows:
            self._discard_current_session()
        self._update_controls()

    def _run(self) -> None:
        if self._active_job is not None:
            return
        try:
            options = self._options()
            raw_source, raw_target = (
                self.input.text().strip(),
                self.output.text().strip(),
            )
            if not raw_source or not raw_target:
                raise ValueError("请选择输入和输出文件夹")
            source = Path(raw_source).expanduser().resolve(strict=True)
            if not source.is_dir():
                raise ValueError("输入必须是现存文件夹")
            target = Path(raw_target).expanduser().absolute()
            if self._suggested_output and raw_target == self._suggested_output:
                target = output_directory("高清化", source, unique=False)
            resolved_target = target.resolve(strict=False)
            if resolved_target == source or resolved_target.is_relative_to(source):
                raise ValueError("输出目录不能与输入目录相同或位于输入目录内")
            config = self._runtime_config(options)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "无法开始高清化", str(error))
            return

        self._publication_paths.append(target)

        def work(control, emit):
            return OperationService(config, control, emit).upscale(
                source, target, options
            )

        submitted = self._submit(
            work,
            title="高清放大",
            job=_Job("run", path=target, device=config.upscaler.device),
            model_ids=(options.bw_model, options.color_model),
        )
        if submitted:
            self.reports.clear()
            self.reports.setEnabled(False)
            self.report.setEnabled(False)
            self.open_output.setEnabled(False)
            self._output_path = None

    def _cancel(self, *, prompt: bool = True) -> None:
        task_id = self._active_job
        if task_id is None or task_id in self._cancelling:
            return
        job = self._jobs[task_id]
        if prompt:
            if job.kind == "run":
                detail = (
                    "将停止处理，保留已经完成的图片和归档。"
                    "未完成的漫画会在名称前加上“(未完成) ”。"
                )
            elif job.kind == "preview":
                detail = "将停止生成预览。"
            else:
                detail = "正在安全取消，请稍等片刻……"
            if (
                not confirm_cancel(self, job.title, detail)
                or task_id != self._active_job
            ):
                return
        self._cancelling.add(task_id)
        self.cancel.setEnabled(False)
        self.status.setText("正在安全取消，请稍等片刻……")
        self.tasks.cancel(task_id)

    def _event(self, event: TaskEvent) -> None:
        if self._submitting:
            self._submission_events.append(event)
            return
        job = self._jobs.get(event.task_id)
        if job is None:
            return
        if event.kind == "state" and event.payload == "cancelling":
            self._cancelling.add(event.task_id)
            if event.task_id == self._active_job:
                self.cancel.setEnabled(False)
                self.status.setText(
                    "正在安全取消，请稍等片刻……"
                    if job.kind in {"run", "preview"}
                    else event.message
                )
            if job.kind != "run":
                logger.info("%s：正在安全取消……", job.title)
            if job.window is not None:
                job.window.set_status(
                    "正在取消预览……" if job.kind == "preview" else "正在安全取消……"
                )
        if event.task_id in self._cancelling:
            return
        window = job.window
        if job.kind == "load" and event.kind == "progress" and window is not None:
            window.set_status(event.message)
        if event.kind in {"upscale_preview_started", "upscale_preview"}:
            request = job.request
            payload = event.payload
            if (
                job.session is not self._sample_session
                or request is None
                or not isinstance(payload, dict)
                or payload.get("session_id") != request.session_id
                or payload.get("generation") != request.generation
                or (
                    event.kind == "upscale_preview"
                    and payload.get("page_id")
                    not in {page.page_id for page in request.pages}
                )
            ):
                return
            snapshot = payload.get("snapshot")
            if isinstance(snapshot, PreviewSnapshot) and window is not None:
                window.set_snapshot(snapshot)
                window.set_status(
                    f"已处理 {event.current}/{event.total} 页"
                    if event.current and event.total
                    else "正在生成模型结果…"
                )
        if job.kind != "run":
            if event.kind == "state":
                if event.payload == "running":
                    logger.info("%s：开始运行", job.title)
                    if window is not None:
                        window.set_status(event.message)
                elif event.payload == "queued":
                    if window is not None and not window.is_closed:
                        window.set_status("已排队；等待前面的任务结束。")
                    return
            elif (
                event.kind == "upscale_preview"
                and isinstance(event.payload, dict)
                and event.payload.get("error")
            ):
                logger.warning(
                    "%s：%s；问题：%s",
                    job.title,
                    event.message,
                    event.payload["error"],
                )
            elif event.kind != "result":
                logger.info("%s：%s", job.title, event.message)
        if event.kind != "result" and event.task_id == self._active_job:
            self.status.setText(event.message)

    def _finished(self, task_id: str, result: OperationResult) -> None:
        if self._submitting:
            self._submission_results.append((task_id, result))
            return
        job = self._jobs.pop(task_id, None)
        if job is None:
            return
        output = getattr(result, "output_path", None)
        for path in (
            *getattr(result, "published_paths", ()),
            *((output,) if output else ()),
        ):
            if path not in self._publication_paths:
                self._publication_paths.append(path)
        self._cancelling.discard(task_id)
        if job.resources is not None:
            job.resources.close()
        if self._active_job == task_id:
            self._active_job = next(iter(self._jobs), None)
        message = format_operation_result(result)
        if job.kind != "run":
            log = (
                logger.error
                if result.status == "failed"
                else logger.warning
                if result.issues
                else logger.info
            )
            paths = (
                "；输出：" + "、".join(map(str, result.published_paths))
                if result.published_paths
                else ""
            )
            log("%s：%s%s", job.title, message.replace("\n", "；"), paths)
        try:
            if job.session is not None and job.session is not self._sample_session:
                if not any(
                    other.session is job.session for other in self._jobs.values()
                ):
                    job.session.close()
                return
            self.status.setText(message)
            self.details.setText(
                "\n".join(issue.message for issue in result.issues[:8])
            )
            window = job.window
            if window is not None and not window.is_closed:
                # 逐页问题由快照随选页显示，窗口只补充整次任务的错误。
                problem = "\n".join(
                    issue.message for issue in result.issues if issue.path is None
                )
                if not result.issues and result.status == "failed":
                    problem = message
                if job.kind in {"load", "preview"} and result.status == "cancelled":
                    window.set_status(
                        "本次预览已安全取消；正在按新参数准备下一次预览。"
                        if self._preview_requested
                        else "本次预览已安全取消。"
                    )
                elif result.status == "failed":
                    window.set_status("预览失败")
                else:
                    window.set_status("")
                window.set_problem(problem)
            if job.kind == "load":
                if result.status == "succeeded" and job.session is not None:
                    self._submit_preview(
                        job.session, job.options, window, device=job.device
                    )
                else:
                    self._discard_current_session()
            elif job.kind == "preview" and job.session is not None:
                snapshot = job.session.current
                if (
                    result.status in {"succeeded", "partial"}
                    and snapshot is not None
                    and window is not None
                    and not window.is_closed
                ):
                    window.set_snapshot(snapshot)
            elif job.kind == "run":
                self._output_path = (
                    result.published_paths[0] if result.published_paths else None
                )
                if result.status == "cancelled" and self._output_path is not None:
                    count = len(result.path_changes) - result.stats["whitelist_copied"]
                    self.status.setText(f"已取消，已保留 {count} 张图片。")
                self.reports.clear()
                for path in result.report_paths:
                    self.reports.addItem(str(path), str(path))
                self.reports.setEnabled(bool(result.report_paths))
                self.open_output.setEnabled(
                    bool(self._output_path and self._output_path.is_dir())
                )
                self.report.setEnabled(bool(result.report_paths))
            elif job.kind == "export" and result.published_paths:
                self.status.setText(
                    f"已保存 {result.stats.get('exported', 0)}/{result.stats.get('samples', 0)} 页：{result.published_paths[0]}"
                )
        finally:
            if job.snapshot is not None:
                job.snapshot.close()
            self._refresh_models()
            self._update_controls()
            if (
                self._preview_requested
                and self._active_job is None
                and not self._closing
            ):
                self._preview_requested = False
                QTimer.singleShot(0, self._generate)

    def _mark_stale(self, *_args) -> None:
        job = self._jobs.get(self._active_job)
        if job is not None and job.kind == "load":
            self._cancel(prompt=False)
            self._update_controls()

    def _queue_export(self, snapshot, destination, page_ids) -> None:
        held = snapshot.retain()
        publication_paths = self._publication_paths

        def work(control, emit):
            current = replace(
                held, forbidden_roots=(*held.forbidden_roots, *publication_paths)
            )
            return export_preview(
                current, destination, page_ids, control=control, emit=emit
            )

        self._submit(
            work,
            title="保存高清化预览",
            job=_Job("export", snapshot=held),
        )

    def _queue_export_from_window(self, snapshot, page_ids, group: bool) -> None:
        self._queue_export_dialog(snapshot, tuple(page_ids), group=group)

    def _queue_export_dialog(self, snapshot, page_ids, *, group=False) -> None:
        parent = snapshot.forbidden_roots[0].parent
        if not group:
            page = next(item for item in snapshot.pages if item.page_id == page_ids[0])
            default = parent / page.export_name
            destination, _ = QFileDialog.getSaveFileName(
                self, "保存预览 PNG", str(default), "PNG 图片 (*.png)"
            )
            if not destination:
                return
            if Path(destination).suffix.lower() != ".png":
                QMessageBox.warning(
                    self, "文件扩展名无效", "预览图片必须使用 .png 扩展名。"
                )
                return
            target = Path(destination)
        else:
            destination = QFileDialog.getExistingDirectory(
                self,
                f"保存本组：仅导出 {len(page_ids)}/{len(snapshot.pages)} 页",
                str(parent),
            )
            if not destination:
                return
            target = Path(destination)
        self._queue_export(snapshot, target, page_ids)

    def _open_manager(self) -> None:
        if self.manager_opener is None:
            QMessageBox.information(
                self, "模型管理", "模型管理窗口尚未由主窗口初始化。"
            )
        else:
            self.manager_opener()

    def _refresh_models(self) -> None:
        models = self.model_store.catalog()
        statuses = {model_id: self.model_store.status(model_id) for model_id in models}
        for field in ("bw_model", "color_model"):
            control = self.options.controls[field]
            with QSignalBlocker(control):
                for index in range(control.count()):
                    model_id = control.itemData(index)
                    if model_id == "none":
                        continue
                    model, status = models[model_id], statuses[model_id]
                    suffix = (
                        "（未下载）" if status.state not in {"ready", "in_use"} else ""
                    )
                    control.setItemText(index, f"{model.display_name}{suffix}")
                    control.setItemData(
                        index, status.message, Qt.ItemDataRole.ToolTipRole
                    )

    def _update_controls(self) -> None:
        active = self._jobs.get(self._active_job)
        preview_can_queue = (
            active is not None and active.kind == "preview" and not self._closing
        ) or (
            self._active_job in self._cancelling
            and active is not None
            and active.kind == "load"
            and not self._closing
        )
        idle = self._active_job is None and not self._closing
        self.preview_button.setEnabled(
            (idle or preview_can_queue) and bool(self.input.text().strip())
        )
        self.start.setEnabled(
            idle
            and bool(self.input.text().strip())
            and bool(self.output.text().strip())
        )
        self.cancel.setEnabled(
            self._active_job is not None
            and self._active_job not in self._cancelling
            and not self._closing
        )

    def model_changed(self) -> None:
        if self._sample_session is not None:
            for model_id in self.model_store.catalog():
                if self.model_store.status(model_id).state not in {"ready", "in_use"}:
                    self._sample_session.invalidate_model(model_id)
        self._refresh_models()
        self._update_controls()

    def prepare_shutdown(self) -> None:
        self._closing = True
        self._preview_requested = False
        self._update_controls()

    def close_sessions(self) -> None:
        if self._jobs:
            raise RuntimeError("高清放大任务还未结束")
        self.prepare_shutdown()
        for window in tuple(self.preview_windows):
            window.close()
        self._discard_current_session()

    def _open_output(self) -> None:
        if self._output_path is not None and not open_path(self._output_path):
            QMessageBox.warning(
                self, "打开输出失败", f"无法打开文件夹：\n{self._output_path}"
            )

    def _open_report(self) -> None:
        path = self.reports.currentData()
        if path and not open_path(path):
            QMessageBox.warning(self, "打开报告失败", f"无法打开报告：\n{path}")
