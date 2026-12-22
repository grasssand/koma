"""通过任务服务执行原地重命名，并保留部分成功与报告详情。"""

import copy
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from koma.config import GlobalConfig
from koma.core.operation_models import RenameOptions
from koma.core.operations import OperationService
from koma.core.task import OperationResult, TaskEvent
from koma.ui.description import DescriptionLabel
from koma.ui.forms import OptionsForm
from koma.ui.results import format_operation_result
from koma.ui.tasks import TaskManager
from koma.ui.widgets import PathInput, StatusLabel, confirm_cancel, open_path


class RenamePage(QWidget):
    """独立工具保持原地操作，不改变底层目录和归档编号规则。"""

    def __init__(
        self, config: GlobalConfig, tasks: TaskManager, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.tasks = tasks
        self.task_id: str | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)
        title = QLabel("重命名")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        warning = DescriptionLabel(
            "遍历文件夹，对单个文件夹内的图片自然排序（封面 cover 置顶）【原地重命名】。"
            "压缩包仅修改内部图片名，可选择输出归档格式；旧包从原位置进入回收站。"
        )
        layout.addWidget(warning)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget()
        form_layout = QVBoxLayout(content)
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(8)
        self.input = PathInput()
        self.input.setPlaceholderText("拖入或选择需要原地重命名的文件夹")
        form_layout.addWidget(self.input)
        self.options = OptionsForm(
            RenameOptions(include_archives=config.scanner.enable_archive_scan)
        )
        self.options.controls["prefix"].setPlaceholderText(
            "可留空，例如 comic_、vol01_"
        )
        form_layout.addWidget(self.options)
        form_layout.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        actions = QHBoxLayout()
        self.start = QPushButton("开始原地重命名")
        self.start.setMinimumHeight(32)
        self.start.clicked.connect(self.run)
        actions.addWidget(self.start, 1)
        self.cancel = QPushButton("安全取消")
        self.cancel.setMinimumHeight(32)
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self._cancel)
        actions.addWidget(self.cancel)
        layout.addLayout(actions)
        self.status = StatusLabel("就绪")
        layout.addWidget(self.status)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText(
            "完成后显示成功数量和失败详情；失败项不会被标记为成功。"
        )
        self.details.setMaximumHeight(88)
        layout.addWidget(self.details)
        report_row = QHBoxLayout()
        self.reports = QComboBox()
        self.reports.setEnabled(False)
        report_row.addWidget(self.reports, 1)
        self.open_report = QPushButton("打开 CSV 报告")
        self.open_report.setEnabled(False)
        self.open_report.clicked.connect(self._open_report)
        report_row.addWidget(self.open_report)
        layout.addLayout(report_row)
        tasks.event.connect(self._event)
        tasks.finished.connect(self._finished)

    def run(self) -> None:
        if self.task_id is not None:
            return
        try:
            options = self.options.value()
            if not self.input.text().strip():
                raise ValueError("请选择现存目标文件夹")
            root = Path(self.input.text()).expanduser().resolve(strict=True)
            if not root.is_dir():
                raise ValueError("目标必须是文件夹")
            config = copy.deepcopy(self.config)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "参数错误", str(error))
            return
        answer = QMessageBox.question(
            self,
            "确认原地重命名",
            f"将直接修改以下文件夹中的文件名：\n{root}\n\n请确认已备份重要文件。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        def work(control, emit):
            return OperationService(config, control, emit).rename(root, options)

        try:
            self.task_id = self.tasks.submit(work, title="重命名", show_in_tasks=True)
        except Exception as error:
            QMessageBox.warning(self, "无法提交任务", str(error))
            return
        self.input.setEnabled(False)
        self.options.setEnabled(False)
        self.start.setEnabled(False)
        self.cancel.setEnabled(True)
        self.reports.clear()
        self.reports.setEnabled(False)
        self.open_report.setEnabled(False)
        self.details.clear()
        self.status.setText("已排队；取消时将等待当前改名安全提交或回滚。")

    def _cancel(self) -> None:
        task_id = self.task_id
        if task_id is None or not confirm_cancel(self, "重命名"):
            return
        if self.task_id == task_id:
            self.cancel.setEnabled(False)
            self.status.setText("取消中，等待当前文件安全结束。")
            self.tasks.cancel(task_id)

    def _event(self, event: TaskEvent) -> None:
        if event.task_id == self.task_id:
            self.status.setText(event.message)

    def _finished(self, task_id: str, result: OperationResult) -> None:
        if task_id != self.task_id:
            return
        self.task_id = None
        self.input.setEnabled(True)
        self.options.setEnabled(True)
        self.start.setEnabled(True)
        self.cancel.setEnabled(False)
        self.status.setText(format_operation_result(result))
        self.details.setPlainText(
            "\n".join(
                f"{issue.path}: {issue.message}" if issue.path else issue.message
                for issue in result.issues
            )
        )
        for path in result.report_paths:
            self.reports.addItem(str(path), str(path))
        self.reports.setEnabled(bool(result.report_paths))
        self.open_report.setEnabled(bool(result.report_paths))

    def _open_report(self) -> None:
        path = self.reports.currentData()
        if path and not open_path(path):
            QMessageBox.warning(self, "打开报告失败", f"无法打开报告：\n{path}")
