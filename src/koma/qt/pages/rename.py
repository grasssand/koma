"""通过任务服务执行原地重命名，并保留部分成功与报告详情。"""

import copy
from pathlib import Path

from PySide6.QtCore import Qt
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
from koma.qt.forms import OptionsForm
from koma.qt.tasks import TaskManager
from koma.qt.widgets import PathInput, open_path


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
        warning = QLabel(
            "此工具直接修改输入文件夹中的文件名，不能一键撤销。请先备份重要文件。\n"
            "每个目录内自然排序、封面 cover 置顶后独立编号；归档沿用其原有编号规则。"
        )
        warning.setWordWrap(True)
        layout.addWidget(warning)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget()
        form_layout = QVBoxLayout(content)
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(8)
        form_layout.addWidget(QLabel("目标文件夹（支持拖入中文或含空格的路径）"))
        self.input = PathInput()
        form_layout.addWidget(self.input)
        self.options = OptionsForm(RenameOptions())
        self.options.controls["prefix"].setPlaceholderText("可留空，例如 000、001…")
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
        self.status = QLabel("就绪")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText(
            "完成后显示成功数量和失败详情；失败项不会被标记为成功。"
        )
        self.details.setMaximumHeight(160)
        layout.addWidget(self.details)
        report_row = QHBoxLayout()
        self.reports = QComboBox()
        self.reports.setEnabled(False)
        report_row.addWidget(self.reports, 1)
        self.open_report = QPushButton("打开报告")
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
            self.task_id = self.tasks.submit(work)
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
        if self.task_id is not None:
            self.tasks.cancel(self.task_id)
            self.cancel.setEnabled(False)
            self.status.setText("取消中，等待当前文件安全结束。")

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
        labels = {
            "succeeded": "重命名完成",
            "partial": "重命名部分完成",
            "failed": "重命名失败",
            "cancelled": "重命名已安全取消",
        }
        renamed = result.stats.get("renamed", len(result.path_changes))
        self.status.setText(
            f"{labels.get(result.status, result.status)}：已成功 {renamed} 项，"
            f"问题 {len(result.issues)} 项。"
        )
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
