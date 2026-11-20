"""通过串行任务服务转换图片；参数与配置在提交前脱离控件。"""

import copy
import shlex
from dataclasses import asdict, replace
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
from koma.core.command_generator import CommandGenerator
from koma.core.operation_models import ConvertOptions
from koma.core.operations import OperationService
from koma.core.task import OperationResult, TaskEvent
from koma.qt.forms import OptionsForm
from koma.qt.tasks import TaskManager
from koma.qt.widgets import PathInput, open_path


class ConvertPage(QWidget):
    """保留独立转换工具的格式、广告过滤与高级 FFmpeg 参数。"""

    def __init__(
        self, config: GlobalConfig, tasks: TaskManager, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.tasks = tasks
        self.task_id: str | None = None
        self._suggested_output = ""
        self._output_path: Path | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)
        title = QLabel("格式转换")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        description = QLabel(
            "将文件夹内图片转换为 AVIF (SVT/AOM)、WebP 或 JPEG XL，保持目录结构。\n"
            "归档不在此处解压；转换结果和 CSV 报告写入输出文件夹，源文件不改动。"
        )
        description.setWordWrap(True)
        layout.addWidget(description)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget()
        form_layout = QVBoxLayout(content)
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(8)
        form_layout.addWidget(QLabel("输入文件夹（可拖入路径）"))
        self.input = PathInput()
        form_layout.addWidget(self.input)
        form_layout.addWidget(QLabel("输出文件夹（可拖入路径，不得位于输入文件夹内）"))
        self.output = PathInput()
        form_layout.addWidget(self.output)
        self.input.changed.connect(self._suggest_output)
        self.options = OptionsForm(
            ConvertOptions(
                **asdict(config.converter),
                custom_ad_dir=str(config.custom_ad_dir),
            )
        )
        form_layout.addWidget(self.options)
        self.open_library = QPushButton("打开自定义广告图库")
        self.open_library.clicked.connect(self._open_library)
        form_layout.addWidget(self.open_library)
        form_layout.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        actions = QHBoxLayout()
        self.start = QPushButton("开始转换")
        self.start.setMinimumHeight(32)
        self.start.clicked.connect(self.run)
        actions.addWidget(self.start, 1)
        self.cancel = QPushButton("安全取消")
        self.cancel.setMinimumHeight(32)
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self._cancel)
        actions.addWidget(self.cancel)
        layout.addLayout(actions)
        self.status = QLabel("就绪；转换需要 FFmpeg，未安装时不会开始任务。")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText(
            "部分失败时显示前 10 项问题；完整事件可在底部日志中查看。"
        )
        self.details.setMaximumHeight(160)
        layout.addWidget(self.details)
        report_row = QHBoxLayout()
        self.reports = QComboBox()
        self.reports.setEnabled(False)
        report_row.addWidget(self.reports, 1)
        self.open_report = QPushButton("打开 CSV 报告")
        self.open_report.setEnabled(False)
        self.open_report.clicked.connect(self._open_report)
        report_row.addWidget(self.open_report)
        self.open_output = QPushButton("打开输出文件夹")
        self.open_output.setEnabled(False)
        self.open_output.clicked.connect(self._open_output)
        report_row.addWidget(self.open_output)
        layout.addLayout(report_row)
        tasks.event.connect(self._event)
        tasks.finished.connect(self._finished)

    def _suggest_output(self, value: str) -> None:
        if not value.strip():
            return
        source = Path(value).expanduser().absolute()
        suggestion = str(source.parent / f"(转换) {source.name or '结果'}")
        if not self.output.text() or self.output.text() == self._suggested_output:
            self.output.setText(suggestion)
        self._suggested_output = suggestion

    def _open_library(self) -> None:
        value = self.options.controls["custom_ad_dir"].text()
        try:
            if not value.strip():
                raise ValueError("请先选择自定义广告图库文件夹")
            path = Path(value).expanduser().resolve(strict=False)
            # 用户主动打开图库时可创建目录，参数校验和扫描不会代建图库。
            path.mkdir(parents=True, exist_ok=True)
            if not open_path(path):
                raise OSError(f"无法打开文件夹：{path}")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "打开图库失败", str(error))

    def run(self) -> None:
        if self.task_id is not None:
            return
        try:
            options = self.options.value()
            if options.custom_ext:
                options = replace(
                    options, custom_ext="." + options.custom_ext.removeprefix(".")
                )
            if options.custom_params and not options.custom_ext:
                raise ValueError(
                    "使用高级 FFmpeg 参数时必须填写自定义扩展名，否则参数不会生效"
                )
            if options.custom_params:
                shlex.split(options.custom_params)
            if not self.input.text().strip() or not self.output.text().strip():
                raise ValueError("请选择输入和输出文件夹")
            source = Path(self.input.text()).expanduser().resolve(strict=True)
            target = Path(self.output.text()).expanduser().resolve(strict=False)
            if not source.is_dir():
                raise ValueError("输入必须是现存文件夹")
            if target == source or target.is_relative_to(source):
                raise ValueError("输出目录不能与输入目录相同或位于输入目录内")
            if target.exists() and not target.is_dir():
                raise ValueError("输出路径不是文件夹")
            # 使用与真正转换完全相同的 PATH / 随包资源查找，不另造依赖判断。
            CommandGenerator(
                options.format,
                options.quality,
                options.lossless,
                options.custom_params,
                options.custom_ext,
            )
            config = copy.deepcopy(self.config)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "无法开始转换", str(error))
            return

        def work(control, emit):
            return OperationService(config, control, emit).convert(
                source, target, options
            )

        try:
            self.task_id = self.tasks.submit(work)
        except Exception as error:
            QMessageBox.warning(self, "无法提交任务", str(error))
            return
        self._output_path = target
        self.input.setEnabled(False)
        self.output.setEnabled(False)
        self.options.setEnabled(False)
        self.open_library.setEnabled(False)
        self.start.setEnabled(False)
        self.cancel.setEnabled(True)
        self.reports.clear()
        self.reports.setEnabled(False)
        self.open_report.setEnabled(False)
        self.open_output.setEnabled(False)
        self.details.clear()
        self.status.setText(
            "已排队；可在底部任务区查看进度。取消将等待正在转换的文件安全结束。"
        )

    def _cancel(self) -> None:
        if self.task_id is not None:
            self.tasks.cancel(self.task_id)
            self.cancel.setEnabled(False)
            self.status.setText("取消中，等待当前文件安全结束；不会强行终止 FFmpeg。")

    def _event(self, event: TaskEvent) -> None:
        if event.task_id == self.task_id:
            self.status.setText(event.message)

    def _finished(self, task_id: str, result: OperationResult) -> None:
        if task_id != self.task_id:
            return
        self.task_id = None
        self.input.setEnabled(True)
        self.output.setEnabled(True)
        self.options.setEnabled(True)
        self.open_library.setEnabled(True)
        self.start.setEnabled(True)
        self.cancel.setEnabled(False)
        labels = {
            "succeeded": "转换完成",
            "partial": "转换部分完成",
            "failed": "转换失败",
            "cancelled": "转换已安全取消",
        }
        completed = result.stats.get("converted", len(result.path_changes))
        self.status.setText(
            f"{labels.get(result.status, result.status)}：成功输出 {completed} 项，"
            f"问题 {len(result.issues)} 项。"
        )
        details = [
            f"{issue.path}: {issue.message}" if issue.path else issue.message
            for issue in result.issues[:10]
        ]
        if len(result.issues) > 10:
            details.append(f"另有 {len(result.issues) - 10} 项问题未显示。")
        if self._output_path is not None:
            details.append(f"输出目录：{self._output_path}")
            self.open_output.setEnabled(self._output_path.is_dir())
        self.details.setPlainText("\n".join(details))
        for path in result.report_paths:
            self.reports.addItem(str(path), str(path))
        self.reports.setEnabled(bool(result.report_paths))
        self.open_report.setEnabled(bool(result.report_paths))

    def _open_report(self) -> None:
        path = self.reports.currentData()
        if path and not open_path(path):
            QMessageBox.warning(self, "打开报告失败", f"无法打开报告：\n{path}")

    def _open_output(self) -> None:
        if self._output_path is not None and not open_path(self._output_path):
            QMessageBox.warning(
                self, "打开输出失败", f"无法打开文件夹：\n{self._output_path}"
            )
