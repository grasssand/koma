"""通过串行任务服务转换图片；参数与配置在提交前脱离控件。"""

import copy
import shlex
from contextlib import suppress
from dataclasses import replace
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
from koma.core.command_generator import CommandGenerator
from koma.core.file_safety import available_directory, output_directory
from koma.core.operation_models import ConvertOptions
from koma.core.operations import OperationService
from koma.core.task import OperationResult, TaskEvent
from koma.ui.description import DescriptionLabel
from koma.ui.forms import OptionsForm
from koma.ui.results import format_operation_result
from koma.ui.tasks import TaskManager
from koma.ui.widgets import PathInput, StatusLabel, confirm_cancel, open_path


class ConvertPage(QWidget):
    """保留独立转换工具的格式、白名单与高级 FFmpeg 参数。"""

    def __init__(
        self, config: GlobalConfig, tasks: TaskManager, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.tasks = tasks
        self.task_id: str | None = None
        self._suggested_output = ""
        self._output_path: Path | None = None
        self._output_base: Path | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)
        title = QLabel("格式转换")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        description = DescriptionLabel(
            "将文件夹内图片批量转换格式，并保持原有目录结构，不改动源文件。\n"
            "webp 兼容性最好；avif 压缩率更高，svt 转换更快，aom 质量稍好；jxl 优选无损，支持无损转回原格式。"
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
        self.input.changed.connect(self._suggest_output)
        self.options = OptionsForm(
            ConvertOptions(
                format=config.converter.format,
                quality=config.converter.quality,
                lossless=config.converter.lossless,
                include_archives=config.scanner.enable_archive_scan,
                webp_compression_level=config.converter.webp_compression_level,
                webp_preset=config.converter.webp_preset,
            )
        )
        form_layout.addWidget(self.options)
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
        self.status = StatusLabel("就绪；转换需要 FFmpeg，未安装时不会开始任务。")
        layout.addWidget(self.status)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText(
            "部分失败时显示前 10 项问题；完整事件可在底部日志中查看。"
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
        suggestion = output_directory("转换", source).as_posix()
        if not self.output.text() or self.output.text() == self._suggested_output:
            self.output.setText(suggestion)
        self._suggested_output = suggestion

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
            automatic_output = self.output.text() == self._suggested_output
            target = Path(self.output.text()).expanduser().absolute()
            if automatic_output:
                target = output_directory("转换", Path(self.input.text()), unique=False)
            elif self._output_base is not None and target == self._output_path:
                target = self._output_base
            if not source.is_dir():
                raise ValueError("输入必须是现存文件夹")
            resolved_target = target.resolve(strict=False)
            if resolved_target == source or resolved_target.is_relative_to(source):
                raise ValueError("输出目录不能与输入目录相同或位于输入目录内")
            # 使用与真正转换完全相同的 PATH / 随包资源查找，不另造依赖判断。
            CommandGenerator(
                options.format,
                options.quality,
                options.lossless,
                options.custom_params,
                options.custom_ext,
                webp_compression_level=options.webp_compression_level,
                webp_preset=options.webp_preset,
            )
            config = copy.deepcopy(self.config)
            output_base = target
            target = available_directory(output_base, create=True)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "无法开始转换", str(error))
            return

        def work(control, emit):
            return OperationService(config, control, emit).convert(
                source, target, options
            )

        try:
            self.task_id = self.tasks.submit(work, title="格式转换", show_in_tasks=True)
        except Exception as error:
            # 只回收刚独占创建的空目录，绝不删除失败后已写入的内容。
            with suppress(OSError):
                target.rmdir()
            QMessageBox.warning(self, "无法提交任务", str(error))
            return
        output_text = target.as_posix()
        self.output.setText(output_text)
        if automatic_output:
            self._suggested_output = output_text
        self._output_base = output_base
        self._output_path = target
        self.input.setEnabled(False)
        self.output.setEnabled(False)
        self.options.setEnabled(False)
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
        task_id = self.task_id
        if task_id is None or not confirm_cancel(self, "格式转换"):
            return
        if self.task_id == task_id:
            self.cancel.setEnabled(False)
            self.status.setText("取消中，等待当前文件安全结束；不会强行终止 FFmpeg。")
            self.tasks.cancel(task_id)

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
        self.start.setEnabled(True)
        self.cancel.setEnabled(False)
        self.status.setText(format_operation_result(result))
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
