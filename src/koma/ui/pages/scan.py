"""扫描分析持有独占临时会话，审核前不删除或发布。"""

import copy
import tempfile
import uuid
from pathlib import Path

from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from koma.core.operation_models import CleanOptions
from koma.core.operations import OperationService
from koma.core.task import OperationResult, ReviewDecision, ReviewRequest
from koma.ui.description import DescriptionLabel
from koma.ui.forms import OptionsForm
from koma.ui.results import format_operation_result
from koma.ui.widgets import PathInput, StatusLabel, confirm_cancel, open_path
from koma.utils import logger


class ScanPage(QWidget):
    def __init__(self, config, tasks, parent=None):
        super().__init__(parent)
        self.config = config
        self.tasks = tasks
        self.task_id = None
        self._busy = False
        self._cancelling = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)
        title = QLabel("扫描清理")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        description = DescriptionLabel(
            "遍历文件夹，扫描广告图片及垃圾文件；先审核候选，再执行回收站删除。"
            "归档仅在审核确认后原地替换。"
        )
        layout.addWidget(description)
        self.input = PathInput()
        self.input.setPlaceholderText("拖入或选择需要扫描清理的文件夹")
        layout.addWidget(self.input)
        self.open_library = QPushButton("打开图库")
        self.open_library.clicked.connect(self._open_library)
        self.options = OptionsForm(
            CleanOptions(
                config.scanner.enable_ad_scan,
                config.scanner.enable_custom_ad_scan,
                str(config.custom_ad_dir),
                config.scanner.enable_archive_scan,
            ),
            inline_after={"enable_custom_ad_scan": self.open_library},
        )
        self.options.set_field_visible("custom_ad_dir", False)
        layout.addWidget(self.options)
        self.start = QPushButton("分析并预览候选")
        self.start.setMinimumHeight(32)
        self.start.clicked.connect(self.run)
        actions = QHBoxLayout()
        actions.addWidget(self.start, 1)
        self.cancel = QPushButton("安全取消")
        self.cancel.setMinimumHeight(32)
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self._cancel)
        actions.addWidget(self.cancel)
        layout.addLayout(actions)
        self.status = StatusLabel("就绪")
        layout.addWidget(self.status)
        layout.addStretch()
        tasks.finished.connect(self._finished)
        tasks.event.connect(self._event)

    def _open_library(self):
        path = Path(self.config.custom_ad_dir).expanduser().absolute()
        try:
            path.mkdir(parents=True, exist_ok=True)
            if not open_path(path):
                raise OSError(f"无法打开文件夹: {path}")
        except OSError as error:
            QMessageBox.warning(self, "打开图库失败", str(error))

    def _set_busy(self, busy):
        self._busy = busy
        for widget in (self.start, self.input, self.options, self.open_library):
            widget.setEnabled(not busy)
        self.cancel.setEnabled(busy and not self._cancelling)

    def run(self):
        if self.task_id is not None:
            return
        try:
            options = self.options.value()
            if options.enable_custom_ad_scan and not self.config.custom_ad_dir.is_dir():
                raise ValueError(f"自定义广告图库不存在：{self.config.custom_ad_dir}")
            root = Path(self.input.text()).resolve(strict=True)
            if not self.input.text() or not root.is_dir():
                raise ValueError("请选择现存输入文件夹")
            config = copy.deepcopy(self.config)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "参数错误", str(error))
            return

        def work(control, emit):
            service = OperationService(config, control, emit)
            with tempfile.TemporaryDirectory(prefix="koma-review-") as folder:
                plan = service.analyze_clean(root, options, Path(folder))
                if not plan.candidates:
                    result = OperationResult("succeeded", stats={"candidates": 0})
                    if options.cleanup_policy == "auto":
                        logger.info("自动清理结果：%s", format_operation_result(result))
                    return result
                if options.cleanup_policy == "auto":
                    decision = ReviewDecision(
                        "apply", tuple(candidate.id for candidate in plan.candidates)
                    )
                else:
                    decision = control.request_review(
                        ReviewRequest(
                            uuid.uuid4().hex,
                            None,
                            "cleanup",
                            plan.candidates,
                            {},
                            f"发现 {len(plan.candidates)} 项广告/杂项。",
                        )
                    )
                control.checkpoint()
                result = service.apply_clean(plan, decision)
                if options.cleanup_policy == "auto":
                    logger.info(
                        "自动清理结果：%s",
                        format_operation_result(result).replace("\n", "；"),
                    )
                return result

        try:
            self.task_id = self.tasks.submit(work, title="扫描清理", show_in_tasks=True)
        except RuntimeError as error:
            QMessageBox.warning(self, "无法提交任务", str(error))
            return
        self._cancelling = False
        self._set_busy(True)
        self.status.setText("已排队；候选将在审核窗口中确认，可在本页安全取消。")

    def _cancel(self):
        task_id = self.task_id
        if task_id is None or self._cancelling:
            return
        if not confirm_cancel(self, "扫描清理") or self.task_id != task_id:
            return
        self._cancelling = True
        self.cancel.setEnabled(False)
        self.status.setText("取消中，等待当前文件处理或归档事务安全结束。")
        self.tasks.cancel(task_id)

    def _event(self, event):
        if event.task_id != self.task_id:
            return
        if event.kind == "state" and event.payload == "cancelling":
            self._cancelling = True
            self.cancel.setEnabled(False)
        if self._cancelling:
            self.status.setText("取消中，等待当前文件处理或归档事务安全结束。")
        else:
            self.status.setText(event.message)

    def _finished(self, task_id, result):
        if task_id == self.task_id:
            self.task_id = None
            self._cancelling = False
            self._set_busy(False)
            self.status.setText(format_operation_result(result))
