"""扫描分析持有独占临时会话，审核前不删除或发布。"""

import copy
import tempfile
import uuid
from pathlib import Path

from PySide6.QtWidgets import QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from koma.core.operation_models import CleanOptions
from koma.core.operations import OperationService
from koma.core.task import OperationResult, ReviewDecision, ReviewRequest
from koma.qt.forms import OptionsForm
from koma.qt.widgets import PathInput, open_path


class ScanPage(QWidget):
    def __init__(self, config, tasks, parent=None):
        super().__init__(parent)
        self.config = config
        self.tasks = tasks
        self.task_id = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        title = QLabel("扫描清理")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        layout.addWidget(
            QLabel(
                "先分析候选，确认后普通文件进入回收站。归档只处理独立副本并另行输出，原包不变。"
            )
        )
        self.input = PathInput()
        layout.addWidget(QLabel("输入文件夹（可拖入路径）"))
        layout.addWidget(self.input)
        self.options = OptionsForm(
            CleanOptions(
                config.scanner.enable_ad_scan,
                config.scanner.enable_custom_ad_scan,
                str(config.custom_ad_dir),
                config.scanner.enable_archive_scan,
            )
        )
        layout.addWidget(self.options)
        self.open_library = QPushButton("打开自定义广告图库")
        self.open_library.clicked.connect(self._open_library)
        layout.addWidget(self.open_library)
        layout.addWidget(QLabel("清理归档输出文件夹"))
        self.output = PathInput()
        layout.addWidget(self.output)
        self.input.changed.connect(self._suggest_output)
        self.start = QPushButton("分析并预览候选")
        self.start.clicked.connect(self.run)
        layout.addWidget(self.start)
        self.status = QLabel("就绪")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch()
        tasks.finished.connect(self._finished)
        tasks.event.connect(self._event)

    def _suggest_output(self, value):
        if value and not self.output.text():
            source = Path(value).absolute()
            self.output.setText(str(source.parent / f"{source.name}_output"))

    def _open_library(self):
        value = self.options.controls["custom_ad_dir"].text()
        try:
            if not value.strip():
                raise ValueError("请先填写自定义广告图库路径")
            path = Path(value).expanduser().absolute()
            path.mkdir(parents=True, exist_ok=True)
            if not open_path(path):
                raise OSError(f"无法打开文件夹: {path}")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "打开图库失败", str(error))

    def run(self):
        try:
            options = self.options.value()
            root = Path(self.input.text()).resolve(strict=True)
            if not self.input.text() or not root.is_dir():
                raise ValueError("请选择现存输入文件夹")
            output = Path(self.output.text()).absolute() if self.output.text() else None
            if options.enable_archive_scan and output is None:
                raise ValueError("包含归档时必须选择输出文件夹")
            config = copy.deepcopy(self.config)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "参数错误", str(error))
            return

        def work(control, emit):
            service = OperationService(config, control, emit)
            with tempfile.TemporaryDirectory(prefix="koma-review-") as folder:
                plan = service.analyze_clean(
                    root, options, Path(folder), archive_output=output
                )
                if not plan.candidates:
                    return OperationResult("succeeded", stats={"candidates": 0})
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
                            f"发现 {len(plan.candidates)} 项广告/杂项。未选项全部保留；归档原包不变。",
                        )
                    )
                control.checkpoint()
                return service.apply_clean(plan, decision)

        try:
            self.task_id = self.tasks.submit(work)
        except RuntimeError as error:
            QMessageBox.warning(self, "无法提交任务", str(error))
            return
        for widget in (
            self.start,
            self.input,
            self.options,
            self.output,
            self.open_library,
        ):
            widget.setEnabled(False)
        self.status.setText("已排队；可在底部任务区查看进度、审核或安全取消。")

    def _event(self, event):
        if event.task_id == self.task_id:
            self.status.setText(event.message)

    def _finished(self, task_id, result):
        if task_id == self.task_id:
            for widget in (
                self.start,
                self.input,
                self.options,
                self.output,
                self.open_library,
            ):
                widget.setEnabled(True)
            details = "\n".join(issue.message for issue in result.issues[:10])
            self.status.setText(f"{result.status} · {result.stats}\n{details}")
