"""归档查重：同一候选/删除规划服务支持手动与最新项策略。"""

import copy
import uuid

from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from koma.core.operation_models import DedupeOptions
from koma.core.operations import OperationService
from koma.core.selection import select_newest
from koma.core.task import ReviewDecision, ReviewRequest, TaskEvent
from koma.qt.forms import OptionsForm
from koma.qt.widgets import PathList


class DedupePage(QWidget):
    def __init__(self, config, tasks, parent=None):
        super().__init__(parent)
        self.config = config
        self.tasks = tasks
        self.task_id = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        title = QLabel("归档查重")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        note = QLabel(
            "拖入多个文件夹，按文件名或封面分组。此工具删除原始文件夹/归档到回收站；工作流才只删除副本。"
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.inputs = PathList()
        layout.addWidget(self.inputs, 1)
        row = QHBoxLayout()
        for text, callback in (
            ("添加目录", self._add),
            ("移除选中", self._remove),
            ("清空", self.inputs.clear),
        ):
            button = QPushButton(text)
            button.clicked.connect(callback)
            row.addWidget(button)
        self.input_actions = row
        layout.addLayout(row)
        self.options = OptionsForm(DedupeOptions())
        layout.addWidget(self.options)
        self.start = QPushButton("开始查重")
        self.start.clicked.connect(self.run)
        self.cancel = QPushButton("安全取消")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(
            lambda: self.tasks.cancel(self.task_id) if self.task_id else None
        )
        row = QHBoxLayout()
        row.addWidget(self.start, 1)
        row.addWidget(self.cancel)
        layout.addLayout(row)
        self.status = QLabel("就绪")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        tasks.event.connect(self._event)
        tasks.finished.connect(self._finished)

    def _add(self):
        path = QFileDialog.getExistingDirectory(self, "添加查重目录")
        if path:
            self.inputs.add_paths([path])

    def _remove(self):
        for item in self.inputs.selectedItems():
            self.inputs.takeItem(self.inputs.row(item))

    def _enabled(self, enabled):
        self.inputs.setEnabled(enabled)
        self.options.setEnabled(enabled)
        self.start.setEnabled(enabled)
        self.cancel.setEnabled(not enabled)
        for index in range(self.input_actions.count()):
            self.input_actions.itemAt(index).widget().setEnabled(enabled)

    def run(self):
        try:
            options = self.options.value()
            roots = self.inputs.paths()
            if not roots or any(not path.is_dir() for path in roots):
                raise ValueError("请添加现存文件夹")
            roots = [path.resolve(strict=True) for path in roots]
            config = copy.deepcopy(self.config)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "参数错误", str(error))
            return
        if (
            options.policy == "keep_newest"
            and QMessageBox.question(
                self,
                "确认自动查重删除",
                "每组仅保留修改时间最新项，其余原始文件夹/归档将移入回收站。跨组保留项仍受保护。确认执行？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            != QMessageBox.StandardButton.Yes
        ):
            return

        def work(control, emit):
            service = OperationService(config, control, emit)
            plan = service.analyze_duplicates(roots, options)
            sizes = {}
            for candidate in plan.candidates:
                control.checkpoint()
                if candidate.path.is_dir():
                    total = 0

                    def fail(error):
                        raise error

                    for folder, _, files in candidate.path.walk(on_error=fail):
                        control.checkpoint()
                        for name in files:
                            control.checkpoint()
                            total += (folder / name).stat().st_size
                    sizes[candidate.id] = total
                else:
                    sizes[candidate.id] = candidate.path.stat().st_size
            emit(
                TaskEvent(
                    control.task_id,
                    None,
                    "progress",
                    f"发现 {len(plan.groups)} 组、{len(plan.candidates)} 个候选",
                    payload={"candidate_sizes": sizes},
                )
            )
            if options.policy == "keep_newest":
                decision = ReviewDecision("apply", tuple(select_newest(plan)))
            elif plan.candidates:
                decision = control.request_review(
                    ReviewRequest(
                        uuid.uuid4().hex,
                        None,
                        "dedupe",
                        plan.candidates,
                        plan.groups,
                        "审核重复项：勾选待删除项；未选项保留。双击打开，中键定位。",
                    )
                )
            else:
                decision = ReviewDecision("skip")
            control.checkpoint()
            return service.apply_duplicates(plan, decision)

        try:
            self.task_id = self.tasks.submit(work)
        except RuntimeError as error:
            QMessageBox.warning(self, "无法提交任务", str(error))
            return
        self._enabled(False)
        self.status.setText("已排队，大小统计及封面分析在后台执行。")

    def _event(self, event):
        if event.task_id == self.task_id:
            self.status.setText(event.message)

    def _finished(self, task_id, result):
        if task_id != self.task_id:
            return
        self.task_id = None
        self._enabled(True)
        self.status.setText(
            f"{result.status} · {result.stats}\n"
            + "\n".join(issue.message for issue in result.issues[:10])
        )
