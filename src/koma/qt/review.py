"""可重复访问的审核窗口；关闭普通结果只隐藏订阅视图。"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListView,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
)

from koma.core.task import ReviewDecision, ReviewRequest
from koma.qt.preview import PreviewWindow
from koma.qt.widgets import CandidateListView, CandidateModel, reveal_path


class ReviewDialog(QDialog):
    def __init__(self, manager, task_id: str, request: ReviewRequest, parent=None):
        super().__init__(parent)
        self.setWindowTitle("审核候选 — 未确认前不删除")
        self.resize(1000, 640)
        self.manager = manager
        self.task_id = task_id
        self.request = request
        self._answered = False
        self.model = CandidateModel(request.candidates, self)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(request.message))
        row = QHBoxLayout()
        for label, callback in (
            ("全选", lambda: self.model.set_all(True)),
            ("清空", lambda: self.model.set_all(False)),
            ("列表 / 缩略图", self._toggle),
            ("预览", self._preview),
            ("定位", self._reveal),
        ):
            button = QPushButton(label)
            button.clicked.connect(callback)
            row.addWidget(button)
        layout.addLayout(row)
        self.views = QStackedWidget()
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(2, 450)
        self.list = CandidateListView()
        self.list.setModel(self.model)
        self.list.setModelColumn(2)
        self.list.setViewMode(QListView.ViewMode.IconMode)
        self.list.setResizeMode(QListView.ResizeMode.Adjust)
        self.list.setSelectionModel(self.table.selectionModel())
        self.views.addWidget(self.table)
        self.views.addWidget(self.list)
        layout.addWidget(self.views)
        self.table.doubleClicked.connect(self._preview)
        self.list.doubleClicked.connect(self._preview)
        buttons = QHBoxLayout()
        for label, action in (
            ("应用选中项", "apply"),
            ("全部保留并继续", "skip"),
            ("取消任务", "cancel"),
        ):
            button = QPushButton(label)
            button.clicked.connect(
                lambda checked=False, action=action: self._answer(action)
            )
            buttons.addWidget(button)
        layout.addLayout(buttons)

    def _toggle(self):
        self.views.setCurrentIndex(1 - self.views.currentIndex())

    def _index(self):
        return self.table.selectionModel().currentIndex().row()

    def _preview(self, *_):
        index = self._index()
        if index < 0:
            return
        dialog = PreviewWindow(
            [candidate.path for candidate in self.request.candidates], index, self
        )
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def _reveal(self):
        index = self._index()
        if index >= 0:
            reveal_path(self.request.candidates[index].path)

    def _answer(self, action):
        selected = self.model.checked_ids() if action == "apply" else ()
        if (
            action == "apply"
            and selected
            and self.request.kind != "workflow"
            and QMessageBox.question(
                self,
                "确认删除",
                f"确认处理 {len(selected)} 个候选？普通源文件将移入回收站；归档仅另行输出，原包不变。",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            self.manager.answer_review(
                self.task_id, self.request.id, ReviewDecision(action, selected)
            )
        except (ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "审核失败", str(error))
            return
        self._answered = True
        self.close()

    def closeEvent(self, event):
        if not self._answered and self.request.kind == "workflow":
            self.manager.cancel(self.task_id)
        event.accept()
