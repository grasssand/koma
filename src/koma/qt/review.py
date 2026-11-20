"""可重复访问的审核窗口；关闭普通结果只隐藏订阅视图。"""

import datetime

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon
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
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from koma.core.selection import DuplicatePlan, select_newest
from koma.core.task import ReviewDecision, ReviewRequest
from koma.qt.preview import PreviewWindow
from koma.qt.widgets import CandidateListView, CandidateModel, open_path, reveal_path


class _CandidateTreeItem(QTreeWidgetItem):
    def __init__(self, values, candidate_id, model):
        self.candidate_id = candidate_id
        self.model = model
        super().__init__(values)

    def data(self, column, role):
        if column == 0 and role == Qt.ItemDataRole.DecorationRole:
            row = self.model._rows_by_id.get(self.candidate_id)
            if row is not None:
                image = self.model.data(self.model.index(row, 2), role)
                return QIcon(image) if image is not None else None
        return super().data(column, role)


class ReviewDialog(QDialog):
    def __init__(
        self, manager, task_id: str, request: ReviewRequest, parent=None, *, sizes=None
    ):
        super().__init__(parent)
        self.setWindowTitle("审核候选 — 未确认前不删除")
        self.resize(1000, 640)
        self.manager = manager
        self.task_id = task_id
        self.request = request
        self._answered = False
        self._removed: set[str] = set()
        self._sizes = sizes or {}
        self._tree_rows = {}
        self.model = CandidateModel(request.candidates, self)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(request.message))
        self.result_label = QLabel()
        self.result_label.setWordWrap(True)
        layout.addWidget(self.result_label)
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
        if request.groups:
            for label, callback in (
                ("选择旧项", self._select_old),
                ("反选", self._invert),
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
        self.tree = None
        if request.groups:
            self.tree = QTreeWidget()
            self.tree.setHeaderLabels(["作品 / 组", "源修改时间", "大小", "路径"])
            self.tree.setIconSize(QSize(128, 128))
            self.tree.setColumnWidth(0, 300)
            by_id = {candidate.id: candidate for candidate in request.candidates}
            for group_id, ids in request.groups.items():
                group = QTreeWidgetItem([group_id])
                self.tree.addTopLevelItem(group)
                for value in ids:
                    candidate = by_id[value]
                    stamp = datetime.datetime.fromtimestamp(
                        candidate.mtime_ns / 1e9
                    ).strftime("%Y-%m-%d %H:%M:%S")
                    size = self._sizes.get(value)
                    item = _CandidateTreeItem(
                        [
                            candidate.path.name,
                            stamp,
                            f"{size:,} B" if size is not None else "未统计",
                            str(candidate.path),
                        ],
                        value,
                        self.model,
                    )
                    item.setData(0, Qt.ItemDataRole.UserRole, value)
                    item.setCheckState(0, Qt.CheckState.Unchecked)
                    group.addChild(item)
                    self._tree_rows.setdefault(value, []).append(item)
            self.tree.expandAll()
            self.tree.itemChanged.connect(self._tree_checked)
            self.tree.itemSelectionChanged.connect(self._tree_selected)
            self.tree.itemDoubleClicked.connect(self._open)
            self.tree.viewport().installEventFilter(self)
            self.model.dataChanged.connect(self._sync_tree)
            self.views.addWidget(self.tree)
            self.views.setCurrentWidget(self.tree)
        layout.addWidget(self.views)
        self.table.doubleClicked.connect(self._preview)
        self.list.doubleClicked.connect(self._preview)
        buttons = QHBoxLayout()
        self._answer_buttons = []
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
            self._answer_buttons.append(button)
        layout.addLayout(buttons)

    def _toggle(self):
        self.views.setCurrentIndex((self.views.currentIndex() + 1) % self.views.count())

    def _index(self):
        index = self.table.selectionModel().currentIndex().row()
        if index < 0 or index >= len(self.model._candidates):
            return -1
        value = self.model._candidates[index].id
        return next(
            row
            for row, candidate in enumerate(self.request.candidates)
            if candidate.id == value
        )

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

    def _select_old(self):
        ids = {candidate.id for candidate in self.model._candidates}
        groups = {
            group: tuple(value for value in values if value in ids)
            for group, values in self.request.groups.items()
        }
        plan = DuplicatePlan(tuple(self.model._candidates), groups)
        selected = select_newest(plan)
        for row, candidate in enumerate(self.model._candidates):
            self.model.setData(
                self.model.index(row, 0),
                Qt.CheckState.Checked
                if candidate.id in selected
                else Qt.CheckState.Unchecked,
                Qt.ItemDataRole.CheckStateRole,
            )

    def _invert(self):
        checked = set(self.model.checked_ids())
        for row, candidate in enumerate(self.model._candidates):
            self.model.setData(
                self.model.index(row, 0),
                Qt.CheckState.Unchecked
                if candidate.id in checked
                else Qt.CheckState.Checked,
                Qt.ItemDataRole.CheckStateRole,
            )

    def _sync_tree(self, *_):
        if self.tree is None:
            return
        checked = set(self.model.checked_ids())
        self.tree.blockSignals(True)
        for value, items in self._tree_rows.items():
            for item in items:
                item.setCheckState(
                    0,
                    Qt.CheckState.Checked
                    if value in checked
                    else Qt.CheckState.Unchecked,
                )
                item.setHidden(value in self._removed)
        self.tree.blockSignals(False)
        self.tree.viewport().update()

    def _tree_checked(self, item, column):
        value = item.data(0, Qt.ItemDataRole.UserRole)
        for row, candidate in enumerate(self.model._candidates):
            if candidate.id == value:
                self.model.setData(
                    self.model.index(row, 0),
                    item.checkState(0),
                    Qt.ItemDataRole.CheckStateRole,
                )
                return

    def _tree_selected(self):
        item = self.tree.currentItem()
        value = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        for row, candidate in enumerate(self.model._candidates):
            if candidate.id == value:
                self.table.setCurrentIndex(self.model.index(row, 0))

    def _open(self, item, column):
        value = item.data(0, Qt.ItemDataRole.UserRole)
        candidate = next(
            (
                candidate
                for candidate in self.request.candidates
                if candidate.id == value
            ),
            None,
        )
        if candidate:
            open_path(candidate.path)

    def eventFilter(self, obj, event):
        from PySide6.QtCore import QEvent

        if (
            self.tree is not None
            and obj is self.tree.viewport()
            and event.type() == QEvent.Type.MouseButtonPress
            and event.button() == Qt.MouseButton.MiddleButton
        ):
            item = self.tree.itemAt(event.position().toPoint())
            if item:
                value = item.data(0, Qt.ItemDataRole.UserRole)
                candidate = next(
                    (
                        candidate
                        for candidate in self.request.candidates
                        if candidate.id == value
                    ),
                    None,
                )
                if candidate:
                    reveal_path(candidate.path)
                    return True
        return super().eventFilter(obj, event)

    def remove_ids(self, ids):
        self._removed.update(ids)
        self.model.set_candidates(
            tuple(
                candidate
                for candidate in self.request.candidates
                if candidate.id not in self._removed
            )
        )
        self._sync_tree()

    def show_result(self, result):
        self._answered = True
        self.setWindowTitle(f"审核结果 — {result.status}")
        for button in self._answer_buttons:
            button.setEnabled(False)
        details = "\n".join(issue.message for issue in result.issues[:10])
        self.result_label.setText(f"{result.status} · {result.stats}\n{details}")
        self.show()

    def _answer(self, action):
        selected = self.model.checked_ids() if action == "apply" else ()
        if (
            action == "apply"
            and self.request.kind == "workflow"
            and any(
                ids and set(ids) <= set(selected)
                for ids in self.request.groups.values()
            )
        ):
            QMessageBox.warning(
                self, "必须保留作品", "工作流查重每组至少保留一个候选。"
            )
            return
        message = (
            "选中的文件夹/归档将移入回收站。"
            if self.request.kind == "dedupe"
            else "普通源文件将移入回收站；归档仅另行输出，原包不变。"
        )
        if self.request.kind == "dedupe" and any(
            ids and set(ids) <= set(selected) for ids in self.request.groups.values()
        ):
            message += "\n警告：至少一个重复组已全选，删除后该组不会保留任何副本。"
        if (
            action == "apply"
            and selected
            and self.request.kind != "workflow"
            and QMessageBox.question(
                self,
                "确认删除",
                f"确认处理 {len(selected)} 个候选？{message}",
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
