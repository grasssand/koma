"""可重复访问的审核窗口；关闭普通结果只隐藏订阅视图。"""

import datetime

from natsort import natsort_keygen, natsorted
from PySide6.QtCore import (
    QItemSelectionModel,
    QModelIndex,
    QSize,
    QSortFilterProxyModel,
    Qt,
)
from PySide6.QtGui import QIcon, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListView,
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTableView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from koma.core.results import format_size
from koma.core.selection import DuplicatePlan, select_newest
from koma.core.task import ReviewDecision, ReviewRequest
from koma.ui.preview import PreviewWindow
from koma.ui.results import format_operation_result
from koma.ui.widgets import (
    CandidateCheckDelegate,
    CandidateListView,
    CandidateModel,
    confirm_cancel,
    reveal_path,
)


class _DedupeReviewModel(QSortFilterProxyModel):
    """查重表格使用文件信息列，勾选和缩略图仍由共享候选模型管理。"""

    HEADERS = ("选择", "修改时间", "文件名", "位置")

    def __init__(self, model, parent):
        super().__init__(parent)
        self._natural_key = natsort_keygen()
        self.setSourceModel(model)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if (
            orientation == Qt.Orientation.Horizontal
            and role == Qt.ItemDataRole.DisplayRole
            and 0 <= section < len(self.HEADERS)
        ):
            return self.HEADERS[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role == Qt.ItemDataRole.DisplayRole:
            candidate = self.sourceModel()._candidates[self.mapToSource(index).row()]
            if index.column() == 1:
                return datetime.datetime.fromtimestamp(
                    candidate.mtime_ns / 1e9
                ).strftime("%Y-%m-%d %H:%M:%S")
            if index.column() == 2:
                return candidate.path.name
            if index.column() == 3:
                return str(candidate.path.parent)
        return super().data(index, role)

    def lessThan(self, left, right):
        candidates = self.sourceModel()._candidates
        first, second = candidates[left.row()], candidates[right.row()]
        if left.column() == 1:
            return first.mtime_ns < second.mtime_ns
        if left.column() == 2:
            first_value, second_value = first.path.name, second.path.name
        elif left.column() == 3:
            first_value, second_value = str(first.path.parent), str(second.path.parent)
        else:
            return super().lessThan(left, right)
        return self._natural_key(first_value.casefold()) < self._natural_key(
            second_value.casefold()
        )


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
        self._view_model = (
            _DedupeReviewModel(self.model, self)
            if request.kind == "dedupe"
            else self.model
        )
        grouped_dedupe = request.kind == "dedupe" and bool(request.groups)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(request.message))
        self.result_label = QLabel()
        self.result_label.setWordWrap(True)
        layout.addWidget(self.result_label)
        row = QHBoxLayout()
        actions = [("全选", lambda: self.model.set_all(True))]
        if request.groups:
            actions.append(("选择旧项", self._select_old))
        actions.extend(
            (
                ("反选", self._invert),
                ("清空", lambda: self.model.set_all(False)),
                (
                    "分组 / 列表 / 缩略图" if grouped_dedupe else "列表 / 缩略图",
                    self._toggle,
                ),
                ("预览（双击）", self._preview),
                ("定位（中键）", self._reveal),
            )
        )
        for label, callback in actions:
            button = QPushButton(label)
            button.clicked.connect(callback)
            row.addWidget(button)
        layout.addLayout(row)
        self.views = QStackedWidget()
        self.table = QTableView()
        self.table.setModel(self._view_model)
        self.table.setItemDelegateForColumn(0, CandidateCheckDelegate(self.table))
        self.table.setStyleSheet("QTableView { outline: none; }")
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(
            1 if request.kind == "dedupe" else 2,
            Qt.SortOrder.DescendingOrder
            if request.kind == "dedupe"
            else Qt.SortOrder.AscendingOrder,
        )
        self.table.setColumnWidth(2, 450)
        if request.kind == "dedupe":
            # 保留共享缩略图模型的路径列编号，只调整表格中的显示顺序。
            self.table.horizontalHeader().moveSection(2, 1)
            self.table.setColumnWidth(1, 170)
            self.table.setColumnWidth(2, 300)
        self.list = CandidateListView()
        self.list.setModel(self._view_model)
        self.list.setModelColumn(2)
        self.list.setViewMode(QListView.ViewMode.IconMode)
        self.list.setResizeMode(QListView.ResizeMode.Adjust)
        self.list.setSelectionModel(self.table.selectionModel())
        self.table.viewport().installEventFilter(self)
        self.list.viewport().installEventFilter(self)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(
            lambda pos: self._context_menu(self.table, pos)
        )
        self.list.customContextMenuRequested.connect(
            lambda pos: self._context_menu(self.list, pos)
        )
        self.views.addWidget(self.table)
        self.views.addWidget(self.list)
        self.tree = None
        if request.groups and request.kind in {"workflow", "dedupe"}:
            self.tree = QTreeWidget()
            self.tree.setHeaderLabels(
                [
                    "作品 / 组",
                    "实体修改时间" if grouped_dedupe else "源修改时间",
                    "大小",
                    "路径",
                ]
            )
            icon_size = 64 if grouped_dedupe else 128
            self.tree.setIconSize(QSize(icon_size, icon_size))
            self.tree.setColumnWidth(0, 300)
            by_id = {candidate.id: candidate for candidate in request.candidates}
            groups = natsorted(request.groups) if grouped_dedupe else request.groups
            for group_index, group_id in enumerate(groups):
                ids = request.groups[group_id]
                group = QTreeWidgetItem([group_id])
                self.tree.addTopLevelItem(group)
                if grouped_dedupe:
                    group.setText(0, f"{group_id}（{len(ids)} 项）")
                    group.setFirstColumnSpanned(True)
                    group.setFlags(
                        group.flags()
                        & ~Qt.ItemFlag.ItemIsSelectable
                        & ~Qt.ItemFlag.ItemIsUserCheckable
                    )
                    font = group.font(0)
                    font.setBold(True)
                    group.setFont(0, font)
                    palette = self.tree.palette()
                    group.setBackground(0, palette.brush(QPalette.ColorRole.Button))
                    group.setForeground(0, palette.brush(QPalette.ColorRole.ButtonText))
                    background = palette.brush(
                        QPalette.ColorRole.AlternateBase
                        if group_index % 2
                        else QPalette.ColorRole.Base
                    )
                    # 使用实体快照时间，不读取归档成员时间，也不改变选择策略。
                    ids = natsorted(
                        ids,
                        key=lambda value: (
                            -by_id[value].mtime_ns,
                            by_id[value].path.as_posix(),
                        ),
                    )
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
                            format_size(size) if size is not None else "未统计",
                            str(candidate.path),
                        ],
                        value,
                        self.model,
                    )
                    item.setData(0, Qt.ItemDataRole.UserRole, value)
                    item.setCheckState(0, Qt.CheckState.Unchecked)
                    group.addChild(item)
                    if grouped_dedupe:
                        for column in range(self.tree.columnCount()):
                            item.setBackground(column, background)
                    self._tree_rows.setdefault(value, []).append(item)
            self.tree.expandAll()
            self.tree.itemChanged.connect(self._tree_checked)
            self.tree.itemSelectionChanged.connect(self._tree_selected)
            self.tree.itemDoubleClicked.connect(self._preview_tree)
            self.tree.viewport().installEventFilter(self)
            self.model.dataChanged.connect(self._sync_tree)
            self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            self.tree.customContextMenuRequested.connect(self._tree_context_menu)
            self.views.addWidget(self.tree)
            if grouped_dedupe:
                self.views.setCurrentWidget(self.tree)
        layout.addWidget(self.views)
        self.table.doubleClicked.connect(self._preview)
        self.list.doubleClicked.connect(self._preview)
        buttons = QHBoxLayout()
        self._answer_buttons = []
        actions = [
            ("删除选中", "apply"),
            ("全部保留并继续", "skip"),
            ("取消任务", "cancel"),
        ]
        for label, action in actions:
            button = QPushButton(label)
            button.clicked.connect(
                lambda checked=False, action=action: self._answer(action)
            )
            buttons.addWidget(button)
            self._answer_buttons.append(button)
        layout.addLayout(buttons)

    def _context_menu(self, view, position):
        index = view.indexAt(position)
        if not index.isValid():
            return
        selection = view.selectionModel()
        selection.setCurrentIndex(
            index,
            QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows,
        )
        candidate = self._candidate_at(index)
        menu = QMenu(view)
        preview_action = menu.addAction("预览")
        locate_action = menu.addAction("定位")
        chosen = menu.exec(view.viewport().mapToGlobal(position))
        if chosen == preview_action:
            self._preview_candidate(candidate)
        elif chosen == locate_action:
            self._reveal_candidate(candidate)

    def _tree_context_menu(self, position):
        item = self.tree.itemAt(position)
        if item is None:
            return
        self.tree.setCurrentItem(item)
        candidate_id = item.data(0, Qt.ItemDataRole.UserRole)
        candidate = next(
            (value for value in self.request.candidates if value.id == candidate_id),
            None,
        )
        if candidate is None:
            return
        menu = QMenu(self.tree)
        preview_action = menu.addAction("预览")
        locate_action = menu.addAction("定位")
        chosen = menu.exec(self.tree.viewport().mapToGlobal(position))
        if chosen == preview_action:
            self._preview_candidate(candidate)
        elif chosen == locate_action:
            self._reveal_candidate(candidate)

    @staticmethod
    def _reveal_candidate(candidate) -> None:
        path = (
            candidate.source_path
            if getattr(candidate, "member_path", None) is not None
            else candidate.path
        )
        reveal_path(path)

    def _toggle(self):
        self.views.setCurrentIndex((self.views.currentIndex() + 1) % self.views.count())
        if self.request.kind == "dedupe" and self.views.currentWidget() is self.tree:
            candidate = self._candidate_at(self.table.currentIndex())
            current = self.tree.currentItem()
            if candidate is not None and (
                current is None
                or current.data(0, Qt.ItemDataRole.UserRole) != candidate.id
            ):
                self.tree.setCurrentItem(self._tree_rows[candidate.id][0])

    def _candidate_at(self, index):
        if not index.isValid():
            return None
        if self._view_model is not self.model:
            index = self._view_model.mapToSource(index)
        row = index.row()
        return self.model._candidates[row] if 0 <= row < self.model.rowCount() else None

    def _preview(self, index=None):
        if not isinstance(index, QModelIndex):
            index = self.table.selectionModel().currentIndex()
        self._preview_candidate(self._candidate_at(index))

    def _preview_candidate(self, candidate):
        if candidate is None:
            return
        index = next(
            row
            for row, value in enumerate(self.request.candidates)
            if value.id == candidate.id
        )
        dialog = PreviewWindow(
            [candidate.path for candidate in self.request.candidates], index, self
        )
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def _reveal(self):
        candidate = self._candidate_at(self.table.selectionModel().currentIndex())
        if candidate is not None:
            self._reveal_candidate(candidate)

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
                index = self.model.index(row, 0)
                if self._view_model is not self.model:
                    index = self._view_model.mapFromSource(index)
                self.table.setCurrentIndex(index)

    def _preview_tree(self, item, column):
        value = item.data(0, Qt.ItemDataRole.UserRole)
        candidate = next(
            (
                candidate
                for candidate in self.request.candidates
                if candidate.id == value
            ),
            None,
        )
        self._preview_candidate(candidate)

    def eventFilter(self, obj, event):
        from PySide6.QtCore import QEvent

        if (
            event.type() == QEvent.Type.MouseButtonPress
            and event.button() == Qt.MouseButton.MiddleButton
        ):
            for view in (self.table, self.list):
                if obj is view.viewport():
                    candidate = self._candidate_at(
                        view.indexAt(event.position().toPoint())
                    )
                    if candidate is not None:
                        self._reveal_candidate(candidate)
                        return True
            if self.tree is not None and obj is self.tree.viewport():
                item = self.tree.itemAt(event.position().toPoint())
                if item is not None:
                    value = item.data(0, Qt.ItemDataRole.UserRole)
                    candidate = next(
                        (
                            candidate
                            for candidate in self.request.candidates
                            if candidate.id == value
                        ),
                        None,
                    )
                    if candidate is not None:
                        self._reveal_candidate(candidate)
                        return True
        return super().eventFilter(obj, event)

    def remove_ids(self, ids):
        self._removed.update(ids)
        self.model.remove_ids(ids)
        self._sync_tree()

    def show_result(self, result):
        self._answered = True
        self.setWindowTitle(f"审核结果 — {result.status}")
        for button in self._answer_buttons:
            button.setEnabled(False)
        self.result_label.setText(format_operation_result(result))
        self.show()

    def _answer(self, action):
        if action == "cancel":
            self.close()
            return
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
        if self.request.kind == "cleanup":
            message = self.request.message
        elif self.request.kind == "dedupe":
            message = "选中的文件夹/归档将移入回收站。"
        else:
            message = "普通源文件将移入回收站；归档仅另行输出，原包不变。"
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
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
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

    def reject(self):
        self.close()

    def closeEvent(self, event):
        if not self._answered:
            if not confirm_cancel(self, "当前任务", "本次审核的选择不会执行。"):
                event.ignore()
                return
            self._answered = True
            self.manager.cancel(self.task_id)
        event.accept()
