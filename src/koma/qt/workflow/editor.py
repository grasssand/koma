"""节点数组、属性、位置共用撤销栈；画布只发命令请求。"""

import copy
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import QDrag, QKeySequence, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from koma.core.workflow.model import (
    NODE_OPTIONS,
    WorkflowDefinition,
    new_node,
    validate_node_structure,
    validate_structure,
)
from koma.qt.forms import OptionsForm
from koma.qt.icons import icon as feature_icon
from koma.qt.widgets import PathInput
from koma.qt.workflow.scene import WorkflowScene, WorkflowView

TITLES = {
    "input": "输入文件夹",
    "output": "输出文件夹",
    "scan_clean": "扫描清理",
    "rename": "重命名",
    "convert": "格式转换",
    "dedupe": "归档查重",
    "bind": "合集装订（仅图片）",
}


@dataclass
class _InputParams:
    path: str = ""
    archive_mode: str = "preserve"


@dataclass
class _OutputParams:
    parent_dir: str = ""


class _ModuleLibrary(QListWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        for kind in NODE_OPTIONS:
            item = QListWidgetItem(feature_icon(kind), TITLES[kind])
            item.setData(Qt.ItemDataRole.UserRole, kind)
            self.addItem(item)

    def startDrag(self, actions):
        item = self.currentItem()
        if item is None:
            return
        mime = QMimeData()
        mime.setData(
            "application/x-koma-node",
            item.data(Qt.ItemDataRole.UserRole).encode("utf-8"),
        )
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)


class _DraftCommand(QUndoCommand):
    def __init__(self, editor, before, after, text, preserve_form=False):
        super().__init__(text)
        self.editor = editor
        self.before = before
        self.after = after
        self.preserve_form = preserve_form
        self.first = True

    def redo(self):
        self.editor._install(
            self.after, rebuild=not (self.first and self.preserve_form)
        )
        self.first = False

    def undo(self):
        self.editor._install(self.before)


class WorkflowEditor(QWidget):
    draft_changed = Signal()
    dirty_changed = Signal(bool)
    selection_changed = Signal(str)
    save_requested = Signal()

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.path_base = config.config_dir.absolute()
        self.draft: WorkflowDefinition | None = None
        self._selected: str | None = None
        self._locked = False
        self._rendering = False
        self._property_error = ""
        self.form: OptionsForm | None = None
        self.undo_stack = QUndoStack(self)
        self.undo_stack.cleanChanged.connect(self._clean_changed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        tools = QHBoxLayout()
        self.buttons = []
        for text, callback in (
            ("撤销", self.undo),
            ("重做", self.redo),
            ("上移", lambda: self.move_node(self._selected, -1)),
            ("下移", lambda: self.move_node(self._selected, 1)),
            ("复制节点", lambda: self.duplicate_node(self._selected)),
            ("删除节点", lambda: self.remove_node(self._selected)),
        ):
            button = QPushButton(text)
            button.clicked.connect(callback)
            tools.addWidget(button)
            self.buttons.append(button)
        fit = QPushButton("适应 (F)")
        fit.clicked.connect(
            lambda: self.view.fitInView(
                self.scene.itemsBoundingRect().adjusted(-30, -30, 30, 30),
                Qt.AspectRatioMode.KeepAspectRatio,
            )
        )
        tools.addWidget(fit)
        layout.addLayout(tools)
        self.splitter = QSplitter()
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("模块库（拖到连线上插入）"))
        self.library = _ModuleLibrary()
        self.library.itemDoubleClicked.connect(
            lambda item: self.insert_node(item.data(Qt.ItemDataRole.UserRole))
        )
        left_layout.addWidget(self.library)
        self.splitter.addWidget(left)
        self.scene = WorkflowScene(self)
        self.view = WorkflowView(self.scene)
        self.splitter.addWidget(self.view)
        self.properties = QScrollArea()
        self.properties.setWidgetResizable(True)
        self.splitter.addWidget(self.properties)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([160, 600, 300])
        layout.addWidget(self.splitter, 1)
        self.scene.insert_requested.connect(self.insert_node)
        self.scene.reconnect_requested.connect(self.reconnect)
        self.scene.move_requested.connect(self.set_position)
        self.scene.select_requested.connect(self.select_node)
        self.scene.delete_requested.connect(self.remove_node)
        self.scene.duplicate_requested.connect(self.duplicate_node)
        self.scene.order_requested.connect(self.move_node)
        for keys, callback in (
            (QKeySequence.StandardKey.Undo, self.undo),
            (QKeySequence.StandardKey.Redo, self.redo),
            (QKeySequence.StandardKey.Save, self.save_requested.emit),
        ):
            QShortcut(QKeySequence(keys), self).activated.connect(callback)
        self._rebuild_properties()

    def _clean_changed(self, clean):
        self.dirty_changed.emit(bool(self._property_error) or not clean)

    def is_dirty(self) -> bool:
        return bool(self._property_error) or not self.undo_stack.isClean()

    def mark_clean(self) -> None:
        self.flush_properties()
        self.undo_stack.setClean()
        self.dirty_changed.emit(False)

    def set_definition(self, definition: WorkflowDefinition | None) -> None:
        if definition is None:
            self.draft = None
            self._selected = None
            self._property_error = ""
            self.undo_stack.clear()
            self.scene.clear()
            self._rebuild_properties()
            self.dirty_changed.emit(False)
            return
        validate_structure(definition)
        self._property_error = ""
        self._selected = definition.nodes[0].id
        self.undo_stack.clear()
        self._install(definition)
        self.undo_stack.setClean()
        self.dirty_changed.emit(False)

    def _install(self, definition, *, rebuild=True):
        self.draft = copy.deepcopy(definition)
        self._rendering = True
        try:
            self.scene.set_definition(self.draft)
            if self._selected not in {node.id for node in self.draft.nodes}:
                self._selected = self.draft.nodes[0].id
            if self._selected:
                self.scene.select_node(self._selected)
            self.scene.set_locked(self._locked)
            if rebuild:
                self._property_error = ""
                self._rebuild_properties()
        finally:
            self._rendering = False
        self.draft_changed.emit()
        self.dirty_changed.emit(self.is_dirty())

    def _change(self, after, text, *, preserve_form=False):
        if self._locked or self.draft is None or after == self.draft:
            return
        self.undo_stack.push(
            _DraftCommand(
                self,
                copy.deepcopy(self.draft),
                copy.deepcopy(after),
                text,
                preserve_form,
            )
        )
        self.dirty_changed.emit(self.is_dirty())

    def snapshot(self) -> WorkflowDefinition:
        self.flush_properties()
        if self.draft is None:
            raise ValueError("尚未创建工作流")
        validate_structure(self.draft)
        return copy.deepcopy(self.draft)

    def rename_definition(self, name: str):
        if self.draft is None:
            return
        after = copy.deepcopy(self.draft)
        after.name = name
        self._change(after, "修改工作流名称", preserve_form=True)

    def select_node(self, node_id, field=None):
        if self._rendering or self.draft is None:
            return
        if node_id == self._selected:
            self._focus_field(field)
            return
        try:
            self.flush_properties()
        except ValueError:
            self._rendering = True
            try:
                if self._selected:
                    self.scene.select_node(self._selected)
            finally:
                self._rendering = False
            return
        if node_id not in {node.id for node in self.draft.nodes}:
            return
        self._selected = node_id
        self._rendering = True
        try:
            self.scene.select_node(node_id)
            self._rebuild_properties()
        finally:
            self._rendering = False
        self.selection_changed.emit(node_id)
        self._focus_field(field)

    def _focus_field(self, field):
        if self.form is not None and field in self.form.controls:
            widget = self.form.controls[field]
            self.properties.ensureWidgetVisible(widget)
            widget.setFocus()

    def _rebuild_properties(self):
        old = self.properties.takeWidget() if hasattr(self, "properties") else None
        if old is not None:
            old.deleteLater()
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(8, 8, 8, 8)
        self.form = None
        self.property_message = QLabel()
        self.property_message.setWordWrap(True)
        if self.draft is None or self._selected is None:
            layout.addWidget(QLabel("选择节点编辑参数"))
        else:
            node = next(node for node in self.draft.nodes if node.id == self._selected)
            layout.addWidget(QLabel(TITLES[node.kind]))
            if node.kind == "input":
                note = QLabel("展开归档会变成目录结构；不递归展开包内归档。")
                note.setWordWrap(True)
                layout.addWidget(note)
                options = _InputParams(**node.params)
            elif node.kind == "output":
                note = QLabel(
                    "每次运行在父目录内创建独立 koma-run 子目录，源文件不变。"
                )
                note.setWordWrap(True)
                layout.addWidget(note)
                options = _OutputParams(**node.params)
            else:
                options = NODE_OPTIONS[node.kind](**node.params)
            if node.kind == "bind":
                note = QLabel(
                    "仅图片节点：会舍弃元数据、文档及其它非图片内容。items 为空时递归自然枚举；显式目录项只读浅层，. 表示根目录。"
                )
                note.setWordWrap(True)
                layout.addWidget(note)
            self.form = OptionsForm(options)
            for control in self.form.controls.values():
                if isinstance(control, PathInput):
                    control.setProperty("komaPathBase", str(self.path_base))
            self.form.changed.connect(self._properties_changed)
            self.form.setEnabled(not self._locked)
            layout.addWidget(self.form)
        layout.addWidget(self.property_message)
        layout.addStretch()
        self.properties.setWidget(body)

    def _properties_changed(self):
        if self._rendering or self._locked:
            return
        try:
            self.flush_properties()
        except ValueError as error:
            self._property_error = str(error)
            self.property_message.setText(str(error))
            self.dirty_changed.emit(True)

    def flush_properties(self):
        if self.form is None or self.draft is None or self._rendering or self._locked:
            return
        try:
            params = asdict(self.form.value(validate=False))
            node = next(node for node in self.draft.nodes if node.id == self._selected)
            for name in ("path", "parent_dir", "custom_ad_dir"):
                if (
                    name not in params
                    or not params[name]
                    or (
                        name == "custom_ad_dir"
                        and not params.get("enable_custom_ad_scan")
                    )
                ):
                    continue
                path = Path(params[name]).expanduser()
                control = self.form.controls[name]
                base = Path(str(control.property("komaPathBase") or self.path_base))
                params[name] = str(
                    (path if path.is_absolute() else base / path).absolute()
                )
            candidate = copy.deepcopy(node)
            candidate.params = params
            validate_node_structure(candidate)
            after = copy.deepcopy(self.draft)
            next(item for item in after.nodes if item.id == node.id).params = params
            self._property_error = ""
            self.property_message.clear()
            self._change(after, f"修改{TITLES[node.kind]}参数", preserve_form=True)
        except (ValueError, TypeError) as error:
            self._property_error = str(error)
            self.property_message.setText(str(error))
            raise ValueError(str(error)) from error

    def insert_node(self, kind: str, after_id=None):
        if self._locked or self.draft is None or kind not in NODE_OPTIONS:
            return
        try:
            self.flush_properties()
        except ValueError:
            return
        after = copy.deepcopy(self.draft)
        source_id = after_id if after_id is not None else self._selected
        index = next(
            (
                index + 1
                for index, node in enumerate(after.nodes)
                if node.id == source_id
            ),
            len(after.nodes) - 1,
        )
        index = min(index, len(after.nodes) - 1)
        anchor = after.nodes[index - 1]
        position = (anchor.position[0] + 280, anchor.position[1])
        for following in after.nodes[index:]:
            if following.position[0] >= position[0]:
                following.position = (
                    following.position[0] + 280,
                    following.position[1],
                )
        node = new_node(kind, self.config, position)
        after.nodes.insert(index, node)
        self._selected = node.id
        self._change(after, f"插入{TITLES[kind]}")

    def remove_node(self, node_id):
        if self._locked or self.draft is None:
            return
        index = next(
            (
                index
                for index, node in enumerate(self.draft.nodes)
                if node.id == node_id
            ),
            -1,
        )
        if index <= 0 or index >= len(self.draft.nodes) - 1:
            return
        after = copy.deepcopy(self.draft)
        after.nodes.pop(index)
        self._selected = after.nodes[index - 1].id
        self._change(after, "删除节点并拼接相邻步骤")

    def duplicate_node(self, node_id):
        if self._locked or self.draft is None:
            return
        index = next(
            (
                index
                for index, node in enumerate(self.draft.nodes)
                if node.id == node_id
            ),
            -1,
        )
        if index <= 0 or index >= len(self.draft.nodes) - 1:
            return
        after = copy.deepcopy(self.draft)
        node = copy.deepcopy(after.nodes[index])
        node.id = uuid.uuid4().hex
        node.position = (node.position[0] + 40, node.position[1] + 100)
        after.nodes.insert(index + 1, node)
        self._selected = node.id
        self._change(after, "复制节点")

    def move_node(self, node_id, delta):
        if self._locked or self.draft is None or delta not in {-1, 1}:
            return
        index = next(
            (
                index
                for index, node in enumerate(self.draft.nodes)
                if node.id == node_id
            ),
            -1,
        )
        target = index + delta
        if (
            index <= 0
            or index >= len(self.draft.nodes) - 1
            or target <= 0
            or target >= len(self.draft.nodes) - 1
        ):
            return
        after = copy.deepcopy(self.draft)
        after.nodes.insert(target, after.nodes.pop(index))
        self._change(after, "调整节点执行顺序")

    def reconnect(self, source_id, target_id):
        if self._locked or self.draft is None or source_id == target_id:
            return
        nodes = self.draft.nodes
        source = next((node for node in nodes if node.id == source_id), None)
        target = next((node for node in nodes if node.id == target_id), None)
        if (
            source is None
            or target is None
            or source.kind == "output"
            or target.kind in {"input", "output"}
        ):
            return
        if nodes.index(target) == nodes.index(source) + 1:
            return
        after = copy.deepcopy(self.draft)
        moving = next(node for node in after.nodes if node.id == target_id)
        after.nodes.remove(moving)
        index = next(
            index for index, node in enumerate(after.nodes) if node.id == source_id
        )
        after.nodes.insert(index + 1, moving)
        self._change(after, "重新连接并移动步骤")

    def set_position(self, node_id, position):
        if self._locked or self.draft is None:
            return
        after = copy.deepcopy(self.draft)
        node = next((node for node in after.nodes if node.id == node_id), None)
        if node is None:
            return
        node.position = tuple(position)
        validate_node_structure(node)
        self._change(after, "移动节点位置")

    def set_locked(self, value: bool):
        self._locked = value
        self.library.setEnabled(not value)
        for button in self.buttons:
            button.setEnabled(not value)
        self.scene.set_locked(value)
        if self.form is not None:
            self.form.setEnabled(not value)

    def set_node_state(self, node_id, state):
        self.scene.set_state(node_id, state)

    def undo(self):
        if self._locked:
            return
        if self._property_error:
            self._property_error = ""
            self._rebuild_properties()
            self.dirty_changed.emit(self.is_dirty())
        else:
            self.undo_stack.undo()

    def redo(self):
        if not self._locked:
            self.undo_stack.redo()
