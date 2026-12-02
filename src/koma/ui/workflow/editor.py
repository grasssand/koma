"""单链工作流编辑器；执行顺序由节点数组唯一确定。"""

import copy
from dataclasses import asdict, dataclass
from pathlib import Path

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import QDrag, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from koma.core.file_safety import output_directory
from koma.core.workflow.model import (
    NODE_OPTIONS,
    WorkflowDefinition,
    new_node,
    to_dict,
    validate_node_structure,
    validate_structure,
)
from koma.ui.forms import OptionsForm
from koma.ui.icons import icon as feature_icon
from koma.ui.widgets import PathInput, open_path
from koma.ui.workflow.scene import WorkflowScene, WorkflowView

TITLES = {
    "input": "输入文件夹",
    "output": "输出文件夹",
    "scan_clean": "扫描清理",
    "rename": "重命名",
    "convert": "格式转换",
    "dedupe": "归档查重",
    "bind": "合集装订",
}


@dataclass
class _InputParams:
    path: str = ""
    include_archives: bool = False
    preserve_whitelist: bool = True


@dataclass
class _OutputParams:
    output_dir: str = ""
    archive_mode: str = "preserve"
    pack_format: str = "zip"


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
        self._clean_snapshot: dict | None = None
        self._suggested_input_path: str | None = None
        self._suggested_output_dir: str | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        tools = QHBoxLayout()
        self.buttons = []
        for text, callback in (
            ("重做", self.redo),
            ("上一节点", lambda: self.select_relative(-1)),
            ("下一节点", lambda: self.select_relative(1)),
            ("删除节点", lambda: self.remove_node(self._selected)),
            ("整理布局", self.arrange_nodes),
        ):
            button = QPushButton(text)
            button.clicked.connect(callback)
            tools.addWidget(button)
            self.buttons.append(button)
        for text, factor in (("缩小", 1 / 1.15), ("放大", 1.15)):
            button = QPushButton(text)
            button.clicked.connect(
                lambda _checked=False, factor=factor: self.view.zoom_by(factor)
            )
            tools.addWidget(button)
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
        for keys, callback in (
            (QKeySequence.StandardKey.Save, self.save_requested.emit),
        ):
            QShortcut(QKeySequence(keys), self).activated.connect(callback)
        self._rebuild_properties()

    def is_dirty(self) -> bool:
        return bool(self._property_error) or (
            self.draft is not None and to_dict(self.draft) != self._clean_snapshot
        )

    def mark_clean(self) -> None:
        self.flush_properties()
        self._clean_snapshot = to_dict(self.draft) if self.draft is not None else None
        self.dirty_changed.emit(False)

    def set_definition(self, definition: WorkflowDefinition | None) -> None:
        self._suggested_input_path = None
        self._suggested_output_dir = None
        if definition is None:
            self.draft = None
            self._selected = None
            self._property_error = ""
            self._clean_snapshot = None
            self.scene.clear()
            self._rebuild_properties()
            self.dirty_changed.emit(False)
            return
        validate_structure(definition)
        self._property_error = ""
        self._selected = definition.nodes[0].id
        self._install(definition)
        self._clean_snapshot = to_dict(self.draft)
        self.dirty_changed.emit(False)

    def _install(self, definition, *, rebuild=True):
        name_changed = self.draft is not None and self.draft.name != definition.name
        self.draft = copy.deepcopy(definition)
        if self.draft is not None:
            source = self.draft.nodes[0].params["path"]
            output = self.draft.nodes[-1]
            if (
                not output.params["output_dir"]
                or source != self._suggested_input_path
                or (
                    name_changed
                    and output.params["output_dir"] == self._suggested_output_dir
                )
            ):
                if source.strip():
                    source_path = Path(source).expanduser().absolute()
                    self._suggested_output_dir = str(
                        output_directory(
                            f"工作流-{self.draft.name.strip()}",
                            source_path,
                            unique=False,
                        )
                    )
                else:
                    self._suggested_output_dir = ""
                output.params["output_dir"] = self._suggested_output_dir
                self._suggested_input_path = source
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
            elif (
                self.form is not None
                and self._selected == self.draft.nodes[-1].id
                and output.params["output_dir"]
                != definition.nodes[-1].params["output_dir"]
            ):
                control = self.form.controls["output_dir"]
                control.blockSignals(True)
                control.setText(output.params["output_dir"])
                control.blockSignals(False)
        finally:
            self._rendering = False
        self.draft_changed.emit()
        self.dirty_changed.emit(self.is_dirty())

    def _change(self, after, *, preserve_form=False):
        if self._locked or self.draft is None or after == self.draft:
            return
        validate_structure(after)
        self._install(after, rebuild=not preserve_form)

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
        self._change(after, preserve_form=True)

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

    def _open_custom_ad_dir(self):
        path = self.config.custom_ad_dir.expanduser().absolute()
        try:
            path.mkdir(parents=True, exist_ok=True)
            if not open_path(path):
                raise OSError(f"无法打开文件夹：{path}")
        except OSError as error:
            QMessageBox.warning(self, "打开图库失败", str(error))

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
                note = QLabel(
                    "按目录或归档逐个装入；勾选处理归档时，在输入阶段解压一次。"
                    "后续功能节点只处理图片，选中的白名单文件随行保留；源文件不变。"
                    "路径可拖入或填写，支持相对于配置目录的路径。"
                )
                note.setWordWrap(True)
                layout.addWidget(note)
                options = _InputParams(**node.params)
            elif node.kind == "output":
                note = QLabel(
                    "按选项保留结果目录或打包；全部单元完成后统一发布，不覆盖已有结果。"
                    "结果和一份 CSV 报告直接保存在输出目录。"
                )
                note.setWordWrap(True)
                layout.addWidget(note)
                options = _OutputParams(**node.params)
            elif node.kind == "bind":
                note = QLabel(
                    "递归读取输入，按自然顺序将图片连续编号后扁平输出；"
                    "同名白名单文件只保留装订顺序最后一份。"
                )
                note.setWordWrap(True)
                layout.addWidget(note)
                options = NODE_OPTIONS[node.kind](**node.params)
            else:
                options = NODE_OPTIONS[node.kind](**node.params)
            inline_after = {}
            if node.kind == "scan_clean":
                open_library = QPushButton("打开图库")
                open_library.clicked.connect(self._open_custom_ad_dir)
                inline_after["enable_custom_ad_scan"] = open_library
            self.form = OptionsForm(options, inline_after=inline_after)
            if node.kind == "input":
                self.form.controls["path"].setPlaceholderText(
                    "拖入或选择输入文件夹；留空时需在运行时选择"
                )
            if node.kind == "output":
                self.form.controls["output_dir"].setPlaceholderText(
                    "拖入或选择具体输出目录"
                )
                self.form.controls["output_dir"].setToolTip(
                    "结果与 CSV 报告直接保存在此目录。目录已存在时自动编号，不覆盖。"
                )
                mode = self.form.controls["archive_mode"]
                mode.blockSignals(True)
                mode.clear()
                mode.addItem("保留目录结构，直接输出", "preserve")
                mode.addItem("保留目录结构，打包输出", "pack")
                mode.setCurrentIndex(mode.findData(options.archive_mode))
                mode.blockSignals(False)
                self.form.set_field_label("output_dir", "输出目录")
                self.form.set_field_label("archive_mode", "输出方式")
                archive_format = self.form.controls["pack_format"]
                self.form.set_field_label("pack_format", "归档格式")
                archive_format.setEnabled(options.archive_mode == "pack")
                mode.currentIndexChanged.connect(
                    lambda _index: archive_format.setEnabled(
                        mode.currentData() == "pack"
                    )
                )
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
            for name in ("path", "output_dir"):
                if not params.get(name):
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
            self._change(after, preserve_form=True)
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
        self._change(after)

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
        self._change(after)

    def select_relative(self, delta):
        if self.draft is None or delta not in {-1, 1}:
            return
        index = next(
            (
                index
                for index, node in enumerate(self.draft.nodes)
                if node.id == self._selected
            ),
            -1,
        )
        target = index + delta
        if index >= 0 and 0 <= target < len(self.draft.nodes):
            self.select_node(self.draft.nodes[target].id)
            card = self.scene._cards.get(self._selected)
            if card is not None:
                self.view.ensureVisible(card)

    def arrange_nodes(self):
        if self._locked or self.draft is None:
            return
        after = copy.deepcopy(self.draft)
        for index, node in enumerate(after.nodes):
            node.position = (280.0 * index, 0.0)
        self._change(after, preserve_form=True)
        self.view.fit_all()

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
        self._change(after)

    def set_position(self, node_id, position):
        if self._locked or self.draft is None:
            return
        after = copy.deepcopy(self.draft)
        node = next((node for node in after.nodes if node.id == node_id), None)
        if node is None:
            return
        node.position = tuple(position)
        validate_node_structure(node)
        self._change(after, preserve_form=True)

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

    def redo(self):
        if self._locked or self.draft is None:
            return
        try:
            self.flush_properties()
        except ValueError:
            return
        after = copy.deepcopy(self.draft)
        after.nodes = [after.nodes[0], after.nodes[-1]]
        for index, node in enumerate(after.nodes):
            node.position = (280.0 * index, 0.0)
        self._change(after)
        self.select_node(after.nodes[0].id)
        self.view.fit_all()
