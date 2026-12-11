"""混合素材的原生排序与合集装订，目录和归档均递归读取图片。"""

import copy
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from koma.core.file_safety import available_directory, output_directory
from koma.core.operation_models import BindOptions
from koma.core.operations import OperationService
from koma.ui.description import DescriptionLabel
from koma.ui.forms import OptionsForm
from koma.ui.results import format_operation_result
from koma.ui.widgets import PathInput, PathList, StatusLabel, open_path


class _SequenceDelegate(QStyledItemDelegate):
    """序号由当前模型行即时计算，不写入会随拖动迁移的素材数据。"""

    COLUMN_WIDTH = 56

    @staticmethod
    def sequence_text(index):
        return str(index.row() + 1) if index.isValid() else ""

    def paint(self, painter, option, index):
        styled = QStyleOptionViewItem(option)
        self.initStyleOption(styled, index)
        text = styled.text
        styled.text = ""
        style = styled.widget.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, styled, painter)
        painter.save()
        selected = bool(styled.state & QStyle.StateFlag.State_Selected)
        painter.setPen(
            styled.palette.highlightedText().color()
            if selected
            else styled.palette.text().color()
        )
        number_rect = styled.rect.adjusted(0, 0, 0, 0)
        number_rect.setWidth(self.COLUMN_WIDTH)
        painter.drawText(
            number_rect, Qt.AlignmentFlag.AlignCenter, self.sequence_text(index)
        )
        path_rect = styled.rect.adjusted(self.COLUMN_WIDTH, 0, 0, 0)
        painter.drawText(
            path_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            styled.fontMetrics.elidedText(
                text, Qt.TextElideMode.ElideRight, path_rect.width()
            ),
        )
        painter.restore()


class _BindPathList(PathList):
    """在原生路径列表中增加固定宽度的序号列。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setItemDelegate(_SequenceDelegate(self))
        model = self.model()
        for signal in (
            model.rowsInserted,
            model.rowsRemoved,
            model.rowsMoved,
            model.layoutChanged,
            model.modelReset,
        ):
            signal.connect(self._refresh_sequence)

    def _refresh_sequence(self, *_):
        self.viewport().update()


class BindPage(QWidget):
    def __init__(self, config, tasks, parent=None):
        super().__init__(parent)
        self.config = config
        self.tasks = tasks
        self.task_id = None
        self._suggested = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        title = QLabel("合集装订")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        note = DescriptionLabel(
            "按列表顺序装订文件。目录与归档递归读取图片，编号后输出到单个文件夹。"
        )
        layout.addWidget(note)
        header = QHBoxLayout()
        sequence_header = QLabel("序号")
        sequence_header.setFixedWidth(_SequenceDelegate.COLUMN_WIDTH)
        sequence_header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(sequence_header)
        header.addWidget(QLabel("素材路径"), 1)
        layout.addLayout(header)
        self.inputs = _BindPathList()
        layout.addWidget(self.inputs, 1)
        row = QHBoxLayout()
        self.actions = []
        for text, callback in (
            ("添加文件", self._files),
            ("添加目录", self._directory),
            ("上移", lambda: self._move(-1)),
            ("下移", lambda: self._move(1)),
            ("移除", self._remove),
            ("清空", self._clear),
        ):
            button = QPushButton(text)
            button.clicked.connect(callback)
            self.actions.append(button)
            row.addWidget(button)
        layout.addLayout(row)
        self.output = PathInput()
        self.output.setPlaceholderText("拖入或选择输出图片文件夹")
        self.inputs.model().rowsInserted.connect(self._suggest_output)
        layout.addWidget(self.output)
        self.inputs.model().rowsMoved.connect(self._suggest_output)
        self.options = OptionsForm(BindOptions())
        self.options.controls["prefix"].setPlaceholderText(
            "可留空，例如 comic_、vol01_"
        )
        self.options.set_field_visible("items", False)
        layout.addWidget(self.options)
        row = QHBoxLayout()
        self.start = QPushButton("开始装订")
        self.start.clicked.connect(self.run)
        self.open_output = QPushButton("打开输出")
        self.open_output.clicked.connect(
            lambda: open_path(self.output.text()) if self.output.text() else None
        )
        row.addWidget(self.start, 1)
        row.addWidget(self.open_output)
        layout.addLayout(row)
        self.status = StatusLabel(
            "可拖入多个素材，并在列表内原生拖动排序；上移/下移支持多选。"
        )
        layout.addWidget(self.status)
        tasks.event.connect(self._event)
        tasks.finished.connect(self._finished)

    def _files(self):
        values, _ = QFileDialog.getOpenFileNames(
            self, "添加图片或归档", "", "所有文件 (*)"
        )
        self.inputs.add_paths(values)

    def _directory(self):
        value = QFileDialog.getExistingDirectory(self, "添加图片目录（包含子目录）")
        if value:
            self.inputs.add_paths([value])

    def _suggest_output(self, *_):
        paths = self.inputs.paths()
        if paths:
            suggestion = output_directory("合集", paths[0]).as_posix()
            if not self.output.text() or self.output.text() == self._suggested:
                self.output.setText(suggestion)
            self._suggested = suggestion

    def _move(self, delta):
        selected = {self.inputs.row(item) for item in self.inputs.selectedItems()}
        for row in sorted(selected, reverse=delta > 0):
            target = row + delta
            if target < 0 or target >= self.inputs.count() or target in selected:
                continue
            item = self.inputs.takeItem(row)
            self.inputs.insertItem(target, item)
            selected.remove(row)
            selected.add(target)
        self.inputs.clearSelection()
        for row in selected:
            self.inputs.item(row).setSelected(True)
        self._suggest_output()

    def _remove(self):
        for item in self.inputs.selectedItems():
            self.inputs.takeItem(self.inputs.row(item))
        self._suggest_output()

    def _clear(self):
        self.inputs.clear()
        self.output.setText("")
        self._suggested = ""

    def _enabled(self, value):
        for widget in (
            self.inputs,
            self.output,
            self.options,
            self.start,
            *self.actions,
        ):
            widget.setEnabled(value)

    def run(self):
        try:
            options = self.options.value()
            inputs = self.inputs.paths()
            paths = [path.resolve(strict=True) for path in inputs]
            if not paths or not self.output.text().strip():
                raise ValueError("请添加素材并选择输出文件夹")
            if any(not (path.is_file() or path.is_dir()) for path in paths):
                raise ValueError("素材必须是普通文件或目录")
            default_output = self.output.text() == self._suggested
            target = Path(self.output.text()).expanduser().resolve(strict=False)
            if not default_output and target.exists() and not target.is_dir():
                raise ValueError("输出路径不是文件夹")
            config = copy.deepcopy(self.config)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "参数错误", str(error))
            return
        if (
            not default_output
            and target.exists()
            and any(target.iterdir())
            and QMessageBox.question(
                self,
                "确认已有输出",
                "输出目录非空，同名图片会通过事务安全替换；确认继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        reserved = None
        if default_output:
            try:
                target = available_directory(
                    output_directory("合集", inputs[0], unique=False), create=True
                )
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "无法创建输出", str(error))
                return
            reserved = target
            self.output.setText(str(target))
            self._suggested = self.output.text()

        def work(control, emit):
            return OperationService(config, control, emit).bind(paths, target, options)

        try:
            self.task_id = self.tasks.submit(work, title="合集装订", show_in_tasks=True)
        except RuntimeError as error:
            if reserved is not None:
                try:
                    reserved.rmdir()
                except OSError:
                    pass
            QMessageBox.warning(self, "无法提交任务", str(error))
            return
        self._enabled(False)
        self.status.setText(
            "已排队；发布失败将回滚原输出，取消等待提交或回滚安全结束。"
        )

    def _event(self, event):
        if event.task_id == self.task_id:
            self.status.setText(event.message)

    def _finished(self, task_id, result):
        if task_id != self.task_id:
            return
        self.task_id = None
        self._enabled(True)
        self.status.setText(format_operation_result(result))
