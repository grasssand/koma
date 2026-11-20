"""混合素材的原生排序与合集装订，仍沿用浅层目录/递归归档语义。"""

import copy
from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from koma.core.operation_models import BindOptions
from koma.core.operations import OperationService
from koma.qt.forms import OptionsForm
from koma.qt.widgets import PathInput, PathList, open_path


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
        note = QLabel(
            "按列表顺序装订图片、目录或归档。目录只读取浅层图片，归档递归读取图片，最终输出为全局编号的扁平图片目录，不生成压缩包。"
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.inputs = PathList()
        layout.addWidget(self.inputs, 1)
        row = QHBoxLayout()
        self.actions = []
        for text, callback in (
            ("添加图片/归档", self._files),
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
        layout.addWidget(QLabel("输出图片文件夹"))
        layout.addWidget(self.output)
        self.inputs.model().rowsInserted.connect(self._suggest_output)
        self.inputs.model().rowsMoved.connect(self._suggest_output)
        self.options = OptionsForm(BindOptions())
        self.options.set_field_visible("items", False)
        layout.addWidget(self.options)
        row = QHBoxLayout()
        self.start = QPushButton("开始装订")
        self.start.clicked.connect(self.run)
        self.cancel = QPushButton("安全取消")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(
            lambda: self.tasks.cancel(self.task_id) if self.task_id else None
        )
        self.open_output = QPushButton("打开输出")
        self.open_output.clicked.connect(
            lambda: open_path(self.output.text()) if self.output.text() else None
        )
        row.addWidget(self.start, 1)
        row.addWidget(self.cancel)
        row.addWidget(self.open_output)
        layout.addLayout(row)
        self.status = QLabel(
            "可拖入多个素材，并在列表内原生拖动排序；上移/下移支持多选。"
        )
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        tasks.event.connect(self._event)
        tasks.finished.connect(self._finished)

    def _files(self):
        values, _ = QFileDialog.getOpenFileNames(
            self, "添加图片或归档", "", "所有文件 (*)"
        )
        self.inputs.add_paths(values)

    def _directory(self):
        value = QFileDialog.getExistingDirectory(self, "添加浅层图片目录")
        if value:
            self.inputs.add_paths([value])

    def _suggest_output(self, *_):
        paths = self.inputs.paths()
        if paths:
            first = paths[0].absolute()
            suggestion = str(
                first.parent / f"(合集) {first.stem if first.is_file() else first.name}"
            )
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
        self.cancel.setEnabled(not value)

    def run(self):
        try:
            options = self.options.value()
            paths = [path.resolve(strict=True) for path in self.inputs.paths()]
            if not paths or not self.output.text().strip():
                raise ValueError("请添加素材并选择输出文件夹")
            if any(not (path.is_file() or path.is_dir()) for path in paths):
                raise ValueError("素材必须是普通文件或目录")
            target = Path(self.output.text()).expanduser().resolve(strict=False)
            if target.exists() and not target.is_dir():
                raise ValueError("输出路径不是文件夹")
            config = copy.deepcopy(self.config)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "参数错误", str(error))
            return
        if (
            target.exists()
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

        def work(control, emit):
            return OperationService(config, control, emit).bind(paths, target, options)

        try:
            self.task_id = self.tasks.submit(work)
        except RuntimeError as error:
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
        self.status.setText(
            f"{result.status} · 输出 {result.stats.get('pages', len(result.path_changes))} 页\n"
            + "\n".join(issue.message for issue in result.issues[:10])
        )
