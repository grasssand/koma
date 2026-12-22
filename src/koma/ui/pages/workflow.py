"""工作流定义、运行控制与本次输出和 CSV 报告。"""

import os
from contextlib import ExitStack
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from koma.config import GlobalConfig
from koma.core.file_safety import output_directory
from koma.core.task import OperationResult, RunResult, TaskEvent
from koma.core.upscale.models import ModelStore
from koma.core.workflow.model import (
    ValidationIssue,
    WorkflowDefinition,
    new_definition,
)
from koma.core.workflow.runner import WorkflowRunner
from koma.core.workflow.store import WorkflowNameConflictError, WorkflowStore
from koma.ui.results import format_operation_result
from koma.ui.tasks import TERMINAL, TaskManager
from koma.ui.widgets import StatusLabel, confirm_cancel, open_path
from koma.ui.workflow.editor import TITLES, WorkflowEditor

_STATUS = {
    "running": "运行中",
    "waiting_review": "等待审核",
    "publishing": "正在发布",
    "succeeded": "成功",
    "partial": "部分失败",
    "failed": "失败",
    "cancelled": "已取消",
}
_NODE_STATES = {
    "pending",
    "running",
    "waiting_review",
    "succeeded",
    "failed",
    "cancelled",
    "skipped",
}


def _message(parent: QWidget, title: str, text: str) -> None:
    box = QMessageBox(
        QMessageBox.Icon.Warning, title, text, QMessageBox.StandardButton.Ok, parent
    )
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.exec()


def _confirm(parent: QWidget, title: str, text: str, action: str) -> bool:
    box = QMessageBox(QMessageBox.Icon.Question, title, text, parent=parent)
    box.setTextFormat(Qt.TextFormat.PlainText)
    accept = box.addButton(action, QMessageBox.ButtonRole.AcceptRole)
    cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel)
    box.exec()
    return box.clickedButton() == accept


def _run_summary(definition: WorkflowDefinition) -> str:
    nodes = definition.nodes
    chain = " → ".join(f"{i}. {TITLES[node.kind]}" for i, node in enumerate(nodes, 1))
    output_dir = nodes[-1].params["output_dir"]
    if not output_dir:
        source = Path(nodes[0].params["path"]).expanduser().absolute()
        output_dir = output_directory(
            f"工作流-{definition.name.strip()}", source, unique=False
        ).as_posix()
    summary = [
        f"输入：{nodes[0].params['path']}",
        f"输出目录：{output_dir}",
        f"执行顺序：{chain}",
        "保留设置中的杂项白名单文件。"
        if nodes[0].params["preserve_whitelist"]
        else "不保留杂项白名单文件。",
        "输出时打包最末级内容目录。"
        if nodes[-1].params["archive_mode"] == "pack"
        else "直接输出处理后的目录，不重建原归档。",
        "\n操作仅作用于独立副本；结果发布到本次运行的新目录，不会改动输入或已有结果。",
    ]
    return "\n".join(summary)


class WorkflowPage(QWidget):
    def __init__(
        self,
        config: GlobalConfig,
        tasks: TaskManager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.tasks = tasks
        self.store = WorkflowStore(config.config_dir)
        self.runner = WorkflowRunner(config)
        self.editor = WorkflowEditor(config, self)
        self.task_id: str | None = None
        self._upscale_lease: ExitStack | None = None
        self._persisted_id: str | None = None
        self._output_path: Path | None = None
        self._report_path: Path | None = None
        self._node_states: dict[str, str] = {}
        self._definition_error = ""
        self._entry_errors: dict[str, str] = {}
        self.definitions = QComboBox(self)
        self.definitions.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.definitions.setMinimumContentsLength(14)
        self.name = QLineEdit(self)
        self.name.setPlaceholderText("工作流名称")
        self.name.setAccessibleName("工作流名称")
        self.name.textEdited.connect(self.editor.rename_definition)
        self.status = StatusLabel(parent=self)
        self.status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.definition_error = QLabel(self)
        self.definition_error.setTextFormat(Qt.TextFormat.PlainText)
        self.definition_error.setWordWrap(True)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.pages = QStackedWidget(self)
        outer.addWidget(self.pages)
        self.empty_page = QWidget(self)
        empty_layout = QVBoxLayout(self.empty_page)
        empty_layout.addStretch()
        self.empty_new_button = QPushButton("新建工作流", self.empty_page)
        self.empty_new_button.setMinimumHeight(32)
        self.empty_new_button.clicked.connect(self._new)
        empty_layout.addWidget(
            self.empty_new_button, alignment=Qt.AlignmentFlag.AlignHCenter
        )
        empty_layout.addStretch()
        self.pages.addWidget(self.empty_page)
        self.content_page = QWidget(self)
        self.pages.addWidget(self.content_page)
        layout = QVBoxLayout(self.content_page)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        toolbar.addWidget(self.definitions, 1)
        for attribute, title, callback in (
            ("new_button", "新建工作流", self._new),
            ("save_button", "保存", self.save),
            ("duplicate_button", "另存副本", self._duplicate),
            ("delete_button", "删除", self._delete),
        ):
            button = QPushButton(title, self)
            button.setMinimumHeight(32)
            button.clicked.connect(callback)
            setattr(self, attribute, button)
            toolbar.addWidget(button)
        toolbar.addStretch()
        layout.addLayout(toolbar)
        layout.addWidget(self.name)
        layout.addWidget(self.definition_error)
        layout.addWidget(self.editor, 1)
        actions = QHBoxLayout()
        actions.setSpacing(8)
        for attribute, title, callback in (
            ("run_button", "运行", self.run),
            ("cancel_button", "安全取消", self._cancel),
        ):
            button = QPushButton(title, self)
            button.setMinimumHeight(32)
            button.clicked.connect(callback)
            setattr(self, attribute, button)
            actions.addWidget(button, 1 if attribute == "run_button" else 0)
        layout.addLayout(actions)
        layout.addWidget(self.status)
        self.details = QPlainTextEdit(self)
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(88)
        self.details.setPlaceholderText(
            "完成后显示节点成功数量、失败详情及本次输出位置。"
        )
        layout.addWidget(self.details)
        report_row = QHBoxLayout()
        self.reports = QComboBox(self)
        self.reports.setEnabled(False)
        report_row.addWidget(self.reports, 1)
        self.open_report_button = QPushButton("打开 CSV 报告", self)
        self.open_report_button.setMinimumHeight(32)
        self.open_report_button.clicked.connect(self._open_report)
        report_row.addWidget(self.open_report_button)
        self.open_output_button = QPushButton("打开输出文件夹", self)
        self.open_output_button.setMinimumHeight(32)
        self.open_output_button.clicked.connect(self._open_output)
        report_row.addWidget(self.open_output_button)
        layout.addLayout(report_row)

        self.definitions.currentIndexChanged.connect(self._select_definition)
        self.editor.draft_changed.connect(self._sync_draft)
        self.editor.dirty_changed.connect(self._sync_draft)
        self.editor.save_requested.connect(self.save)
        tasks.event.connect(self._event)
        tasks.finished.connect(self._finished)
        self._refresh_definitions()
        first = next(
            (
                self.definitions.itemData(i)
                for i in range(self.definitions.count())
                if self.definitions.itemData(i) not in self._entry_errors
            ),
            None,
        )
        if first:
            self._load(first)
        self._sync_draft()

    def _dirty(self) -> bool:
        draft = self.editor.draft
        return draft is not None and (
            draft.id != self._persisted_id or self.editor.is_dirty()
        )

    def _sync_draft(self) -> None:
        draft = self.editor.draft
        name = draft.name if draft is not None else ""
        if self.name.text() != name:
            self.name.setText(name)
        self._sync_selection()
        self._update_controls()

    def _update_controls(self) -> None:
        draft = self.editor.draft
        editing = self.task_id is None
        has_draft = draft is not None
        self.pages.setCurrentWidget(
            self.empty_page
            if not has_draft and self.definitions.count() == 0
            else self.content_page
        )
        self.definitions.setVisible(self.definitions.count() > 0)
        self.definitions.setEnabled(editing)
        self.new_button.setEnabled(editing)
        for widget in (
            self.save_button,
            self.duplicate_button,
            self.delete_button,
            self.run_button,
            self.cancel_button,
            self.open_output_button,
            self.open_report_button,
            self.reports,
            self.details,
            self.name,
            self.editor,
        ):
            widget.setVisible(has_draft)
        self.name.setReadOnly(not editing)
        self.save_button.setEnabled(editing and self._dirty())
        self.duplicate_button.setEnabled(editing and has_draft)
        self.delete_button.setEnabled(editing and has_draft)
        self.run_button.setEnabled(editing and has_draft)
        task = (
            self.tasks.records.get(self.task_id) if self.task_id is not None else None
        )
        self.cancel_button.setEnabled(task is not None and task.state != "cancelling")
        self.status.setVisible(bool(self.status.text()))
        self.definition_error.setVisible(bool(self._definition_error))
        self.open_output_button.setEnabled(self._output_path is not None)
        self.open_report_button.setEnabled(self._report_path is not None)
        self.reports.setEnabled(self._report_path is not None)

    def _caption(self, definition: WorkflowDefinition) -> str:
        return (definition.name or "（未命名）") + (" *" if self._dirty() else "")

    def _sync_selection(self) -> None:
        draft = self.editor.draft
        with QSignalBlocker(self.definitions):
            row = self.definitions.findData(draft.id) if draft is not None else -1
            if row >= 0:
                self.definitions.setItemText(row, self._caption(draft))
            self.definitions.setCurrentIndex(row)

    def _refresh_definitions(self) -> None:
        self._definition_error = ""
        try:
            # glob 会屏蔽权限错误，先直接访问定义目录以显示真实错误。
            try:
                with os.scandir(self.store.directory):
                    pass
            except FileNotFoundError:
                pass  # 首次使用，保存时才创建。
            entries = self.store.list()
        except (OSError, ValueError, RuntimeError) as error:
            entries = []
            self._definition_error = (
                f"读取工作流列表失败 {self.store.directory}：{error}"
            )
        self.definition_error.setText(self._definition_error)
        self._entry_errors = {}
        draft = self.editor.draft
        with QSignalBlocker(self.definitions):
            self.definitions.clear()
            for entry in entries:
                caption = (
                    entry.name if entry.error is None else f"读取错误 · {entry.id}"
                )
                self.definitions.addItem(caption, entry.id)
                if entry.error is not None:
                    self._entry_errors[entry.id] = entry.error
            if draft is not None and self.definitions.findData(draft.id) < 0:
                self.definitions.addItem(self._caption(draft), draft.id)
        self._sync_selection()
        self._update_controls()

    def _install(
        self, definition: WorkflowDefinition | None, *, persisted: bool
    ) -> None:
        self._persisted_id = (
            definition.id if definition is not None and persisted else None
        )
        self._output_path = self._report_path = None
        self.details.clear()
        self.status.clear()
        self.reports.clear()
        self.editor.set_definition(definition)
        self._refresh_definitions()

    def _load(self, definition_id: str) -> None:
        try:
            definition = self.store.load(definition_id)
        except (OSError, ValueError, RuntimeError) as error:
            _message(self, "读取工作流失败", str(error))
        else:
            self._install(definition, persisted=True)

    def _select_definition(self) -> None:
        definition_id = self.definitions.currentData()
        current = self.editor.draft
        if definition_id is None or (
            current is not None and current.id == definition_id
        ):
            return
        self._sync_selection()
        if self.task_id is not None:
            return
        if definition_id in self._entry_errors:
            _message(self, "读取工作流失败", self._entry_errors[definition_id])
        elif self.confirm_leave():
            self._load(definition_id)

    def confirm_leave(self) -> bool:
        """关闭主窗口或更换/删除当前定义前处理未保存改动。"""
        if not self._dirty():
            return True
        box = QMessageBox(
            QMessageBox.Icon.Question,
            "未保存的工作流",
            "保存当前工作流的修改？",
            parent=self,
        )
        save = box.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("丢弃", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() == discard or (
            box.clickedButton() == save and self.save()
        )

    def _new(self) -> None:
        if self.task_id is None and self.confirm_leave():
            self._install(new_definition("新建工作流", self.config), persisted=False)
            self.name.setFocus()
            self.name.selectAll()

    def save(self) -> bool:
        if self.task_id is not None or self.editor.draft is None:
            return False
        try:
            definition = self.editor.snapshot()
            create = definition.id != self._persisted_id
            try:
                self.store.save(definition, create=create)
            except WorkflowNameConflictError as conflict:
                if not _confirm(
                    self,
                    "覆盖同名工作流",
                    f"工作流文件已存在：\n{conflict.path}\n\n覆盖该工作流定义？"
                    "不会改动输入或已生成的结果。",
                    "覆盖定义",
                ):
                    return False
                self.store.save(definition, create=create, overwrite=conflict)
        except (OSError, ValueError, RuntimeError) as error:
            _message(self, "保存工作流失败", str(error))
            return False
        self._persisted_id = definition.id
        self.editor.mark_clean()
        self._refresh_definitions()
        return True

    def _duplicate(self) -> None:
        draft = self.editor.draft
        if self.task_id is not None or draft is None:
            return
        name, accepted = QInputDialog.getText(
            self, "另存工作流副本", "副本名称：", text=f"{draft.name} 副本"
        )
        if not accepted:
            return
        try:
            definition = self.editor.snapshot()
            try:
                duplicate = self.store.duplicate(definition, name.strip())
            except WorkflowNameConflictError as conflict:
                if not _confirm(
                    self,
                    "覆盖同名工作流",
                    f"工作流文件已存在：\n{conflict.path}\n\n用副本覆盖该工作流定义？"
                    "不会改动输入或已生成的结果。",
                    "覆盖定义",
                ):
                    return
                duplicate = self.store.duplicate(
                    definition, name.strip(), overwrite=conflict
                )
        except (OSError, ValueError, RuntimeError) as error:
            _message(self, "另存副本失败", str(error))
        else:
            self._install(duplicate, persisted=True)

    def _delete(self) -> None:
        draft = self.editor.draft
        if self.task_id is not None or draft is None or not self.confirm_leave():
            return
        if not _confirm(
            self,
            "删除工作流",
            f"删除“{draft.name}”的定义？不会删除输入或已生成的结果和报告。",
            "删除定义",
        ):
            return
        if draft.id == self._persisted_id:
            try:
                self.store.delete(draft.id)
            except (OSError, ValueError, RuntimeError) as error:
                _message(self, "删除工作流失败", str(error))
                return
        self._install(None, persisted=False)

    def _show_issues(
        self, definition: WorkflowDefinition, issues: list[ValidationIssue]
    ) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("工作流无法运行")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("请修正以下问题，再重新运行。", dialog))
        rows = QListWidget(dialog)
        rows.setWordWrap(True)
        labels = {
            node.id: f"{i}. {TITLES[node.kind]}"
            for i, node in enumerate(definition.nodes, 1)
        }
        for issue in issues:
            prefix = labels.get(issue.node_id, "工作流")
            rows.addItem(f"{prefix} · {issue.field}：{issue.message}")
        rows.setCurrentRow(
            next((i for i, issue in enumerate(issues) if issue.node_id), 0)
        )
        layout.addWidget(rows)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dialog)
        buttons.addButton("定位问题", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        rows.itemDoubleClicked.connect(dialog.accept)
        layout.addWidget(buttons)
        dialog.resize(580, 260)
        dialog.exec()
        row = rows.currentRow()
        dialog.deleteLater()
        if row >= 0:
            issue = issues[row]
            if issue.node_id is not None:
                self.editor.select_node(issue.node_id, issue.field)
            elif issue.field == "definition" and not definition.name.strip():
                self.name.setFocus()

    def run(self) -> None:
        if self.task_id is not None or self.editor.draft is None:
            return
        try:
            definition = self.editor.snapshot()
            issues = self.runner.validate(definition)
        except (OSError, ValueError, RuntimeError) as error:
            _message(self, "工作流无法运行", str(error))
            if not self.name.text().strip():
                self.name.setFocus()
            return
        if issues:
            self._show_issues(definition, issues)
            return
        if not _confirm(self, "确认运行工作流", _run_summary(definition), "运行"):
            return
        runner = self.runner

        def work(control, emit):
            return runner.run(definition, control=control, emit=emit)

        resources = ExitStack()
        try:
            model_ids = tuple(
                dict.fromkeys(
                    node.params[field]
                    for node in definition.nodes
                    if node.kind == "upscale"
                    for field in ("bw_model", "color_model")
                    if node.params[field] != "none"
                )
            )
            if model_ids:
                store = ModelStore(self.config.config_dir)
                models = store.catalog()
                include_cli = any(
                    node.kind == "upscale"
                    and node.params["device"] != "cpu"
                    and any(
                        node.params[field] != "none"
                        and models[node.params[field]].runtime == "onnx"
                        for field in ("bw_model", "color_model")
                    )
                    for node in definition.nodes
                )
                resources.enter_context(store.lease(model_ids, include_cli=include_cli))
            self.task_id = self.tasks.submit(work, title="工作流", show_in_tasks=True)
            self._upscale_lease = resources
        except (OSError, ValueError, RuntimeError) as error:
            resources.close()
            _message(self, "提交工作流失败", str(error))
            return
        self._output_path = self._report_path = None
        self.details.clear()
        self.reports.clear()
        self.editor.set_locked(True)
        self._node_states = {node.id: "pending" for node in definition.nodes}
        for node_id, state in self._node_states.items():
            self.editor.set_node_state(node_id, state)
        self.status.setText(self.tasks.records[self.task_id].message)
        self._update_controls()

    def _cancel(self) -> None:
        task_id = self.task_id
        if task_id is None or not confirm_cancel(
            self,
            "工作流",
            "将停止运行，并删除本次尚未完成的结果。"
            "如果正在处理图片、解压或打包，可能需要稍等片刻。",
        ):
            return
        if self.task_id == task_id:
            self.tasks.cancel(task_id)

    def _open_output(self) -> None:
        self._open_artifact(self._output_path)

    def _open_report(self) -> None:
        self._open_artifact(self._report_path)

    def _open_artifact(self, path: Path | None) -> None:
        if path is None:
            return
        try:
            if not path.exists() or not open_path(path):
                raise OSError(f"无法打开：{path}")
        except (OSError, ValueError, RuntimeError) as error:
            _message(self, "打开工作流产物失败", str(error))

    def _event(self, event: TaskEvent) -> None:
        if event.task_id != self.task_id:
            return
        record = self.tasks.records[event.task_id]
        if record.state not in TERMINAL:
            if record.state == "cancelling":
                self.status.setText("正在取消工作流……")
            elif event.kind != "state" or event.payload != "cancelling":
                self.status.setText(event.message)
            if (
                event.kind == "state"
                and isinstance(event.payload, str)
                and event.payload in _NODE_STATES
                and event.node_id in self._node_states
            ):
                self._node_states[event.node_id] = event.payload
                self.editor.set_node_state(event.node_id, event.payload)
        self._update_controls()

    def _finished(self, task_id: str, result: OperationResult | RunResult) -> None:
        if task_id != self.task_id:
            return
        self.task_id = None
        if self._upscale_lease is not None:
            self._upscale_lease.close()
            self._upscale_lease = None
        self.editor.set_locked(False)
        for node_id, state in self._node_states.items():
            if state == "pending":
                self.editor.set_node_state(node_id, "skipped")
            elif state in {"running", "waiting_review"}:
                if result.status == "cancelled":
                    self.editor.set_node_state(node_id, "cancelled")
                elif result.status in {"failed", "partial"}:
                    self.editor.set_node_state(node_id, "failed")
        if isinstance(result, RunResult):
            self._output_path = result.output_path
            if (
                self._output_path is None
                and (result.recovery_path is not None or result.report_path.is_file())
                and result.report_path.parent.is_dir()
            ):
                self._output_path = result.report_path.parent
                self.open_output_button.setToolTip(
                    "本次未发布结果；打开报告及恢复副本所在目录"
                )
            else:
                self.open_output_button.setToolTip("打开本次已发布的结果目录")
            self._report_path = (
                result.report_path if result.report_path.is_file() else None
            )
        self.status.setText(f"工作流：{_STATUS.get(result.status, result.status)}")
        details = []
        if isinstance(result, RunResult):
            nodes = self.editor.draft.nodes if self.editor.draft is not None else []
            for index, node in enumerate(nodes, 1):
                outcome = result.node_results.get(node.id)
                if outcome is not None:
                    details.append(
                        f"{index}. {TITLES[node.kind]}：{format_operation_result(outcome)}"
                    )
            if result.recovery_path is not None:
                details.append(f"恢复目录：{result.recovery_path}")
        else:
            details.append(format_operation_result(result))
        details.extend(
            f"问题：{issue.path}：{issue.message}"
            if issue.path
            else f"问题：{issue.message}"
            for issue in result.issues
        )
        if self._output_path is not None:
            details.append(f"输出目录：{self._output_path}")
        if self._report_path is not None:
            details.append(f"CSV 报告：{self._report_path}")
            self.reports.addItem(str(self._report_path), str(self._report_path))
        self.details.setPlainText("\n".join(details))
        self._update_controls()
