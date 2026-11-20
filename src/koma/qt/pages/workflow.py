"""工作流定义生命周期、运行确认和持久化运行历史。"""

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from natsort import natsorted
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from koma.config import GlobalConfig
from koma.core.task import OperationResult, RunResult, TaskEvent
from koma.core.workflow.model import (
    ValidationIssue,
    WorkflowDefinition,
    new_definition,
    validate_id,
)
from koma.core.workflow.runner import WorkflowRunner
from koma.core.workflow.store import WorkflowStore
from koma.qt.tasks import TERMINAL, TaskManager
from koma.qt.widgets import open_path, reveal_path
from koma.qt.workflow.editor import TITLES, WorkflowEditor

_STATUS = {
    "running": "运行中",
    "waiting_review": "等待审核",
    "publishing": "正在发布",
    "succeeded": "成功",
    "partial": "部分失败",
    "failed": "失败",
    "cancelled": "已取消",
    "interrupted": "中断",
}
_IN_PROGRESS = {"running", "waiting_review", "publishing"}
_NODE_STATES = {
    "pending",
    "running",
    "waiting_review",
    "succeeded",
    "failed",
    "cancelled",
    "skipped",
}


def _run_root(value: object) -> Path:
    if not isinstance(value, str):
        raise ValueError("运行目录必须为绝对路径")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts or "\x00" in value:
        raise ValueError(f"运行目录必须为不含上级跳转的绝对路径：{value}")
    for part in (path, *path.parents):
        if part.is_symlink() or part.is_junction():
            raise ValueError(f"运行目录不能经过链接：{part}")
    return path


def _artifact(root: Path, value: object) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError(f"无效的运行产物路径：{value!r}")
    relative, windows = Path(value), PureWindowsPath(value)
    if (
        not relative.parts
        or relative.anchor
        or windows.anchor
        or ".." in relative.parts
        or ".." in windows.parts
        or any(":" in part for part in windows.parts)
    ):
        raise ValueError(f"运行产物必须使用目录内相对路径：{value}")
    root = _run_root(str(root)).resolve(strict=True)
    resolved = (root / relative).resolve(strict=True)
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"运行产物路径越出运行目录：{value}")
    return resolved


def _read_record(path: Path, run_id: str) -> dict:
    _run_root(str(path))
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"运行记录不是普通文件：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int:
        raise ValueError("运行记录缺少有效的 schema_version")
    if data["schema_version"] != 1:
        raise ValueError(f"不支持的运行记录版本：{data['schema_version']}")
    if data.get("run_id") != run_id:
        raise ValueError("运行记录 ID 不一致")
    status = data.get("status")
    if not isinstance(status, str) or status not in _STATUS:
        raise ValueError(f"未知的运行状态：{status!r}")
    return data


@dataclass
class _HistoryEntry:
    label: str
    root: Path | None
    record: dict
    errors: list[str]


def _history_entry(
    index_path: Path, active: bool, observed: Path | None
) -> _HistoryEntry:
    errors = []
    run_id = index_path.stem
    index = local = None
    root = None
    try:
        index = _read_record(index_path, run_id)
        root = _run_root(index.get("run_dir"))
    except (OSError, ValueError, RuntimeError) as error:
        errors.append(f"索引 {index_path}：{error}")
    if root is None:
        root = observed
    elif observed is not None and observed != root:
        errors.append(f"索引运行目录与本次任务报告的目录不一致：{root}")
        root = observed
    if root is not None:
        local_path = root / "run.json"
        try:
            local = _read_record(local_path, run_id)
            if _run_root(local.get("run_dir")) != root:
                raise ValueError("本地记录的运行目录与实际目录不一致")
        except (OSError, ValueError, RuntimeError) as error:
            local = None
            errors.append(f"本地记录 {local_path}：{error}")
        if index is not None and local is not None and index != local:
            errors.append(
                f"索引与本地记录不一致（{index['status']} / {local['status']}）"
            )
    record = local or index or {}
    status = record.get("status")
    if status in _IN_PROGRESS and not active:
        errors.append("记录尚未结束，但当前进程没有该运行任务；不会自动恢复或重跑。")
    if errors:
        status = "interrupted" if record else None
    definition = record.get("definition")
    name = definition.get("name") if isinstance(definition, dict) else None
    started = record.get("started_at") or ""
    label = f"{_STATUS.get(status, '读取错误')} · {name or run_id}"
    if started:
        label = f"{started} · {label}"
    return _HistoryEntry(label, root, record, errors)


class _RunHistory(QGroupBox):
    def __init__(self, directory: Path, parent: QWidget) -> None:
        super().__init__("运行历史", parent)
        self.directory = directory
        self.active: dict[str, Path] = {}
        self.observed: dict[str, Path] = {}
        self.entries: dict[str, _HistoryEntry] = {}
        self.runs = QComboBox(self)
        self.runs.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.runs.setMinimumContentsLength(18)
        refresh = QPushButton("刷新", self)
        refresh.clicked.connect(lambda: self.refresh())
        self.reports = QComboBox(self)
        self.reports.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.reports.setMinimumContentsLength(12)
        self.open_result = QPushButton("打开结果", self)
        self.open_report = QPushButton("打开报告", self)
        self.open_recovery = QPushButton("定位恢复目录", self)
        self.open_result.clicked.connect(lambda: self._open(self._output))
        self.open_report.clicked.connect(lambda: self._open(self.reports.currentData()))
        self.open_recovery.clicked.connect(
            lambda: self._open(self._recovery, reveal=True)
        )
        self.runs.currentIndexChanged.connect(self._show_entry)
        self.reports.currentIndexChanged.connect(self._update_report_button)
        self.details = QPlainTextEdit(self)
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(80)
        layout = QVBoxLayout(self)
        runs = QHBoxLayout()
        runs.addWidget(self.runs, 1)
        runs.addWidget(refresh)
        layout.addLayout(runs)
        paths = QHBoxLayout()
        for widget in (self.open_result, self.open_recovery):
            paths.addWidget(widget)
        paths.addWidget(self.reports, 1)
        paths.addWidget(self.open_report)
        layout.addLayout(paths)
        layout.addWidget(self.details)
        self._output: str | None = None
        self._recovery: str | None = None
        self._directory_error = ""

    def refresh(self, preferred: str | None = None) -> None:
        previous = preferred or self.runs.currentData()
        self._directory_error = ""
        paths: dict[str, Path] = {}
        try:
            _run_root(str(self.directory))
            paths = {
                path.stem: path
                for path in self.directory.iterdir()
                if path.suffix == ".json"
            }
        except FileNotFoundError:
            pass  # 尚未运行时没有索引目录。
        except (OSError, ValueError, RuntimeError) as error:
            self._directory_error = f"读取运行索引目录失败 {self.directory}：{error}"
        for run_id in self.observed.keys() | self.active.keys():
            paths.setdefault(run_id, self.directory / f"{run_id}.json")
        self.entries = {
            run_id: _history_entry(
                path,
                run_id in self.active,
                self.active.get(run_id) or self.observed.get(run_id),
            )
            for run_id, path in paths.items()
        }
        with QSignalBlocker(self.runs):
            self.runs.clear()
            for run_id in natsorted(
                self.entries, key=lambda key: self.entries[key].label, reverse=True
            ):
                self.runs.addItem(self.entries[run_id].label, run_id)
            row = self.runs.findData(previous) if previous else -1
            if row >= 0:
                self.runs.setCurrentIndex(row)
        self._show_entry()

    def has_history(self) -> bool:
        return bool(self.entries or self._directory_error)

    def _show_entry(self) -> None:
        entry = self.entries.get(self.runs.currentData())
        details = [self._directory_error] if self._directory_error else []
        self._output = self._recovery = None
        with QSignalBlocker(self.reports):
            self.reports.clear()
            if entry is not None:
                details.extend(entry.errors)
                if entry.root is not None:
                    self._show_artifacts(entry, details)
                issues = entry.record.get("issues")
                if isinstance(issues, list):
                    for issue in issues:
                        if isinstance(issue, dict) and issue.get("message"):
                            path = issue.get("path")
                            details.append(
                                f"{path}：{issue['message']}"
                                if path
                                else str(issue["message"])
                            )
        self.open_result.setEnabled(self._output is not None)
        self.open_recovery.setEnabled(self._recovery is not None)
        self._update_report_button()
        self.details.setPlainText("\n".join(details) if details else "暂无运行记录")

    def _show_artifacts(self, entry: _HistoryEntry, details: list[str]) -> None:
        root, record = entry.root, entry.record
        assert root is not None
        details.append(f"运行目录：{root}")
        has_result = False
        try:
            _run_root(str(root))
            (root / "result").stat()
            has_result = True
            details.append("实际 result：存在（不代表运行成功）")
        except FileNotFoundError:
            details.append("实际 result：不存在")
        except (OSError, ValueError) as error:
            details.append(f"无法检查实际 result：{error}")

        def checked(value: object, label: str, *, directory: bool = False) -> bool:
            try:
                path = _artifact(root, value)
                mode = path.stat().st_mode
                if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
                    raise ValueError(f"产物类型不正确：{path}")
            except (OSError, ValueError, RuntimeError) as error:
                details.append(f"{label}：{error}")
                return False
            return True

        output = record.get("output_path")
        if output is None and has_result:
            # 发布后写记录失败也可能已存在 result；与记录状态分开验证。
            output = "result"
        if output is not None and checked(output, "结果", directory=True):
            self._output = output
        recovery = record.get("recovery_path")
        if recovery is not None and checked(recovery, "恢复目录", directory=True):
            self._recovery = recovery
        if checked("run.json", "运行报告"):
            self.reports.addItem("run.json — 运行报告", "run.json")
        seen = {"run.json"}
        nodes = record.get("nodes")
        for node in nodes if isinstance(nodes, list) else ():
            reports = node.get("report_paths") if isinstance(node, dict) else None
            if not isinstance(reports, list):
                continue
            for value in reports:
                if not checked(value, "节点报告") or value in seen:
                    continue
                seen.add(value)
                label = TITLES.get(str(node.get("kind")), "节点")
                self.reports.addItem(f"{label} — {value}", value)

    def _update_report_button(self) -> None:
        self.open_report.setEnabled(self.reports.currentIndex() >= 0)

    def _open(self, value: str | None, *, reveal: bool = False) -> None:
        entry = self.entries.get(self.runs.currentData())
        if value is None or entry is None or entry.root is None:
            return
        try:
            path = _artifact(entry.root, value)
            if not (reveal_path if reveal else open_path)(path):
                raise OSError(f"桌面服务无法打开：{path}")
        except (OSError, ValueError, RuntimeError) as error:
            _message(self, "打开运行产物失败", str(error))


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
    auto = [
        str(i)
        for i, node in enumerate(nodes, 1)
        if node.params.get("cleanup_policy") == "auto"
    ]
    newest = [
        str(i)
        for i, node in enumerate(nodes, 1)
        if node.params.get("policy") == "keep_newest"
    ]
    summary = [
        f"输入：{nodes[0].params['path']}",
        f"输出父目录：{nodes[-1].params['parent_dir']}",
        f"执行顺序：{chain}",
        f"自动清理：步骤 {', '.join(auto)} 不经审核即清理副本。"
        if auto
        else "自动清理：未启用",
        f"自动查重：步骤 {', '.join(newest)} 每组仅保留最新项，旧项从副本中删除。"
        if newest
        else "自动查重（仅保留最新项）：未启用",
    ]
    if any(node.kind == "bind" for node in nodes):
        summary.append("合集装订只输出图片，舍弃副本中的文档、元数据等非图片内容。")
    if nodes[0].params["archive_mode"] == "extract":
        summary.append("输入归档将解包为副本目录，保留成员层级，不会递归展开内层归档。")
    summary.append(
        "\n操作仅作用于独立副本；结果发布到本次运行的新目录，不会改动输入或已有结果。"
    )
    return "\n".join(summary)


class WorkflowPage(QWidget):
    def __init__(
        self, config: GlobalConfig, tasks: TaskManager, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.tasks = tasks
        self.store = WorkflowStore(config.config_dir)
        self.runner = WorkflowRunner(config)
        self.editor = WorkflowEditor(config, self)
        self.task_id: str | None = None
        self._persisted_id: str | None = None
        self._run_id: str | None = None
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
        self.status = QLabel(self)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.definition_error = QLabel(self)
        self.definition_error.setTextFormat(Qt.TextFormat.PlainText)
        self.definition_error.setWordWrap(True)
        self.history = _RunHistory(self.store.config_dir / "runs", self)
        self.history_toggle = QPushButton("运行历史")
        self.history_toggle.setCheckable(True)
        self.history_toggle.toggled.connect(self._update_controls)

        layout = QVBoxLayout(self)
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
            ("run_button", "运行", self.run),
            ("cancel_button", "取消运行", self._cancel),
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
        status_row = QHBoxLayout()
        status_row.addWidget(self.status, 1)
        status_row.addWidget(self.history_toggle)
        layout.addLayout(status_row)
        layout.addWidget(self.history)
        layout.addStretch(0)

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
        self.history.refresh()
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
        self.definitions.setVisible(self.definitions.count() > 0)
        self.definitions.setEnabled(editing)
        self.new_button.setEnabled(editing)
        for widget in (
            self.save_button,
            self.duplicate_button,
            self.delete_button,
            self.run_button,
            self.cancel_button,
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
        self.history_toggle.setVisible(has_draft or self.history.has_history())
        self.history.setVisible(
            self.history_toggle.isVisible() and self.history_toggle.isChecked()
        )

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
            self.store.save(definition, create=definition.id != self._persisted_id)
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
            duplicate = self.store.duplicate(self.editor.snapshot(), name.strip())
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
            f"删除“{draft.name}”的定义？不会删除输入、运行记录或结果。",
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

        try:
            self.task_id = self.tasks.submit(work)
        except RuntimeError as error:
            _message(self, "提交工作流失败", str(error))
            return
        self.editor.set_locked(True)
        self._node_states = {node.id: "pending" for node in definition.nodes}
        for node_id, state in self._node_states.items():
            self.editor.set_node_state(node_id, state)
        self.status.setText(self.tasks.records[self.task_id].message)
        self._update_controls()

    def _cancel(self) -> None:
        if self.task_id is not None:
            self.tasks.cancel(self.task_id)

    def _event(self, event: TaskEvent) -> None:
        if event.task_id != self.task_id:
            return
        record = self.tasks.records[event.task_id]
        if record.state not in TERMINAL:
            if record.state != "cancelling" or (
                event.kind == "state" and event.payload == "cancelling"
            ):
                self.status.setText(event.message)
            if (
                event.kind == "state"
                and isinstance(event.payload, str)
                and event.payload in _NODE_STATES
                and event.node_id in self._node_states
            ):
                self._node_states[event.node_id] = event.payload
                self.editor.set_node_state(event.node_id, event.payload)
        if event.kind == "progress" and isinstance(event.payload, dict):
            run_id = event.payload.get("run_id")
            if isinstance(run_id, str) and run_id and run_id != self._run_id:
                try:
                    validate_id(run_id)
                    root = _run_root(event.payload.get("run_dir"))
                except (OSError, ValueError, RuntimeError) as error:
                    self.status.setText(str(error))
                else:
                    self._run_id = run_id
                    self.history.active[run_id] = root
                    self.history.refresh(run_id)
        self._update_controls()

    def _finished(self, task_id: str, result: OperationResult | RunResult) -> None:
        if task_id != self.task_id:
            return
        self.task_id = None
        self.editor.set_locked(False)
        for node_id, state in self._node_states.items():
            if state == "pending":
                self.editor.set_node_state(node_id, "skipped")
            elif state in {"running", "waiting_review"}:
                if result.status == "cancelled":
                    self.editor.set_node_state(node_id, "cancelled")
                elif result.status in {"failed", "partial"}:
                    self.editor.set_node_state(node_id, "failed")
        recent = self._run_id
        extra_error = ""
        if recent is not None:
            self.history.observed[recent] = self.history.active.pop(recent)
        self._run_id = None
        if isinstance(result, RunResult):
            recent = result.run_id
            # 如果本地记录先写成功而索引失败，仍可查看本次任务报告的真实目录。
            if (
                result.report_path.name == "run.json"
                and recent not in self.history.observed
            ):
                try:
                    validate_id(recent)
                    self.history.observed[recent] = _run_root(
                        str(result.report_path.parent)
                    )
                except (OSError, ValueError, RuntimeError) as error:
                    extra_error = str(error)
        self.history.refresh(recent)
        status = f"工作流：{_STATUS.get(result.status, result.status)}"
        if result.issues:
            messages = [
                f"{issue.path}：{issue.message}" if issue.path else issue.message
                for issue in result.issues
            ]
            status += f" · {messages[0]}"
            if len(messages) > 1:
                status += f"（共 {len(messages)} 项，详见任务日志）"
        if extra_error:
            status += f" · {extra_error}"
        self.status.setText(status)
        self._update_controls()
