"""高清化资源管理、内容坐标同步对照及只读固定预览窗口。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from PySide6.QtCore import (
    QObject,
    QPointF,
    QRectF,
    QRunnable,
    QSignalBlocker,
    Qt,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import QDesktopServices, QImage, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from koma.core.operation_models import DENOISE_MODELS
from koma.core.results import Status, format_size
from koma.core.upscale.catalog import relative_path
from koma.core.upscale.runtime import CliUpdate
from koma.ui.forms import upscale_model_label
from koma.ui.preview import _PREVIEW_POOL, decode_image, decode_result_image
from koma.ui.widgets import confirm_cancel
from koma.utils import logger

if TYPE_CHECKING:
    from koma.core.task import OperationResult, TaskEvent
    from koma.core.upscale.models import ModelStore
    from koma.core.upscale.preview import PreviewPage, PreviewSnapshot
    from koma.ui.tasks import TaskManager

__all__ = ["CompareSurface", "ModelManagerDialog", "PreviewComparisonWindow"]

_STATES = {
    "not_installed": "未安装",
    "downloading": "下载中",
    "verifying": "校验中",
    "ready": "已就绪",
    "broken": "安装损坏",
    "in_use": "使用中",
    "unsupported": "当前环境不支持",
    "failed": "失败",
}
_TERMINAL = {
    "succeeded": "已完成",
    "partial": "部分完成",
    "failed": "失败",
    "cancelled": "已取消",
}


def _label(text: str = "", parent: QWidget | None = None) -> QLabel:
    label = QLabel(text, parent)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class ModelManagerDialog(QDialog):
    """管理模型权重与共享运行库，手动安装分别展示下载包和目标目录。"""

    _models_changed = Signal()

    def __init__(
        self,
        store: ModelStore,
        tasks: TaskManager,
        on_changed: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.store = store
        self.tasks = tasks
        self._on_changed = on_changed
        self.task_id: str | None = None
        self._operation_model: str | None = None
        self._operation = ""
        self._operation_title = ""
        self._cancelling = False
        self._submitting = False
        self._submission_events: list[TaskEvent] = []
        self._submission_results: list[tuple[str, OperationResult]] = []
        self._work_started = Event()
        self._download_dialog: QDialog | None = None
        self._cli_update: CliUpdate | None = None
        self._update_message = ""
        self.setWindowTitle("高清化模型管理")
        self.setModal(False)
        self.resize(920, 650)

        self.models = QListWidget(self)
        self.models.setMinimumWidth(230)
        self.details = QPlainTextEdit(self)
        self.details.setReadOnly(True)
        self.details.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self.models)
        splitter.addWidget(self.details)
        splitter.setStretchFactor(1, 1)

        self.install_button = QPushButton("下载安装", self)
        self.update_button = QPushButton("检查更新", self)
        self.browser_button = QPushButton("浏览器下载", self)
        self.open_location_button = QPushButton("打开模型位置", self)
        self.refresh_button = QPushButton("刷新状态", self)
        self.remove_button = QPushButton("删除模型", self)
        self.cancel_button = QPushButton("取消下载", self)
        self.close_button = QPushButton("关闭", self)
        buttons = QHBoxLayout()
        for button in (
            self.install_button,
            self.update_button,
            self.browser_button,
            self.open_location_button,
            self.refresh_button,
            self.remove_button,
            self.cancel_button,
            self.close_button,
        ):
            button.setAutoDefault(False)
            buttons.addWidget(button)
        self.status = _label("选择模型或运行库查看文件名和安装状态。", self)
        self.progress = QProgressBar(self)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout = QVBoxLayout(self)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        layout.addLayout(buttons)

        self.models.currentRowChanged.connect(self._selection_changed)
        self.install_button.clicked.connect(self._install)
        self.update_button.clicked.connect(self._update_runtime)
        self.browser_button.clicked.connect(self._browser_download)
        self.open_location_button.clicked.connect(self._open_location)
        self.refresh_button.clicked.connect(self._refresh_status)
        self.remove_button.clicked.connect(self._remove)
        self.cancel_button.clicked.connect(self._cancel)
        self.close_button.clicked.connect(self.close)
        self._models_changed.connect(
            self._deliver_changed, Qt.ConnectionType.QueuedConnection
        )
        tasks.event.connect(self._task_event)
        tasks.finished.connect(self._task_finished)
        self.refresh()

    @property
    def selected_model_id(self) -> str | None:
        item = self.models.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    @property
    def busy(self) -> bool:
        return self._submitting or self.task_id is not None

    @Slot()
    def _deliver_changed(self) -> None:
        self._on_changed()

    @Slot()
    def _refresh_status(self) -> None:
        self._cli_update = None
        self._update_message = ""
        self.refresh()
        self._models_changed.emit()

    @Slot()
    def refresh(self) -> None:
        selected = self.selected_model_id
        self._catalog = dict(self.store.catalog())
        self._statuses = {
            model_id: self.store.status(model_id) for model_id in self._catalog
        }
        self._cli_runtime = self.store.cli_runtime
        self._cli_model = self._cli_runtime.model
        self._cli_supported = self._cli_runtime.supported
        self._cli_status = self._cli_runtime.status()
        if self._cli_update is not None and (
            self._cli_update.current_revision != self._cli_model.revision
        ):
            self._cli_update = None
        self._catalog[self._cli_model.id] = self._cli_model
        self._statuses[self._cli_model.id] = self._cli_status
        groups: dict[str, list[str]] = {}
        for model_id, model in self._catalog.items():
            groups.setdefault(model.package_id or model_id, []).append(model_id)
        self._groups = {ids[0]: tuple(ids) for ids in groups.values()}
        with QSignalBlocker(self.models):
            self.models.clear()
            selected_row = 0
            category = ""
            for model_id in self._groups:
                model = self._catalog[model_id]
                group = "运行库" if model.runtime == "cli" else "模型"
                if group != category:
                    heading = QListWidgetItem(group)
                    heading.setFlags(Qt.ItemFlag.NoItemFlags)
                    self.models.addItem(heading)
                    category = group
                item = QListWidgetItem(model.package_name or model.display_name)
                item.setData(Qt.ItemDataRole.UserRole, model_id)
                row = self.models.count()
                self.models.addItem(item)
                if model_id == selected or selected_row == 0:
                    selected_row = row
            if self.models.count():
                self.models.setCurrentRow(selected_row)
        self._selection_changed()

    @staticmethod
    def _state_text(state: str) -> str:
        return {
            "not_installed": "未安装",
            "downloading": "下载中",
            "verifying": "校验中",
            "ready": "已安装",
            "broken": "缺少文件",
            "in_use": "使用中",
            "unsupported": "当前平台不支持",
            "failed": "缺少文件",
        }.get(state, "状态未知")

    def _selection_changed(self) -> None:
        model_id = self.selected_model_id
        if model_id is None:
            self.details.clear()
            self._update_buttons()
            return
        model = self._catalog[model_id]
        model_ids = self._groups[model_id]
        descriptions = []
        states = []
        files = []
        total_bytes = 0
        for member_id in model_ids:
            member_model = self._catalog[member_id]
            status = self._statuses[member_id]
            total_bytes += member_model.model_bytes
            prefix = f"{member_model.display_name}：" if len(model_ids) > 1 else ""
            descriptions.append(prefix + member_model.description)
            state = prefix + self._state_text(status.state)
            if status.state in {"broken", "failed"} and status.message:
                state += f"：{status.message}"
            states.append(state)
            if len(model_ids) > 1:
                files.append(f"{member_model.display_name} 权重")
            try:
                base = self._resource_path(member_id)
            except (OSError, ValueError):
                base = None
            for asset in member_model.assets:
                for member in asset.files:
                    if member.role in {"ignored", "license"}:
                        continue
                    relative = member_model.install_path(member.path)
                    package_relative = relative_path(member.path)
                    package_path = (
                        base / Path(*package_relative.split("/")) if base else None
                    )
                    flat_path = base / Path(*relative.split("/")) if base else None
                    display_path = relative
                    try:
                        if package_path and package_path.is_file():
                            path = package_path
                            display_path = package_relative
                        else:
                            path = flat_path
                        size = path.stat().st_size if path and path.is_file() else 0
                        exists = (
                            size == member.size_bytes
                            if member_model.runtime == "cli"
                            else size > 0
                        )
                    except OSError:
                        exists = False
                    files.append(
                        f"  {display_path}（{'已存在' if exists else '缺少'}）"
                    )
        component_details = ""
        if model.runtime == "onnx":
            component_details = (
                f"\n\n共享 GPU 运行库：{self._cli_model.display_name}\n"
                f"版本：{self._cli_model.revision}\n"
                f"状态：{self._state_text(self._cli_status.state)}\n"
                f"下载大小：{format_size(self._cli_runtime.download_bytes)}\n"
                f"运行库大小：{format_size(self._cli_runtime.installed_bytes)}\n"
                f"目录：{self._cli_runtime.root}"
            )
        is_runtime = model.runtime == "cli"
        size_label = "运行库大小" if is_runtime else "模型大小"
        files_label = "运行库文件" if is_runtime else "模型文件"
        try:
            location = str(self._resource_path(model_id))
        except (OSError, ValueError) as error:
            location = str(error)
        self.details.setPlainText(
            f"{model.package_name or model.display_name}\n\n"
            f"版本: {model.revision}\n"
            f"项目地址: {model.project_url or model.license_source}\n\n"
            + "\n".join(descriptions)
            + f"\n\n{size_label}: {format_size(total_bytes)}\n"
            + (f"下载大小: {format_size(model.download_bytes)}\n" if is_runtime else "")
            + "状态: "
            + "；".join(states)
            + f"\n目录: {location}"
            + component_details
            + f"\n\n{files_label}\n"
            + ("\n".join(files) if files else "  无")
        )
        self.open_location_button.setText(
            "打开运行库位置" if is_runtime else "打开模型位置"
        )
        self.remove_button.setText("删除运行库" if is_runtime else "删除模型")
        self.update_button.setVisible(is_runtime)
        self.install_button.setToolTip(
            "下载或修复当前版本的共享运行库，不修改模型权重；新版请点击检查更新。"
            if is_runtime
            else "下载固定官方模型并补齐 GPU 运行库；已有权重不会被覆盖。如需重装权重，请先删除模型。"
        )
        self._update_buttons()

    def _update_buttons(self) -> None:
        statuses = tuple(
            self._statuses[model_id]
            for model_id in self._groups.get(self.selected_model_id, ())
        )
        available = bool(statuses) and not self.busy
        occupied = any(
            status.state in {"in_use", "downloading", "verifying"}
            for status in statuses
        )
        model = self._catalog.get(self.selected_model_id)
        is_runtime = model is not None and model.runtime == "cli"
        needs_cli = (
            model is not None and model.runtime == "onnx" and self._cli_supported
        )
        cli_busy = self._cli_status.state in {"in_use", "downloading", "verifying"}
        self.install_button.setEnabled(
            available
            and not occupied
            and not (needs_cli and cli_busy)
            and (
                self._cli_supported
                if is_runtime
                else (
                    (
                        not all(status.state == "ready" for status in statuses)
                        or needs_cli
                    )
                    and all(
                        status.state not in {"unsupported", "broken"}
                        and not (
                            status.state == "failed"
                            and (
                                status.installed_weight_bytes
                                or status.installed_runtime_bytes
                            )
                        )
                        for status in statuses
                    )
                )
            )
        )
        self.update_button.setEnabled(
            available and is_runtime and self._cli_supported and not occupied
        )
        self.update_button.setText(
            "更新运行库" if self._cli_update is not None else "检查更新"
        )
        self.cancel_button.setText(
            "取消检查" if self._operation == "check_update" else "取消下载"
        )
        self.browser_button.setEnabled(available)
        self.open_location_button.setEnabled(available)
        self.refresh_button.setEnabled(not self.busy)
        self.remove_button.setEnabled(
            available
            and not occupied
            and any(
                status.state in {"ready", "broken", "failed"}
                or status.installed_weight_bytes > 0
                or status.installed_runtime_bytes > 0
                for status in statuses
            )
        )
        self.cancel_button.setEnabled(
            self.busy
            and self._operation in {"install", "check_update", "update"}
            and not self._cancelling
        )

    def _confirm(self, title: str, text: str) -> bool:
        answer = QMessageBox.question(
            self,
            title,
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    @Slot()
    def _install(self) -> None:
        if not self.install_button.isEnabled():
            return
        title = (
            "下载 GPU 运行库"
            if self.selected_model_id == self._cli_model.id
            else "下载高清化模型"
        )
        self._submit("install", title, self.selected_model_id)

    @Slot()
    def _update_runtime(self) -> None:
        if not self.update_button.isEnabled():
            return
        update = self._cli_update
        if update is None:
            self._update_message = ""
            self._submit("check_update", "检查 GPU 运行库更新", self._cli_model.id)
            return
        if self._confirm(
            "更新运行库",
            f"{update.current_revision} → {update.model.revision}\n"
            f"下载大小：{format_size(update.model.download_bytes)}\n"
            f"安装目录：{self._cli_runtime.root}\n\n"
            "更新 CLI 程序及其配套 DirectML 组件，不下载或修改模型权重。"
            "下载、校验或安装失败时保留当前版本；其他自定义文件保留。",
        ):
            self._submit("update", "更新 GPU 运行库", self._cli_model.id, update=update)

    @Slot()
    def _browser_download(self) -> None:
        if not self.browser_button.isEnabled():
            return
        model_id = self.selected_model_id
        model = self._catalog[model_id]
        sections = [(model.package_name or model.display_name, self._groups[model_id])]
        if model.runtime == "onnx":
            sections.append((self._cli_model.display_name, (self._cli_model.id,)))
        if self._download_dialog is not None:
            self._download_dialog.close()
            self._download_dialog.deleteLater()
        dialog = QDialog(self)
        self._download_dialog = dialog
        dialog.setWindowTitle("浏览器下载与手动安装")
        dialog.resize(780, 600)
        layout = QVBoxLayout(dialog)
        layout.addWidget(
            _label(
                "分别下载下列发布包，并解压到各自的目标目录；已安装的包无需重复下载。"
            )
        )
        scroll = QScrollArea(dialog)
        scroll.setWidgetResizable(True)
        content = QWidget()
        packages = QVBoxLayout(content)
        for title, model_ids in sections:
            resource_id = model_ids[0]
            try:
                location = self._resource_path(resource_id)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "无法读取安装目录", str(error))
                dialog.deleteLater()
                self._download_dialog = None
                return
            packages.addWidget(_label(title))
            path_label = _label(f"解压到：{location}")
            path_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            packages.addWidget(path_label)
            urls = dict.fromkeys(
                asset.url
                for member_id in model_ids
                for asset in self._catalog[member_id].assets
            )
            for url in urls:
                row = QHBoxLayout()
                row.addWidget(_label(QUrl(url).fileName()), 1)
                download = QPushButton("打开下载链接")
                download.setAutoDefault(False)
                download.clicked.connect(
                    lambda _checked=False, url=url: self._open_download_url(url)
                )
                row.addWidget(download)
                copy_link = QPushButton("复制下载链接")
                copy_link.setAutoDefault(False)
                copy_link.clicked.connect(
                    lambda _checked=False, url=url: QApplication.clipboard().setText(
                        url
                    )
                )
                row.addWidget(copy_link)
                packages.addLayout(row)
            open_folder = QPushButton("打开安装文件夹")
            open_folder.setAutoDefault(False)
            open_folder.clicked.connect(
                lambda _checked=False, resource_id=resource_id: (
                    self._open_resource_location(resource_id)
                )
            )
            packages.addWidget(open_folder)
            if resource_id == self._cli_model.id:
                packages.addWidget(
                    _label(
                        "CLI 程序包和 DirectML 组件包必须解压到上面的同一目录，不能放进模型目录。"
                        "mangajanai.exe、DirectML.dll 和 onnxruntime.dll 应直接位于该目录内，"
                        "不要额外套一层压缩包同名文件夹。"
                    )
                )
            else:
                packages.addWidget(_label("保留包内的官方文件名和目录结构。"))
        packages.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        close = QPushButton("关闭", dialog)
        close.clicked.connect(dialog.close)
        layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        dialog.show()

    def _open_download_url(self, url: str) -> None:
        if QDesktopServices.openUrl(QUrl(url)):
            logger.info("浏览器下载：已打开 %s", url)
        else:
            QMessageBox.warning(self, "无法打开浏览器", f"请手动打开下载链接：\n{url}")

    def _resource_path(self, model_id: str, *, create: bool = False) -> Path:
        if model_id == self._cli_model.id:
            return self._cli_runtime.model_path(create=create)
        return self.store.model_path(model_id, create=create)

    def _open_resource_location(self, model_id: str) -> None:
        try:
            location = self._resource_path(model_id, create=True)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "无法打开安装目录", str(error))
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(location))):
            self.status.setText(f"目录：\n{location}")
        else:
            QMessageBox.warning(self, "无法打开安装目录", str(location))

    @Slot()
    def _open_location(self) -> None:
        if not self.open_location_button.isEnabled():
            return
        self._open_resource_location(self.selected_model_id)
        self._selection_changed()

    @Slot()
    def _remove(self) -> None:
        if not self.remove_button.isEnabled():
            return
        model_id = self.selected_model_id
        model = self._catalog[model_id]
        location = self._resource_path(model_id)
        if model.runtime == "cli":
            title = "删除运行库"
            message = (
                f"删除 {model.display_name}（{model.revision}）？\n{location}\n"
                "包括目录中自行放入的文件。模型权重保留；MangaJaNai 与 IllustrationJaNai "
                "将暂时不能使用 GPU，重新安装运行库后恢复。CPU 不受影响。"
            )
            task_title = "删除 GPU 运行库"
        else:
            title = "删除模型"
            message = (
                f"删除 {model.package_name or model.display_name} 的共享模型文件夹？\n{location}\n"
                "包括自行放入的文件；当前模型设置将保留，不会自动替换为其他模型。"
            )
            task_title = "删除高清化模型"
        if self._confirm(title, message):
            self._submit("remove", task_title, model_id)

    def _submit(
        self,
        operation: str,
        title: str,
        model_id: str,
        *,
        force: bool = False,
        update: CliUpdate | None = None,
    ) -> None:
        if self.busy:
            return
        store = self.store
        notify = self._models_changed
        model = self._catalog[model_id]
        if update is not None:
            model = update.model
        task_title = (
            f"{title}：{model.package_name or model.display_name}（{model.revision}）"
        )
        started = Event()
        runtime = self._cli_runtime if model.runtime == "cli" else None

        def work(control, emit):
            started.set()
            try:
                control.checkpoint()
                if runtime is not None:
                    if operation == "check_update":
                        return runtime.check_update(control, emit)
                    if operation == "update":
                        assert update is not None
                        return runtime.update(update, control, emit)
                    if operation == "install":
                        return runtime.install(control, emit)
                    return runtime.remove(control, emit)
                if operation == "install":
                    return store.install(model_id, control, emit, force=force)
                return store.remove(model_id, control, emit)
            finally:
                notify.emit()

        self._work_started = started
        self._submitting = True
        self._cancelling = False
        self._operation = operation
        self._operation_title = task_title
        self._operation_model = model_id
        self.status.setText(f"{task_title}：已排队。")
        self.progress.setRange(0, 0)
        self.progress.setFormat("%p%")
        self._update_buttons()
        try:
            self.task_id = self.tasks.submit(
                work, title=task_title, show_in_tasks=False
            )
        except Exception as error:
            logger.error("%s：无法提交任务：%s", task_title, error)
            self.status.setText(f"无法提交任务：{error}")
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self._operation = ""
            self._operation_title = ""
            self._operation_model = None
        finally:
            self._submitting = False
        events, self._submission_events = self._submission_events, []
        results, self._submission_results = self._submission_results, []
        for event in events:
            self._task_event(event)
        for task_id, result in results:
            self._task_finished(task_id, result)
        self._update_buttons()

    @Slot()
    def _cancel(self) -> None:
        task_id = self.task_id
        if task_id is None or self._cancelling:
            return
        if not confirm_cancel(self, self._operation_title) or self.task_id != task_id:
            return
        self._cancelling = True
        self.status.setText("正在安全取消操作。")
        logger.info("%s：正在安全取消操作", self._operation_title)
        self._update_buttons()
        self.tasks.cancel(task_id)

    @Slot(object)
    def _task_event(self, event: TaskEvent) -> None:
        if self._submitting:
            self._submission_events.append(event)
            return
        if self.task_id is None or event.task_id != self.task_id:
            return
        if event.kind == "state" and event.payload == "cancelling":
            self._cancelling = True
            self.status.setText("正在安全取消操作。")
            self._update_buttons()
        if (
            self._cancelling
            or event.kind == "result"
            or (event.kind == "state" and event.payload in _TERMINAL)
        ):
            return
        if event.kind == "runtime_update":
            self._cli_update = (
                event.payload if isinstance(event.payload, CliUpdate) else None
            )
            self._update_message = event.message
        elif event.kind != "download":
            logger.info("%s：%s", self._operation_title, event.message)
        self.status.setText(event.message)
        if event.total is not None and event.total > 0:
            self.progress.setRange(0, 1000)
            self.progress.setValue(
                min(1000, max(0, round(event.current / event.total * 1000)))
            )
        else:
            self.progress.setRange(0, 0)

    @Slot(str, object)
    def _task_finished(self, task_id: str, result: OperationResult) -> None:
        if self._submitting:
            self._submission_results.append((task_id, result))
            return
        if task_id == self.task_id:
            operation = self._operation
            self.task_id = None
            self._operation = ""
            self._operation_model = None
            self._cancelling = False
            message = _TERMINAL.get(result.status, "操作已结束")
            if operation == "check_update":
                if result.status == "succeeded":
                    message = self._update_message or "检查更新已完成。"
                    if self._cli_update is not None:
                        message += "；点击“更新运行库”下载安装。"
                else:
                    self._cli_update = None
            elif operation == "update" and result.status == "succeeded":
                self._cli_update = None
                message = f"运行库已更新至 {self._cli_runtime.model.revision}"
            if result.issues:
                message += "：" + "；".join(issue.message for issue in result.issues)
            log = (
                logger.error
                if result.status == "failed"
                else logger.warning
                if result.issues
                else logger.info
            )
            log("%s：%s", self._operation_title, message)
            self._operation_title = ""
            self.status.setText(message)
            self.progress.setRange(0, 1)
            self.progress.setValue(int(result.status == "succeeded"))
            self.progress.setFormat(_TERMINAL.get(result.status, "操作已结束"))
            if not self._work_started.is_set():
                self._models_changed.emit()
        self.refresh()


class _CompareCanvas(QWidget):
    """一套源坐标中心和缩放，原图 / 结果只在像素到源坐标比例上不同。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.original = QImage()
        self.result = QImage()
        self.result_scale = 1
        self.source_center = QPointF()
        self.zoom = 1.0  # 每个原图像素对应的逻辑显示像素数。
        self.mode = 0
        self.divider = 0.5
        self.fitted = True
        self._drag: QPointF | None = None
        self.setMinimumSize(180, 150)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def _panels(self) -> tuple[QRectF, QRectF]:
        rect = QRectF(self.rect())
        if self.mode == 1:
            half = rect.width() / 2
            return (
                QRectF(0, 0, half, rect.height()),
                QRectF(half, 0, half, rect.height()),
            )
        return rect, rect

    def source_at(self, position: QPointF) -> QPointF:
        left, right = self._panels()
        panel = right if self.mode == 1 and position.x() >= right.left() else left
        return self.source_center + (position - panel.center()) / self.zoom

    def fit_image(self) -> None:
        self.fitted = True
        if not self.original.isNull():
            panel, _ = self._panels()
            self.zoom = min(
                panel.width() / self.original.width(),
                panel.height() / self.original.height(),
            )
            self.source_center = QPointF(
                self.original.width() / 2, self.original.height() / 2
            )
        self.update()

    def actual_size(self) -> None:
        self.fitted = False
        self.zoom = float(self.result_scale)
        self.update()

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        if self.original.isNull():
            return
        before = self.source_at(anchor) if anchor is not None else None
        self.zoom = min(256.0, max(0.001, self.zoom * factor))
        if before is not None:
            self.source_center += before - self.source_at(anchor)
        self.fitted = False
        self.update()

    def _draw_image(
        self, painter: QPainter, image: QImage, panel: QRectF, scale: int
    ) -> None:
        if image.isNull():
            return
        painter.save()
        painter.setClipRect(panel, Qt.ClipOperation.IntersectClip)
        painter.translate(panel.center())
        painter.scale(self.zoom, self.zoom)
        painter.translate(-self.source_center)
        painter.drawImage(
            QRectF(0, 0, image.width() / scale, image.height() / scale), image
        )
        painter.restore()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self.original.isNull():
            painter.setPen(self.palette().text().color())
            painter.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter, "暂无可显示的图片"
            )
            return
        left, right = self._panels()
        if self.mode == 0:
            boundary = self.width() * self.divider
            painter.save()
            painter.setClipRect(QRectF(0, 0, boundary, self.height()))
            self._draw_image(painter, self.original, left, 1)
            painter.restore()
            painter.save()
            painter.setClipRect(
                QRectF(boundary, 0, self.width() - boundary, self.height())
            )
            self._draw_image(painter, self.result, right, self.result_scale)
            painter.restore()
            painter.setPen(self.palette().mid().color())
            painter.drawLine(QPointF(boundary, 0), QPointF(boundary, self.height()))
        elif self.mode == 1:
            self._draw_image(painter, self.original, left, 1)
            self._draw_image(painter, self.result, right, self.result_scale)
            painter.setPen(self.palette().mid().color())
            painter.drawLine(
                QPointF(right.left(), 0), QPointF(right.left(), self.height())
            )
        elif self.mode == 2:
            self._draw_image(painter, self.original, left, 1)
        else:
            self._draw_image(painter, self.result, right, self.result_scale)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta:
            self.zoom_by(1.25 if delta > 0 else 0.8, event.position())
            event.accept()
        else:
            event.ignore()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self.original.isNull():
            self._drag = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            self.source_center -= (event.position() - self._drag) / self.zoom
            self._drag = event.position()
            self.fitted = False
            self.update()
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.fitted:
            self.fit_image()


class CompareSurface(QWidget):
    """同内容范围的滑动分割 / 左右对照；100% 指结果原生像素 1:1。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.original_label = _label("原图", self)
        self.result_label = _label("原样保留", self)
        self.mode = QComboBox(self)
        self.mode.addItems(["滑动分割", "左右对照", "仅原图", "仅结果"])
        self.previous_button = QPushButton("上一张", self)
        self.next_button = QPushButton("下一张", self)
        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)
        self.fit_button = QPushButton("适应窗口", self)
        self.actual_button = QPushButton("100% 缩放", self)
        self.divider = QSlider(Qt.Orientation.Horizontal, self)
        self.divider.setRange(0, 100)
        self.divider.setValue(50)
        self.divider.setAccessibleName("原图与结果分割位置")
        self.canvas = _CompareCanvas(self)
        self.toolbar = QHBoxLayout()
        self._toolbar_actions = [
            self.previous_button,
            self.next_button,
            self.fit_button,
            self.actual_button,
        ]
        for button in self._toolbar_actions:
            button.setAutoDefault(False)
            self.toolbar.addWidget(button)
        self.toolbar.addStretch(1)
        self.toolbar.addWidget(self.mode)
        captions = QHBoxLayout()
        captions.addWidget(self.original_label, 1)
        captions.addWidget(self.result_label, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self.toolbar)
        layout.addLayout(captions)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.divider)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.divider.valueChanged.connect(self._divider_changed)
        self.fit_button.clicked.connect(self.fit_image)
        self.actual_button.clicked.connect(self.actual_size)
        self.set_images(QImage(), None, 1)

    def add_toolbar_action(self, widget: QWidget) -> None:
        if isinstance(widget, QPushButton):
            widget.setAutoDefault(False)
        self.toolbar.insertWidget(len(self._toolbar_actions), widget)
        self._toolbar_actions.append(widget)

    def set_images(self, original: QImage, result: QImage | None, scale: int) -> None:
        if type(scale) is not int or scale < 1:
            raise ValueError("对照倍率必须为正整数")
        self.canvas.original = QImage(original)
        self.canvas.result = QImage(result) if result is not None else QImage()
        self.canvas.result_scale = scale if not self.canvas.result.isNull() else 1
        self.original_label.setText(
            f"原图：{original.width()} × {original.height()} 像素"
            if not original.isNull()
            else "原图：尚未读取"
        )
        if not self.canvas.result.isNull():
            self.result_label.setText(
                f"结果：{result.width()} × {result.height()} 像素 · {scale}×"
            )
        else:
            self.result_label.setText("原样保留 · 实际倍率 1×（无模型结果）")
        enabled = not original.isNull()
        for control in (
            self.fit_button,
            self.actual_button,
            self.mode,
            self.divider,
        ):
            control.setEnabled(enabled)
        self.divider.setEnabled(enabled and self.mode.currentIndex() == 0)
        self.fit_image()

    def set_result_message(self, message: str) -> None:
        """失败 / 尚未生成与真正原样保留不同，供调用方补充实际页状态。"""
        if self.canvas.result.isNull():
            self.result_label.setText(message)

    @Slot()
    def fit_image(self) -> None:
        self.canvas.fit_image()

    @Slot()
    def actual_size(self) -> None:
        self.canvas.actual_size()

    @Slot(int)
    def _mode_changed(self, mode: int) -> None:
        self.canvas.mode = mode
        self.divider.setEnabled(mode == 0 and not self.canvas.original.isNull())
        if self.canvas.fitted:
            self.fit_image()
        else:
            self.canvas.update()

    @Slot(int)
    def _divider_changed(self, value: int) -> None:
        self.canvas.divider = value / 100
        self.canvas.update()


class _SnapshotOwner:
    """销毁、关闭及异常路径共享一个幂等的快照引用释放点。"""

    def __init__(self, snapshot: PreviewSnapshot | None = None) -> None:
        self.snapshot: PreviewSnapshot | None = snapshot.retain() if snapshot else None

    def close(self, *_args) -> None:
        snapshot, self.snapshot = self.snapshot, None
        if snapshot is not None:
            snapshot.close()


class _SnapshotDecodeSignals(QObject):
    completed = Signal(int, QImage, QImage, str)


class _SnapshotDecodeTask(QRunnable):
    """排队阶段就持有文件引用；后台只产生独立 QImage，不创建 QPixmap。"""

    def __init__(
        self, snapshot: PreviewSnapshot, page: PreviewPage, generation: int
    ) -> None:
        super().__init__()
        self.owner = _SnapshotOwner(snapshot)
        self.page = page
        self.generation = generation
        self.cancelled = Event()
        self.signals = _SnapshotDecodeSignals()

    def run(self) -> None:
        try:
            if self.cancelled.is_set():
                return
            original, _, original_message = decode_image(self.page.original_path)
            if self.cancelled.is_set():
                return
            result, result_message = QImage(), ""
            if self.page.exportable and self.page.result_path is not None:
                result, _, result_message = decode_result_image(
                    self.page.result_path, self.page.output_size
                )
            if not self.cancelled.is_set():
                self.signals.completed.emit(
                    self.generation,
                    original,
                    result,
                    "；".join(filter(None, (original_message, result_message))),
                )
        except Exception as error:
            if not self.cancelled.is_set():
                self.signals.completed.emit(
                    self.generation, QImage(), QImage(), f"无法读取对照图片：{error}"
                )
        finally:
            self.owner.close()


def _page_scale(page: PreviewPage) -> int:
    if not page.exportable or not page.input_size[0]:
        return 1
    return max(1, page.output_size[0] // page.input_size[0])


def _file_size_mb(path: Path | None) -> str:
    if path is None:
        return "—"
    try:
        size = path.stat().st_size
    except OSError:
        return "—"
    return f"{size / 1_000_000:.2f} MB"


def _page_details(
    page: PreviewPage | None, denoise_level: int | None, problem: str
) -> str:
    if page is None or page.status is Status.PENDING:
        model, size, duration = "等待生成", "—", "—"
    else:
        model = "不处理" if page.model_id == "none" else page.model_id
        if page.status in {Status.COPIED, Status.WARNING} and page.model_id != "none":
            model = "原样保留（未高清化）"
        elif page.model_id != "none":
            if denoise_level is not None:
                model += f" · 降噪：{'关' if denoise_level == -1 else denoise_level}"
            elif page.network:
                model += f" · 网络：{page.network}"
            model += f" · 权重：{page.weight_id or '无'}"
        size = (
            f"{page.input_size[0]} × {page.input_size[1]} → "
            f"{page.output_size[0]} × {page.output_size[1]}"
        )
        duration = f"{page.duration_ms / 1000:.3f}"
    original_size = _file_size_mb(page.original_path) if page is not None else "—"
    result_size = _file_size_mb(page.result_path) if page is not None else "—"
    if (
        page is not None
        and page.result_path is None
        and page.status in {Status.COPIED, Status.WARNING}
    ):
        result_size = original_size
    return (
        f"使用模型：{model}\n"
        f"尺寸：{size}\n"
        f"大小：{original_size} → {result_size}\n"
        f"耗时：{duration} 秒\n"
        f"问题：{problem or '无'}"
    )


class PreviewComparisonWindow(QDialog):
    """只读参数与结果；保存回调须在排队前自行 retain 其导出引用。"""

    def __init__(
        self,
        snapshot: PreviewSnapshot | None,
        on_save: Callable[[PreviewSnapshot, tuple[str, ...], bool], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._owner = _SnapshotOwner()
        self.snapshot: PreviewSnapshot | None = None
        self.destroyed.connect(self._owner.close)
        self._on_save = on_save
        self._generation = 0
        self._closed = False
        self._decode_task: _SnapshotDecodeTask | None = None
        self._status_message = "等待生成预览…"
        self._problem_message = ""
        self._decode_message = ""
        try:
            self._build_ui()
            if snapshot is not None:
                self.set_snapshot(snapshot)
        except Exception:
            self._release()
            raise

    @property
    def is_closed(self) -> bool:
        return self._closed

    def set_status(self, message: str) -> None:
        if self._closed:
            return
        self._status_message = message
        index = self.selector.currentIndex()
        if self.snapshot is None or (
            index >= 0 and self.snapshot.pages[index].status is Status.PENDING
        ):
            self.surface.set_result_message(message)

    def set_problem(self, message: str) -> None:
        if not self._closed:
            self._problem_message = message
            self._update_details()

    def _update_details(self) -> None:
        index = self.selector.currentIndex()
        page = None
        denoise_level = None
        if self.snapshot is not None and index >= 0:
            page = self.snapshot.pages[index]
            if page.model_id in DENOISE_MODELS:
                parameters = self.snapshot.parameters
                denoise_level = (
                    parameters.bw_denoise_level
                    if page.effective_type == "bw"
                    else parameters.color_denoise_level
                )
        messages: list[str] = []
        for text in (
            page.error if page is not None else "",
            self._decode_message,
            self._problem_message,
        ):
            for line in text.splitlines():
                message = line.strip()
                if not message or any(message in old for old in messages):
                    continue
                messages = [old for old in messages if old not in message]
                messages.append(message)
        self.details.setText(_page_details(page, denoise_level, "；".join(messages)))

    def _update_navigation(self) -> None:
        index = self.selector.currentIndex()
        self.surface.previous_button.setEnabled(index > 0)
        self.surface.next_button.setEnabled(0 <= index < self.selector.count() - 1)

    def _select_relative(self, offset: int) -> None:
        index = self.selector.currentIndex() + offset
        if 0 <= index < self.selector.count():
            self.selector.setCurrentIndex(index)

    def set_snapshot(self, snapshot: PreviewSnapshot) -> None:
        if self._closed:
            return
        retained = snapshot.retain()
        previous = self._owner.snapshot
        index = self.selector.currentIndex()
        selected = (
            previous.pages[index] if previous is not None and index >= 0 else None
        )
        self._owner.snapshot = retained
        self.snapshot = retained
        if previous is not None:
            previous.close()
        parameters = retained.parameters
        bw = upscale_model_label(parameters.bw_model, parameters.bw_denoise_level)
        color = upscale_model_label(
            parameters.color_model,
            parameters.color_denoise_level,
            parameters.color_network,
        )
        self.setWindowTitle(
            f"预览对比 — 黑白：{bw} / 彩色：{color} · {parameters.scale}×"
        )
        with QSignalBlocker(self.selector):
            self.selector.clear()
            for page in retained.pages:
                state = (
                    "等待生成"
                    if page.status is Status.PENDING
                    else "模型结果"
                    if page.exportable
                    else "无可导出模型结果"
                )
                self.selector.addItem(f"{page.label} · {state}", page.page_id)
            if selected is not None:
                index = self.selector.findData(selected.page_id)
                if index >= 0:
                    self.selector.setCurrentIndex(index)
        self.selector.setEnabled(bool(retained.pages))
        total = len(retained.pages)
        successful = len(retained.successful)
        self.save_all_button.setToolTip(
            f"仅导出 {successful}/{total} 页，不包含失败、未处理或尚未生成的页面。"
        )
        self.save_all_button.setText(f"保存本组（{successful}/{total} 页）")
        self.save_all_button.setEnabled(retained.complete and successful > 0)
        self._update_navigation()
        self._update_details()
        index = self.selector.currentIndex()
        if index < 0 or selected != retained.pages[index]:
            self._load_current()

    def _build_ui(self) -> None:
        self.setWindowTitle("预览对比 — 等待生成")
        self.setModal(False)
        self.resize(1080, 800)
        self.selector = QComboBox(self)
        self.selector.setEnabled(False)
        self.surface = CompareSurface(self)
        self.surface.set_result_message(self._status_message)
        self.details = _label(parent=self)
        self.save_current_button = QPushButton("保存当前页", self)
        self.save_current_button.setEnabled(False)
        self.save_all_button = QPushButton("保存本组", self)
        self.save_all_button.setEnabled(False)
        self.surface.add_toolbar_action(self.save_current_button)
        self.surface.add_toolbar_action(self.save_all_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.selector)
        layout.addWidget(self.surface, 1)
        layout.addWidget(self.details)
        self.selector.currentIndexChanged.connect(self._load_current)
        self.surface.previous_button.clicked.connect(lambda: self._select_relative(-1))
        self.surface.next_button.clicked.connect(lambda: self._select_relative(1))
        self.save_current_button.clicked.connect(self._save_current)
        self.save_all_button.clicked.connect(self._save_all)
        self._update_details()

    @Slot()
    def _load_current(self) -> None:
        if self._closed:
            return
        self._generation += 1
        if self._decode_task is not None:
            self._decode_task.cancelled.set()
            self._decode_task = None
        index = self.selector.currentIndex()
        self._decode_message = ""
        self._update_navigation()
        if self.snapshot is None or index < 0:
            self.save_current_button.setEnabled(False)
            self.surface.set_images(QImage(), None, 1)
            self._update_details()
            return
        page = self.snapshot.pages[index]
        self.save_current_button.setEnabled(page.exportable)
        self._update_details()
        self.surface.set_images(QImage(), None, 1)
        self.surface.set_result_message("正在读取图片…")
        task = _SnapshotDecodeTask(self.snapshot, page, self._generation)
        self._decode_task = task
        task.signals.completed.connect(
            self._images_loaded, Qt.ConnectionType.QueuedConnection
        )
        try:
            _PREVIEW_POOL.start(task)
        except Exception:
            task.owner.close()
            self._decode_task = None
            raise

    @Slot(int, QImage, QImage, str)
    def _images_loaded(
        self, generation: int, original: QImage, result: QImage, message: str
    ) -> None:
        if self._closed or generation != self._generation:
            return
        self._decode_task = None
        if self.snapshot is None or self.selector.currentIndex() < 0:
            return
        page = self.snapshot.pages[self.selector.currentIndex()]
        self.surface.set_images(
            original,
            result if not result.isNull() else None,
            _page_scale(page),
        )
        if page.exportable and result.isNull():
            self.surface.set_result_message("模型结果读取失败（不是原样保留）")
        elif page.status is Status.PENDING:
            self.surface.set_result_message(self._status_message)
        elif page.status not in {Status.SUCCEEDED, Status.COPIED, Status.WARNING}:
            self.surface.set_result_message("未生成模型结果")
        self._decode_message = message
        self._update_details()

    def _save(self, page_ids: tuple[str, ...], *, group: bool) -> None:
        if self._closed or self.snapshot is None or not page_ids:
            return
        # 回调可打开对话框甚至关闭本窗口，保证整个同步回调期间引用有效。
        snapshot = self.snapshot.retain()
        try:
            self._on_save(snapshot, page_ids, group)
        except Exception as error:
            self.set_problem(f"保存预览失败：{error}")
        finally:
            snapshot.close()

    @Slot()
    def _save_current(self) -> None:
        index = self.selector.currentIndex()
        if self.snapshot is not None and index >= 0:
            page = self.snapshot.pages[index]
            if page.exportable:
                self._save((page.page_id,), group=False)

    @Slot()
    def _save_all(self) -> None:
        if self.snapshot is not None and self.snapshot.complete:
            self._save(
                tuple(page.page_id for page in self.snapshot.successful), group=True
            )

    def _release(self) -> None:
        if not self._closed:
            self._closed = True
            self._generation += 1
            if self._decode_task is not None:
                self._decode_task.cancelled.set()
                self._decode_task = None
            # 非模态 close 默认只隐藏控件，也要立即释放已解码的大图内存。
            surface = getattr(self, "surface", None)
            if surface is not None:
                surface.set_images(QImage(), None, 1)
            self._owner.close()
            self.snapshot = None

    def done(self, result: int) -> None:
        self._release()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._release()
        super().closeEvent(event)
