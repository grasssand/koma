"""Fusion 主窗口与安全退出。"""

import logging
import sys

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QHBoxLayout,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from koma.config import ConfigManager, GlobalConfig
from koma.core.upscale.models import ModelStore
from koma.ui.icons import icon as feature_icon
from koma.ui.pages.bind import BindPage
from koma.ui.pages.convert import ConvertPage
from koma.ui.pages.dedupe import DedupePage
from koma.ui.pages.rename import RenamePage
from koma.ui.pages.scan import ScanPage
from koma.ui.pages.settings import SettingsPage
from koma.ui.pages.upscale import UpscalePage
from koma.ui.pages.workflow import WorkflowPage
from koma.ui.platform import initialize_application, set_process_identity
from koma.ui.preview import has_pending_previews
from koma.ui.review import ReviewDialog
from koma.ui.tasks import TaskManager
from koma.ui.theme import apply_theme
from koma.ui.upscale import ModelManagerDialog
from koma.ui.widgets import (
    LogView,
    StatusLabel,
    ThreadSafeLogHandler,
    has_pending_thumbnails,
)
from koma.utils import logger


class MainWindow(QMainWindow):
    def __init__(self, config: GlobalConfig, manager: ConfigManager):
        super().__init__()
        initialize_application(QApplication.instance())
        self.setWindowIcon(QApplication.windowIcon())
        self.config = config
        self.config_manager = manager
        self.setWindowTitle("Koma")
        self.resize(config.app.width, config.app.height)
        self.setMinimumSize(900, 640)
        self.tasks = TaskManager(self)
        self.model_store = ModelStore(config.config_dir)
        self._model_manager_dialog: ModelManagerDialog | None = None
        self._exit_requested = False
        self._thread_stopped = False
        self.reviews = {}
        self._candidate_sizes = {}
        self.tasks.shutdown_finished.connect(self._shutdown_finished)
        self.tasks.finished.connect(self._task_finished)
        self.tasks.event.connect(self._event)
        self.tasks.changed.connect(self._refresh_tasks)
        center = QWidget()
        layout = QHBoxLayout(center)
        layout.setContentsMargins(0, 0, 0, 0)
        self.navigation = QListWidget()
        self.navigation.setObjectName("navigation")
        self.navigation.setFixedWidth(176)
        self.navigation.setSpacing(8)
        self.navigation.setIconSize(QSize(22, 22))
        self.stack = QStackedWidget()
        self.workflow = WorkflowPage(config, self.tasks)
        self.scan = ScanPage(config, self.tasks)
        self.rename = RenamePage(config, self.tasks)
        self.upscale = UpscalePage(
            config,
            self.tasks,
            self.model_store,
            manager_opener=self._open_model_manager,
        )
        self.convert = ConvertPage(config, self.tasks)
        self.dedupe = DedupePage(config, self.tasks)
        self.bind = BindPage(config, self.tasks)
        for title, page, icon in (
            ("工作流", self.workflow, "workflow"),
            ("扫描清理", self.scan, "scan_clean"),
            ("重命名", self.rename, "rename"),
            ("高清放大", self.upscale, "upscale"),
            ("格式转换", self.convert, "convert"),
            ("归档查重", self.dedupe, "dedupe"),
            ("合集装订", self.bind, "bind"),
        ):
            self.add_page(title, page, icon)
        self.settings = SettingsPage(
            config, self.tasks, manager, upscale_devices=self.upscale.device.choices
        )
        self.settings.upscale_preferences_saved.connect(self.upscale.load_preferences)
        self.settings.model_manager_requested.connect(self._open_model_manager)
        settings_index = self.stack.addWidget(self.settings)
        navigation_panel = QWidget()
        navigation_layout = QVBoxLayout(navigation_panel)
        navigation_layout.setContentsMargins(0, 0, 0, 0)
        navigation_layout.setSpacing(8)
        navigation_layout.addWidget(self.navigation, 1)
        self.settings_navigation = QListWidget()
        self.settings_navigation.setObjectName("navigation")
        self.settings_navigation.setFixedWidth(176)
        self.settings_navigation.setSpacing(8)
        self.settings_navigation.setIconSize(QSize(22, 22))
        self.settings_navigation.addItem("设置")
        self.settings_navigation.item(0).setIcon(feature_icon("settings"))
        self.settings_navigation.setFixedHeight(42)
        self.settings_navigation.currentRowChanged.connect(
            lambda row: self._show_settings(settings_index) if row == 0 else None
        )
        navigation_layout.addWidget(self.settings_navigation)
        self.log_toggle = QPushButton("隐藏日志")
        self.log_toggle.clicked.connect(
            lambda: self.dock.setVisible(not self.dock.isVisible())
        )
        self.navigation.currentRowChanged.connect(self._show_main_page)
        layout.addWidget(navigation_panel)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(center)
        self.dock = QDockWidget("任务 / 日志", self)
        self.dock.setObjectName("taskDock")
        dock_body = QWidget()
        dock_layout = QVBoxLayout(dock_body)
        splitter = QSplitter(Qt.Orientation.Vertical)
        task_panel = QWidget()
        task_layout = QVBoxLayout(task_panel)
        task_layout.setContentsMargins(0, 0, 0, 0)
        self.task_list = QTreeWidget()
        self.task_list.setRootIsDecorated(False)
        self.task_list.setHeaderLabels(
            ["任务", "状态", "开始时间", "结束时间", "运行时间", "当前节点 / 文件"]
        )
        self.task_list.setColumnWidth(0, 140)
        self.task_list.setColumnWidth(1, 90)
        self.task_list.setColumnWidth(2, 145)
        self.task_list.setColumnWidth(3, 145)
        self.task_list.setColumnWidth(4, 95)
        task_layout.addWidget(self.task_list)
        splitter.addWidget(task_panel)
        log_panel = QWidget()
        log_layout = QVBoxLayout(log_panel)
        log_layout.setContentsMargins(0, 0, 0, 0)
        self.log = LogView()
        self.clear_log_button = QPushButton("清空日志")
        self.clear_log_button.clicked.connect(self.log.clear)
        log_layout.addWidget(self.log)
        splitter.addWidget(log_panel)
        dock_layout.addWidget(splitter)
        self.dock.setWidget(dock_body)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock)
        self.dock.visibilityChanged.connect(self._dock_visibility_changed)
        self.dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.dock.setMinimumHeight(150)
        self.task_elapsed_timer = QTimer(self)
        self.task_elapsed_timer.setInterval(1000)
        self.task_elapsed_timer.timeout.connect(self._refresh_tasks)
        self.task_elapsed_timer.start()
        self._previous_logger_level = logger.level
        if logger.getEffectiveLevel() > logging.INFO:
            logger.setLevel(logging.INFO)
        self.log_handler = ThreadSafeLogHandler(self.log.queue)
        self.log_handler.setLevel(logging.INFO)
        logger.addHandler(self.log_handler)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(240)
        bottom = QWidget()
        controls = QHBoxLayout(bottom)
        controls.setContentsMargins(0, 0, 0, 0)
        self.task_status = StatusLabel("就绪 · 文件写任务串行执行")
        controls.addWidget(self.task_status, 1)
        controls.addSpacing(16)
        controls.addWidget(self.log_toggle)
        controls.addWidget(self.clear_log_button)
        controls.addWidget(self.progress)
        self.statusBar().addPermanentWidget(bottom, 1)
        self.navigation.setCurrentRow(0)
        QTimer.singleShot(
            0, lambda: self.resizeDocks([self.dock], [200], Qt.Orientation.Vertical)
        )
        if config.app.check_update_on_startup:
            QTimer.singleShot(0, self.settings.check_startup_update)

    def add_page(self, title, page, icon):
        if isinstance(page, (WorkflowPage, RenamePage, ConvertPage, UpscalePage)):
            self.stack.addWidget(page)
        else:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.stack.addWidget(scroll)
        self.navigation.addItem(title)
        self.navigation.item(self.navigation.count() - 1).setIcon(feature_icon(icon))

    def _open_model_manager(self) -> None:
        dialog = self._model_manager_dialog
        if dialog is None:
            dialog = ModelManagerDialog(
                self.model_store,
                self.tasks,
                self._model_resources_changed,
                self,
            )
            self._model_manager_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _model_resources_changed(self) -> None:
        self.upscale.model_changed()

    def _show_settings(self, index: int) -> None:
        self.navigation.setCurrentRow(-1)
        self.settings.refresh_upscale_preferences()
        self.stack.setCurrentIndex(index)

    def _show_main_page(self, row: int) -> None:
        if row < 0:
            return
        self.settings_navigation.setCurrentRow(-1)
        self.stack.setCurrentIndex(row)

    @staticmethod
    def _format_timestamp(value) -> str:
        return value.strftime("%Y-%m-%d %H:%M:%S") if value is not None else "—"

    def _refresh_tasks(self) -> None:
        existing = {
            self.task_list.topLevelItem(index).data(0, Qt.ItemDataRole.UserRole): (
                self.task_list.topLevelItem(index)
            )
            for index in range(self.task_list.topLevelItemCount())
        }
        for task_id, record in self.tasks.records.items():
            if not record.show_in_tasks:
                continue
            item = existing.get(task_id)
            if item is None:
                item = QTreeWidgetItem()
                item.setData(0, Qt.ItemDataRole.UserRole, task_id)
                self.task_list.addTopLevelItem(item)
            values = (
                record.title,
                record.state,
                self._format_timestamp(record.started_at),
                self._format_timestamp(record.finished_at),
                f"{record.elapsed_seconds} 秒"
                if record.started_at is not None
                else ("0 秒" if record.finished_at is not None else "—"),
                record.message,
            )
            for column, value in enumerate(values):
                item.setText(column, value)

    def _dock_visibility_changed(self, visible: bool) -> None:
        self.log_toggle.setText("隐藏日志" if visible else "显示日志")

    def _event(self, event):
        if not self.tasks.records[event.task_id].show_in_tasks:
            return
        self.task_status.setText(event.message)
        if event.kind == "state":
            if event.payload in {"running", "cancelling"}:
                self.progress.setRange(0, 0)
            elif event.payload in {"queued", "waiting_review"}:
                self.progress.setRange(0, 1)
                self.progress.setValue(0)
        elif event.kind in {"progress", "upscale_page"}:
            if isinstance(event.payload, dict):
                if "candidate_sizes" in event.payload:
                    self._candidate_sizes[event.task_id] = event.payload[
                        "candidate_sizes"
                    ]
                if "removed_ids" in event.payload and event.task_id in self.reviews:
                    self.reviews[event.task_id].remove_ids(event.payload["removed_ids"])
            if event.total:
                self.progress.setRange(0, event.total)
                self.progress.setValue(event.current)
            else:
                self.progress.setRange(0, 0)
        elif event.kind == "review":
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            dialog = ReviewDialog(
                self.tasks,
                event.task_id,
                event.payload,
                self,
                sizes=self._candidate_sizes.get(event.task_id),
            )
            self.reviews[event.task_id] = dialog
            self.dock.show()
            dialog.show()
        elif event.kind == "result":
            self.progress.setRange(0, 1)
            self.progress.setValue(
                1 if event.payload.status in {"succeeded", "partial"} else 0
            )
            for issue in event.payload.issues:
                logger.error("%s: %s", issue.path or "任务", issue.message)

    def _task_finished(self, task_id, result):
        dialog = self.reviews.get(task_id)
        if dialog:
            if result.issues and result.status != "cancelled":
                dialog.show_result(result)
            else:
                self.reviews.pop(task_id, None)
                dialog._answered = True
                dialog.close()
                dialog.deleteLater()
        self._candidate_sizes.pop(task_id, None)
        if self._exit_requested and not self.tasks.has_pending_tasks():
            QTimer.singleShot(0, self.close)

    def closeEvent(self, event: QCloseEvent):
        if self._thread_stopped:
            if has_pending_thumbnails() or has_pending_previews():
                event.ignore()
                self.task_status.setText("等待图片解码安全结束")
                QTimer.singleShot(25, self.close)
                return
            self.upscale.close_sessions()
            logger.removeHandler(self.log_handler)
            self.log_handler.close()
            logger.setLevel(self._previous_logger_level)
            event.accept()
            return
        event.ignore()
        if self.tasks.has_pending_tasks():
            box = QMessageBox(self)
            box.setWindowTitle("还有任务正在运行")
            box.setText(
                "高清放大会停止处理，并保留已经完成的图片；工作流会删除本次尚未完成的结果。"
                "如果正在处理图片、解压或打包，可能需要稍等片刻。"
            )
            wait_button = box.addButton(
                "等待完成后退出", QMessageBox.ButtonRole.AcceptRole
            )
            cancel_button = box.addButton(
                "安全取消后退出", QMessageBox.ButtonRole.DestructiveRole
            )
            back = box.addButton("返回", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(back)
            box.exec()
            if box.clickedButton() == wait_button:
                waiting = [
                    task_id
                    for task_id, record in self.tasks.records.items()
                    if record.state == "waiting_review"
                ]
                if waiting:
                    for task_id in waiting:
                        dialog = self.reviews.get(task_id)
                        if dialog:
                            dialog.show()
                            dialog.raise_()
                    return
                self._exit_requested = True
            elif box.clickedButton() == cancel_button:
                self._exit_requested = True
                for task_id in tuple(self.tasks.records):
                    self.tasks.cancel(task_id)
            if self._exit_requested and not self.tasks.has_pending_tasks():
                QTimer.singleShot(0, self.close)
            return
        if not self.workflow.confirm_leave():
            self._exit_requested = False
            return
        self._exit_requested = True
        self.upscale.prepare_shutdown()
        self.tasks.shutdown()

    def _shutdown_finished(self):
        self._thread_stopped = True
        self.close()


def launch(config: GlobalConfig, manager: ConfigManager) -> int:
    set_process_identity()
    app = QApplication.instance() or QApplication(sys.argv)
    initialize_application(app)
    apply_theme(app, config)
    window = MainWindow(config, manager)
    window.show()
    return app.exec()
