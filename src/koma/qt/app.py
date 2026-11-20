"""Fusion 主窗口与安全退出；正式入口在全迁移后一次切换。"""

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
from koma.qt.icons import icon as feature_icon
from koma.qt.pages.bind import BindPage
from koma.qt.pages.convert import ConvertPage
from koma.qt.pages.dedupe import DedupePage
from koma.qt.pages.rename import RenamePage
from koma.qt.pages.scan import ScanPage
from koma.qt.pages.settings import SettingsPage
from koma.qt.pages.workflow import WorkflowPage
from koma.qt.platform import initialize_application, set_process_identity
from koma.qt.preview import has_pending_previews
from koma.qt.review import ReviewDialog
from koma.qt.tasks import TaskManager
from koma.qt.theme import apply_theme
from koma.qt.widgets import LogView, ThreadSafeLogHandler, has_pending_thumbnails
from koma.utils import logger


class MainWindow(QMainWindow):
    def __init__(self, config: GlobalConfig, manager: ConfigManager):
        super().__init__()
        initialize_application(QApplication.instance())
        self.setWindowIcon(QApplication.windowIcon())
        self.config = config
        self.config_manager = manager
        self.setWindowTitle("Koma 1.6.0")
        self.resize(config.app.width, config.app.height)
        self.setMinimumSize(900, 640)
        self.tasks = TaskManager(self)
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
        self.add_page("工作流", self.workflow, "workflow")
        self.scan = ScanPage(config, self.tasks)
        self.add_page("扫描清理", self.scan, "scan_clean")
        self.rename = RenamePage(config, self.tasks)
        self.convert = ConvertPage(config, self.tasks)
        self.dedupe = DedupePage(config, self.tasks)
        self.bind = BindPage(config, self.tasks)
        for title, page, icon in (
            ("重命名", self.rename, "rename"),
            ("格式转换", self.convert, "convert"),
            ("归档查重", self.dedupe, "dedupe"),
            ("合集装订", self.bind, "bind"),
        ):
            self.add_page(title, page, icon)
        self.settings = SettingsPage(config, self.tasks, manager)
        settings_index = self.stack.addWidget(self.settings)
        self.navigation.currentRowChanged.connect(self.stack.setCurrentIndex)
        navigation_panel = QWidget()
        navigation_layout = QVBoxLayout(navigation_panel)
        navigation_layout.setContentsMargins(0, 0, 0, 0)
        navigation_layout.setSpacing(8)
        navigation_layout.addWidget(self.navigation, 1)
        for title, callback in (
            ("设置", lambda: self.stack.setCurrentIndex(settings_index)),
            (
                "关于",
                lambda: (
                    self.stack.setCurrentIndex(settings_index),
                    self.settings.open_about(),
                ),
            ),
        ):
            button = QPushButton(title)
            button.setIcon(feature_icon("settings" if title == "设置" else "about"))
            button.clicked.connect(callback)
            navigation_layout.addWidget(button)
        layout.addWidget(navigation_panel)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(center)
        self.dock = QDockWidget("日志 / 任务", self)
        self.dock.setObjectName("taskDock")
        dock_body = QWidget()
        dock_layout = QVBoxLayout(dock_body)
        self.task_list = QTreeWidget()
        self.task_list.setHeaderLabels(["任务", "状态", "当前节点 / 文件"])
        self.task_list.setColumnWidth(0, 150)
        self.task_list.setColumnWidth(1, 120)
        controls = QHBoxLayout()
        for text, callback in (
            ("安全取消所选任务", self._cancel_selected),
            ("打开待审核内容", self._show_review),
        ):
            button = QPushButton(text)
            button.clicked.connect(callback)
            controls.addWidget(button)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.task_list)
        self.log = LogView()
        splitter.addWidget(self.log)
        dock_layout.addWidget(splitter)
        dock_layout.addLayout(controls)
        self.dock.setWidget(dock_body)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock)
        self.dock.setMinimumHeight(150)
        self.log_handler = ThreadSafeLogHandler(self.log.queue)
        logger.addHandler(self.log_handler)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(240)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("就绪 · 文件写任务串行执行")
        self.navigation.setCurrentRow(0)
        QTimer.singleShot(
            0, lambda: self.resizeDocks([self.dock], [200], Qt.Orientation.Vertical)
        )

    def add_page(self, title, page, icon):
        if isinstance(page, (WorkflowPage, RenamePage, ConvertPage)):
            self.stack.addWidget(page)
        else:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.stack.addWidget(scroll)
        self.navigation.addItem(title)
        self.navigation.item(self.navigation.count() - 1).setIcon(feature_icon(icon))

    def _refresh_tasks(self):
        selected = self._selected_task()
        self.task_list.clear()
        for task_id, record in self.tasks.records.items():
            item = QTreeWidgetItem([task_id[:8], record.state, record.message])
            item.setData(0, Qt.ItemDataRole.UserRole, task_id)
            self.task_list.addTopLevelItem(item)
            if task_id == selected or selected is None:
                self.task_list.setCurrentItem(item)

    def _selected_task(self):
        item = self.task_list.currentItem() if hasattr(self, "task_list") else None
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def _cancel_selected(self):
        task_id = self._selected_task()
        if task_id:
            self.tasks.cancel(task_id)

    def _show_review(self):
        task_id = self._selected_task()
        dialog = self.reviews.get(task_id)
        if dialog:
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()

    def _event(self, event):
        self.statusBar().showMessage(event.message)
        if event.kind == "progress":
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
            self.progress.setValue(1)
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
                self.statusBar().showMessage("等待图片解码安全结束")
                QTimer.singleShot(25, self.close)
                return
            logger.removeHandler(self.log_handler)
            self.log_handler.close()
            event.accept()
            return
        event.ignore()
        if self.tasks.has_pending_tasks():
            box = QMessageBox(self)
            box.setWindowTitle("任务尚未安全结束")
            box.setText(
                "取消可能等待当前 FFmpeg/复制完成；不会强制中止或丢弃工作线程。"
            )
            wait_button = box.addButton(
                "等待完成后退出", QMessageBox.ButtonRole.AcceptRole
            )
            cancel_button = box.addButton(
                "安全取消后退出", QMessageBox.ButtonRole.DestructiveRole
            )
            box.addButton("返回", QMessageBox.ButtonRole.RejectRole)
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
            return
        if not self.workflow.confirm_leave():
            self._exit_requested = False
            return
        self._exit_requested = True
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
