"""Qt 共用路径输入、候选展示、日志和文件打开控件。"""

from __future__ import annotations

import ctypes
import logging
import os
import queue
import sys
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from natsort import natsorted
from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QObject,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QDesktopServices,
    QImage,
    QPixmap,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionButton,
    QStyleOptionViewItem,
    QWidget,
)

if TYPE_CHECKING:
    from koma.core.cleanup import CleanupCandidate
    from koma.core.selection import DuplicateCandidate


class StatusLabel(QLabel):
    """单行状态随可用宽度省略，完整消息保留供读取与悬停查看。"""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._message = ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(False)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setText(text)

    def setText(self, text: str) -> None:
        self._message = text
        self.setToolTip(text)
        self.setAccessibleName(text)
        self._update_display()

    def text(self) -> str:
        return self._message

    def clear(self) -> None:
        self.setText("")

    def sizeHint(self) -> QSize:
        return QSize(0, self.fontMetrics().height())

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_display()

    def _update_display(self) -> None:
        line = " ".join(self._message.splitlines())
        super().setText(
            self.fontMetrics().elidedText(
                line, Qt.TextElideMode.ElideRight, self.contentsRect().width()
            )
        )


class _PathLineEdit(QLineEdit):
    paths_dropped = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event) -> None:
        mime = event.mimeData()
        if mime.hasUrls() and any(url.isLocalFile() for url in mime.urls()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        mime = event.mimeData()
        if not mime.hasUrls():
            super().dropEvent(event)
            return
        paths = [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile()]
        if paths:
            self.paths_dropped.emit(paths)
            event.acceptProposedAction()
            return
        event.ignore()


class PathInput(QWidget):
    """单路径输入框，支持原生文件/文件夹选择与本地路径拖入。"""

    changed = Signal(str)

    def __init__(
        self,
        mode: str = "directory",
        file_filter: str = "所有文件 (*)",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if mode not in {"directory", "file"}:
            raise ValueError("mode 必须是 'directory' 或 'file'")
        self._mode = mode
        self._file_filter = file_filter
        self._edit = _PathLineEdit(self)
        self._browse = QPushButton("浏览…", self)
        self._browse.setMinimumHeight(32)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self._edit, 1)
        layout.addWidget(self._browse)
        self._edit.textChanged.connect(self.changed)
        self._edit.paths_dropped.connect(self._set_first_path)
        self._browse.clicked.connect(self._choose_path)

    def setPlaceholderText(self, text: str) -> None:
        self._edit.setPlaceholderText(text)

    def text(self) -> str:
        return self._edit.text()

    def setText(self, text: str) -> None:
        self._edit.setText(text)

    @Slot(list)
    def _set_first_path(self, paths: list[Path]) -> None:
        if paths:
            self.setText(str(paths[0]))

    @Slot()
    def _choose_path(self) -> None:
        current = self.text()
        base = self.property("komaPathBase")
        if base and (not current or not Path(current).is_absolute()):
            current = str(Path(str(base)) / current)
        if self._mode == "directory":
            selected = QFileDialog.getExistingDirectory(self, "选择文件夹", current)
        else:
            selected, _ = QFileDialog.getOpenFileName(
                self, "选择文件", current, self._file_filter
            )
        if selected:
            if base:
                self.setProperty("komaPathBase", str(Path(selected).parent))
            self.setText(selected)


class PathList(QListWidget):
    """支持外部路径拖入和内部拖动排序的路径列表。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragEnabled(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setDragDropOverwriteMode(False)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

    @staticmethod
    def _key(path: Path) -> str:
        try:
            resolved = path.expanduser().resolve(strict=False)
        except (OSError, RuntimeError):
            resolved = Path(os.path.abspath(path.expanduser()))
        return os.path.normcase(str(resolved))

    def paths(self) -> list[Path]:
        return [
            Path(self.item(row).data(Qt.ItemDataRole.UserRole))
            for row in range(self.count())
        ]

    def add_paths(self, paths: Iterable[str | os.PathLike[str]]) -> None:
        seen = {self._key(path) for path in self.paths()}
        for value in paths:
            path = Path(value).expanduser()
            key = self._key(path)
            if key in seen:
                continue
            seen.add(key)
            item = QListWidgetItem(str(path))
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.addItem(item)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() and any(
            url.isLocalFile() for url in event.mimeData().urls()
        ):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls() and any(
            url.isLocalFile() for url in event.mimeData().urls()
        ):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        mime = event.mimeData()
        if not mime.hasUrls():
            super().dropEvent(event)
            return
        paths = [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile()]
        if not paths:
            event.ignore()
            return
        position = event.position().toPoint()
        index = self.indexAt(position)
        insertion_row = index.row() if index.isValid() else self.count()
        seen = {self._key(path) for path in self.paths()}
        for path in paths:
            path = path.expanduser()
            key = self._key(path)
            if key in seen:
                continue
            seen.add(key)
            item = QListWidgetItem(str(path))
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.insertItem(insertion_row, item)
            insertion_row += 1
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()


class _ThumbnailSignals(QObject):
    loaded = Signal(str, int, QImage)


class _ThumbnailTask(QRunnable):
    def __init__(self, key: str, generation: int, path: Path) -> None:
        super().__init__()
        self.key = key
        self.generation = generation
        self.path = path
        self.signals = _ThumbnailSignals()

    def run(self) -> None:
        from koma.ui.preview import decode_image

        image, _, _ = decode_image(self.path, QSize(128, 128))
        if not image.isNull():
            image = image.scaled(
                QSize(128, 128),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        self.signals.loaded.emit(self.key, self.generation, image)


_THUMBNAIL_POOL = QThreadPool()
_THUMBNAIL_POOL.setMaxThreadCount(2)


def has_pending_thumbnails() -> bool:
    return _THUMBNAIL_POOL.activeThreadCount() > 0


class CandidateModel(QAbstractTableModel):
    """清理/查重候选表格模型；缩略图由有限后台池解码。"""

    HEADERS = ("选择", "类别", "文件", "来源")
    _CACHE_LIMIT = 256

    def __init__(self, candidates=(), parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._candidates: tuple[CleanupCandidate | DuplicateCandidate, ...] = ()
        self._ids: tuple[str, ...] = ()
        self._checked: set[str] = set()
        self._rows_by_id: dict[str, int] = {}
        self._generation = 0
        self._cache: OrderedDict[str, QImage] = OrderedDict()
        self._pending: set[tuple[int, str]] = set()
        self._failed: set[tuple[int, str]] = set()
        self.set_candidates(tuple(candidates))

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self._candidates)

    def columnCount(self, parent: QModelIndex | None = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.HEADERS)

    def sort(
        self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder
    ) -> None:
        if not self._candidates or not 0 <= column < len(self.HEADERS):
            return

        def key(candidate):
            value = (
                "",
                self._category(candidate),
                str(candidate.path),
                self._source(candidate),
            )[column]
            return value.casefold()

        ordered = tuple(
            natsorted(
                self._candidates,
                key=key,
                reverse=order == Qt.SortOrder.DescendingOrder,
            )
        )
        if ordered == self._candidates:
            return

        persistent = self.persistentIndexList()
        persistent_ids = [
            (self._candidates[index.row()].id, index.column())
            if index.isValid()
            else (None, -1)
            for index in persistent
        ]
        self.layoutAboutToBeChanged.emit()
        self._candidates = ordered
        self._ids = tuple(candidate.id for candidate in ordered)
        self._rows_by_id = {
            candidate_id: row for row, candidate_id in enumerate(self._ids)
        }
        self.changePersistentIndexList(
            persistent,
            [
                self.index(self._rows_by_id[candidate_id], column)
                if candidate_id is not None
                else QModelIndex()
                for candidate_id, column in persistent_ids
            ],
        )
        self.layoutChanged.emit()

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ):
        if (
            orientation == Qt.Orientation.Horizontal
            and role == Qt.ItemDataRole.DisplayRole
            and 0 <= section < len(self.HEADERS)
        ):
            return self.HEADERS[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._candidates)):
            return None
        candidate = self._candidates[index.row()]
        if role == Qt.ItemDataRole.CheckStateRole and index.column() == 0:
            return (
                Qt.CheckState.Checked
                if candidate.id in self._checked
                else Qt.CheckState.Unchecked
            )
        if role == Qt.ItemDataRole.TextAlignmentRole and index.column() == 0:
            return int(Qt.AlignmentFlag.AlignCenter)
        if role == Qt.ItemDataRole.DecorationRole and index.column() == 2:
            image = self._cache.get(candidate.id)
            if image is not None:
                self._cache.move_to_end(candidate.id)
                return QPixmap.fromImage(image)
            self._request_thumbnail(candidate)
            return None
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if index.column() == 0:
            return ""
        if index.column() == 1:
            return self._category(candidate)
        if index.column() == 2:
            member_path = getattr(candidate, "member_path", None)
            if member_path is not None:
                return member_path
            return str(candidate.path.name)
        if index.column() == 3:
            return self._source(candidate)
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        flags = (
            super().flags(index)
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsEnabled
        )
        if index.column() == 0:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags

    def setData(
        self, index: QModelIndex, value, role: int = Qt.ItemDataRole.EditRole
    ) -> bool:
        if (
            not index.isValid()
            or index.column() != 0
            or role != Qt.ItemDataRole.CheckStateRole
        ):
            return False
        candidate_id = self._candidates[index.row()].id
        if value in (Qt.CheckState.Checked, Qt.CheckState.Checked.value):
            self._checked.add(candidate_id)
        elif value in (Qt.CheckState.Unchecked, Qt.CheckState.Unchecked.value):
            self._checked.discard(candidate_id)
        else:
            return False
        for column in (0, 2):
            cell = self.index(index.row(), column)
            self.dataChanged.emit(cell, cell, [Qt.ItemDataRole.CheckStateRole])
        return True

    def checked_ids(self) -> tuple[str, ...]:
        return tuple(
            candidate.id
            for candidate in self._candidates
            if candidate.id in self._checked
        )

    def set_all(self, checked: bool) -> None:
        self._checked = set(self._ids) if checked else set()
        if self._candidates:
            for column in (0, 2):
                self.dataChanged.emit(
                    self.index(0, column),
                    self.index(len(self._candidates) - 1, column),
                    [Qt.ItemDataRole.CheckStateRole],
                )

    def set_candidates(
        self, candidates: tuple[CleanupCandidate | DuplicateCandidate, ...]
    ) -> None:
        ids = tuple(candidate.id for candidate in candidates)
        if len(ids) != len(set(ids)):
            raise ValueError("候选 ID 必须唯一")
        self.beginResetModel()
        self._generation += 1
        self._candidates = tuple(candidates)
        self._ids = ids
        self._checked.clear()
        self._rows_by_id = {candidate_id: row for row, candidate_id in enumerate(ids)}
        self._cache.clear()
        self._pending.clear()
        self._failed.clear()
        self.endResetModel()

    def remove_ids(self, candidate_ids: Iterable[str]) -> None:
        removed = set(candidate_ids) & set(self._ids)
        if not removed:
            return
        positions = [
            row for row, candidate_id in enumerate(self._ids) if candidate_id in removed
        ]
        ranges = []
        start = previous = positions[0]
        for row in positions[1:]:
            if row != previous + 1:
                ranges.append((start, previous))
                start = row
            previous = row
        ranges.append((start, previous))

        self._generation += 1
        self._pending.clear()
        self._failed.clear()
        self._checked.difference_update(removed)
        self._cache = OrderedDict(
            (candidate_id, image)
            for candidate_id, image in self._cache.items()
            if candidate_id not in removed
        )
        for start, end in reversed(ranges):
            self.beginRemoveRows(QModelIndex(), start, end)
            self._candidates = self._candidates[:start] + self._candidates[end + 1 :]
            self._ids = self._ids[:start] + self._ids[end + 1 :]
            self._rows_by_id = {
                candidate_id: row for row, candidate_id in enumerate(self._ids)
            }
            self.endRemoveRows()

    @staticmethod
    def _category(candidate: CleanupCandidate | DuplicateCandidate) -> str:
        if hasattr(candidate, "category"):
            return {"ad": "广告图片", "junk": "垃圾文件"}.get(
                candidate.category, candidate.category
            )
        return ", ".join(candidate.group_ids)

    @staticmethod
    def _source(candidate: CleanupCandidate | DuplicateCandidate) -> str:
        if hasattr(candidate, "source_path"):
            source = str(candidate.source_path)
            if candidate.member_path:
                return f"{source}!/{candidate.member_path}"
            return source
        return ", ".join(candidate.group_ids)

    def _request_thumbnail(
        self, candidate: CleanupCandidate | DuplicateCandidate
    ) -> None:
        token = (self._generation, candidate.id)
        if token in self._pending or token in self._failed:
            return
        self._pending.add(token)
        task = _ThumbnailTask(candidate.id, self._generation, candidate.path)
        task.signals.loaded.connect(self._thumbnail_loaded)
        _THUMBNAIL_POOL.start(task)

    @Slot(str, int, QImage)
    def _thumbnail_loaded(
        self, candidate_id: str, generation: int, image: QImage
    ) -> None:
        token = (generation, candidate_id)
        self._pending.discard(token)
        if generation != self._generation or candidate_id not in self._rows_by_id:
            return
        if image.isNull():
            self._failed.add(token)
            return
        self._cache[candidate_id] = image
        self._cache.move_to_end(candidate_id)
        if len(self._cache) > self._CACHE_LIMIT:
            self._cache.popitem(last=False)
        row = self._rows_by_id[candidate_id]
        index = self.index(row, 2)
        self.dataChanged.emit(index, index, [Qt.ItemDataRole.DecorationRole])


class _CandidateListDelegate(QStyledItemDelegate):
    """列表项在路径文本前绘制同一候选模型中的勾选状态。"""

    _CHECK_WIDTH = 28

    def sizeHint(self, option, index) -> QSize:
        return QSize(180, 180)

    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        category = index.siblingAtColumn(1).data() or "候选"
        name = Path(str(index.data() or "")).name
        option.text = f"{category} · {name}"

    def paint(self, painter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        style = option.widget.style() if option.widget is not None else None
        check_index = index.model().index(index.row(), 0)
        checked = (
            check_index.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked
        )
        painter.save()
        button = QStyleOptionButton()
        button.rect = option.rect.adjusted(5, 0, 0, 0)
        button.rect.setWidth(18)
        button.rect.moveTop(option.rect.top() + (option.rect.height() - 18) // 2)
        button.state = QStyle.StateFlag.State_Enabled
        if checked:
            button.state |= QStyle.StateFlag.State_On
        else:
            button.state |= QStyle.StateFlag.State_Off
        if style is not None:
            style.drawControl(
                QStyle.ControlElement.CE_CheckBox, button, painter, option.widget
            )
        painter.restore()
        text_option = QStyleOptionViewItem(option)
        text_option.rect.adjust(self._CHECK_WIDTH, 0, 0, 0)
        super().paint(painter, text_option, index)


class CandidateListView(QListView):
    """以候选表格模型作数据源，并显示/编辑共享的勾选状态。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setModelColumn(2)
        self.setItemDelegate(_CandidateListDelegate(self))
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setUniformItemSizes(True)
        self.setIconSize(QSize(128, 128))
        self.setWordWrap(True)
        self.setGridSize(QSize(180, 180))

    def mousePressEvent(self, event) -> None:
        index = self.indexAt(event.position().toPoint())
        if (
            index.isValid()
            and event.button() == Qt.MouseButton.LeftButton
            and event.position().x() - self.visualRect(index).left()
            < _CandidateListDelegate._CHECK_WIDTH
        ):
            model = index.model()
            self.setCurrentIndex(index)
            check_index = model.index(index.row(), 0)
            checked = (
                check_index.data(Qt.ItemDataRole.CheckStateRole)
                == Qt.CheckState.Checked
            )
            model.setData(
                check_index,
                Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked,
                Qt.ItemDataRole.CheckStateRole,
            )
            event.accept()
            return
        super().mousePressEvent(event)


class ThreadSafeLogHandler(logging.Handler):
    """仅将日志记录放入线程安全队列，不在发出线程格式化或访问控件。"""

    def __init__(
        self, records: queue.SimpleQueue[logging.LogRecord] | None = None
    ) -> None:
        super().__init__()
        self.records = records if records is not None else queue.SimpleQueue()
        self._accepting = True

    def emit(self, record: logging.LogRecord) -> None:
        if self._accepting:
            self.records.put(record)

    def close(self) -> None:
        self._accepting = False
        super().close()


class LogView(QPlainTextEdit):
    """定时在 GUI 线程批量排空日志队列，最多保留 2000 行。"""

    def __init__(
        self, parent: QWidget | None = None, *, drain_interval_ms: int = 100
    ) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.document().setMaximumBlockCount(2000)
        self.queue: queue.SimpleQueue[logging.LogRecord] = queue.SimpleQueue()
        self._formatter = logging.Formatter()
        self._timer = QTimer(self)
        self._timer.setInterval(drain_interval_ms)
        self._timer.timeout.connect(self._drain)
        self._timer.start()

    @Slot()
    def _drain(self) -> None:
        lines: list[str] = []
        for _ in range(500):
            try:
                record = self.queue.get_nowait()
            except queue.Empty:
                break
            try:
                lines.append(self._formatter.format(record))
            except Exception:
                lines.append(record.getMessage())
        if not lines:
            return
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText("\n".join(lines) + "\n")
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    @Slot()
    def clear(self) -> None:
        """清除显示及点击前已排队的日志，不影响后续记录或日志文件。"""
        for _ in range(self.queue.qsize()):
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        super().clear()

    def stop(self) -> None:
        """停止 GUI 轮询；不移除 logger 上的处理器。"""
        self._timer.stop()

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)


def _local_path(path: str | os.PathLike[str]) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def open_path(path: str | os.PathLike[str]) -> bool:
    """用桌面服务打开文件或文件夹，不经过 shell 字符串拼接。"""
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(_local_path(path))))


def reveal_path(path: str | os.PathLike[str]) -> bool:
    """在 Windows 资源管理器中精确选中文件；其他系统打开其父目录。"""
    target = _local_path(path)
    if sys.platform == "win32":
        folder_pidl = ctypes.c_void_p()
        item_pidl = ctypes.c_void_p()
        free = None
        co_uninitialize = None
        com_initialized = False
        try:
            shell32 = ctypes.WinDLL("shell32", use_last_error=True)
            ole32 = ctypes.WinDLL("ole32", use_last_error=True)
            co_initialize = ole32.CoInitializeEx
            co_initialize.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            co_initialize.restype = ctypes.c_long
            co_uninitialize = ole32.CoUninitialize
            co_uninitialize.argtypes = []
            co_uninitialize.restype = None
            if co_initialize(None, 2) < 0:
                return False
            com_initialized = True
            free = ole32.CoTaskMemFree
            free.argtypes = [ctypes.c_void_p]
            free.restype = None
            parse = shell32.SHParseDisplayName
            parse.argtypes = [
                ctypes.c_wchar_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_ulong,
                ctypes.c_void_p,
            ]
            parse.restype = ctypes.c_long
            find_last = shell32.ILFindLastID
            find_last.argtypes = [ctypes.c_void_p]
            find_last.restype = ctypes.c_void_p
            select = shell32.SHOpenFolderAndSelectItems
            select.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_ulong,
            ]
            select.restype = ctypes.c_long
            if parse(str(target.parent), None, ctypes.byref(folder_pidl), 0, None) < 0:
                return False
            if parse(str(target), None, ctypes.byref(item_pidl), 0, None) < 0:
                return False
            child_pidl = ctypes.c_void_p(find_last(item_pidl))
            return select(folder_pidl, 1, ctypes.byref(child_pidl), 0) >= 0
        except (AttributeError, OSError, TypeError, ValueError):
            return False
        finally:
            if free is not None:
                if item_pidl.value:
                    free(item_pidl)
                if folder_pidl.value:
                    free(folder_pidl)
            if com_initialized:
                co_uninitialize()
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.parent)))
