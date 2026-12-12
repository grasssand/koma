"""异步 Qt 图片预览窗口。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, Signal, Slot
from PySide6.QtGui import QImage, QImageReader, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def decode_image(path: Path, size: QSize | None = None) -> tuple[QImage, bool, str]:
    """仅在后台调用；目录/归档沿用封面语义，返回独立 QImage。"""
    from natsort import natsorted
    from PIL import Image

    from koma.config import ExtensionsConfig
    from koma.core.archive import ArchiveHandler

    animated = False
    try:
        extensions = ExtensionsConfig()
        source_image = None
        if path.is_dir():
            images = natsorted(
                p
                for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in extensions.all_supported_img
            )
            if not images:
                raise ValueError("目录没有可预览图片")
            path = images[0]
        elif path.suffix.lower() in extensions.archive:
            source_image = ArchiveHandler(extensions).extract_cover(path)
            if source_image is None:
                raise ValueError("归档中没有可读取封面")
        if source_image is None:
            reader = QImageReader(str(path))
            reader.setAutoTransform(True)
            animated = reader.supportsAnimation() or reader.imageCount() > 1
            if size is not None and reader.size().isValid():
                reader.setScaledSize(
                    reader.size().scaled(size, Qt.AspectRatioMode.KeepAspectRatio)
                )
            image = reader.read()
            if not image.isNull():
                return (
                    image,
                    animated,
                    "检测到动图；当前仅显示首帧。" if animated else "",
                )
            source_image = Image.open(path)
        with source_image as source:
            animated = animated or getattr(source, "n_frames", 1) > 1
            source.seek(0)
            if size is not None:
                source.thumbnail((size.width(), size.height()))
            rgba = source.convert("RGBA")
            image = QImage(
                rgba.tobytes(),
                rgba.width,
                rgba.height,
                rgba.width * 4,
                QImage.Format.Format_RGBA8888,
            ).copy()
        return image, animated, "检测到动图；当前仅显示首帧。" if animated else ""
    except Exception as error:
        return QImage(), False, f"无法预览此图片：{error}"


def decode_result_image(
    path: Path, expected_size: tuple[int, int]
) -> tuple[QImage, bool, str]:
    """后台解码受管模型结果；保持原生像素，不改变来源或 Qt 全局限制。"""
    from PIL import Image

    from koma.core.upscale.png import open_result_png

    try:
        with open_result_png(path, expected_size) as source:
            if source.mode not in {"L", "RGB", "RGBA"} or "transparency" in source.info:
                source = source.convert("RGBA")
            formats = {
                "L": QImage.Format.Format_Grayscale8,
                "RGB": QImage.Format.Format_RGB888,
                "RGBA": QImage.Format.Format_RGBA8888,
            }
            image = QImage(source.width, source.height, formats[source.mode])
            if image.isNull():
                raise MemoryError("无法为结果图片分配显示内存")
            # 写入 QImage 自有内存；沿用 Pillow tobytes 的 raw encoder，但逐块
            # 消费数据，不创建整张 RGBA、Python bytes 再 copy 的多份大图。
            encoder = Image._getencoder(
                source.mode, "raw", (source.mode, image.bytesPerLine(), 1)
            )
            try:
                encoder.setimage(source.im, (0, 0, source.width, source.height))
                pixels = memoryview(image.bits())
                offset = 0
                while True:
                    _, status, data = encoder.encode(max(65536, source.width * 4))
                    pixels[offset : offset + len(data)] = data
                    offset += len(data)
                    if status:
                        break
                if status < 0 or offset != image.sizeInBytes():
                    raise ValueError("结果 PNG 像素转换不完整")
            finally:
                encoder.cleanup()
        return image, False, ""
    except Exception as error:
        return QImage(), False, f"无法预览高清化结果：{error}"


class _DecodeSignals(QObject):
    completed = Signal(int, int, QImage, bool, str)


class _DecodeTask(QRunnable):
    """后台线程只生成独立 QImage，从不创建 QPixmap 或访问控件。"""

    def __init__(self, index: int, generation: int, path: Path) -> None:
        super().__init__()
        self.index = index
        self.generation = generation
        self.path = path
        self.signals = _DecodeSignals()

    def run(self) -> None:
        image, animated, message = decode_image(self.path)
        self.signals.completed.emit(
            self.index, self.generation, image, animated, message
        )


_PREVIEW_POOL = QThreadPool()
_PREVIEW_POOL.setMaxThreadCount(2)
_PREVIEW_POOL.setExpiryTimeout(30_000)


def has_pending_previews() -> bool:
    return _PREVIEW_POOL.activeThreadCount() > 0


class _PreviewGraphicsView(QGraphicsView):
    """支持滚轮缩放和左键拖动画布的图形视图。"""

    zoomed = Signal(float)

    def __init__(self, scene: QGraphicsScene, parent: QWidget | None = None) -> None:
        super().__init__(scene, parent)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHints(self.renderHints())

    def drawBackground(self, painter, rect) -> None:
        painter.fillRect(rect, self.palette().base())

    def wheelEvent(self, event) -> None:
        if event.angleDelta().y() == 0:
            event.ignore()
            return
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)
        self.zoomed.emit(factor)
        event.accept()


class PreviewWindow(QDialog):
    """非阻塞读取图片，支持适应、原始比例、滚轮缩放及前后切换。"""

    def __init__(
        self,
        paths: list[Path],
        index: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.paths = tuple(Path(path) for path in paths)
        self.index = min(max(index, 0), len(self.paths) - 1) if self.paths else 0
        self._generation = 0
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._scene = QGraphicsScene(self)
        self._view = _PreviewGraphicsView(self._scene, self)
        self._title = QLabel(self)
        self._status = QLabel(self)
        self._previous = QPushButton("上一张", self)
        self._next = QPushButton("下一张", self)
        self._fit = QPushButton("适应窗口", self)
        self._actual = QPushButton("100%", self)
        self._zoom_out = QPushButton("−", self)
        self._zoom_in = QPushButton("+", self)
        self._controls = (
            self._previous,
            self._next,
            self._fit,
            self._actual,
            self._zoom_out,
            self._zoom_in,
        )

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        for button in self._controls:
            button.setMinimumHeight(32)
            toolbar.addWidget(button)
        toolbar.addStretch(1)
        toolbar.addWidget(self._title, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addLayout(toolbar)
        layout.addWidget(self._view, 1)
        layout.addWidget(self._status)

        self._previous.clicked.connect(self.previous_image)
        self._next.clicked.connect(self.next_image)
        self._fit.clicked.connect(self.fit_image)
        self._actual.clicked.connect(self.actual_size)
        self._zoom_in.clicked.connect(lambda: self._view.scale(1.25, 1.25))
        self._zoom_out.clicked.connect(lambda: self._view.scale(0.8, 0.8))
        QShortcut(QKeySequence.StandardKey.MoveToPreviousChar, self).activated.connect(
            self.previous_image
        )
        QShortcut(QKeySequence.StandardKey.MoveToNextChar, self).activated.connect(
            self.next_image
        )
        QShortcut(QKeySequence("Left"), self).activated.connect(self.previous_image)
        QShortcut(QKeySequence("Right"), self).activated.connect(self.next_image)
        self.resize(900, 680)
        self._update_controls()
        self._load_current()

    def previous_image(self) -> None:
        if self.paths:
            self.index = (self.index - 1) % len(self.paths)
            self._load_current()

    def next_image(self) -> None:
        if self.paths:
            self.index = (self.index + 1) % len(self.paths)
            self._load_current()

    def fit_image(self) -> None:
        if self._pixmap_item is not None:
            self._view.fitInView(
                self._pixmap_item,
                Qt.AspectRatioMode.KeepAspectRatio,
            )

    def actual_size(self) -> None:
        self._view.resetTransform()

    def _update_controls(self) -> None:
        available = bool(self.paths)
        self._previous.setEnabled(available and len(self.paths) > 1)
        self._next.setEnabled(available and len(self.paths) > 1)
        for button in (self._fit, self._actual, self._zoom_out, self._zoom_in):
            button.setEnabled(available and self._pixmap_item is not None)

    def _load_current(self) -> None:
        self._generation += 1
        generation = self._generation
        self._scene.clear()
        self._pixmap_item = None
        if not self.paths:
            self.setWindowTitle("图片预览")
            self._title.setText("")
            self._status.setText("没有可预览的图片。")
            self._update_controls()
            return

        path = self.paths[self.index]
        self.setWindowTitle(f"图片预览 — {path.name}")
        self._title.setText(f"{self.index + 1}/{len(self.paths)}  {path.name}")
        self._status.setText("正在读取图片…")
        self._update_controls()
        task = _DecodeTask(self.index, generation, path)
        task.signals.completed.connect(self._image_decoded)
        _PREVIEW_POOL.start(task)

    @Slot(int, int, QImage, bool, str)
    def _image_decoded(
        self,
        index: int,
        generation: int,
        image: QImage,
        _animated: bool,
        message: str,
    ) -> None:
        if generation != self._generation or index != self.index:
            return
        if image.isNull():
            self._status.setText(message or "无法预览此图片。")
            self._update_controls()
            return
        pixmap = QPixmap.fromImage(image)
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        self._status.setText(message)
        self.fit_image()
        self._update_controls()

    def resizeEvent(self, event) -> None:
        was_fit = self._pixmap_item is not None and self._view.transform().m11() < 1.0
        super().resizeEvent(event)
        if was_fit:
            self.fit_image()
