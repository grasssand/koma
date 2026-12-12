"""统一的主题线性图标；由 Qt 原生绘制，不依赖系统旧式彩色图标。"""

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QIcon,
    QIconEngine,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QAbstractButton, QApplication, QListWidget


class _LineIcon(QIconEngine):
    def __init__(self, name: str):
        super().__init__()
        self.name = name

    def clone(self):
        return _LineIcon(self.name)

    def iconName(self):
        return "koma:" + self.name

    def paint(self, painter, rect, mode, state):
        palette = QApplication.palette()
        role = (
            QPalette.ColorRole.HighlightedText
            if mode == QIcon.Mode.Selected
            else QPalette.ColorRole.WindowText
        )
        group = (
            QPalette.ColorGroup.Disabled
            if mode == QIcon.Mode.Disabled
            else QPalette.ColorGroup.Active
        )
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(rect.width(), rect.height())
        painter.translate(rect.center().x() - side / 2, rect.center().y() - side / 2)
        painter.scale(side / 24, side / 24)
        pen = QPen(palette.color(group, role), 1.7)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()

        def line(*points):
            path.moveTo(*points[0])
            for point in points[1:]:
                path.lineTo(*point)

        def box(x, y, width, height, radius=1.5):
            path.addRoundedRect(QRectF(x, y, width, height), radius, radius)

        name = self.name
        if name == "workflow":
            box(2.5, 3, 7, 6)
            box(14.5, 15, 7, 6)
            line((9.5, 6), (17.5, 6), (17.5, 15))
            line((14.5, 12), (17.5, 15), (20.5, 12))
        elif name == "scan_clean":
            line((8, 3), (3, 3), (3, 8))
            line((16, 3), (21, 3), (21, 8))
            line((3, 16), (3, 21), (8, 21))
            line((16, 21), (21, 21), (21, 16))
            path.addEllipse(QRectF(7, 7, 8, 8))
            line((14, 14), (18, 18))
        elif name == "rename":
            line((3, 5), (14, 5))
            line((3, 10), (10, 10))
            line((3, 15), (7, 15))
            line((10, 20), (11, 16), (18, 9), (21, 12), (14, 19), (10, 20))
            line((16.5, 10.5), (19.5, 13.5))
        elif name == "upscale":
            box(3, 10, 11, 11)
            line((7, 17), (11, 13), (11, 17))
            line((11, 13), (7, 13))
            line((13, 3), (21, 3), (21, 11))
            line((21, 3), (15, 9))
        elif name == "convert":
            line((4, 8), (20, 8), (16, 4))
            line((20, 8), (16, 12))
            line((20, 16), (4, 16), (8, 12))
            line((4, 16), (8, 20))
        elif name == "dedupe":
            box(3, 3, 11, 14)
            line((7, 7), (17, 7), (17, 10))
            path.addEllipse(QRectF(11, 12, 8, 8))
            line((18, 19), (21, 22))
        elif name == "bind":
            box(3, 3, 18, 18, 2)
            line((8, 3), (8, 21))
            line((12, 8), (17, 8))
            line((12, 12), (17, 12))
        elif name in {"input", "output"}:
            line((3, 8), (3, 5), (9, 5), (11, 8), (21, 8), (21, 20), (3, 20), (3, 8))
            if name == "input":
                line((8, 14), (16, 14), (13, 11))
                line((16, 14), (13, 17))
            else:
                line((16, 14), (8, 14), (11, 11))
                line((8, 14), (11, 17))
        elif name == "settings":
            for index in range(24):
                angle = math.tau * index / 24
                radius = 9 if index % 3 in {0, 1} else 7
                point = QPointF(
                    12 + radius * math.cos(angle), 12 + radius * math.sin(angle)
                )
                if index == 0:
                    path.moveTo(point)
                else:
                    path.lineTo(point)
            path.closeSubpath()
            path.addEllipse(QRectF(8.5, 8.5, 7, 7))
        elif name == "about":
            path.addEllipse(QRectF(3, 3, 18, 18))
            line((12, 11), (12, 17))
            line((12, 7), (12, 7.2))
        elif name in {"up", "down"}:
            y, end = (16, 8) if name == "up" else (8, 16)
            line((6, y), (12, end), (18, y))
        else:
            painter.restore()
            raise ValueError(f"未知应用图标: {name}")
        painter.drawPath(path)
        painter.restore()

    def pixmap(self, size, mode, state):
        return self.scaledPixmap(size, mode, state, 1.0)

    def scaledPixmap(self, size, mode, state, scale):
        image = QPixmap(
            QSize(round(size.width() * scale), round(size.height() * scale))
        )
        image.setDevicePixelRatio(scale)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        self.paint(painter, QRectF(0, 0, size.width(), size.height()), mode, state)
        painter.end()
        return image


def icon(name: str) -> QIcon:
    return QIcon(_LineIcon(name))


def refresh_icons(app: QApplication) -> None:
    """Qt 可能缓存已有 QIcon 的像素，切换主题后重建这些轻量图标。"""

    def refreshed(value):
        name = value.name()
        return icon(name.removeprefix("koma:")) if name.startswith("koma:") else value

    for widget in app.allWidgets():
        if isinstance(widget, QAbstractButton) and widget.icon().name().startswith(
            "koma:"
        ):
            widget.setIcon(refreshed(widget.icon()))
        elif isinstance(widget, QListWidget):
            for index in range(widget.count()):
                item = widget.item(index)
                if item.icon().name().startswith("koma:"):
                    item.setIcon(refreshed(item.icon()))
