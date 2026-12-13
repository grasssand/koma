"""主题、统一颜色和系统字体回退。"""

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QProxyStyle, QStyle

from koma.config import GlobalConfig

COLORS = {
    "light": {
        "background": "#faf4ed",
        "surface": "#fffaf3",
        "foreground": "#464261",
        "border": "#9893a5",
        "accent": "#d7827e",
    },  # Rosé Pine dawn 主题色
    "dark": {
        "background": "#191724",
        "surface": "#1f1d2e",
        "foreground": "#e0def4",
        "border": "#6e6a86",
        "accent": "#ebbcba",
    },  # Rosé Pine 主题色
}


class _FlatInputStyle(QProxyStyle):
    """仅绘制输入控件的纯色外框和小箭头，交互与布局仍沿用 Fusion。"""

    _SPIN_ARROWS = (
        (
            QStyle.SubControl.SC_SpinBoxUp,
            True,
            QAbstractSpinBox.StepEnabledFlag.StepUpEnabled,
        ),
        (
            QStyle.SubControl.SC_SpinBoxDown,
            False,
            QAbstractSpinBox.StepEnabledFlag.StepDownEnabled,
        ),
    )

    def __init__(self):
        super().__init__("Fusion")
        self._arrow = QPainterPath()
        self._arrow.moveTo(-3, -1.5)
        self._arrow.lineTo(0, 1.5)
        self._arrow.lineTo(3, -1.5)

    def drawComplexControl(self, control, option, painter, widget=None):
        if control == QStyle.ComplexControl.CC_ComboBox:
            frame = QStyle.SubControl.SC_ComboBoxFrame
        elif control == QStyle.ComplexControl.CC_SpinBox:
            frame = QStyle.SubControl.SC_SpinBoxFrame
        else:
            super().drawComplexControl(control, option, painter, widget)
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if option.subControls & frame:
            border = option.palette.color(
                QPalette.ColorRole.Highlight
                if option.state & QStyle.StateFlag.State_HasFocus
                else QPalette.ColorRole.Mid
            )
            painter.setPen(QPen(border, 1) if option.frame else Qt.PenStyle.NoPen)
            painter.setBrush(option.palette.brush(QPalette.ColorRole.Base))
            painter.drawRoundedRect(
                QRectF(option.rect).adjusted(0.5, 0.5, -0.5, -0.5), 6, 6
            )
        if control == QStyle.ComplexControl.CC_ComboBox:
            self._draw_arrow(
                painter, option, control, QStyle.SubControl.SC_ComboBoxArrow, widget
            )
        else:
            for part, up, step in self._SPIN_ARROWS:
                self._draw_arrow(
                    painter,
                    option,
                    control,
                    part,
                    widget,
                    up=up,
                    enabled=bool(option.stepEnabled & step),
                )
        painter.restore()

    def _draw_arrow(
        self, painter, option, control, part, widget, *, up=False, enabled=True
    ):
        if not option.subControls & part:
            return
        enabled = enabled and bool(option.state & QStyle.StateFlag.State_Enabled)
        group = (
            option.palette.currentColorGroup()
            if enabled
            else QPalette.ColorGroup.Disabled
        )
        hovered = (
            enabled
            and option.activeSubControls & part
            and option.state
            & (QStyle.StateFlag.State_MouseOver | QStyle.StateFlag.State_Sunken)
        )
        color = option.palette.color(
            group, QPalette.ColorRole.Highlight if hovered else QPalette.ColorRole.Text
        )
        pen = QPen(color, 1.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.save()
        painter.translate(
            QRectF(self.subControlRect(control, option, part, widget)).center()
        )
        if up:
            painter.scale(1, -1)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self._arrow)
        painter.restore()


def resolved_theme(app: QApplication, requested: str) -> str:
    if requested in {"light", "dark"}:
        return requested
    if app.styleHints().colorScheme() == Qt.ColorScheme.Dark:
        return "dark"
    return "light"


def _font(requested: str, size: int, *, monospace: bool = False) -> QFont:
    families = set(QFontDatabase.families())
    fallback = QFontDatabase.systemFont(
        QFontDatabase.SystemFont.FixedFont
        if monospace
        else QFontDatabase.SystemFont.GeneralFont
    )
    choices = [
        requested,
        "Noto Sans Mono CJK SC" if monospace else "Noto Sans CJK SC",
        "Microsoft YaHei UI",
        "Microsoft YaHei",
        "PingFang SC",
        fallback.family(),
    ]
    selected = next((name for name in choices if name in families), fallback.family())
    result = QFont(selected, size)
    if monospace:
        result.setStyleHint(QFont.StyleHint.Monospace)
    return result


def apply_theme(app: QApplication, config: GlobalConfig) -> None:
    """保存成功后调用，所有现存 Qt 窗口同时更新。"""
    theme = resolved_theme(app, config.app.theme)
    colors = COLORS[theme]
    app.setStyle(_FlatInputStyle())
    palette = QPalette()
    for role, key in (
        (QPalette.ColorRole.Window, "background"),
        (QPalette.ColorRole.Base, "surface"),
        (QPalette.ColorRole.AlternateBase, "background"),
        (QPalette.ColorRole.Button, "surface"),
        (QPalette.ColorRole.ToolTipBase, "surface"),
        (QPalette.ColorRole.ToolTipText, "foreground"),
        (QPalette.ColorRole.WindowText, "foreground"),
        (QPalette.ColorRole.Text, "foreground"),
        (QPalette.ColorRole.ButtonText, "foreground"),
        (QPalette.ColorRole.Highlight, "accent"),
        (QPalette.ColorRole.Link, "accent"),
        (QPalette.ColorRole.Mid, "border"),
    ):
        palette.setColor(role, QColor(colors[key]))
    palette.setColor(
        QPalette.ColorRole.HighlightedText,
        QColor(COLORS["dark" if theme == "light" else "light"]["foreground"]),
    )
    palette.setColor(
        QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(colors["border"])
    )
    palette.setColor(
        QPalette.ColorGroup.Disabled,
        QPalette.ColorRole.ButtonText,
        QColor(colors["border"]),
    )
    app.setPalette(palette)
    app.setFont(_font(config.app.font, config.app.font_size))
    log_font = _font(
        config.app.monospace_font, config.app.list_font_size, monospace=True
    )
    log_family = log_font.family().replace("\\", "\\\\").replace('"', '\\"')
    # 样式表会覆盖新控件的类默认字体，统一在样式表中指定以保证启动时也生效。
    app.setProperty("komaTheme", theme)
    app.setStyleSheet(f"""
        QWidget {{ selection-background-color: {colors["accent"]}; }}
        QMainWindow, QDialog {{ background: {colors["background"]}; }}
        QPushButton {{ min-height: 32px; padding: 0 12px; border: 1px solid {colors["border"]}; border-radius: 6px; background: {colors["surface"]}; }}
        QPushButton:hover {{ border-color: {colors["accent"]}; }}
        QLineEdit {{ min-height: 28px; padding: 0 6px; background: {colors["surface"]}; color: {colors["foreground"]}; border: 1px solid {colors["border"]}; border-radius: 6px; }}
        QLineEdit:focus {{ border-color: {colors["accent"]}; }}
        QComboBox QLineEdit, QAbstractSpinBox QLineEdit {{ min-height: 0; padding: 0; border: none; border-radius: 0; background: transparent; }}
        QComboBox, QAbstractSpinBox {{ min-height: 28px; }}
        QComboBox {{ combobox-popup: 0; }}
        QPlainTextEdit, QTextEdit, QListView, QTableView, QTreeView {{ background: {colors["surface"]}; color: {colors["foreground"]}; border: 1px solid {colors["border"]}; border-radius: 6px; padding: 2px; }}
        QHeaderView {{ background: {colors["surface"]}; color: {colors["foreground"]}; }}
        QHeaderView::section {{ background: {colors["surface"]}; color: {colors["foreground"]}; border: none; border-right: 1px solid {colors["border"]}; border-bottom: 1px solid {colors["border"]}; padding: 2px 3px; }}
        QHeaderView::section:horizontal:last, QHeaderView::section:horizontal:only-one {{ border-right: none; }}
        QTableCornerButton::section {{ background: {colors["surface"]}; border: 1px solid {colors["border"]}; }}
        QHeaderView::section:hover:enabled {{ background: {colors["accent"]}; color: {COLORS["dark" if theme == "light" else "light"]["foreground"]}; }}
        QHeaderView::section:disabled {{ color: {colors["border"]}; }}
        QPlainTextEdit {{ font-family: "{log_family}"; font-size: {log_font.pointSize()}pt; }}
        QTabWidget::pane {{ background: {colors["background"]}; border: 1px solid {colors["border"]}; border-radius: 6px; }}
        QTabBar::tab {{ background: {colors["surface"]}; color: {colors["foreground"]}; border: 1px solid {colors["border"]}; border-bottom: none; border-top-left-radius: 6px; border-top-right-radius: 6px; padding: 6px 12px; margin-right: 2px; }}
        QTabBar::tab:selected {{ background: {colors["accent"]}; color: {COLORS["dark" if theme == "light" else "light"]["foreground"]}; border-color: {colors["accent"]}; }}
        QTabBar::tab:hover:!selected {{ color: {colors["accent"]}; border-color: {colors["accent"]}; }}
        QTabBar::tab:disabled {{ color: {colors["border"]}; }}
        QGroupBox {{ border: 1px solid {colors["border"]}; border-radius: 6px; margin-top: 12px; padding: 12px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 8px; }}
        QFrame[card="true"] {{ background: {colors["surface"]}; border: 1px solid {colors["border"]}; border-radius: 6px; }}
        QLabel#pageDescription {{ color: {colors["foreground"]}; background: {colors["surface"]}; border-left: 3px solid {colors["accent"]}; border-radius: 6px; padding: 10px 12px; }}
        QLabel#pageTitle {{ font-size: 18px; font-weight: 600; margin-bottom: 8px; }}
        QLabel#optionHint {{ color: {colors["border"]}; }}
        QTableView, QListView, QListWidget, QTreeView, QTreeWidget {{ font-size: {config.app.list_font_size}pt; background: {colors["surface"]}; alternate-background-color: {colors["background"]}; }}
        QListWidget#navigation {{ font-size: {config.app.font_size}pt; border: none; border-radius: 0; padding: 0; background: transparent; outline: none; }}
        QListWidget#navigation::item {{ min-height: 36px; padding: 2px 10px; border-radius: 6px; }}
        QListWidget#navigation::item:hover {{ background: {colors["surface"]}; }}
        QListWidget#navigation::item:selected {{ background: {colors["accent"]}; color: {COLORS["dark" if theme == "light" else "light"]["foreground"]}; }}
        QSplitter::handle {{ background: {colors["border"]}; }}
    """)
    from koma.ui.icons import refresh_icons

    refresh_icons(app)
    from koma.ui.platform import refresh_window_chrome

    refresh_window_chrome(app)
    QTimer.singleShot(0, app, lambda: refresh_window_chrome(app))
