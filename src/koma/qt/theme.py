"""Fusion 主题、统一颜色和系统字体回退。"""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from koma.config import GlobalConfig

COLORS = {
    "light": {
        "background": "#f5f6f8",
        "surface": "#ffffff",
        "foreground": "#202124",
        "border": "#d9dde3",
        "accent": "#2563eb",
    },
    "dark": {
        "background": "#17191d",
        "surface": "#21242b",
        "foreground": "#e7eaf0",
        "border": "#3b414c",
        "accent": "#7aa2ff",
    },
}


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
    app.setStyle("Fusion")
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
    app.setFont(log_font, "QPlainTextEdit")
    app.setProperty("komaTheme", theme)
    app.setStyleSheet(f"""
        QWidget {{ selection-background-color: {colors["accent"]}; }}
        QMainWindow, QDialog {{ background: {colors["background"]}; }}
        QPushButton {{ min-height: 32px; padding: 0 12px; border: 1px solid {colors["border"]}; border-radius: 6px; background: {colors["surface"]}; }}
        QPushButton:hover {{ border-color: {colors["accent"]}; }}
        QLineEdit, QComboBox, QSpinBox {{ min-height: 28px; padding: 0 6px; }}
        QGroupBox {{ border: 1px solid {colors["border"]}; border-radius: 6px; margin-top: 12px; padding: 12px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 8px; }}
        QFrame[card="true"] {{ background: {colors["surface"]}; border: 1px solid {colors["border"]}; border-radius: 6px; }}
        QLabel#pageTitle {{ font-size: 18px; font-weight: 600; margin-bottom: 8px; }}
        QTableView, QListView, QTreeView {{ background: {colors["surface"]}; alternate-background-color: {colors["background"]}; }}
        QListWidget#navigation {{ border: none; background: transparent; outline: none; }}
        QListWidget#navigation::item {{ min-height: 36px; padding: 2px 10px; border-radius: 6px; }}
        QListWidget#navigation::item:hover {{ background: {colors["surface"]}; }}
        QListWidget#navigation::item:selected {{ background: {colors["accent"]}; color: {COLORS["dark" if theme == "light" else "light"]["foreground"]}; }}
        QSplitter::handle {{ background: {colors["border"]}; }}
    """)
    from koma.qt.icons import refresh_icons

    refresh_icons(app)
    from koma.qt.platform import refresh_window_chrome

    refresh_window_chrome(app)
    QTimer.singleShot(0, app, lambda: refresh_window_chrome(app))
