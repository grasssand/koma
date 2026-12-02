"""应用标识、窗口图标与 Windows 原生标题栏，不替换系统窗口框架。"""

import ctypes
import os
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QWidget

from koma.utils import logger


def set_process_identity() -> None:
    """窗口创建前设置稳定任务栏身份，避免源码运行归组到 Python。"""
    if os.name == "nt":
        try:
            shell = ctypes.WinDLL("shell32", use_last_error=True)
            function = shell.SetCurrentProcessExplicitAppUserModelID
            function.argtypes = [ctypes.c_wchar_p]
            function.restype = ctypes.c_long
            result = function("GrassSand.Koma")
            if result:
                logger.debug("设置任务栏应用身份失败: HRESULT %#x", result)
        except OSError as error:
            logger.debug("当前系统不支持任务栏应用身份: %s", error)


def apply_window_chrome(window: QWidget) -> None:
    if (
        os.name != "nt"
        or not window.isWindow()
        or not window.testAttribute(Qt.WidgetAttribute.WA_WState_Created)
    ):
        return
    from koma.ui.theme import COLORS

    app = QApplication.instance()
    theme = app.property("komaTheme") or "light"
    colors = COLORS[theme]
    try:
        dwm = ctypes.WinDLL("dwmapi", use_last_error=True)
        function = dwm.DwmSetWindowAttribute
        function.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        function.restype = ctypes.c_long
        handle = ctypes.c_void_p(int(window.winId()))
        dark = ctypes.c_int(theme == "dark")
        # Windows 10 早期版本使用 19，当前 Windows 10/11 使用 20。
        if function(handle, 20, ctypes.byref(dark), ctypes.sizeof(dark)):
            function(handle, 19, ctypes.byref(dark), ctypes.sizeof(dark))
        for attribute, key in ((35, "background"), (36, "foreground")):
            value = colors[key].removeprefix("#")
            color = ctypes.c_uint(
                int(value[0:2], 16)
                | int(value[2:4], 16) << 8
                | int(value[4:6], 16) << 16
            )
            # 原生 caption/text 颜色为 Windows 11 能力；旧系统仍使用上述暗色属性。
            function(handle, attribute, ctypes.byref(color), ctypes.sizeof(color))
    except OSError as error:
        logger.debug("无法更新原生窗口标题栏: %s", error)


class _WindowChrome(QObject):
    def eventFilter(self, watched, event):
        if (
            isinstance(watched, QWidget)
            and watched.isWindow()
            and event.type() in {QEvent.Type.Show, QEvent.Type.WinIdChange}
            and not watched.property("komaChromeQueued")
        ):
            watched.setProperty("komaChromeQueued", True)

            def update():
                watched.setProperty("komaChromeQueued", False)
                apply_window_chrome(watched)

            QTimer.singleShot(0, watched, update)
        return super().eventFilter(watched, event)


def initialize_application(app: QApplication) -> None:
    app.setApplicationName("Koma")
    app.setApplicationDisplayName("Koma")
    app.setOrganizationName("GrassSand")
    image = QIcon(str(Path(__file__).resolve().parents[1] / "resources" / "koma.ico"))
    if image.isNull():
        raise RuntimeError("应用图标资源无法读取: koma/resources/koma.ico")
    app.setWindowIcon(image)
    if not hasattr(app, "_koma_window_chrome"):
        app._koma_window_chrome = _WindowChrome(app)
        app.installEventFilter(app._koma_window_chrome)


def refresh_window_chrome(app: QApplication) -> None:
    for window in app.topLevelWidgets():
        apply_window_chrome(window)
