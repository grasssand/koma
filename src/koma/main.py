import os
import sys
from pathlib import Path

from koma.config import ConfigManager
from koma.utils import logger, setup_file_logging


def _report_fatal_error(exc: BaseException, log_path: Path | None) -> None:
    """启动失败只用已有 Qt 应用或系统原生错误框，不启动第二套 GUI。"""
    detail = f"应用启动失败：{type(exc).__name__}: {exc}"
    if log_path:
        detail += f"\n\n详细日志：{log_path}"

    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        if QApplication.instance() is not None:
            QMessageBox.critical(None, "Koma 启动失败", detail)
            return
    except Exception:
        pass

    try:
        if os.name == "nt":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, detail, "Koma 启动失败", 0x10)
        else:
            sys.stderr.write(detail + "\n")
        return
    except Exception:
        pass

    try:
        if log_path:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(detail + "\n")
    except OSError:
        pass


def main() -> int:
    log_path = None
    try:
        manager = ConfigManager()
        config = manager.load()
        if config.app.enable_file_log:
            log_path = setup_file_logging(config.config_dir)

        # Qt 惰性导入，导入和窗口构造失败也能进入系统原生错误提示。
        from koma.ui.app import launch

        return launch(config, manager)
    except Exception as error:
        logger.critical("应用启动失败: %s", error, exc_info=True)
        _report_fatal_error(error, log_path)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
