"""全局设置与关于页面；先持久化独立候选，再更新共享配置。"""

import json
import re
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from typing import ClassVar

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QPixmap
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFontComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import koma
from koma.config import IMG_OUTPUT_FORMATS, ConfigManager, GlobalConfig
from koma.core.upscale.devices import device_choices
from koma.ui.forms import IntegerSlider, OptionsForm, UpscaleDeviceCombo
from koma.ui.tasks import TaskManager
from koma.ui.theme import apply_theme
from koma.utils import (
    get_log_file_path,
    logger,
    remove_file_logging,
    setup_file_logging,
)


class SettingsPage(QWidget):
    """设置编辑不影响排队或运行任务已经捕获的配置快照。"""

    saved = Signal()
    upscale_preferences_saved = Signal()
    model_manager_requested = Signal()

    FILTER_LABELS: ClassVar[dict[str, str]] = {
        "convert": "需要转换的图片格式",
        "passthrough": "直接复制的图片格式",
        "archive": "归档文件格式",
        "document": "文档格式",
        "misc_whitelist": "杂项文件白名单（完整文件名）",
    }

    def __init__(
        self,
        config: GlobalConfig,
        tasks: TaskManager,
        manager: ConfigManager,
        parent: QWidget | None = None,
        *,
        upscale_devices: tuple[tuple[str, str], ...] | None = None,
    ):
        super().__init__(parent)
        self.config = config
        self.tasks = tasks
        self.manager = manager
        self.editors: dict[str, QPlainTextEdit] = {}
        self._reply: QNetworkReply | None = None
        self._update_timed_out = False
        self._automatic_update = False
        self.network = QNetworkAccessManager(self)
        self.update_timeout = QTimer(self)
        self.update_timeout.setSingleShot(True)
        self.update_timeout.setInterval(5000)
        self.update_timeout.timeout.connect(self._timeout_update)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)
        title = QLabel("设置")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self._build_app()
        self._build_scanner()
        self._build_converter()
        self._build_upscaler(
            device_choices() if upscale_devices is None else upscale_devices
        )
        self._build_deduplicator()
        self._build_extensions()
        self._build_about()

        buttons = QHBoxLayout()
        self.status = QLabel("更改将在保存成功后生效；正在运行的任务不受影响。")
        self.status.setWordWrap(True)
        buttons.addWidget(self.status, 1)
        self.reload_button = QPushButton("放弃未保存更改")
        self.reload_button.clicked.connect(self._discard)
        buttons.addWidget(self.reload_button)
        self.save_button = QPushButton("保存设置")
        self.save_button.setMinimumHeight(32)
        self.save_button.clicked.connect(self._save)
        buttons.addWidget(self.save_button)
        layout.addLayout(buttons)
        self._load_values()

    def _tab(self, title: str) -> QVBoxLayout:
        area = QScrollArea()
        area.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)
        area.setWidget(content)
        self.tabs.addTab(area, title)
        return layout

    @staticmethod
    def _spin(minimum: int, maximum: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setKeyboardTracking(False)
        return spin

    @staticmethod
    def _note(text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        return label

    def _reset_button(self, section: str) -> QPushButton:
        button = QPushButton("恢复本节默认值")
        button.clicked.connect(lambda: self._reset_section(section))
        return button

    def _build_app(self) -> None:
        layout = self._tab("常规")
        group = QGroupBox("窗口与外观")
        form = QFormLayout(group)
        self.window_width = self._spin(900, 32767)
        self.window_height = self._spin(640, 32767)
        size = QHBoxLayout()
        size.addWidget(self.window_width)
        size.addWidget(QLabel("×"))
        size.addWidget(self.window_height)
        form.addRow("启动窗口宽 × 高", size)
        self.theme = QComboBox()
        for label, value in (
            ("跟随系统", "system"),
            ("浅色", "light"),
            ("深色", "dark"),
        ):
            self.theme.addItem(label, value)
        form.addRow("界面主题", self.theme)
        self.ui_font = QFontComboBox()
        self.log_font = QFontComboBox()
        form.addRow("界面字体", self.ui_font)
        form.addRow("日志字体", self.log_font)
        self.font_size = self._spin(8, 72)
        self.list_font_size = self._spin(8, 72)
        form.addRow("界面字号", self.font_size)
        form.addRow("列表 / 日志字号", self.list_font_size)
        layout.addWidget(group)
        layout.addWidget(
            self._note("主题和字体保存后立即应用；窗口大小在下次启动时使用。")
        )
        log_group = QGroupBox("日志")
        log_layout = QVBoxLayout(log_group)
        self.enable_file_log = QCheckBox("保存本地日志文件")
        log_layout.addWidget(self.enable_file_log)
        log_path = self._note(f"日志路径：{get_log_file_path(self.config.config_dir)}")
        log_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        log_layout.addWidget(log_path)
        log_layout.addWidget(
            self._note("关闭后只在界面中显示日志，不删除已有日志文件；保存后立即生效。")
        )
        layout.addWidget(log_group)
        update_group = QGroupBox("更新")
        update_layout = QVBoxLayout(update_group)
        self.check_update_on_startup = QCheckBox("启动时检查更新")
        update_layout.addWidget(self.check_update_on_startup)
        update_layout.addWidget(
            self._note(
                "默认关闭。开启后在下次启动时后台连接发布服务器，5 秒超时，不阻塞界面。"
            )
        )
        layout.addWidget(update_group)
        layout.addWidget(self._reset_button("app"))
        layout.addStretch()

    def _build_scanner(self) -> None:
        layout = self._tab("扫描清理")
        self.enable_ad_scan = QCheckBox("默认开启广告二维码检测")
        self.enable_custom_ad_scan = QCheckBox("默认开启自定义广告图库检测")
        self.enable_archive_scan = QCheckBox("默认处理归档文件")
        layout.addWidget(self.enable_ad_scan)
        layout.addWidget(self.enable_custom_ad_scan)
        layout.addWidget(self.enable_archive_scan)
        layout.addWidget(
            self._note(
                "二维码白名单按 URL 主机域名匹配，包含主域及其子域，不是任意子串匹配。"
            )
        )
        self.editors["qr"] = QPlainTextEdit()
        self.editors["qr"].setPlaceholderText("白名单域名，一行一个，例如 pixiv.net")
        layout.addWidget(QLabel("二维码白名单（一行一个，也支持空格或逗号分隔）"))
        layout.addWidget(self.editors["qr"], 1)
        layout.addWidget(self._reset_button("scanner"))

    def _build_converter(self) -> None:
        layout = self._tab("格式转换")
        group = QGroupBox("转换器默认参数")
        form = QFormLayout(group)
        self._converter_form = form
        self.max_workers = self._spin(0, 2147483647)
        self.max_workers.setSpecialValueText("自动（CPU 核心数的 75%）")
        form.addRow("同时转换的图片/任务数", self.max_workers)
        self.output_format = QComboBox()
        self.output_format.addItems(IMG_OUTPUT_FORMATS)
        form.addRow("默认格式", self.output_format)
        self.quality = IntegerSlider(1, 100, self.config.converter.quality)
        self.quality.number.setKeyboardTracking(False)
        form.addRow("默认质量", self.quality)
        self.lossless = QCheckBox("启用")
        self.lossless.toggled.connect(
            lambda checked: self.quality.setEnabled(not checked)
        )
        form.addRow("默认编码器无损模式", self.lossless)
        self.webp_compression_level = self._spin(0, 6)
        form.addRow("WebP 压缩等级 (0–6)", self.webp_compression_level)
        self.webp_preset = QComboBox()
        for label, value in (
            ("通用（可调压缩等级）", "default"),
            ("绘图（漫画推荐）", "drawing"),
            ("图片", "picture"),
            ("照片", "photo"),
            ("图标", "icon"),
            ("文本", "text"),
        ):
            self.webp_preset.addItem(label, value)
        self.webp_preset.setToolTip(
            "图像预设固定使用压缩等级 4；自定义压缩等级请选择通用预设（default）。"
            "无损模式（包括质量 100）不使用图像预设。"
        )
        form.addRow("WebP 有损图像预设", self.webp_preset)
        self.output_format.currentIndexChanged.connect(self._update_webp_controls)
        self.lossless.toggled.connect(self._update_webp_controls)
        self.quality.value_changed.connect(self._update_webp_controls)
        self.webp_preset.currentIndexChanged.connect(self._update_webp_controls)
        self._update_webp_controls()
        layout.addWidget(group)
        layout.addWidget(
            self._note(
                "0 个并发任务表示自动（约为 CPU 核心数的 75%）。无损指编码器对输入样本无损，"
                "色彩转换仍可能改变原图像素；AVIF SVT 仅支持 4:2:0，AOM 可支持 4:4:4。"
                "有损 WebP 默认使用绘图预设（drawing），固定为 4 级；"
                "通用预设（default）可调压缩等级，无损时不使用图像预设。"
            )
        )
        layout.addStretch()

    def _update_webp_controls(self) -> None:
        is_webp = self.output_format.currentText() == "webp"
        lossless = self.lossless.isChecked() or self.quality.value() == 100
        preset_mode = not lossless and self.webp_preset.currentData() != "default"
        if is_webp and preset_mode:
            self.webp_compression_level.setValue(4)
        self.webp_compression_level.setEnabled(not preset_mode)
        self._converter_form.setRowVisible(self.webp_compression_level, is_webp)
        self._converter_form.setRowVisible(self.webp_preset, is_webp and not lossless)

    def _build_upscaler(self, devices: tuple[tuple[str, str], ...]) -> None:
        layout = self._tab("高清放大")
        group = QGroupBox("默认参数")
        form = QVBoxLayout(group)
        self.upscale_device = UpscaleDeviceCombo(devices, self.config.upscaler.device)
        network = QComboBox()
        network.setMinimumContentsLength(9)
        self.upscale_preferences = OptionsForm(
            self.config.upscaler,
            inline_after={"color_model": network},
            controls_override={"color_network": network, "device": self.upscale_device},
            embedded_fields={"color_network"},
        )
        self.upscale_preferences.layout().setContentsMargins(0, 0, 0, 0)
        form.addWidget(self.upscale_preferences)
        layout.addWidget(group)
        self.upscale_manage_models = QPushButton("管理模型")
        self.upscale_manage_models.clicked.connect(self.model_manager_requested)
        layout.addWidget(self.upscale_manage_models)
        layout.addStretch()

    def _build_deduplicator(self) -> None:
        self._dedupe_tab_index = self.tabs.count()
        layout = self._tab("归档查重")
        layout.addWidget(
            self._note(
                "文件夹 / 文件名解析正则（Python Regex）。必须包含命名分组 "
                "(?P<artist>...)（作者 / 社团）和 (?P<title>...)（作品标题）；"
                "可选 (?P<series>...)（系列）。\n"
                "示例名称：(C99) [社团 (作者)] 标题 (Vol.1) [中国翻訳] [DL版]"
            )
        )
        self.editors["regex"] = QPlainTextEdit()
        layout.addWidget(self.editors["regex"], 1)
        layout.addWidget(self._reset_button("deduplicator"))

    def _build_extensions(self) -> None:
        layout = self._tab("过滤规则")
        layout.addWidget(
            self._note(
                "扩展名用空格、逗号或换行分隔，例如 .jpg .png。"
                "文件名规则按小写全名匹配，不使用通配符或正则。\n"
                "扫描清理按图片扩展名和杂项白名单识别文件；非图片且不在白名单中的文件会列为清理项。"
            )
        )
        for name, label in self.FILTER_LABELS.items():
            layout.addWidget(QLabel(label))
            editor = QPlainTextEdit()
            editor.setMinimumHeight(72)
            editor.setMaximumHeight(110)
            self.editors[name] = editor
            layout.addWidget(editor)
        layout.addWidget(self._reset_button("extensions"))

    def _build_about(self) -> None:
        layout = self._tab("关于")
        resources = Path(koma.__file__).resolve().parent / "resources"
        pixmap = QPixmap(str(resources / "koma.ico"))
        if not pixmap.isNull():
            icon = QLabel()
            icon.setPixmap(
                pixmap.scaled(
                    72,
                    72,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            layout.addWidget(icon, alignment=Qt.AlignmentFlag.AlignHCenter)
        title = QLabel("Koma · 漫画工具箱")
        title.setObjectName("pageTitle")
        layout.addWidget(title, alignment=Qt.AlignmentFlag.AlignHCenter)
        version = QLabel(f"v{koma.__version__}")
        version.setEnabled(False)
        layout.addWidget(version, alignment=Qt.AlignmentFlag.AlignHCenter)
        copyright_label = QLabel("Copyright © 2026 GrassSand · MIT License")
        layout.addWidget(copyright_label, alignment=Qt.AlignmentFlag.AlignHCenter)
        description = self._note(
            "本地漫画整理工具，支持扫描清理、重命名、格式转换、归档查重、合集装订。"
        )
        description.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(description)
        operation_note = self._note(
            "文件操作可能删除、重命名或覆盖文件，请先确认输入路径并保留备份。"
        )
        operation_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(operation_note)
        # 同列按钮共享最大 sizeHint，字体变化后由布局重新计算宽度。
        links = QWidget()
        buttons = QVBoxLayout(links)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(layout.spacing())
        for label, url in (
            ("项目主页", koma.__repository__),
            ("获取最新版本", koma.__releases__),
            ("提交问题", koma.__issue_tracker__),
        ):
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, url=url: self._open_url(url))
            buttons.addWidget(button)
        licenses = QPushButton("打开第三方许可证与通知目录")
        licenses.clicked.connect(self._open_licenses)
        buttons.addWidget(licenses)
        self.btn_update = QPushButton("检查更新")
        self.btn_update.clicked.connect(lambda: self._check_update())
        buttons.addWidget(self.btn_update)
        layout.addWidget(links, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.update_status = self._note("默认仅手动检查；可开启启动时检查更新。")
        self.update_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.update_status)
        layout.addStretch(1)
        disclaimer = self._note(
            "免责声明：\n本软件仅供学习交流使用。广告检测和查重可能存在误判。"
            "在执行删除操作前，请务必仔细核对文件。"
        )
        disclaimer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        disclaimer.setEnabled(False)
        layout.addWidget(disclaimer)

    @staticmethod
    def _tokens(editor: QPlainTextEdit) -> set[str]:
        return set(editor.toPlainText().replace(",", " ").split())

    def _load_section(self, name: str, section) -> None:
        if name == "app":
            self.window_width.setValue(section.width)
            self.window_height.setValue(section.height)
            self.theme.setCurrentIndex(self.theme.findData(section.theme))
            self.ui_font.setCurrentFont(QFont(section.font))
            self.log_font.setCurrentFont(QFont(section.monospace_font))
            self.font_size.setValue(section.font_size)
            self.list_font_size.setValue(section.list_font_size)
            self.enable_file_log.setChecked(section.enable_file_log)
            self.check_update_on_startup.setChecked(section.check_update_on_startup)
        elif name == "converter":
            self.max_workers.setValue(section.max_workers)
            self.output_format.setCurrentText(section.format)
            self.quality.setValue(section.quality)
            self.lossless.setChecked(section.lossless)
            self.quality.setEnabled(not section.lossless)
            self.webp_compression_level.setValue(section.webp_compression_level)
            self.webp_preset.setCurrentIndex(
                self.webp_preset.findData(section.webp_preset)
            )
        elif name == "scanner":
            self.enable_ad_scan.setChecked(section.enable_ad_scan)
            self.enable_custom_ad_scan.setChecked(section.enable_custom_ad_scan)
            self.enable_archive_scan.setChecked(section.enable_archive_scan)
            self.editors["qr"].setPlainText("\n".join(sorted(section.qr_whitelist)))
        elif name == "upscaler":
            self.upscale_preferences.load_upscale_preferences(section)
            self.upscale_device.set_device(section.device)
        elif name == "deduplicator":
            self.editors["regex"].setPlainText(section.comic_dir_regex)
        elif name == "extensions":
            for field_name in self.FILTER_LABELS:
                self.editors[field_name].setPlainText(
                    " ".join(sorted(getattr(section, field_name)))
                )

    def _load_values(self) -> None:
        for name in ("app", "converter", "scanner", "deduplicator", "extensions"):
            self._load_section(name, getattr(self.config, name))
        self._reload_upscale_preferences()

    def _reload_upscale_preferences(self) -> None:
        self._load_section("upscaler", self.config.upscaler)
        self._loaded_upscale_preferences = self.upscale_preferences.value(
            validate=False
        )

    def refresh_upscale_preferences(self) -> None:
        """进入设置页时，更新从工具页记住的偏好并保留未保存更改。"""
        if (
            self.config.upscaler != self._loaded_upscale_preferences
            and self.upscale_preferences.value(validate=False)
            == self._loaded_upscale_preferences
        ):
            self._reload_upscale_preferences()

    def _discard(self) -> None:
        answer = QMessageBox.question(
            self,
            "放弃更改",
            "放弃当前尚未保存的设置更改，重新载入已生效的配置？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._load_values()
            self.status.setText("已重新载入当前配置。")

    def _reset_section(self, section: str) -> None:
        answer = QMessageBox.question(
            self,
            "确认重置",
            f"将 [{section}] 恢复为默认值？保存后才会生效。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self._load_section(section, self.manager.get_default_section(section))
        except Exception as exc:
            logger.error("重置设置失败: %s", exc)
            QMessageBox.warning(self, "重置失败", str(exc))
            return
        self.status.setText("本节已恢复默认值，尚未保存。")

    def _candidate(self) -> GlobalConfig:
        """所有输入校验均发生于持久化和共享对象变更之前。"""
        for spin in (
            self.window_width,
            self.window_height,
            self.font_size,
            self.list_font_size,
            self.max_workers,
            self.quality.number,
            self.webp_compression_level,
        ):
            if not spin.hasAcceptableInput():
                spin.setFocus()
                raise ValueError("请输入范围内的有效整数。")
            spin.interpretText()
        regex = self.editors["regex"].toPlainText().strip()
        try:
            compiled = re.compile(regex)
        except re.error as exc:
            self.tabs.setCurrentIndex(self._dedupe_tab_index)
            self.editors["regex"].setFocus()
            raise ValueError(f"查重正则无效：{exc}") from exc
        if not {"artist", "title"} <= compiled.groupindex.keys():
            self.tabs.setCurrentIndex(self._dedupe_tab_index)
            self.editors["regex"].setFocus()
            raise ValueError("查重正则必须包含 artist 和 title 命名分组。")
        candidate = deepcopy(self.config)
        candidate.app.width = self.window_width.value()
        candidate.app.height = self.window_height.value()
        candidate.app.theme = self.theme.currentData()
        candidate.app.font = self.ui_font.currentFont().family()
        candidate.app.monospace_font = self.log_font.currentFont().family()
        candidate.app.font_size = self.font_size.value()
        candidate.app.list_font_size = self.list_font_size.value()
        candidate.app.enable_file_log = self.enable_file_log.isChecked()
        candidate.app.check_update_on_startup = self.check_update_on_startup.isChecked()
        candidate.converter.max_workers = self.max_workers.value()
        candidate.converter.format = self.output_format.currentText()
        candidate.converter.quality = self.quality.value()
        candidate.converter.lossless = self.lossless.isChecked()
        candidate.converter.webp_compression_level = self.webp_compression_level.value()
        candidate.converter.webp_preset = self.webp_preset.currentData()
        candidate.deduplicator.comic_dir_regex = regex
        candidate.scanner.enable_ad_scan = self.enable_ad_scan.isChecked()
        candidate.scanner.enable_custom_ad_scan = self.enable_custom_ad_scan.isChecked()
        candidate.scanner.enable_archive_scan = self.enable_archive_scan.isChecked()
        candidate.scanner.qr_whitelist = sorted(self._tokens(self.editors["qr"]))
        for name in self.FILTER_LABELS:
            setattr(candidate.extensions, name, self._tokens(self.editors[name]))
        upscale_preferences = self.upscale_preferences.value(validate=False)
        if upscale_preferences != self._loaded_upscale_preferences:
            candidate.upscaler = upscale_preferences
        return candidate

    def _apply_config(self, candidate: GlobalConfig) -> None:
        """保留共享根对象及所有子配置对象的身份。"""
        for name in (
            "app",
            "converter",
            "extensions",
            "scanner",
            "deduplicator",
            "upscaler",
        ):
            source = getattr(candidate, name)
            target = getattr(self.config, name)
            for config_field in fields(source):
                setattr(
                    target,
                    config_field.name,
                    deepcopy(getattr(source, config_field.name)),
                )

    def _save(self) -> bool:
        try:
            candidate = self._candidate()
            self.manager.save(candidate)
        except Exception as exc:
            logger.error("保存设置失败: %s", exc)
            QMessageBox.warning(self, "保存失败", str(exc))
            return False

        upscale_changed = candidate.upscaler != self.config.upscaler
        self._apply_config(candidate)
        self._reload_upscale_preferences()
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, self.config)
        log_warning = ""
        if self.config.app.enable_file_log:
            path = setup_file_logging(self.config.config_dir)
            if path is None:
                log_warning = "但无法创建日志文件，请检查日志目录权限。"
            else:
                logger.info("运行日志已开启: %s", path)
        else:
            remove_file_logging()
            logger.info("运行日志已关闭，已有日志文件保留。")
        self.status.setText(f"配置已保存，主题与字体已应用。{log_warning}")
        if log_warning:
            QMessageBox.warning(self, "配置已保存", log_warning)
        if upscale_changed:
            self.upscale_preferences_saved.emit()
        self.saved.emit()
        return True

    def _open_licenses(self) -> None:
        directory = Path(koma.__file__).resolve().parent / "resources" / "licenses"
        if not directory.is_dir():
            QMessageBox.information(
                self,
                "许可证目录不存在",
                f"当前安装中尚无第三方许可证与通知目录：\n{directory}\n"
                "本操作不会创建空目录。",
            )
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory))):
            QMessageBox.warning(self, "无法打开目录", str(directory))

    def _open_url(self, url: str) -> None:
        target = QUrl(url)
        if (
            not target.isValid()
            or target.scheme() not in {"https", "http"}
            or not target.host()
        ):
            QMessageBox.warning(self, "无法打开链接", f"无效的网页链接：{url}")
            return
        if not QDesktopServices.openUrl(target):
            QMessageBox.warning(self, "无法打开链接", f"无法启动浏览器：{url}")

    def check_startup_update(self) -> None:
        """仅按已保存的启动选项检查，失败时不弹出阻断式提示。"""
        if self.config.app.check_update_on_startup:
            self._check_update(automatic=True)

    def _check_update(self, *, automatic: bool = False) -> None:
        if self._reply is not None:
            return
        url = QUrl(koma.__api_releases__)
        if not url.isValid() or url.scheme() not in {"https", "http"} or not url.host():
            self.update_status.setText("未配置有效的发布 API 地址。")
            logger.warning("检查更新失败: 未配置有效的发布 API 地址。")
            if not automatic:
                QMessageBox.warning(self, "检查更新失败", "未配置有效的发布 API 地址。")
            return
        request = QNetworkRequest(url)
        request.setRawHeader(b"User-Agent", b"Koma-App")
        request.setRawHeader(b"Accept", b"application/vnd.github+json")
        request.setTransferTimeout(5000)
        self.btn_update.setEnabled(False)
        self.btn_update.setText("检查中…")
        self.update_status.setText("正在获取最新发布信息（5 秒超时）…")
        self._automatic_update = automatic
        self._update_timed_out = False
        self._reply = self.network.get(request)
        self._reply.finished.connect(self._finish_update)
        self.update_timeout.start()

    def _timeout_update(self) -> None:
        if self._reply is not None:
            self._update_timed_out = True
            self._reply.abort()

    def _finish_update(self) -> None:
        reply = self._reply
        if reply is None:
            return
        self.update_timeout.stop()
        self._reply = None
        automatic = self._automatic_update
        self.btn_update.setEnabled(True)
        self.btn_update.setText("检查更新")
        try:
            if self._update_timed_out:
                raise ValueError("请求超过 5 秒，已停止检查。")
            if reply.error() != QNetworkReply.NetworkError.NoError:
                raise ValueError(reply.errorString())
            data = json.loads(bytes(reply.readAll()).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("发布服务器返回的数据不是对象。")
            version = data.get("tag_name")
            if not isinstance(version, str) or not version.strip():
                raise ValueError("发布信息缺少有效的版本号。")
            body = data.get("body") or "无更新说明"
            url = data.get("html_url") or koma.__releases__
            if not isinstance(body, str) or not isinstance(url, str):
                raise ValueError("发布说明或下载链接格式无效。")
            if version.lstrip("vV") == koma.__version__.lstrip("vV"):
                self.update_status.setText("当前已是最新版本。")
            else:
                self.update_status.setText(f"最新发布：{version}")
                self._show_release(version, body, url, modal=not automatic)
        except (ValueError, UnicodeError) as exc:
            logger.warning("检查更新失败: %s", exc)
            self.update_status.setText("检查失败，可稍后重试或直接打开发布页面。")
            if not automatic:
                QMessageBox.warning(self, "检查更新失败", f"无法获取更新信息：\n{exc}")
        finally:
            reply.deleteLater()

    def _show_release(
        self, version: str, body: str, url: str, *, modal: bool = True
    ) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(f"最新发布 · {version}")
        dialog.resize(600, 440)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f"最新版本：{version}（当前：v{koma.__version__}）"))
        notes = QPlainTextEdit()
        notes.setReadOnly(True)
        notes.setPlainText(body)
        layout.addWidget(notes)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        download = buttons.addButton(
            "在浏览器中下载", QDialogButtonBox.ButtonRole.ActionRole
        )
        download.clicked.connect(lambda: self._open_url(url))
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if modal:
            dialog.exec()
        else:
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.show()
