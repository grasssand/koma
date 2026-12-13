"""页面和工作流共用的参数编辑器，提交时严格校验。"""

import copy
from dataclasses import fields

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSlider,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from koma.config import ARCHIVE_OUTPUT_FORMATS, UpscaleConfig
from koma.core.operation_models import (
    DENOISE_MODELS,
    BindOptions,
    CleanOptions,
    ConvertOptions,
    DedupeOptions,
    RenameOptions,
    UpscaleOptions,
    denoise_levels,
    validate_options,
)
from koma.ui.widgets import PathInput

LABELS = {
    "enable_ad_scan": "检测二维码广告",
    "path": "输入文件夹",
    "archive_mode": "归档输出方式",
    "output_dir": "输出目录",
    "enable_custom_ad_scan": "检测自定义广告",
    "custom_ad_dir": "自定义图库",
    "include_archives": "处理归档内容",
    "pack_format": "归档格式",
    "cleanup_policy": "清理策略",
    "prefix": "文件名前缀",
    "start_index": "起始编号",
    "export_csv": "生成 CSV 报告",
    "format": "图片格式",
    "quality": "质量 (1–100)",
    "lossless": "编码器无损模式",
    "webp_compression_level": "WebP 压缩等级 (0–6)",
    "webp_preset": "WebP 有损图像预设",
    "preserve_whitelist": "保留白名单文件",
    "mode": "查重模式",
    "threshold": "相似度 (80–99)",
    "policy": "查重策略",
    "items": "数据集相对输入（每行一项，空=递归自动枚举）",
    "bw_model": "黑白页模型",
    "color_model": "彩色页模型",
    "scale": "放大倍率",
    "device": "运行设备",
}

_MODEL_FIELDS = {
    "bw_denoise_level": "bw_model",
    "color_denoise_level": "color_model",
    "color_network": "color_model",
}
_NETWORK_LABELS = {"fdat_m": "FDAT M", "span_s": "SPAN S", "fdat_xl": "FDAT XL"}

CHOICES = {
    "archive_mode": [("保留原包", "preserve"), ("展开为目录", "extract")],
    "pack_format": [(v, v) for v in ARCHIVE_OUTPUT_FORMATS],
    "cleanup_policy": [("手动选择", "review"), ("自动清理", "auto")],
    "format": [(v, v) for v in ("avif (svt)", "avif (aom)", "webp", "jxl")],
    "webp_preset": [
        (label, value)
        for label, value in (
            ("通用（可调压缩等级）", "default"),
            ("绘图（漫画推荐）", "drawing"),
            ("图片", "picture"),
            ("照片", "photo"),
            ("图标", "icon"),
            ("文本", "text"),
        )
    ],
    "mode": [("文件名", "filename"), ("封面", "cover")],
    "policy": [("手动选择", "manual"), ("仅保留最新", "keep_newest")],
    "bw_model": [
        ("MangaJaNai", "mangajanai"),
        ("Real-CUGAN (SE)", "realcugan"),
        ("waifu2x (CUNet)", "waifu2x"),
        ("不处理", "none"),
    ],
    "color_model": [
        ("IllustrationJaNai V3 denoise", "illustrationjanai-denoise"),
        ("IllustrationJaNai V3 detail", "illustrationjanai-detail"),
        ("Real-CUGAN (SE)", "realcugan"),
        ("waifu2x (CUNet)", "waifu2x"),
        ("不处理", "none"),
    ],
    "scale": [("2×", 2), ("4×", 4)],
}
_MODEL_LABELS = {
    model: label for key in ("bw_model", "color_model") for label, model in CHOICES[key]
}


def upscale_model_label(model: str, level: int, network: str = "") -> str:
    """预览标题和工作流卡片只显示该页类型实际使用的选项。"""
    label = _MODEL_LABELS.get(model, model)
    if model in DENOISE_MODELS:
        return f"{label} · 降噪 {'关' if level == -1 else level}"
    if model.startswith("illustrationjanai-") and network:
        return f"{label} · {_NETWORK_LABELS[network]}"
    return label


class IntegerSlider(QWidget):
    """滑块与数值框双向同步，仅提交有界整数。"""

    value_changed = Signal(int)

    def __init__(self, minimum: int, maximum: int, value: int, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.number = QSpinBox()
        self.slider.setRange(minimum, maximum)
        self.number.setRange(minimum, maximum)
        self.slider.setValue(value)
        self.number.setValue(value)
        self.slider.valueChanged.connect(self.number.setValue)
        self.number.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.value_changed)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.number)

    def value(self) -> int:
        return self.slider.value()

    def setValue(self, value: int) -> None:
        self.slider.setValue(value)


class UpscaleDeviceCombo(QComboBox):
    def __init__(self, choices: tuple[tuple[str, str], ...], device: str):
        super().__init__()
        self.choices = choices
        self.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.setMinimumContentsLength(18)
        for index, (label, device_id) in enumerate(choices):
            self.addItem(label, device_id)
            self.setItemData(index, label, Qt.ItemDataRole.ToolTipRole)
        self.setToolTip(
            "CPU 可选，但部分模型可能不支持 CPU；所选 GPU 不可用时不会自动换卡。"
        )
        self.set_device(device)

    def set_device(self, device: str) -> None:
        with QSignalBlocker(self):
            if self.count() > len(self.choices):
                self.removeItem(len(self.choices))
            index = self.findData(device)
            if index < 0:
                self.addItem("所选 GPU（不可用）", device)
                index = self.count() - 1
            self.setCurrentIndex(index)


class OptionsForm(QWidget):
    changed = Signal()

    def __init__(
        self,
        options: CleanOptions
        | RenameOptions
        | ConvertOptions
        | DedupeOptions
        | BindOptions
        | UpscaleOptions
        | UpscaleConfig,
        parent=None,
        *,
        inline_after: dict[str, QWidget] | None = None,
        controls_override: dict[str, QWidget] | None = None,
    ):
        super().__init__(parent)
        self._type = type(options)
        self._defaults = copy.deepcopy(options)
        self.controls = {}
        self._rows = {}
        layout = QFormLayout(self)
        layout.setSpacing(8)
        layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        option_names = {item.name for item in fields(options)}
        advanced_group = None
        advanced_form = None
        if {"custom_params", "custom_ext"} <= option_names:
            advanced_group = QGroupBox("高级 FFmpeg 参数（自行负责）")
            advanced_group.setCheckable(True)
            advanced_body = QWidget()
            advanced_form = QFormLayout(advanced_body)
            advanced_form.addRow(
                QLabel(
                    "仅设置自定义扩展名时使用这些编码参数；请自行确认参数与输出格式安全。"
                )
            )
            advanced_layout = QVBoxLayout(advanced_group)
            advanced_layout.addWidget(advanced_body)
            advanced_group.toggled.connect(advanced_body.setVisible)
            expanded = bool(options.custom_params or options.custom_ext)
            advanced_group.setChecked(expanded)
            advanced_body.setVisible(expanded)
        inline_after = inline_after or {}
        controls_override = controls_override or {}
        option_fields = list(fields(options))
        option_fields.sort(key=lambda item: item.name == "export_csv")
        for item in option_fields:
            value = getattr(options, item.name)
            if item.name in controls_override:
                widget = controls_override[item.name]
                if isinstance(widget, QComboBox):
                    widget.setCurrentIndex(widget.findData(value))
                    widget.currentIndexChanged.connect(self.changed)
                elif isinstance(widget, QCheckBox):
                    widget.toggled.connect(self.changed)
            elif type(value) is bool:
                widget = QCheckBox()
                widget.setChecked(value)
                widget.toggled.connect(self.changed)
            elif item.name in {"quality", "threshold"}:
                minimum, maximum = (1, 100) if item.name == "quality" else (80, 99)
                widget = IntegerSlider(minimum, maximum, value)
                widget.value_changed.connect(self.changed)
                if item.name == "threshold":
                    widget.setToolTip(
                        "特征相似度阈值，不是重复概率。自动封面查重还需完整内容核验。"
                    )
            elif item.name == "start_index":
                widget = QSpinBox()
                widget.setRange(0, 2147483647)
                widget.setValue(value)
                widget.valueChanged.connect(self.changed)
            elif item.name == "webp_compression_level":
                widget = QSpinBox()
                widget.setRange(0, 6)
                widget.setValue(value)
                widget.valueChanged.connect(self.changed)
            elif item.name == "device":
                from koma.core.upscale.devices import device_choices

                widget = UpscaleDeviceCombo(device_choices(), value)
                widget.currentIndexChanged.connect(self.changed)
            elif item.name in _MODEL_FIELDS:
                if item.name == "color_network":
                    self._network_source: tuple[str, int] | None = None
                widget = QComboBox()
                widget.currentIndexChanged.connect(self.changed)
            elif item.name in CHOICES:
                widget = QComboBox()
                for label, data in CHOICES[item.name]:
                    widget.addItem(label, data)
                widget.setCurrentIndex(widget.findData(value))
                widget.currentIndexChanged.connect(self.changed)
            elif item.name in {"custom_ad_dir", "path", "output_dir"}:
                widget = PathInput()
                widget.setText(value)
                widget.changed.connect(self.changed)
            elif type(value) is list:
                widget = QTextEdit()
                widget.setPlainText("\n".join(value))
                widget.textChanged.connect(self.changed)
            else:
                widget = QLineEdit(str(value))
                widget.textChanged.connect(self.changed)
            self.controls[item.name] = widget
            if item.name in _MODEL_FIELDS:
                model_field = _MODEL_FIELDS[item.name]
                option = "网络" if item.name == "color_network" else "降噪"
                widget.setAccessibleName(LABELS[model_field] + option)
                widget.setMinimumContentsLength(9)
                self._rows[model_field][1].layout().addWidget(widget)
                continue
            target_layout = (
                advanced_form
                if advanced_form is not None
                and item.name in {"custom_params", "custom_ext"}
                else layout
            )
            inline_widget = inline_after.get(item.name)
            row_widget = QWidget(self)
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(widget, 0 if isinstance(widget, QCheckBox) else 1)
            if inline_widget is not None:
                row_layout.addWidget(inline_widget)
                if isinstance(widget, QCheckBox):
                    row_layout.addStretch(1)
            if item.name in {"bw_model", "color_model"}:
                widget.setSizeAdjustPolicy(
                    QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
                )
                widget.setMinimumContentsLength(14)
            elif item.name == "preserve_whitelist":
                hint = QLabel("请在设置中配置“杂项文件白名单”")
                hint.setObjectName("optionHint")
                hint.setWordWrap(True)
                row_layout.addWidget(hint, 1)
            elif item.name == "lossless":
                widget.setToolTip(
                    "无损指编码器对输入样本无损；色彩转换仍可能改变原图像素。"
                    "AVIF SVT 仅支持 4:2:0，AOM 可支持 4:4:4。"
                )
                row_layout.addStretch()
            elif item.name == "webp_preset":
                widget.setToolTip(
                    "图像预设固定使用压缩等级 4；自定义压缩等级请选择通用预设（default）。"
                    "无损模式（包括质量 100）不使用图像预设，避免其覆盖无损设置。"
                )
            target_layout.addRow(LABELS.get(item.name, item.name), row_widget)
            self._rows[item.name] = (target_layout, row_widget)
            if isinstance(options, ConvertOptions) and item.name == "include_archives":
                widget.setToolTip(
                    "在临时目录转换归档内图片，保留其他成员并输出新归档；源归档不改动。"
                )
            if isinstance(widget, QLineEdit):
                widget.setPlaceholderText(
                    {
                        "prefix": "可留空，例如 comic_, vol01_",
                        "custom_ext": "例如 .webp, .jpg",
                        "custom_params": "例如 -c:v libwebp -quality 80",
                    }.get(item.name, "")
                )
            elif isinstance(widget, QTextEdit):
                widget.setPlaceholderText("每行一个相对路径，例如 第01话；留空自动枚举")
            elif isinstance(widget, PathInput):
                widget.setPlaceholderText(
                    "拖入或选择输入文件夹"
                    if item.name == "path"
                    else "拖入或选择具体输出目录"
                    if item.name == "output_dir"
                    else "自定义广告图片目录"
                )
        self._update_dependencies()
        self.changed.connect(self._update_dependencies)
        if advanced_group is not None:
            layout.addRow(advanced_group)

    def _update_dependencies(self):
        controls = self.controls
        ads = controls.get("enable_ad_scan")
        custom = controls.get("enable_custom_ad_scan")
        if ads is not None and custom is not None:
            custom.setEnabled(ads.isChecked())
            if not ads.isChecked():
                custom.setChecked(False)
        if "custom_ad_dir" in controls:
            controls["custom_ad_dir"].setEnabled(
                custom.isChecked() and (ads is None or ads.isChecked())
            )
        if "quality" in controls:
            controls["quality"].setEnabled(not controls["lossless"].isChecked())
        archive = controls.get("include_archives")
        if archive is not None and "pack_format" in controls:
            controls["pack_format"].setEnabled(archive.isChecked())
        if "color_network" in controls:
            self._update_model_options()
        format_control = controls.get("format")
        if format_control is not None:
            is_webp = format_control.currentData() == "webp"
            lossless = (
                controls["lossless"].isChecked() or controls["quality"].value() == 100
            )
            preset_mode = (
                not lossless and controls["webp_preset"].currentData() != "default"
            )
            level = controls["webp_compression_level"]
            if is_webp and preset_mode:
                level.setValue(4)
            level.setEnabled(not preset_mode)
            self.set_field_visible("webp_compression_level", is_webp)
            self.set_field_visible("webp_preset", is_webp and not lossless)

    def _update_model_options(self) -> None:
        from koma.core.upscale.catalog import catalog

        controls = self.controls
        scale = controls["scale"].currentData()
        for route in ("bw", "color"):
            model_id = controls[f"{route}_model"].currentData()
            field = f"{route}_denoise_level"
            combo = controls[field]
            combo.setVisible(model_id in DENOISE_MODELS)
            levels = denoise_levels(model_id, scale)
            if combo.count() == len(levels):
                continue
            selected = (
                combo.currentData() if combo.count() else getattr(self._defaults, field)
            )
            with QSignalBlocker(combo):
                combo.clear()
                for level in levels:
                    combo.addItem(f"降噪 - {'关' if level == -1 else level}", level)
                # 保留可用的档位，原选择不再支持时使用首项“关”。
                if selected in levels:
                    combo.setCurrentIndex(levels.index(selected))

        source = (controls["color_model"].currentData(), scale)
        if source == self._network_source:
            return
        model = catalog().get(source[0])
        networks = model.networks_for_scale(scale) if model is not None else ()
        combo = controls["color_network"]
        # 仅初始化时恢复工作流保存的选择，切换模型或倍率时选清单首项。
        initial = self._network_source is None
        self._network_source = source
        with QSignalBlocker(combo):
            combo.clear()
            for network in networks:
                combo.addItem(_NETWORK_LABELS[network], network)
            if not networks:
                combo.addItem("默认", "")
            elif initial and self._defaults.color_network in networks:
                combo.setCurrentIndex(combo.findData(self._defaults.color_network))
        combo.setVisible(bool(networks))

    def set_field_visible(self, name: str, visible: bool) -> None:
        layout, row = self._rows[name]
        layout.setRowVisible(row, visible)

    def set_field_label(self, name: str, text: str) -> None:
        layout, row = self._rows[name]
        label = layout.labelForField(row)
        if label is not None:
            label.setText(text)

    def load_upscale_preferences(self, preferences: UpscaleConfig) -> None:
        with QSignalBlocker(self):
            for name in ("bw_model", "color_model", "scale"):
                combo = self.controls[name]
                combo.setCurrentIndex(combo.findData(getattr(preferences, name)))
            self._update_dependencies()

    def value(self, *, validate: bool = True):
        values = {}
        for item in fields(self._defaults):
            default = getattr(self._defaults, item.name)
            widget = self.controls[item.name]
            if isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, QComboBox):
                value = widget.currentData()
            elif isinstance(widget, (QSpinBox, IntegerSlider)):
                value = widget.value()
            elif isinstance(widget, QTextEdit):
                value = widget.toPlainText().splitlines()
            elif type(default) is int:
                try:
                    value = int(widget.text())
                except ValueError as error:
                    raise ValueError(
                        f"{LABELS.get(item.name, item.name)}: 必须是整数"
                    ) from error
            else:
                value = widget.text()
            values[item.name] = value
        result = self._type(**values)
        if validate:
            validate_options(result)
        return result
