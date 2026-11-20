"""页面和工作流共用的参数编辑器，提交时严格校验。"""

import copy
from dataclasses import fields

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLineEdit,
    QTextEdit,
    QWidget,
)

from koma.core.operation_models import (
    BindOptions,
    CleanOptions,
    ConvertOptions,
    DedupeOptions,
    RenameOptions,
    validate_options,
)
from koma.qt.widgets import PathInput

LABELS = {
    "enable_ad_scan": "检测二维码广告",
    "enable_custom_ad_scan": "检测自定义广告",
    "custom_ad_dir": "自定义图库",
    "enable_archive_scan": "包含归档",
    "repack": "重新打包",
    "pack_format": "归档格式",
    "cleanup_policy": "清理策略",
    "prefix": "文件名前缀",
    "start_index": "起始编号",
    "export_csv": "生成 CSV 映射",
    "format": "图片格式",
    "quality": "质量 (1–100)",
    "lossless": "无损编码",
    "max_workers": "并发数 (0=自动)",
    "custom_params": "高级 FFmpeg 参数",
    "custom_ext": "自定义扩展名",
    "skip_ads": "跳过广告",
    "mode": "查重模式",
    "threshold": "相似度 (80–99)",
    "policy": "查重策略",
    "items": "数据集相对输入（每行一项，空=递归自动枚举）",
}
CHOICES = {
    "pack_format": [(v, v) for v in ("zip", "cbz", "7z", "cb7")],
    "cleanup_policy": [("预览后确认", "review"), ("自动清理", "auto")],
    "format": [(v, v) for v in ("avif (svt)", "avif (aom)", "webp", "jxl")],
    "mode": [("文件名", "filename"), ("封面", "cover")],
    "policy": [("手动选择", "manual"), ("每组仅保留最新", "keep_newest")],
}


class OptionsForm(QWidget):
    changed = Signal()

    def __init__(
        self,
        options: CleanOptions
        | RenameOptions
        | ConvertOptions
        | DedupeOptions
        | BindOptions,
        parent=None,
    ):
        super().__init__(parent)
        self._type = type(options)
        self.controls = {}
        layout = QFormLayout(self)
        layout.setSpacing(8)
        for item in fields(options):
            value = getattr(options, item.name)
            if type(value) is bool:
                widget = QCheckBox()
                widget.setChecked(value)
                widget.toggled.connect(self.changed)
            elif item.name in CHOICES:
                widget = QComboBox()
                for label, data in CHOICES[item.name]:
                    widget.addItem(label, data)
                widget.setCurrentIndex(widget.findData(value))
                widget.currentIndexChanged.connect(self.changed)
            elif item.name == "custom_ad_dir":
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
            layout.addRow(LABELS.get(item.name, item.name), widget)
        self._defaults = copy.deepcopy(options)
        self._update_dependencies()
        self.changed.connect(self._update_dependencies)

    def _update_dependencies(self):
        controls = self.controls
        ads = controls.get("enable_ad_scan") or controls.get("skip_ads")
        custom = controls.get("enable_custom_ad_scan")
        if ads is not None and custom is not None:
            custom.setEnabled(ads.isChecked())
        if "custom_ad_dir" in controls:
            controls["custom_ad_dir"].setEnabled(
                custom.isChecked() and (ads is None or ads.isChecked())
            )
        if "quality" in controls:
            controls["quality"].setEnabled(not controls["lossless"].isChecked())

    def value(self, *, validate: bool = True):
        values = {}
        for item in fields(self._defaults):
            widget = self.controls[item.name]
            default = getattr(self._defaults, item.name)
            if isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, QComboBox):
                value = widget.currentData()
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
