"""用于区分页面说明与可编辑选项的轻量信息标签。"""

from PySide6.QtWidgets import QLabel, QWidget


class DescriptionLabel(QLabel):
    """说明文本使用次要前景和卡片表面，不与输入控件混为一组。"""

    def __init__(self, text: str, parent: QWidget | None = None):
        super().__init__(text, parent)
        self.setObjectName("pageDescription")
        self.setWordWrap(True)
