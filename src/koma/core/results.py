"""跨工具共用的文件处理结果；任务队列生命周期仍由任务契约表示。"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class Status(Enum):
    """文件处理状态，共用于日志、转换结果和 CSV 状态列。"""

    PENDING = "⏳ 等待"
    SUCCEEDED = "✅ 成功"
    FAILED = "❌ 错误"
    WARNING = "⚠️ 警告"
    SIZE_INCREASED = "➕ 变大"
    COPIED = "↔️ 复制"
    DELETED = "🗑️ 删除"
    SKIPPED = "⏭️ 跳过"
    CANCELLED = "🚫 已取消"


def conversion_status(original_size: int, new_size: int) -> Status:
    """按最终体积判定转换结果；缩小和等大均属于成功。"""
    return Status.SIZE_INCREASED if new_size > original_size else Status.SUCCEEDED


def format_size(size_bytes: int | float) -> str:
    """按 1024 进位显示容量，避免把非零的小文件或空间缺口显示为零。"""
    if size_bytes == 0:
        return "0 KB"
    size = size_bytes / 1024
    if 0 < size < 0.01:
        return "<0.01 KB"
    for unit in ("KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"


def format_space_shortage(required: int | float, free: int) -> str:
    """按预检使用的总需求计算缺口，避免显示值取整后看似仍有足够空间。"""
    return (
        f"预计需要 {format_size(required)}，当前可用 {format_size(free)}，"
        f"还差 {format_size(required - free)}"
    )


@dataclass
class ConversionResult:
    """通用文件处理结果；字符串路径用于归档成员或聚合报告，不参与文件操作。"""

    file: Path | str
    in_size: int = 0
    out_size: int = 0
    status: Status = Status.PENDING
    error: str = ""
    output_path: Path | str | None = None
    action: str = ""

    @property
    def ratio(self) -> float:
        if self.in_size > 0 and self.out_size > 0:
            return round(((self.out_size - self.in_size) / self.in_size) * 100, 2)
        return 0.0

    @property
    def in_size_fmt(self) -> str:
        return format_size(self.in_size)

    @property
    def out_size_fmt(self) -> str:
        return format_size(self.out_size)

    def __str__(self) -> str:
        source = str(self.file).replace("\\", "/")
        if "!/" in source:
            archive, member = source.split("!/", 1)
            name = f"{archive.rsplit('/', 1)[-1]}!/{member}"
        else:
            name = "/".join(source.rsplit("/", 2)[-2:])
        limit = 50
        if len(name) > limit:
            remain = limit - 3
            keep_front = 20
            keep_end = remain - keep_front
            display_name = f"{name[:keep_front]}...{name[-keep_end:]}"
        else:
            display_name = name

        col_file = f"{display_name:<50}"
        col_in = f"{self.in_size_fmt:>10}"
        if self.status == Status.FAILED:
            col_out = f"{'-':>10}"
            col_ratio = f"{'-':>10}"
        else:
            col_out = f"{self.out_size_fmt:>10}"
            col_ratio = f"{self.ratio:>+9.1f}%"
        col_status = f"{self.status.value:<10}"

        return f"{col_file} | {col_in} | {col_out} | {col_ratio} | {col_status}"
