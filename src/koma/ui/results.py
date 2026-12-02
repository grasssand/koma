"""把任务结果格式化为适合状态栏和日志的中文摘要。"""

from koma.core.task import OperationResult

_STATUS = {
    "succeeded": "完成",
    "partial": "部分完成",
    "failed": "失败",
    "cancelled": "已取消",
}
_STATS = {
    "renamed": "重命名",
    "converted": "转换",
    "removed": "清理/删除",
    "blocked": "受保护未删除",
    "candidates": "候选",
    "pages": "图片",
    "failed": "失败",
}


def format_operation_result(result: OperationResult) -> str:
    """保留所有计数语义，避免在 UI 显示 Python 字典。"""
    status = _STATUS.get(result.status, result.status)
    counts = "，".join(
        f"{_STATS.get(name, name)} {count} 项" for name, count in result.stats.items()
    )
    first_line = f"{status}：{counts}" if counts else status
    issues = [
        f"问题：{issue.path}：{issue.message}"
        if issue.path
        else f"问题：{issue.message}"
        for issue in result.issues
    ]
    return "\n".join((first_line, *issues))
