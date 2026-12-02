"""转换、重命名及工作流共用的文件结果 CSV 格式。"""

import csv
from collections.abc import Iterable
from pathlib import Path

from koma.core.file_safety import atomic_output
from koma.core.results import ConversionResult

HEADER = ("源文件", "新文件", "原大小(KB)", "新大小(KB)", "比例%", "状态", "错误")


def write_report(path: Path, results: Iterable[ConversionResult]) -> Path:
    """原子写入结果；大小按 1024 字节折算 KB，比例用原始字节计算，空来源为零。"""
    path = Path(path).absolute()
    with (
        atomic_output(path) as staged,
        staged.open("w", encoding="utf-8-sig", newline="") as stream,
    ):
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for result in results:
            ratio = result.out_size / result.in_size * 100 if result.in_size else 0.0
            writer.writerow(
                (
                    str(result.file),
                    "" if result.output_path is None else str(result.output_path),
                    f"{result.in_size / 1024:.2f}",
                    f"{result.out_size / 1024:.2f}",
                    f"{ratio:.2f}%",
                    result.status.value,
                    result.error,
                )
            )
    return path
