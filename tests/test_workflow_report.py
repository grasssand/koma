"""共享 CSV 的编码、状态和原子写入边界。"""

import csv

import pytest

from koma.core.report import HEADER, write_report
from koma.core.results import ConversionResult, Status


def test_report_has_exact_columns_bom_and_quoted_source_paths(tmp_path):
    path = tmp_path / "报告" / "report.csv"
    source = '输入/中文,"书名".zip!/pages/01.png'
    error = "第一行错误\n第二行错误"
    rows = [
        ConversionResult(
            source,
            in_size=200,
            out_size=50,
            status=Status.SUCCEEDED,
            output_path="输出/000.webp",
        ),
        ConversionResult("removed.url", in_size=4, status=Status.DELETED),
        ConversionResult(
            "ComicInfo.xml",
            in_size=8,
            out_size=8,
            status=Status.COPIED,
            output_path="输出/ComicInfo.xml",
        ),
        ConversionResult("failed.png", in_size=20, status=Status.FAILED, error=error),
        ConversionResult("cancelled.png", in_size=20, status=Status.CANCELLED),
        ConversionResult(
            "cover.png",
            in_size=12,
            out_size=12,
            status=Status.SKIPPED,
            output_path="cover.png",
        ),
    ]

    assert write_report(path, iter(rows)) == path.absolute()

    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        actual = list(csv.reader(stream))
    assert tuple(actual[0]) == HEADER
    assert actual[1] == [
        source,
        "输出/000.webp",
        "0.20",
        "0.05",
        "25.00%",
        Status.SUCCEEDED.value,
        "",
    ]
    assert actual[2] == [
        "removed.url",
        "",
        "0.00",
        "0.00",
        "0.00%",
        Status.DELETED.value,
        "",
    ]
    assert actual[3][4:6] == ["100.00%", Status.COPIED.value]
    assert actual[4][-2:] == [Status.FAILED.value, error]
    assert actual[5][-2:] == [Status.CANCELLED.value, ""]
    assert actual[6] == [
        "cover.png",
        "cover.png",
        "0.01",
        "0.01",
        "100.00%",
        "⏭️ 跳过",
        "",
    ]
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize(
    ("original", "new", "original_kb", "new_kb", "ratio"),
    [
        (0, 0, "0.00", "0.00", "0.00%"),
        (1, 2, "0.00", "0.00", "200.00%"),
        (1024, 1536, "1.00", "1.50", "150.00%"),
        (1025, 2047, "1.00", "2.00", "199.71%"),
        (1024 * 1024, 512 * 1024, "1024.00", "512.00", "50.00%"),
    ],
)
def test_report_uses_numeric_kb_without_changing_byte_sizes(
    tmp_path, original, new, original_kb, new_kb, ratio
):
    path = tmp_path / "report.csv"
    result = ConversionResult("page.png", in_size=original, out_size=new)

    write_report(path, [result])

    with path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["原大小(KB)"] == original_kb
    assert row["新大小(KB)"] == new_kb
    assert row["比例%"] == ratio
    assert (result.in_size, result.out_size) == (original, new)


@pytest.mark.parametrize("new_size", [0, 10])
def test_empty_source_has_finite_zero_ratio(tmp_path, new_size):
    path = tmp_path / "report.csv"
    write_report(path, [ConversionResult("empty", in_size=0, out_size=new_size)])

    with path.open(encoding="utf-8-sig", newline="") as stream:
        assert next(csv.DictReader(stream))["比例%"] == "0.00%"


def test_empty_report_still_writes_header(tmp_path):
    path = tmp_path / "report.csv"

    write_report(path, [])

    with path.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [list(HEADER)]


def test_report_generation_failure_preserves_previous_report(tmp_path):
    path = tmp_path / "report.csv"
    previous = b"previous complete report"
    path.write_bytes(previous)

    def broken_rows():
        yield ConversionResult("first.png", in_size=2, status=Status.DELETED)
        raise OSError("读取来源失败")

    with pytest.raises(OSError, match="读取来源失败"):
        write_report(path, broken_rows())

    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]
