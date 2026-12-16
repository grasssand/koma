"""公共文件结果模型的体积语义和日志输出边界。"""

import pytest

from koma.core.results import (
    ConversionResult,
    Status,
    conversion_status,
    format_size,
    format_space_shortage,
)


@pytest.mark.parametrize(
    ("size_bytes", "expected"),
    [
        (0, "0 KB"),
        (1, "<0.01 KB"),
        (10, "<0.01 KB"),
        (11, "0.01 KB"),
        (1024, "1.00 KB"),
        (1024**2, "1.00 MB"),
        (1024**3, "1.00 GB"),
        (1024**4, "1.00 TB"),
    ],
)
def test_format_size_uses_readable_binary_units(size_bytes, expected):
    assert format_size(size_bytes) == expected


def test_space_shortage_shows_exact_gap_even_when_displayed_totals_round_equal():
    required = 1_000_000
    free = required - 1

    assert format_space_shortage(required, free) == (
        "预计需要 976.56 KB，当前可用 976.56 KB，还差 <0.01 KB"
    )


@pytest.mark.parametrize(
    ("original_size", "new_size", "expected"),
    [
        (100, 101, Status.SIZE_INCREASED),
        (100, 99, Status.SUCCEEDED),
        (100, 100, Status.SUCCEEDED),
        (0, 0, Status.SUCCEEDED),
        (0, 10, Status.SIZE_INCREASED),
    ],
)
def test_conversion_status_uses_original_size(original_size, new_size, expected):
    assert conversion_status(original_size, new_size) is expected


@pytest.mark.parametrize(
    ("original_size", "new_size", "expected"),
    [(200, 50, -75.0), (100, 100, 0.0), (100, 150, 50.0), (0, 10, 0.0), (10, 0, 0.0)],
)
def test_conversion_result_ratio_remains_size_change_percent(
    tmp_path, original_size, new_size, expected
):
    result = ConversionResult(
        file=tmp_path / "page.png", in_size=original_size, out_size=new_size
    )
    assert result.ratio == expected


def test_result_console_formats_shared_status_and_sizes(tmp_path):
    result = ConversionResult(
        file=tmp_path / "book" / "page.png",
        in_size=1024,
        out_size=2048,
        status=Status.SIZE_INCREASED,
    )
    assert [column.strip() for column in str(result).split("|")] == [
        "book/page.png",
        "1.00 KB",
        "2.00 KB",
        "+100.0%",
        Status.SIZE_INCREASED.value,
    ]


def test_failed_result_console_does_not_present_partial_output_as_success(tmp_path):
    result = ConversionResult(
        file=tmp_path / "page.png", in_size=1024, out_size=128, status=Status.FAILED
    )
    columns = [column.strip() for column in str(result).split("|")]
    assert columns[2:] == ["-", "-", Status.FAILED.value]


@pytest.mark.parametrize(
    "source",
    [
        "X:/漫画/书.cbz!/章节2/第10页.png",
        r"X:\漫画\书.cbz!/章节2\第10页.png",
        r"X:\漫画\书.cbz!\章节2\第10页.png",
    ],
)
def test_archive_result_log_preserves_archive_and_full_member_path(source):
    result = ConversionResult(source, 1024, 512, Status.SUCCEEDED)

    assert [column.strip() for column in str(result).split("|")] == [
        "书.cbz!/章节2/第10页.png",
        "1.00 KB",
        "0.50 KB",
        "-50.0%",
        Status.SUCCEEDED.value,
    ]
