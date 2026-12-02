"""公共文件结果模型的体积语义和日志输出边界。"""

import pytest

from koma.core.results import ConversionResult, Status, conversion_status, format_size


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
    ("size", "expected"),
    [
        (0, "0 B"),
        (1, "1.00 B"),
        (1024, "1.00 KB"),
        (1024**2, "1.00 MB"),
        (1024**3, "1.00 GB"),
        (1024**4, "1.00 TB"),
    ],
)
def test_format_size_keeps_binary_unit_boundaries(size, expected):
    assert format_size(size) == expected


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
    assert result.in_size_fmt == "1.00 KB"
    assert result.out_size_fmt == "2.00 KB"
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


def test_warning_result_preserves_output_sizes_and_status(tmp_path):
    result = ConversionResult(
        file=tmp_path / "page.tif",
        in_size=1024,
        out_size=512,
        status=Status.WARNING,
        error="位深降低：16→8 位",
        output_path=tmp_path / "page.webp",
    )

    columns = [column.strip() for column in str(result).split("|")]
    assert columns[2:] == ["512.00 B", "-50.0%", Status.WARNING.value]


def test_skipped_string_result_preserves_status_and_unchanged_sizes():
    result = ConversionResult(
        file="画集/cover.png",
        in_size=32,
        out_size=32,
        status=Status.SKIPPED,
        output_path="画集/cover.png",
    )

    assert [column.strip() for column in str(result).split("|")] == [
        "画集/cover.png",
        "32.00 B",
        "32.00 B",
        "+0.0%",
        "⏭️ 跳过",
    ]
