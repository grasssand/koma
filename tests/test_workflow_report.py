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
        ConversionResult(
            "ignored.docx",
            in_size=1024,
            status=Status.SKIPPED,
            error="非图片且不在白名单中",
        ),
    ]

    assert write_report(path, iter(rows)) == path.absolute()

    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        actual = list(csv.reader(stream))
    assert tuple(actual[0]) == (
        "源文件",
        "新文件",
        "原大小(KB)",
        "新大小(KB)",
        "比例%",
        "状态",
        "信息",
    )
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
    assert actual[7] == [
        "ignored.docx",
        "",
        "1.00",
        "",
        "",
        Status.SKIPPED.value,
        "非图片且不在白名单中",
    ]
    assert list(path.parent.iterdir()) == [path]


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


@pytest.mark.parametrize("status", [Status.WARNING, Status.FAILED, Status.CANCELLED])
def test_upscale_report_preserves_exception_status_over_success_and_copy(
    tmp_path, global_config, status
):
    from koma.core.task import TaskControl
    from koma.core.workflow.model import Dataset, Origin
    from koma.core.workflow.runner import WorkflowRunner

    root = tmp_path / "staged"
    root.mkdir()
    (root / "1.png").write_bytes(b"larger output")
    source = "source.zip!/original.jpg"
    dataset = Dataset(root, {"1.png": Origin((source,), 123)})
    rows = WorkflowRunner(global_config)._report_rows(
        dataset,
        {source: 1},
        tmp_path / "published",
        tmp_path / "work",
        TaskControl("report", lambda _: None),
        config=global_config,
        committed=True,
        status="succeeded",
        error="",
        converted_sources=set(),
        emit=lambda _: None,
        conversion_results=(
            ConversionResult(source, status=Status.SUCCEEDED, action="upscale"),
            ConversionResult(source, status=status, error="未处理原因", action="copy"),
        ),
    )
    assert rows[0].status == status and rows[0].error == "未处理原因"
    assert rows[0].file == source


@pytest.mark.parametrize("conversion_after", [False, True])
def test_upscale_report_last_real_operation_controls_volume_status(
    tmp_path, global_config, conversion_after
):
    from koma.core.task import TaskControl
    from koma.core.workflow.model import Dataset, Origin
    from koma.core.workflow.runner import WorkflowRunner

    root = tmp_path / "staged"
    root.mkdir()
    (root / "1.png").write_bytes(b"larger output")
    source = "original.png"
    dataset = Dataset(root, {"1.png": Origin((source,), 123)})
    upscale = ConversionResult(source, status=Status.SUCCEEDED, action="upscale")
    convert = ConversionResult(source, status=Status.SIZE_INCREASED)
    results = (upscale, convert) if conversion_after else (convert, upscale)
    rows = WorkflowRunner(global_config)._report_rows(
        dataset,
        {source: 1},
        tmp_path / "published",
        tmp_path / "work",
        TaskControl("report", lambda _: None),
        config=global_config,
        committed=True,
        status="succeeded",
        error="",
        converted_sources={source},
        emit=lambda _: None,
        conversion_results=results,
    )
    expected = Status.SIZE_INCREASED if conversion_after else Status.SUCCEEDED
    assert rows[0].status == expected
    assert rows[0].action == ("" if conversion_after else "upscale")


@pytest.mark.parametrize(
    ("source", "destination", "expected_source", "expected_destination"),
    [
        (
            r"X:\漫画\第2话/page.png",
            r"Y:\结果/第2话\page.webp",
            "X:/漫画/第2话/page.png",
            "Y:/结果/第2话/page.webp",
        ),
        (
            r"X:\漫画/书.cbz!\章节2\第10页.png",
            r"Y:\结果\书.zip!/章节2\第10页.webp",
            "X:/漫画/书.cbz!/章节2/第10页.png",
            "Y:/结果/书.zip!/章节2/第10页.webp",
        ),
    ],
)
def test_report_normalizes_separators_without_changing_member_identity(
    tmp_path, source, destination, expected_source, expected_destination
):
    report = tmp_path / "report.csv"
    result = ConversionResult(
        source, 1024, 512, Status.SUCCEEDED, output_path=destination
    )
    write_report(report, [result])
    assert report.read_bytes().startswith(b"\xef\xbb\xbf")
    with report.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == HEADER
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["源文件"] == expected_source
    assert rows[0]["新文件"] == expected_destination
    assert rows[0]["原大小(KB)"] == "1.00"
    assert rows[0]["新大小(KB)"] == "0.50"
    assert (result.file, result.output_path) == (source, destination)


@pytest.mark.parametrize("status", ["succeeded", "failed", "cancelled"])
def test_archive_containers_have_no_report_rows_even_without_members(
    tmp_path, global_config, status
):
    from koma.core.task import TaskControl
    from koma.core.workflow.runner import WorkflowRunner

    source = tmp_path / "原图.png"
    archive = tmp_path / "空包.cbz"
    rows = WorkflowRunner(global_config)._report_rows(
        None,
        {str(source): 1024, str(archive): 4096},
        tmp_path / "published",
        tmp_path / "work",
        TaskControl("report", lambda _: None),
        config=global_config,
        committed=status == "succeeded",
        status=status,
        error="" if status == "succeeded" else "处理未提交",
        converted_sources=set(),
        emit=lambda _: None,
    )
    assert [row.file for row in rows] == [str(source)]
    assert rows[0].in_size == 1024
    assert (
        rows[0].status
        == {
            "succeeded": Status.DELETED,
            "failed": Status.FAILED,
            "cancelled": Status.CANCELLED,
        }[status]
    )
