import concurrent.futures
import csv
import hashlib
import logging
import os
import shlex
import subprocess
import threading
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from PIL import Image

from koma.core.archive import ArchiveHandler, ExtractResult
from koma.core.command_generator import CommandGenerator
from koma.core.converter import ConversionReportError, Converter
from koma.core.image_processor import ImageInfo
from koma.core.results import ConversionResult, Status
from koma.core.scanner import ScanResult
from koma.core.task import PathChange, TaskCancelled, TaskControl


@pytest.fixture
def converter_setup(tmp_path, converter_config, mock_image_processor):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()

    # 注入配置
    converter_config.format = "avif (svt)"
    converter_config.quality = 75

    converter = Converter(input_dir, output_dir, converter_config, mock_image_processor)
    return converter, input_dir, output_dir


@pytest.fixture
def mock_deps(converter_setup):
    converter, _, _ = converter_setup
    with (
        patch("koma.core.converter.subprocess.run") as mock_run,
        patch.object(
            converter.cmd_gen,
            "generate",
            side_effect=lambda _src, dst, *_args, **_kwargs: ["ffmpeg", str(dst)],
        ),
        patch.object(converter.cmd_gen, "get_ext", return_value=".avif"),
    ):
        yield converter.cmd_gen, mock_run


def test_convert_worker_bigger(converter_setup, mock_deps):
    """测试转换后体积变大 (Status.SIZE_INCREASED)"""
    converter, in_dir, _ = converter_setup
    _, mock_run = mock_deps

    src = in_dir / "tiny.jpg"
    src.write_bytes(b"a")  # 1 byte

    def side_effect(*args, **kwargs):
        staged = Path(mock_run.call_args.args[0][-1])
        staged.write_bytes(b"very large content")
        return MagicMock()

    mock_run.side_effect = side_effect

    res = converter._convert_worker(src)
    assert res.status == Status.SIZE_INCREASED
    assert res.output_path.read_bytes() == b"very large content"
    assert src.read_bytes() == b"a"


@patch("koma.core.converter.time.sleep")
def test_convert_worker_retry_success(mock_sleep, converter_setup, mock_deps):
    """测试转换遇到临时错误，重试后成功"""
    converter, in_dir, _ = converter_setup
    _, mock_run = mock_deps

    src = in_dir / "retry.jpg"
    src.write_bytes(b"content 0123456789abcdef")

    # 模拟：第1次报错，第2次成功
    def side_effect(*args, **kwargs):
        if mock_run.call_count == 1:
            raise Exception("FFmpeg temporary fail")
        staged = Path(mock_run.call_args.args[0][-1])
        staged.write_bytes(b"converted data")
        return MagicMock(returncode=0)

    mock_run.side_effect = side_effect
    res = converter._convert_worker(src)
    assert res.status == Status.SUCCEEDED
    assert mock_run.call_count == 2
    assert res.output_path.read_bytes() == b"converted data"
    assert src.read_bytes() == b"content 0123456789abcdef"
    assert mock_sleep.called


@patch("koma.core.converter.time.sleep")
def test_copy_worker_retry_success(mock_sleep, converter_setup):
    """测试复制操作的重试逻辑"""
    converter, in_dir, _ = converter_setup

    src = in_dir / "retry_copy.png"
    src.write_bytes(b"data")

    with patch("shutil.copy2") as mock_copy:

        def side_effect(src, dst):
            if mock_copy.call_count == 1:
                raise OSError("File locked")
            Path(dst).write_bytes(b"data")

        mock_copy.side_effect = side_effect

        res = converter._copy_worker(src)
        assert res.status == Status.COPIED
        assert mock_copy.call_count == 2
        assert res.output_path.read_bytes() == b"data"
        assert src.read_bytes() == b"data"


@pytest.mark.parametrize(
    ("operation", "status", "out_size", "ratio", "error"),
    [
        ("convert", Status.SUCCEEDED, 5, "0.50%", ""),
        ("copy", Status.COPIED, 1000, "100.00%", ""),
        ("error", Status.FAILED, 0, "0.00%", "编码失败, 请重试\n详细错误"),
    ],
)
def test_run_exports_shared_csv_format(
    converter_setup, mock_deps, monkeypatch, operation, status, out_size, ratio, error
):
    converter, in_dir, out_dir = converter_setup
    _, command = mock_deps
    monkeypatch.setattr("koma.core.converter.MAX_RETRIES", 1)
    suffix = ".webp" if operation == "copy" else ".jpg"
    source = in_dir / f"页面, 01{suffix}"
    source.write_bytes(b"x" * 1000)

    def encode(args, **kwargs):
        if error:
            raise OSError(error)
        Path(args[-1]).write_bytes(b"small")

    command.side_effect = encode
    scan = (
        ScanResult(to_copy=[source])
        if operation == "copy"
        else ScanResult(to_convert=[source])
    )
    converter.run(iter([(in_dir, scan)]))

    assert len(converter.report_paths) == 1
    report = converter.report_paths[0]
    assert report.read_bytes().startswith(b"\xef\xbb\xbf")
    destination = (
        None
        if operation == "error"
        else out_dir / (source.name if operation == "copy" else "页面, 01.avif")
    )
    with report.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [
            ["源文件", "新文件", "原大小(KB)", "新大小(KB)", "比例%", "状态", "信息"],
            [
                source.as_posix(),
                "" if destination is None else destination.as_posix(),
                "0.98",
                f"{out_size / 1024:.2f}",
                ratio,
                status.value,
                error,
            ],
        ]
    if destination is None:
        assert not (out_dir / "页面, 01.avif").exists()
    else:
        assert destination.stat().st_size == out_size


class _TrackingExecutor(concurrent.futures.ThreadPoolExecutor):
    """记录「已提交但未完成」的峰值，用于验证在途任务数有上限"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending = 0
        self.peak = 0

    def submit(self, fn, /, *args, **kwargs):
        self.pending += 1
        self.peak = max(self.peak, self.pending)
        future = super().submit(fn, *args, **kwargs)
        future.add_done_callback(lambda _f: setattr(self, "pending", self.pending - 1))
        return future


def test_run_bounds_in_flight_tasks(converter_setup):
    """
    在途任务数必须有上限，不能把整批任务一次性 submit。

    回归背景：旧实现先 submit 完全部任务再 as_completed，
    几万张图会同时产生同样数量的 Future 与排队任务。
    """
    converter, in_dir, _ = converter_setup
    converter.config.max_workers = 1  # 窗口 = max(1*4, 16) = 16

    total = 60
    scan_res = ScanResult()
    for i in range(total):
        p = in_dir / f"{i:03d}.jpg"
        p.touch()
        scan_res.to_convert.append(p)

    def worker(path):
        return ConversionResult(file=path, status=Status.SUCCEEDED)

    created = []

    def make_executor(*args, **kwargs):
        executor = _TrackingExecutor(*args, **kwargs)
        created.append(executor)
        return executor

    with (
        patch.object(converter, "_convert_worker", side_effect=worker),
        patch(
            "koma.core.converter.concurrent.futures.ThreadPoolExecutor",
            side_effect=make_executor,
        ),
    ):
        converter.run(iter([(in_dir, scan_res)]))

    assert len(created) == 1
    window = max(converter.config.actual_workers * 4, 16)
    # 旧实现这里会是 total(60)
    assert created[0].peak <= window, (
        f"在途任务峰值 {created[0].peak} 超过窗口 {window}"
    )


def test_run_rejects_copy_convert_target_collision(converter_setup, mock_deps):
    converter, in_dir, out_dir = converter_setup
    copied = in_dir / "chapter.avif"
    converted = in_dir / "chapter.jpg"
    copied.write_bytes(b"copy input")
    converted.write_bytes(b"convert input")
    old_target = out_dir / "chapter.avif"
    old_target.write_bytes(b"previous result")

    scan_result = ScanResult()
    scan_result.to_copy.append(copied)
    scan_result.to_convert.append(converted)

    with (
        patch.object(converter, "_copy_worker") as copy_worker,
        patch.object(converter, "_convert_worker") as convert_worker,
        pytest.raises(ValueError, match="同一输出文件"),
    ):
        converter.run(iter([(in_dir, scan_result)]))

    copy_worker.assert_not_called()
    convert_worker.assert_not_called()
    assert old_target.read_bytes() == b"previous result"


def test_run_rejects_nested_output_root(converter_setup):
    converter, in_dir, _ = converter_setup
    nested_output = in_dir / "generated"
    converter.output_dir = nested_output

    with pytest.raises(ValueError, match="输出目录不能位于输入目录内"):
        converter.run(iter([]))

    assert not nested_output.exists()


def test_run_rejects_nested_custom_extension(converter_setup, monkeypatch):
    converter, in_dir, out_dir = converter_setup
    monkeypatch.setattr(converter.cmd_gen, "get_ext", lambda: "/../escape.avif")
    src = in_dir / "page.jpg"
    src.write_bytes(b"page")
    scan_result = ScanResult()
    scan_result.to_convert.append(src)

    with pytest.raises(ValueError, match="无效的输出扩展名"):
        converter.run(iter([(in_dir, scan_result)]))

    assert list(out_dir.iterdir()) == []


@patch("koma.core.converter.time.sleep")
def test_convert_failure_keeps_previous_target(mock_sleep, converter_setup, mock_deps):
    converter, in_dir, out_dir = converter_setup
    _, mock_run = mock_deps
    src = in_dir / "page.jpg"
    src.write_bytes(b"original")
    target = out_dir / "page.avif"
    target.write_bytes(b"old result")

    def fail_after_partial_output(*args, **kwargs):
        staged = Path(mock_run.call_args.args[0][-1])
        staged.write_bytes(b"partial result")
        raise OSError("编码失败")

    mock_run.side_effect = fail_after_partial_output
    result = converter._convert_worker(src)

    assert result.status == Status.FAILED
    assert target.read_bytes() == b"old result"


@patch("koma.core.converter.time.sleep")
def test_convert_empty_output_keeps_previous_target(
    mock_sleep, converter_setup, mock_deps
):
    converter, in_dir, out_dir = converter_setup
    _, mock_run = mock_deps
    src = in_dir / "page.jpg"
    src.write_bytes(b"original")
    target = out_dir / "page.avif"
    target.write_bytes(b"old result")

    def empty_output(*args, **kwargs):
        Path(mock_run.call_args.args[0][-1]).touch()

    mock_run.side_effect = empty_output
    result = converter._convert_worker(src)

    assert result.status == Status.FAILED
    assert "为空" in result.error
    assert target.read_bytes() == b"old result"


@patch("koma.core.converter.time.sleep")
def test_copy_failure_keeps_previous_target(mock_sleep, converter_setup):
    converter, in_dir, out_dir = converter_setup
    src = in_dir / "page.png"
    src.write_bytes(b"new result")
    target = out_dir / "page.png"
    target.write_bytes(b"old result")

    with patch("koma.core.converter.shutil.copy2", side_effect=OSError("复制失败")):
        result = converter._copy_worker(src)

    assert result.status == Status.FAILED
    assert target.read_bytes() == b"old result"


def test_copy_preserves_metadata_and_run_returns_results(converter_setup):
    converter, in_dir, out_dir = converter_setup
    src = in_dir / "page.webp"
    src.write_bytes(b"copied")
    os.utime(src, (1_700_000_000, 1_700_000_000))
    scan_result = ScanResult()
    scan_result.to_copy.append(src)

    results = converter.run(iter([(in_dir, scan_result)]))

    target = out_dir / "page.webp"
    assert [result.status for result in results] == [Status.COPIED]
    assert target.read_bytes() == b"copied"
    assert target.stat().st_mtime == src.stat().st_mtime


@pytest.mark.skipif(os.name != "nt", reason="仅 Windows 路径大小写不敏感")
def test_run_rejects_case_alias_targets(converter_setup):
    converter, in_dir, out_dir = converter_setup
    upper = in_dir / "Page.jpg"
    lower = in_dir / "page.jpg"
    upper.write_bytes(b"upper")
    lower.write_bytes(b"lower")
    scan_result = ScanResult()
    scan_result.to_convert.extend([upper, lower])

    with pytest.raises(ValueError, match="同一输出文件"):
        converter.run(iter([(in_dir, scan_result)]))

    assert list(out_dir.iterdir()) == []


def test_generate_report_preserves_previous_timestamp_report(
    converter_setup, monkeypatch
):
    """新报告不得覆盖旧版时间戳命名的现有 CSV。"""
    converter, in_dir, out_dir = converter_setup
    previous = out_dir / "convert_report_123.csv"
    previous.write_bytes(b"keep previous report")
    result = ConversionResult(
        file=in_dir / "page.jpg", status=Status.SUCCEEDED, in_size=10, out_size=5
    )
    monkeypatch.setattr("koma.core.converter.time.time", lambda: 123)

    converter._generate_report([result], time.monotonic())

    reports = list(out_dir.glob("convert_report_123_*.csv"))
    assert len(reports) == 1
    assert previous.read_bytes() == b"keep previous report"
    assert "page.jpg" in reports[0].read_text(encoding="utf-8-sig")


def test_output_path_only_for_published_results(converter_setup, mock_deps):
    """只有实际发布成功的结果才暴露输出路径。"""
    converter, in_dir, out_dir = converter_setup
    source = in_dir / "page.jpg"
    source.write_bytes(b"source")
    _, command = mock_deps

    def encode(*args, **kwargs):
        Path(command.call_args.args[0][-1]).write_bytes(b"encoded")

    command.side_effect = encode
    success = converter._convert_worker(source)
    assert success.output_path == out_dir / "page.avif"

    command.side_effect = OSError("编码失败")
    with patch("koma.core.converter.time.sleep"):
        failed = converter._convert_worker(source)
    assert failed.status == Status.FAILED
    assert failed.output_path is None
    assert (out_dir / "page.avif").read_bytes() == b"encoded"


def test_run_writes_reports_outside_dataset(converter_setup, tmp_path):
    """报告目录可与实际转换数据集分离。"""
    converter, in_dir, out_dir = converter_setup
    source = in_dir / "page.webp"
    source.write_bytes(b"page")
    scan = ScanResult(to_copy=[source])
    reports = tmp_path / "reports" / "convert"
    results = converter.run(iter([(in_dir, scan)]), report_dir=reports)

    assert results[0].output_path == out_dir / source.name
    assert len(converter.report_paths) == 1
    assert converter.report_paths[0].parent == reports
    assert converter.report_paths[0].is_file()
    assert not list(out_dir.glob("*.csv"))


def test_report_failure_carries_completed_results(converter_setup, tmp_path):
    """报告失败向服务暴露真实成功结果和准确报告路径。"""
    converter, in_dir, out_dir = converter_setup
    source = in_dir / "page.webp"
    source.write_bytes(b"page")
    scan = ScanResult(to_copy=[source])
    blocked = tmp_path / "blocked"
    blocked.write_bytes(b"file")
    with pytest.raises(ConversionReportError) as error:
        converter.run(iter([(in_dir, scan)]), report_dir=blocked)

    assert error.value.report_path.parent == blocked
    assert error.value.results[0].status == Status.COPIED
    assert error.value.results[0].output_path == out_dir / source.name
    assert (out_dir / source.name).read_bytes() == b"page"
    assert converter.report_paths == []


def test_cancel_before_run_does_not_consume_scan(converter_setup):
    """排队取消不扫描、不提交文件任务。"""
    converter, _, out_dir = converter_setup
    control = TaskControl("convert", lambda event: None)
    control.cancel()

    def scan():
        pytest.fail("取消后不得读取扫描器")
        yield

    with pytest.raises(TaskCancelled):
        converter.run(scan(), control=control)
    assert not list(out_dir.iterdir())


def test_copy_cancel_before_commit_preserves_previous_target(converter_setup):
    """复制结束但提交前取消时删除暂存，不覆盖旧结果。"""
    converter, in_dir, out_dir = converter_setup
    source = in_dir / "page.png"
    source.write_bytes(b"new")
    target = out_dir / source.name
    target.write_bytes(b"old")
    control = TaskControl("convert", lambda event: None)

    def copy_and_cancel(source, staged):
        Path(staged).write_bytes(b"new")
        control.cancel()

    with (
        patch("koma.core.converter.shutil.copy2", side_effect=copy_and_cancel),
        pytest.raises(TaskCancelled),
    ):
        converter._copy_worker(source, control=control)
    assert target.read_bytes() == b"old"
    assert list(out_dir.iterdir()) == [target]


def test_retry_uses_interruptible_control_wait(converter_setup, mock_deps):
    """重试等待交给任务控制器，取消不会再启动下一次编码。"""
    converter, in_dir, _ = converter_setup
    source = in_dir / "page.jpg"
    source.write_bytes(b"page")
    _, command = mock_deps
    command.side_effect = OSError("临时错误")
    control = TaskControl("convert", lambda event: None)

    def cancel_retry(seconds):
        control.cancel()
        control.checkpoint()

    with (
        patch.object(control, "wait_retry", side_effect=cancel_retry) as retry,
        patch("koma.core.converter.time.sleep") as sleep,
        pytest.raises(TaskCancelled),
    ):
        converter._convert_worker(source, control=control)
    retry.assert_called_once_with(1)
    sleep.assert_not_called()
    assert command.call_count == 1


def test_run_cancellation_waits_for_live_command_and_retains_success(
    converter_setup, mock_deps
):
    """取消必须等当前 FFmpeg 返回，取消排队项并保留已提交复制。"""
    converter, in_dir, out_dir = converter_setup
    converter.config.max_workers = 1
    copied = in_dir / "copied.webp"
    copied.write_bytes(b"copied")
    images = [in_dir / f"{index}.jpg" for index in range(30)]
    for image in images:
        image.write_bytes(b"image")
    scan = ScanResult(to_copy=[copied], to_convert=images)
    control = TaskControl("convert", lambda event: None)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    errors = []
    _, command = mock_deps

    def encode(*args, **kwargs):
        started.set()
        if not release.wait(5):
            raise RuntimeError("测试未释放编码器")
        Path(command.call_args.args[0][-1]).write_bytes(b"encoded")

    def run():
        try:
            converter.run(iter([(in_dir, scan)]), control=control)
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    command.side_effect = encode
    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert started.wait(5)
        control.cancel()
        assert not finished.wait(0.1)
    finally:
        release.set()
        worker.join(5)

    assert finished.is_set()
    assert len(errors) == 1
    assert isinstance(errors[0], TaskCancelled)
    assert command.call_count == 1
    assert not list(out_dir.glob("*.avif"))
    assert not list(out_dir.glob(".koma-*"))
    result = control.results[-1]
    assert result.path_changes == (PathChange(copied, out_dir / copied.name),)
    assert result.stats == {"completed": 1, "failed": 0}
    assert len(result.report_paths) == 1


@pytest.mark.parametrize(
    "values",
    [{"include_archives": 1}, {"pack_format": "rar"}, {"preserve_whitelist": "true"}],
)
def test_converter_rejects_invalid_archive_settings(converter_setup, values):
    converter, source, target = converter_setup
    with pytest.raises(ValueError):
        Converter(source, target, converter.config, converter.image_processor, **values)


@pytest.fixture
def archive_converter_setup(converter_setup, mock_deps, ext_config):
    converter, source, target = converter_setup
    converter.include_archives = True
    converter.ext_config = ext_config
    _, command = mock_deps

    def encode(args, **kwargs):
        Path(args[-1]).write_bytes(b"converted")

    command.side_effect = encode
    with patch.object(ArchiveHandler, "_find_7z", return_value=None):
        yield converter, source, target, command


def _write_conversion_archive(path, members=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if members is None:
        members = {"chapter/001.jpg": b"original image"}
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def test_run_defaults_skip_archives(converter_setup):
    converter, source, target = converter_setup
    archive = _write_conversion_archive(source / "book.zip")
    with patch.object(converter, "_archive_worker") as worker:
        assert converter.run(iter([(source, ScanResult(archives=[archive]))])) == []
    worker.assert_not_called()
    assert list(target.iterdir()) == []
    assert archive.is_file()


def test_archive_conversion_preserves_members_and_source(archive_converter_setup):
    converter, source, target, command = archive_converter_setup
    converter.pack_format = "cbz"
    converter.ext_config.misc_whitelist.add("metadata.custom")
    members = {
        "作品/第1话/001.jpg": b"original image",
        "作品/第1话/002.png": b"another image",
        "作品/第1话/003.webp": b"passthrough image",
        "作品/ComicInfo.xml": b"<ComicInfo/>",
        "作品/metadata.custom": b"configured misc",
        "作品/arbitrary.bin": b"unrecognized and skipped",
        "作品/__MACOSX/resource": b"resource fork",
        "作品/新建 Microsoft Word 文档.docx": b"Word document",
        "作品/empty/": b"",
    }
    archive = _write_conversion_archive(source / "系列" / "book.zip", members)
    original = archive.read_bytes()
    results = converter.run(iter([(archive.parent, ScanResult(archives=[archive]))]))

    output = target / "系列" / "book.cbz"
    kept = {
        "作品/ComicInfo.xml",
        "作品/metadata.custom",
        "作品/第1话/001.jpg",
        "作品/第1话/002.png",
        "作品/第1话/003.webp",
    }
    by_member = {str(result.file).partition("!/")[2]: result for result in results}
    expected_members = {name for name in members if not name.endswith("/")}
    assert set(by_member) == expected_members
    assert len(results) == len(expected_members) == 8
    for name, result in by_member.items():
        if name not in kept:
            assert result.status == Status.SKIPPED
            assert result.output_path is None
            assert result.error == "非图片且不在白名单中"
            continue
        converted = name.endswith((".jpg", ".png"))
        destination = (
            str(Path(name).with_suffix(".avif")).replace("\\", "/")
            if converted
            else name
        )
        assert result.output_path == output.as_posix() + "!/" + destination
        assert result.in_size == len(members[name])
        assert result.out_size == len(b"converted" if converted else members[name])
        assert result.status == (Status.SUCCEEDED if converted else Status.COPIED)
    assert converter.path_changes == [PathChange(archive, output)]
    assert not converter.issues
    assert archive.read_bytes() == original
    assert command.call_count == 2
    expected = dict(members)
    del expected["作品/第1话/001.jpg"]
    del expected["作品/第1话/002.png"]
    del expected["作品/arbitrary.bin"]
    del expected["作品/__MACOSX/resource"]
    del expected["作品/新建 Microsoft Word 文档.docx"]
    expected["作品/第1话/001.avif"] = b"converted"
    expected["作品/第1话/002.avif"] = b"converted"
    with zipfile.ZipFile(output) as packed:
        files = {info.filename: packed.read(info) for info in packed.infolist()}
    assert {name: data for name, data in files.items() if not name.endswith("/")} == {
        name: data for name, data in expected.items() if not name.endswith("/")
    }
    assert "作品/empty/" in files
    assert not list(target.rglob(".koma-*"))
    assert len(converter.report_paths) == 1
    with converter.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["源文件"] for row in rows] == [result.file for result in results]
    assert [row["新文件"] for row in rows] == [
        result.output_path or "" for result in results
    ]
    assert len(rows) == 8
    assert sum(row["状态"] == Status.SKIPPED.value for row in rows) == 3


@pytest.mark.parametrize("preserve_whitelist", [True, False])
def test_conversion_copies_only_enabled_whitelist_files(
    converter_setup, preserve_whitelist
):
    """所有扫描文件均有结果；关闭白名单时非图片只报告跳过。"""
    original, source, target = converter_setup
    converter = Converter(
        source,
        target,
        original.config,
        original.image_processor,
        preserve_whitelist=preserve_whitelist,
    )
    converter.ext_config.misc_whitelist.add("thumbs.db")
    metadata = source / "章节/ComicInfo.xml"
    junk_file = source / "Thumbs.db"
    junk_metadata = source / "__MACOSX/README.TXT"
    unknown = source / "other.txt"
    image = source / "page.webp"
    for path in (metadata, junk_file, junk_metadata, unknown, image):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())
    scan = ScanResult(
        to_copy=[image],
        misc=[metadata, junk_file, junk_metadata],
        scanned_files=[metadata, junk_file, junk_metadata, unknown, image],
    )

    results = converter.run(iter([(source, scan)]))

    assert len(results) == 5
    skipped = [result for result in results if result.status == Status.SKIPPED]
    assert len(skipped) == (1 if preserve_whitelist else 4)
    for path in (metadata, junk_file, junk_metadata):
        destination = target / path.relative_to(source)
        assert destination.exists() is preserve_whitelist
        if preserve_whitelist:
            assert destination.read_bytes() == path.read_bytes()
    assert (target / image.name).read_bytes() == image.read_bytes()
    assert not (target / unknown.name).exists()
    by_name = {Path(result.file).name: result for result in skipped}
    assert by_name[unknown.name].error == "非图片且不在白名单中"
    if not preserve_whitelist:
        assert {
            by_name[path.name].error for path in (metadata, junk_file, junk_metadata)
        } == {"未勾选保留白名单文件"}
    with converter.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        rows = {Path(row["源文件"]).name: row for row in csv.DictReader(stream)}
    assert set(rows) == {
        path.name for path in (metadata, junk_file, junk_metadata, unknown, image)
    }
    assert rows[unknown.name]["状态"] == Status.SKIPPED.value
    assert rows[unknown.name]["信息"] == "非图片且不在白名单中"
    if not preserve_whitelist:
        for path in (metadata, junk_file, junk_metadata):
            assert rows[path.name]["状态"] == Status.SKIPPED.value
            assert rows[path.name]["信息"] == "未勾选保留白名单文件"
    for path in (metadata, junk_file, junk_metadata, unknown, image):
        assert path.read_bytes() == path.name.encode()


@pytest.mark.parametrize("preserve_whitelist", [True, False])
def test_archive_conversion_carries_only_images_and_enabled_whitelist(
    archive_converter_setup, preserve_whitelist
):
    converter, source, target, command = archive_converter_setup
    converter.preserve_whitelist = preserve_whitelist
    converter.ext_config.misc_whitelist.add("thumbs.db")
    archive = _write_conversion_archive(
        source / "book.zip",
        {
            "page.jpg": b"image",
            "nested/ComicInfo.xml": b"metadata",
            "Thumbs.db": b"whitelisted metadata",
            "__MACOSX/page.jpg": b"image in named directory",
            "__MACOSX/readme.txt": b"whitelisted metadata",
            "other.bin": b"unrelated member",
            "新建 Microsoft Word 文档.docx": b"Word document",
            "nested.cbz": b"not expanded or copied",
            "empty/": b"",
        },
    )
    original = archive.read_bytes()

    results = converter._archive_worker(archive)

    assert len(results) == 8
    assert all(
        result.output_path is not None
        for result in results
        if result.status != Status.SKIPPED
    )
    assert all(
        result.output_path is None
        for result in results
        if result.status == Status.SKIPPED
    )
    assert sum(result.status == Status.SKIPPED for result in results) == (
        3 if preserve_whitelist else 6
    )
    assert sum(result.status == Status.COPIED for result in results) == (
        3 if preserve_whitelist else 0
    )
    assert command.call_count == 2
    with zipfile.ZipFile(target / "book.zip") as packed:
        names = set(packed.namelist())
        for name in ("nested/ComicInfo.xml", "Thumbs.db", "__MACOSX/readme.txt"):
            assert (name in names) is preserve_whitelist
        assert packed.read("page.avif") == b"converted"
        assert packed.read("__MACOSX/page.avif") == b"converted"
        assert not {"other.bin", "新建 Microsoft Word 文档.docx", "nested.cbz"} & names
        assert "empty/" in names
    assert archive.read_bytes() == original
    assert not list(target.rglob(".koma-*"))


def test_archive_plan_rejects_output_collisions(archive_converter_setup):
    converter, source, target, command = archive_converter_setup
    first = _write_conversion_archive(source / "book.zip")
    second = _write_conversion_archive(source / "book.cbz")
    with pytest.raises(ValueError, match="同一输出文件"):
        converter.run(iter([(source, ScanResult(archives=[first, second]))]))
    command.assert_not_called()
    assert list(target.iterdir()) == []


def test_archive_plan_rejects_misc_target_collision(archive_converter_setup):
    converter, source, target, command = archive_converter_setup
    archive = _write_conversion_archive(source / "book.cbz")
    converter.ext_config.misc_whitelist.add("book.zip")
    misc = source / "book.zip"
    misc.write_bytes(b"preserved")
    with pytest.raises(ValueError, match="同一输出文件"):
        converter.run(iter([(source, ScanResult(archives=[archive], misc=[misc]))]))
    command.assert_not_called()
    assert list(target.iterdir()) == []


def test_archive_existing_output_is_not_overwritten(archive_converter_setup):
    converter, source, target, command = archive_converter_setup
    archive = _write_conversion_archive(source / "book.zip")
    output = target / "book.zip"
    output.write_bytes(b"previous result")
    assert converter._archive_worker(archive) == []
    assert not converter.path_changes
    assert "已存在" in converter.issues[0].message
    assert output.read_bytes() == b"previous result"
    command.assert_not_called()
    assert list(target.iterdir()) == [output]


def test_archive_publish_race_does_not_overwrite(archive_converter_setup):
    converter, source, target, _ = archive_converter_setup
    archive = _write_conversion_archive(source / "book.zip")

    def publish(staged, output):
        output.write_bytes(b"concurrent result")
        from koma.core.file_safety import move_no_replace

        move_no_replace(staged, output)

    with patch("koma.core.converter.move_no_replace", side_effect=publish):
        results = converter._archive_worker(archive)
    assert all(
        result.status == Status.FAILED and result.output_path is None
        for result in results
    )
    assert not converter.path_changes
    assert converter.issues
    assert (target / "book.zip").read_bytes() == b"concurrent result"
    assert not list(target.glob(".koma-*"))


@pytest.mark.parametrize(
    "members",
    [
        {"page.jpg": b"image", "page.png": b"other image"},
        {"page.jpg": b"image", "page.avif": b"existing image"},
        {"page.jpg": b"image", "page.avif/": b""},
    ],
)
def test_archive_member_collisions_fail_without_encoding(
    archive_converter_setup, members
):
    converter, source, target, command = archive_converter_setup
    archive = _write_conversion_archive(source / "book.zip", members)
    original = archive.read_bytes()
    results = converter._archive_worker(archive)
    assert len(results) == sum(not name.endswith("/") for name in members)
    assert all(result.status == Status.FAILED for result in results)
    assert all("归档内容输出冲突" in result.error for result in results)
    assert "归档内容输出冲突" in converter.issues[0].message
    assert not converter.path_changes
    command.assert_not_called()
    assert archive.read_bytes() == original
    assert list(target.iterdir()) == []


def test_archive_duplicate_members_are_rejected(archive_converter_setup):
    converter, source, target, command = archive_converter_setup
    archive = _write_conversion_archive(source / "book.zip")
    with zipfile.ZipFile(archive, "a") as packed, pytest.warns(UserWarning):
        packed.writestr("chapter/001.jpg", b"duplicate")
    assert converter._archive_worker(archive) == []
    assert "重复或别名" in converter.issues[0].message
    command.assert_not_called()
    assert list(target.iterdir()) == []


def test_archive_extraction_failure_retains_source(archive_converter_setup):
    converter, source, target, command = archive_converter_setup
    archive = _write_conversion_archive(source / "book.zip")
    original = archive.read_bytes()
    with patch.object(ArchiveHandler, "extract", side_effect=RuntimeError("解压失败")):
        assert converter._archive_worker(archive) == []
    assert "解压失败" in converter.issues[0].message
    assert archive.read_bytes() == original
    command.assert_not_called()
    assert list(target.iterdir()) == []


def test_archive_incomplete_member_mapping_is_rejected(archive_converter_setup):
    converter, source, target, command = archive_converter_setup
    archive = _write_conversion_archive(source / "book.zip")
    extract = ArchiveHandler.extract

    def incomplete(handler, *args, **kwargs):
        result = extract(handler, *args, **kwargs)
        return ExtractResult(result.root, {})

    with patch.object(ArchiveHandler, "extract", incomplete):
        assert converter._archive_worker(archive) == []
    assert "归档内容映射与解压内容不一致" in converter.issues[0].message
    command.assert_not_called()
    assert list(target.iterdir()) == []


@pytest.mark.parametrize("failure", ["false", "empty", "missing", "content"])
def test_archive_pack_failures_are_errors(archive_converter_setup, failure):
    converter, source, target, _ = archive_converter_setup
    archive = _write_conversion_archive(source / "book.zip")
    original = archive.read_bytes()

    def pack(handler, root, output, **kwargs):
        if failure == "false":
            return False
        if failure == "empty":
            output.touch()
        else:
            with zipfile.ZipFile(output, "w") as packed:
                if failure == "content":
                    packed.writestr("chapter/", b"")
                    packed.writestr("chapter/001.avif", b"wrong content")
        return True

    with patch.object(ArchiveHandler, "pack", pack):
        results = converter._archive_worker(archive)
    assert len(results) == 1
    assert results[0].status == Status.FAILED
    assert results[0].output_path is None
    assert results[0].out_size == 0
    assert results[0].file == archive.as_posix() + "!/chapter/001.jpg"
    assert converter.issues and not converter.path_changes
    assert archive.read_bytes() == original
    assert list(target.iterdir()) == []


def test_archive_conversion_failure_keeps_failed_member(archive_converter_setup):
    converter, source, target, command = archive_converter_setup
    archive = _write_conversion_archive(source / "book.zip")
    original = archive.read_bytes()
    command.side_effect = OSError("FFmpeg failure")
    with patch("koma.core.converter.time.sleep"):
        results = converter.run(iter([(source, ScanResult(archives=[archive]))]))
    assert len(results) == 1
    assert results[0].file == archive.as_posix() + "!/chapter/001.jpg"
    assert results[0].status == Status.FAILED
    assert "FFmpeg failure" in results[0].error
    assert results[0].output_path is None
    assert archive.read_bytes() == original
    assert not (target / "book.zip").exists()
    assert not list(target.glob(".koma-*"))


def test_archive_cancellation_cleans_workspace(archive_converter_setup):
    converter, source, target, command = archive_converter_setup
    archive = _write_conversion_archive(source / "book.zip")
    original = archive.read_bytes()
    control = TaskControl("convert", lambda event: None)

    def cancel(args, **kwargs):
        Path(args[-1]).write_bytes(b"converted")
        control.cancel()

    command.side_effect = cancel
    with pytest.raises(TaskCancelled):
        converter.run(
            iter([(source, ScanResult(archives=[archive]))]),
            control=control,
            export_report=False,
        )
    recovered = control.results[-1]
    assert recovered.status == "cancelled"
    assert recovered.path_changes == ()
    assert len(recovered.conversion_results) == 1
    member = recovered.conversion_results[0]
    assert member.file == archive.as_posix() + "!/chapter/001.jpg"
    assert member.status == Status.CANCELLED
    assert member.output_path is None and member.out_size == 0
    assert archive.read_bytes() == original
    assert list(target.iterdir()) == []


def test_archive_extensions_filter_is_respected(archive_converter_setup):
    converter, source, target, command = archive_converter_setup
    converter.ext_config.archive = {".cbz"}
    archive = _write_conversion_archive(source / "book.zip")
    assert converter.run(iter([(source, ScanResult(archives=[archive]))])) == []
    command.assert_not_called()
    assert list(target.iterdir()) == []


@pytest.mark.parametrize("fmt", ["7z", "cb7"])
def test_archive_missing_7zip_is_reported(archive_converter_setup, fmt):
    converter, source, target, _ = archive_converter_setup
    converter.pack_format = fmt
    archive = _write_conversion_archive(source / "book.zip")
    original = archive.read_bytes()
    results = converter._archive_worker(archive)
    assert len(results) == 1
    assert results[0].status == Status.FAILED
    assert "重打包失败" in results[0].error
    assert results[0].output_path is None
    assert converter.issues and not converter.path_changes
    assert archive.read_bytes() == original
    assert list(target.iterdir()) == []


def test_archive_unowned_extraction_is_rejected(archive_converter_setup, tmp_path):
    converter, source, target, command = archive_converter_setup
    archive = _write_conversion_archive(source / "book.zip")
    outside = tmp_path / "outside"
    outside.mkdir()
    image = outside / "page.jpg"
    image.write_bytes(b"must stay intact")
    with patch.object(
        ArchiveHandler,
        "extract",
        return_value=ExtractResult(outside, {"page.jpg": image}),
    ):
        assert converter._archive_worker(archive) == []
    assert "独占工作区" in converter.issues[0].message
    assert image.read_bytes() == b"must stay intact"
    command.assert_not_called()
    assert list(target.iterdir()) == []


def test_archive_image_conversion_respects_extensions(archive_converter_setup):
    converter, source, target, command = archive_converter_setup
    converter.ext_config.convert = {".png"}
    converter.ext_config.passthrough.add(".jpg")
    archive = _write_conversion_archive(
        source / "book.zip",
        {"page.jpg": b"preserved image", "page.png": b"converted image"},
    )
    results = converter._archive_worker(archive)
    assert {result.status for result in results} == {Status.COPIED, Status.SUCCEEDED}
    command.assert_called_once()
    with zipfile.ZipFile(target / "book.zip") as packed:
        assert set(packed.namelist()) == {"page.jpg", "page.avif"}
        assert packed.read("page.jpg") == b"preserved image"
        assert packed.read("page.avif") == b"converted"
    assert not list(target.glob(".koma-*"))


@pytest.mark.parametrize("workers", [1, 3])
def test_archive_conversion_bounds_encoders_and_serializes_workspaces(
    archive_converter_setup, monkeypatch, workers
):
    converter, source, target, command = archive_converter_setup
    converter.config.max_workers = workers
    monkeypatch.setattr("koma.core.converter.MAX_RETRIES", 1)
    image_count = workers * 6
    members = {f"{index}.jpg": b"image" for index in range(image_count)}
    archives = [
        _write_conversion_archive(source / f"book-{index}.zip", members)
        for index in range(2)
    ]
    pages = [source / f"loose-{index}.jpg" for index in range(workers)]
    for page in pages:
        page.write_bytes(b"loose image")
    barrier = threading.Barrier(workers, timeout=1)
    lock = threading.Lock()
    active = 0
    peak = 0

    def encode(args, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait()
            Path(args[-1]).write_bytes(b"converted")
        finally:
            with lock:
                active -= 1

    command.side_effect = encode
    extraction_workspaces = []
    extract = ArchiveHandler.extract

    original_sources = {archive: archive.read_bytes() for archive in archives}

    def inspect_extract(handler, archive, output_root, **kwargs):
        active = list(target.glob(".koma-convert-*"))
        assert len(active) == 1
        workspace = active[0]
        if workspace not in extraction_workspaces:
            assert all(not prior.exists() for prior in extraction_workspaces)
            extraction_workspaces.append(workspace)
        return extract(handler, archive, output_root, **kwargs)

    monkeypatch.setattr(ArchiveHandler, "extract", inspect_extract)
    results = converter.run(
        iter([(source, ScanResult(to_convert=pages, archives=archives))]),
        export_report=False,
    )

    assert len(results) == len(pages) + len(archives) * image_count
    assert all(
        result.status in {Status.SUCCEEDED, Status.SIZE_INCREASED} for result in results
    )
    assert peak == workers
    assert len(extraction_workspaces) == len(archives)
    assert not list(target.glob(".koma-convert-*"))
    for archive in archives:
        assert archive.read_bytes() == original_sources[archive]
        with zipfile.ZipFile(target / archive.name) as packed:
            assert {info.filename for info in packed.infolist()} == {
                f"{index}.avif" for index in range(image_count)
            }
            assert packed.read("0.avif") == b"converted"
    for page in pages:
        assert page.read_bytes() == b"loose image"
        assert (target / page.with_suffix(".avif").name).read_bytes() == b"converted"


@pytest.mark.parametrize("failure", ["cancel", "error"])
def test_archive_failure_waits_for_all_live_encoders(
    archive_converter_setup, monkeypatch, failure
):
    converter, source, target, command = archive_converter_setup
    converter.config.max_workers = 2
    monkeypatch.setattr("koma.core.converter.MAX_RETRIES", 1)
    archive = _write_conversion_archive(
        source / "book.zip", {"1.jpg": b"first", "2.jpg": b"second"}
    )
    original = archive.read_bytes()
    control = TaskControl("convert", lambda _: None)
    barrier = threading.Barrier(2, timeout=2)
    lock = threading.Lock()
    started = threading.Event()
    fail = threading.Event()
    first_finished = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    paths = []
    results = []
    errors = []

    def encode(args, **kwargs):
        path = Path(args[-1])
        with lock:
            first = not paths
            paths.append(path)
        barrier.wait()
        if first:
            assert fail.wait(2)
            first_finished.set()
            if failure == "error":
                raise OSError("编码失败")
        else:
            started.set()
            assert release.wait(2)
        assert path.parent.is_dir()
        path.write_bytes(b"converted")

    def run():
        try:
            results.extend(
                converter.run(
                    iter([(source, ScanResult(archives=[archive]))]),
                    control=control,
                    export_report=False,
                )
            )
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    command.side_effect = encode
    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert started.wait(2)
        if failure == "cancel":
            control.cancel()
        fail.set()
        assert first_finished.wait(2)
        assert not finished.wait(0.05)
        assert paths[1].parent.is_dir()
    finally:
        fail.set()
        release.set()
        worker.join(3)
    assert not worker.is_alive()
    if failure == "cancel":
        assert len(errors) == 1
        assert isinstance(errors[0], TaskCancelled)
    else:
        assert errors == []
        assert len(results) == 2
        assert all(result.status == Status.FAILED for result in results)
        assert any("编码失败" in result.error for result in results)
        assert all(result.output_path is None for result in results)
    assert command.call_count == 2
    assert archive.read_bytes() == original
    assert list(target.iterdir()) == []


def test_avif_alpha_verification_failure_preserves_source_and_previous_result(
    converter_setup, mock_image_processor, monkeypatch
):
    converter, in_dir, out_dir = converter_setup
    source = in_dir / "透明.png"
    source.write_bytes(b"original-alpha")
    target = out_dir / "透明.avif"
    target.write_bytes(b"previous-result")
    mock_image_processor.analyze.return_value = ImageInfo(bit_depth=8, has_alpha=True)

    def fingerprint(path, *_args, **_kwargs):
        return (2, 2), (b"source-alpha" if path == source else b"corrupt-alpha",)

    def encode(args, **_kwargs):
        Path(args[-1]).write_bytes(b"encoded-with-corrupt-alpha")

    monkeypatch.setattr(converter, "_pixel_fingerprints", fingerprint)
    with (
        patch("koma.core.converter.subprocess.run", side_effect=encode) as command,
        patch("koma.core.converter.time.sleep") as sleep,
    ):
        result = converter._convert_worker(source)
    assert result.status == Status.FAILED
    assert "透明通道" in result.error
    assert source.read_bytes() == b"original-alpha"
    assert target.read_bytes() == b"previous-result"
    assert list(out_dir.iterdir()) == [target]
    assert command.call_count == 1
    sleep.assert_not_called()


@pytest.mark.parametrize("corrupt", [False, True])
def test_lossless_checks_pixels_before_replacing_existing_output(
    tmp_path, converter_config, mock_image_processor, monkeypatch, corrupt
):
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    converter_config.format = "webp"
    converter_config.lossless = True
    source = tmp_path / "原图.png"
    target = tmp_path / "结果.webp"
    target.write_bytes(b"previous-result")
    with Image.new("RGBA", (2, 2), (20, 40, 60, 128)) as image:
        image.save(source)
        digest = (
            hashlib.md5(image.tobytes(), usedforsecurity=False).hexdigest().encode()
        )
    before = source.read_bytes()
    mock_image_processor.analyze.return_value = ImageInfo(bit_depth=8, has_alpha=True)
    converter = Converter(
        tmp_path, tmp_path / "out", converter_config, mock_image_processor
    )
    monkeypatch.setattr(
        converter, "_pixel_fingerprints", lambda *_: ((2, 2), (digest,))
    )

    def encode(args, **kwargs):
        color = (21, 40, 60, 128) if corrupt else (20, 40, 60, 128)
        with Image.new("RGBA", (2, 2), color) as image:
            image.save(args[-1], format="WEBP", lossless=True, exact=True)
        return subprocess.CompletedProcess(args, 0)

    with (
        patch("koma.core.converter.subprocess.run", side_effect=encode) as command,
        patch("koma.core.converter.time.sleep") as sleep,
    ):
        result = converter._image_worker(source, target_file=target)
    assert source.read_bytes() == before
    assert command.call_count == 1
    sleep.assert_not_called()
    assert not list(tmp_path.glob(".koma-*"))
    if corrupt:
        assert result.status == Status.FAILED
        assert "无损校验失败" in result.error
        assert result.out_size == 0
        assert target.read_bytes() == b"previous-result"
    else:
        assert result.status in {Status.SUCCEEDED, Status.SIZE_INCREASED}
        with Image.open(target) as image:
            assert image.convert("RGBA").getpixel((0, 0)) == (20, 40, 60, 128)


def test_lossless_cancel_during_verification_keeps_previous_output(
    tmp_path, converter_config, mock_image_processor, monkeypatch
):
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    converter_config.format = "webp"
    converter_config.lossless = True
    source = tmp_path / "原图.png"
    with Image.new("RGB", (2, 2), "red") as image:
        image.save(source)
    target = tmp_path / "结果.webp"
    target.write_bytes(b"previous")
    mock_image_processor.analyze.return_value = ImageInfo(bit_depth=8)
    converter = Converter(
        tmp_path, tmp_path / "out", converter_config, mock_image_processor
    )
    control = TaskControl("convert", lambda _: None)

    def fingerprint_and_cancel(*_):
        control.cancel()
        return (2, 2), (b"unused",)

    def encode(args, **kwargs):
        with Image.new("RGB", (2, 2), "red") as image:
            image.save(args[-1], format="WEBP", lossless=True)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(converter, "_pixel_fingerprints", fingerprint_and_cancel)
    with (
        patch("koma.core.converter.subprocess.run", side_effect=encode),
        pytest.raises(TaskCancelled),
    ):
        converter._image_worker(source, target_file=target, control=control)
    assert target.read_bytes() == b"previous"
    assert source.is_file()
    assert not list(tmp_path.glob(".koma-*"))


def test_lossless_empty_decode_is_not_published(
    tmp_path, converter_config, mock_image_processor, monkeypatch
):
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    converter_config.format = "jxl"
    converter_config.lossless = True
    source = tmp_path / "原图.png"
    source.write_bytes(b"original")
    target = tmp_path / "结果.jxl"
    target.write_bytes(b"previous")
    mock_image_processor.analyze.return_value = ImageInfo(bit_depth=8)
    converter = Converter(
        tmp_path, tmp_path / "out", converter_config, mock_image_processor
    )

    def encode_or_decode(args, **kwargs):
        if args[-1] != "-":
            Path(args[-1]).write_bytes(b"staged")
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    with (
        patch("koma.core.converter.subprocess.run", side_effect=encode_or_decode),
        patch("koma.core.converter.time.sleep") as sleep,
    ):
        result = converter._image_worker(source, target_file=target)
    assert result.status == Status.FAILED
    assert "逐帧像素" in result.error
    assert source.read_bytes() == b"original"
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".koma-*"))
    sleep.assert_not_called()


def test_encoder_error_keeps_actionable_stderr_without_retry(
    converter_setup, mock_deps
):
    converter, in_dir, _ = converter_setup
    _, command = mock_deps
    source = in_dir / "图.png"
    source.write_bytes(b"original")
    command.side_effect = subprocess.CalledProcessError(
        1, ["ffmpeg"], stderr="编码器不支持当前位深".encode()
    )
    result = converter._convert_worker(source)
    assert result.status == Status.FAILED
    assert result.error == "编码器不支持当前位深"
    assert command.call_count == 1


@pytest.mark.parametrize(
    ("format_name", "depth"),
    [("webp", 8), ("avif (aom)", 12), ("avif (svt)", 10), ("jxl", 16)],
)
def test_downgrade_is_success_with_warning_in_existing_csv_column(
    converter_setup,
    mock_deps,
    mock_image_processor,
    monkeypatch,
    format_name,
    depth,
):
    original, source_dir, output_dir = converter_setup
    original.config.format = format_name
    converter = Converter(source_dir, output_dir, original.config, mock_image_processor)
    monkeypatch.setattr(
        converter,
        "_prepare_high_depth_source",
        lambda source, workspace, info, control: (source, info, ""),
    )
    source = source_dir / "高位深.png"
    source.write_bytes(b"source pixels")
    mock_image_processor.analyze.return_value = ImageInfo(bit_depth=32)
    _, command = mock_deps

    def encode(args, **_kwargs):
        Path(args[-1]).write_bytes(b"converted")

    command.side_effect = encode
    results = converter.run(iter([(source_dir, ScanResult(to_convert=[source]))]))
    assert len(results) == 1
    result = results[0]
    assert result.status == Status.WARNING
    assert f"32→{depth} 位" in result.error
    assert result.output_path.read_bytes() == b"converted"
    assert source.read_bytes() == b"source pixels"
    with converter.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows[0]) == 7
    assert rows[0]["状态"] == Status.WARNING.value
    assert rows[0]["信息"] == result.error


def test_archive_downgrade_warning_keeps_member_details_in_csv(
    archive_converter_setup, mock_image_processor
):
    converter, source_dir, _target, _command = archive_converter_setup
    mock_image_processor.analyze.return_value = ImageInfo(bit_depth=16)
    source = _write_conversion_archive(
        source_dir / "作品.zip", {"章节/16位.png": b"original"}
    )
    before = source.read_bytes()
    results = converter.run(iter([(source_dir, ScanResult(archives=[source]))]))
    assert len(results) == 1
    result = results[0]
    assert result.status == Status.WARNING
    assert result.file == source.as_posix() + "!/章节/16位.png"
    assert "16→10 位" in result.error
    with zipfile.ZipFile(_target / "作品.zip") as archive:
        assert archive.read("章节/16位.avif") == b"converted"
    assert source.read_bytes() == before
    with converter.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["状态"] == Status.WARNING.value
    assert row["信息"] == result.error
    assert row["源文件"] == result.file
    assert row["新文件"] == (_target / "作品.zip").as_posix() + "!/章节/16位.avif"


def test_custom_parameters_keep_depth_control_without_builtin_warning(
    converter_setup, mock_deps, mock_image_processor
):
    original, source_dir, output_dir = converter_setup
    original.config.custom_ext = ".webp"
    original.config.custom_params = "-c:v libwebp -lossless 0"
    converter = Converter(source_dir, output_dir, original.config, mock_image_processor)
    source = source_dir / "高位深.png"
    source.write_bytes(b"original")
    mock_image_processor.analyze.return_value = ImageInfo(bit_depth=32, has_alpha=True)
    _, command = mock_deps
    command.side_effect = lambda args, **_kwargs: Path(args[-1]).write_bytes(b"small")
    result = converter._convert_worker(source)
    assert result.status == Status.SUCCEEDED
    assert result.error == ""
    assert result.output_path.read_bytes() == b"small"


@pytest.fixture
def prepare_depth_input(tmp_path, monkeypatch):
    source = tmp_path / "source.tiff"
    source.write_bytes(b"decoder input")
    workspace = tmp_path / "owned"
    workspace.mkdir()

    def prepare(frames, info=None):
        monkeypatch.setattr("koma.core.converter.cv2.imcount", lambda *_: len(frames))

        def decode(_encoded, _flags, *, range):
            frame = frames[range[0]]
            return (False, []) if frame is None else (True, [frame.copy()])

        monkeypatch.setattr("koma.core.converter.cv2.imdecodemulti", decode)
        return Converter._prepare_high_depth_source(
            source, workspace, info or ImageInfo(bit_depth=32), None
        )

    return prepare


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (
            np.array(
                [[-np.inf, -0.25, 0, 0.5, 1, 2, np.nan, np.inf]], dtype=np.float32
            ),
            [0, 0, 0, 32768, 65535, 65535, 0, 65535],
        ),
        (
            np.array([[-2, 0, 1 << 30, (1 << 31) - 1]], dtype=np.int32),
            [0, 0, 32768, 65535],
        ),
        (np.array([[0, 1 << 31, (1 << 32) - 1]], dtype=np.uint32), [0, 32768, 65535]),
    ],
)
def test_high_depth_preparation_has_explicit_clipping_and_scaling(
    prepare_depth_input, values, expected
):
    path, info, note = prepare_depth_input([values])
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert image.dtype == np.uint16
    assert image[0].tolist() == expected
    assert not info.is_animated
    assert note


def test_high_depth_preparation_keeps_mixed_frame_alpha(prepare_depth_input):
    maximum = np.iinfo(np.int32).max
    frames = [
        np.full((2, 2), maximum, dtype=np.int32),
        np.full((2, 2, 3), maximum, dtype=np.int32),
        np.full((2, 2, 4), 0.25, dtype=np.float32),
    ]
    manifest, info, _note = prepare_depth_input(frames)
    paths = [
        manifest.parent / shlex.split(line)[1]
        for line in manifest.read_text().splitlines()
        if line.startswith("file ")
    ]
    assert len(paths) == 3
    assert info.is_animated and info.has_alpha and not info.is_grayscale
    for path in paths[:2]:
        image = cv2.imdecode(
            np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )
        assert image.shape == (2, 2, 4)
        assert np.all(image == 65535)
    image = cv2.imdecode(
        np.fromfile(str(paths[2]), dtype=np.uint8), cv2.IMREAD_UNCHANGED
    )
    assert np.all(image == 16384)


def test_high_depth_gray_alpha_is_not_discarded(prepare_depth_input):
    frame = np.empty((2, 2, 2), dtype=np.float32)
    frame[:, :, 0], frame[:, :, 1] = 0.25, 0.5
    path, info, _note = prepare_depth_input(
        [frame], ImageInfo(bit_depth=32, has_alpha=True)
    )
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert info.has_alpha and info.is_grayscale
    assert np.all(image[:, :, :3] == 16384)
    assert np.all(image[:, :, 3] == 32768)


@pytest.mark.parametrize("frames", [[], [np.ones((2, 2), dtype=np.float32), None]])
def test_high_depth_preparation_rejects_missing_frames(prepare_depth_input, frames):
    with pytest.raises(ValueError, match="解码"):
        prepare_depth_input(frames)


def test_high_depth_preparation_rejects_lost_alpha(prepare_depth_input):
    with pytest.raises(ValueError, match="透明通道解码不完整"):
        prepare_depth_input(
            [np.ones((2, 2), dtype=np.float32)], ImageInfo(bit_depth=32, has_alpha=True)
        )


def test_high_depth_decode_failure_keeps_source_and_previous_output(
    converter_setup, mock_deps, mock_image_processor, monkeypatch
):
    converter, source_dir, output_dir = converter_setup
    _generator, command = mock_deps
    source = source_dir / "无法解码.tiff"
    source.write_bytes(b"original invalid image")
    target = output_dir / "无法解码.avif"
    target.write_bytes(b"previous")
    mock_image_processor.analyze.return_value = ImageInfo(bit_depth=32)
    monkeypatch.setattr("koma.core.converter.cv2.imcount", lambda *_: 0)
    result = converter._convert_worker(source)
    assert result.status == Status.FAILED
    assert "解码" in result.error
    assert source.read_bytes() == b"original invalid image"
    assert target.read_bytes() == b"previous"
    assert not list(output_dir.glob(".koma-*"))
    command.assert_not_called()


def test_cancel_during_high_depth_preparation_keeps_previous_output(
    converter_setup, mock_deps, mock_image_processor, monkeypatch
):
    converter, source_dir, output_dir = converter_setup
    _generator, command = mock_deps
    source = source_dir / "高位深多页.tiff"
    with (
        Image.fromarray(np.zeros((8, 8), dtype=np.float32)) as first,
        Image.fromarray(np.ones((8, 8), dtype=np.float32)) as second,
    ):
        first.save(source, save_all=True, append_images=[second])
    before = source.read_bytes()
    target = output_dir / "高位深多页.avif"
    target.write_bytes(b"previous")
    mock_image_processor.analyze.return_value = ImageInfo(
        bit_depth=32, is_animated=True
    )
    control = TaskControl("cancel-preparation", lambda _event: None)
    original_encode = cv2.imencode

    def cancel_after_frame(*args, **kwargs):
        result = original_encode(*args, **kwargs)
        control.cancel()
        return result

    monkeypatch.setattr("koma.core.converter.cv2.imencode", cancel_after_frame)
    with pytest.raises(TaskCancelled):
        converter._convert_worker(source, control=control)
    assert source.read_bytes() == before
    assert target.read_bytes() == b"previous"
    assert not list(output_dir.glob(".koma-*"))
    command.assert_not_called()


@pytest.mark.parametrize("failure", ["pack", "cancel"])
def test_archive_unpublished_warning_keeps_committed_loose_file(
    archive_converter_setup, mock_image_processor, monkeypatch, caplog, failure
):
    converter, source, target, _ = archive_converter_setup
    mock_image_processor.analyze.return_value = ImageInfo(bit_depth=16)
    loose = source / "loose.webp"
    loose.write_bytes(b"already copied")
    archive = _write_conversion_archive(
        source / "book.zip", {"10.png": b"page ten", "2.png": b"page two"}
    )
    before = archive.read_bytes()
    control = TaskControl("convert", lambda _: None)

    def pack(*args, **kwargs):
        # 成员转换完成不代表归档已经发布，打包之前不能打印成功或降位警告行。
        assert "位深降低" not in caplog.text
        if failure == "cancel":
            control.cancel()
            raise TaskCancelled()
        return False

    monkeypatch.setattr(ArchiveHandler, "pack", pack)
    with caplog.at_level(logging.INFO):
        if failure == "cancel":
            with pytest.raises(TaskCancelled):
                converter.run(
                    iter([(source, ScanResult(to_copy=[loose], archives=[archive]))]),
                    control=control,
                )
            recovered = control.results[-1]
            results = list(recovered.conversion_results)
            assert recovered.path_changes == (PathChange(loose, target / loose.name),)
            assert recovered.stats == {"completed": 1, "failed": 0}
        else:
            results = converter.run(
                iter([(source, ScanResult(to_copy=[loose], archives=[archive]))]),
                control=control,
            )
    members = [result for result in results if isinstance(result.file, str)]
    assert [result.file for result in members] == [
        archive.as_posix() + "!/2.png",
        archive.as_posix() + "!/10.png",
    ]
    assert all("16→10 位" in result.error for result in members)
    assert all(
        result.output_path is None and result.out_size == 0 for result in members
    )
    assert {result.status for result in members} == {
        Status.FAILED if failure == "pack" else Status.CANCELLED
    }
    assert converter.path_changes == [PathChange(loose, target / loose.name)]
    assert (target / loose.name).read_bytes() == b"already copied"
    assert archive.read_bytes() == before
    assert not (target / "book.zip").exists()
    assert "koma_extract_" not in caplog.text
    with converter.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert [row["新文件"] for row in rows if "!/" in row["源文件"]] == ["", ""]


@pytest.mark.parametrize("cleanup_error", ["failure", "cancelled"])
def test_archive_cleanup_after_publication_keeps_member_success_and_output(
    archive_converter_setup, monkeypatch, cleanup_error
):
    import tempfile

    converter, source, target, _ = archive_converter_setup
    archive = _write_conversion_archive(source / "book.cbz", {"pages/2.jpg": b"page"})
    original = archive.read_bytes()
    control = TaskControl("convert", lambda _: None)
    temporary_directory = tempfile.TemporaryDirectory

    @contextmanager
    def fail_cleanup(*args, **kwargs):
        with temporary_directory(*args, **kwargs) as directory:
            yield directory
        if kwargs.get("prefix") == ".koma-convert-":
            if cleanup_error == "cancelled":
                raise TaskCancelled("提交后清理时取消")
            raise OSError("提交后清理失败")

    monkeypatch.setattr("koma.core.converter.tempfile.TemporaryDirectory", fail_cleanup)
    if cleanup_error == "cancelled":
        with pytest.raises(TaskCancelled):
            converter.run(
                iter([(source, ScanResult(archives=[archive]))]), control=control
            )
        result = control.results[-1]
        rows = result.conversion_results
        assert result.path_changes == (PathChange(archive, target / "book.zip"),)
    else:
        rows = converter.run(
            iter([(source, ScanResult(archives=[archive]))]), control=control
        )
        assert converter.issues and "提交后清理失败" in converter.issues[0].message
    assert len(rows) == 1
    assert rows[0].file == f"{archive.as_posix()}!/pages/2.jpg"
    assert rows[0].status == Status.SIZE_INCREASED
    assert rows[0].output_path == f"{(target / 'book.zip').as_posix()}!/pages/2.avif"
    assert rows[0].out_size == len(b"converted")
    assert converter.path_changes == [PathChange(archive, target / "book.zip")]
    with zipfile.ZipFile(target / "book.zip") as stream:
        assert stream.read("pages/2.avif") == b"converted"
    assert archive.read_bytes() == original
    with converter.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        report_rows = list(csv.DictReader(stream))
    assert len(report_rows) == 1
    assert report_rows[0]["源文件"] == rows[0].file
    assert report_rows[0]["新文件"] == rows[0].output_path
    assert report_rows[0]["状态"] == rows[0].status.value
