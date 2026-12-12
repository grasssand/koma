import csv
from pathlib import Path

import pytest

from koma.core.command_generator import CommandGenerator
from koma.core.converter import Converter
from koma.core.operation_models import (
    CleanOptions,
    ConvertOptions,
    RenameOptions,
)
from koma.core.operations import OperationService
from koma.core.results import ConversionResult, Status
from koma.core.task import ReviewDecision, TaskCancelled, TaskControl


def test_convert_uses_global_worker_count_without_mutating_config(
    tmp_path, global_config, mock_image_processor, monkeypatch
):
    from unittest.mock import Mock

    global_config.converter.max_workers = 7
    global_config.converter.quality = 61
    global_config.converter.webp_compression_level = 1
    global_config.converter.webp_preset = "picture"
    converter = Mock()
    converter.run.return_value = []
    converter.report_paths = []
    converter.path_changes = []
    converter.issues = []
    factory = Mock(return_value=converter)
    monkeypatch.setattr("koma.core.operations.Converter", factory)
    service = OperationService(
        global_config, TaskControl("convert", lambda _: None), lambda _: None
    )
    service.processor = mock_image_processor
    options = ConvertOptions(
        format="webp",
        quality=88,
        webp_compression_level=5,
        webp_preset="text",
    )

    result = service.convert(tmp_path, tmp_path / "output", options)

    config = factory.call_args.args[2]
    assert result.status == "succeeded"
    assert config.max_workers == 7
    assert config.quality == 88
    assert config.webp_compression_level == 5
    assert config.webp_preset == "text"
    assert global_config.converter.quality == 61
    assert global_config.converter.webp_compression_level == 1
    assert global_config.converter.webp_preset == "picture"
    assert service.config.converter.quality == 61


def test_convert_warning_remains_successful_with_output_and_csv(
    tmp_path, global_config, mock_image_processor, monkeypatch
):
    source = tmp_path / "input"
    source.mkdir()
    image = source / "page.png"
    image.write_bytes(b"original")
    target = tmp_path / "output"
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")

    def encode(converter, path, *, control=None):
        output = converter._target_path(path, convert=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"encoded")
        return ConversionResult(
            path,
            in_size=8,
            out_size=7,
            status=Status.WARNING,
            error="位深降低：16→8 位",
            output_path=output,
        )

    monkeypatch.setattr(Converter, "_convert_worker", encode)
    service = OperationService(
        global_config, TaskControl("convert", lambda _: None), lambda _: None
    )
    service.processor = mock_image_processor

    result = service.convert(source, target, ConvertOptions(format="webp"))

    assert result.status == "succeeded" and not result.issues
    assert result.stats == {"converted": 1, "failed": 0}
    assert result.path_changes[0].new_path.read_bytes() == b"encoded"
    converted = result.conversion_results[0]
    assert converted.status == Status.WARNING
    assert converted.error == "位深降低：16→8 位"
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["状态"] == Status.WARNING.value
    assert row["信息"] == converted.error
    assert row["新文件"] == result.path_changes[0].new_path.as_posix()


@pytest.mark.parametrize("preserve_whitelist", [True, False])
def test_convert_report_records_all_files_and_skips_nonimages(
    tmp_path,
    global_config,
    mock_image_processor,
    preserve_whitelist,
    caplog,
    monkeypatch,
):
    source = tmp_path / "input"
    source.mkdir()
    target = tmp_path / "output"
    page = source / "page.webp"
    whitelist = source / "readme.txt"
    ignored = source / "document.docx"
    page.write_bytes(b"webp source")
    whitelist.write_bytes(b"metadata")
    ignored.write_bytes(b"document")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    global_config.extensions.misc_whitelist.add("readme.txt")
    service = OperationService(
        global_config, TaskControl("convert", lambda _: None), lambda _: None
    )
    service.processor = mock_image_processor

    with caplog.at_level("INFO", logger="koma.core.converter"):
        result = service.convert(
            source,
            target,
            ConvertOptions(format="webp", preserve_whitelist=preserve_whitelist),
        )

    assert result.status == "succeeded", result.issues
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        rows_by_name = {Path(row["源文件"]).name: row for row in csv.DictReader(stream)}
    assert set(rows_by_name) == {page.name, whitelist.name, ignored.name}
    assert rows_by_name[page.name]["状态"] == Status.COPIED.value
    assert rows_by_name[ignored.name]["状态"] == Status.SKIPPED.value
    assert rows_by_name[ignored.name]["信息"] == "非图片且不在白名单中"
    if preserve_whitelist:
        assert rows_by_name[whitelist.name]["状态"] == Status.COPIED.value
    else:
        assert rows_by_name[whitelist.name]["状态"] == Status.SKIPPED.value
        assert rows_by_name[whitelist.name]["信息"] == "未勾选保留白名单文件"
    assert page.name in caplog.text and whitelist.name in caplog.text
    assert ignored.name in caplog.text


def test_rename_returns_real_paths_and_external_report(
    tmp_path, global_config, mock_image_processor
):
    root = tmp_path / "input"
    root.mkdir()
    (root / "2.png").write_bytes(b"two")
    (root / "10.png").write_bytes(b"ten")
    service = OperationService(
        global_config, TaskControl("one", lambda _: None), lambda _: None
    )
    service.processor = mock_image_processor
    report = tmp_path / "reports"
    result = service.rename(root, RenameOptions(export_csv=True), report_dir=report)
    assert result.status == "succeeded"
    assert {
        (change.old_path.name, change.new_path.name) for change in result.path_changes
    } == {("2.png", "000.png"), ("10.png", "001.png")}
    assert all(path.parent == report for path in result.report_paths)
    assert not list(root.glob("*.csv"))


def test_cancel_cleanup_retains_committed_count(
    tmp_path, global_config, mock_image_processor, monkeypatch
):
    import koma.core.operations as operations

    root = tmp_path / "input"
    root.mkdir()
    (root / "one.url").write_text("one")
    (root / "two.url").write_text("two")
    workspace = tmp_path / "session"
    workspace.mkdir()
    control = TaskControl("clean", lambda _: None)
    service = OperationService(global_config, control, lambda _: None)
    service.processor = mock_image_processor
    plan = service.analyze_clean(root, CleanOptions(), workspace)
    original = operations.delete_owned_path

    def delete_and_cancel(path, owned):
        original(path, owned)
        control.cancel()

    monkeypatch.setattr(operations, "delete_owned_path", delete_and_cancel)
    with pytest.raises(TaskCancelled):
        service.apply_clean(
            plan,
            ReviewDecision(
                "apply", tuple(candidate.id for candidate in plan.candidates)
            ),
            owned_root=root,
        )
    assert control.results[-1].status == "cancelled"
    assert control.results[-1].stats["removed"] == 1
    assert not (root / "one.url").exists()
    assert (root / "two.url").read_text() == "two"


def test_protected_ancestor_is_reported_without_failed_operation(
    tmp_path, global_config
):
    from koma.core.selection import DuplicateCandidate, DuplicatePlan, path_stamp

    root = tmp_path / "work"
    parent = root / "parent"
    child = parent / "retained"
    child.mkdir(parents=True)
    candidates = tuple(
        DuplicateCandidate(
            value, path, ("group",), path_stamp(path), path.stat().st_mtime_ns, False
        )
        for value, path in (("parent", parent), ("child", child))
    )
    plan = DuplicatePlan(candidates, {"group": ("parent", "child")})
    service = OperationService(
        global_config, TaskControl("dedupe", lambda _: None), lambda _: None
    )
    result = service.apply_duplicates(
        plan, ReviewDecision("apply", ("parent",)), owned_root=root
    )
    assert result.status == "succeeded"
    assert result.stats == {"removed": 0, "blocked": 1}
    assert result.issues and child.is_dir()


@pytest.mark.parametrize(("tool", "pack_format"), [("clean", "zip"), ("rename", "cb7")])
def test_selected_archive_format_preserves_recycle_location_and_contents(
    tmp_path, global_config, mock_image_processor, monkeypatch, tool, pack_format
):
    from pathlib import Path
    from zipfile import ZipFile

    from koma.core.archive import ArchiveHandler

    handler = ArchiveHandler(global_config.extensions)
    if pack_format in {"7z", "cb7"} and not handler.seven_zip:
        pytest.skip("缺少 7-Zip")
    root = tmp_path / "漫画"
    root.mkdir()
    source = root / ("作品.cbz" if pack_format == "zip" else "作品.zip")
    with ZipFile(source, "w") as archive:
        archive.writestr("000.jpg", b"page")
        archive.writestr("ComicInfo.xml", b"metadata")
        if tool == "clean":
            archive.writestr("ad.url", b"ad")
    original = source.read_bytes()
    recycled = []

    def recycle(path):
        assert Path(path) == source
        assert source.read_bytes() == original
        recycled.append(path)
        source.unlink()

    monkeypatch.setattr("koma.core.cleanup.send2trash", recycle)
    service = OperationService(
        global_config, TaskControl(tool, lambda _: None), lambda _: None
    )
    service.processor = mock_image_processor
    if tool == "clean":
        workspace = tmp_path / "analysis"
        workspace.mkdir()
        plan = service.analyze_clean(
            root,
            CleanOptions(include_archives=True, pack_format=pack_format),
            workspace,
        )
        result = service.apply_clean(
            plan, ReviewDecision("apply", tuple(item.id for item in plan.candidates))
        )
    else:
        result = service.rename(
            root, RenameOptions(include_archives=True, pack_format=pack_format)
        )
    target = source.with_suffix(f".{pack_format}")
    assert result.status == "succeeded", result.issues
    assert [(item.old_path, item.new_path) for item in result.path_changes] == [
        (source, target)
    ]
    assert recycled == [str(source)]
    assert not source.exists()
    assert set(root.iterdir()) == {target}
    extracted = handler.extract(target, tmp_path / "extracted")
    assert (extracted.root / "000.jpg").read_bytes() == b"page"
    assert (extracted.root / "ComicInfo.xml").read_bytes() == b"metadata"
    assert not (extracted.root / "ad.url").exists()


@pytest.mark.parametrize("failure", ["collision", "publish"])
def test_archive_format_change_keeps_original_on_failure(
    tmp_path, monkeypatch, failure
):
    from pathlib import Path
    from zipfile import ZipFile

    import koma.core.cleanup as cleanup
    from koma.core.file_safety import move_no_replace
    from koma.core.selection import path_stamp

    source = tmp_path / "作品.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("page.jpg", b"original")
    original = source.read_bytes()
    content = tmp_path / "content"
    content.mkdir()
    (content / "page.jpg").write_bytes(b"new")
    target = source.with_suffix(".cbz")
    if failure == "collision":
        target.write_bytes(b"neighbor")

    def publish(staged, destination):
        if staged.parent.name.startswith(".koma-clean-stage-"):
            raise OSError("发布失败")
        move_no_replace(staged, destination)

    monkeypatch.setattr(cleanup, "move_no_replace", publish)
    monkeypatch.setattr(cleanup, "send2trash", lambda path: Path(path).unlink())
    with pytest.raises(OSError):
        cleanup.replace_cleaned_archive_in_place(
            content,
            source,
            tmp_path,
            expected_stamp=path_stamp(source),
            pack_format="cbz",
        )
    assert source.read_bytes() == original
    if failure == "collision":
        assert target.read_bytes() == b"neighbor"
    else:
        assert not target.exists()
    assert not list(tmp_path.glob(".koma-*"))


@pytest.mark.parametrize("failure", [None, "pack", "cancel", "report"])
def test_convert_archive_reports_members_and_real_publication(
    tmp_path, global_config, mock_image_processor, monkeypatch, failure
):
    import zipfile
    from pathlib import Path

    from koma.core.archive import ArchiveHandler

    source = tmp_path / "input"
    source.mkdir()
    original = source / "book.cbz"
    with zipfile.ZipFile(original, "w") as archive:
        archive.writestr("chapter/2.jpg", b"original page")
        archive.writestr("chapter/10.webp", b"copied page")
        archive.writestr("ComicInfo.xml", b"metadata")
        archive.writestr("ignored.bin", b"not carried")
        archive.writestr("empty/", b"")
    before = original.read_bytes()
    target = tmp_path / "output"
    control = TaskControl("convert", lambda _: None)
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    monkeypatch.setattr(ArchiveHandler, "_find_7z", lambda self: None)

    def encode(args, **kwargs):
        Path(args[-1]).write_bytes(b"small")

    monkeypatch.setattr("koma.core.converter.subprocess.run", encode)
    if failure == "pack":
        monkeypatch.setattr(ArchiveHandler, "pack", lambda *args, **kwargs: False)
    elif failure == "cancel":

        def cancel(*args, **kwargs):
            control.cancel()
            raise TaskCancelled()

        monkeypatch.setattr(ArchiveHandler, "pack", cancel)
    reports = tmp_path / "reports"
    if failure == "report":
        reports.write_bytes(b"not a directory")
    service = OperationService(global_config, control, lambda _: None)
    service.processor = mock_image_processor
    options = ConvertOptions(include_archives=True, pack_format="zip")
    if failure == "cancel":
        with pytest.raises(TaskCancelled):
            service.convert(source, target, options, report_dir=reports)
        result = control.results[-1]
    else:
        result = service.convert(source, target, options, report_dir=reports)

    assert original.read_bytes() == before
    assert len(result.conversion_results) == 4
    assert [row.file for row in result.conversion_results] == [
        original.as_posix() + "!/" + member
        for member in (
            "ComicInfo.xml",
            "chapter/2.jpg",
            "chapter/10.webp",
            "ignored.bin",
        )
    ]
    assert [row.in_size for row in result.conversion_results] == [8, 13, 11, 11]
    assert result.stats["converted" if failure != "cancel" else "completed"] == (
        0 if failure in {"pack", "cancel"} else 3
    )
    if failure in {"pack", "cancel"}:
        assert result.status == ("failed" if failure == "pack" else "cancelled")
        assert not result.path_changes
        assert not (target / "book.zip").exists()
        assert all(
            row.output_path is None
            and (
                row.out_size == 11
                if row.status == Status.SKIPPED
                else row.out_size == 0
            )
            for row in result.conversion_results
        )
        assert {row.status for row in result.conversion_results} == {
            Status.FAILED if failure == "pack" else Status.CANCELLED,
            Status.SKIPPED,
        }
    else:
        assert result.status == ("partial" if failure == "report" else "succeeded")
        assert len(result.path_changes) == 1
        assert result.path_changes[0].old_path == original
        assert result.path_changes[0].new_path == target / "book.zip"
        assert result.path_changes[0].new_path.is_file()
        assert [row.out_size for row in result.conversion_results] == [8, 5, 11, 11]
        assert [row.status for row in result.conversion_results] == [
            Status.COPIED,
            Status.SUCCEEDED,
            Status.COPIED,
            Status.SKIPPED,
        ]
        assert result.conversion_results[-1].error == "非图片且不在白名单中"
        if failure is None:
            with result.report_paths[0].open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                rows = list(csv.DictReader(stream))
            assert [row["源文件"] for row in rows] == [
                row.file for row in result.conversion_results
            ]
            assert all(
                row["新文件"].startswith((target / "book.zip").as_posix() + "!/")
                for row in rows[:-1]
            )
            assert rows[-1]["新文件"] == ""
            assert rows[-1]["信息"] == "非图片且不在白名单中"
        else:
            assert result.issues and not result.report_paths


@pytest.mark.parametrize("failure", ["empty_pack", "missing_7zip", "bad_archive"])
def test_convert_container_failure_without_members_is_not_success(
    tmp_path, global_config, mock_image_processor, monkeypatch, failure
):
    import zipfile

    from koma.core.archive import ArchiveHandler

    source = tmp_path / "input"
    source.mkdir()
    archive = source / "book.zip"
    if failure == "bad_archive":
        archive.write_bytes(b"corrupt archive")
    else:
        with zipfile.ZipFile(archive, "w"):
            pass
    before = archive.read_bytes()
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    monkeypatch.setattr(ArchiveHandler, "_find_7z", lambda self: None)
    if failure == "empty_pack":
        monkeypatch.setattr(ArchiveHandler, "pack", lambda *args, **kwargs: False)
    control = TaskControl("convert", lambda _: None)
    service = OperationService(global_config, control, lambda _: None)
    service.processor = mock_image_processor
    target = tmp_path / "output"
    result = service.convert(
        source,
        target,
        ConvertOptions(
            include_archives=True,
            pack_format="7z" if failure == "missing_7zip" else "zip",
        ),
        report_dir=tmp_path / "reports",
    )

    assert result.status == "failed"
    assert result.issues and result.issues[0].path == archive.as_posix()
    assert result.conversion_results == ()
    assert result.path_changes == ()
    assert result.stats == {"converted": 0, "failed": 0}
    assert result.report_paths == ()
    assert archive.read_bytes() == before
    assert not list(target.glob("book.*"))
