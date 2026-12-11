import csv

import pytest

from koma.core.command_generator import CommandGenerator
from koma.core.converter import Converter
from koma.core.operation_models import (
    BindOptions,
    CleanOptions,
    ConvertOptions,
    RenameOptions,
    validate_options,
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
    assert "max_workers" not in options.__dataclass_fields__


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


def test_service_snapshots_config(global_config, mock_image_processor):
    service = OperationService(
        global_config, TaskControl("one", lambda _: None), lambda _: None
    )
    global_config.extensions.convert.clear()
    assert ".png" in service.config.extensions.convert


@pytest.mark.parametrize(
    "options",
    [
        RenameOptions(start_index=True),
        ConvertOptions(quality=0),
        ConvertOptions(webp_compression_level=-1),
        ConvertOptions(webp_compression_level=7),
        ConvertOptions(webp_compression_level=True),
        ConvertOptions(webp_preset="invalid"),
        CleanOptions(cleanup_policy="unknown"),
        CleanOptions(pack_format="rar"),
        RenameOptions(pack_format="rar"),
        CleanOptions(pack_format="preserve"),
        RenameOptions(pack_format="preserve"),
        BindOptions(items=["../outside"]),
    ],
)
def test_invalid_options_are_rejected(options):
    with pytest.raises(ValueError):
        validate_options(options)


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


@pytest.mark.parametrize("tool", ["clean", "rename"])
@pytest.mark.parametrize("pack_format", ["zip", "cbz", "7z", "cb7"])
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
