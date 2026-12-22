import csv
import errno
import hashlib
import io
import os
import re
import shutil
import stat
import sys
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from PIL import Image

from koma.core import file_safety
from koma.core.archive import ArchiveHandler
from koma.core.command_generator import CommandGenerator
from koma.core.converter import Converter
from koma.core.deduplicator import DuplicateItem
from koma.core.results import ConversionResult, Status
from koma.core.task import TaskControl
from koma.core.workflow import runner as runner_module
from koma.core.workflow.model import new_definition, new_node
from koma.core.workflow.runner import WorkflowRunner


def _write(root, name, content=b"page"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _snapshot(root):
    """读取源目录结构、内容和时间，不把读取产生的 atime 算成修改。"""
    result = {}
    for path in [root, *root.rglob("*")]:
        relative = path.relative_to(root).as_posix()
        stamp = path.stat()
        result[relative] = (
            path.is_dir(),
            stamp.st_mtime_ns,
            None if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    return result


def _zip(root, name, members):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for member, content in members.items():
            archive.writestr(member, content)
    return path


def _unicode_zip_member(name, unicode_name):
    info = zipfile.ZipInfo(name)
    payload = (
        b"\x01"
        + zlib.crc32(name.encode("ascii")).to_bytes(4, "little")
        + unicode_name.encode("utf-8")
    )
    info.extra = b"\x75\x70" + len(payload).to_bytes(2, "little") + payload
    return info


def _zip_members(path):
    with zipfile.ZipFile(path) as archive:
        return {
            member.filename: archive.read(member)
            for member in archive.infolist()
            if not member.is_dir()
        }


def _definition(case, *kinds):
    definition = new_definition("中文 无损工作流", case.config)
    definition.nodes[0].params["path"] = str(case.source)
    definition.nodes[-1].params["output_dir"] = str(
        case.output / f"(工作流-{definition.name}) {case.source.name}"
    )
    for index, kind in enumerate(kinds, 1):
        node = new_node(kind, case.config)
        if kind == "scan_clean":
            node.params["enable_ad_scan"] = False
        elif kind == "convert":
            node.params.update(format="webp")
        definition.nodes.insert(index, node)
    return definition


def _run(case, definition, on_event=None):
    events = []

    def emit(event):
        events.append(event)
        if on_event is not None:
            on_event(event, control)

    control = TaskControl("workflow-test", emit)
    return case.runner.run(definition, control=control, emit=emit), events


def _assert_no_publication(case, result, before):
    assert result.status in {"failed", "partial", "cancelled"}
    assert result.output_path is None
    if result.report_path.parent.is_dir():
        assert all(
            path.name in {".work", result.report_path.name}
            for path in result.report_path.parent.iterdir()
        )
    assert _snapshot(case.source) == before


def _assert_recovery(result):
    assert result.recovery_path is not None
    assert result.recovery_path.is_dir()
    assert result.recovery_path == result.report_path.parent / ".work"
    assert result.report_path.parent.name == f".koma-workflow-{result.run_id}"


@pytest.fixture
def workflow_case(tmp_path, global_config, mock_image_processor, monkeypatch):
    """仅替换编码算法，保留扫描、改名、清理、携带和发布的真实文件操作。"""
    source = tmp_path / "输入 空格"
    source.mkdir()
    global_config.config_dir = tmp_path / "config"
    global_config.converter.max_workers = 1
    monkeypatch.setattr(
        "koma.core.operations.ImageProcessor", lambda _config: mock_image_processor
    )
    monkeypatch.setattr(ArchiveHandler, "_find_7z", lambda _self: None)
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda _self: sys.executable)

    def encode(
        converter, source_path, *, target_file=None, control=None, log_result=True
    ):
        if control is not None:
            control.checkpoint()
        target = target_file or converter._target_path(source_path, convert=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        content = b"encoded:" + source_path.read_bytes()
        target.write_bytes(content)
        return ConversionResult(
            file=source_path,
            in_size=source_path.stat().st_size,
            out_size=len(content),
            status=Status.SUCCEEDED,
            output_path=target.absolute(),
        )

    monkeypatch.setattr(Converter, "_convert_worker", encode)
    monkeypatch.setattr(Converter, "_image_worker", encode)
    return SimpleNamespace(
        config=global_config,
        source=source,
        output=tmp_path / "结果 父目录",
        runner=WorkflowRunner(global_config),
        encode=encode,
    )


def test_clean_rename_convert_preserves_sources_metadata_and_report_boundaries(
    workflow_case,
):
    case = workflow_case
    _write(case.source, "第01话/2.png", b"second page")
    _write(case.source, "第01话/10.png", b"tenth page")
    _write(case.source, "第01话/ComicInfo.xml", b"<ComicInfo />")
    _write(case.source, "第01话/readme.txt", b"retained metadata")
    _write(case.source, "第01话/junk.url", b"unwanted shortcut")
    before = _snapshot(case.source)
    definition = _definition(case, "scan_clean", "rename", "convert")

    result, events = _run(case, definition)

    assert result.status == "succeeded", result.issues
    assert result.output_path is not None
    chapter = result.output_path / "第01话"
    assert (chapter / "000.webp").read_bytes() == b"encoded:second page"
    assert (chapter / "001.webp").read_bytes() == b"encoded:tenth page"
    assert (chapter / "ComicInfo.xml").read_bytes() == b"<ComicInfo />"
    assert (chapter / "readme.txt").read_bytes() == b"retained metadata"
    assert not (chapter / "junk.url").exists()
    assert not list(result.output_path.rglob("*.png"))
    assert list(result.output_path.rglob("*.csv")) == [result.report_path]
    assert _snapshot(case.source) == before
    assert not any(event.kind == "review" for event in events)
    run_dir = result.report_path.parent
    assert re.fullmatch(
        r"workflow_report_\d+_[0-9a-f]{8}\.csv", result.report_path.name
    )
    assert list(run_dir.rglob("*.csv")) == [result.report_path]
    assert not list(run_dir.rglob("*.json"))
    assert not (run_dir / ".work").exists()
    assert result.output_path == run_dir
    assert not list(run_dir.glob(".koma-workflow-*"))
    assert not list(run_dir.parent.glob(".koma-workflow-*"))


@pytest.mark.parametrize("with_mac_content", [False, True])
def test_conversion_without_cleanup_keeps_only_consumer_files(
    workflow_case, with_mac_content
):
    case = workflow_case
    _write(case.source, "pages/1.png", b"image")
    retained = {
        "ComicInfo.xml": b"xml",
        "readme.txt": b"readme",
    }
    if with_mac_content:
        retained["__MACOSX/readme.txt"] = b"retained metadata"
        _write(case.source, "__MACOSX/1.png", b"ordinary image")
    omitted = {
        "junk.url": b"unsupported shortcut",
        "Thumbs.db": b"system junk",
        "__MACOSX/._page": b"resource fork",
        "book.pdf": b"document",
        "nested/book.zip": b"opaque archive",
    }
    for name, content in {**retained, **omitted}.items():
        _write(case.source, name, content)
    before = _snapshot(case.source)

    result, _ = _run(case, _definition(case, "convert"))

    assert result.status == "succeeded"
    assert (result.output_path / "pages/1.webp").read_bytes() == b"encoded:image"
    for name, content in retained.items():
        assert (result.output_path / name).read_bytes() == content
    for name in omitted:
        assert not (result.output_path / name).exists()
    assert (result.output_path / "__MACOSX").exists() is with_mac_content
    if with_mac_content:
        assert (result.output_path / "__MACOSX/1.webp").read_bytes() == (
            b"encoded:ordinary image"
        )
        assert not (result.output_path / "__MACOSX/1.png").exists()
    assert not (result.output_path / "__MACOSX/._page").exists()
    assert not (result.output_path / "pages/1.png").exists()
    assert _snapshot(case.source) == before


def test_current_global_config_is_copied_at_run_start(workflow_case):
    case = workflow_case
    _write(case.source, "1.png", b"image")
    _write(case.source, "retain.url", b"current whitelist")
    definition = _definition(case, "scan_clean", "convert")
    case.config.extensions.misc_whitelist.add("retain.url")
    original_dir = case.config.config_dir

    def mutate_after_snapshot(event, _control):
        if event.kind == "state":
            case.config.extensions.misc_whitelist.clear()
            case.config.extensions.convert.clear()
            case.config.config_dir = original_dir.parent / "changed-config"

    result, _ = _run(case, definition, mutate_after_snapshot)

    assert result.status == "succeeded", result.issues
    assert (result.output_path / "1.webp").read_bytes() == b"encoded:image"
    assert (result.output_path / "retain.url").read_bytes() == b"current whitelist"
    assert not case.config.config_dir.exists()
    assert not original_dir.exists()
    assert result.report_path.is_file()
    assert not list(result.report_path.parent.rglob("*.json"))


@pytest.mark.parametrize("relation", ["same", "inside_input"])
def test_validate_rejects_output_parent_inside_input_without_writes(
    workflow_case, relation
):
    case = workflow_case
    _write(case.source, "1.png")
    definition = _definition(case)
    target = {
        "same": case.source,
        "inside_input": case.source / "new results",
    }[relation]
    definition.nodes[-1].params["output_dir"] = str(target)
    before = _snapshot(case.source)

    issues = case.runner.validate(definition)

    assert issues
    assert any(
        issue.node_id in {definition.nodes[0].id, definition.nodes[-1].id}
        for issue in issues
    )
    assert _snapshot(case.source) == before
    assert not case.config.config_dir.exists()
    assert not list(case.source.parent.rglob("(工作流-*)*"))


def test_validate_rejects_config_history_inside_source(workflow_case):
    case = workflow_case
    _write(case.source, "1.png")
    case.config.config_dir = case.source / "private-config"
    runner = WorkflowRunner(case.config)
    before = _snapshot(case.source)

    assert runner.validate(_definition(case))
    assert _snapshot(case.source) == before


@pytest.mark.parametrize(
    ("kind", "params", "field"),
    [
        ("rename", {"prefix": "../escape"}, "prefix"),
        ("convert", {"custom_ext": "../escape"}, "custom_ext"),
    ],
)
def test_validate_reports_parameter_node_and_field(workflow_case, kind, params, field):
    case = workflow_case
    _write(case.source, "1.png")
    definition = _definition(case, kind)
    definition.nodes[1].params.update(params)

    issues = case.runner.validate(definition)

    assert any(
        issue.node_id == definition.nodes[1].id and field in issue.field
        for issue in issues
    )
    assert not case.output.exists()
    assert not case.config.config_dir.exists()


@pytest.mark.parametrize(
    "custom_params",
    [
        "-i outside.png",
        "-vf movie=outside.png",
        "-c:v libx264",
        "-q:v nan",
        "-threads 1.5",
        "-preset ../outside",
        "-svtav1-params stat-file=/outside",
        "-aom-params tune=ssim:stats=/outside",
        "-c:v libwebp extra-output.webp",
        "-preset -lossless",
        "-compression_level 7",
    ],
)
def test_validate_rejects_unsafe_workflow_encoder_arguments(
    workflow_case, custom_params
):
    case = workflow_case
    _write(case.source, "1.png")
    definition = _definition(case, "convert")
    definition.nodes[1].params["custom_params"] = custom_params

    issues = case.runner.validate(definition)

    assert any(
        issue.node_id == definition.nodes[1].id and "custom_params" in issue.field
        for issue in issues
    )
    assert not case.output.exists()


def test_validate_only_requires_ffmpeg_for_conversion(workflow_case, monkeypatch):
    case = workflow_case
    _write(case.source, "1.png")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda _self: None)

    assert case.runner.validate(_definition(case, "rename")) == []
    definition = _definition(case, "convert")
    issues = case.runner.validate(definition)
    assert any(issue.node_id == definition.nodes[1].id for issue in issues)
    assert not case.output.exists()


def test_source_symlink_is_not_followed_or_silently_skipped(workflow_case, tmp_path):
    case = workflow_case
    external = _write(tmp_path, "outside/page.png", b"outside")
    _write(case.source, "ordinary.png")
    try:
        (case.source / "linked.png").symlink_to(external)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"当前账户不能创建符号链接: {error}")
    before = _snapshot(case.source)

    result, _ = _run(case, _definition(case))

    _assert_no_publication(case, result, before)
    assert external.read_bytes() == b"outside"


@pytest.mark.parametrize("failure", ["changed_source", "disk_full", "unreadable"])
def test_copy_failure_never_publishes_partial_dataset(
    workflow_case, monkeypatch, failure
):
    case = workflow_case
    page = _write(case.source, "page.png", b"original source")
    _write(case.source, "second.png", b"second source")
    original_open = Path.open
    changed = False

    def open_file(path, mode="r", *args, **kwargs):
        nonlocal changed
        if mode == "rb" and path.is_relative_to(case.source):
            if failure == "disk_full":
                raise OSError(errno.ENOSPC, "injected disk full")
            if failure == "unreadable":
                raise PermissionError(errno.EACCES, "injected unreadable source")
        result = original_open(path, mode, *args, **kwargs)
        if (
            mode == "rb"
            and path == page
            and failure == "changed_source"
            and not changed
        ):
            page.write_bytes(b"external concurrent replacement, different length")
            changed = True
        return result

    before = _snapshot(case.source)
    monkeypatch.setattr(Path, "open", open_file)

    result, _ = _run(case, _definition(case))
    monkeypatch.setattr(Path, "open", original_open)

    assert result.status in {"failed", "partial"}
    assert result.output_path is None
    assert result.issues
    assert all(
        path.name in {".work", result.report_path.name}
        for path in result.report_path.parent.iterdir()
    )
    if failure == "changed_source":
        assert changed
        assert page.read_bytes() == b"external concurrent replacement, different length"
        assert (case.source / "second.png").read_bytes() == b"second source"
    else:
        assert _snapshot(case.source) == before
    _assert_recovery(result)
    assert result.report_path.parent.parent.parent == case.output
    assert not list(case.output.glob(".koma-workflow-*"))


@pytest.mark.parametrize("upscale", [False, True])
def test_disk_space_preflight_stops_before_source_copy(
    workflow_case, workflow_upscale_backend, monkeypatch, upscale
):
    from koma.core.workflow.input import InputLoader

    case = workflow_case
    _write(case.source, "page.png")
    before = _snapshot(case.source)
    monkeypatch.setattr(InputLoader, "estimate_space", lambda _loader, _nodes: 1024**3)
    monkeypatch.setattr(
        runner_module.shutil,
        "disk_usage",
        lambda _path: shutil._ntuple_diskusage(2 * 1024**3, 1024**3, 128 * 1024**2),
    )
    original_open = Path.open
    opened = []

    def open_file(path, mode="r", *args, **kwargs):
        if mode == "rb":
            opened.append(path)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_file)

    result, _ = _run(case, _definition(case, *(["upscale"] if upscale else [])))
    source_reads = [path for path in opened if path.is_relative_to(case.source)]

    _assert_no_publication(case, result, before)
    assert source_reads == []


@pytest.mark.parametrize("failure", ["second_page", "encoding_enospc"])
def test_conversion_failure_stops_later_nodes(workflow_case, monkeypatch, failure):
    case = workflow_case
    _write(case.source, "1.png", b"first")
    _write(case.source, "2.png", b"second")
    before = _snapshot(case.source)
    definition = _definition(case, "convert", "rename")
    definition.nodes[2].params["prefix"] = "SHOULD_NOT_RUN_"

    def encode(converter, path, *, control=None):
        if path.name == "2.png" and failure in {"second_page", "encoding_enospc"}:
            return ConversionResult(
                file=path,
                status=Status.FAILED,
                error=(
                    "injected second page failure"
                    if failure == "second_page"
                    else "[Errno 28] No space left on device"
                ),
            )
        return case.encode(converter, path, control=control)

    monkeypatch.setattr(Converter, "_convert_worker", encode)

    result, _ = _run(case, definition)

    _assert_no_publication(case, result, before)
    assert result.node_results[definition.nodes[1].id].status == "partial"
    assert result.issues
    _assert_recovery(result)
    assert definition.nodes[2].id not in result.node_results
    assert not list(result.recovery_path.rglob("SHOULD_NOT_RUN_*"))
    assert list(result.recovery_path.rglob("1.webp"))


def test_conversion_target_collision_fails_before_encoding(workflow_case, monkeypatch):
    case = workflow_case
    _write(case.source, "page.png", b"to convert")
    _write(case.source, "page.webp", b"existing retained image")
    before = _snapshot(case.source)
    called = []

    def encode(*args, **kwargs):
        called.append(True)
        return case.encode(*args, **kwargs)

    monkeypatch.setattr(Converter, "_convert_worker", encode)

    result, _ = _run(case, _definition(case, "convert"))

    _assert_no_publication(case, result, before)
    assert not called


def test_scan_clean_automatically_removes_all_candidates_without_review(workflow_case):
    case = workflow_case
    _write(case.source, "page.png", b"image")
    _write(case.source, "junk.url", b"unsupported shortcut")
    _write(case.source, "Thumbs.db", b"system junk")
    _write(case.source, "ComicInfo.xml", b"metadata")
    before = _snapshot(case.source)

    result, events = _run(case, _definition(case, "scan_clean"))

    assert result.status == "succeeded", result.issues
    assert not any(event.kind == "review" for event in events)
    assert (result.output_path / "page.png").read_bytes() == b"image"
    assert (result.output_path / "ComicInfo.xml").read_bytes() == b"metadata"
    assert not (result.output_path / "junk.url").exists()
    assert not (result.output_path / "Thumbs.db").exists()
    assert _snapshot(case.source) == before


def test_cancel_after_analysis_before_automatic_cleanup_preserves_external_file(
    workflow_case,
):
    case = workflow_case
    _write(case.source, "page.png")
    _write(case.source, "junk.url")
    before = _snapshot(case.source)

    definition = _definition(case, "scan_clean")
    destination = Path(definition.nodes[-1].params["output_dir"])
    external = destination / "keep.txt"

    def cancel_after_analysis(event, control):
        if event.kind == "progress" and event.message == "候选分析完成":
            external.write_bytes(b"external")
            control.cancel()

    result, events = _run(case, definition, cancel_after_analysis)

    assert not any(event.kind == "review" for event in events)
    assert result.status == "cancelled"
    _assert_no_publication(case, result, before)
    assert result.recovery_path is None
    assert list(destination.iterdir()) == [external]
    assert external.read_bytes() == b"external"


@pytest.mark.parametrize("pack_format", ["zip", "cbz"])
def test_archive_input_expands_once_and_cleanup_outputs_directories(
    workflow_case, monkeypatch, pack_format
):
    case = workflow_case
    members = {
        "pages/1.png": b"page one",
        "pages/2.png": b"page two",
        "pages/delete.url": b"junk",
        "Thumbs.db": b"system junk",
        "ComicInfo.xml": b"metadata",
    }
    _zip(case.source, f"第01话/book.{pack_format}", members)
    _zip(case.source, "第02话/book.zip", {"pages/1.png": b"different page"})
    before = _snapshot(case.source)
    definition = _definition(case, "scan_clean", "rename")
    definition.nodes[0].params["include_archives"] = True

    def forbid_pack(*args, **kwargs):
        pytest.fail("目录输出不应在功能节点重建归档")

    monkeypatch.setattr(ArchiveHandler, "pack", forbid_pack)
    result, events = _run(case, definition)
    assert result.status == "succeeded", result.issues
    assert (
        result.output_path / f"第01话/book ({pack_format})/pages/000.png"
    ).read_bytes() == b"page one"
    assert (
        result.output_path / f"第01话/book ({pack_format})/pages/001.png"
    ).read_bytes() == b"page two"
    assert (
        result.output_path / f"第01话/book ({pack_format})/ComicInfo.xml"
    ).read_bytes() == b"metadata"
    assert (
        result.output_path / "第02话/book (zip)/000.png"
    ).read_bytes() == b"different page"
    assert not any(path.is_file() for path in result.output_path.rglob("*.zip"))
    assert not list(result.output_path.rglob("*.url"))
    assert not any(event.kind == "review" for event in events)
    assert _snapshot(case.source) == before


@pytest.mark.parametrize("failure", ["pack_false", "missing_member", "wrong_content"])
def test_output_pack_failure_keeps_expanded_processed_input(
    workflow_case, monkeypatch, failure
):
    case = workflow_case
    archive = _zip(
        case.source, "book.zip", {"pages/1.png": b"image", "junk.url": b"junk"}
    )
    before = _snapshot(case.source)
    definition = _definition(case, "scan_clean", "rename")
    definition.nodes[0].params["include_archives"] = True
    definition.nodes[-1].params["archive_mode"] = "pack"

    def fail_pack(_handler, _source, target, **_kwargs):
        if failure == "pack_false":
            return False
        with zipfile.ZipFile(target, "w") as output:
            output.writestr(
                "000.png" if failure == "wrong_content" else "missing.png", b"corrupted"
            )
        return True

    monkeypatch.setattr(ArchiveHandler, "pack", fail_pack)
    result, _ = _run(case, definition)
    _assert_no_publication(case, result, before)
    _assert_recovery(result)
    assert definition.nodes[2].id in result.node_results
    assert _zip_members(archive)["junk.url"] == b"junk"
    assert any(
        path.read_bytes() == b"image" for path in result.recovery_path.rglob("000.png")
    )


@pytest.mark.parametrize("include_archives", [False, True])
@pytest.mark.parametrize("preserve_whitelist", [False, True])
def test_input_flags_control_conversion_without_recursive_expansion(
    workflow_case, include_archives, preserve_whitelist
):
    case = workflow_case
    nested = _zip(case.source, "inner.zip", {"2.png": b"inner page"}).read_bytes()
    (case.source / "inner.zip").unlink()
    members = {
        "pages/1.png": b"outer page",
        "pages/inner.zip": nested,
        "ComicInfo.xml": b"xml",
        "Thumbs.db": b"system junk",
        "__MACOSX/._page.png": b"resource fork",
    }
    archive = _zip(case.source, "book.zip", members)
    original_archive = archive.read_bytes()
    _write(case.source, "existing/readme.txt", b"existing folder")
    before = _snapshot(case.source)
    definition = _definition(case, "convert")
    definition.nodes[0].params.update(
        include_archives=include_archives, preserve_whitelist=preserve_whitelist
    )

    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    assert (result.output_path / "existing/readme.txt").exists() is preserve_whitelist
    if include_archives:
        assert (
            result.output_path / "book (zip)/pages/1.webp"
        ).read_bytes() == b"encoded:outer page"
        assert (
            result.output_path / "book (zip)/__MACOSX/._page.webp"
        ).read_bytes() == b"encoded:resource fork"
        assert (
            result.output_path / "book (zip)/ComicInfo.xml"
        ).exists() is preserve_whitelist
        assert not list(result.output_path.rglob("2.webp"))
    else:
        assert not (result.output_path / "book (zip)").exists()
        assert not list(result.output_path.rglob("*.webp"))
    assert not any(path.is_file() for path in result.output_path.rglob("*.zip"))
    assert archive.read_bytes() == original_archive
    assert _snapshot(case.source) == before


def test_keep_newest_uses_original_directory_time_after_rename_and_conversion(
    workflow_case,
):
    case = workflow_case
    for name, stamp in [
        ("a", 1_600_000_000),
        ("b", 1_700_000_000),
        ("c", 1_650_000_000),
    ]:
        directory = case.source / name / "同名作品"
        _write(directory, "2.png", name.encode())
        _write(directory, "10.png", b"second page")
        os.utime(directory, ns=(stamp * 10**9, stamp * 10**9))
    before = _snapshot(case.source)
    definition = _definition(case, "rename", "convert", "dedupe")

    result, events = _run(case, definition)

    assert result.status == "succeeded"
    assert (result.output_path / "b/同名作品/000.webp").read_bytes() == b"encoded:b"
    assert not (result.output_path / "a/同名作品").exists()
    assert not (result.output_path / "c/同名作品").exists()
    assert not any(event.kind == "review" for event in events)
    assert _snapshot(case.source) == before


def test_keep_newest_tie_uses_stable_relative_path(workflow_case):
    case = workflow_case
    stamp = 1_700_000_000_000_000_000
    for name in ["z", "a", "m"]:
        directory = case.source / name / "同名作品"
        _write(directory, "1.png", name.encode())
        os.utime(directory, ns=(stamp, stamp))
    before = _snapshot(case.source)
    definition = _definition(case, "dedupe")

    result, _ = _run(case, definition)

    assert result.status == "succeeded"
    assert (result.output_path / "a/同名作品/1.png").read_bytes() == b"a"
    assert not (result.output_path / "m/同名作品").exists()
    assert not (result.output_path / "z/同名作品").exists()
    assert _snapshot(case.source) == before


def test_automatic_dedupe_uses_source_mtime_without_review(workflow_case):
    case = workflow_case
    first = _write(case.source, "a/同名作品/1.png", b"first")
    second = _write(case.source, "b/同名作品/1.png", b"second")
    os.utime(first.parent, ns=(100, 100))
    os.utime(second.parent, ns=(200, 200))
    before = _snapshot(case.source)

    result, events = _run(case, _definition(case, "dedupe"))

    assert result.status == "succeeded"
    assert not any(event.kind == "review" for event in events)
    assert (result.output_path / "b/同名作品/1.png").read_bytes() == b"second"
    assert not (result.output_path / "a/同名作品").exists()
    assert _snapshot(case.source) == before


def test_bind_default_inputs_cover_nested_pages_and_copy_whitelist(workflow_case):
    case = workflow_case
    _write(case.source, "第02话/10.png", b"page ten")
    _write(case.source, "第02话/2.png", b"page two")
    _zip(case.source, "第03话.zip", {"pages/1.png": b"archive page"})
    _write(case.source, "ComicInfo.xml", b"preserved metadata")
    before = _snapshot(case.source)

    definition = _definition(case, "bind")
    definition.nodes[0].params["include_archives"] = True
    result, _ = _run(case, definition)

    assert result.status == "succeeded"
    assert {path.name for path in result.output_path.iterdir()} == {
        "000.png",
        "001.png",
        "002.png",
        "ComicInfo.xml",
        result.report_path.name,
    }
    assert (result.output_path / "000.png").read_bytes() == b"page two"
    assert (result.output_path / "001.png").read_bytes() == b"page ten"
    assert (result.output_path / "002.png").read_bytes() == b"archive page"
    assert (result.output_path / "ComicInfo.xml").read_bytes() == b"preserved metadata"
    assert _snapshot(case.source) == before


def test_bind_without_images_preserves_whitelist_metadata(workflow_case):
    case = workflow_case
    _write(case.source, "ComicInfo.xml", b"metadata only")
    before = _snapshot(case.source)

    result, _ = _run(case, _definition(case, "bind"))

    assert result.status == "succeeded"
    assert (result.output_path / "ComicInfo.xml").read_bytes() == b"metadata only"
    assert _snapshot(case.source) == before


def test_queued_cancel_never_copies_or_creates_result(workflow_case, monkeypatch):
    case = workflow_case
    _write(case.source, "1.png")
    before = _snapshot(case.source)
    control = TaskControl("already-cancelled", lambda _event: None)
    control.cancel()
    copied = []
    original_copy = runner_module.shutil.copy2

    def copy(source, destination, *args, **kwargs):
        copied.append(Path(source))
        return original_copy(source, destination, *args, **kwargs)

    monkeypatch.setattr(runner_module.shutil, "copy2", copy)

    result = case.runner.run(_definition(case), control=control, emit=lambda _e: None)

    assert result.status == "cancelled"
    _assert_no_publication(case, result, before)
    assert not any(path.is_relative_to(case.source) for path in copied)


def test_cancellation_after_report_staging_before_commit_has_no_result(
    workflow_case, monkeypatch
):
    case = workflow_case
    _write(case.source, "1.png")
    before = _snapshot(case.source)
    control = TaskControl("cancel-before-commit", lambda _event: None)
    write_report = runner_module.write_report
    cancelled = []

    def write_then_cancel(path, rows):
        result = write_report(path, rows)
        if Path(path).name.startswith(".workflow-report-"):
            cancelled.append(Path(path))
            control.cancel()
        return result

    monkeypatch.setattr(runner_module, "write_report", write_then_cancel)
    definition = _definition(case)
    destination = Path(definition.nodes[-1].params["output_dir"])
    result = case.runner.run(definition, control=control, emit=lambda _e: None)

    assert len(cancelled) == 1
    assert cancelled[0].parent == destination / f".koma-workflow-{result.run_id}"
    assert result.status == "cancelled"
    _assert_no_publication(case, result, before)
    assert result.recovery_path is None
    assert not result.report_path.exists()
    assert not destination.exists()
    assert not list(case.output.glob(".koma-workflow-*"))


def test_late_cancel_after_real_publication_keeps_success(workflow_case, monkeypatch):
    case = workflow_case
    _write(case.source, "1.png", b"committed")
    before = _snapshot(case.source)
    publish = runner_module.publish_staged_contents
    control = TaskControl("cancel-after-commit", lambda _event: None)
    committed = []

    def publish_then_cancel(source, target, *, check_owned):
        publish(source, target, check_owned=check_owned)
        assert (target / "1.png").read_bytes() == b"committed"
        committed.append(target)
        control.cancel()

    monkeypatch.setattr(runner_module, "publish_staged_contents", publish_then_cancel)

    result = case.runner.run(_definition(case), control=control, emit=lambda _e: None)

    assert committed == [result.output_path]
    assert result.status == "succeeded"
    assert (result.output_path / "1.png").read_bytes() == b"committed"
    assert result.report_path.is_file()
    assert _snapshot(case.source) == before


def test_preexisting_empty_result_is_not_replaced_or_merged(workflow_case, monkeypatch):
    case = workflow_case
    _write(case.source, "1.png")
    _write(case.source, "chapter/2.png")
    before = _snapshot(case.source)
    publish = file_safety.publish_directory_no_replace
    occupied = []

    def occupy_before_publication(source, target):
        target = Path(target)
        if target.name == "chapter":
            assert (target.parent / "1.png").is_file()
            target.mkdir()
            occupied.append((target, target.stat().st_ino))
        publish(source, target)

    monkeypatch.setattr(
        file_safety, "publish_directory_no_replace", occupy_before_publication
    )

    result, _ = _run(case, _definition(case))

    assert result.status in {"failed", "partial"}
    assert result.output_path is None
    assert len(occupied) == 1
    target, inode = occupied[0]
    assert target.stat().st_ino == inode
    assert list(target.iterdir()) == []
    assert not (target.parent / "1.png").exists()
    assert _snapshot(case.source) == before
    _assert_recovery(result)
    assert list(result.recovery_path.rglob("1.png"))


def test_report_publish_failure_preserves_committed_output(workflow_case, monkeypatch):
    case = workflow_case
    source = _write(case.source, "1.png", b"actual source")
    before = _snapshot(case.source)
    move = runner_module.move_no_replace
    attempts = []

    def fail_report_move(staged, target):
        if Path(target).name.startswith("workflow_report_"):
            attempts.append(Path(target))
            raise OSError(errno.ENOSPC, "injected CSV publication failure")
        return move(staged, target)

    monkeypatch.setattr(runner_module, "move_no_replace", fail_report_move)
    result, _ = _run(case, _definition(case))

    assert attempts
    assert result.status == "partial"
    assert result.output_path is not None
    assert (result.output_path / source.name).read_bytes() == b"actual source"
    assert result.issues
    assert not result.report_path.exists()
    assert not list(result.report_path.parent.glob(".workflow-report-*"))
    assert _snapshot(case.source) == before


def test_run_writes_one_csv_with_final_file_mapping(workflow_case):
    case = workflow_case
    source = _write(case.source, "1.png", b"page")
    definition = _definition(case, "rename")

    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    assert re.fullmatch(
        r"workflow_report_\d+_[0-9a-f]{8}\.csv", result.report_path.name
    )
    assert result.report_path.is_file()
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        {
            "源文件": source.as_posix(),
            "新文件": (result.output_path / "000.png").as_posix(),
            "原大小(KB)": "0.00",
            "新大小(KB)": "0.00",
            "比例%": "100.00%",
            "状态": Status.COPIED.value,
            "信息": "",
        }
    ]
    assert list(result.report_path.parent.rglob("*.csv")) == [result.report_path]
    assert not list(result.report_path.parent.rglob("*.json"))
    assert not (case.config.config_dir / "runs").exists()


@pytest.mark.parametrize("archive_mode", ["preserve", "pack"])
@pytest.mark.parametrize("archive_input", [False, True])
def test_warning_conversion_is_published_and_kept_in_workflow_report(
    workflow_case, monkeypatch, archive_mode, archive_input
):
    case = workflow_case
    if archive_input:
        archive = _zip(case.source, "pages.zip", {"1.png": b"page"})
        source = f"{archive}!/1.png"
    else:
        source = str(_write(case.source, "1.png", b"page"))
    before = _snapshot(case.source)
    encoded_results = []

    def warning_encode(
        converter, source_path, *, target_file=None, control=None, log_result=True
    ):
        encoded = case.encode(
            converter, source_path, target_file=target_file, control=control
        )
        encoded.status = Status.WARNING
        encoded.error = "位深降低：16→8 位；已执行降位转换。"
        encoded_results.append(encoded)
        return encoded

    monkeypatch.setattr(Converter, "_convert_worker", warning_encode)
    monkeypatch.setattr(Converter, "_image_worker", warning_encode)
    definition = _definition(case, "rename", "convert", "rename")
    definition.nodes[0].params["include_archives"] = archive_input
    definition.nodes[-1].params["archive_mode"] = archive_mode
    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    assert not result.issues
    converted = result.node_results[definition.nodes[2].id]
    assert converted.status == "succeeded" and not converted.issues
    assert converted.stats == {"converted": 1, "failed": 0}
    assert str(converted.conversion_results[0].file) == source
    assert str(encoded_results[0].file) != source
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    assert reader.fieldnames == [
        "源文件",
        "新文件",
        "原大小(KB)",
        "新大小(KB)",
        "比例%",
        "状态",
        "信息",
    ]
    by_source = {row["源文件"]: row for row in rows}
    warning = "位深降低：16→8 位；已执行降位转换。"
    csv_source = source.replace("\\", "/")
    assert by_source[csv_source]["状态"] == Status.WARNING.value
    assert by_source[csv_source]["信息"] == warning
    if archive_input:
        assert set(by_source) == {csv_source}
    output_name, _, member = by_source[csv_source]["新文件"].partition("!/")
    published = Path(output_name)
    assert published.is_relative_to(result.output_path)
    if member:
        assert _zip_members(published)[member] == b"encoded:page"
    else:
        assert published.read_bytes() == b"encoded:page"
    assert _snapshot(case.source) == before


@pytest.mark.parametrize("archive_mode", ["preserve", "pack"])
@pytest.mark.parametrize("removed", [False, True])
def test_unicode_archive_report_keeps_members_even_when_fully_removed(
    workflow_case, archive_mode, removed
):
    case = workflow_case
    member = f"漫画标题/001.{'url' if removed else 'png'}"
    junk = "漫画标题/junk.url"
    archive = _zip(
        case.source,
        "漫画包.zip",
        {
            _unicode_zip_member("legacy/page.dat", member): b"page",
            _unicode_zip_member("legacy/junk.dat", junk): b"junk",
        },
    )
    before = _snapshot(case.source)
    definition = _definition(case)
    definition.nodes[0].params["include_archives"] = True
    definition.nodes[-1].params["archive_mode"] = archive_mode

    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected_sources = [
        f"{archive.as_posix()}!/{member}",
        f"{archive.as_posix()}!/{junk}",
    ]
    assert [row["源文件"] for row in rows] == expected_sources
    assert rows[0]["状态"] == (Status.DELETED if removed else Status.COPIED).value
    if removed:
        assert all(row["新文件"] == "" for row in rows)
        assert all(row["新大小(KB)"] == "0.00" for row in rows)
        assert [path for path in result.output_path.rglob("*") if path.is_file()] == [
            result.report_path
        ]
    else:
        assert rows[1]["状态"] == Status.DELETED.value
        output_name, separator, output_member = rows[0]["新文件"].partition("!/")
        output = Path(output_name)
        assert output.is_relative_to(result.output_path)
        assert bool(separator) == (archive_mode == "pack")
        if separator:
            assert _zip_members(output)[output_member] == b"page"
        else:
            assert output.read_bytes() == b"page"
    assert _snapshot(case.source) == before


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
def test_uncommitted_archive_report_keeps_unicode_member_details(
    workflow_case, monkeypatch, outcome
):
    case = workflow_case
    member = "漫画标题/001.png"
    archive = _zip(
        case.source,
        "漫画包.zip",
        {_unicode_zip_member("legacy/page.dat", member): b"page"},
    )
    before = _snapshot(case.source)
    definition = _definition(case, "convert")
    definition.nodes[0].params["include_archives"] = True

    def stop_conversion(converter, path, *, control=None):
        if outcome == "cancelled":
            assert control is not None
            control.cancel()
            control.checkpoint()
        return ConversionResult(
            file=path, status=Status.FAILED, error="injected encoding failure"
        )

    monkeypatch.setattr(Converter, "_convert_worker", stop_conversion)

    result, _ = _run(case, definition)

    _assert_no_publication(case, result, before)
    if outcome == "cancelled":
        assert result.status == "cancelled"
        assert result.recovery_path is None
        assert not Path(definition.nodes[-1].params["output_dir"]).exists()
        return
    _assert_recovery(result)
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["源文件"] for row in rows] == [f"{archive.as_posix()}!/{member}"]
    assert all(
        row["状态"] == Status.FAILED.value and row["新文件"] == "" for row in rows
    )


def test_no_candidate_manual_nodes_continue_without_review(workflow_case):
    case = workflow_case
    _write(case.source, "page.png", b"unchanged")
    before = _snapshot(case.source)

    result, events = _run(case, _definition(case, "scan_clean", "dedupe"))

    assert result.status == "succeeded"
    assert not any(event.kind == "review" for event in events)
    assert (result.output_path / "page.png").read_bytes() == b"unchanged"
    assert _snapshot(case.source) == before


def test_working_input_copy_has_distinct_file_identity(workflow_case, monkeypatch):
    case = workflow_case
    original = _write(case.source, "page.png", b"independent bytes")
    before = _snapshot(case.source)
    publish = runner_module.publish_staged_contents
    identities = []

    def inspect_copy(source, target, *, check_owned):
        copied = source / "page.png"
        identities.append((copied.stat().st_dev, copied.stat().st_ino))
        assert not copied.samefile(original)
        publish(source, target, check_owned=check_owned)

    monkeypatch.setattr(runner_module, "publish_staged_contents", inspect_copy)

    result, _ = _run(case, _definition(case))

    assert result.status == "succeeded"
    assert len(identities) == 1
    assert not result.output_path.joinpath("page.png").samefile(original)
    assert _snapshot(case.source) == before


def test_archive_origin_time_survives_rename_conversion_and_dedupe(workflow_case):
    case = workflow_case
    for folder, stamp in [("a", 1_700_000_000), ("b", 1_600_000_000)]:
        archive = _zip(
            case.source,
            f"{folder}/同名作品.zip",
            {"pages/2.png": folder.encode(), "pages/10.png": b"second"},
        )
        os.utime(archive, ns=(stamp * 10**9, stamp * 10**9))
    before = _snapshot(case.source)
    definition = _definition(case, "rename", "convert", "dedupe")
    definition.nodes[0].params["include_archives"] = True

    result, _ = _run(case, definition)

    assert result.status == "succeeded"
    assert (
        result.output_path / "a/同名作品 (zip)/000.webp"
    ).read_bytes() == b"encoded:a"
    assert (
        result.output_path / "a/同名作品 (zip)/001.webp"
    ).read_bytes() == b"encoded:second"
    assert not (result.output_path / "b/同名作品 (zip)").exists()
    assert _snapshot(case.source) == before


def test_cover_dedupe_does_not_keep_archive_wrapper_as_singleton(
    workflow_case, monkeypatch
):
    case = workflow_case
    _write(case.source, "book/1.png", b"identical page")
    archive = _zip(case.source, "book.zip", {"1.png": b"identical page"})
    os.utime(archive, ns=(10, 10))
    monkeypatch.setattr(
        "koma.core.deduplicator.Deduplicator._init_onnx", lambda _: None
    )

    def duplicate_group(_deduplicator, roots, *args, **kwargs):
        root = roots[0]
        return {
            "same cover": [
                DuplicateItem(root / "book", False),
                DuplicateItem(root / "book (zip)", False),
            ]
        }

    monkeypatch.setattr("koma.core.workflow.nodes.Deduplicator.run", duplicate_group)
    definition = _definition(case, "dedupe")
    definition.nodes[1].params.update(mode="cover", threshold=99)
    definition.nodes[0].params["include_archives"] = True
    definition.nodes[-1].params.update(archive_mode="pack", pack_format="zip")

    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    assert sorted(path.name for path in result.output_path.glob("*.zip")) == [
        "book.zip"
    ]


@pytest.mark.parametrize("archive_mode", ["preserve", "pack"])
def test_output_omits_archive_wrapper_emptied_by_dedupe(workflow_case, archive_mode):
    case = workflow_case
    _write(case.source, "同名作品/1.png", b"new")
    archive = _zip(
        case.source, "同名作品.zip", {"同名作品/1.png": b"old", "附带空目录/": b""}
    )
    (case.source / "ordinary/empty/deeper").mkdir(parents=True)
    os.utime(archive, ns=(1_600_000_000 * 10**9, 1_600_000_000 * 10**9))
    os.utime(
        case.source / "同名作品", ns=(1_700_000_000 * 10**9, 1_700_000_000 * 10**9)
    )
    before = _snapshot(case.source)
    definition = _definition(case, "rename", "convert", "dedupe")
    definition.nodes[0].params["include_archives"] = True
    definition.nodes[-1].params["archive_mode"] = archive_mode

    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    assert not (result.output_path / "同名作品 (zip)").exists()
    assert not (result.output_path / "同名作品 (2).zip").exists()
    assert not (result.output_path / "ordinary").exists()
    if archive_mode == "pack":
        assert _zip_members(result.output_path / "同名作品.zip") == {
            "000.webp": b"encoded:new"
        }
    else:
        assert (result.output_path / "同名作品/000.webp").read_bytes() == b"encoded:new"
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["源文件"]: row for row in csv.DictReader(stream)}
    archive_member = f"{archive.as_posix()}!/同名作品/1.png"
    assert rows[archive_member]["状态"] == Status.DELETED.value
    assert set(rows) == {archive_member, (case.source / "同名作品/1.png").as_posix()}
    assert _snapshot(case.source) == before


def test_dedupe_deletion_failure_retains_candidate_and_stops_chain(
    workflow_case, monkeypatch
):
    case = workflow_case
    _write(case.source, "a/同名作品/1.png", b"first")
    _write(case.source, "b/同名作品/1.png", b"second")
    before = _snapshot(case.source)
    definition = _definition(case, "dedupe", "rename")
    attempts = []

    def refuse_delete(path, _root):
        attempts.append(Path(path))
        raise PermissionError(errno.EACCES, "injected owned-copy deletion failure")

    monkeypatch.setattr("koma.core.operations.delete_owned_path", refuse_delete)

    result, _ = _run(case, definition)

    _assert_no_publication(case, result, before)
    assert len(attempts) == 1
    assert attempts[0].joinpath("1.png").read_bytes() in {b"first", b"second"}
    assert result.issues
    assert definition.nodes[2].id not in result.node_results
    _assert_recovery(result)


def test_automatic_dedupe_preserves_one_survivor(workflow_case):
    case = workflow_case
    _write(case.source, "a/同名作品/1.png", b"first")
    _write(case.source, "b/同名作品/1.png", b"second")
    before = _snapshot(case.source)

    result, events = _run(case, _definition(case, "dedupe"))

    assert result.status == "succeeded"
    assert len(list(result.output_path.rglob("1.png"))) == 1
    assert not any(event.kind == "review" for event in events)
    assert _snapshot(case.source) == before


def test_replaced_run_directory_entity_is_never_published_into(
    workflow_case, monkeypatch
):
    case = workflow_case
    _write(case.source, "1.png", b"source")
    before = _snapshot(case.source)
    writer = runner_module.write_report
    displaced = []

    def replace_after_staging(path, rows):
        result = writer(path, rows)
        if Path(path).name.startswith(".workflow-report-") and not displaced:
            directory = Path(path).parent
            saved = directory.with_name(directory.name + "-displaced")
            directory.rename(saved)
            directory.mkdir()
            displaced.append(saved)
        return result

    monkeypatch.setattr(runner_module, "write_report", replace_after_staging)
    result, _ = _run(case, _definition(case))
    assert result.status == "failed" and result.output_path is None
    assert result.recovery_path is None
    assert displaced and not (displaced[0] / "1.png").exists()
    assert next((displaced[0] / ".work").rglob("1.png")).read_bytes() == b"source"
    assert list(result.report_path.parent.iterdir()) == []
    assert _snapshot(case.source) == before


@pytest.mark.parametrize("pack_format", ["zip", "cbz"])
def test_output_archives_preserve_relative_tree_after_conversion(
    workflow_case, pack_format
):
    case = workflow_case
    _write(case.source, "a/b/c/000.png", b"page")
    _write(case.source, "a/b/readme.txt", b"parent metadata")
    _zip(case.source, "a/b/c/original.zip", {"001.png": b"opaque page"})
    before = _snapshot(case.source)
    definition = _definition(case, "convert")
    definition.nodes[0].params["include_archives"] = True
    output_node = definition.nodes[-1]
    output_node.params.update(archive_mode="pack", pack_format=pack_format)

    result, _ = _run(case, definition)

    assert result.status == "succeeded"
    archive = result.output_path / f"a/b/c/original.{pack_format}"
    assert _zip_members(archive) == {"001.webp": b"encoded:opaque page"}
    assert (result.output_path / "a/b/c/000.webp").read_bytes() == b"encoded:page"
    assert (result.output_path / "a/b/readme.txt").read_bytes() == b"parent metadata"
    assert not (result.output_path / f"a/b/c.{pack_format}").exists()
    operation = result.node_results[output_node.id]
    assert operation.stats["archives"] == 1
    assert set(operation.published_paths) == {
        result.output_path,
        archive,
        result.output_path / "a/b/c/000.webp",
        result.output_path / "a/b/readme.txt",
    }
    assert all(
        change.new_path.is_relative_to(result.output_path)
        for change in operation.path_changes
    )
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["源文件"]: row for row in csv.DictReader(stream)}
    direct = rows[(case.source / "a/b/c/000.png").as_posix()]
    assert direct["新文件"] == (result.output_path / "a/b/c/000.webp").as_posix()
    assert direct["新大小(KB)"] == f"{len(b'encoded:page') / 1024:.2f}"
    assert direct["状态"] == Status.SIZE_INCREASED.value
    member = rows[f"{case.source.as_posix()}/a/b/c/original.zip!/001.png"]
    assert member["新文件"] == f"{archive.as_posix()}!/001.webp"
    assert member["新大小(KB)"] == f"{len(b'encoded:opaque page') / 1024:.2f}"
    assert list(result.report_path.parent.rglob("*.csv")) == [result.report_path]
    assert _snapshot(case.source) == before


@pytest.mark.parametrize("pack_format", ["7z", "cb7"])
def test_output_archive_requires_seven_zip_before_copy(workflow_case, pack_format):
    case = workflow_case
    _write(case.source, "a/000.jpg")
    definition = _definition(case)
    definition.nodes[-1].params.update(archive_mode="pack", pack_format=pack_format)

    result, _ = _run(case, definition)

    assert result.status == "failed"
    assert any("7-Zip" in issue.message for issue in result.issues)
    assert not case.output.exists()


@pytest.mark.parametrize("failure", ["pack_false", "cancel"])
def test_output_archive_failure_preserves_working_tree_and_source(
    workflow_case, monkeypatch, failure
):
    case = workflow_case
    _write(case.source, "a/b/c/000.jpg", b"page")
    before = _snapshot(case.source)
    definition = _definition(case)
    definition.nodes[-1].params["archive_mode"] = "pack"
    if failure == "pack_false":
        monkeypatch.setattr(ArchiveHandler, "pack", lambda *args, **kwargs: False)
    elif failure == "cancel":
        real_pack = ArchiveHandler.pack

        def cancel_after_pack(handler, *args, **kwargs):
            packed = real_pack(handler, *args, **kwargs)
            kwargs["control"].cancel()
            return packed

        monkeypatch.setattr(ArchiveHandler, "pack", cancel_after_pack)

    result, _ = _run(case, definition)

    _assert_no_publication(case, result, before)
    assert result.status == ("cancelled" if failure == "cancel" else "failed")
    if failure == "cancel":
        assert result.recovery_path is None
        assert not Path(definition.nodes[-1].params["output_dir"]).exists()
        return
    _assert_recovery(result)
    assert any(
        path.read_bytes() == b"page" for path in result.recovery_path.rglob("000.jpg")
    )


def test_archive_output_never_replaces_existing_result(workflow_case, monkeypatch):
    case = workflow_case
    _write(case.source, "a/b/c/000.jpg")
    before = _snapshot(case.source)
    definition = _definition(case)
    definition.nodes[-1].params["archive_mode"] = "pack"
    occupied = []
    publish = file_safety.publish_directory_no_replace

    def occupy_result(source, target):
        if target.name == "a":
            target.mkdir()
            (target / "keep.txt").write_bytes(b"existing")
            occupied.append(target)
        publish(source, target)

    monkeypatch.setattr(file_safety, "publish_directory_no_replace", occupy_result)
    result, _ = _run(case, definition)

    assert result.status == "failed"
    assert result.output_path is None
    assert (occupied[0] / "keep.txt").read_bytes() == b"existing"
    assert list(occupied[0].iterdir()) == [occupied[0] / "keep.txt"]
    assert _snapshot(case.source) == before
    _assert_recovery(result)
    recovered = list(result.recovery_path.rglob("c.zip"))
    assert len(recovered) == 1
    assert _zip_members(recovered[0]) == {"000.jpg": b"page"}


def test_expanded_archive_encoding_failure_retains_input_and_stops_later_nodes(
    workflow_case, monkeypatch
):
    case = workflow_case
    members = {"pages/1.png": b"image", "ComicInfo.xml": b"metadata"}
    archive = _zip(case.source, "book.zip", members)
    before = _snapshot(case.source)
    definition = _definition(case, "convert", "rename")
    definition.nodes[0].params["include_archives"] = True
    definition.nodes[2].params["prefix"] = "SHOULD_NOT_RUN_"
    monkeypatch.setattr(
        Converter,
        "_convert_worker",
        lambda _self, path, **kwargs: ConversionResult(
            file=path, status=Status.FAILED, error="injected encoding failure"
        ),
    )
    result, _ = _run(case, definition)
    _assert_no_publication(case, result, before)
    _assert_recovery(result)
    assert definition.nodes[2].id not in result.node_results
    assert _zip_members(archive) == members
    assert any(
        path.read_bytes() == b"image" for path in result.recovery_path.rglob("1.png")
    )
    assert not list(result.recovery_path.rglob("SHOULD_NOT_RUN_*"))


@pytest.mark.parametrize("enable_custom_ad_scan", [False, True])
def test_scan_gallery_validation_uses_node_toggle_and_global_gallery(
    workflow_case, enable_custom_ad_scan
):
    case = workflow_case
    _write(case.source, "1.png")
    case.config.scanner.enable_custom_ad_scan = True
    definition = _definition(case, "scan_clean")
    definition.nodes[1].params["enable_ad_scan"] = True
    definition.nodes[1].params["enable_custom_ad_scan"] = enable_custom_ad_scan

    issues = case.runner.validate(definition)

    assert bool(issues) is enable_custom_ad_scan
    if enable_custom_ad_scan:
        assert any(
            issue.node_id == definition.nodes[1].id and "custom_ad_dir" in issue.message
            for issue in issues
        )
    assert not case.output.exists()
    assert not case.config.config_dir.exists()


def test_disabled_archive_consumers_do_not_require_seven_zip(workflow_case):
    case = workflow_case
    _write(case.source, "book.rar", b"opaque archive")
    _write(case.source, "1.png", b"page")
    definition = _definition(case, "scan_clean", "rename", "convert", "bind")

    assert case.runner.validate(definition) == []

    definition.nodes[0].params["include_archives"] = True
    issues = case.runner.validate(definition)
    assert any(issue.field == "dependencies.7z" for issue in issues)
    assert not case.output.exists()
    assert not case.config.config_dir.exists()


def test_automatic_cleanup_deletion_failure_keeps_candidate_and_stops_chain(
    workflow_case, monkeypatch, mock_image_processor
):
    case = workflow_case
    _write(case.source, "1.png", b"page")
    _write(case.source, "2.png", b"recoverable ad")
    mock_image_processor.has_ad_qrcode.side_effect = lambda path: path.name == "2.png"
    before = _snapshot(case.source)
    definition = _definition(case, "scan_clean", "rename")
    definition.nodes[1].params["enable_ad_scan"] = True

    def refuse_delete(_path, _root):
        raise PermissionError(errno.EACCES, "injected automatic cleanup failure")

    monkeypatch.setattr("koma.core.operations.delete_owned_path", refuse_delete)

    result, events = _run(case, definition)

    _assert_no_publication(case, result, before)
    _assert_recovery(result)
    assert not any(event.kind == "review" for event in events)
    assert definition.nodes[2].id not in result.node_results
    assert any(
        path.read_bytes() == b"recoverable ad"
        for path in result.recovery_path.rglob("2.png")
    )
    assert any(
        path.read_bytes() == b"page" for path in result.recovery_path.rglob("1.png")
    )


@pytest.mark.parametrize("parent", ["", "parent", "ancestor"])
def test_validate_accepts_automatic_and_ancestor_output_parents(workflow_case, parent):
    case = workflow_case
    _write(case.source, "1.png")
    definition = _definition(case)
    definition.nodes[-1].params["output_dir"] = {
        "": "",
        "parent": str(case.source.parent),
        "ancestor": str(case.source.parent.parent),
    }[parent]
    before = _snapshot(case.source)

    assert case.runner.validate(definition) == []
    assert _snapshot(case.source) == before
    assert not list(case.source.parent.glob("(工作流-*)*"))


def test_automatic_output_is_sibling_and_never_scans_or_overwrites_prior_runs(
    workflow_case,
):
    case = workflow_case
    _write(case.source, "1.png", b"source page")
    definition = _definition(case)
    definition.nodes[-1].params["output_dir"] = ""
    before = _snapshot(case.source)
    occupied = case.source.with_name(f"(工作流-{definition.name}) {case.source.name}")
    _write(occupied, "keep.txt", b"existing output")
    occupied_file = occupied.with_name(occupied.name + " (2)")
    occupied_file.write_bytes(b"existing file")

    first, _ = _run(case, definition)
    second, _ = _run(case, definition)

    assert first.status == second.status == "succeeded"
    for result, suffix in [(first, " (3)"), (second, " (4)")]:
        assert result.output_path == occupied.with_name(occupied.name + suffix)
        assert result.report_path.parent == result.output_path
        assert result.output_path.joinpath("1.png").read_bytes() == b"source page"
        assert not list(result.output_path.rglob("keep.txt"))
        assert result.recovery_path is None
    assert (occupied / "keep.txt").read_bytes() == b"existing output"
    assert occupied_file.read_bytes() == b"existing file"
    assert _snapshot(case.source) == before


def test_readonly_archive_source_is_unchanged_when_expanded_and_renamed(workflow_case):
    case = workflow_case
    archive = _zip(case.source, "章节/book.zip", {"2.png": b"two", "10.png": b"ten"})
    directory = archive.parent
    archive_mode = stat.S_IMODE(archive.stat().st_mode)
    directory_mode = stat.S_IMODE(directory.stat().st_mode)
    archive.chmod(archive_mode & ~stat.S_IWUSR)
    directory.chmod(directory_mode & ~stat.S_IWUSR)
    before = _snapshot(case.source)
    definition = _definition(case, "rename")
    definition.nodes[0].params["include_archives"] = True
    try:
        result, _ = _run(case, definition)
        assert result.status == "succeeded", result.issues
        assert (result.output_path / "章节/book (zip)/000.png").read_bytes() == b"two"
        assert (result.output_path / "章节/book (zip)/001.png").read_bytes() == b"ten"
        assert not archive.stat().st_mode & stat.S_IWUSR
        assert not directory.stat().st_mode & stat.S_IWUSR
        assert _snapshot(case.source) == before
    finally:
        directory.chmod(directory_mode)
        archive.chmod(archive_mode)


def test_reclaim_failure_retains_successful_new_dataset_and_stops_chain(
    workflow_case, monkeypatch
):
    case = workflow_case
    _write(case.source, "1.png", b"page")
    before = _snapshot(case.source)
    definition = _definition(case, "convert", "rename")
    convert_node, later = definition.nodes[1:-1]
    remove = runner_module.delete_owned_path

    def fail_old_dataset(path, root):
        if Path(path).parent.name == "input":
            raise PermissionError("无法回收旧数据集")
        return remove(path, root)

    monkeypatch.setattr("koma.core.workflow.nodes.delete_owned_path", fail_old_dataset)
    result, _ = _run(case, definition)

    assert result.status == "failed"
    assert later.id not in result.node_results
    _assert_recovery(result)
    assert list(result.recovery_path.glob(f"tasks/*/.work/{convert_node.id}/*/1.webp"))
    assert list(result.recovery_path.glob("tasks/*/.work/input/*/1.png"))
    assert any("无法回收旧数据集" in issue.message for issue in result.issues)
    assert _snapshot(case.source) == before


def test_automatic_output_uses_names_beside_canonical_source(workflow_case):
    case = workflow_case
    _write(case.source, "1.png")
    (case.source / "nested").mkdir()
    definition = _definition(case)
    definition.nodes[0].params["path"] = str(case.source / "nested" / "..")
    definition.nodes[-1].params["output_dir"] = ""

    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    assert result.output_path == (
        case.source.parent / f"(工作流-{definition.name}) {case.source.name}"
    )


def test_queued_cancel_never_reuses_a_previously_owned_run_directory(workflow_case):
    case = workflow_case
    _write(case.source, "1.png")
    definition = _definition(case)
    previous, _ = _run(case, definition)
    assert previous.status == "succeeded", previous.issues
    previous.report_path.unlink()
    before = _snapshot(previous.output_path)
    control = TaskControl("cancel-next-run", lambda _event: None)
    control.cancel()

    result = case.runner.run(definition, control=control, emit=lambda _event: None)

    assert result.status == "cancelled"
    assert result.output_path is None
    assert _snapshot(previous.output_path) == before
    assert not previous.report_path.exists()


def test_explicit_output_directory_is_not_used_as_parent(workflow_case):
    case = workflow_case
    _write(case.source, "1.png", b"source")
    definition = _definition(case)
    destination = case.source.parent / "(工作流) 具体输出目录"
    definition.nodes[-1].params["output_dir"] = str(destination)
    first, _ = _run(case, definition)
    second, _ = _run(case, definition)
    assert first.status == second.status == "succeeded"
    assert first.output_path == destination
    assert second.output_path == destination.with_name(destination.name + " (2)")
    assert (first.output_path / "1.png").read_bytes() == b"source"
    assert (second.output_path / "1.png").read_bytes() == b"source"


def test_output_report_never_overwrites_same_named_carried_files(
    workflow_case, monkeypatch
):
    case = workflow_case
    report_stem = "workflow_report_1700000000_12345678"
    carried = {
        "workflow.csv": b"old user report",
        f"{report_stem}.csv": b"user report",
        f"{report_stem} (2).csv": b"second user report",
    }
    case.config.extensions.misc_whitelist.update(carried)
    _write(case.source, "1.png", b"page")
    for name, content in carried.items():
        _write(case.source, name, content)
    before = _snapshot(case.source)
    definition = _definition(case)
    uuid4 = runner_module.uuid.uuid4
    run_ids = iter((UUID("12345678123456781234567812345678"),))
    monkeypatch.setattr(runner_module.time, "time", lambda: 1_700_000_000)

    def next_id():
        return next(run_ids, None) or uuid4()

    monkeypatch.setattr(runner_module.uuid, "uuid4", next_id)
    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    for name, content in carried.items():
        assert (result.output_path / name).read_bytes() == content
    assert result.report_path == result.output_path / f"{report_stem} (3).csv"
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert any(
        row["新文件"] == (result.output_path / f"{report_stem}.csv").as_posix()
        for row in rows
    )
    assert _snapshot(case.source) == before


@pytest.mark.skipif(os.name != "nt", reason="需要真实 Windows 目录句柄")
def test_windows_open_staging_root_does_not_block_result_publication(
    workflow_case, monkeypatch
):
    import ctypes
    from ctypes import wintypes

    case = workflow_case
    _write(case.source, "1.png", b"recoverable")
    before = _snapshot(case.source)
    definition = _definition(case)
    destination = Path(definition.nodes[-1].params["output_dir"])
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel.CreateFileW
    create_file.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create_file.restype = wintypes.HANDLE
    close_handle = kernel.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL
    handles = []
    write_report = runner_module.write_report
    publish = runner_module.publish_staged_contents

    def write_and_hold_root(path, rows):
        result = write_report(path, rows)
        # 仅允许读写共享，真实持有禁止目录改名/删除的 Windows 句柄。
        handle = create_file(str(Path(path).parent), 0, 3, None, 3, 0x02000000, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        handles.append(handle)
        return result

    def publish_and_release_root(source, target, *, check_owned):
        publish(source, target, check_owned=check_owned)
        if target == destination:
            while handles:
                assert close_handle(handles.pop())

    monkeypatch.setattr(runner_module, "write_report", write_and_hold_root)
    monkeypatch.setattr(
        runner_module, "publish_staged_contents", publish_and_release_root
    )
    try:
        result, _ = _run(case, definition)
    finally:
        while handles:
            assert close_handle(handles.pop())

    assert result.status == "succeeded", result.issues
    assert result.output_path == destination
    assert (destination / "1.png").read_bytes() == b"recoverable"
    assert result.report_path.is_file()
    assert result.recovery_path is None
    assert not list(case.output.glob(".koma-workflow-*"))
    assert _snapshot(case.source) == before


def test_external_file_in_reserved_output_is_not_moved_or_overwritten(
    workflow_case, monkeypatch
):
    case = workflow_case
    _write(case.source, "1.png", b"page")
    before = _snapshot(case.source)
    write_report = runner_module.write_report
    added = []

    def add_external_file(path, rows):
        write_report(path, rows)
        if not added:
            external = Path(path).parent.parent / "keep.txt"
            external.write_bytes(b"external")
            added.append(external)

    monkeypatch.setattr(runner_module, "write_report", add_external_file)
    result, _ = _run(case, _definition(case))

    assert result.status == "failed"
    assert result.output_path is None
    assert added[0].read_bytes() == b"external"
    assert added[0].parent == result.report_path.parent.parent
    _assert_recovery(result)
    assert next(result.recovery_path.rglob("1.png")).read_bytes() == b"page"
    assert _snapshot(case.source) == before


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_windows_publish_access_denied_keeps_copy_or_publishes_after_release(
    workflow_case, monkeypatch, persistent, winerror
):
    case = workflow_case
    _write(case.source, "1.png", b"recoverable")
    before = _snapshot(case.source)
    publish = runner_module.publish_staged_contents
    attempts = []
    waits = []

    def blocked(source, target, *, check_owned):
        attempts.append(source)
        if persistent or len(attempts) == 1:
            error = PermissionError(13, "拒绝访问")
            error.winerror = winerror
            raise error
        publish(source, target, check_owned=check_owned)

    monkeypatch.setattr(runner_module, "publish_staged_contents", blocked)
    monkeypatch.setattr(
        TaskControl, "wait_retry", lambda self, delay: waits.append(delay)
    )
    result, _ = _run(case, _definition(case))
    assert _snapshot(case.source) == before
    assert result.report_path.is_file()
    if persistent:
        assert result.status == "failed"
        assert result.output_path is None
        _assert_recovery(result)
        assert len(attempts) == 4
        assert waits == [1.0, 2.0, 4.0]
        assert (attempts[-1] / "1.png").read_bytes() == b"recoverable"
        assert any(str(attempts[-1]) in issue.message for issue in result.issues)
    else:
        assert result.status == "succeeded", result.issues
        assert len(attempts) == 2
        assert waits == [1.0]
        assert (result.output_path / "1.png").read_bytes() == b"recoverable"


def test_publication_permission_errors_without_windows_lock_code_are_not_retried(
    workflow_case, monkeypatch
):
    case = workflow_case
    _write(case.source, "1.png")
    waits = []

    def denied(source, target, *, check_owned):
        raise PermissionError(13, "权限不足")

    monkeypatch.setattr(runner_module, "publish_staged_contents", denied)
    monkeypatch.setattr(
        TaskControl, "wait_retry", lambda self, delay: waits.append(delay)
    )
    result, _ = _run(case, _definition(case))
    assert result.status == "failed"
    assert waits == []
    _assert_recovery(result)


def test_next_input_unit_loads_only_after_previous_output_releases_working_images(
    workflow_case, monkeypatch
):
    from koma.core.workflow.input import InputLoader

    case = workflow_case
    _write(case.source, "第1话/1.png", b"first")
    _write(case.source, "第2话/1.png", b"second")
    before = _snapshot(case.source)
    definition = _definition(case, "rename", "convert")
    definition.nodes[-1].params["archive_mode"] = "pack"
    materialize = InputLoader.materialize
    loaded = []

    def inspect(loader, unit, target):
        if loaded:
            work = target.parents[4]
            prepared = list(work.glob("stages/*/*/第1话.zip"))
            assert len(prepared) == 1
            assert _zip_members(prepared[0]) == {"000.webp": b"encoded:first"}
            assert not list(work.rglob("第1话/*.png"))
            assert not list(work.rglob("第1话/*.webp"))
        result = materialize(loader, unit, target)
        loaded.append(unit)
        return result

    monkeypatch.setattr(InputLoader, "materialize", inspect)
    result, _ = _run(case, definition)
    assert result.status == "succeeded", result.issues
    assert len(loaded) == 2
    assert _zip_members(result.output_path / "第2话.zip") == {
        "000.webp": b"encoded:second"
    }
    assert _snapshot(case.source) == before


def test_space_exhausted_between_units_retains_completed_result_without_publication(
    workflow_case, monkeypatch
):
    from koma.core.workflow.input import InputLoader

    case = workflow_case
    _write(case.source, "a/1.png", b"first")
    _write(case.source, "b/1.png", b"second")
    before = _snapshot(case.source)
    definition = _definition(case, "convert")
    definition.nodes[-1].params["archive_mode"] = "pack"
    materialize = InputLoader.materialize
    count = 0

    def exhaust(loader, unit, target):
        nonlocal count
        count += 1
        if count == 2:
            monkeypatch.setattr(
                shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(1, 1, 0)
            )
        return materialize(loader, unit, target)

    monkeypatch.setattr(InputLoader, "materialize", exhaust)
    result, _ = _run(case, definition)
    _assert_no_publication(case, result, before)
    _assert_recovery(result)
    assert count == 2
    prepared = list(result.recovery_path.rglob("a.zip"))
    assert len(prepared) == 1
    assert _zip_members(prepared[0]) == {"1.webp": b"encoded:first"}
    assert not list(result.recovery_path.rglob("b/1.png"))


@pytest.mark.parametrize("barrier", [False, True])
def test_packing_root_loose_pages_does_not_hide_sibling_chapters(
    workflow_case, barrier
):
    case = workflow_case
    _write(case.source, "cover.png", b"root")
    _write(case.source, "chapter/1.png", b"page")
    definition = _definition(case, *(["dedupe"] if barrier else []))
    definition.nodes[-1].params["archive_mode"] = "pack"
    result, _ = _run(case, definition)
    assert result.status == "succeeded", result.issues
    assert (result.output_path / "cover.png").read_bytes() == b"root"
    assert _zip_members(result.output_path / "chapter.zip") == {"1.png": b"page"}
    assert not (result.output_path / f"{case.source.name}.zip").exists()


def test_multiple_global_barriers_preserve_cross_unit_winner_and_binding_order(
    workflow_case,
):
    case = workflow_case
    _write(case.source, "a/同名作品/2.png", b"old")
    newest = _write(case.source, "b/同名作品/2.png", b"new")
    _write(case.source, "c/另一本/2.png", b"other")
    os.utime(case.source / "a/同名作品", ns=(100, 100))
    os.utime(newest.parent, ns=(200, 200))
    before = _snapshot(case.source)
    definition = _definition(case, "rename", "dedupe", "convert", "bind", "rename")
    result, _ = _run(case, definition)
    assert result.status == "succeeded", result.issues
    assert (result.output_path / "000.webp").read_bytes() == b"encoded:new"
    assert (result.output_path / "001.webp").read_bytes() == b"encoded:other"
    assert not list(result.output_path.rglob("*.zip"))
    assert _snapshot(case.source) == before


def test_source_change_after_its_unit_completed_prevents_final_publication(
    workflow_case,
):
    case = workflow_case
    page = _write(case.source, "a/1.png", b"first")
    _write(case.source, "b/1.png", b"second")
    definition = _definition(case, "rename")
    edited = False

    def change_source(event, control):
        nonlocal edited
        if (
            event.node_id == definition.nodes[-1].id
            and event.payload == "running"
            and not edited
        ):
            page.write_bytes(b"external change after unit processing")
            edited = True

    result, _ = _run(case, definition, change_source)
    assert edited
    assert result.status == "failed"
    assert result.output_path is None
    assert any(
        "输入" in issue.message and "变化" in issue.message for issue in result.issues
    )
    _assert_recovery(result)


def test_archive_expansion_uses_type_marker_beside_same_stem_directory(
    workflow_case,
):
    case = workflow_case
    _zip(case.source, "book.zip", {"1.png": b"archived"})
    _write(case.source, "book/1.png", b"directory")
    before = _snapshot(case.source)
    definition = _definition(case, "rename")
    definition.nodes[0].params["include_archives"] = True

    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    assert (result.output_path / "book/000.png").read_bytes() == b"directory"
    assert (result.output_path / "book (zip)/000.png").read_bytes() == b"archived"
    assert _snapshot(case.source) == before


def test_pack_keeps_archive_and_same_stem_directory_as_distinct_archives(
    workflow_case,
):
    case = workflow_case
    _zip(case.source, "book.zip", {"1.png": b"archived"})
    _write(case.source, "book/1.png", b"directory")
    before = _snapshot(case.source)
    definition = _definition(case, "rename")
    definition.nodes[0].params["include_archives"] = True
    definition.nodes[-1].params["archive_mode"] = "pack"

    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    assert _zip_members(result.output_path / "book.zip") == {"000.png": b"archived"}
    assert _zip_members(result.output_path / "book (2).zip") == {
        "000.png": b"directory"
    }
    assert _snapshot(case.source) == before


def test_output_archive_name_collision_adds_number_across_input_units(
    workflow_case,
):
    case = workflow_case
    _zip(case.source, "book.zip", {"1.png": b"zip page"})
    _zip(case.source, "book.cbz", {"1.png": b"cbz page"})
    before = _snapshot(case.source)
    definition = _definition(case, "rename")
    definition.nodes[0].params["include_archives"] = True
    definition.nodes[-1].params["archive_mode"] = "pack"

    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    outputs = {
        name: _zip_members(result.output_path / name)
        for name in ("book.zip", "book (2).zip")
    }
    assert {members["000.png"] for members in outputs.values()} == {
        b"zip page",
        b"cbz page",
    }
    assert _snapshot(case.source) == before


@pytest.fixture
def workflow_upscale_backend(monkeypatch):
    """只替换模型资源与页面算法，保留服务、规范化和发布真实文件契约。"""
    from koma.core.upscale.engine import PageResult, UpscaleEngine
    from koma.core.upscale.models import ModelStore

    calls = SimpleNamespace(
        active=set(),
        processed=[],
        prepared=[],
        networks=[],
        levels=[],
        prepared_levels=[],
        batches=[],
    )

    @contextmanager
    def lease(store, model_ids, *, include_cli=False):
        previous = set(calls.active)
        calls.active.update(model_ids)
        try:
            yield
        finally:
            calls.active.intersection_update(previous)

    def verify(store, model_id, weight_ids=None):
        assert model_id in calls.active

    def prepare(
        engine, model_id, *, scale, device, height=1, network="", denoise_level=-1
    ):
        assert model_id in calls.active
        calls.prepared_levels.append((model_id, denoise_level))
        calls.prepared.append((model_id, scale, device, height))

    def process(
        engine,
        source,
        target_png,
        *,
        model_id,
        scale,
        device,
        control,
        decoded=None,
        network="",
    ):
        assert model_id in calls.active
        control.checkpoint()
        calls.networks.append((model_id, network, device))
        with Image.open(source) as image:
            input_size = image.size
            output_size = tuple(value * scale for value in input_size)
            image.convert("RGB").resize(output_size).save(target_png, format="PNG")
        calls.processed.append(source)
        return PageResult(
            model_id,
            "test-revision",
            "test-weight",
            input_size,
            output_size,
            1,
            target_png,
            Status.SUCCEEDED,
        )

    def process_batch(engine, requests, *, device, control):
        calls.batches.append(
            tuple((request.source, request.target_png) for request in requests)
        )
        for request in requests:
            calls.levels.append((request.model_id, request.denoise_level))
            yield engine.process(
                request.source,
                request.target_png,
                model_id=request.model_id,
                scale=request.scale,
                device=device,
                control=control,
                network=request.network,
            )

    monkeypatch.setattr(
        ModelStore, "status", lambda *_: SimpleNamespace(state="ready", message="")
    )
    monkeypatch.setattr(ModelStore, "lease", lease)
    monkeypatch.setattr(ModelStore, "verify_files", verify)
    monkeypatch.setattr(
        ModelStore, "install", lambda *_: pytest.fail("工作流不能下载模型")
    )
    monkeypatch.setattr(UpscaleEngine, "prepare", prepare)
    monkeypatch.setattr(UpscaleEngine, "process", process)
    monkeypatch.setattr(UpscaleEngine, "process_batch", process_batch)
    return calls


def _rgb_page_bytes():
    image = Image.new("RGB", (8, 8))
    image.putdata(
        [
            ((index * 17) % 256, (index * 47) % 256, (index * 71) % 256)
            for index in range(64)
        ]
    )
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


@pytest.mark.parametrize("state", ["not_installed", "broken", "unsupported"])
def test_upscale_missing_resources_fail_at_node_field_before_source_materialization(
    workflow_case, monkeypatch, state
):
    from koma.core.upscale.models import ModelStore
    from koma.core.workflow.input import InputLoader

    case = workflow_case
    _write(case.source, "1.png", _rgb_page_bytes())
    before = _snapshot(case.source)
    definition = _definition(case, "upscale")
    calls = []
    monkeypatch.setattr(
        ModelStore,
        "status",
        lambda *_: SimpleNamespace(state=state, message="模型不可用"),
    )
    monkeypatch.setattr(InputLoader, "materialize", lambda *_: calls.append("copied"))
    issues = case.runner.validate(definition)
    assert {(issue.node_id, issue.field) for issue in issues} == {
        (definition.nodes[1].id, "bw_model"),
        (definition.nodes[1].id, "color_model"),
    }
    result, _ = _run(case, definition)
    assert result.status == "failed" and result.output_path is None
    assert not calls and not case.output.exists()
    assert _snapshot(case.source) == before


@pytest.mark.parametrize("device", ["cpu", "gpu:" + "1" * 32])
def test_upscale_provider_preparation_fails_before_source_materialization(
    workflow_case, workflow_upscale_backend, monkeypatch, device
):
    from koma.core.upscale.engine import UpscaleEngine
    from koma.core.workflow.input import InputLoader

    case = workflow_case

    case.config.upscaler.device = "auto"
    _write(case.source, "1.png", _rgb_page_bytes())
    before = _snapshot(case.source)
    definition = _definition(case, "upscale")
    definition.nodes[1].params["device"] = device
    materialized = []

    def prepare(*args, **kwargs):
        assert kwargs["device"] == device
        raise RuntimeError("所选运行设备不可用 provider")

    monkeypatch.setattr(UpscaleEngine, "prepare", prepare)
    monkeypatch.setattr(
        InputLoader, "materialize", lambda *_: materialized.append(True)
    )
    result, _ = _run(case, definition)
    assert result.status == "failed" and result.output_path is None
    assert (
        result.issues[0].path == "bw_model" and "provider" in result.issues[0].message
    )
    assert not materialized and not case.output.exists()
    assert not workflow_upscale_backend.active
    assert not workflow_upscale_backend.processed
    assert _snapshot(case.source) == before


def test_upscale_cannot_fall_back_to_dedupe_for_unknown_node(workflow_case):
    case = workflow_case
    _write(case.source, "1.png")
    definition = _definition(case, "dedupe")
    definition.nodes[1].kind = "future_upscale"
    issues = case.runner.validate(definition)
    assert issues and issues[0].node_id == definition.nodes[1].id
    assert "未知节点类型" in issues[0].message
    result, _ = _run(case, definition)
    assert result.status == "failed" and not case.output.exists()


def test_upscale_both_none_is_rejected_without_materializing_source(workflow_case):
    case = workflow_case
    _write(case.source, "1.png")
    definition = _definition(case, "upscale")
    definition.nodes[1].params.update(bw_model="none", color_model="none")
    issues = case.runner.validate(definition)
    assert issues and issues[0].node_id == definition.nodes[1].id
    assert "至少启用" in issues[0].message
    result, _ = _run(case, definition)
    assert result.status == "failed" and not case.output.exists()


@pytest.mark.parametrize("device", ["cpu", "gpu:" + "1" * 32])
def test_upscale_rgb_png_growth_is_success_not_compression_warning(
    workflow_case, workflow_upscale_backend, device
):
    case = workflow_case
    case.config.upscaler.device = "auto"
    page = _write(case.source, "pages/1.png", _rgb_page_bytes())
    before = _snapshot(case.source)
    definition = _definition(case, "upscale", "rename")
    definition.nodes[1].params["device"] = device
    result, _ = _run(case, definition)
    assert result.status == "succeeded", result.issues
    destination = result.output_path / "pages/000.png"
    with Image.open(destination) as image:
        assert image.mode == "RGB" and image.size == (16, 16)
    assert destination.stat().st_size > page.stat().st_size
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["源文件"] == page.as_posix()
    assert rows[0]["状态"] == Status.SUCCEEDED.value
    assert rows[0]["新文件"] == destination.as_posix()
    assert _snapshot(case.source) == before
    upscale = result.node_results[definition.nodes[1].id]
    assert upscale.conversion_results[0].file == str(page)
    assert upscale.conversion_results[0].action == "upscale"
    assert upscale.stats["upscaled_color"] == 1
    assert not workflow_upscale_backend.active
    assert workflow_upscale_backend.prepared
    assert {entry[2] for entry in workflow_upscale_backend.prepared} == {device}
    assert workflow_upscale_backend.networks
    assert {entry[2] for entry in workflow_upscale_backend.networks} == {device}


@pytest.mark.parametrize("convert", [False, True])
def test_upscale_archive_members_survive_convert_rename_bind_and_packing(
    workflow_case, workflow_upscale_backend, convert
):
    case = workflow_case
    archive = _zip(
        case.source,
        "中文 书.cbz",
        {
            "pages/01.png": _rgb_page_bytes(),
            "ComicInfo.XML": b"metadata",
        },
    )
    before = _snapshot(case.source)
    kinds = ["upscale", *(["convert"] if convert else []), "rename", "bind"]
    definition = _definition(case, *kinds)
    definition.nodes[0].params["include_archives"] = True
    definition.nodes[-1].params["archive_mode"] = "pack"
    result, _ = _run(case, definition)
    assert result.status == "succeeded", result.issues
    assert result.report_path.read_bytes().startswith(b"\xef\xbb\xbf")
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert len(reader.fieldnames) == 7
        rows = {row["源文件"]: row for row in reader}
    original = f"{archive}!/pages/01.png"
    csv_source = f"{archive.as_posix()}!/pages/01.png"
    row = rows[csv_source]
    assert "!/" in row["新文件"] and "pages/01.png" not in row["新文件"]
    output_archive, member = row["新文件"].split("!/", 1)
    contents = _zip_members(Path(output_archive))
    assert member in contents and member.endswith(".webp" if convert else ".png")
    expected_status = Status.SIZE_INCREASED if convert else Status.SUCCEEDED
    assert row["状态"] == expected_status.value
    assert rows[f"{archive.as_posix()}!/ComicInfo.XML"]["状态"] == Status.COPIED.value
    assert set(rows) == {csv_source, f"{archive.as_posix()}!/ComicInfo.XML"}
    upscale = result.node_results[definition.nodes[1].id]
    assert any(
        page.file == original and page.action == "upscale"
        for page in upscale.conversion_results
    )
    assert any(
        change.old_path == archive and change.source_member == "pages/01.png"
        for change in upscale.path_changes
    )
    output_changes = result.node_results[definition.nodes[-1].id].path_changes
    assert any(
        change.old_path == archive and change.source_member == "pages/01.png"
        for change in output_changes
    )
    assert list(result.output_path.rglob("*.csv")) == [result.report_path]
    assert _snapshot(case.source) == before
    assert not workflow_upscale_backend.active


@pytest.mark.parametrize("global_barriers", [False, True])
def test_upscale_shared_batch_preserves_mixed_books_through_later_nodes(
    workflow_case, workflow_upscale_backend, global_barriers
):
    case = workflow_case
    pages = []
    for index in range(4):
        stream = io.BytesIO()
        Image.new("RGB", (8, 8), (index + 1, 17, 29)).save(stream, format="PNG")
        pages.append(stream.getvalue())
    loose = _write(case.source, "cover.png", pages[0])
    ordinary = _write(case.source, "chapter/nested/01.png", pages[1])
    metadata = _write(case.source, "chapter/ComicInfo.XML", b"directory metadata")
    zipped = _zip(
        case.source,
        "zipbook.zip",
        {"pages/01.png": pages[2], "readme.txt": b"archive metadata"},
    )
    cbz = _zip(case.source, "cbzbook.cbz", {"pages/01.png": pages[3]})
    before = _snapshot(case.source)
    definition = _definition(
        case,
        "rename",
        *(["upscale", "dedupe", "bind"] if global_barriers else []),
        "upscale",
        "rename",
        *([] if global_barriers else ["convert"]),
    )
    definition.nodes[0].params["include_archives"] = True
    definition.nodes[-1].params["archive_mode"] = "pack"

    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    assert [len(batch) for batch in workflow_upscale_backend.batches] == (
        [4, 4] if global_barriers else [4]
    )
    if not global_barriers:
        sources = [source for source, _ in workflow_upscale_backend.batches[0]]
        common_root = Path(os.path.commonpath(sources))
        assert {source.relative_to(common_root).as_posix() for source in sources} == {
            "cover.png",
            "chapter/nested/000.png",
            "zipbook (zip)/pages/000.png",
            "cbzbook (cbz)/000.png",
        }
    assert result.report_path.read_bytes().startswith(b"\xef\xbb\xbf")
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert len(reader.fieldnames) == 7
        rows = {row["源文件"]: row for row in reader}
    page_sources = [
        loose.as_posix(),
        ordinary.as_posix(),
        f"{zipped.as_posix()}!/pages/01.png",
        f"{cbz.as_posix()}!/pages/01.png",
    ]
    carried = {
        metadata.as_posix(): b"directory metadata",
        f"{zipped.as_posix()}!/readme.txt": b"archive metadata",
    }
    assert set(rows) == set(page_sources) | set(carried)
    destinations = []
    for index, source in enumerate(page_sources):
        row = rows[source]
        destinations.append(row["新文件"])
        if "!/" in row["新文件"]:
            output_archive, member = row["新文件"].split("!/", 1)
            content = _zip_members(Path(output_archive))[member]
        else:
            content = Path(row["新文件"]).read_bytes()
        if not global_barriers:
            assert content.startswith(b"encoded:")
            content = content.removeprefix(b"encoded:")
        with Image.open(io.BytesIO(content)) as image:
            assert image.size == ((32, 32) if global_barriers else (16, 16))
            assert image.getpixel((0, 0)) == (index + 1, 17, 29)
        assert (
            row["状态"]
            == (Status.SUCCEEDED if global_barriers else Status.SIZE_INCREASED).value
        )
    assert len(set(destinations)) == 4
    if not global_barriers:
        assert destinations == [
            (result.output_path / "cover.webp").as_posix(),
            f"{(result.output_path / 'chapter/nested.zip').as_posix()}!/000.webp",
            f"{(result.output_path / 'zipbook.zip').as_posix()}!/pages/000.webp",
            f"{(result.output_path / 'cbzbook.zip').as_posix()}!/000.webp",
        ]
        assert not (result.output_path / f"{case.source.name}.zip").exists()
    for source, expected in carried.items():
        row = rows[source]
        assert row["状态"] == Status.COPIED.value
        if "!/" in row["新文件"]:
            output_archive, member = row["新文件"].split("!/", 1)
            assert _zip_members(Path(output_archive))[member] == expected
        else:
            assert Path(row["新文件"]).read_bytes() == expected
    upscale_node = next(node for node in definition.nodes if node.kind == "upscale")
    upscale = result.node_results[upscale_node.id]
    assert {
        page.file for page in upscale.conversion_results if page.action == "upscale"
    } == {
        str(loose),
        str(ordinary),
        f"{zipped}!/pages/01.png",
        f"{cbz}!/pages/01.png",
    }
    assert list(result.output_path.rglob("*.csv")) == [result.report_path]
    assert not list(case.output.rglob(".koma-workflow-*"))
    assert _snapshot(case.source) == before
    assert not workflow_upscale_backend.active


@pytest.mark.parametrize(
    ("batch_size", "book_count", "byte_window"),
    [(2, 5, False), (64, 33, False), (32, 5, True)],
)
def test_upscale_window_finishes_output_before_loading_next_books(
    workflow_case,
    workflow_upscale_backend,
    monkeypatch,
    batch_size,
    book_count,
    byte_window,
):
    from koma.core.workflow import execution
    from koma.core.workflow.input import InputLoader
    from koma.core.workflow.storage import UPSCALE_WINDOW_UNITS

    case = workflow_case
    for index in range(book_count):
        if index % 2:
            _zip(case.source, f"book{index}.cbz", {"01.png": _rgb_page_bytes()})
        else:
            _write(case.source, f"book{index}/01.png", _rgb_page_bytes())
    before = _snapshot(case.source)
    definition = _definition(case, "rename", "upscale", "rename")
    definition.nodes[0].params["include_archives"] = True
    definition.nodes[-1].params["archive_mode"] = "pack"
    # 凑页阈值大于单元窗口时，仍须先完成这一窗，CLI 也不能超过 32 页。
    monkeypatch.setattr(execution, "CLI_BATCH_SIZE", batch_size)
    window = min(batch_size, UPSCALE_WINDOW_UNITS)
    if byte_window:
        monkeypatch.setattr(
            execution, "UPSCALE_WINDOW_BYTES", 2 * len(_rgb_page_bytes())
        )
        window = 2
    materialize = InputLoader.materialize
    loaded = []

    def inspect(loader, unit, target):
        if loaded and len(loaded) % window == 0:
            work = target.parents[4]
            for previous in loaded[-window:]:
                name = Path(previous).stem
                prepared = list(work.rglob(f"{name}.zip"))
                assert len(prepared) == 1
                members = _zip_members(prepared[0])
                assert set(members) == {"000.png"}
                with Image.open(io.BytesIO(members["000.png"])) as image:
                    assert image.size == (16, 16)
                directory = f"{name} (cbz)" if previous.endswith(".cbz") else name
                assert not list(work.rglob(f"{directory}/*.png"))
            assert sum(map(len, workflow_upscale_backend.batches)) == len(loaded)
        dataset = materialize(loader, unit, target)
        loaded.append(unit.relative)
        return dataset

    monkeypatch.setattr(InputLoader, "materialize", inspect)
    result, _ = _run(case, definition)

    assert result.status == "succeeded", result.issues
    assert len(loaded) == book_count
    expected_sizes = [window] * (book_count // window)
    if book_count % window:
        expected_sizes.append(book_count % window)
    assert [len(batch) for batch in workflow_upscale_backend.batches] == expected_sizes
    assert all(len(batch) <= 32 for batch in workflow_upscale_backend.batches)
    for index in range(book_count):
        assert set(_zip_members(result.output_path / f"book{index}.zip")) == {"000.png"}
    assert list(result.output_path.rglob("*.csv")) == [result.report_path]
    assert not list(case.output.rglob(".koma-workflow-*"))
    assert _snapshot(case.source) == before


def test_upscale_copies_none_pages_and_retains_unsupported_warning(
    workflow_case, workflow_upscale_backend
):
    case = workflow_case
    colored = _write(case.source, "pages/color.png", _rgb_page_bytes())
    broken = _write(case.source, "pages/broken.png", b"broken image")
    definition = _definition(case, "upscale")
    definition.nodes[1].params["color_model"] = "none"
    result, _ = _run(case, definition)
    assert result.status == "succeeded", result.issues
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["源文件"]: row for row in csv.DictReader(stream)}
    assert rows[colored.as_posix()]["状态"] == Status.COPIED.value
    assert rows[broken.as_posix()]["状态"] == Status.WARNING.value
    assert rows[broken.as_posix()]["信息"]
    assert (result.output_path / "pages/color.png").read_bytes() == colored.read_bytes()
    assert (result.output_path / "pages/broken.png").read_bytes() == broken.read_bytes()
    assert not workflow_upscale_backend.processed


@pytest.mark.parametrize(
    "outcome", ["cancel_during_batch", "cancel_after_node", "failure"]
)
def test_upscale_interruption_keeps_original_identity_and_never_publishes_shared_batch(
    workflow_case, workflow_upscale_backend, monkeypatch, outcome
):
    from koma.core.upscale.engine import UpscaleEngine
    from koma.core.workflow.nodes import NodeExecutor

    if outcome == "cancel_after_node":
        record_result = NodeExecutor._node_result

        def cancel_after_result(executor, result):
            recorded = record_result(executor, result)
            executor.control.cancel()
            return recorded

        monkeypatch.setattr(NodeExecutor, "_node_result", cancel_after_result)

    case = workflow_case
    loose = _write(case.source, "cover.png", _rgb_page_bytes())
    ordinary = _write(case.source, "a/01.png", _rgb_page_bytes())
    archive = _zip(
        case.source,
        "book.cbz",
        {
            "01.png": _rgb_page_bytes(),
            "02.png": _rgb_page_bytes(),
        },
    )
    before = _snapshot(case.source)
    definition = _definition(case, "upscale")
    definition.nodes[0].params["include_archives"] = True
    expected_sources = {
        str(loose),
        str(ordinary),
        f"{archive}!/01.png",
        f"{archive}!/02.png",
    }
    if outcome == "failure":
        process = UpscaleEngine.process

        def fail_last(engine, *args, **kwargs):
            if len(workflow_upscale_backend.processed) == 3:
                raise OSError(errno.ENOSPC, "injected shared batch failure")
            return process(engine, *args, **kwargs)

        monkeypatch.setattr(UpscaleEngine, "process", fail_last)

    received = 0

    def cancel(event, control):
        nonlocal received
        if event.kind == "upscale_page":
            received += 1
            if outcome == "cancel_during_batch" and received == 3:
                control.cancel()

    result, _ = _run(case, definition, cancel)
    expected_status = "failed" if outcome == "failure" else "cancelled"
    assert result.status == expected_status and result.output_path is None
    if outcome == "failure":
        _assert_recovery(result)
        assert list(result.recovery_path.rglob("*.png"))
    else:
        assert result.recovery_path is None
        assert not list(case.output.rglob(".work"))
        assert not Path(definition.nodes[-1].params["output_dir"]).exists()
    assert _snapshot(case.source) == before
    assert [len(batch) for batch in workflow_upscale_backend.batches] == [4]
    upscale = result.node_results[definition.nodes[1].id]
    assert upscale.status == expected_status and upscale.conversion_results
    reported_sources = {str(page.file) for page in upscale.conversion_results}
    assert reported_sources <= expected_sources
    assert str(ordinary) in reported_sources
    assert any(source.startswith(f"{archive}!/") for source in reported_sources)
    assert all(page.action == "upscale" for page in upscale.conversion_results)
    if outcome == "cancel_after_node":
        assert reported_sources == expected_sources
        assert {
            (change.old_path, change.source_member) for change in upscale.path_changes
        } == {(loose, None), (ordinary, None), (archive, "01.png"), (archive, "02.png")}
    else:
        assert not upscale.path_changes
        assert all(page.output_path is None for page in upscale.conversion_results)
    if outcome == "failure":
        with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert {row["源文件"] for row in rows} == {
            source.replace("\\", "/") for source in expected_sources
        }
        assert all(not row["新文件"] for row in rows)
    else:
        assert not result.report_path.exists()
    assert not workflow_upscale_backend.active


def test_upscale_denoise_applies_to_workflow_preflight_and_output(
    workflow_case, workflow_upscale_backend
):
    case = workflow_case
    _write(case.source, "color.png", _rgb_page_bytes())
    Image.new("L", (8, 8), 42).save(case.source / "bw.png")
    definition = _definition(case, "upscale")
    definition.nodes[1].params.update(
        bw_model="waifu2x",
        color_model="waifu2x",
        bw_denoise_level=1,
        color_denoise_level=2,
    )
    result, _ = _run(case, definition)
    assert result.status == "succeeded", result.issues
    expected = [("waifu2x", 1), ("waifu2x", 2)]
    assert workflow_upscale_backend.prepared_levels[:2] == expected
    assert workflow_upscale_backend.levels == expected


@pytest.mark.parametrize(
    ("model_id", "network", "scale", "expected_network"),
    [
        ("illustrationjanai-detail", "span_s", 2, "span_s"),
        ("illustrationjanai-detail", "fdat_xl", 4, "fdat_xl"),
    ],
)
def test_upscale_network_uses_same_selected_model_and_auto_device(
    workflow_case, workflow_upscale_backend, model_id, network, scale, expected_network
):
    case = workflow_case
    page = _write(case.source, "color.png", _rgb_page_bytes())
    before = page.read_bytes()
    definition = _definition(case, "upscale")
    definition.nodes[1].params.update(
        color_model=model_id,
        color_network=network,
        scale=scale,
    )
    result, _ = _run(case, definition)
    assert result.status == "succeeded", result.issues
    assert workflow_upscale_backend.networks == [(model_id, expected_network, "auto")]
    assert all(
        device == "auto" for _, _, device, _ in workflow_upscale_backend.prepared
    )
    with Image.open(result.output_path / "color.png") as image:
        assert image.size == (8 * scale, 8 * scale)
    assert page.read_bytes() == before


def test_upscale_rejects_scale_network_mismatch_before_copying_source(
    workflow_case, workflow_upscale_backend, monkeypatch
):
    from koma.core.workflow.input import InputLoader

    case = workflow_case
    _write(case.source, "1.png", _rgb_page_bytes())
    definition = _definition(case, "upscale")
    definition.nodes[1].params.update(color_network="span_s", scale=4)
    copied = []
    monkeypatch.setattr(InputLoader, "materialize", lambda *_: copied.append(True))
    result, _ = _run(case, definition)
    assert result.status == "failed" and not copied and not case.output.exists()
    assert result.issues[0].path == "color_model"
    assert "span_s" in result.issues[0].message
    assert not workflow_upscale_backend.active
