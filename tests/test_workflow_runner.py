import errno
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from koma.core.archive import ArchiveHandler
from koma.core.command_generator import CommandGenerator
from koma.core.converter import ConversionResult, Converter, Status
from koma.core.task import ReviewDecision, TaskControl
from koma.core.workflow import runner as runner_module
from koma.core.workflow.model import new_definition, new_node, to_dict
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
    definition.nodes[-1].params["parent_dir"] = str(case.output)
    for index, kind in enumerate(kinds, 1):
        node = new_node(kind, case.config)
        if kind == "scan_clean":
            node.params.update(
                enable_ad_scan=False,
                enable_custom_ad_scan=False,
                enable_archive_scan=False,
            )
        elif kind == "convert":
            node.params.update(format="webp", max_workers=1)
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


def _record(result):
    return json.loads(result.report_path.read_text(encoding="utf-8"))


def _assert_no_publication(case, result, before):
    assert result.status in {"failed", "partial", "cancelled"}
    assert result.output_path is None
    assert not list(case.output.glob("koma-run-*/result"))
    assert _snapshot(case.source) == before


def _assert_recovery(result):
    assert result.recovery_path is not None
    assert result.recovery_path.is_dir()
    record = _record(result)
    assert record["recovery_path"] is not None
    assert not Path(record["recovery_path"]).is_absolute()
    assert Path(record["run_dir"]) / record["recovery_path"] == result.recovery_path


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

    def encode(converter, source_path, *, control=None):
        if control is not None:
            control.checkpoint()
        target = converter._target_path(source_path, convert=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        content = b"encoded:" + source_path.read_bytes()
        target.write_bytes(content)
        return ConversionResult(
            file=source_path,
            in_size=source_path.stat().st_size,
            out_size=len(content),
            status=Status.SUCCESS,
            output_path=target.absolute(),
        )

    monkeypatch.setattr(Converter, "_convert_worker", encode)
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
    definition.nodes[1].params["cleanup_policy"] = "auto"
    definition.nodes[2].params["export_csv"] = True

    result, events = _run(case, definition)

    assert result.status == "succeeded"
    assert result.output_path is not None
    chapter = result.output_path / "第01话"
    assert (chapter / "000.webp").read_bytes() == b"encoded:second page"
    assert (chapter / "001.webp").read_bytes() == b"encoded:tenth page"
    assert (chapter / "ComicInfo.xml").read_bytes() == b"<ComicInfo />"
    assert (chapter / "readme.txt").read_bytes() == b"retained metadata"
    assert not (chapter / "junk.url").exists()
    assert not list(result.output_path.rglob("*.png"))
    assert not list(result.output_path.rglob("*.csv"))
    assert not list(result.output_path.rglob("run.json"))
    assert _snapshot(case.source) == before
    assert not any(event.kind == "review" for event in events)
    record = _record(result)
    run_dir = Path(record["run_dir"])
    assert not (run_dir / ".work").exists()
    reports = list((run_dir / "reports").rglob("*.csv"))
    assert len(reports) == 2
    assert {path.parent.name for path in reports} == {
        definition.nodes[2].id,
        definition.nodes[3].id,
    }


def test_conversion_without_cleanup_carries_every_unconverted_file(workflow_case):
    case = workflow_case
    _write(case.source, "pages/1.png", b"image")
    retained = {
        "ComicInfo.xml": b"xml",
        "readme.txt": b"readme",
        "junk.url": b"not explicitly selected",
        "Thumbs.db": b"not implicitly removed",
        "__MACOSX/._page": b"opaque metadata",
        "book.pdf": b"document",
        "nested/book.zip": b"opaque archive",
    }
    for name, content in retained.items():
        _write(case.source, name, content)
    before = _snapshot(case.source)

    result, _ = _run(case, _definition(case, "convert"))

    assert result.status == "succeeded"
    assert (result.output_path / "pages/1.webp").read_bytes() == b"encoded:image"
    for name, content in retained.items():
        assert (result.output_path / name).read_bytes() == content
    assert not (result.output_path / "pages/1.png").exists()
    assert _snapshot(case.source) == before


def test_saved_settings_not_later_global_defaults_control_run(workflow_case):
    case = workflow_case
    _write(case.source, "1.png", b"image")
    _write(case.source, "retain.url", b"saved whitelist")
    case.config.extensions.misc_whitelist.add("retain.url")
    definition = _definition(case, "scan_clean", "convert")
    definition.nodes[1].params["cleanup_policy"] = "auto"
    case.config.extensions.misc_whitelist.clear()
    case.config.extensions.convert.clear()
    case.config.scanner.enable_ad_scan = True

    result, _ = _run(case, definition)

    assert result.status == "succeeded"
    assert (result.output_path / "1.webp").read_bytes() == b"encoded:image"
    assert (result.output_path / "retain.url").read_bytes() == b"saved whitelist"


@pytest.mark.parametrize("relation", ["same", "inside_input", "contains_input"])
def test_validate_rejects_input_output_ancestor_overlap_without_writes(
    workflow_case, relation
):
    case = workflow_case
    _write(case.source, "1.png")
    definition = _definition(case)
    target = {
        "same": case.source,
        "inside_input": case.source / "new results",
        "contains_input": case.source.parent,
    }[relation]
    definition.nodes[-1].params["parent_dir"] = str(target)
    before = _snapshot(case.source)

    issues = case.runner.validate(definition)

    assert issues
    assert any(
        issue.node_id in {definition.nodes[0].id, definition.nodes[-1].id}
        for issue in issues
    )
    assert _snapshot(case.source) == before
    assert not case.config.config_dir.exists()
    assert not list(case.source.parent.rglob("koma-run-*"))


@pytest.mark.parametrize("invalid", ["missing", "empty", "file"])
def test_validate_requires_existing_nonempty_input_folder(workflow_case, invalid):
    case = workflow_case
    definition = _definition(case)
    if invalid == "missing":
        definition.nodes[0].params["path"] = str(case.source / "missing")
    elif invalid == "file":
        file_path = _write(case.source, "not-directory.png")
        definition.nodes[0].params["path"] = str(file_path)

    issues = case.runner.validate(definition)

    assert any(issue.node_id == definition.nodes[0].id for issue in issues)
    assert not case.output.exists()
    assert not case.config.config_dir.exists()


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
        ("rename", {"start_index": -1}, "start_index"),
        ("rename", {"pack_format": "exe"}, "pack_format"),
        ("convert", {"quality": 0}, "quality"),
        ("convert", {"custom_ext": "../escape"}, "custom_ext"),
        ("dedupe", {"threshold": 100}, "threshold"),
        ("bind", {"start_index": -1}, "start_index"),
        ("scan_clean", {"enable_custom_ad_scan": True}, "custom_ad_dir"),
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


def test_validate_accepts_safe_encoding_arguments_without_running_workers(
    workflow_case, monkeypatch
):
    case = workflow_case
    _write(case.source, "1.png")
    definition = _definition(case, "convert")
    # 白名单只有显式编码键，不能把独立页接受的任意参数带入工作流。
    definition.nodes[1].params["custom_params"] = (
        "-c:v libwebp -q:v 80 -threads 2 -lossless 0"
    )
    definition.nodes[1].params["custom_ext"] = ".webp"

    def forbid(*_args, **_kwargs):
        pytest.fail("纯验证不应初始化图像检测或复制文件")

    monkeypatch.setattr("koma.core.operations.ImageProcessor", forbid)
    monkeypatch.setattr(runner_module.shutil, "copy2", forbid)

    assert case.runner.validate(definition) == []
    assert not case.output.exists()
    assert not case.config.config_dir.exists()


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
    original_copy = runner_module.shutil.copy2
    changed = False

    def copy(source, destination, *args, **kwargs):
        nonlocal changed
        if Path(source).is_relative_to(case.source):
            if failure == "disk_full":
                raise OSError(errno.ENOSPC, "injected disk full")
            if failure == "unreadable":
                raise PermissionError(errno.EACCES, "injected unreadable source")
        result = original_copy(source, destination, *args, **kwargs)
        if Path(source) == page and failure == "changed_source":
            page.write_bytes(b"external concurrent replacement, different length")
            changed = True
        return result

    before = _snapshot(case.source)
    monkeypatch.setattr(runner_module.shutil, "copy2", copy)

    result, _ = _run(case, _definition(case))

    assert result.status in {"failed", "partial"}
    assert result.output_path is None
    assert result.issues
    assert not list(case.output.glob("koma-run-*/result"))
    if failure == "changed_source":
        assert changed
        assert page.read_bytes() == b"external concurrent replacement, different length"
        assert (case.source / "second.png").read_bytes() == b"second source"
    else:
        assert _snapshot(case.source) == before
    _assert_recovery(result)


def test_disk_space_preflight_stops_before_source_copy(workflow_case, monkeypatch):
    case = workflow_case
    _write(case.source, "page.png")
    before = _snapshot(case.source)
    monkeypatch.setattr(
        runner_module.shutil,
        "disk_usage",
        lambda _path: shutil._ntuple_diskusage(1024, 1024, 0),
    )
    original_copy = runner_module.shutil.copy2
    copied = []

    def copy(source, destination, *args, **kwargs):
        copied.append(Path(source))
        return original_copy(source, destination, *args, **kwargs)

    monkeypatch.setattr(runner_module.shutil, "copy2", copy)

    result, _ = _run(case, _definition(case))

    _assert_no_publication(case, result, before)
    assert not any(path.is_relative_to(case.source) for path in copied)


@pytest.mark.parametrize("failure", ["second_page", "report", "encoding_enospc"])
def test_conversion_partial_or_report_failure_stops_later_nodes(
    workflow_case, monkeypatch, failure
):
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
                status=Status.ERROR,
                error=(
                    "injected second page failure"
                    if failure == "second_page"
                    else "[Errno 28] No space left on device"
                ),
            )
        return case.encode(converter, path, control=control)

    monkeypatch.setattr(Converter, "_convert_worker", encode)
    if failure == "report":

        def fail_report(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "injected report failure")

        monkeypatch.setattr(Converter, "_generate_report", fail_report)

    result, _ = _run(case, definition)

    _assert_no_publication(case, result, before)
    assert result.node_results[definition.nodes[1].id].status == "partial"
    assert result.issues
    _assert_recovery(result)
    record = _record(result)
    assert record["nodes"][2]["status"] == "skipped"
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


@pytest.mark.parametrize("action", ["skip", "apply", "cancel"])
def test_manual_cleanup_immediate_answer_is_registered_before_event(
    workflow_case, action
):
    case = workflow_case
    _write(case.source, "page.png", b"image")
    _write(case.source, "junk.url", b"selected only on apply")
    _write(case.source, "Thumbs.db", b"unselected even on apply")
    before = _snapshot(case.source)
    definition = _definition(case, "scan_clean")
    requests = []

    def answer(event, control):
        if event.kind != "review":
            return
        request = event.payload
        requests.append(request)
        selected = (
            tuple(
                candidate.id
                for candidate in request.candidates
                if candidate.path.name == "junk.url"
            )
            if action == "apply"
            else ()
        )
        control.resolve_review(request.id, ReviewDecision(action, selected))
        with pytest.raises(ValueError):
            control.resolve_review(request.id, ReviewDecision("skip"))

    result, _ = _run(case, definition, answer)

    assert len(requests) == 1
    if action == "cancel":
        assert result.status == "cancelled"
        _assert_no_publication(case, result, before)
        _assert_recovery(result)
    else:
        assert result.status == "succeeded"
        assert (result.output_path / "page.png").read_bytes() == b"image"
        assert (
            result.output_path / "Thumbs.db"
        ).read_bytes() == b"unselected even on apply"
        assert (result.output_path / "junk.url").exists() is (action == "skip")
    assert _snapshot(case.source) == before


def test_cancel_after_review_answer_before_consumption_wins(workflow_case):
    case = workflow_case
    _write(case.source, "page.png")
    _write(case.source, "junk.url")
    before = _snapshot(case.source)
    reviews = []

    def answer_then_cancel(event, control):
        if event.kind == "review":
            reviews.append(event.payload)
            control.resolve_review(
                event.payload.id,
                ReviewDecision("apply", tuple(c.id for c in event.payload.candidates)),
            )
            control.cancel()

    result, _ = _run(case, _definition(case, "scan_clean"), answer_then_cancel)

    assert len(reviews) == 1
    assert result.status == "cancelled"
    _assert_no_publication(case, result, before)
    _assert_recovery(result)
    assert list(result.recovery_path.rglob("junk.url"))


@pytest.mark.parametrize("pack_format", ["zip", "cbz"])
def test_archive_review_preserves_unselected_members_and_removes_old_copy(
    workflow_case, pack_format
):
    case = workflow_case
    members = {
        "pages/1.png": b"page one",
        "pages/2.png": b"page two",
        "pages/delete.url": b"selected junk",
        "Thumbs.db": b"unselected system junk",
        "__MACOSX/._1.png": b"unselected resource fork",
        "pages/keep.url": b"unselected unsupported member",
        "ComicInfo.xml": b"metadata",
    }
    _zip(case.source, "第01话/book.zip", members)
    _zip(case.source, "第02话/book.zip", {"pages/1.png": b"different page"})
    before = _snapshot(case.source)
    definition = _definition(case, "scan_clean")
    definition.nodes[1].params.update(enable_archive_scan=True, pack_format=pack_format)
    reviewed = []

    def answer(event, control):
        if event.kind == "review":
            reviewed.append(event.payload)
            selected = tuple(
                candidate.id
                for candidate in event.payload.candidates
                if candidate.member_path == "pages/delete.url"
            )
            assert len(selected) == 1
            control.resolve_review(event.payload.id, ReviewDecision("apply", selected))

    result, _ = _run(case, definition, answer)

    assert result.status == "succeeded"
    assert len(reviewed) == 1
    archives = list((result.output_path / "第01话").iterdir())
    assert len(archives) == 1
    assert archives[0].suffix == f".{pack_format}"
    assert _zip_members(archives[0]) == {
        name: content for name, content in members.items() if name != "pages/delete.url"
    }
    assert _zip_members(result.output_path / "第02话/book.zip") == {
        "pages/1.png": b"different page"
    }
    assert _snapshot(case.source) == before


def test_archive_cleanup_unpack_publishes_directory_without_original_copy(
    workflow_case,
):
    case = workflow_case
    _zip(case.source, "book.zip", {"pages/1.png": b"image", "junk.url": b"junk"})
    before = _snapshot(case.source)
    definition = _definition(case, "scan_clean")
    definition.nodes[1].params.update(
        enable_archive_scan=True, repack=False, cleanup_policy="auto"
    )

    result, _ = _run(case, definition)

    assert result.status == "succeeded"
    assert not list(result.output_path.rglob("*.zip"))
    assert (result.output_path / "book/pages/1.png").read_bytes() == b"image"
    assert not list(result.output_path.rglob("junk.url"))
    assert _snapshot(case.source) == before


def test_archive_pack_false_stops_chain_preserving_source_and_recovery(
    workflow_case, monkeypatch
):
    case = workflow_case
    archive = _zip(
        case.source, "book.zip", {"pages/1.png": b"image", "junk.url": b"junk"}
    )
    before = _snapshot(case.source)
    definition = _definition(case, "scan_clean", "rename")
    definition.nodes[1].params.update(enable_archive_scan=True, cleanup_policy="auto")
    monkeypatch.setattr(ArchiveHandler, "pack", lambda *_args, **_kwargs: False)

    result, _ = _run(case, definition)

    _assert_no_publication(case, result, before)
    _assert_recovery(result)
    assert _record(result)["nodes"][2]["status"] == "skipped"
    assert _zip_members(archive)["junk.url"] == b"junk"


@pytest.mark.parametrize("mode", ["preserve", "extract"])
def test_input_archive_mode_controls_conversion_without_recursive_expansion(
    workflow_case, mode
):
    case = workflow_case
    nested = _zip(case.source, "inner.zip", {"2.png": b"inner page"}).read_bytes()
    (case.source / "inner.zip").unlink()
    members = {
        "pages/1.png": b"outer page",
        "pages/inner.zip": nested,
        "ComicInfo.xml": b"xml",
    }
    archive = _zip(case.source, "book.zip", members)
    original_archive = archive.read_bytes()
    _write(case.source, "book/occupied.txt", b"existing folder")
    before = _snapshot(case.source)
    definition = _definition(case, "convert")
    definition.nodes[0].params["archive_mode"] = mode

    result, _ = _run(case, definition)

    assert result.status == "succeeded"
    assert (result.output_path / "book/occupied.txt").read_bytes() == b"existing folder"
    if mode == "preserve":
        assert (result.output_path / "book.zip").read_bytes() == original_archive
        assert not list(result.output_path.rglob("*.webp"))
    else:
        assert not (result.output_path / "book.zip").exists()
        extracted = result.output_path / "book__archive_1"
        assert (extracted / "pages/1.webp").read_bytes() == b"encoded:outer page"
        assert (extracted / "pages/inner.zip").read_bytes() == nested
        assert (extracted / "ComicInfo.xml").read_bytes() == b"xml"
        assert not list(extracted.rglob("2.webp"))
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
    definition.nodes[3].params["policy"] = "keep_newest"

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
    definition.nodes[1].params["policy"] = "keep_newest"

    result, _ = _run(case, definition)

    assert result.status == "succeeded"
    assert (result.output_path / "a/同名作品/1.png").read_bytes() == b"a"
    assert not (result.output_path / "m/同名作品").exists()
    assert not (result.output_path / "z/同名作品").exists()
    assert _snapshot(case.source) == before


@pytest.mark.parametrize("action", ["skip", "apply", "cancel"])
def test_manual_dedupe_uses_review_selection_and_never_changes_source(
    workflow_case, action
):
    case = workflow_case
    _write(case.source, "a/同名作品/1.png", b"first")
    _write(case.source, "b/同名作品/1.png", b"second")
    before = _snapshot(case.source)
    reviewed = []

    def answer(event, control):
        if event.kind == "review":
            reviewed.append(event.payload)
            selected = (
                tuple(
                    candidate.id
                    for candidate in event.payload.candidates
                    if "a" in candidate.path.parts
                )
                if action == "apply"
                else ()
            )
            control.resolve_review(event.payload.id, ReviewDecision(action, selected))

    result, _ = _run(case, _definition(case, "dedupe"), answer)

    assert len(reviewed) == 1
    if action == "cancel":
        assert result.status == "cancelled"
        _assert_no_publication(case, result, before)
    else:
        assert result.status == "succeeded"
        assert (result.output_path / "b/同名作品/1.png").read_bytes() == b"second"
        assert (result.output_path / "a/同名作品").exists() is (action == "skip")
    assert _snapshot(case.source) == before


def test_bind_default_inputs_cover_nested_pages_once_and_are_image_only(workflow_case):
    case = workflow_case
    _write(case.source, "第02话/10.png", b"page ten")
    _write(case.source, "第02话/2.png", b"page two")
    _zip(case.source, "第03话.zip", {"pages/1.png": b"archive page"})
    _write(case.source, "ComicInfo.xml", b"discarded by image-only bind")
    before = _snapshot(case.source)

    result, _ = _run(case, _definition(case, "bind"))

    assert result.status == "succeeded"
    assert {path.name for path in result.output_path.iterdir()} == {
        "000.png",
        "001.png",
        "002.png",
    }
    assert (result.output_path / "000.png").read_bytes() == b"page two"
    assert (result.output_path / "001.png").read_bytes() == b"page ten"
    assert (result.output_path / "002.png").read_bytes() == b"archive page"
    assert _snapshot(case.source) == before


def test_bind_without_images_fails_without_empty_result(workflow_case):
    case = workflow_case
    _write(case.source, "ComicInfo.xml", b"metadata only")
    before = _snapshot(case.source)

    result, _ = _run(case, _definition(case, "bind"))

    _assert_no_publication(case, result, before)
    assert result.issues


@pytest.mark.parametrize(
    "items",
    [
        ["missing"],
        ["chapter", "chapter/1.png"],
        ["chapter", "chapter"],
        [".", "chapter"],
    ],
)
def test_bind_explicit_missing_or_overlapping_inputs_fail(workflow_case, items):
    case = workflow_case
    _write(case.source, "chapter/1.png")
    before = _snapshot(case.source)
    definition = _definition(case, "bind")
    definition.nodes[1].params["items"] = items

    result, _ = _run(case, definition)

    _assert_no_publication(case, result, before)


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


def test_cancellation_after_publishing_records_before_commit_has_no_result(
    workflow_case, monkeypatch
):
    case = workflow_case
    _write(case.source, "1.png")
    before = _snapshot(case.source)
    control = TaskControl("cancel-before-commit", lambda _event: None)
    write_record = case.runner._write_record
    cancelled = []

    def write_then_cancel(record):
        write_record(record)
        if record["status"] == "publishing":
            cancelled.append(True)
            control.cancel()

    monkeypatch.setattr(case.runner, "_write_record", write_then_cancel)

    result = case.runner.run(_definition(case), control=control, emit=lambda _e: None)

    assert cancelled
    assert result.status == "cancelled"
    _assert_no_publication(case, result, before)
    _assert_recovery(result)


def test_late_cancel_after_real_publication_keeps_success(workflow_case, monkeypatch):
    case = workflow_case
    _write(case.source, "1.png", b"committed")
    before = _snapshot(case.source)
    publish = runner_module.publish_directory_no_replace
    control = TaskControl("cancel-after-commit", lambda _event: None)
    committed = []

    def publish_then_cancel(source, target):
        publish(source, target)
        if Path(target).name == "result":
            assert (Path(target) / "1.png").read_bytes() == b"committed"
            committed.append(Path(target))
            control.cancel()

    monkeypatch.setattr(
        runner_module, "publish_directory_no_replace", publish_then_cancel
    )

    result = case.runner.run(_definition(case), control=control, emit=lambda _e: None)

    assert committed == [result.output_path]
    assert result.status == "succeeded"
    assert (result.output_path / "1.png").read_bytes() == b"committed"
    assert _record(result)["status"] == "succeeded"
    assert _snapshot(case.source) == before


def test_preexisting_empty_result_is_not_replaced_or_merged(workflow_case, monkeypatch):
    case = workflow_case
    _write(case.source, "1.png")
    before = _snapshot(case.source)
    publish = runner_module.publish_directory_no_replace
    occupied = []

    def occupy_before_publication(source, target):
        target = Path(target)
        if target.name == "result":
            target.mkdir()
            occupied.append((target, target.stat().st_ino))
        publish(source, target)

    monkeypatch.setattr(
        runner_module, "publish_directory_no_replace", occupy_before_publication
    )

    result, _ = _run(case, _definition(case))

    assert result.status in {"failed", "partial"}
    assert result.output_path is None
    assert len(occupied) == 1
    target, inode = occupied[0]
    assert target.stat().st_ino == inode
    assert list(target.iterdir()) == []
    assert _snapshot(case.source) == before
    _assert_recovery(result)
    assert list(result.recovery_path.rglob("1.png"))


@pytest.mark.parametrize("when", ["initial", "publishing", "succeeded"])
def test_record_write_failure_never_hides_actual_commit(
    workflow_case, monkeypatch, when
):
    case = workflow_case
    _write(case.source, "1.png", b"actual source")
    before = _snapshot(case.source)
    definition = _definition(case)
    write_record = case.runner._write_record
    attempts = []
    copied = []
    original_copy = runner_module.shutil.copy2

    def fail_record(record):
        attempts.append(record["status"])
        if when == "initial" or record["status"] == when:
            raise OSError(errno.ENOSPC, f"injected {when} record failure")
        write_record(record)

    def copy(source, destination, *args, **kwargs):
        copied.append(Path(source))
        return original_copy(source, destination, *args, **kwargs)

    monkeypatch.setattr(case.runner, "_write_record", fail_record)
    monkeypatch.setattr(runner_module.shutil, "copy2", copy)

    result, _ = _run(case, definition)

    assert attempts
    assert result.issues
    assert _snapshot(case.source) == before
    if when == "succeeded":
        assert result.status == "partial"
        assert result.output_path is not None
        assert (result.output_path / "1.png").read_bytes() == b"actual source"
    else:
        _assert_no_publication(case, result, before)
        if when == "initial":
            assert not any(path.is_relative_to(case.source) for path in copied)
        else:
            _assert_recovery(result)


def test_run_records_are_complete_relative_and_agree_between_locations(workflow_case):
    case = workflow_case
    _write(case.source, "1.png")
    definition = _definition(case, "rename")
    definition.nodes[1].params["export_csv"] = True

    result, _ = _run(case, definition)

    assert result.status == "succeeded"
    local = _record(result)
    history_path = case.config.config_dir / "runs" / f"{result.run_id}.json"
    assert json.loads(history_path.read_text(encoding="utf-8")) == local
    assert set(local) == {
        "schema_version",
        "run_id",
        "workflow_id",
        "definition",
        "source_path",
        "run_dir",
        "status",
        "started_at",
        "ended_at",
        "current_node_id",
        "nodes",
        "output_path",
        "recovery_path",
        "issues",
    }
    assert local["schema_version"] == 1
    assert local["workflow_id"] == definition.id
    assert local["definition"] == to_dict(definition)
    assert local["source_path"] == str(case.source.resolve())
    assert Path(local["run_dir"]).is_absolute()
    assert local["output_path"] == "result"
    assert Path(local["run_dir"]) / local["output_path"] == result.output_path
    assert local["started_at"].endswith(("Z", "+00:00"))
    assert local["ended_at"].endswith(("Z", "+00:00"))
    assert [node["id"] for node in local["nodes"]] == [
        node.id for node in definition.nodes
    ]
    assert all(node["status"] == "succeeded" for node in local["nodes"])
    for node in local["nodes"]:
        assert set(node) == {
            "id",
            "kind",
            "params",
            "status",
            "counts",
            "issues",
            "report_paths",
            "path_changes",
        }
        for report_path in node["report_paths"]:
            assert not Path(report_path).is_absolute()
            assert (Path(local["run_dir"]) / report_path).is_file()
        for change in node["path_changes"]:
            assert not Path(change["old_path"]).is_absolute()
            assert not Path(change["new_path"]).is_absolute()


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
    publish = runner_module.publish_directory_no_replace
    identities = []

    def inspect_copy(source, target):
        if Path(target).name == "result":
            copied = Path(source) / "page.png"
            identities.append((copied.stat().st_dev, copied.stat().st_ino))
            assert not copied.samefile(original)
        publish(source, target)

    monkeypatch.setattr(runner_module, "publish_directory_no_replace", inspect_copy)

    result, _ = _run(case, _definition(case))

    assert result.status == "succeeded"
    assert len(identities) == 1
    assert not result.output_path.joinpath("page.png").samefile(original)
    assert _snapshot(case.source) == before


def test_extracted_archive_origin_time_survives_rename_and_conversion(workflow_case):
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
    definition.nodes[0].params["archive_mode"] = "extract"
    definition.nodes[3].params["policy"] = "keep_newest"

    result, _ = _run(case, definition)

    assert result.status == "succeeded"
    assert (
        result.output_path / "a/同名作品/pages/000.webp"
    ).read_bytes() == b"encoded:a"
    assert not (result.output_path / "b/同名作品/pages").exists()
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

    def answer(event, control):
        if event.kind == "review":
            selected = tuple(
                candidate.id
                for candidate in event.payload.candidates
                if "a" in candidate.path.parts
            )
            control.resolve_review(event.payload.id, ReviewDecision("apply", selected))

    result, _ = _run(case, definition, answer)

    _assert_no_publication(case, result, before)
    assert len(attempts) == 1
    assert attempts[0].joinpath("1.png").read_bytes() == b"first"
    assert result.issues
    assert _record(result)["nodes"][2]["status"] == "skipped"
    _assert_recovery(result)


def test_manual_dedupe_cannot_remove_every_survivor(workflow_case):
    case = workflow_case
    _write(case.source, "a/同名作品/1.png", b"first")
    _write(case.source, "b/同名作品/1.png", b"second")
    before = _snapshot(case.source)

    def select_all(event, control):
        if event.kind == "review":
            control.resolve_review(
                event.payload.id,
                ReviewDecision("apply", tuple(c.id for c in event.payload.candidates)),
            )

    result, _ = _run(case, _definition(case, "dedupe"), select_all)

    assert result.status == "succeeded"
    assert (result.output_path / "a/同名作品/1.png").read_bytes() == b"first"
    assert (result.output_path / "b/同名作品/1.png").read_bytes() == b"second"
    assert result.node_results[
        next(
            node["id"] for node in _record(result)["nodes"] if node["kind"] == "dedupe"
        )
    ].issues
    assert _snapshot(case.source) == before


def test_bind_explicit_directory_is_shallow_and_uses_list_order(workflow_case):
    case = workflow_case
    _write(case.source, "chapter/1.png", b"top level")
    _write(case.source, "chapter/deep/2.png", b"not selected recursively")
    _write(case.source, "last.png", b"explicit first")
    before = _snapshot(case.source)
    definition = _definition(case, "bind")
    definition.nodes[1].params["items"] = ["last.png", "chapter"]

    result, _ = _run(case, definition)

    assert result.status == "succeeded"
    assert (result.output_path / "000.png").read_bytes() == b"explicit first"
    assert (result.output_path / "001.png").read_bytes() == b"top level"
    assert len(list(result.output_path.iterdir())) == 2
    assert _snapshot(case.source) == before


def test_replaced_run_directory_entity_is_never_published_into(
    workflow_case, monkeypatch
):
    case = workflow_case
    _write(case.source, "1.png", b"source")
    before = _snapshot(case.source)
    writer = case.runner._write_record
    displaced = []

    def replace_after_publishing_record(record):
        writer(record)
        if record["status"] == "publishing" and not displaced:
            directory = Path(record["run_dir"])
            saved = directory.with_name(directory.name + "-displaced")
            directory.rename(saved)
            directory.mkdir()
            displaced.append(saved)

    monkeypatch.setattr(case.runner, "_write_record", replace_after_publishing_record)
    result, _ = _run(case, _definition(case))
    assert result.status == "failed" and result.output_path is None
    assert result.recovery_path is None
    assert displaced and not (displaced[0] / "result").exists()
    assert (
        displaced[0] / ".work/input" / case.source.name / "1.png"
    ).read_bytes() == b"source"
    assert list(result.report_path.parent.iterdir()) == []
    assert _snapshot(case.source) == before
