"""工作流节点的源映射、选择保留及中间产物边界。"""

import io
import json
import zipfile
from unittest.mock import Mock

import pytest

from koma.core.archive import ArchiveHandler
from koma.core.command_generator import CommandGenerator
from koma.core.selection import DuplicateCandidate, DuplicatePlan, path_stamp
from koma.core.task import (
    OperationResult,
    PathChange,
    ReviewDecision,
    TaskCancelled,
    TaskControl,
)
from koma.core.workflow.model import Dataset, Origin, new_node
from koma.core.workflow.nodes import NodeExecutor, validate_ffmpeg_params


@pytest.fixture
def node_environment(tmp_path, global_config, mock_image_processor, monkeypatch):
    monkeypatch.setattr(ArchiveHandler, "_find_7z", lambda self: None)
    run_dir = tmp_path / "运行"
    root = run_dir / ".work" / "input" / "源漫画"
    root.mkdir(parents=True)
    events = []
    control = TaskControl("nodes", events.append)
    executor = NodeExecutor(global_config, run_dir, control, events.append)
    executor.service.processor = mock_image_processor
    source = tmp_path / "真实源"

    def dataset():
        paths = [root, *root.rglob("*")]
        return Dataset(
            root,
            {
                path.relative_to(root).as_posix(): Origin(
                    (str(source / path.relative_to(root)),), 123456789
                )
                for path in paths
            },
        )

    return executor, root, dataset, events


@pytest.mark.parametrize(
    "value",
    [
        "",
        "-c:v libwebp -q:v 75 -lossless 0 -threads 2",
        "-c:v libsvtav1 -preset 6 -crf 22.5 -pix_fmt yuv420p10le "
        "-svtav1-params tune=0:lp=2:avif=1:lossless=0",
        "-c:v libaom-av1 -aom-params tune=ssim -b:v 0",
        "-c:v libjxl -effort 7 -distance .5 -cpu-used 3 -still-picture 1",
    ],
)
def test_encoding_whitelist_accepts_only_pairs(value):
    assert len(validate_ffmpeg_params(value)) % 2 == 0


@pytest.mark.parametrize(
    "value",
    [
        "-i other.png",
        "-vf movie=secret",
        "-c:v libx264",
        "-threads",
        "-threads -1",
        "-threads 2.5",
        "-crf nan",
        "-distance inf",
        "-b:v 1e9999",
        "-preset ../x",
        "-pix_fmt file:secret",
        "-c:v libwebp output.webp",
        "-svtav1-params stat-file=outside",
        "-svtav1-params tune=0:lp=2:lp=3",
        "-aom-params tune=ssim:log=x",
        "-svtav1-params tune=NaN",
        "-aom-params tune=../x",
        "-preset 'bad",
        "-preset abc\0def",
    ],
)
def test_encoding_whitelist_rejects_escaping_values(value):
    with pytest.raises(ValueError, match="custom_params"):
        validate_ffmpeg_params(value)


def test_input_preserve_is_unchanged(node_environment, global_config):
    executor, root, dataset, _ = node_environment
    (root / "原包.zip").write_bytes(b"opaque")
    original = dataset()
    output, result = executor.execute(new_node("input", global_config), original)
    assert output is original
    assert result.status == "succeeded"
    assert (root / "原包.zip").read_bytes() == b"opaque"


def test_missing_origin_fails_without_working_stat_fallback(
    node_environment, global_config
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"page")
    original = dataset()
    original.origins.pop("1.png")
    _, result = executor.execute(new_node("rename", global_config), original)
    assert result.status == "failed"
    assert "缺少源快照映射" in result.issues[0].message
    assert (root / "1.png").exists()


def test_extract_preserves_members_collision_and_opaque_nested_archive(
    node_environment, global_config
):
    executor, root, dataset, _ = node_environment
    nested = io.BytesIO()
    with zipfile.ZipFile(nested, "w") as archive:
        archive.writestr("nested.png", b"nested")
    source = root / "作品.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("pages/第01话/1.png", b"one")
        archive.writestr("Thumbs.db", b"keep")
        archive.writestr("inner.zip", nested.getvalue())
    (root / "作品").mkdir()
    (root / "作品" / "existing").write_bytes(b"old")
    original = dataset()
    source_origin = original.origins["作品.zip"]
    node = new_node("input", global_config)
    node.params["archive_mode"] = "extract"
    output, result = executor.execute(node, original)
    assert result.status == "succeeded"
    assert not source.exists()
    assert (root / "作品" / "existing").read_bytes() == b"old"
    extracted = root / "作品__archive_1"
    assert (extracted / "inner.zip").read_bytes() == nested.getvalue()
    assert not (extracted / "inner").exists()
    assert output.origins["作品__archive_1/pages/第01话/1.png"] == Origin(
        (source_origin.source_paths[0] + "!/pages/第01话/1.png",),
        source_origin.mtime_ns,
    )
    assert output.origins["作品__archive_1/pages"].source_paths == (
        source_origin.source_paths[0] + "!/pages",
    )


def _select_one_archive_junk(executor, events):
    def sink(event):
        events.append(event)
        if event.kind == "review":
            request = event.payload
            selected = tuple(
                item.id for item in request.candidates if item.member_path == "junk.url"
            )
            assert selected
            executor.control.resolve_review(
                request.id, ReviewDecision("apply", selected)
            )

    executor.control._emit = sink


@pytest.mark.parametrize("repack", [True, False])
def test_clean_reconnects_archive_and_preserves_all_unselected_members(
    node_environment, global_config, repack
):
    executor, root, dataset, events = node_environment
    source = root / "作品.zip"
    members = {
        "pages/第01话/1.png": b"one",
        "Thumbs.db": b"unselected",
        "__MACOSX/._1.png": b"resource",
        "ComicInfo.xml": b"metadata",
        "junk.url": b"selected",
    }
    with zipfile.ZipFile(source, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    original_package = source.read_bytes()
    original = dataset()
    source_origin = original.origins["作品.zip"]
    _select_one_archive_junk(executor, events)
    node = new_node("scan_clean", global_config)
    node.params.update(enable_archive_scan=True, repack=repack)
    output, result = executor.execute(node, original)
    assert result.status == "succeeded", result.issues
    expected = {name: data for name, data in members.items() if name != "junk.url"}
    if repack:
        assert source.exists()
        with zipfile.ZipFile(source) as archive:
            actual = {
                name: archive.read(name)
                for name in archive.namelist()
                if not name.endswith("/")
            }
        assert actual == expected
        assert output.origins["作品.zip"] == source_origin
        assert result.path_changes == (PathChange(source, source),)
    else:
        assert not source.exists()
        target = root / "作品"
        assert {
            path.relative_to(target).as_posix(): path.read_bytes()
            for path in target.rglob("*")
            if path.is_file()
        } == expected
        assert output.origins["作品/pages/第01话/1.png"].source_paths == (
            source_origin.source_paths[0] + "!/pages/第01话/1.png",
        )
    assert original_package
    waiting = next(
        index for index, event in enumerate(events) if event.payload == "waiting_review"
    )
    review = next(index for index, event in enumerate(events) if event.kind == "review")
    assert waiting < review
    assert events[review].payload.kind == "workflow"


def test_clean_old_copy_unlink_failure_retains_both_locations(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    source = root / "作品.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("1.png", b"one")
        archive.writestr("junk.url", b"remove")
    node = new_node("scan_clean", global_config)
    node.params.update(enable_archive_scan=True, repack=False, cleanup_policy="auto")
    original_delete = __import__(
        "koma.core.workflow.nodes", fromlist=["delete_owned_path"]
    ).delete_owned_path

    def fail_old(path, owned_root):
        if path == source:
            raise PermissionError("旧副本不可删除")
        return original_delete(path, owned_root)

    monkeypatch.setattr("koma.core.workflow.nodes.delete_owned_path", fail_old)
    original = dataset()
    output, result = executor.execute(node, original)
    assert output is original
    assert result.status == "partial"
    assert source.exists() and (root / "作品" / "1.png").exists()
    assert root / "作品" in result.published_paths
    assert "旧副本不可删除" in result.issues[-1].message


def _fake_conversion(executor, monkeypatch, *, status="succeeded"):
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")

    def convert(source, target, options, *, report_dir):
        target.mkdir()
        output = target / "1.webp"
        output.write_bytes(b"converted")
        return OperationResult(
            status, path_changes=(PathChange(source / "1.png", output),)
        )

    monkeypatch.setattr(executor.service, "convert", convert)


def test_conversion_carries_complete_untouched_dataset(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    for relative in [
        "1.png",
        "ComicInfo.xml",
        "readme.txt",
        "junk.url",
        ".hidden/page.png",
        "__MACOSX/resource.png",
        "opaque.zip",
    ]:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(relative.encode())
    original = dataset()
    _fake_conversion(executor, monkeypatch)
    node = new_node("convert", global_config)
    node.params["format"] = "webp"
    output, result = executor.execute(node, original)
    assert result.status == "succeeded", result.issues
    assert output.root != root
    assert not (output.root / "1.png").exists()
    assert (output.root / "1.webp").read_bytes() == b"converted"
    for relative in [
        "ComicInfo.xml",
        "readme.txt",
        "junk.url",
        ".hidden/page.png",
        "__MACOSX/resource.png",
        "opaque.zip",
    ]:
        assert (output.root / relative).read_bytes() == relative.encode()
        assert output.origins[relative] == original.origins[relative]
    assert output.origins["1.webp"] == original.origins["1.png"]
    assert output.origins["."] == original.origins["."]
    assert (root / "1.png").exists()


def test_conversion_partial_does_not_switch_dataset(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"original")
    _fake_conversion(executor, monkeypatch, status="partial")
    original = dataset()
    node = new_node("convert", global_config)
    node.params["format"] = "webp"
    output, result = executor.execute(node, original)
    assert output is original and result.status == "partial"
    assert (root / "1.png").read_bytes() == b"original"


def test_conversion_preflights_carried_metadata_name_collision(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"page")
    (root / "1.xml").write_bytes(b"metadata")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    convert = Mock()
    monkeypatch.setattr(executor.service, "convert", convert)
    node = new_node("convert", global_config)
    node.params.update(custom_ext=".xml", custom_params="-c:v libwebp")
    _, result = executor.execute(node, dataset())
    assert result.status == "failed"
    assert "重名" in result.issues[0].message
    convert.assert_not_called()


def test_dedupe_uses_origins_instead_of_mutated_working_mtime(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    candidates = []
    for index, name in enumerate(["new.zip", "old.zip"]):
        path = root / name
        path.write_bytes(name.encode())
        candidates.append(
            DuplicateCandidate(
                name, path, ("group",), path_stamp(path), 1000 + index, True
            )
        )
    plan = DuplicatePlan(tuple(candidates), {"group": ("new.zip", "old.zip")})
    monkeypatch.setattr(executor.service, "analyze_duplicates", lambda *args: plan)
    original = dataset()
    original.origins["new.zip"] = Origin(("source-new",), 300)
    original.origins["old.zip"] = Origin(("source-old",), 100)
    node = new_node("dedupe", global_config)
    node.params["policy"] = "keep_newest"
    output, result = executor.execute(node, original)
    assert result.status == "succeeded", result.issues
    assert (root / "new.zip").exists() and not (root / "old.zip").exists()
    assert "old.zip" not in output.origins
    report = json.loads(result.report_paths[0].read_text(encoding="utf-8"))
    assert report["selected_ids"] == ["old.zip"]


def test_bind_defaults_recurse_and_keep_member_origins(node_environment, global_config):
    executor, root, dataset, _ = node_environment
    (root / "chapter").mkdir()
    (root / "chapter" / "2.png").write_bytes(b"page")
    (root / "ComicInfo.xml").write_bytes(b"discarded by explicit image-only node")
    with zipfile.ZipFile(root / "book.zip", "w") as archive:
        archive.writestr("pages/10.png", b"archive page")
    original = dataset()
    original.origins["chapter/2.png"] = Origin(("direct-source",), 100)
    original.origins["book.zip"] = Origin(("archive-source",), 900)
    output, result = executor.execute(new_node("bind", global_config), original)
    assert result.status == "succeeded", result.issues
    assert len(result.path_changes) == 2
    assert not (output.root / "ComicInfo.xml").exists()
    assert output.origins["."].mtime_ns == 900
    assert {
        origin.source_paths
        for relative, origin in output.origins.items()
        if relative != "."
    } == {("direct-source",), ("archive-source!/pages/10.png",)}


@pytest.mark.parametrize(
    "items",
    [
        ["chapter", "chapter/1.png"],
        [".", "chapter"],
        ["chapter", "chapter"],
        ["missing"],
    ],
)
def test_bind_rejects_duplicate_containment_and_missing_items(
    node_environment, global_config, items
):
    executor, root, dataset, _ = node_environment
    (root / "chapter").mkdir()
    (root / "chapter" / "1.png").write_bytes(b"page")
    node = new_node("bind", global_config)
    node.params["items"] = items
    _, result = executor.execute(node, dataset())
    assert result.status == "failed"
    assert (root / "chapter" / "1.png").exists()


def test_bind_dot_keeps_shallow_semantics(node_environment, global_config):
    executor, root, dataset, _ = node_environment
    (root / "chapter").mkdir()
    (root / "chapter" / "1.png").write_bytes(b"not shallow")
    node = new_node("bind", global_config)
    node.params["items"] = ["."]
    output, result = executor.execute(node, dataset())
    assert output.root == root and result.status == "failed"
    assert "空合集" in result.issues[0].message


def test_review_cancel_wakes_and_never_mutates_dataset(node_environment, global_config):
    executor, root, dataset, events = node_environment
    candidate = root / "junk.url"
    candidate.write_bytes(b"keep")

    def sink(event):
        events.append(event)
        if event.kind == "review":
            executor.control.cancel()

    executor.control._emit = sink
    with pytest.raises(TaskCancelled):
        executor.execute(new_node("scan_clean", global_config), dataset())
    assert candidate.read_bytes() == b"keep"


def test_rename_inherits_formal_paths_and_preserves_metadata(
    node_environment, global_config
):
    executor, root, dataset, _ = node_environment
    for name in ["2.png", "10.png", "ComicInfo.xml", "junk.url"]:
        (root / name).write_bytes(name.encode())
    original = dataset()
    original.origins["2.png"] = Origin(("source-two",), 20)
    original.origins["10.png"] = Origin(("source-ten",), 10)
    node = new_node("rename", global_config)
    node.params["export_csv"] = True
    output, result = executor.execute(node, original)
    assert result.status == "succeeded", result.issues
    assert output.origins["000.png"] == original.origins["2.png"]
    assert output.origins["001.png"] == original.origins["10.png"]
    assert (root / "ComicInfo.xml").read_bytes() == b"ComicInfo.xml"
    assert (root / "junk.url").read_bytes() == b"junk.url"
    assert all(
        path.is_relative_to(executor.run_dir / "reports" / node.id)
        for path in result.report_paths
    )
    assert not list(root.glob("*.csv"))


def test_cleanup_review_skip_retains_every_candidate(node_environment, global_config):
    executor, root, dataset, events = node_environment
    (root / "junk.url").write_bytes(b"keep")

    def sink(event):
        events.append(event)
        if event.kind == "review":
            executor.control.resolve_review(event.payload.id, ReviewDecision("skip"))

    executor.control._emit = sink
    original = dataset()
    output, result = executor.execute(new_node("scan_clean", global_config), original)
    assert result.status == "succeeded" and result.stats["removed"] == 0
    assert (root / "junk.url").read_bytes() == b"keep"
    assert output.origins == original.origins


def test_prepared_cover_session_is_reused_and_manual_skip_keeps_all(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, events = node_environment
    candidates = []
    for name in ["a.zip", "b.zip"]:
        path = root / name
        path.write_bytes(b"opaque")
        candidates.append(
            DuplicateCandidate(name, path, ("group",), path_stamp(path), 0, True)
        )
    plan = DuplicatePlan(tuple(candidates), {"group": ("a.zip", "b.zip")})
    prepared = Mock()
    executor.cover_deduplicator = prepared
    monkeypatch.setattr("koma.core.workflow.nodes.build_duplicate_plan", lambda _: plan)
    analyze = Mock()
    monkeypatch.setattr(executor.service, "analyze_duplicates", analyze)

    def sink(event):
        events.append(event)
        if event.kind == "review":
            assert all(item.mtime_ns == 123456789 for item in event.payload.candidates)
            executor.control.resolve_review(event.payload.id, ReviewDecision("skip"))

    executor.control._emit = sink
    node = new_node("dedupe", global_config)
    node.params["mode"] = "cover"
    _, result = executor.execute(node, dataset())
    assert result.status == "succeeded" and result.stats["removed"] == 0
    prepared.run.assert_called_once()
    analyze.assert_not_called()
    assert (root / "a.zip").exists() and (root / "b.zip").exists()


def test_owned_rename_same_suffix_never_recycles_or_unlinks_replacement(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    original_source = executor.run_dir.parent / "真实源作品.zip"
    with zipfile.ZipFile(original_source, "w") as archive:
        archive.writestr("2.png", b"two")
        archive.writestr("10.png", b"ten")
        archive.writestr("ComicInfo.xml", b"metadata")
        archive.writestr("Thumbs.db", b"unselected system junk")
    source_bytes = original_source.read_bytes()
    working_archive = root / "作品.zip"
    working_archive.write_bytes(source_bytes)
    original = dataset()
    original.origins["作品.zip"] = Origin((str(original_source),), 4242)
    recycle = Mock(side_effect=AssertionError("工作副本不进入回收站"))
    monkeypatch.setattr("koma.core.renamer.send2trash", recycle)
    node = new_node("rename", global_config)
    node.params["enable_archive_scan"] = True
    output, result = executor.execute(node, original)
    assert result.status == "succeeded", result.issues
    assert working_archive.is_file()
    assert list(root.glob("*.zip")) == [working_archive]
    assert result.path_changes == (PathChange(working_archive, working_archive),)
    assert output.origins["作品.zip"] == original.origins["作品.zip"]
    with zipfile.ZipFile(working_archive) as archive:
        assert archive.read("000.png") == b"two"
        assert archive.read("001.png") == b"ten"
        assert archive.read("ComicInfo.xml") == b"metadata"
        assert archive.read("Thumbs.db") == b"unselected system junk"
    assert original_source.read_bytes() == source_bytes
    recycle.assert_not_called()


def test_adapter_cancellation_replaces_service_result_instead_of_double_counting(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"source")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")

    def convert(source, target, options, *, report_dir):
        target.mkdir()
        output = target / "1.webp"
        output.write_bytes(b"committed intermediate")
        result = OperationResult(
            "succeeded",
            path_changes=(PathChange(source / "1.png", output),),
            stats={"converted": 1},
        )
        executor.control.results.append(result)
        executor.control.cancel()
        return result

    monkeypatch.setattr(executor.service, "convert", convert)
    node = new_node("convert", global_config)
    node.params["format"] = "webp"
    with pytest.raises(TaskCancelled):
        executor.execute(node, dataset())
    assert len(executor.control.results) == 1
    result = executor.control.results[0]
    assert result.status == "cancelled" and result.stats["converted"] == 1
    assert result.path_changes[0].new_path.is_file()
    assert (root / "1.png").read_bytes() == b"source"


def test_convert_skip_ads_omits_only_detected_ads_and_keeps_unrelated_junk(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    for name in ["1.png", "9.png", "junk.url"]:
        (root / name).write_bytes(name.encode())
    executor.service.processor.has_ad_qrcode.side_effect = lambda path: (
        path.name == "9.png"
    )
    _fake_conversion(executor, monkeypatch)
    node = new_node("convert", global_config)
    node.params.update(format="webp", skip_ads=True)
    output, result = executor.execute(node, dataset())
    assert result.status == "succeeded", result.issues
    assert not (output.root / "9.png").exists()
    assert not (output.root / "9.webp").exists()
    assert (output.root / "junk.url").read_bytes() == b"junk.url"
    assert result.stats["ads_removed"] == 1
    assert (root / "9.png").read_bytes() == b"9.png"
