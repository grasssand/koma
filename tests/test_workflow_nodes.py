"""工作流节点的源映射、选择保留及中间产物边界。"""

import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from koma.core.archive import ArchiveHandler
from koma.core.command_generator import CommandGenerator
from koma.core.converter import Converter
from koma.core.results import ConversionResult, Status
from koma.core.selection import DuplicateCandidate, DuplicatePlan, path_stamp
from koma.core.task import (
    OperationResult,
    PathChange,
    TaskCancelled,
    TaskControl,
)
from koma.core.workflow.model import Dataset, Origin, new_node
from koma.core.workflow.nodes import NodeExecutor, validate_ffmpeg_params


@pytest.fixture
def node_environment(tmp_path, global_config, mock_image_processor, monkeypatch):
    global_config.config_dir = tmp_path / "config"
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
        "-i other.png",
        "-vf movie=secret",
        "-c:v libx264",
        "-threads",
        "-threads -1",
        "-threads 2.5",
        "-compression_level 7",
        "-compression_level -1",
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


def _write(root, contents):
    for relative, content in contents.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def _fake_image_encoding(monkeypatch):
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")

    def encode(converter, source, *, target_file=None, control=None, log_result=True):
        if control is not None:
            control.checkpoint()
        target = target_file or converter._target_path(source, convert=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"encoded:" + source.read_bytes())
        return ConversionResult(
            file=source, status=Status.SUCCEEDED, output_path=target.absolute()
        )

    monkeypatch.setattr(Converter, "_convert_worker", encode)
    monkeypatch.setattr(Converter, "_image_worker", encode)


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
    assert (root / "1.png").read_bytes() == b"page"


@pytest.mark.parametrize("preserve_whitelist", [False, True])
def test_conversion_preserves_expanded_layout_and_member_origins(
    node_environment, global_config, monkeypatch, preserve_whitelist
):
    executor, root, dataset, _ = node_environment
    _write(
        root,
        {
            "book/pages/1.png": b"page",
            "book/ComicInfo.xml": b"metadata",
            "book/readme.txt": b"readme",
            "junk.url": b"junk",
            "opaque.zip": b"archive",
        },
    )
    (root / "book/empty/deeper").mkdir(parents=True)
    original = dataset()
    original.preserve_whitelist = preserve_whitelist
    page = Origin(("source.zip!/pages/1.png",), 123)
    original.origins["book/pages/1.png"] = page
    original.source_sizes["source.zip!/removed.url"] = 9
    _fake_image_encoding(monkeypatch)
    node = new_node("convert", global_config)
    node.params["format"] = "webp"

    output, result = executor.execute(node, original)

    assert result.status == "succeeded", result.issues
    assert (output.root / "book/pages/1.webp").read_bytes() == b"encoded:page"
    assert output.origins["book/pages/1.webp"] == page
    assert (output.root / "book/empty/deeper").is_dir()
    assert (output.root / "book/ComicInfo.xml").exists() is preserve_whitelist
    assert (output.root / "book/readme.txt").exists() is preserve_whitelist
    assert not (output.root / "junk.url").exists()
    assert not (output.root / "opaque.zip").exists()
    assert output.source_sizes["source.zip!/removed.url"] == 9
    assert not output.include_archives and not output.archive_origins
    assert not result.report_paths
    assert (root / "book/pages/1.png").read_bytes() == b"page"


@pytest.mark.parametrize("collision", ["metadata", "directory"])
def test_conversion_preflights_carried_path_collisions(
    node_environment, global_config, monkeypatch, collision
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"page")
    if collision == "metadata":
        (root / "1.xml").write_bytes(b"metadata")
        executor.config.extensions.misc_whitelist.add("1.xml")
        executor.service.config.extensions.misc_whitelist.add("1.xml")
    else:
        (root / "1.xml").mkdir()
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    convert = Mock()
    monkeypatch.setattr(executor.service, "convert", convert)
    node = new_node("convert", global_config)
    node.params.update(custom_ext=".xml", custom_params="-c:v libwebp")
    _, result = executor.execute(node, dataset())
    assert result.status == "failed" and "重名" in result.issues[0].message
    convert.assert_not_called()


def test_conversion_partial_keeps_current_dataset(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"original")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")

    def convert(source, target, options, *, report_dir):
        target.mkdir()
        destination = target / "1.webp"
        destination.write_bytes(b"partial")
        return OperationResult(
            "partial", path_changes=(PathChange(source / "1.png", destination),)
        )

    monkeypatch.setattr(executor.service, "convert", convert)
    original = dataset()
    output, result = executor.execute(new_node("convert", global_config), original)
    assert output is original and result.status == "partial"
    assert (root / "1.png").read_bytes() == b"original"


def test_conversion_discards_transient_reports(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"source")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    reports = []

    def convert(source, target, options, *, report_dir):
        report = report_dir / "conversion.csv"
        report.write_text("transient", encoding="utf-8")
        reports.append(report)
        target.mkdir()
        destination = target / "1.webp"
        destination.write_bytes(b"converted")
        return OperationResult(
            "succeeded",
            path_changes=(PathChange(source / "1.png", destination),),
            report_paths=(report,),
        )

    node = new_node("convert", global_config)
    node.params["format"] = "webp"
    monkeypatch.setattr(executor.service, "convert", convert)
    output, result = executor.execute(node, dataset())
    assert result.status == "succeeded", result.issues
    assert not result.report_paths and reports and not reports[0].exists()
    assert not list(output.root.rglob("*.csv"))


def test_adapter_cancellation_replaces_service_result(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"source")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")

    def convert(source, target, options, *, report_dir):
        target.mkdir()
        destination = target / "1.webp"
        destination.write_bytes(b"committed")
        result = OperationResult(
            "succeeded",
            path_changes=(PathChange(source / "1.png", destination),),
            stats={"converted": 1},
        )
        executor.control.results.append(result)
        executor.control.cancel()
        return result

    node = new_node("convert", global_config)
    node.params["format"] = "webp"
    monkeypatch.setattr(executor.service, "convert", convert)
    with pytest.raises(TaskCancelled):
        executor.execute(node, dataset())
    assert len(executor.control.results) == 1
    assert executor.control.results[0].status == "cancelled"
    assert executor.control.results[0].path_changes[0].new_path.is_file()
    assert (root / "1.png").read_bytes() == b"source"


def test_rename_preserves_original_member_lineage(node_environment, global_config):
    executor, root, dataset, _ = node_environment
    _write(
        root,
        {
            "book/2.png": b"two",
            "book/10.png": b"ten",
            "book/ComicInfo.xml": b"metadata",
        },
    )
    original = dataset()
    original.origins["book/2.png"] = Origin(("source.zip!/2.png",), 20)
    original.origins["book/10.png"] = Origin(("source.zip!/10.png",), 10)
    output, result = executor.execute(new_node("rename", global_config), original)
    assert result.status == "succeeded", result.issues
    assert output.origins["book/000.png"] == original.origins["book/2.png"]
    assert output.origins["book/001.png"] == original.origins["book/10.png"]
    assert (root / "book/ComicInfo.xml").read_bytes() == b"metadata"
    assert not output.archive_origins and not result.report_paths


@pytest.mark.parametrize("preserve_whitelist", [False, True])
def test_bind_flattens_expanded_members_and_winning_metadata(
    node_environment, global_config, preserve_whitelist
):
    executor, root, dataset, _ = node_environment
    _write(
        root,
        {
            "a/ComicInfo.xml": b"loser",
            "book/pages/2.png": b"two",
            "book/pages/10.png": b"ten",
            "z/ComicInfo.XML": b"winner",
        },
    )
    original = dataset()
    original.preserve_whitelist = preserve_whitelist
    page = Origin(("book.zip!/pages/2.png",), 101)
    winner = Origin(("original.zip!/ComicInfo.xml",), 200)
    original.origins["book/pages/2.png"] = page
    original.origins["z/ComicInfo.XML"] = winner
    output, result = executor.execute(new_node("bind", global_config), original)
    assert result.status == "succeeded", result.issues
    assert (output.root / "000.png").read_bytes() == b"two"
    assert (output.root / "001.png").read_bytes() == b"ten"
    assert output.origins["000.png"] == page
    assert (output.root / "ComicInfo.XML").exists() is preserve_whitelist
    if preserve_whitelist:
        assert (output.root / "ComicInfo.XML").read_bytes() == b"winner"
        assert output.origins["ComicInfo.XML"] == winner
    assert all(change.source_member is None for change in result.path_changes)
    assert not any(path.is_dir() for path in output.root.iterdir())
    assert not output.archive_origins and not output.include_archives


def test_bind_empty_dataset_does_not_publish_collection(
    node_environment, global_config
):
    executor, _root, dataset, _ = node_environment
    _, result = executor.execute(new_node("bind", global_config), dataset())
    assert result.status == "failed"
    assert "未产生图片" in result.issues[0].message


@pytest.mark.parametrize("prepared", [False, True])
def test_dedupe_keeps_newest_source_directory_not_working_mtime(
    node_environment, global_config, monkeypatch, prepared
):
    executor, root, dataset, events = node_environment
    candidates = []
    for index, name in enumerate(("new", "old")):
        folder = root / name
        folder.mkdir()
        (folder / "1.png").write_bytes(b"same book" if prepared else name.encode())
        candidates.append(
            DuplicateCandidate(
                name, folder, ("group",), path_stamp(folder), index, False
            )
        )
    plan = DuplicatePlan(tuple(candidates), {"group": ("new", "old")})
    monkeypatch.setattr("koma.core.workflow.nodes.build_duplicate_plan", lambda _: plan)
    if prepared:
        deduplicator = Mock()
        executor.cover_deduplicator = deduplicator
    else:
        monkeypatch.setattr(
            "koma.core.workflow.nodes.Deduplicator.run", lambda *a, **k: {}
        )
    original = dataset()
    original.origins["new"] = Origin(("source-new",), 300)
    original.origins["old"] = Origin(("source-old",), 100)
    node = new_node("dedupe", global_config)
    if prepared:
        node.params["mode"] = "cover"
    output, result = executor.execute(node, original)
    assert result.status == "succeeded", result.issues
    assert (root / "new/1.png").exists() and not (root / "old").exists()
    assert "old" not in output.origins and "old/1.png" not in output.origins
    if prepared:
        deduplicator.run.assert_called_once()
    assert not result.report_paths and not any(
        event.kind == "review" for event in events
    )


@pytest.mark.parametrize("failure", ["permission", "cancel", "new_file"])
def test_output_empty_directory_failure_preserves_files(
    node_environment, global_config, monkeypatch, failure
):
    executor, root, dataset, _ = node_environment
    (root / "000.webp").write_bytes(b"keep")
    empty = root / "empty"
    empty.mkdir()
    original = dataset()
    remove_directory = type(root).rmdir

    def fail_cleanup(path):
        if path == empty:
            if failure == "cancel":
                executor.control.cancel()
                executor.control.checkpoint()
            if failure == "new_file":
                (path / "arrived.webp").write_bytes(b"new")
            else:
                raise PermissionError("无法移除空目录")
        return remove_directory(path)

    monkeypatch.setattr(type(root), "rmdir", fail_cleanup)
    node = new_node("output", global_config)
    if failure == "cancel":
        with pytest.raises(TaskCancelled):
            executor.execute(node, original)
        assert executor.control.results[-1].status == "cancelled"
    else:
        _, result = executor.execute(node, original)
        assert result.status == "failed"
        assert result.issues
    assert (root / "000.webp").read_bytes() == b"keep"
    assert empty.is_dir()
    if failure == "new_file":
        assert (empty / "arrived.webp").read_bytes() == b"new"


@pytest.mark.parametrize("preserve_whitelist", [False, True])
def test_clean_only_changes_owned_directory_files(
    node_environment, global_config, preserve_whitelist
):
    executor, root, dataset, events = node_environment
    _write(root, {"1.png": b"page", "ComicInfo.xml": b"metadata", "junk.url": b"junk"})
    original = dataset()
    original.preserve_whitelist = preserve_whitelist
    extensions = executor.config.extensions
    whitelist = set(extensions.misc_whitelist)
    output, result = executor.execute(new_node("scan_clean", global_config), original)
    assert result.status == "succeeded", result.issues
    assert (root / "1.png").read_bytes() == b"page"
    assert (root / "ComicInfo.xml").exists() is preserve_whitelist
    assert not (root / "junk.url").exists()
    assert "junk.url" not in output.origins
    assert output.source_sizes[original.origins["junk.url"].source_paths[0]] == 4
    assert (
        executor.config.extensions is extensions
        and extensions.misc_whitelist == whitelist
    )
    assert not any(event.kind == "review" for event in events)


@pytest.mark.parametrize("preserve_whitelist", [False, True])
def test_output_preserve_filters_owned_files_without_copying(
    node_environment, global_config, monkeypatch, preserve_whitelist
):
    executor, root, dataset, _ = node_environment
    _write(
        root,
        {
            "000.jpg": b"page",
            "ComicInfo.xml": b"metadata",
            "junk.url": b"junk",
            "opaque.zip": b"archive",
        },
    )
    (root / "empty").mkdir()
    original = dataset()
    original.preserve_whitelist = preserve_whitelist
    monkeypatch.setattr(
        "koma.core.workflow.nodes.shutil.copy2",
        Mock(side_effect=AssertionError("不复制整树")),
    )
    output, result = executor.execute(new_node("output", global_config), original)
    assert result.status == "succeeded", result.issues
    assert output.root == root and (root / "000.jpg").read_bytes() == b"page"
    assert (root / "ComicInfo.xml").exists() is preserve_whitelist
    assert not (root / "junk.url").exists() and not (root / "opaque.zip").exists()
    assert not (root / "empty").exists()
    assert {change.old_path for change in result.path_changes} == set(root.glob("*.*"))
    assert all(change.old_path == change.new_path for change in result.path_changes)
    assert output.source_sizes[original.origins["junk.url"].source_paths[0]] == 4
    assert not result.report_paths


@pytest.mark.parametrize("pack_format", ["zip", "cbz"])
def test_output_packs_content_leaves_and_keeps_original_lineage(
    node_environment, global_config, monkeypatch, pack_format
):
    executor, root, dataset, _ = node_environment
    contents = {
        "a/upper.jpg": b"upper",
        "a/b/c/000.jpg": b"deep",
        "a/other/001.jpg": b"other",
        "shallow/002.jpg": b"shallow",
    }
    _write(root, contents)
    (root / "a/b/c/empty").mkdir()
    (root / "empty").mkdir()
    original = dataset()
    monkeypatch.setattr(
        "koma.core.workflow.nodes.shutil.copy2",
        Mock(side_effect=AssertionError("不复制散图")),
    )
    node = new_node("output", global_config)
    node.params.update(archive_mode="pack", pack_format=pack_format)
    output, result = executor.execute(node, original)
    assert result.status == "succeeded", result.issues
    assert result.stats["archives"] == 3
    assert (output.root / "a/upper.jpg").read_bytes() == b"upper"
    assert not (root / "a/upper.jpg").exists()
    assert not (output.root / "empty").exists()
    assert not (output.root / "a/b/c").exists()
    for folder, name in (
        ("a/b/c", "000.jpg"),
        ("a/other", "001.jpg"),
        ("shallow", "002.jpg"),
    ):
        archive_name = f"{folder}.{pack_format}"
        with zipfile.ZipFile(output.root / archive_name) as archive:
            assert archive.read(name) == contents[f"{folder}/{name}"]
            if folder == "a/b/c":
                assert "empty/" not in archive.namelist()
        assert (
            output.archive_origins[archive_name][name]
            == original.origins[f"{folder}/{name}"]
        )
        assert not (root / folder).exists()

    deep = next(
        change
        for change in result.path_changes
        if change.old_path == root / "a/b/c/000.jpg"
    )
    assert (
        deep.new_path == output.root / f"a/b/c.{pack_format}"
        and deep.source_member == "000.jpg"
    )
    assert output.source_sizes == original.source_sizes


@pytest.mark.parametrize("archive_mode", ["preserve", "pack"])
@pytest.mark.parametrize(
    "contents",
    [{}, {"junk.url": b"junk"}, {"000.webp": b"page"}, {"ComicInfo.xml": b"metadata"}],
)
def test_output_skips_empty_directories_and_preserves_content(
    node_environment, global_config, archive_mode, contents
):
    executor, root, dataset, _ = node_environment
    expanded = root / "book (zip)"
    (expanded / "empty/deeper").mkdir(parents=True)
    (root / "ordinary/empty").mkdir(parents=True)
    _write(expanded, contents)
    original = dataset()
    original.origins["book (zip)"] = Origin((str(root.parent / "book.zip"),), 123456789)
    node = new_node("output", global_config)
    node.params.update(archive_mode=archive_mode, pack_format="zip")

    output, result = executor.execute(node, original)

    assert result.status == "succeeded", result.issues
    kept = {name: content for name, content in contents.items() if name != "junk.url"}
    assert not (output.root / "ordinary").exists()
    assert not (output.root / "book (zip)/empty").exists()
    if archive_mode == "pack":
        assert result.stats["archives"] == int(bool(kept))
        assert not (output.root / "book (zip)").exists()
        if kept:
            with zipfile.ZipFile(output.root / "book.zip") as archive:
                assert {name: archive.read(name) for name in archive.namelist()} == kept
        else:
            assert not list(output.root.glob("*.zip"))
    else:
        assert (output.root / "book (zip)").exists() is bool(kept)
        for name, content in kept.items():
            assert (output.root / "book (zip)" / name).read_bytes() == content


@pytest.mark.parametrize("pack_root", [False, True])
def test_output_root_pack_policy_and_empty_descendants(
    node_environment, global_config, pack_root
):
    executor, root, dataset, _ = node_environment
    (root / "000.jpg").write_bytes(b"root page")
    (root / "empty/deeper").mkdir(parents=True)
    executor.pack_root = pack_root
    node = new_node("output", global_config)
    node.params["archive_mode"] = "pack"
    output, result = executor.execute(node, dataset())
    assert result.status == "succeeded", result.issues
    assert result.stats["archives"] == int(pack_root)
    if pack_root:
        with zipfile.ZipFile(output.root / f"{root.name}.zip") as archive:
            assert archive.read("000.jpg") == b"root page"
            assert "empty/deeper/" not in archive.namelist()
    else:
        assert (output.root / "000.jpg").read_bytes() == b"root page"
        assert not (root / "empty").exists()
        assert not output.archive_origins


def test_output_preflights_existing_target_without_packing(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    _write(root, {"chapter/000.jpg": b"page"})
    node = new_node("output", global_config)
    node.params["archive_mode"] = "pack"
    target = executor.run_dir / ".work" / node.id / root.name
    target.mkdir(parents=True)
    pack = Mock()
    monkeypatch.setattr(ArchiveHandler, "pack", pack)
    _, result = executor.execute(node, dataset())
    assert result.status == "failed"
    pack.assert_not_called()
    assert (root / "chapter/000.jpg").read_bytes() == b"page"


def test_output_cancel_after_pack_retains_unverified_pages(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    _write(root, {"chapter/000.jpg": b"page"})
    node = new_node("output", global_config)
    node.params["archive_mode"] = "pack"
    real_pack = ArchiveHandler.pack

    def cancel_after_pack(handler, *args, **kwargs):
        packed = real_pack(handler, *args, **kwargs)
        executor.control.cancel()
        return packed

    monkeypatch.setattr(ArchiveHandler, "pack", cancel_after_pack)
    with pytest.raises(TaskCancelled):
        executor.execute(node, dataset())
    assert (root / "chapter/000.jpg").read_bytes() == b"page"
    assert not list((executor.run_dir / ".work" / node.id).rglob("*.zip"))


def test_output_rejects_corrupt_package_without_deleting_pages(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"page")

    def corrupt_pack(handler, content_root, destination, **kwargs):
        with zipfile.ZipFile(destination, "w") as archive:
            archive.writestr("1.png", b"changed")
        return True

    monkeypatch.setattr(ArchiveHandler, "pack", corrupt_pack)
    node = new_node("output", global_config)
    node.params["archive_mode"] = "pack"
    original = dataset()
    output, result = executor.execute(node, original)
    assert output is original and result.status == "failed"
    assert "验证失败" in result.issues[0].message
    assert (root / "1.png").read_bytes() == b"page"
    assert not list((executor.run_dir / ".work" / node.id).rglob("*.zip"))


def test_output_releases_verified_package_before_next_pack(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    _write(root, {"a/1.jpg": b"a", "b/2.jpg": b"b"})
    real_pack = ArchiveHandler.pack
    visited = []

    def pack(handler, content_root, staged, **kwargs):
        assert content_root.parent == root
        assert all(not previous.exists() for previous in visited)
        visited.append(content_root)
        if content_root.name == "b":
            return False
        return real_pack(handler, content_root, staged, **kwargs)

    monkeypatch.setattr(ArchiveHandler, "pack", pack)
    node = new_node("output", global_config)
    node.params["archive_mode"] = "pack"
    _, result = executor.execute(node, dataset())
    assert result.status == "partial" and result.stats["archives"] == 1
    assert not (root / "a").exists() and (root / "b/2.jpg").read_bytes() == b"b"
    with zipfile.ZipFile(result.path_changes[0].new_path) as archive:
        assert archive.read("1.jpg") == b"a"


@pytest.mark.parametrize("kind", ["convert", "bind", "output"])
def test_node_checks_space_before_writing(
    node_environment, global_config, monkeypatch, kind
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"page")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    calls = []

    def no_space(path, required, control, emit, node_id=None):
        calls.append((path, required, node_id))
        raise OSError(28, "空间不足")

    monkeypatch.setattr("koma.core.workflow.nodes.ensure_space", no_space)
    operation = Mock(side_effect=AssertionError("磁盘预检前不能写入"))
    if kind == "output":
        monkeypatch.setattr(ArchiveHandler, "pack", operation)
    else:
        monkeypatch.setattr(executor.service, kind, operation)
    node = new_node(kind, global_config)
    if kind == "output":
        node.params["archive_mode"] = "pack"
    _, result = executor.execute(node, dataset())
    assert result.status == "failed" and "空间不足" in result.issues[0].message
    assert calls and calls[0][1] >= 4 and calls[0][2] == node.id
    operation.assert_not_called()
    assert (root / "1.png").read_bytes() == b"page"


def test_output_checks_verification_scratch_separately(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"page")
    calls = []

    def space(path, required, control, emit, node_id=None):
        calls.append(required)
        if len(calls) == 2:
            raise OSError(28, "校验空间不足")

    monkeypatch.setattr("koma.core.workflow.nodes.ensure_space", space)
    extract = Mock(side_effect=AssertionError("空间不足不得开始校验解压"))
    monkeypatch.setattr(ArchiveHandler, "extract", extract)
    node = new_node("output", global_config)
    node.params["archive_mode"] = "pack"
    _, result = executor.execute(node, dataset())
    assert result.status == "failed" and "校验空间不足" in result.issues[0].message
    assert len(calls) == 2 and calls[0] >= 8 and calls[1] == 4
    extract.assert_not_called()
    assert (root / "1.png").read_bytes() == b"page"


def test_output_packed_lineage_is_not_a_functional_intermediate(
    node_environment, global_config
):
    executor, root, dataset, _ = node_environment
    (root / "book.zip").write_bytes(b"already packed")
    original = dataset()
    original.archive_origins["book.zip"] = {"1.png": Origin(("source.png",), 1)}
    _, result = executor.execute(new_node("rename", global_config), original)
    assert result.status == "failed" and "中间数据集" in result.issues[0].message
    assert (root / "book.zip").read_bytes() == b"already packed"


def test_completed_node_reclaims_old_root_and_scratch(node_environment, global_config):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"old")
    original = dataset()
    node = new_node("convert", global_config)
    target = executor.run_dir / ".work" / node.id / root.name
    target.mkdir(parents=True)
    (target / "1.webp").write_bytes(b"new")
    following = Dataset(
        target,
        {".": original.origins["."], "1.webp": original.origins["1.png"]},
        source_sizes={"original.png": 3},
    )
    scratch = executor._scratch(node)
    (scratch / "temporary.bin").write_bytes(b"scratch")
    executor.reclaim_completed(node, original, following)
    assert not root.exists() and not scratch.exists()
    assert (target / "1.webp").read_bytes() == b"new"
    assert following.source_sizes == {"original.png": 3}


@pytest.mark.parametrize("unsafe", ["ancestor", "descendant", "external", "link"])
def test_reclamation_rejects_overlaps_and_unowned_paths(
    node_environment, global_config, tmp_path, unsafe
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"current")
    current = dataset()
    node = new_node("convert", global_config)
    external = tmp_path / "外部文件"
    external.mkdir()
    (external / "keep.png").write_bytes(b"external")
    if unsafe == "ancestor":
        obsolete = root.parent
    elif unsafe == "descendant":
        obsolete = root / "nested"
        obsolete.mkdir()
    elif unsafe == "external":
        obsolete = external
    else:
        obsolete = executor.run_dir / ".work/linked"
        try:
            obsolete.symlink_to(external, target_is_directory=True)
        except OSError:
            pytest.skip("当前 Windows 环境无创建目录符号链接权限")
    with pytest.raises(ValueError):
        executor.reclaim_completed(node, Dataset(obsolete, {}), current)
    assert (root / "1.png").read_bytes() == b"current"
    assert (external / "keep.png").read_bytes() == b"external"


def test_preserve_output_reclamation_keeps_current_root(
    node_environment, global_config
):
    executor, root, dataset, _ = node_environment
    (root / "1.png").write_bytes(b"page")
    original = dataset()
    node = new_node("output", global_config)
    following, result = executor.execute(node, original)
    assert result.status == "succeeded", result.issues
    executor.reclaim_completed(node, original, following)
    assert following.root == root and (root / "1.png").read_bytes() == b"page"


def test_cover_dedupe_preserves_different_bodies_without_review(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, events = node_environment
    folders = []
    for name, body in (("old", b"old unique body"), ("new", b"new unique body")):
        folder = root / name
        folder.mkdir()
        (folder / "000.png").write_bytes(b"same cover")
        (folder / "001.png").write_bytes(body)
        folders.append(folder)
    from koma.core.deduplicator import DuplicateItem

    monkeypatch.setattr(
        "koma.core.workflow.nodes.Deduplicator.run",
        lambda *args, **kwargs: {
            "same cover": [DuplicateItem(path, False) for path in folders]
        },
    )
    node = new_node("dedupe", global_config)
    node.params["mode"] = "cover"
    original = dataset()
    original.origins["old"] = Origin(("source-old",), 100)
    original.origins["new"] = Origin(("source-new",), 200)
    output, result = executor.execute(node, original)
    assert result.status == "succeeded"
    assert result.stats == {"removed": 0, "blocked": 1}
    assert (root / "old/001.png").read_bytes() == b"old unique body"
    assert (root / "new/001.png").read_bytes() == b"new unique body"
    assert "old/001.png" in output.origins and "new/001.png" in output.origins
    assert result.issues and not any(event.kind == "review" for event in events)


@pytest.mark.parametrize("preserve_whitelist", [False, True])
def test_upscale_preserves_admitted_metadata_and_archive_member_origins(
    node_environment, global_config, monkeypatch, preserve_whitelist
):
    executor, root, dataset, _ = node_environment
    _write(root, {"book/pages/1.jpg": b"page"})
    if preserve_whitelist:
        _write(root, {"book/accepted.XML": b"metadata"})
    original = dataset()
    original.include_archives = True
    original.preserve_whitelist = preserve_whitelist
    original.origins["book/pages/1.jpg"] = Origin(("source.zip!/pages/1.jpg",), 321)
    original.source_sizes["source.zip!/removed.url"] = 123
    seen = []

    def upscale(service, source, target, options, *, report_dir):
        assert source == root and target.is_relative_to(executor.run_dir / ".work")
        assert not target.exists() and not source.is_relative_to(target)
        assert not options.include_archives and not options.export_csv
        assert options.preserve_whitelist is preserve_whitelist and report_dir is None
        assert service.config.upscaler.device == "cpu"
        assert not service.config.extensions.archive
        assert (
            "accepted.xml" in service.config.extensions.misc_whitelist
        ) is preserve_whitelist
        target.mkdir()
        changes = []
        for path in source.rglob("*"):
            if not path.is_file():
                continue
            destination = target / path.relative_to(source)
            if path.suffix == ".jpg":
                destination = destination.with_suffix(".png")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(
                b"processed" if path.suffix == ".jpg" else path.read_bytes()
            )
            changes.append(PathChange(path, destination))
        seen.append(target)
        return OperationResult(
            "succeeded", path_changes=tuple(changes), stats={"upscaled_bw": 1}
        )

    global_config.upscaler.device = "auto"
    node = new_node("upscale", global_config)
    node.params["device"] = "cpu"
    monkeypatch.setattr(type(executor.service), "upscale", upscale)
    output, result = executor.execute(node, original)
    assert result.status == "succeeded", result.issues
    assert output.root == seen[0]
    assert output.origins["book/pages/1.png"] == original.origins["book/pages/1.jpg"]
    assert output.origins["book/pages/1.png"].mtime_ns == 321
    assert output.source_sizes["source.zip!/removed.url"] == 123
    assert not output.archive_origins and not output.include_archives
    assert (output.root / "book/accepted.XML").exists() is preserve_whitelist
    assert (root / "book/pages/1.jpg").read_bytes() == b"page"
    assert "accepted.xml" not in executor.config.extensions.misc_whitelist
    assert not result.report_paths


@pytest.mark.parametrize(
    "outcome", ["failed", "partial", "cancelled", "missing", "outside", "duplicate"]
)
def test_upscale_incomplete_results_keep_old_dataset_and_recovery_copy(
    node_environment, global_config, monkeypatch, outcome
):
    executor, root, dataset, _ = node_environment
    _write(root, {"1.jpg": b"original", "2.jpg": b"second"})
    original = dataset()
    created = []

    def upscale(source, target, options, *, report_dir):
        target.mkdir()
        destination = target / "1.png"
        destination.write_bytes(b"recovery")
        created.append(destination)
        changes = [PathChange(source / "1.jpg", destination)]
        if outcome == "outside":
            changes = [PathChange(source / "1.jpg", source / "1.jpg")]
        elif outcome == "duplicate":
            changes *= 2
        status = (
            outcome if outcome in {"failed", "partial", "cancelled"} else "succeeded"
        )
        return OperationResult(status, path_changes=tuple(changes))

    monkeypatch.setattr(executor.service, "upscale", upscale)
    output, result = executor.execute(new_node("upscale", global_config), original)
    assert output is original and result.status != "succeeded"
    assert (root / "1.jpg").read_bytes() == b"original"
    assert (root / "2.jpg").read_bytes() == b"second"
    assert created[0].read_bytes() == b"recovery"


@pytest.mark.parametrize("enough_space", [False, True])
def test_workflow_upscale_checks_pending_copies_without_whole_book_precheck(
    node_environment, global_config, monkeypatch, enough_space
):
    executor, root, dataset, _ = node_environment
    # 损坏图片应原样保留并报告警告；不需要模型或推理环境。
    source = root / "1.png"
    source.write_bytes(b"broken image")
    original_bytes = source.read_bytes()
    original = dataset()
    free = 1024 * 1024 + len(original_bytes) - (not enough_space)
    monkeypatch.setattr(
        "koma.core.upscale.processor.shutil.disk_usage",
        lambda path: SimpleNamespace(free=free),
    )
    output, result = executor.execute(new_node("upscale", global_config), original)
    assert source.read_bytes() == original_bytes
    if enough_space:
        assert result.status == "succeeded", result.issues
        assert (output.root / "1.png").read_bytes() == original_bytes
    else:
        assert output is original and result.status == "failed"
        assert result.issues
        assert not list((executor.run_dir / ".work").rglob("publish/1.png"))


def test_upscale_png_collision_fails_before_inference(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    Image.new("RGB", (2, 2), "black").save(root / "1.jpg")
    Image.new("RGB", (2, 2), "white").save(root / "1.png")
    engine = Mock(side_effect=AssertionError("不能开始推理"))
    monkeypatch.setattr("koma.core.upscale.engine.UpscaleEngine.process", engine)
    original = dataset()
    output, result = executor.execute(new_node("upscale", global_config), original)
    assert output is original and result.status == "failed"
    assert result.issues and "冲突" in result.issues[0].message
    engine.assert_not_called()
    assert (root / "1.jpg").is_file() and (root / "1.png").is_file()


def test_upscale_late_cancellation_retains_current_unit_and_staged_outputs(
    node_environment, global_config, monkeypatch
):
    executor, root, dataset, _ = node_environment
    _write(root, {"1.jpg": b"original"})
    staged = []

    def upscale(source, target, options, *, report_dir):
        target.mkdir()
        destination = target / "1.png"
        destination.write_bytes(b"recovery")
        result = OperationResult(
            "succeeded",
            path_changes=(PathChange(source / "1.jpg", destination),),
            conversion_results=(
                ConversionResult(
                    source / "1.jpg",
                    status=Status.SUCCEEDED,
                    output_path=destination,
                    action="upscale",
                ),
            ),
        )
        staged.append(destination)
        executor.control.results.append(result)
        executor.control.cancel()
        return result

    monkeypatch.setattr(executor.service, "upscale", upscale)
    with pytest.raises(TaskCancelled):
        executor.execute(new_node("upscale", global_config), dataset())
    assert executor.control.results[0].status == "cancelled"
    assert executor.control.results[0].conversion_results[0].action == "upscale"
    assert staged[0].read_bytes() == b"recovery"
    assert (root / "1.jpg").read_bytes() == b"original"
