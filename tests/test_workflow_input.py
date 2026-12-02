"""输入按单元装载、归档边界、源快照和实际工作卷空间保护。"""

import errno
import os
import stat
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from koma.core.archive import ArchiveHandler
from koma.core.task import TaskCancelled, TaskControl
from koma.core.workflow import input as input_module
from koma.core.workflow import storage
from koma.core.workflow.input import InputLoader, SourceEntry, archive_size
from koma.core.workflow.model import new_node


def _manifest(root):
    entries = []
    for path in sorted([root, *root.rglob("*")]):
        info = path.lstat()
        entries.append(
            SourceEntry(
                path.relative_to(root).as_posix(),
                path.is_dir(),
                (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns),
            )
        )
    return entries


def _write(root, name, data=b"page"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _zip(root, name, members):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for member, data in members:
            archive.writestr(member, data)
    return path


@pytest.fixture
def input_case(tmp_path, global_config, monkeypatch):
    monkeypatch.setattr(ArchiveHandler, "_find_7z", lambda self: None)
    source = tmp_path / "源漫画"
    source.mkdir()
    work = tmp_path / "run" / ".work"
    work.mkdir(parents=True)
    events = []
    control = TaskControl("input", events.append)
    targets = []

    def loader(*, include_archives=True, preserve_whitelist=True, manifest=None):
        node = new_node("input", global_config)
        node.params.update(
            include_archives=include_archives,
            preserve_whitelist=preserve_whitelist,
        )
        return InputLoader(
            source,
            _manifest(source) if manifest is None else manifest,
            global_config,
            node,
            work,
            control,
            events.append,
        )

    def target():
        result = work / str(len(targets)) / source.name
        targets.append(result)
        return result

    return SimpleNamespace(
        source=source,
        work=work,
        events=events,
        control=control,
        loader=loader,
        target=target,
        config=global_config,
    )


def test_units_are_lazy_and_preserve_source_relative_structure(input_case, monkeypatch):
    case = input_case
    _write(case.source, "cover.png", b"cover")
    _write(case.source, "Chapter/1.jpg", b"chapter")
    _zip(case.source, "Chapter/inside.zip", [("nested/2.png", b"inside")])
    _zip(case.source, "book.zip", [("pages/3.webp", b"book")])
    opened = []
    original = zipfile.ZipFile

    def open_archive(path, *args, **kwargs):
        opened.append(Path(path).name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(input_module.zipfile, "ZipFile", open_archive)
    loader = case.loader()
    assert opened == []
    units = {unit.relative: unit for unit in loader.units}
    assert set(units) == {".", "Chapter", "book.zip"}
    assert loader.estimated_peak == len(b"chapter")

    loose = loader.materialize(units["."], case.target())
    assert opened == []
    assert (loose.root / "cover.png").read_bytes() == b"cover"
    assert not (loose.root / "Chapter").exists()
    assert not (loose.root / "book (zip)").exists()

    chapter = loader.materialize(units["Chapter"], case.target())
    assert set(opened) == {"inside.zip"}
    assert (chapter.root / "Chapter/1.jpg").read_bytes() == b"chapter"
    assert (chapter.root / "Chapter/inside (zip)/2.png").read_bytes() == b"inside"
    assert not (chapter.root / "Chapter/inside (zip)/nested/2.png").exists()
    assert not chapter.include_archives

    book = loader.materialize(units["book.zip"], case.target())
    assert (book.root / "book (zip)/3.webp").read_bytes() == b"book"
    assert not book.include_archives
    assert not (book.root / "book (zip)/pages").exists()


@pytest.mark.parametrize("preserve_whitelist", [False, True])
def test_archive_filtering_lineage_empty_dirs_and_no_nested_recursion(
    input_case, preserve_whitelist
):
    case = input_case
    archive = _zip(
        case.source,
        "book.zip",
        [
            ("inner/1.png", b"image"),
            ("inner/ComicInfo.xml", b"metadata"),
            ("inner/junk.url", b"filtered"),
            ("inner/nested.zip", b"not another extraction"),
            ("empty/", b""),
        ],
    )
    timestamp = 1_600_000_000_123_456_789
    os.utime(archive, ns=(timestamp, timestamp))
    snapshot = archive.read_bytes()
    stamp = archive.stat().st_mtime_ns
    loader = case.loader(preserve_whitelist=preserve_whitelist)
    dataset = loader.materialize(loader.units[0], case.target())

    assert archive.read_bytes() == snapshot
    assert archive.stat().st_mtime_ns == stamp
    assert dataset.root.name == case.source.name
    assert (dataset.root / "book (zip)/inner/1.png").read_bytes() == b"image"
    assert (dataset.root / "book (zip)/empty").is_dir()
    assert (
        dataset.root / "book (zip)/inner/ComicInfo.xml"
    ).exists() is preserve_whitelist
    assert not (dataset.root / "book (zip)/inner/junk.url").exists()
    assert not (dataset.root / "book (zip)/inner/nested.zip").exists()
    assert not (dataset.root / "book (zip)/inner/nested").exists()
    assert dataset.include_archives is False
    assert dataset.preserve_whitelist is preserve_whitelist
    assert set(dataset.origins) == {
        path.relative_to(dataset.root).as_posix()
        for path in [dataset.root, *dataset.root.rglob("*")]
    }
    origin = dataset.origins["book (zip)/inner/1.png"]
    assert origin.source_paths == (f"{archive}!/inner/1.png",)
    assert origin.mtime_ns == stamp
    assert dataset.origins["book (zip)/inner"].mtime_ns == stamp
    assert dataset.origins["book (zip)"].source_paths == (str(archive),)
    for name, content in [
        ("inner/1.png", b"image"),
        ("inner/ComicInfo.xml", b"metadata"),
        ("inner/junk.url", b"filtered"),
        ("inner/nested.zip", b"not another extraction"),
    ]:
        assert dataset.source_sizes[f"{archive}!/{name}"] == len(content)
        assert loader.source_sizes[f"{archive}!/{name}"] == len(content)
    assert dataset.source_sizes[str(archive)] == len(snapshot)
    assert not list(dataset.root.parent.glob("_input-extract-*"))


def test_single_top_level_archive_directory_is_unwrapped_with_member_lineage(
    input_case,
):
    case = input_case
    archive = _zip(
        case.source,
        "漫画包.zip",
        [
            ("漫画标题/001.png", b"page"),
            ("漫画标题/README.txt", b"metadata"),
            ("漫画标题/空目录/", b""),
        ],
    )
    loader = case.loader()

    dataset = loader.materialize(loader.units[0], case.target())

    root = dataset.root / "漫画包 (zip)"
    assert (root / "001.png").read_bytes() == b"page"
    assert (root / "README.txt").read_bytes() == b"metadata"
    assert (root / "空目录").is_dir()
    assert not (root / "漫画标题").exists()
    assert dataset.origins["漫画包 (zip)/001.png"].source_paths == (
        f"{archive}!/漫画标题/001.png",
    )
    assert dataset.source_sizes[f"{archive}!/漫画标题/001.png"] == 4


def test_archives_disabled_are_skipped_without_opening(input_case, monkeypatch):
    case = input_case
    archive = _write(case.source, "book.zip", b"invalid but disabled")
    nested = _write(case.source, "Chapter/nested.zip", b"also disabled")
    _write(case.source, "Chapter/1.png")
    opener = Mock(side_effect=AssertionError("不应读取禁用归档"))
    monkeypatch.setattr(input_module.zipfile, "ZipFile", opener)
    loader = case.loader(include_archives=False)
    units = {unit.relative: unit for unit in loader.units}
    loose = loader.materialize(units["."], case.target())
    chapter = loader.materialize(units["Chapter"], case.target())
    assert list(loose.root.iterdir()) == []
    assert (chapter.root / "Chapter/1.png").is_file()
    assert not (chapter.root / "Chapter/nested.zip").exists()
    assert str(archive) in loose.source_sizes
    assert str(nested) in chapter.source_sizes
    opener.assert_not_called()


@pytest.mark.parametrize("empty", [False, True])
def test_filtered_empty_input_still_materializes_one_valid_root(input_case, empty):
    case = input_case
    if not empty:
        _write(case.source, "junk.url", b"skip")
    loader = case.loader()
    assert len(loader.units) == 1
    assert loader.units[0].relative == "."
    dataset = loader.materialize(loader.units[0], case.target())
    assert dataset.root.is_dir()
    assert list(dataset.root.iterdir()) == []
    assert set(dataset.origins) == {"."}
    assert dataset.source_sizes == ({} if empty else {str(case.source / "junk.url"): 4})


def test_archive_expands_to_type_marked_directory_beside_same_stem_directory(
    input_case,
):
    case = input_case
    _write(case.source, "Chapter/book/1.png", b"directory page")
    archive = _zip(case.source, "Chapter/book.zip", [("2.png", b"archive page")])
    loader = case.loader()
    unit = next(unit for unit in loader.units if unit.relative == "Chapter")

    dataset = loader.materialize(unit, case.target())

    assert (dataset.root / "Chapter/book/1.png").read_bytes() == b"directory page"
    assert (dataset.root / "Chapter/book (zip)/2.png").read_bytes() == b"archive page"
    assert dataset.origins["Chapter/book (zip)/2.png"].source_paths == (
        f"{archive}!/2.png",
    )


def test_archive_expansion_uses_suffix_for_casefolded_name_conflict(input_case):
    case = input_case
    root = _manifest(case.source)[0]
    loader = case.loader(
        manifest=[
            root,
            SourceEntry("book.zip", False, (0, 0, 1, 0)),
            SourceEntry("BOOK (ZIP)", True, (0, 0, 0, 0)),
        ]
    )

    assert loader._expansion_paths["book.zip"] == "book (zip) (2)"


@pytest.mark.parametrize(
    "name",
    [
        "../escape.png",
        "/absolute.png",
        "C:/escape.png",
        "dir\\page.png",
        "page\x00.png",
    ],
)
def test_archive_rejects_zip_slip_before_extracting(input_case, monkeypatch, name):
    case = input_case
    stored_name = name.replace("\x00", "_")
    archive = _zip(case.source, "bad.zip", [(stored_name, b"bad")])
    if "\\" in name or "\x00" in name:
        raw_name = name.encode("utf-8")
        normalized_name = stored_name.replace(os.sep, "/").encode("utf-8")
        contents = archive.read_bytes()
        assert contents.count(normalized_name) == 2
        archive.write_bytes(contents.replace(normalized_name, raw_name))
    snapshot = archive.read_bytes()
    loader = case.loader()
    extract = Mock(side_effect=AssertionError("危险归档不应开始解压"))
    monkeypatch.setattr(loader.handler, "_extract_zipfile", extract)
    with pytest.raises(ValueError, match="越界路径或链接"):
        loader.materialize(loader.units[0], case.target())
    extract.assert_not_called()
    assert archive.read_bytes() == snapshot
    assert not (case.work.parent / "escape.png").exists()
    reported_name = name.split("\x00", 1)[0].replace(os.sep, "/")
    assert f"{archive}!/{reported_name}" in loader.source_sizes


def test_archive_rejects_symlink_members(input_case):
    case = input_case
    path = case.source / "bad.zip"
    info = zipfile.ZipInfo("link.png")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(info, "../outside")
    loader = case.loader()
    with pytest.raises(ValueError, match="链接"):
        loader.materialize(loader.units[0], case.target())
    assert not (case.source / "outside").exists()


@pytest.mark.parametrize(
    "members",
    [
        [("1.png", b"one"), ("1.png", b"two")],
        [("A/1.png", b"one"), ("a/2.png", b"two")],
        [("a", b"one"), ("a/1.png", b"two")],
    ],
)
def test_archive_member_collision_never_overwrites(input_case, members):
    case = input_case
    if members[0][0] == members[1][0]:
        with pytest.warns(UserWarning, match="Duplicate name"):
            _zip(case.source, "book.zip", members)
    else:
        _zip(case.source, "book.zip", members)
    loader = case.loader()
    target = case.target()
    with pytest.raises(FileExistsError, match="成员路径冲突"):
        loader.materialize(loader.units[0], target)
    assert not (target / "book (zip)").exists()


def test_copy_admits_images_and_optional_case_insensitive_whitelist(input_case):
    case = input_case
    image = _write(case.source, "Chapter/1.PNG", b"image")
    metadata = _write(case.source, "Chapter/README.TXT", b"readme")
    junk = _write(case.source, "Chapter/not-image.pdf", b"filtered")
    (case.source / "Chapter/empty").mkdir()
    loader = case.loader()
    dataset = loader.materialize(loader.units[0], case.target())
    assert (dataset.root / "Chapter/1.PNG").read_bytes() == b"image"
    assert (dataset.root / "Chapter/README.TXT").read_bytes() == b"readme"
    assert (dataset.root / "Chapter/empty").is_dir()
    assert not (dataset.root / "Chapter/not-image.pdf").exists()
    assert dataset.source_sizes == {str(image): 5, str(metadata): 6, str(junk): 8}
    assert dataset.origins["Chapter/1.PNG"].source_paths == (str(image),)


def test_source_change_before_loading_rejects_without_creating_target(input_case):
    case = input_case
    image = _write(case.source, "1.png", b"before")
    loader = case.loader()
    image.write_bytes(b"after and longer")
    target = case.target()
    with pytest.raises(RuntimeError, match="源快照已变化"):
        loader.materialize(loader.units[0], target)
    assert not target.exists()


def test_archive_change_during_read_retains_failure_scene(input_case, monkeypatch):
    case = input_case
    archive = _zip(case.source, "book.zip", [("1.png", b"image")])
    loader = case.loader()
    original = loader.handler._extract_zipfile

    def changed(path, output, **kwargs):
        result = original(path, output, **kwargs)
        with path.open("ab") as stream:
            stream.write(b"external change")
        return result

    monkeypatch.setattr(loader.handler, "_extract_zipfile", changed)
    target = case.target()
    with pytest.raises(RuntimeError, match="源快照已变化"):
        loader.materialize(loader.units[0], target)
    assert target.is_dir()
    assert f"{archive}!/1.png" in loader.source_sizes
    assert list(target.parent.glob("_input-extract-*/archive-*/book/1.png"))


def test_failed_extraction_retains_partial_scratch_and_member_sizes(
    input_case, monkeypatch
):
    case = input_case
    archive = _zip(
        case.source, "book.zip", [("1.png", b"image"), ("junk.url", b"junk")]
    )
    loader = case.loader()

    def failed(path, output, **kwargs):
        (output / "1.png").write_bytes(b"partial")
        return False

    monkeypatch.setattr(loader.handler, "_extract_zipfile", failed)
    target = case.target()
    with pytest.raises(RuntimeError, match="解压失败"):
        loader.materialize(loader.units[0], target)
    assert list(target.parent.glob("_input-extract-*/archive-*/book/1.png"))
    assert loader.source_sizes[f"{archive}!/junk.url"] == 4
    assert archive.is_file()


def test_zip_space_guard_uses_all_declared_members_without_ratio(
    input_case, monkeypatch
):
    case = input_case
    _zip(
        case.source,
        "book.zip",
        [("1.png", b"a" * 100_000), ("junk.bin", b"b" * 200_000)],
    )
    loader = case.loader()
    guard = Mock(side_effect=OSError(errno.ENOSPC, "full"))
    extract = Mock()
    monkeypatch.setattr(input_module, "ensure_space", guard)
    monkeypatch.setattr(loader.handler, "_extract_zipfile", extract)
    with pytest.raises(OSError) as error:
        loader.materialize(loader.units[0], case.target())
    assert error.value.errno == errno.ENOSPC
    assert guard.call_args.args[1] == 300_000
    extract.assert_not_called()


def test_source_change_at_copy_admission_stops_before_output_is_opened(
    input_case, monkeypatch
):
    case = input_case
    source = _write(case.source, "1.png", b"original")
    loader = case.loader()

    def changed(*args, **kwargs):
        source.write_bytes(b"external replacement")

    monkeypatch.setattr(input_module, "ensure_space", changed)
    target = case.target()
    with pytest.raises(RuntimeError, match="源快照已变化"):
        loader.materialize(loader.units[0], target)
    assert not (target / "1.png").exists()
    assert loader.source_sizes[str(source)] == len(b"original")


def test_extraction_occurs_once_per_archive_and_never_copies_archive(
    input_case, monkeypatch
):
    case = input_case
    archive = _zip(case.source, "Chapter/book.zip", [("1.png", b"image")])
    loader = case.loader()
    extract = Mock(wraps=loader.handler._extract_zipfile)
    copy = Mock(wraps=loader._copy)
    monkeypatch.setattr(loader.handler, "_extract_zipfile", extract)
    monkeypatch.setattr(loader, "_copy", copy)
    dataset = loader.materialize(loader.units[0], case.target())
    extract.assert_called_once()
    assert extract.call_args.args[0] == archive
    copy.assert_not_called()
    assert (dataset.root / "Chapter/book (zip)/1.png").read_bytes() == b"image"


def test_archive_suffix_cannot_be_admitted_by_metadata_whitelist(input_case):
    case = input_case
    case.config.extensions.misc_whitelist.add("nested.zip")
    _zip(case.source, "book.zip", [("nested.zip", b"not extracted")])
    loader = case.loader()
    dataset = loader.materialize(loader.units[0], case.target())
    assert (dataset.root / "book (zip)").is_dir()
    assert list((dataset.root / "book (zip)").iterdir()) == []


def test_copy_space_guard_is_before_opening_output(input_case, monkeypatch):
    case = input_case
    _write(case.source, "1.png", b"image")
    loader = case.loader()
    guard = Mock(side_effect=OSError(errno.ENOSPC, "full"))
    monkeypatch.setattr(input_module, "ensure_space", guard)
    target = case.target()
    with pytest.raises(OSError):
        loader.materialize(loader.units[0], target)
    assert guard.call_args.args[1] == 5
    assert not (target / "1.png").exists()


def test_materialize_rejects_existing_or_outside_target(input_case):
    case = input_case
    _write(case.source, "1.png")
    loader = case.loader()
    with pytest.raises(ValueError, match="独占工作目录"):
        loader.materialize(loader.units[0], case.source)
    target = case.target()
    target.mkdir(parents=True)
    _write(target, "keep.png", b"existing")
    with pytest.raises(FileExistsError):
        loader.materialize(loader.units[0], target)
    assert (target / "keep.png").read_bytes() == b"existing"


def test_cancelled_loading_has_no_side_effects(input_case):
    case = input_case
    _write(case.source, "1.png")
    loader = case.loader()
    case.control.cancel()
    target = case.target()
    with pytest.raises(TaskCancelled):
        loader.materialize(loader.units[0], target)
    assert not target.exists()


def test_archive_size_zip_and_7z_metadata(input_case, monkeypatch):
    case = input_case
    path = _zip(
        case.source,
        "book.zip",
        [("1.png", b"a" * 1000), ("empty/", b""), ("junk", b"12")],
    )
    handler = ArchiveHandler(case.config.extensions)
    assert archive_size(path, handler, case.control) == 1002
    handler.seven_zip = "test-7z"
    run = Mock(
        return_value=SimpleNamespace(
            stdout=(
                b"Path = pages\nFolder = +\nSize = 0\n\n"
                b"Path = pages/1.png\nSize = 999999\n\n"
                b"Path = junk.bin\nSize = 42\n"
            )
        )
    )
    monkeypatch.setattr(input_module.subprocess, "run", run)
    assert archive_size(case.source / "book.7z", handler, case.control) == 1_000_041
    command = run.call_args.args[0]
    assert command[1:5] == ["l", "-slt", "-ba", "-sccUTF-8"]


@pytest.mark.parametrize("listing", [b"Path = 1.png\nSize = ?\n", None])
def test_unknown_7z_size_is_explicit_not_ratio(
    input_case, monkeypatch, caplog, listing
):
    case = input_case
    handler = ArchiveHandler(case.config.extensions)
    handler.seven_zip = "test-7z"
    if listing is None:
        run = Mock(side_effect=subprocess.CalledProcessError(2, ["test-7z"]))
    else:
        run = Mock(return_value=SimpleNamespace(stdout=listing))
    monkeypatch.setattr(input_module.subprocess, "run", run)
    assert archive_size(case.source / "book.7z", handler, case.control) is None
    assert "展开大小未知" in caplog.text
    assert "不能以压缩大小推导上限" in caplog.text


def test_known_7z_listing_guards_full_uncompressed_size(input_case, monkeypatch):
    case = input_case
    _write(case.source, "book.7z", b"compressed")
    loader = case.loader()
    loader.handler.seven_zip = "test-7z"
    monkeypatch.setattr(
        input_module.subprocess,
        "run",
        Mock(
            return_value=SimpleNamespace(
                stdout=b"Path = 1.png\nSize = 999999\n\nPath = junk.url\nSize = 42\n"
            )
        ),
    )
    guard = Mock(side_effect=OSError(errno.ENOSPC, "full"))
    extract = Mock()
    monkeypatch.setattr(input_module, "ensure_space", guard)
    monkeypatch.setattr(loader.handler, "_extract_7z", extract)
    with pytest.raises(OSError):
        loader.materialize(loader.units[0], case.target())
    assert guard.call_args.args[1] == 1_000_041
    extract.assert_not_called()


def test_non_zip_without_7z_fails_explicitly(input_case):
    case = input_case
    _write(case.source, "book.7z", b"archive")
    loader = case.loader()
    with pytest.raises(RuntimeError, match="未找到 7-Zip"):
        loader.materialize(loader.units[0], case.target())


def test_7z_listing_sizes_and_unknown_guard_diagnostic(input_case, monkeypatch):
    case = input_case
    archive = _write(case.source, "book.7z", b"compressed")
    loader = case.loader()
    loader.handler.seven_zip = "test-7z"
    monkeypatch.setattr(
        input_module.subprocess,
        "run",
        Mock(
            return_value=SimpleNamespace(
                stdout=b"Path = 1.png\nSize = 1234\n\nPath = junk.url\nSize = ?\n"
            )
        ),
    )
    guard = Mock()
    monkeypatch.setattr(input_module, "ensure_space", guard)

    def extract(path, output, **kwargs):
        (output / "1.png").write_bytes(b"image")
        (output / "junk.url").write_bytes(b"junk")
        return True

    monkeypatch.setattr(loader.handler, "_extract_7z", extract)
    dataset = loader.materialize(loader.units[0], case.target())
    assert guard.call_args.args[1] == 0
    assert any("展开大小未知" in event.message for event in case.events)
    assert (dataset.root / "book (7z)/1.png").read_bytes() == b"image"
    assert not (dataset.root / "book (7z)/junk.url").exists()
    assert dataset.source_sizes[f"{archive}!/junk.url"] == 4
    assert dataset.origins["book (7z)/1.png"].mtime_ns == archive.stat().st_mtime_ns


def test_space_guard_uses_existing_ancestor_and_64_mib_reserve(tmp_path, monkeypatch):
    events = []
    control = TaskControl("space", events.append)
    reserve = 64 * 1024 * 1024
    usage = Mock(return_value=SimpleNamespace(free=reserve + 99))
    monkeypatch.setattr(storage.shutil, "disk_usage", usage)
    target = tmp_path / "missing" / "another" / "file"
    with pytest.raises(OSError) as error:
        storage.ensure_space(target, 100, control, events.append, "node")
    assert error.value.errno == errno.ENOSPC
    usage.assert_called_once_with(tmp_path)
    assert events[0].node_id == "node"
    assert events[0].payload["required"] == 100
    assert events[0].payload["reserve"] == reserve
    usage.return_value.free = reserve + 100
    storage.ensure_space(target, 100, control, events.append)
    assert not target.parent.exists()


def test_tree_size_and_cancellation(tmp_path):
    events = []
    control = TaskControl("space", events.append)
    _write(tmp_path, "1.png", b"123")
    _write(tmp_path, "nested/junk", b"4567")
    (tmp_path / "empty").mkdir()
    assert storage.tree_size(tmp_path, control) == 7
    assert storage.tree_size(tmp_path / "1.png", control) == 3
    control.cancel()
    with pytest.raises(TaskCancelled):
        storage.tree_size(tmp_path, control)
    with pytest.raises(TaskCancelled):
        storage.ensure_space(tmp_path, 0, control, events.append)


def test_tree_size_rejects_symlink(tmp_path):
    target = _write(tmp_path, "1.png", b"image")
    link = tmp_path / "link.png"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("当前环境不允许创建符号链接")
    control = TaskControl("space", lambda event: None)
    with pytest.raises(ValueError, match="链接"):
        storage.tree_size(tmp_path, control)


def test_source_change_after_space_check_prevents_extraction(input_case, monkeypatch):
    case = input_case
    archive = _zip(case.source, "book.zip", [("1.png", b"image")])
    loader = case.loader()

    def changed(*args, **kwargs):
        with archive.open("ab") as stream:
            stream.write(b"external change before extraction")

    extract = Mock()
    monkeypatch.setattr(input_module, "ensure_space", changed)
    monkeypatch.setattr(loader.handler, "_extract_zipfile", extract)
    target = case.target()
    with pytest.raises(RuntimeError, match="源快照已变化"):
        loader.materialize(loader.units[0], target)
    extract.assert_not_called()
    assert list(target.parent.glob("_input-extract-*/archive-*"))


def test_copy_rejects_directory_link_inserted_at_space_admission(
    input_case, monkeypatch, tmp_path
):
    case = input_case
    source = _write(case.source, "chapter/1.png", b"source")
    loader = case.loader()
    target = case.target()
    external = tmp_path / "external"
    external.mkdir()

    def redirect(*args, **kwargs):
        chapter = target / "chapter"
        chapter.rmdir()
        try:
            chapter.symlink_to(external, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            pytest.skip(f"当前账户不能创建目录链接: {error}")

    monkeypatch.setattr(input_module, "ensure_space", redirect)
    with pytest.raises(ValueError, match="链接"):
        loader.materialize(loader.units[0], target)
    assert not (external / "1.png").exists()
    assert source.read_bytes() == b"source"


def test_readonly_extracted_member_is_writable_only_in_owned_dataset(
    input_case, monkeypatch
):
    case = input_case
    archive = _zip(case.source, "book.zip", [("1.png", b"source")])
    original = archive.read_bytes()
    loader = case.loader()
    extract = loader.handler._extract_zipfile

    def readonly(source, target, **kwargs):
        result = extract(source, target, **kwargs)
        path = target / "1.png"
        path.chmod(stat.S_IMODE(path.stat().st_mode) & ~stat.S_IWUSR)
        return result

    monkeypatch.setattr(loader.handler, "_extract_zipfile", readonly)
    dataset = loader.materialize(loader.units[0], case.target())
    page = dataset.root / "book (zip)/1.png"
    assert page.stat().st_mode & stat.S_IWUSR
    page.write_bytes(b"updated owned copy")
    assert archive.read_bytes() == original
