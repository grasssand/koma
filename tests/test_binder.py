import shutil
import zipfile
from itertools import permutations
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from koma.core.archive import ArchiveHandler, ExtractResult
from koma.core.binder import Binder, BindResult
from koma.core.file_safety import move_no_replace
from koma.core.operation_models import BindOptions, validate_options
from koma.core.task import PathChange, TaskCancelled, TaskControl


@pytest.mark.parametrize("prefix", ["../", "nested/", "bad:name"])
def test_binder_rejects_invalid_prefix_before_creating_output(binder_setup, prefix):
    binder, tmp, out_dir, _ = binder_setup
    source = tmp / "page.jpg"
    source.write_bytes(b"page")

    with pytest.raises(ValueError):
        binder.run([source], {"prefix": prefix})

    assert not out_dir.exists()


@pytest.mark.parametrize("start_index", [-1, "1", True, 1.5])
def test_binder_rejects_invalid_start_index(binder_setup, start_index):
    binder, tmp, out_dir, _ = binder_setup
    source = tmp / "page.jpg"
    source.write_bytes(b"page")

    with pytest.raises(ValueError, match="起始序号必须是非负整数"):
        binder.run([source], {"start_index": start_index})

    assert not out_dir.exists()


def test_bind_whitelist_defaults_enabled():
    options = BindOptions()
    assert options.preserve_whitelist is True
    validate_options(options)


@pytest.mark.parametrize("value", [1, "true", None])
def test_bind_whitelist_option_requires_bool(binder_setup, value):
    binder, tmp, output, _ = binder_setup
    image = tmp / "page.jpg"
    image.write_bytes(b"image")

    with pytest.raises(ValueError, match="preserve_whitelist"):
        validate_options(BindOptions(preserve_whitelist=value))
    with pytest.raises(ValueError, match="preserve_whitelist"):
        binder.run([image], {"preserve_whitelist": value})

    assert not output.exists()
    assert image.read_bytes() == b"image"


def test_binder_rejects_output_over_input(binder_setup):
    binder, tmp, _, _ = binder_setup
    source = tmp / "000.jpg"
    source.write_bytes(b"keep original")
    binder.output_dir = tmp

    with pytest.raises(ValueError, match="输出目标与输入文件冲突"):
        binder.run([source])

    assert source.read_bytes() == b"keep original"
    assert not list(tmp.glob(".koma-binder-*"))


def test_binder_staging_failure_preserves_all_old_results(binder_setup):
    binder, tmp, out_dir, _ = binder_setup
    first = tmp / "first.jpg"
    second = tmp / "second.jpg"
    first.write_bytes(b"first input")
    second.write_bytes(b"second input")
    out_dir.mkdir()
    old_first = out_dir / "previous-first.jpg"
    old_second = out_dir / "previous-second.jpg"
    old_first.write_bytes(b"old first")
    old_second.write_bytes(b"old second")
    calls = 0

    def fail_second_stage(src, dst):
        nonlocal calls
        calls += 1
        if calls == 2:
            Path(dst).write_bytes(b"partial stage")
            raise OSError("staging failed")
        Path(dst).write_bytes(Path(src).read_bytes())

    with (
        patch("koma.core.binder.shutil.copy2", side_effect=fail_second_stage),
        pytest.raises(OSError, match="staging failed"),
    ):
        binder.run([first, second])

    assert old_first.read_bytes() == b"old first"
    assert old_second.read_bytes() == b"old second"
    assert not (out_dir / "000.jpg").exists()
    assert not (out_dir / "001.jpg").exists()
    assert not list(out_dir.glob(".koma-binder-*"))


def test_binder_archive_extract_failure_is_reported(binder_setup):
    binder, tmp, out_dir, mock_handler = binder_setup
    archive = tmp / "chapter.zip"
    archive.write_bytes(b"not a real archive")
    out_dir.mkdir()
    target = out_dir / "000.jpg"
    target.write_bytes(b"old result")
    mock_handler.extract.side_effect = OSError("解压失败")

    with pytest.raises(OSError, match="解压失败"):
        binder.run([archive])

    assert target.read_bytes() == b"old result"


def test_binder_real_archives_with_same_logical_name(tmp_path, ext_config):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first_archive = first_dir / "chapter.zip"
    second_archive = second_dir / "chapter.zip"
    with zipfile.ZipFile(first_archive, "w") as archive:
        archive.writestr("001.jpg", b"first archive image")
    with zipfile.ZipFile(second_archive, "w") as archive:
        archive.writestr("001.jpg", b"second archive image")

    out_dir = tmp_path / "output"
    binder = Binder(out_dir, ext_config, ArchiveHandler(ext_config))
    result = binder.run([first_archive, second_archive])
    assert result.path_changes == [
        PathChange(first_archive.resolve(), out_dir / "000.jpg", "001.jpg"),
        PathChange(second_archive.resolve(), out_dir / "001.jpg", "001.jpg"),
    ]
    assert result.report_paths == []

    assert (out_dir / "000.jpg").read_bytes() == b"first archive image"
    assert (out_dir / "001.jpg").read_bytes() == b"second archive image"


@pytest.fixture
def binder_setup(tmp_path, ext_config):
    out_dir = tmp_path / "output"
    mock_archive = MagicMock()
    return Binder(out_dir, ext_config, mock_archive), tmp_path, out_dir, mock_archive


def test_scan_folder_images(binder_setup):
    """测试文件夹扫描"""
    binder, tmp, _, _ = binder_setup
    src = tmp / "folder"
    src.mkdir()
    (src / "10.jpg").touch()
    (src / "002.png").touch()
    (src / "ignore.txt").touch()

    imgs = binder._scan_folder_images(src)
    names = [p.name for p in imgs]
    # 验证自然排序
    assert names == ["002.png", "10.jpg"]


def test_binder_recursively_collects_images_in_natural_path_order(binder_setup):
    """相同页名不丢目录来源，按章节和页码自然序进入原有扁平输出。"""
    binder, tmp, out_dir, handler = binder_setup
    folder = tmp / "漫画"
    relative_paths = [
        "第2话/2.jpg",
        "第2话/10.jpg",
        "第10话/内页/2.jpg",
    ]
    for relative in reversed(relative_paths):
        image = folder / relative
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_text(relative, encoding="utf-8")
    for relative in ("第2话/说明.txt", "第2话/.hidden.jpg", ".缓存/page.jpg"):
        ignored = folder / relative
        ignored.parent.mkdir(parents=True, exist_ok=True)
        ignored.write_text("忽略", encoding="utf-8")

    result = binder.run([folder], {"prefix": "page_", "start_index": 7})

    assert result.path_changes == [
        PathChange(folder / relative, out_dir / f"page_{index:03d}.jpg")
        for index, relative in enumerate(relative_paths, start=7)
    ]
    for change, relative in zip(result.path_changes, relative_paths, strict=True):
        assert change.new_path.read_text(encoding="utf-8") == relative
        assert change.old_path.read_text(encoding="utf-8") == relative
    handler.extract.assert_not_called()


def test_binder_directory_includes_nested_archive_images_and_metadata(
    tmp_path, ext_config
):
    folder = tmp_path / "漫画"
    folder.mkdir()
    direct = folder / "10.jpg"
    direct.write_bytes(b"direct page")
    archive = folder / "chapter.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("pages/2.jpg", b"archive page")
        stream.writestr("pages/ComicInfo.xml", b"archive metadata")
    handler = ArchiveHandler(ext_config)
    handler.seven_zip = None
    output = tmp_path / "output"

    result = Binder(output, ext_config, handler).run([folder])

    archived_image = next(
        change
        for change in result.path_changes
        if change.source_member == "pages/2.jpg"
    )
    archived_metadata = next(
        change
        for change in result.path_changes
        if change.source_member == "pages/ComicInfo.xml"
    )
    assert archived_image.old_path == archive
    assert archived_image.new_path.read_bytes() == b"archive page"
    assert archived_metadata.old_path == archive
    assert archived_metadata.new_path == output / "ComicInfo.xml"
    assert archived_metadata.new_path.read_bytes() == b"archive metadata"
    assert direct.read_bytes() == b"direct page"


def test_bind_list_sequence_tracks_model_reordering(tmp_path, monkeypatch):
    """序号取自当前行，移动素材和移除素材后均重新编号。"""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import QModelIndex
    from PySide6.QtWidgets import QApplication

    from koma.ui.pages.bind import _BindPathList

    application = QApplication.instance() or QApplication([])
    widget = _BindPathList()
    paths = [tmp_path / name for name in ("2.jpg", "10.jpg", "封面.jpg")]
    widget.add_paths(paths)
    model = widget.model()
    delegate = widget.itemDelegate()

    def displayed_order():
        return [
            (delegate.sequence_text(model.index(row, 0)), path)
            for row, path in enumerate(widget.paths())
        ]

    assert displayed_order() == list(zip(("1", "2", "3"), paths, strict=True))
    assert model.moveRows(QModelIndex(), 2, 1, QModelIndex(), 0)
    assert displayed_order() == [("1", paths[2]), ("2", paths[0]), ("3", paths[1])]
    item = widget.takeItem(2)
    widget.insertItem(0, item)
    assert displayed_order() == [("1", paths[1]), ("2", paths[2]), ("3", paths[0])]
    widget.takeItem(1)
    assert displayed_order() == [("1", paths[1]), ("2", paths[0])]
    assert delegate.sequence_text(QModelIndex()) == ""
    widget.close()
    application.processEvents()


def test_binder_run_mixed_inputs(binder_setup):
    """测试核心流程：混合输入源 (图片 + 文件夹 + 压缩包)"""
    binder, tmp, out_dir, mock_handler = binder_setup

    img1 = tmp / "cover.jpg"
    img1.touch()
    archive = tmp / "ch1.zip"
    archive.touch()
    folder = tmp / "ch2"
    folder.mkdir()
    (folder / "p1.jpg").touch()

    # 模拟解压结果
    mock_extract_path = tmp / "extracted"
    mock_extract_path.mkdir()
    (mock_extract_path / "arc_p1.jpg").touch()
    mock_handler.extract.return_value = ExtractResult(
        mock_extract_path,
        {"arc_p1.jpg": mock_extract_path / "arc_p1.jpg"},
    )

    progress_cb = MagicMock()
    options = {"prefix": "test_", "start_index": 5}
    binder.run([img1, archive, folder], options, progress_callback=progress_cb)

    dest_files = sorted(out_dir.iterdir())
    assert len(dest_files) == 3
    # 顺序：cover -> extracted -> folder
    assert dest_files[0].name.endswith(".jpg")
    assert dest_files[0].name.startswith("test_005")  # cover

    assert mock_handler.extract.called
    assert progress_cb.call_count >= 3


def test_binder_empty_input(binder_setup):
    """测试空输入"""
    binder, _, out_dir, _ = binder_setup
    binder.run([])
    assert not out_dir.exists()


def test_binder_non_existent_path(binder_setup):
    """测试不存在的路径"""
    binder, tmp, out_dir, _ = binder_setup
    binder.run([tmp / "ghost.jpg"])
    assert not list(out_dir.iterdir())


@pytest.mark.parametrize("name", ["000.jpg", "readme.txt"])
def test_binder_rejects_existing_destination_before_staging(binder_setup, name):
    """最后来源仅替代队列中的同名元数据，绝不覆盖用户已有输出。"""
    binder, tmp, out_dir, _ = binder_setup
    image = tmp / "new.jpg"
    first = tmp / "first/readme.txt"
    second = tmp / "second/readme.txt"
    image.write_bytes(b"image")
    for metadata in (first, second):
        metadata.parent.mkdir()
        metadata.write_text(metadata.parent.name)
    out_dir.mkdir()
    existing = out_dir / name
    existing.write_bytes(b"old result")

    with (
        patch("koma.core.binder.shutil.copy2") as copy,
        pytest.raises(FileExistsError, match="输出目标已存在"),
    ):
        binder.run([image, first, second])

    copy.assert_not_called()
    assert existing.read_bytes() == b"old result"
    assert list(out_dir.iterdir()) == [existing]
    assert image.read_bytes() == b"image"
    assert first.read_text() == "first"
    assert second.read_text() == "second"


def test_binder_publish_failure_rolls_back_new_outputs(binder_setup, monkeypatch):
    """后续发布失败时，移除本次已发布文件并保留无关旧输出。"""
    binder, tmp, out_dir, _ = binder_setup
    first = tmp / "first.jpg"
    second = tmp / "second.jpg"
    first.write_bytes(b"new first")
    second.write_bytes(b"new second")
    out_dir.mkdir()
    previous = out_dir / "previous.jpg"
    previous.write_bytes(b"old result")

    def fail_second_publish(source, target):
        if Path(target).name == "001.jpg":
            raise PermissionError("publication failed")
        return move_no_replace(source, target)

    monkeypatch.setattr("koma.core.binder.move_no_replace", fail_second_publish)
    with pytest.raises(PermissionError, match="publication failed"):
        binder.run([first, second])

    assert previous.read_bytes() == b"old result"
    assert list(out_dir.iterdir()) == [previous]
    assert first.read_bytes() == b"new first"
    assert second.read_bytes() == b"new second"


def test_binder_rejects_hard_link_to_input(binder_setup):
    """输出目标即使换了路径名，也不能通过硬链接覆盖输入实体。"""
    binder, tmp, out_dir, _ = binder_setup
    source = tmp / "chapter" / "page.jpg"
    source.parent.mkdir()
    source.write_bytes(b"keep input")
    out_dir.mkdir()
    try:
        (out_dir / "000.jpg").hardlink_to(source)
    except OSError:
        pytest.skip("当前文件系统不支持硬链接")

    with pytest.raises(ValueError, match="输出目标与输入文件冲突"):
        binder.run([source])

    assert source.read_bytes() == b"keep input"
    assert (out_dir / "000.jpg").read_bytes() == b"keep input"


def test_binder_empty_result_contract(binder_setup):
    """无输入仍不创建输出，返回明确的空结果。"""
    binder, _, out_dir, _ = binder_setup
    assert binder.run([]) == BindResult()
    assert not out_dir.exists()


def test_binder_cancel_during_staging_keeps_previous_outputs(binder_setup):
    """暂存期间取消不发布任何新页，也不改已有结果。"""
    binder, tmp, out_dir, _ = binder_setup
    pages = [tmp / "first.jpg", tmp / "second.jpg"]
    for page in pages:
        page.write_bytes(b"new")
    out_dir.mkdir()
    (out_dir / "previous.jpg").write_bytes(b"old")
    control = TaskControl("bind", lambda event: None)

    def progress(current, total, message):
        if message.startswith("暂存:"):
            control.cancel()

    with pytest.raises(TaskCancelled):
        binder.run(pages, progress_callback=progress, control=control)
    assert (out_dir / "previous.jpg").read_bytes() == b"old"
    assert not (out_dir / "000.jpg").exists()
    assert not (out_dir / "001.jpg").exists()
    assert not list(out_dir.glob(".koma-binder-*"))


def test_binder_cancel_during_publish_finishes_transaction(binder_setup):
    """发布开始后的取消延迟到完整提交之后，映射仍可交给服务记录。"""
    binder, tmp, out_dir, _ = binder_setup
    pages = [tmp / "first.jpg", tmp / "second.jpg"]
    for index, page in enumerate(pages):
        page.write_bytes(str(index).encode())
    control = TaskControl("bind", lambda event: None)

    def progress(current, total, message):
        if message.startswith("导出:"):
            control.cancel()
            control.checkpoint()

    result = binder.run(pages, progress_callback=progress, control=control)
    assert result.path_changes == [
        PathChange(pages[0], out_dir / "000.jpg"),
        PathChange(pages[1], out_dir / "001.jpg"),
    ]
    assert (out_dir / "000.jpg").read_bytes() == b"0"
    assert (out_dir / "001.jpg").read_bytes() == b"1"
    with pytest.raises(TaskCancelled):
        control.checkpoint()


def test_binder_nested_archive_sources_survive_temp_cleanup(tmp_path, ext_config):
    """来源为原包与原始成员名，不能返回已经删除的解压暂存页。"""
    archive = tmp_path / "章节.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("内层/pages/01.jpg", b"page")
    handler = ArchiveHandler(ext_config)
    handler.seven_zip = None
    binder = Binder(tmp_path / "output", ext_config, handler)
    result = binder.run([archive])
    assert result.path_changes == [
        PathChange(archive, tmp_path / "output" / "000.jpg", "内层/pages/01.jpg")
    ]
    assert result.path_changes[0].old_path.is_absolute()
    assert result.path_changes[0].new_path.is_absolute()


def test_binder_cancelled_archive_collection_does_not_create_output(binder_setup):
    """归档解压取消不能被当作空输入或失败后的继续。"""
    binder, tmp, out_dir, handler = binder_setup
    archive = tmp / "chapter.zip"
    archive.touch()
    handler.extract.side_effect = TaskCancelled("cancelled")
    control = TaskControl("bind", lambda event: None)
    with pytest.raises(TaskCancelled):
        binder.run([archive], control=control)
    handler.extract.assert_called_once()
    assert handler.extract.call_args.kwargs["control"] is control
    assert not out_dir.exists()


def test_binder_cancel_during_failed_publish_completes_rollback(
    binder_setup, monkeypatch
):
    """发布失败和取消同时发生时，先回滚本次输出再传播失败。"""
    binder, tmp, out_dir, _ = binder_setup
    pages = [tmp / "first.jpg", tmp / "second.jpg"]
    for page in pages:
        page.write_bytes(b"new")
    out_dir.mkdir()
    previous = out_dir / "previous.jpg"
    previous.write_bytes(b"old result")
    control = TaskControl("bind", lambda event: None)

    def fail_second_publish(source, target):
        if Path(source).name == "00000002.jpg":
            control.cancel()
            raise PermissionError("publish failed")
        return move_no_replace(source, target)

    monkeypatch.setattr("koma.core.binder.move_no_replace", fail_second_publish)
    with pytest.raises(PermissionError, match="publish failed"):
        binder.run(pages, control=control)
    assert previous.read_bytes() == b"old result"
    assert list(out_dir.iterdir()) == [previous]
    assert not list(out_dir.glob(".koma-binder-*"))
    with pytest.raises(TaskCancelled):
        control.checkpoint()


def test_binder_preserves_nested_whitelist_files(binder_setup):
    """白名单按文件名扁平输出；不同目录的同名文件也只保留最后来源。"""
    binder, tmp, out_dir, _ = binder_setup
    folder = tmp / "来源"
    for relative in (
        "第2话/page.jpg",
        "ComicInfo.xml",
        "第2话/README.TXT",
        "第2话/other.txt",
        "__MACOSX/readme.txt",
    ):
        source = folder / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(relative, encoding="utf-8")

    result = binder.run([folder])

    assert (out_dir / "000.jpg").read_text(encoding="utf-8") == "第2话/page.jpg"
    assert (out_dir / "ComicInfo.xml").read_text(encoding="utf-8") == "ComicInfo.xml"
    assert (out_dir / "README.TXT").read_text(encoding="utf-8") == "第2话/README.TXT"
    assert not (out_dir / "第2话").exists()
    assert not (out_dir / "__MACOSX").exists()
    assert len(result.path_changes) == 3
    assert (
        PathChange(folder / "第2话/README.TXT", out_dir / "README.TXT")
        in result.path_changes
    )
    assert (folder / "__MACOSX/readme.txt").read_text(
        encoding="utf-8"
    ) == "__MACOSX/readme.txt"


def test_binder_preserves_archive_whitelist_members(tmp_path, ext_config):
    """只含白名单成员的归档也能完整发布并保留原包来源。"""
    archive = tmp_path / "来源.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("章节/ComicInfo.xml", b"metadata")
    handler = ArchiveHandler(ext_config)
    handler.seven_zip = None
    output = tmp_path / "output"

    result = Binder(output, ext_config, handler).run([archive])

    assert (output / "ComicInfo.xml").read_bytes() == b"metadata"
    assert result.path_changes == [
        PathChange(archive, output / "ComicInfo.xml", "章节/ComicInfo.xml")
    ]


@pytest.mark.parametrize("kind", ["directory", "file", "archive"])
@pytest.mark.parametrize("order", [(0, 1), (1, 0), (0, 1, 0)])
def test_binder_last_selected_metadata_wins(binder_setup, kind, order):
    """真实目录、文件与归档允许重复入队，只发布队列最后来源及其映射。"""
    binder, tmp, out_dir, _ = binder_setup
    binder.archive_handler = ArchiveHandler(binder.ext_config)
    binder.archive_handler.seven_zip = None
    inputs = []
    for name in ("first", "second"):
        folder = tmp / name
        folder.mkdir()
        metadata = folder / "readme.txt"
        metadata.write_text(name)
        if kind == "directory":
            inputs.append(folder)
        elif kind == "file":
            inputs.append(metadata)
        else:
            archive = folder / "book.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("readme.txt", name.encode())
            inputs.append(archive)
    inputs = [inputs[index] for index in order]
    winner = inputs[-1]
    original_archives = {
        path: path.read_bytes() for path in inputs if path.suffix == ".zip"
    }

    result = binder.run(inputs)

    expected_source = winner / "readme.txt" if kind == "directory" else winner
    assert result.path_changes == [
        PathChange(
            expected_source,
            out_dir / "readme.txt",
            "readme.txt" if kind == "archive" else None,
        )
    ]
    assert result.report_paths == []
    expected_content = ("first", "second")[order[-1]]
    assert (out_dir / "readme.txt").read_text() == expected_content
    assert not list(out_dir.glob(".koma-binder-*"))
    for name in ("first", "second"):
        assert (tmp / name / "readme.txt").read_text() == name
    for path, original in original_archives.items():
        assert path.read_bytes() == original


def test_binder_metadata_case_alias_uses_last_selected_path(binder_setup):
    binder, tmp, out_dir, _ = binder_setup
    first = tmp / "first/README.TXT"
    second = tmp / "second/readme.txt"
    for path in (first, second):
        path.parent.mkdir()
        path.write_text(path.parent.name)

    result = binder.run([first, second])

    assert result.path_changes == [PathChange(second, out_dir / second.name)]
    assert (out_dir / second.name).read_text() == "second"
    assert [path.name for path in out_dir.iterdir()] == [second.name]


def test_binder_metadata_winner_cannot_overwrite_another_input(binder_setup):
    binder, tmp, _, _ = binder_setup
    folders = [tmp / "first", tmp / "second"]
    for folder in folders:
        folder.mkdir()
        (folder / "readme.txt").write_text(folder.name)
    binder.output_dir = folders[0]

    with pytest.raises(ValueError, match="输出目标与输入文件冲突"):
        binder.run(folders)

    for folder in folders:
        assert (folder / "readme.txt").read_text() == folder.name
    assert not list(folders[0].glob(".koma-binder-*"))


@pytest.mark.parametrize("kind", ["directory", "file", "archive"])
def test_binder_can_disable_whitelist_copy(binder_setup, kind):
    binder, tmp, out_dir, _ = binder_setup
    folder = tmp / "source"
    folder.mkdir()
    image = folder / "page.jpg"
    image.write_bytes(b"image")
    metadata_paths = [
        folder / "ComicInfo.xml",
        folder / "第2话/comicinfo.xml",
        folder / "第10话/COMICINFO.XML",
    ]
    for metadata in metadata_paths:
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_bytes(b"metadata")
    if kind == "directory":
        inputs = [folder]
    elif kind == "file":
        inputs = [image, *metadata_paths]
    else:
        archive = tmp / "source.zip"
        with zipfile.ZipFile(archive, "w") as stream:
            stream.writestr("page.jpg", b"image")
            for metadata in metadata_paths:
                stream.writestr(metadata.relative_to(folder).as_posix(), b"metadata")
        binder.archive_handler = ArchiveHandler(binder.ext_config)
        binder.archive_handler.seven_zip = None
        original_archive = archive.read_bytes()
        inputs = [archive]
    out_dir.mkdir()
    previous = out_dir / "ComicInfo.xml"
    previous.write_bytes(b"old metadata")

    result = binder.run(inputs, {"preserve_whitelist": False})

    assert len(result.path_changes) == 1
    assert result.report_paths == []
    assert (out_dir / "000.jpg").read_bytes() == b"image"
    assert previous.read_bytes() == b"old metadata"
    assert {path.name for path in out_dir.iterdir()} == {"000.jpg", "ComicInfo.xml"}
    assert image.read_bytes() == b"image"
    for metadata in metadata_paths:
        assert metadata.read_bytes() == b"metadata"
    if kind == "archive":
        assert archive.read_bytes() == original_archive


def test_binder_metadata_winner_publish_failure_rolls_back(binder_setup):
    """只暂存最终元数据，后续发布失败时回滚胜出项且不改已有文件。"""
    binder, tmp, out_dir, _ = binder_setup
    folders = [tmp / "first", tmp / "second"]
    for folder in folders:
        folder.mkdir()
        (folder / "readme.txt").write_text(folder.name)
    extra = folders[-1] / "nested/ComicInfo.xml"
    extra.parent.mkdir()
    extra.write_bytes(b"extra metadata")
    out_dir.mkdir()
    previous = out_dir / "previous.txt"
    previous.write_bytes(b"old result")

    def fail_extra(staged, destination):
        if destination.name == extra.name:
            raise OSError("metadata publish failed")
        return move_no_replace(staged, destination)

    with (
        patch("koma.core.binder.shutil.copy2", wraps=shutil.copy2) as copy,
        patch("koma.core.binder.move_no_replace", side_effect=fail_extra),
        pytest.raises(OSError, match="metadata publish failed"),
    ):
        binder.run(folders)

    assert [call.args[0] for call in copy.call_args_list] == [
        folders[-1] / "readme.txt",
        extra,
    ]
    assert previous.read_bytes() == b"old result"
    assert list(out_dir.iterdir()) == [previous]
    for folder in folders:
        assert (folder / "readme.txt").read_text() == folder.name
    assert extra.read_bytes() == b"extra metadata"


def test_binder_whitelist_publish_failure_rolls_back_images(binder_setup):
    """白名单发布失败时移除本次图片，保留无关旧输出与全部来源。"""
    binder, tmp, out_dir, _ = binder_setup
    folder = tmp / "source"
    (folder / "nested").mkdir(parents=True)
    (folder / "page.jpg").write_bytes(b"new image")
    (folder / "nested/readme.txt").write_bytes(b"metadata")
    out_dir.mkdir()
    previous = out_dir / "previous.jpg"
    previous.write_bytes(b"old image")

    def fail_metadata(staged, destination):
        if destination.name == "readme.txt":
            raise OSError("metadata publish failed")
        return move_no_replace(staged, destination)

    with (
        patch("koma.core.binder.move_no_replace", side_effect=fail_metadata),
        pytest.raises(OSError, match="metadata publish failed"),
    ):
        binder.run([folder])

    assert previous.read_bytes() == b"old image"
    assert list(out_dir.iterdir()) == [previous]
    assert (folder / "page.jpg").read_bytes() == b"new image"
    assert (folder / "nested/readme.txt").read_bytes() == b"metadata"


def test_binder_flat_whitelist_ignores_original_parent_conflicts(binder_setup):
    """原相对目录不再成为输出父路径，不与用户已有同名文件冲突。"""
    binder, tmp, out_dir, _ = binder_setup
    folder = tmp / "source"
    (folder / "nested").mkdir(parents=True)
    metadata = folder / "nested/readme.txt"
    metadata.write_bytes(b"metadata")
    out_dir.mkdir()
    (out_dir / "nested").write_bytes(b"keep")

    result = binder.run([folder])

    assert result.path_changes == [PathChange(metadata, out_dir / "readme.txt")]
    assert (out_dir / "nested").read_bytes() == b"keep"
    assert (out_dir / "readme.txt").read_bytes() == b"metadata"
    assert not list(out_dir.glob(".koma-binder-*"))


@pytest.mark.parametrize("kind", ["directory", "archive"])
def test_binder_nested_metadata_uses_natural_order_not_creation_order(
    binder_setup, kind
):
    """不同子路径、不同大小写的白名单同名文件按自然序只选最后一个。"""
    binder, tmp, out_dir, _ = binder_setup
    entries = {
        "第10话/CoMiCiNfO.XmL": b"last",
        "第2话/comicinfo.xml": b"second",
        "ComicInfo.xml": b"first",
    }
    if kind == "directory":
        source = tmp / "source"
        for relative, content in entries.items():
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        expected_source = source / "第10话/CoMiCiNfO.XmL"
        member = None
    else:
        source = tmp / "source.zip"
        with zipfile.ZipFile(source, "w") as stream:
            for relative, content in entries.items():
                stream.writestr(relative, content)
        original_archive = source.read_bytes()
        binder.archive_handler = ArchiveHandler(binder.ext_config)
        binder.archive_handler.seven_zip = None
        expected_source = source
        member = "第10话/CoMiCiNfO.XmL"

    with patch("koma.core.binder.shutil.copy2", wraps=shutil.copy2) as copy:
        result = binder.run([source])

    assert copy.call_count == 1
    assert result.path_changes == [
        PathChange(expected_source, out_dir / "CoMiCiNfO.XmL", member)
    ]
    assert result.report_paths == []
    assert [path.name for path in out_dir.iterdir()] == ["CoMiCiNfO.XmL"]
    assert (out_dir / "CoMiCiNfO.XmL").read_bytes() == b"last"
    if kind == "directory":
        for relative, content in entries.items():
            assert (source / relative).read_bytes() == content
    else:
        assert source.read_bytes() == original_archive


@pytest.mark.parametrize("order", tuple(permutations(("directory", "archive", "file"))))
def test_binder_mixed_metadata_sources_follow_input_queue(binder_setup, order):
    """目录、归档及显式文件没有类型优先级，队列最后来源胜出。"""
    binder, tmp, out_dir, _ = binder_setup
    folder = tmp / "directory"
    directory_metadata = folder / "nested/comicinfo.xml"
    directory_metadata.parent.mkdir(parents=True)
    directory_metadata.write_bytes(b"directory")
    archive = tmp / "archive.zip"
    member = "metadata/COMICINFO.XML"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(member, b"archive")
    original_archive = archive.read_bytes()
    explicit = tmp / "ComicInfo.xml"
    explicit.write_bytes(b"file")
    inputs = {"directory": folder, "archive": archive, "file": explicit}
    sources = {
        "directory": (directory_metadata, None, directory_metadata.name),
        "archive": (archive, member, "COMICINFO.XML"),
        "file": (explicit, None, explicit.name),
    }
    binder.archive_handler = ArchiveHandler(binder.ext_config)
    binder.archive_handler.seven_zip = None

    result = binder.run([inputs[kind] for kind in order])

    source, source_member, name = sources[order[-1]]
    assert result.path_changes == [PathChange(source, out_dir / name, source_member)]
    assert result.report_paths == []
    assert (out_dir / name).read_text() == order[-1]
    assert [path.name for path in out_dir.iterdir()] == [name]
    assert directory_metadata.read_bytes() == b"directory"
    assert explicit.read_bytes() == b"file"
    assert archive.read_bytes() == original_archive


@pytest.mark.parametrize("last_kind", ["directory", "archive"])
def test_binder_directory_interleaves_archive_metadata_by_natural_path(
    binder_setup, last_kind
):
    """目录与其中的归档共同按路径自然序挑选元数据，不改变图片排序编号。"""
    binder, tmp, out_dir, _ = binder_setup
    folder = tmp / "source"
    directory_label = "第10话" if last_kind == "directory" else "第2话"
    archive_label = "第2话" if last_kind == "directory" else "第10话"
    direct = folder / directory_label / "ComicInfo.xml"
    direct.parent.mkdir(parents=True)
    direct.write_bytes(b"directory metadata")
    page = direct.with_name("2.jpg")
    page.write_bytes(b"directory page")
    archive = folder / f"{archive_label}.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("第10话/COMICINFO.XML", b"archive metadata")
        stream.writestr("第2话/comicinfo.xml", b"earlier metadata")
        stream.writestr("10.jpg", b"archive page 10")
        stream.writestr("2.jpg", b"archive page 2")
    original_archive = archive.read_bytes()
    binder.archive_handler = ArchiveHandler(binder.ext_config)
    binder.archive_handler.seven_zip = None

    result = binder.run([folder], {"prefix": "page_", "start_index": 12})

    image_changes = result.path_changes[:3]
    expected_pages = [b"archive page 2", b"archive page 10", b"directory page"]
    if last_kind == "archive":
        expected_pages = [expected_pages[-1], *expected_pages[:-1]]
    assert [change.new_path.name for change in image_changes] == [
        "page_012.jpg",
        "page_013.jpg",
        "page_014.jpg",
    ]
    assert [change.new_path.read_bytes() for change in image_changes] == expected_pages
    expected_metadata = (
        PathChange(direct, out_dir / "ComicInfo.xml")
        if last_kind == "directory"
        else PathChange(archive, out_dir / "COMICINFO.XML", "第10话/COMICINFO.XML")
    )
    assert result.path_changes[3:] == [expected_metadata]
    assert expected_metadata.new_path.read_bytes() == f"{last_kind} metadata".encode()
    assert direct.read_bytes() == b"directory metadata"
    assert page.read_bytes() == b"directory page"
    assert archive.read_bytes() == original_archive


def test_binder_metadata_appearing_during_publication_is_not_overwritten(binder_setup):
    """预检后出现的用户目标也由无覆盖发布保护，已发布图片随失败回滚。"""
    binder, tmp, out_dir, _ = binder_setup
    image = tmp / "page.jpg"
    image.write_bytes(b"image")
    first = tmp / "first/readme.txt"
    second = tmp / "second/readme.txt"
    for metadata in (first, second):
        metadata.parent.mkdir()
        metadata.write_text(metadata.parent.name)

    def progress(current, total, message):
        if message == "导出: 000.jpg":
            (out_dir / "readme.txt").write_bytes(b"external metadata")

    with pytest.raises(FileExistsError):
        binder.run([image, first, second], progress_callback=progress)

    assert (out_dir / "readme.txt").read_bytes() == b"external metadata"
    assert [path.name for path in out_dir.iterdir()] == ["readme.txt"]
    assert image.read_bytes() == b"image"
    assert first.read_text() == "first"
    assert second.read_text() == "second"


def test_binder_failed_rollback_retains_staged_metadata(binder_setup, monkeypatch):
    """回滚失败保留暂存文件并明确报错，不误报成功或清除剩余资料。"""
    binder, tmp, out_dir, _ = binder_setup
    image = tmp / "page.jpg"
    metadata = tmp / "readme.txt"
    image.write_bytes(b"image")
    metadata.write_bytes(b"metadata")
    unlink = Path.unlink

    def fail_metadata(staged, destination):
        if destination.name == "readme.txt":
            raise OSError("metadata publish failed")
        return move_no_replace(staged, destination)

    def fail_rollback(path, *args, **kwargs):
        if path == out_dir / "000.jpg":
            raise PermissionError("rollback failed")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr("koma.core.binder.move_no_replace", fail_metadata)
    monkeypatch.setattr(Path, "unlink", fail_rollback)
    with pytest.raises(RuntimeError, match="发布失败且回滚未完成；暂存文件保留在"):
        binder.run([image, metadata])

    stages = list(out_dir.glob(".koma-binder-*"))
    assert len(stages) == 1
    assert (stages[0] / "00000002.txt").read_bytes() == b"metadata"
    assert (out_dir / "000.jpg").read_bytes() == b"image"
    assert not (out_dir / "readme.txt").exists()
    assert image.read_bytes() == b"image"
    assert metadata.read_bytes() == b"metadata"
