import zipfile
from pathlib import Path

import pytest

from koma.core.cleanup import delete_owned_path, publish_cleaned_archive
from koma.core.operation_models import CleanOptions
from koma.core.operations import OperationService
from koma.core.task import ReviewDecision, TaskCancelled, TaskControl


def service(global_config, mock_image_processor):
    instance = OperationService(
        global_config, TaskControl("clean", lambda _: None), lambda _: None
    )
    instance.processor = mock_image_processor
    return instance


def test_archive_review_preserves_unselected_members(
    tmp_path, global_config, mock_image_processor, caplog
):
    caplog.set_level("INFO", logger="koma")
    root = tmp_path / "漫画"
    root.mkdir()
    original = {
        "Thumbs.db": b"system",
        "__MACOSX/info": b"mac",
        "pages/2.png": b"page",
        "pages/ad.url": b"ad",
        "pages/readme.txt": b"keep",
    }
    global_config.extensions.misc_whitelist.update({"thumbs.db", "info"})
    source = root / "作品.zip"
    with zipfile.ZipFile(source, "w") as archive:
        for name, data in original.items():
            archive.writestr(name, data)
    before = source.read_bytes(), source.stat().st_mtime_ns
    workspace = tmp_path / "session"
    workspace.mkdir()
    output = tmp_path / "输出"
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(
        root, CleanOptions(include_archives=True), workspace, archive_output=output
    )
    assert not output.exists()
    selected = next(
        candidate.id
        for candidate in plan.candidates
        if candidate.member_path == "pages/ad.url"
    )
    result = instance.apply_clean(plan, ReviewDecision("apply", (selected,)))
    assert result.status == "succeeded"
    with zipfile.ZipFile(result.published_paths[0]) as archive:
        assert {
            name: archive.read(name)
            for name in archive.namelist()
            if not name.endswith("/")
        } == {name: data for name, data in original.items() if name != "pages/ad.url"}
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before
    assert f"{source}!/pages/ad.url" in caplog.text
    assert not any(
        str(workspace) in record.getMessage() and "已删除" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize("archived", [False, True])
def test_cleaning_classifies_files_not_directory_names(
    tmp_path, global_config, mock_image_processor, archived
):
    root = tmp_path / "input"
    root.mkdir()
    members = {
        "__MACOSX/page.jpg": b"image",
        "__MACOSX/ComicInfo.xml": b"metadata",
        ".hidden/.page.png": b"hidden image",
        ".hidden/junk.url": b"shortcut",
        "book.pdf": b"document",
        "Thumbs.db": b"whitelisted metadata",
    }
    global_config.extensions.misc_whitelist.add("thumbs.db")
    source = root / "book.zip"
    if archived:
        with zipfile.ZipFile(source, "w") as archive:
            for name, content in members.items():
                archive.writestr(name, content)
        original = source.read_bytes()
    else:
        for name, content in members.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    workspace = tmp_path / "session"
    workspace.mkdir()
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(
        root,
        CleanOptions(include_archives=archived),
        workspace,
        archive_output=tmp_path / "output" if archived else None,
    )
    assert {
        candidate.member_path
        if archived
        else candidate.path.relative_to(root).as_posix()
        for candidate in plan.candidates
    } == {".hidden/junk.url", "book.pdf"}
    result = instance.apply_clean(
        plan,
        ReviewDecision("apply", tuple(candidate.id for candidate in plan.candidates)),
        owned_root=None if archived else root,
    )
    assert result.status == "succeeded", result.issues
    expected = {
        name: content
        for name, content in members.items()
        if name not in {".hidden/junk.url", "book.pdf"}
    }
    if archived:
        assert source.read_bytes() == original
        with zipfile.ZipFile(result.published_paths[0]) as archive:
            actual = {
                name: archive.read(name)
                for name in archive.namelist()
                if not name.endswith("/")
            }
        assert actual == expected
    else:
        for name, content in expected.items():
            assert (root / name).read_bytes() == content
        assert not (root / ".hidden/junk.url").exists()
        assert not (root / "book.pdf").exists()


def test_skip_does_not_publish_or_delete(tmp_path, global_config, mock_image_processor):
    root = tmp_path / "input"
    root.mkdir()
    junk = root / "junk.url"
    junk.write_text("keep")
    workspace = tmp_path / "session"
    workspace.mkdir()
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(root, CleanOptions(), workspace)
    result = instance.apply_clean(plan, ReviewDecision("skip"), owned_root=root)
    assert result.status == "succeeded"
    assert junk.read_text() == "keep"


def test_replaced_candidate_is_retained(tmp_path, global_config, mock_image_processor):
    root = tmp_path / "input"
    root.mkdir()
    junk = root / "junk.url"
    junk.write_text("old")
    workspace = tmp_path / "session"
    workspace.mkdir()
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(root, CleanOptions(), workspace)
    junk.write_text("new entity with different size")
    result = instance.apply_clean(
        plan, ReviewDecision("apply", (plan.candidates[0].id,)), owned_root=root
    )
    assert result.status == "failed"
    assert result.issues
    assert junk.exists()


def test_original_archive_is_trashed_only_after_cleaned_package_is_published(
    tmp_path, global_config, mock_image_processor, monkeypatch
):
    import koma.core.operations as operations

    root = tmp_path / "input"
    root.mkdir()
    source = root / "book.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("page/1.png", b"page")
        archive.writestr("page/ad.url", b"ad")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    output = tmp_path / "cleaned"
    instance = service(global_config, mock_image_processor)
    options = CleanOptions(include_archives=True)
    plan = instance.analyze_clean(root, options, workspace, archive_output=output)
    selected = next(
        item.id for item in plan.candidates if item.member_path == "page/ad.url"
    )
    calls = []

    def trash_after_publish(path):
        target = Path(path)
        assert list(output.rglob("*.zip"))
        assert target == source
        calls.append(target)

    monkeypatch.setattr(operations, "send2trash", trash_after_publish)
    result = instance.apply_clean(
        plan,
        ReviewDecision("apply", (selected,)),
        delete_source_archive=True,
    )
    assert result.status == "succeeded"
    assert calls == [source]
    with zipfile.ZipFile(result.published_paths[0]) as archive:
        assert "page/ad.url" not in archive.namelist()


def test_failed_archive_pack_does_not_trash_original(
    tmp_path, global_config, mock_image_processor, monkeypatch, caplog
):
    caplog.set_level("INFO", logger="koma")
    import koma.core.operations as operations

    root = tmp_path / "input"
    root.mkdir()
    source = root / "book.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("ad.url", b"ad")
        archive.writestr("page.png", b"page")
    original = source.read_bytes()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    output = tmp_path / "cleaned"
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(
        root, CleanOptions(include_archives=True), workspace, archive_output=output
    )
    selected = next(item.id for item in plan.candidates if item.path.name == "ad.url")

    def refuse(*args, **kwargs):
        raise OSError("pack failure")

    monkeypatch.setattr(operations, "publish_cleaned_archive", refuse)
    monkeypatch.setattr(
        operations, "send2trash", lambda *_: pytest.fail("原包不得预先删除")
    )
    result = instance.apply_clean(
        plan, ReviewDecision("apply", (selected,)), delete_source_archive=True
    )
    assert result.status == "failed"
    assert result.published_paths == ()
    assert source.read_bytes() == original
    assert not any("已删除归档内容" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("packed_contents", [b"not a zip", b"empty valid zip"])
def test_invalid_cleaned_archive_never_recycles_source(
    tmp_path, global_config, mock_image_processor, monkeypatch, packed_contents
):
    import koma.core.archive as archive_module
    import koma.core.operations as operations

    root = tmp_path / "input"
    root.mkdir()
    source = root / "book.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("ad.url", b"ad")
        archive.writestr("page.png", b"page")
    original = source.read_bytes()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    output = tmp_path / "cleaned"
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(
        root, CleanOptions(include_archives=True), workspace, archive_output=output
    )
    selected = next(item.id for item in plan.candidates if item.path.name == "ad.url")

    def write_invalid(self, source_dir, archive_path, *args, **kwargs):
        if packed_contents == b"not a zip":
            archive_path.write_bytes(packed_contents)
        else:
            with zipfile.ZipFile(archive_path, "w"):
                pass
        return True

    monkeypatch.setattr(archive_module.ArchiveHandler, "pack", write_invalid)
    monkeypatch.setattr(
        operations, "send2trash", lambda *_: pytest.fail("无效新包不得回收原包")
    )
    result = instance.apply_clean(
        plan,
        ReviewDecision("apply", (selected,)),
        delete_source_archive=True,
    )
    assert result.status == "failed"
    assert result.published_paths == ()
    assert source.read_bytes() == original
    assert not list(output.rglob("book*.zip"))


def test_archive_recycle_failure_is_partial_with_real_output(
    tmp_path, global_config, mock_image_processor, monkeypatch
):
    import koma.core.operations as operations

    root = tmp_path / "input"
    root.mkdir()
    source = root / "book.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("ad.url", b"ad")
        archive.writestr("page.png", b"page")
    original = source.read_bytes()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    output = tmp_path / "cleaned"
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(
        root, CleanOptions(include_archives=True), workspace, archive_output=output
    )
    selected = next(item.id for item in plan.candidates if item.path.name == "ad.url")

    def fail_trash(_):
        raise OSError("trash unavailable")

    monkeypatch.setattr(operations, "send2trash", fail_trash)
    result = instance.apply_clean(
        plan,
        ReviewDecision("apply", (selected,)),
        delete_source_archive=True,
    )
    assert result.status == "partial"
    assert result.published_paths and result.published_paths[0].is_file()
    assert source.read_bytes() == original


def test_cancel_after_publish_keeps_original_archive(
    tmp_path, global_config, mock_image_processor, monkeypatch
):
    import koma.core.operations as operations

    root = tmp_path / "input"
    root.mkdir()
    source = root / "book.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("ad.url", b"ad")
        archive.writestr("page.png", b"page")
    original = source.read_bytes()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    output = tmp_path / "cleaned"
    control = TaskControl("clean", lambda _: None)
    instance = OperationService(global_config, control, lambda event: None)
    instance.processor = mock_image_processor
    plan = instance.analyze_clean(
        root, CleanOptions(include_archives=True), workspace, archive_output=output
    )
    selected = next(item.id for item in plan.candidates if item.path.name == "ad.url")
    original_emit = instance.emit

    def cancel_after_publish(event):
        original_emit(event)
        if event.message == "已发布清理归档":
            control.cancel()

    instance.emit = cancel_after_publish
    monkeypatch.setattr(
        operations,
        "send2trash",
        lambda *_: pytest.fail("已取消任务不得回收原包"),
    )
    with pytest.raises(TaskCancelled):
        instance.apply_clean(
            plan,
            ReviewDecision("apply", (selected,)),
            delete_source_archive=True,
        )
    result = control.results[-1]
    assert result.status == "cancelled"
    assert result.published_paths and result.published_paths[0].is_file()
    assert source.read_bytes() == original


def test_archive_recycling_rejects_workflow_copy(
    tmp_path, global_config, mock_image_processor
):
    root = tmp_path / "input"
    root.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(root, CleanOptions(), workspace)
    with pytest.raises(ValueError, match="独占副本"):
        instance.apply_clean(
            plan,
            ReviewDecision("skip"),
            owned_root=root,
            delete_source_archive=True,
        )


def test_clean_analysis_reports_indeterminate_scanning_stages(
    tmp_path, global_config, mock_image_processor
):
    root = tmp_path / "input"
    root.mkdir()
    for name in ("one.zip", "two.zip"):
        with zipfile.ZipFile(root / name, "w") as archive:
            archive.writestr("ad.url", b"ad")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    events = []
    instance = OperationService(
        global_config, TaskControl("clean", lambda _: None), events.append
    )
    instance.processor = mock_image_processor
    instance.analyze_clean(
        root,
        CleanOptions(include_archives=True),
        workspace,
        archive_output=tmp_path / "output",
    )
    progress = [event for event in events if event.kind == "progress"]
    messages = [event.message for event in progress]
    assert any("正在扫描目录" in message for message in messages)
    assert sum("正在分析归档" in message for message in messages) == 2
    assert all(event.total is None for event in progress)
    assert all(event.total is None or event.current < event.total for event in progress)


def test_owned_delete_rejects_root_and_external(tmp_path):
    owned = tmp_path / "owned"
    owned.mkdir()
    with pytest.raises(ValueError):
        delete_owned_path(owned, owned)
    external = tmp_path / "external"
    external.write_text("keep")
    with pytest.raises(ValueError):
        delete_owned_path(external, owned)
    assert external.read_text() == "keep"


def test_archive_publication_does_not_replace_existing_file(tmp_path):
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = source_root / "book.zip"
    content = tmp_path / "content"
    content.mkdir()
    (content / "page.png").write_bytes(b"image")
    output = tmp_path / "output"
    existing = output / "book.zip"
    existing.parent.mkdir()
    existing.write_bytes(b"old archive")

    published = publish_cleaned_archive(
        content, source, source_root, output, pack_format="zip"
    )

    assert published != existing
    assert existing.read_bytes() == b"old archive"
    with zipfile.ZipFile(published) as archive:
        assert archive.read("page.png") == b"image"


def test_reviewed_archive_cleanup_replaces_original_in_place(
    tmp_path, global_config, mock_image_processor, monkeypatch
):
    import koma.core.cleanup as cleanup

    root = tmp_path / "漫画"
    root.mkdir()
    source = root / "作品.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("第1话/1.jpg", b"page")
        archive.writestr("第1话/ad.url", b"ad")
    original = source.read_bytes()
    workspace = tmp_path / "session"
    workspace.mkdir()
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(root, CleanOptions(include_archives=True), workspace)
    selected = next(
        candidate.id
        for candidate in plan.candidates
        if candidate.member_path == "第1话/ad.url"
    )
    trashed = []

    def trash(path):
        original_path = Path(path)
        assert original_path == source
        assert original_path.read_bytes() == original
        trashed.append(original_path)
        original_path.unlink()

    monkeypatch.setattr(cleanup, "send2trash", trash)
    result = instance.apply_clean(plan, ReviewDecision("apply", (selected,)))

    assert result.status == "succeeded"
    assert result.path_changes[0].old_path == source
    assert trashed == [source]
    assert result.published_paths == (source,)
    assert len(trashed) == 1
    assert not list(root.glob(".koma-original-*"))
    assert source.read_bytes() != original
    with zipfile.ZipFile(source) as archive:
        assert [name for name in archive.namelist() if not name.endswith("/")] == [
            "第1话/1.jpg"
        ]


def test_reviewed_archive_cleanup_defaults_to_zip_and_keeps_trash_location(
    tmp_path, global_config, mock_image_processor, monkeypatch
):
    import koma.core.cleanup as cleanup

    root = tmp_path / "input"
    root.mkdir()
    source = root / "book.cbz"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("chapter/page.jpg", b"page")
        archive.writestr("chapter/ad.url", b"ad")
    workspace = tmp_path / "session"
    workspace.mkdir()
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(root, CleanOptions(include_archives=True), workspace)
    selected = next(
        item.id for item in plan.candidates if item.member_path == "chapter/ad.url"
    )
    trashed = []

    def trash(path):
        original_path = Path(path)
        assert original_path == source
        with zipfile.ZipFile(original_path) as archive:
            assert archive.read("chapter/ad.url") == b"ad"
        trashed.append(original_path)
        original_path.unlink()

    monkeypatch.setattr(cleanup, "send2trash", trash)
    result = instance.apply_clean(plan, ReviewDecision("apply", (selected,)))

    assert result.status == "succeeded"
    target = source.with_suffix(".zip")
    assert result.path_changes[0].new_path == target
    assert not source.exists()
    assert target.is_file()
    assert not (root / "book").exists()
    assert len(trashed) == 1
    with zipfile.ZipFile(target) as archive:
        assert [name for name in archive.namelist() if not name.endswith("/")] == [
            "chapter/page.jpg"
        ]


def test_archive_trash_failure_restores_original_and_removes_new_result(
    tmp_path, global_config, mock_image_processor, monkeypatch
):
    import koma.core.cleanup as cleanup

    root = tmp_path / "input"
    root.mkdir()
    source = root / "book.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("ad.url", b"ad")
        archive.writestr("page.jpg", b"page")
    original = source.read_bytes()
    workspace = tmp_path / "session"
    workspace.mkdir()
    instance = service(global_config, mock_image_processor)
    plan = instance.analyze_clean(root, CleanOptions(include_archives=True), workspace)
    selected = next(item.id for item in plan.candidates if item.member_path == "ad.url")

    def fail_trash(path):
        raise OSError("recycle bin unavailable")

    monkeypatch.setattr(cleanup, "send2trash", fail_trash)
    result = instance.apply_clean(plan, ReviewDecision("apply", (selected,)))

    assert result.status == "failed"
    assert source.read_bytes() == original
    assert not list(root.glob(".koma-original-*"))
    assert not list(root.glob(".koma-clean-stage-*"))


@pytest.mark.parametrize("phase", ["backup", "recycle", "cancel_during_recycle"])
def test_original_path_recycling_preserves_recovery_boundaries(
    tmp_path, monkeypatch, phase
):
    """备份失败不回收；回收异常可恢复；回收后取消仍完成新包发布。"""
    import koma.core.cleanup as cleanup
    from koma.core.selection import path_stamp

    source = tmp_path / "漫画.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("old.jpg", b"original page")
    original = source.read_bytes()
    content = tmp_path / "content"
    content.mkdir()
    (content / "000.jpg").write_bytes(b"original page")
    control = TaskControl("replace", lambda _: None)
    calls = []

    def recycle(path):
        assert Path(path) == source
        assert source.read_bytes() == original
        calls.append(path)
        source.unlink()
        if phase == "recycle":
            raise OSError("回收完成后报告异常")
        control.cancel()

    def fail_backup(source_path, backup):
        Path(backup).write_bytes(b"partial backup")
        raise OSError("备份失败")

    monkeypatch.setattr(cleanup, "send2trash", recycle)
    if phase == "backup":
        monkeypatch.setattr(cleanup.shutil, "copy2", fail_backup)
    stamp = path_stamp(source)
    if phase == "cancel_during_recycle":
        result = cleanup.replace_cleaned_archive_in_place(
            content, source, tmp_path, expected_stamp=stamp, control=control
        )
        assert result == source
        with zipfile.ZipFile(source) as archive:
            assert archive.read("000.jpg") == b"original page"
        with pytest.raises(TaskCancelled):
            control.checkpoint()
    else:
        with pytest.raises(OSError, match=r"备份失败|回收完成后报告异常"):
            cleanup.replace_cleaned_archive_in_place(
                content, source, tmp_path, expected_stamp=stamp, control=control
            )
        assert source.read_bytes() == original
    assert calls == ([] if phase == "backup" else [str(source)])
    assert not list(tmp_path.glob(".koma-*"))
