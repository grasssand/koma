"""封面相似候选必须通过完整内容核验，才能自动删除。"""

import os
import shutil
import stat
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import pytest
from PIL import Image

from koma.core.archive import ArchiveHandler
from koma.core.deduplicator import DuplicateItem
from koma.core.operations import OperationService
from koma.core.selection import build_duplicate_plan, select_newest
from koma.core.task import ReviewDecision, TaskCancelled, TaskControl


def _book(root, name, *, color="red", stamp=10):
    folder = root / name
    folder.mkdir(parents=True)
    for filename, fill in (("000.png", "white"), ("001.png", color)):
        with Image.new("RGB", (20, 30), fill) as image:
            image.save(folder / filename)
    os.utime(folder, ns=(stamp, stamp))
    return folder


def _service(config):
    events = []
    control = TaskControl("verify", events.append)
    return OperationService(config, control, events.append)


def _plan(*paths):
    return build_duplicate_plan(
        {"相似封面": [DuplicateItem(path, path.is_file()) for path in paths]}
    )


def _apply(service, plan, root, *, verify=True):
    return service.apply_duplicates(
        plan,
        ReviewDecision("apply", tuple(select_newest(plan))),
        owned_root=root,
        verify_content=verify,
    )


def _files(root):
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    }


def test_auto_cover_removes_only_complete_duplicate(tmp_path, global_config):
    old = _book(tmp_path, "old", stamp=10)
    new = _book(tmp_path, "new", stamp=20)
    before = _files(new)
    result = _apply(_service(global_config), _plan(old, new), tmp_path)
    assert result.status == "succeeded" and not result.issues
    assert result.stats == {"removed": 1, "blocked": 0}
    assert not old.exists() and _files(new) == before


@pytest.mark.parametrize(
    "difference",
    ["body", "page_count", "metadata", "empty_directory", "page_name", "reencoded"],
)
def test_same_cover_different_complete_content_is_retained(
    tmp_path, global_config, difference
):
    old = _book(tmp_path, "old", stamp=10)
    new = _book(tmp_path, "new", stamp=20)
    if difference == "body":
        (old / "001.png").write_bytes(b"different body")
    elif difference == "page_count":
        (old / "002.png").write_bytes(b"extra page")
    elif difference == "metadata":
        (old / "ComicInfo.xml").write_bytes(b"unique metadata")
    elif difference == "empty_directory":
        (old / "extra").mkdir()
    elif difference == "page_name":
        (old / "001.png").rename(old / "002.png")
    else:
        with Image.open(old / "001.png") as image:
            copy = image.copy()
        with copy:
            copy.save(old / "001.png", compress_level=0)
        assert (old / "001.png").read_bytes() != (new / "001.png").read_bytes()
    os.utime(old, ns=(10, 10))
    before = _files(tmp_path)
    result = _apply(_service(global_config), _plan(old, new), tmp_path)
    assert result.status == "succeeded"
    assert result.stats == {"removed": 0, "blocked": 1}
    assert old.is_dir() and new.is_dir() and _files(tmp_path) == before
    assert any("已保留" in issue.message for issue in result.issues)


def test_verified_subgroups_keep_latest_of_each_content(tmp_path, global_config):
    old_red = _book(tmp_path, "old-red", stamp=10)
    new_red = _book(tmp_path, "new-red", stamp=20)
    blue = _book(tmp_path, "new-blue", color="blue", stamp=30)
    result = _apply(_service(global_config), _plan(old_red, new_red, blue), tmp_path)
    assert result.status == "succeeded"
    assert result.stats == {"removed": 1, "blocked": 1}
    assert not old_red.exists() and new_red.is_dir() and blue.is_dir()


@pytest.mark.parametrize("compression", [ZIP_STORED, ZIP_DEFLATED])
def test_zip_and_directory_compare_all_members_without_extracting(
    tmp_path, global_config, monkeypatch, compression
):
    folder = _book(tmp_path, "new", stamp=20)
    (folder / "chapter").mkdir()
    (folder / "chapter/readme.txt").write_bytes(b"keep metadata")
    (folder / "empty").mkdir()
    archive = tmp_path / "old.cbz"
    with ZipFile(archive, "w", compression=compression) as stream:
        stream.writestr("book/", b"")
        for relative, data in _files(folder).items():
            stream.writestr("book/" + relative, data)
        stream.writestr("book/empty/", b"")
    os.utime(archive, ns=(10, 10))
    os.utime(folder, ns=(20, 20))
    monkeypatch.setattr(
        ArchiveHandler, "extract", lambda *a, **k: pytest.fail("ZIP 核验不应解压到磁盘")
    )
    before = _files(folder)
    result = _apply(_service(global_config), _plan(archive, folder), tmp_path)
    assert result.status == "succeeded", result.issues
    assert result.stats["removed"] == 1 and not archive.exists()
    assert _files(folder) == before


def test_7z_verification_cleans_only_owned_workspace(
    tmp_path, global_config, monkeypatch
):
    handler = ArchiveHandler(global_config.extensions)
    if not handler.seven_zip:
        pytest.skip("缺少 7-Zip")
    folder = _book(tmp_path, "new", stamp=20)
    archive = tmp_path / "old.7z"
    assert handler.pack(folder, archive, "7z")
    os.utime(archive, ns=(10, 10))
    before = _files(folder)
    workspaces = []
    extract = ArchiveHandler.extract

    def record(handler, path, root, **kwargs):
        workspaces.append(root)
        return extract(handler, path, root, **kwargs)

    monkeypatch.setattr(ArchiveHandler, "extract", record)
    result = _apply(_service(global_config), _plan(archive, folder), tmp_path)
    assert result.status == "succeeded", result.issues
    assert result.stats["removed"] == 1 and not archive.exists()
    assert _files(folder) == before
    assert workspaces and all(not path.exists() for path in workspaces)


@pytest.mark.parametrize("invalid", ["traversal", "link", "conflict", "crc"])
def test_unverifiable_archive_never_deletes_candidate_or_survivor(
    tmp_path, global_config, invalid
):
    folder = _book(tmp_path, "new", stamp=20)
    archive = tmp_path / "old.zip"
    with ZipFile(archive, "w", compression=ZIP_STORED) as stream:
        for name, data in _files(folder).items():
            stream.writestr(name, data)
        if invalid == "traversal":
            stream.writestr("../outside.txt", b"outside")
        elif invalid == "link":
            info = ZipInfo("linked.png")
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            stream.writestr(info, b"outside.png")
        elif invalid == "conflict":
            stream.writestr("000.png/child.txt", b"conflict")
    if invalid == "crc":
        content = archive.read_bytes()
        payload = (folder / "001.png").read_bytes()
        position = content.index(payload)
        changed = bytearray(content)
        changed[position + 10] ^= 1
        archive.write_bytes(changed)
    os.utime(archive, ns=(10, 10))
    before = _files(tmp_path)
    result = _apply(_service(global_config), _plan(archive, folder), tmp_path)
    assert result.status == "succeeded" and result.stats["removed"] == 0
    assert result.stats["blocked"] == 1 and result.issues
    assert _files(tmp_path) == before


def test_duplicate_zip_members_are_not_auto_deleted(tmp_path, global_config):
    folder = _book(tmp_path, "new", stamp=20)
    archive = tmp_path / "old.zip"
    with ZipFile(archive, "w") as stream:
        data = (folder / "000.png").read_bytes()
        stream.writestr("000.png", data)
        with pytest.warns(UserWarning, match="Duplicate name"):
            stream.writestr("000.png", data)
        stream.writestr("001.png", (folder / "001.png").read_bytes())
    os.utime(archive, ns=(10, 10))
    result = _apply(_service(global_config), _plan(archive, folder), tmp_path)
    assert result.stats == {"removed": 0, "blocked": 1}
    assert archive.is_file() and folder.is_dir()


@pytest.mark.parametrize("phase", ["before_hash", "during_hash"])
def test_verification_cancellation_never_deletes(
    tmp_path, global_config, monkeypatch, phase
):
    import koma.core.duplicate_verification as verification

    old = _book(tmp_path, "old", stamp=10)
    new = _book(tmp_path, "new", stamp=20)
    service = _service(global_config)
    plan = _plan(old, new)
    before = _files(tmp_path)
    if phase == "before_hash":
        service.control.cancel()
    else:
        original = verification._stream_hash

        def cancel(stream, control):
            original(stream, control)
            control.cancel()
            control.checkpoint()

        monkeypatch.setattr(verification, "_stream_hash", cancel)
    with pytest.raises(TaskCancelled):
        _apply(service, plan, tmp_path)
    assert _files(tmp_path) == before


@pytest.mark.parametrize("changed", ["old", "new"])
def test_inner_file_change_after_verification_blocks_deletion(
    tmp_path, global_config, monkeypatch, changed
):
    import koma.core.operations as operations

    old = _book(tmp_path, "old", stamp=10)
    new = _book(tmp_path, "new", stamp=20)
    plan = _plan(old, new)
    original = operations.verify_duplicate_selection

    def modify(*args, **kwargs):
        verified = original(*args, **kwargs)
        (tmp_path / changed / "001.png").write_bytes(b"externally modified body")
        return verified

    monkeypatch.setattr(operations, "verify_duplicate_selection", modify)
    result = _apply(_service(global_config), plan, tmp_path)
    assert result.status == "failed" and result.stats["removed"] == 0
    assert old.is_dir() and new.is_dir()
    assert (tmp_path / changed / "001.png").read_bytes() == b"externally modified body"
    assert any("已变化" in issue.message for issue in result.issues)


def test_read_failure_keeps_books(tmp_path, global_config, monkeypatch):
    old = _book(tmp_path, "old", stamp=10)
    new = _book(tmp_path, "new", stamp=20)
    original = Path.open

    def deny(path, *args, **kwargs):
        if path == old / "001.png":
            raise PermissionError("无法读取")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny)
    result = _apply(_service(global_config), _plan(old, new), tmp_path)
    assert result.stats == {"removed": 0, "blocked": 1}
    assert old.is_dir() and new.is_dir() and result.issues


def test_manual_selection_keeps_explicit_deletion_semantics(tmp_path, global_config):
    old = _book(tmp_path, "old", color="red", stamp=10)
    new = _book(tmp_path, "new", color="blue", stamp=20)
    result = _apply(_service(global_config), _plan(old, new), tmp_path, verify=False)
    assert result.status == "succeeded" and result.stats["removed"] == 1
    assert not old.exists() and new.is_dir()


def test_independent_automatic_deletion_uses_recycle_bin(
    tmp_path, global_config, monkeypatch
):
    old = _book(tmp_path, "old", stamp=10)
    new = _book(tmp_path, "new", stamp=20)
    recycled = []

    def recycle(value):
        recycled.append(Path(value))
        shutil.rmtree(value)

    monkeypatch.setattr("koma.core.operations.send2trash", recycle)
    result = _apply(_service(global_config), _plan(old, new), None)
    assert result.stats["removed"] == 1 and recycled == [old]
    assert not old.exists() and new.is_dir()


def test_unknown_selected_id_is_rejected_before_verification(tmp_path, global_config):
    old = _book(tmp_path, "old", stamp=10)
    new = _book(tmp_path, "new", stamp=20)
    service = _service(global_config)
    with pytest.raises(ValueError, match=r"未知候选|不属于"):
        service.apply_duplicates(
            _plan(old, new), ReviewDecision("apply", ("unknown",)), verify_content=True
        )
    assert old.is_dir() and new.is_dir()


def test_inner_change_during_hash_is_not_accepted(tmp_path, global_config, monkeypatch):
    import koma.core.duplicate_verification as verification

    old = _book(tmp_path, "old", stamp=10)
    new = _book(tmp_path, "new", stamp=20)
    original = verification._stream_hash

    def modify(stream, control):
        digest = original(stream, control)
        if getattr(stream, "name", None) == str(old / "001.png"):
            (old / "001.png").write_bytes(b"changed during read")
        return digest

    monkeypatch.setattr(verification, "_stream_hash", modify)
    result = _apply(_service(global_config), _plan(old, new), tmp_path)
    assert result.stats == {"removed": 0, "blocked": 1}
    assert old.is_dir() and new.is_dir()
    assert (old / "001.png").read_bytes() == b"changed during read"


def test_unreadable_nonzip_archive_is_retained(tmp_path, global_config):
    old = tmp_path / "old.7z"
    old.write_bytes(b"invalid archive")
    os.utime(old, ns=(10, 10))
    new = _book(tmp_path, "new", stamp=20)
    result = _apply(_service(global_config), _plan(old, new), tmp_path)
    assert result.stats == {"removed": 0, "blocked": 1}
    assert old.read_bytes() == b"invalid archive" and new.is_dir()


def test_cancellation_after_one_verified_delete_preserves_survivor(
    tmp_path, global_config, monkeypatch
):
    import koma.core.operations as operations

    books = [
        _book(tmp_path, name, stamp=stamp)
        for name, stamp in (("old-a", 10), ("old-b", 20), ("new", 30))
    ]
    service = _service(global_config)
    original = operations.delete_owned_path

    def delete_and_cancel(path, root):
        original(path, root)
        service.control.cancel()

    monkeypatch.setattr(operations, "delete_owned_path", delete_and_cancel)
    with pytest.raises(TaskCancelled):
        _apply(service, _plan(*books), tmp_path)
    assert books[2].is_dir()
    assert sum(path.exists() for path in books[:2]) == 1
    assert service.control.results[-1].status == "cancelled"
    assert service.control.results[-1].stats["removed"] == 1


def test_failed_verified_delete_leaves_both_books(tmp_path, global_config, monkeypatch):
    old = _book(tmp_path, "old", stamp=10)
    new = _book(tmp_path, "new", stamp=20)
    before = _files(tmp_path)

    def deny(*args):
        raise PermissionError("文件被占用")

    monkeypatch.setattr("koma.core.operations.delete_owned_path", deny)
    result = _apply(_service(global_config), _plan(old, new), tmp_path)
    assert result.status == "failed" and result.stats["removed"] == 0
    assert _files(tmp_path) == before and result.issues


def test_cancellation_during_survivor_recheck_keeps_committed_count(
    tmp_path, global_config, monkeypatch
):
    from koma.core.duplicate_verification import VerifiedSelection

    books = [
        _book(tmp_path, name, stamp=stamp)
        for name, stamp in (("old-a", 10), ("old-b", 20), ("new", 30))
    ]
    service = _service(global_config)
    original = VerifiedSelection.check

    def cancel_in_recheck(verified, candidate_ids, control):
        if sum(path.exists() for path in books[:2]) == 1:
            control.cancel()
        original(verified, candidate_ids, control)

    monkeypatch.setattr(VerifiedSelection, "check", cancel_in_recheck)
    with pytest.raises(TaskCancelled):
        _apply(service, _plan(*books), tmp_path)
    assert books[2].is_dir()
    assert sum(path.exists() for path in books[:2]) == 1
    assert service.control.results[-1].status == "cancelled"
    assert service.control.results[-1].stats["removed"] == 1
