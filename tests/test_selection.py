"""查重删除规划与目录原子发布的安全边界。"""

import ctypes
import errno
import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from koma.core import file_safety
from koma.core.deduplicator import DuplicateItem
from koma.core.file_safety import (
    probe_directory_publication,
    publish_directory_no_replace,
)
from koma.core.selection import (
    DuplicateCandidate,
    DuplicatePlan,
    build_duplicate_plan,
    path_stamp,
    plan_deletions,
    select_newest,
)


def _candidate(path, id_, groups=("group",), mtime_ns=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(id_.encode())
    stamp = path_stamp(path)
    return DuplicateCandidate(
        id_,
        path.absolute(),
        groups,
        stamp,
        stamp[3] if mtime_ns is None else mtime_ns,
        path.is_file(),
    )


def test_build_plan_merges_entities_and_group_membership(tmp_path):
    """同一路径重复行和硬链接跨组行合并为一个候选。"""
    first = tmp_path / "a.zip"
    first.write_bytes(b"first")
    alias = tmp_path / "alias.zip"
    alias.hardlink_to(first)
    second = tmp_path / "b.zip"
    second.write_bytes(b"second")
    item = DuplicateItem(first, True)
    plan = build_duplicate_plan(
        {
            "first": [item, item, DuplicateItem(second, True)],
            "second": [DuplicateItem(alias, True), item],
        }
    )
    assert len(plan.candidates) == 2
    merged = next(
        candidate for candidate in plan.candidates if "second" in candidate.group_ids
    )
    assert merged.group_ids == ("first", "second")
    assert plan.groups["second"] == (merged.id,)
    assert len(plan.groups["first"]) == 2
    assert merged.path.is_absolute()
    assert merged.stamp == path_stamp(first)


def test_build_plan_missing_candidate_is_not_silently_ignored(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_duplicate_plan({"group": [DuplicateItem(tmp_path / "lost.zip", True)]})


def test_path_stamp_detects_replacement_and_changes(tmp_path):
    path = tmp_path / "book.zip"
    path.write_bytes(b"old")
    before = path_stamp(path)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"replacement")
    replacement.replace(path)
    assert path_stamp(path) != before


def test_newest_uses_nanoseconds_and_origin_override(tmp_path):
    candidates = tuple(
        _candidate(tmp_path / f"{index}.zip", str(index), mtime_ns=index)
        for index in range(3)
    )
    plan = DuplicatePlan(candidates, {"group": ("0", "1", "2")})
    assert select_newest(plan) == {"0", "1"}
    assert select_newest(plan, {"0": 30, "1": 20, "2": 10}) == {"1", "2"}
    with pytest.raises(KeyError):
        select_newest(plan, {"0": 30})


def test_newest_ties_use_relative_casefold_then_original_path(tmp_path):
    candidates = tuple(
        _candidate(tmp_path / directory / "book.zip", directory, mtime_ns=10)
        for directory in ("z", "a", "B")
    )
    plan = DuplicatePlan(candidates, {"group": ("z", "B", "a")})
    assert select_newest(plan) == {"z", "B"}
    tied = (
        replace(candidates[0], path=tmp_path / "A.zip", id="upper"),
        replace(candidates[0], path=tmp_path / "a.zip", id="lower"),
    )
    assert select_newest(DuplicatePlan(tied, {"group": ("lower", "upper")})) == {
        "lower"
    }


def test_newest_preserves_global_cross_group_winners(tmp_path):
    candidates = (
        _candidate(tmp_path / "a.zip", "a", ("first",), 1),
        _candidate(tmp_path / "b.zip", "b", ("first", "second"), 2),
        _candidate(tmp_path / "c.zip", "c", ("second",), 3),
    )
    plan = DuplicatePlan(candidates, {"first": ("a", "b"), "second": ("b", "c")})
    assert select_newest(plan) == {"a"}


def test_survivor_required_blocks_fully_selected_group(tmp_path):
    candidates = tuple(_candidate(tmp_path / id_, id_) for id_ in ("a", "b"))
    plan = plan_deletions(candidates, {"a", "b"}, require_survivor=True)
    assert plan.operations == ()
    assert plan.blocked_ids == ("a", "b")
    assert plan.retained_ids == ("a", "b")
    manual = plan_deletions(candidates, {"a", "b"}, require_survivor=False)
    assert len(manual.operations) == 2
    assert manual.retained_ids == ()


def test_partial_selection_and_unknown_id(tmp_path):
    candidates = tuple(_candidate(tmp_path / id_, id_) for id_ in ("a", "b"))
    plan = plan_deletions(candidates, {"a"}, require_survivor=True)
    assert plan.operations[0].candidate_ids == ("a",)
    assert plan.retained_ids == ("b",)
    with pytest.raises(ValueError, match="不属于"):
        plan_deletions(candidates, {"foreign"}, require_survivor=False)
    with pytest.raises(ValueError, match="重复"):
        plan_deletions((candidates[0], candidates[0]), set(), require_survivor=False)


def test_selected_parent_protects_retained_child_across_groups(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    candidates = (
        _candidate(parent, "parent", ("first",)),
        _candidate(parent / "child.zip", "child", ("second",)),
        _candidate(tmp_path / "peer.zip", "peer", ("first",)),
    )
    plan = plan_deletions(candidates, {"parent"}, require_survivor=True)
    assert plan.operations == ()
    assert plan.blocked_ids == ("parent",)
    assert set(plan.retained_ids) == {"parent", "child", "peer"}


def test_selected_children_collapse_into_parent_operation(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    candidates = (
        _candidate(parent, "parent"),
        _candidate(parent / "child.zip", "child"),
    )
    plan = plan_deletions(candidates, {"parent", "child"}, require_survivor=False)
    assert len(plan.operations) == 1
    assert plan.operations[0].path == parent
    assert plan.operations[0].candidate_ids == ("parent", "child")


def test_alias_retention_and_selected_entity_deduplication(tmp_path):
    first = _candidate(tmp_path / "a.zip", "a")
    alias = tmp_path / "alias.zip"
    alias.hardlink_to(first.path)
    second = _candidate(alias, "alias")
    blocked = plan_deletions((first, second), {"a"}, require_survivor=False)
    assert blocked.blocked_ids == ("a",)
    assert blocked.operations == ()
    selected = plan_deletions((first, second), {"a", "alias"}, require_survivor=False)
    assert len(selected.operations) == 1
    assert selected.operations[0].candidate_ids == ("a", "alias")


def test_empty_selection_and_plan():
    assert select_newest(DuplicatePlan((), {})) == set()
    plan = plan_deletions((), set(), require_survivor=True)
    assert plan.operations == plan.blocked_ids == plan.retained_ids == ()


def test_directory_publication_never_replaces_existing_target(tmp_path):
    """已有空目录和非空目录都不能被替换。"""
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "page").write_bytes(b"page")
    stamp = path_stamp(target)[:2]
    with pytest.raises(FileExistsError):
        publish_directory_no_replace(source, target)
    assert path_stamp(target)[:2] == stamp
    assert not list(target.iterdir())
    (target / "keep").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        publish_directory_no_replace(source, target)
    assert (target / "keep").read_bytes() == b"keep"
    assert (source / "page").read_bytes() == b"page"


def test_directory_publication_success_and_probe_cleanup(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    (source / "page").write_bytes(b"page")
    publish_directory_no_replace(source, target)
    assert not source.exists()
    assert (target / "page").read_bytes() == b"page"
    probe_directory_publication(tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == {"target"}


def _mock_posix(monkeypatch, platform, libc):
    monkeypatch.setattr(
        file_safety,
        "os",
        SimpleNamespace(
            name="posix",
            fsencode=os.fsencode,
            strerror=os.strerror,
        ),
    )
    monkeypatch.setattr(file_safety.sys, "platform", platform)
    loader = MagicMock(return_value=libc)
    monkeypatch.setattr(file_safety.ctypes, "CDLL", loader)
    return loader


@pytest.mark.parametrize(
    "platform,name,flags",
    [
        ("linux", "renameat2", 1),
        ("darwin", "renamex_np", 4),
    ],
)
def test_directory_publication_uses_exact_platform_api(
    tmp_path,
    monkeypatch,
    platform,
    name,
    flags,
):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    rename = MagicMock(return_value=0)
    libc = SimpleNamespace(**{name: rename})
    loader = _mock_posix(monkeypatch, platform, libc)
    publish_directory_no_replace(source, target)
    loader.assert_called_once_with(None, use_errno=True)
    expected = (os.fsencode(source), os.fsencode(target), flags)
    if platform == "linux":
        expected = (-100, expected[0], -100, expected[1], flags)
    rename.assert_called_once_with(*expected)
    assert rename.restype is ctypes.c_int
    assert len(rename.argtypes) == len(expected)


@pytest.mark.parametrize(
    "error", [errno.ENOSYS, errno.EINVAL, errno.ENOTSUP, errno.EXDEV]
)
def test_directory_publication_unsupported_has_no_unsafe_fallback(
    tmp_path,
    monkeypatch,
    error,
):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    rename = MagicMock(return_value=-1)
    _mock_posix(monkeypatch, "linux", SimpleNamespace(renameat2=rename))
    monkeypatch.setattr(file_safety.ctypes, "get_errno", lambda: error)
    with pytest.raises(OSError) as caught:
        publish_directory_no_replace(source, target)
    assert caught.value.errno == error
    assert source.is_dir()
    assert not target.exists()


@pytest.mark.parametrize("platform", ["linux", "darwin", "unknown"])
def test_directory_publication_missing_interface_is_explicit(
    tmp_path,
    monkeypatch,
    platform,
):
    source = tmp_path / "source"
    source.mkdir()
    _mock_posix(monkeypatch, platform, SimpleNamespace())
    with pytest.raises(OSError) as caught:
        publish_directory_no_replace(source, tmp_path / "target")
    assert caught.value.errno == errno.ENOTSUP
    assert source.is_dir()


def test_directory_probe_rejects_broken_no_replace_implementation(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(file_safety, "publish_directory_no_replace", lambda *_: None)
    with pytest.raises(OSError, match="未拒绝"):
        probe_directory_publication(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("error", [errno.EEXIST, errno.ENOTEMPTY])
def test_directory_publication_maps_existing_target_errors(
    tmp_path,
    monkeypatch,
    error,
):
    source = tmp_path / "source"
    source.mkdir()
    rename = MagicMock(return_value=-1)
    _mock_posix(monkeypatch, "linux", SimpleNamespace(renameat2=rename))
    monkeypatch.setattr(file_safety.ctypes, "get_errno", lambda: error)
    with pytest.raises(FileExistsError):
        publish_directory_no_replace(source, tmp_path / "target")
    assert source.is_dir()


def test_directory_publication_windows_uses_rename(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    rename = MagicMock()
    monkeypatch.setattr(file_safety, "os", SimpleNamespace(name="nt", rename=rename))
    publish_directory_no_replace(source, target)
    rename.assert_called_once_with(source, target)


def test_directory_publication_rejects_non_directory_source(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"not a directory")
    with pytest.raises(OSError) as caught:
        publish_directory_no_replace(source, tmp_path / "target")
    assert caught.value.errno == errno.EINVAL
    assert source.read_bytes() == b"not a directory"


def test_directory_publication_preserves_existing_file(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        publish_directory_no_replace(source, target)
    assert target.read_bytes() == b"keep"
    assert source.is_dir()


def test_hardlink_aliases_under_selected_parent_only_belong_to_one_operation(tmp_path):
    parent = tmp_path / "z-parent"
    parent.mkdir()
    first = _candidate(tmp_path / "a.zip", "first")
    alias = parent / "alias.zip"
    alias.hardlink_to(first.path)
    candidates = (
        first,
        _candidate(parent, "parent"),
        _candidate(alias, "alias"),
    )
    plan = plan_deletions(
        candidates,
        {"first", "parent", "alias"},
        require_survivor=False,
    )
    assert len(plan.operations) == 1
    assert plan.operations[0].path == parent
    assert plan.operations[0].candidate_ids == ("first", "parent", "alias")
