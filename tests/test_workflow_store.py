import copy
import json

import pytest

from koma.core.workflow.model import (
    WorkflowFormatError,
    new_definition,
    new_node,
    to_dict,
)
from koma.core.workflow.store import WorkflowStore


def test_save_restart_duplicate_draft_and_delete_only_definition(
    tmp_path, global_config
):
    store = WorkflowStore(tmp_path)
    draft = new_definition("作品 10", global_config)
    draft.nodes.insert(1, new_node("rename", global_config, (400.5, -10)))
    store.save(draft, create=True)
    saved = copy.deepcopy(draft)
    restarted = WorkflowStore(tmp_path)
    loaded = restarted.load(draft.id)
    assert loaded == saved
    loaded.nodes[1].params["prefix"] = "未保存的新值"
    duplicate = restarted.duplicate(loaded, "作品 2")
    assert duplicate.id != loaded.id
    assert {node.id for node in duplicate.nodes}.isdisjoint(
        node.id for node in loaded.nodes
    )
    assert restarted.load(duplicate.id).nodes[1].params["prefix"] == "未保存的新值"
    assert restarted.load(draft.id) == saved
    assert [entry.name for entry in restarted.list()] == ["作品 2", "作品 10"]
    source = tmp_path / "输入"
    result = tmp_path / "结果"
    history = tmp_path / "runs" / "record.json"
    source.mkdir()
    result.mkdir()
    history.parent.mkdir()
    history.write_text("history")
    restarted.delete(draft.id)
    assert source.is_dir() and result.is_dir() and history.read_text() == "history"
    assert not (tmp_path / "workflows" / f"{draft.id}.json").exists()


def test_create_never_overwrites_and_names_are_not_paths(tmp_path, global_config):
    store = WorkflowStore(tmp_path)
    draft = new_definition("../../中文", global_config)
    store.save(draft, create=True)
    original = (store.directory / f"{draft.id}.json").read_bytes()
    draft.name = "changed"
    with pytest.raises(FileExistsError):
        store.save(draft, create=True)
    assert (store.directory / f"{draft.id}.json").read_bytes() == original
    with pytest.raises(WorkflowFormatError):
        store.load("../outside")


def test_atomic_replace_failure_preserves_old_file(
    tmp_path, global_config, monkeypatch
):
    from koma.core import file_safety

    store = WorkflowStore(tmp_path)
    draft = new_definition("旧", global_config)
    store.save(draft, create=True)
    path = store.directory / f"{draft.id}.json"
    original = path.read_bytes()
    draft.name = "新"

    def fail(*args):
        raise OSError("磁盘写入失败")

    monkeypatch.setattr(file_safety.os, "replace", fail)
    with pytest.raises(OSError, match="磁盘"):
        store.save(draft)
    assert path.read_bytes() == original
    assert store.load(draft.id).name == "旧"
    assert [p.name for p in store.directory.iterdir()] == [path.name]


@pytest.mark.parametrize("corruption", ["json", "schema", "id", "duplicates"])
def test_corrupt_files_listed_and_not_overwritten(tmp_path, global_config, corruption):
    store = WorkflowStore(tmp_path)
    draft = new_definition("原始", global_config)
    store.save(draft, create=True)
    path = store.directory / f"{draft.id}.json"
    raw = to_dict(draft)
    if corruption == "json":
        path.write_text("{broken")
    elif corruption == "schema":
        raw["schema_version"] = 20
        path.write_text(json.dumps(raw))
    elif corruption == "id":
        raw["id"] = "0" * 32
        path.write_text(json.dumps(raw))
    else:
        text = json.dumps(raw)
        path.write_text('{"id":"' + draft.id + '",' + text[1:])
    original = path.read_bytes()
    entries = store.list()
    assert len(entries) == 1 and entries[0].error
    with pytest.raises(WorkflowFormatError):
        store.load(draft.id)
    with pytest.raises(WorkflowFormatError):
        store.save(draft)
    assert path.read_bytes() == original


def test_external_valid_edit_requires_reload(tmp_path, global_config):
    store = WorkflowStore(tmp_path)
    draft = new_definition("原始", global_config)
    store.save(draft, create=True)
    path = store.directory / f"{draft.id}.json"
    data = to_dict(draft)
    data["name"] = "用户修改"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="外部修改"):
        store.save(draft)
    assert store.load(draft.id).name == "用户修改"


def test_unwritable_location_and_duplicate_failure_keep_draft(tmp_path, global_config):
    block = tmp_path / "blocked"
    block.write_text("file")
    store = WorkflowStore(block)
    draft = new_definition("草稿", global_config)
    original = copy.deepcopy(draft)
    with pytest.raises(OSError):
        store.duplicate(draft, "副本")
    assert draft == original
    assert block.read_text() == "file"
