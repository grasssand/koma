import json

import pytest

from koma.core.workflow.model import (
    WorkflowFormatError,
    new_definition,
    new_node,
    to_dict,
)
from koma.core.workflow.store import WorkflowNameConflictError, WorkflowStore


@pytest.mark.parametrize("layout", ["config", "workflows"])
def test_save_restart_duplicate_draft_and_delete_only_definition(
    tmp_path, global_config, directory_link, layout
):
    actual = tmp_path / "实际配置"
    actual.mkdir()
    alias = tmp_path / "链接配置"
    if layout == "config":
        directory_link(alias, actual)
    else:
        alias.mkdir()
        (actual / "workflows").mkdir()
        directory_link(alias / "workflows", actual / "workflows")
    store = WorkflowStore(alias)
    draft = new_definition("作品 10", global_config)
    draft.nodes.insert(1, new_node("rename", global_config, (400.5, -10)))
    store.save(draft, create=True)
    saved = to_dict(draft)
    restarted = WorkflowStore(actual)
    loaded = restarted.load(draft.id)
    assert to_dict(loaded) == saved
    persisted = json.loads((store.directory / f"{draft.name}.json").read_text("utf-8"))
    assert persisted == saved
    assert "settings" not in persisted
    assert all("position" not in node for node in persisted["nodes"])
    assert loaded.nodes[1].position == (280.0, 0.0)
    assert draft.nodes[1].position == (400.5, -10)
    loaded.nodes[1].params["prefix"] = "未保存的新值"
    duplicate = restarted.duplicate(loaded, "作品 2")
    assert duplicate.id != loaded.id
    assert {node.id for node in duplicate.nodes}.isdisjoint(
        node.id for node in loaded.nodes
    )
    assert restarted.load(duplicate.id).nodes[1].params["prefix"] == "未保存的新值"
    assert to_dict(restarted.load(draft.id)) == saved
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
    assert not (actual / "workflows" / f"{draft.name}.json").exists()
    linked = alias if layout == "config" else alias / "workflows"
    assert linked.is_symlink() or linked.is_junction()


def test_workflow_library_link_added_after_open_cannot_redirect_writes(
    tmp_path, global_config, directory_link
):
    """数据根只在打开时解析，之后植入的链接不能改写库外定义。"""
    store = WorkflowStore(tmp_path / "配置")
    store.config_dir.mkdir()
    outside = tmp_path / "外部定义"
    outside.mkdir()
    draft = new_definition("保留的工作流", global_config)
    content = json.dumps(to_dict(draft), ensure_ascii=False).encode("utf-8")
    original = outside / f"{draft.name}.json"
    original.write_bytes(content)
    directory_link(store.directory, outside)

    with pytest.raises(OSError, match="链接"):
        store.list()
    with pytest.raises(OSError, match="链接"):
        store.save(draft, create=True)
    with pytest.raises(OSError, match="链接"):
        store.delete(draft.id)
    assert list(outside.iterdir()) == [original]
    assert original.read_bytes() == content


def test_create_never_overwrites_existing_id(tmp_path, global_config):
    store = WorkflowStore(tmp_path)
    draft = new_definition("中文工作流", global_config)
    store.save(draft, create=True)
    path = store.directory / f"{draft.name}.json"
    original = path.read_bytes()
    draft.name = "changed"
    with pytest.raises(FileExistsError):
        store.save(draft, create=True)
    assert path.read_bytes() == original
    with pytest.raises(WorkflowFormatError):
        store.load("../outside")


def test_atomic_replace_failure_preserves_old_file(
    tmp_path, global_config, monkeypatch
):
    from koma.core import file_safety

    store = WorkflowStore(tmp_path)
    draft = new_definition("旧", global_config)
    store.save(draft, create=True)
    path = store.directory / f"{draft.name}.json"
    original = path.read_bytes()
    draft.nodes[0].params["include_archives"] = True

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
    path = store.directory / f"{draft.name}.json"
    raw = to_dict(draft)
    if corruption == "json":
        path.write_text("{broken")
    elif corruption == "schema":
        raw["schema_version"] = 20
        path.write_text(json.dumps(raw))
    elif corruption == "id":
        raw["id"] = "invalid-id"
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
    path = store.directory / f"{draft.name}.json"
    data = to_dict(draft)
    data["name"] = "用户修改"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="外部修改"):
        store.save(draft)
    assert store.load(draft.id).name == "用户修改"


@pytest.mark.parametrize(
    "name",
    ["../逃逸", "CON"],
)
def test_invalid_workflow_names_never_write(tmp_path, global_config, name):
    store = WorkflowStore(tmp_path)
    with pytest.raises(ValueError):
        store.save(new_definition(name, global_config), create=True)
    assert not store.directory.exists()


def test_legacy_id_filename_migrates_and_name_changes_remove_old_files(
    tmp_path, global_config
):
    store = WorkflowStore(tmp_path)
    draft = new_definition("漫画整理", global_config)
    store.directory.mkdir()
    legacy = store.directory / f"{draft.id}.json"
    legacy.write_text(json.dumps(to_dict(draft)), encoding="utf-8")
    loaded = store.load(draft.id)
    store.save(loaded)
    named = store.directory / "漫画整理.json"
    assert not legacy.exists()
    assert named.is_file()
    loaded.name = "新名称"
    store.save(loaded)
    assert not named.exists()
    assert list(store.directory.glob("*.json")) == [store.directory / "新名称.json"]
    assert WorkflowStore(tmp_path).load(draft.id).name == "新名称"


def test_name_conflict_requires_exact_confirmed_version(tmp_path, global_config):
    store = WorkflowStore(tmp_path)
    original = new_definition("同名", global_config)
    replacement = new_definition("同名", global_config)
    store.save(original, create=True)
    path = store.directory / "同名.json"
    before = path.read_bytes()
    with pytest.raises(WorkflowNameConflictError) as conflict:
        store.save(replacement, create=True)
    assert conflict.value.path == path
    assert path.read_bytes() == before
    changed = json.loads(before)
    changed["nodes"][0]["params"]["include_archives"] = True
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(RuntimeError, match="外部修改"):
        store.save(replacement, create=True, overwrite=conflict.value)
    assert json.loads(path.read_text("utf-8")) == changed
    with pytest.raises(WorkflowNameConflictError) as updated:
        store.save(replacement, create=True)
    store.save(replacement, create=True, overwrite=updated.value)
    assert WorkflowStore(tmp_path).load(replacement.id).name == "同名"
    assert len(store.list()) == 1


def test_name_change_publish_failure_restores_original(
    tmp_path, global_config, monkeypatch
):
    from koma.core.file_safety import move_no_replace

    store = WorkflowStore(tmp_path)
    draft = new_definition("旧名称", global_config)
    store.save(draft, create=True)
    original_path = store.directory / "旧名称.json"
    original = original_path.read_bytes()
    draft.name = "新名称"

    def fail_publish(source, target):
        if target.name == "新名称.json":
            raise OSError("发布失败")
        move_no_replace(source, target)

    monkeypatch.setattr("koma.core.workflow.store.move_no_replace", fail_publish)
    with pytest.raises(OSError, match="发布失败"):
        store.save(draft)
    assert original_path.read_bytes() == original
    assert list(store.directory.iterdir()) == [original_path]


def test_corrupt_name_target_is_not_overwritten_even_with_confirmation(
    tmp_path, global_config
):
    store = WorkflowStore(tmp_path)
    store.directory.mkdir()
    target = store.directory / "同名.json"
    target.write_bytes(b"not a workflow")
    with pytest.raises(WorkflowFormatError):
        store.save(new_definition("同名", global_config), create=True)
    assert target.read_bytes() == b"not a workflow"


def test_failed_rename_overwrite_preserves_both_workflows(
    tmp_path, global_config, monkeypatch
):
    from koma.core import file_safety

    store = WorkflowStore(tmp_path)
    source = new_definition("来源", global_config)
    target = new_definition("目标", global_config)
    store.save(source, create=True)
    store.save(target, create=True)
    before = {path.name: path.read_bytes() for path in store.directory.iterdir()}
    source.name = target.name
    with pytest.raises(WorkflowNameConflictError) as conflict:
        store.save(source)

    def fail(*args):
        raise OSError("替换失败")

    monkeypatch.setattr(file_safety.os, "replace", fail)
    with pytest.raises(OSError, match="替换失败"):
        store.save(source, overwrite=conflict.value)
    assert {
        path.name: path.read_bytes() for path in store.directory.iterdir()
    } == before
    assert WorkflowStore(tmp_path).load(source.id).name == "来源"
    assert WorkflowStore(tmp_path).load(target.id).name == "目标"


def test_failed_recovery_keeps_original_outside_temporary_cleanup(
    tmp_path, global_config, monkeypatch
):
    from koma.core.file_safety import move_no_replace

    store = WorkflowStore(tmp_path)
    draft = new_definition("旧名称", global_config)
    store.save(draft, create=True)
    original = (store.directory / "旧名称.json").read_bytes()
    draft.name = "新名称"

    def fail_publish_and_restore(source, target):
        if target.parent == store.directory:
            raise OSError("无法发布或恢复")
        move_no_replace(source, target)

    monkeypatch.setattr(
        "koma.core.workflow.store.move_no_replace", fail_publish_and_restore
    )
    with pytest.raises(RuntimeError, match="原定义保留在") as error:
        store.save(draft)
    recovered = list(store.directory.glob(".koma-workflow-original-*/旧名称.json"))
    assert len(recovered) == 1
    assert recovered[0].read_bytes() == original
    assert str(recovered[0]) in str(error.value)


def test_deleted_conflict_target_requires_new_confirmation(tmp_path, global_config):
    store = WorkflowStore(tmp_path)
    store.save(new_definition("同名", global_config), create=True)
    draft = new_definition("同名", global_config)
    with pytest.raises(WorkflowNameConflictError) as conflict:
        store.save(draft, create=True)
    conflict.value.path.unlink()
    with pytest.raises(RuntimeError, match="确认后已变化"):
        store.save(draft, create=True, overwrite=conflict.value)
    assert not conflict.value.path.exists()
