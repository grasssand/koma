import copy
from dataclasses import replace

import pytest

from koma.core.workflow.model import (
    Dataset,
    Origin,
    WorkflowFormatError,
    from_dict,
    new_definition,
    new_node,
    to_dict,
)


def test_json_persists_only_ordered_execution_parameters(global_config, tmp_path):
    definition = new_definition("中文 工作流", global_config)
    definition.nodes[0].params.update(
        path=str(tmp_path / "输入 空格"),
        include_archives=True,
        preserve_whitelist=False,
    )
    definition.nodes.insert(1, new_node("scan_clean", global_config, (280.5, -15.0)))
    definition.nodes.insert(2, new_node("rename", global_config, (560.0, 22.0)))
    definition.nodes[2].params.update(prefix="页", start_index=3)

    raw = to_dict(definition)
    assert set(raw) == {"schema_version", "id", "name", "nodes"}
    assert all(set(node) == {"id", "kind", "params"} for node in raw["nodes"])
    loaded = from_dict(raw)
    assert to_dict(loaded) == raw
    assert [node.position for node in loaded.nodes] == [
        (0.0, 0.0),
        (280.0, 0.0),
        (560.0, 0.0),
        (840.0, 0.0),
    ]
    assert definition.nodes[1].position == (280.5, -15.0)
    loaded.nodes[2].params["prefix"] = "加载后编辑"
    assert raw["nodes"][2]["params"]["prefix"] == "页"
    raw["nodes"][0]["params"]["path"] = ""
    assert definition.nodes[0].params["path"] == str(tmp_path / "输入 空格")


def test_new_nodes_keep_explicit_parameters_without_global_snapshots(global_config):
    global_config.scanner.enable_ad_scan = True
    global_config.scanner.enable_custom_ad_scan = True
    global_config.scanner.enable_archive_scan = True
    global_config.converter.quality = 61
    global_config.converter.webp_compression_level = 5
    global_config.converter.webp_preset = "photo"
    scan = new_node("scan_clean", global_config)
    convert = new_node("convert", global_config)

    assert scan.params == {"enable_ad_scan": True, "enable_custom_ad_scan": True}
    assert convert.params == {
        "format": global_config.converter.format,
        "quality": 61,
        "lossless": global_config.converter.lossless,
        "custom_params": global_config.converter.custom_params,
        "custom_ext": global_config.converter.custom_ext,
        "webp_compression_level": global_config.converter.webp_compression_level,
        "webp_preset": global_config.converter.webp_preset,
    }
    global_config.scanner.enable_ad_scan = False
    global_config.converter.quality = 80
    assert scan.params["enable_ad_scan"] is True
    assert convert.params["quality"] == 61


@pytest.mark.parametrize(
    "mutate",
    [
        lambda value: value.update(schema_version=3),
        lambda value: value.update(schema_version=True),
        lambda value: value.update(extra=True),
        lambda value: value.update(name="  "),
        lambda value: value.update(nodes=None),
        lambda value: value["nodes"].__setitem__(0, None),
        lambda value: value["nodes"][0].update(kind=[]),
        lambda value: value["nodes"][0].update(params=None),
        lambda value: value["nodes"][0]["params"].update(unknown=1),
        lambda value: value["nodes"][0]["params"].pop("include_archives"),
        lambda value: value["nodes"][0]["params"].update(path="relative/path"),
        lambda value: value["nodes"][0]["params"].update(include_archives=1),
        lambda value: value["nodes"][0]["params"].update(preserve_whitelist="yes"),
        lambda value: value["nodes"][0]["params"].update(archive_mode="preserve"),
        lambda value: value["nodes"][-1]["params"].update(archive_mode="extract"),
        lambda value: value["nodes"][-1]["params"].update(pack_format="rar"),
        lambda value: value["nodes"][-1]["params"].pop("pack_format"),
        lambda value: value["nodes"][-1]["params"].update(pack_format=True),
        lambda value: value["nodes"][0].update(position=[0, 0]),
        lambda value: value["nodes"][-1].update(id=value["nodes"][0]["id"]),
        lambda value: value.update(settings={}),
    ],
)
def test_invalid_definition_rejected(global_config, mutate):
    raw = to_dict(new_definition("测试", global_config))
    mutate(raw)
    with pytest.raises(WorkflowFormatError):
        from_dict(raw)


def test_older_workflow_defaults_missing_webp_options(global_config):
    definition = new_definition("旧工作流", global_config)
    definition.nodes.insert(1, new_node("convert", global_config))
    raw = to_dict(definition)
    convert = raw["nodes"][1]["params"]
    convert.pop("webp_compression_level")
    convert.pop("webp_preset")

    loaded = from_dict(raw)

    assert loaded.nodes[1].params["webp_compression_level"] == 4
    assert loaded.nodes[1].params["webp_preset"] == "drawing"
    assert to_dict(loaded)["nodes"][1]["params"]["webp_compression_level"] == 4


@pytest.mark.parametrize("value", [-1, 7, True])
def test_workflow_webp_compression_level_rejects_out_of_range_values(
    global_config, value
):
    definition = new_definition("压缩等级边界", global_config)
    definition.nodes.insert(1, new_node("convert", global_config))
    raw = to_dict(definition)
    raw["nodes"][1]["params"]["webp_compression_level"] = value

    with pytest.raises(WorkflowFormatError):
        from_dict(raw)


def test_drafts_allow_missing_paths_and_out_of_range_values(global_config):
    draft = new_definition("未完成", global_config)
    node = new_node("rename", global_config)
    node.params["start_index"] = -2
    draft.nodes.insert(1, node)
    raw = to_dict(draft)
    assert to_dict(from_dict(raw)) == raw
    node.params["start_index"] = True
    with pytest.raises(WorkflowFormatError, match="类型"):
        to_dict(draft)


def test_repeated_modules_allowed_and_endpoints_fixed(global_config):
    draft = new_definition("重复模块", global_config)
    draft.nodes[1:1] = [
        new_node("rename", global_config),
        new_node("rename", global_config),
    ]
    raw = to_dict(draft)
    assert to_dict(from_dict(raw)) == raw
    draft.nodes.insert(1, new_node("input", global_config))
    with pytest.raises(WorkflowFormatError):
        to_dict(draft)


@pytest.mark.parametrize("pack_format", ["zip", "cbz", "7z", "cb7"])
def test_archive_output_roundtrip(global_config, pack_format):
    definition = new_definition("归档输出", global_config)
    definition.nodes[-1].params.update(archive_mode="pack", pack_format=pack_format)
    assert from_dict(to_dict(definition)) == definition


def test_bind_node_rejects_removed_dataset_input(global_config):
    definition = new_definition("装订节点", global_config)
    definition.nodes.insert(1, new_node("bind", global_config))
    raw = to_dict(definition)
    raw["nodes"][1]["params"]["items"] = ["chapter/1.png"]

    with pytest.raises(WorkflowFormatError):
        from_dict(raw)


def test_rename_node_rejects_removed_export_csv_parameter(global_config):
    definition = new_definition("无节点报告", global_config)
    rename = new_node("rename", global_config)
    assert rename.params == {"prefix": "", "start_index": 0}
    definition.nodes.insert(1, rename)
    raw = to_dict(definition)
    raw["nodes"][1]["params"]["export_csv"] = False

    with pytest.raises(WorkflowFormatError):
        from_dict(raw)


def test_dataset_metadata_is_independent_and_survives_root_changes(tmp_path):
    first = Dataset(tmp_path / "first", {})
    second = Dataset(tmp_path / "second", {})
    origin = Origin(("original.zip!/pages/1.png",), 123)
    first.source_sizes[origin.source_paths[0]] = 42
    first.archive_origins["current.zip"] = {"renamed.webp": origin}
    first.source_sizes["original.zip!/junk.url"] = 4

    transformed = replace(first, root=tmp_path / "transformed")

    assert not second.source_sizes
    assert not second.archive_origins
    assert transformed.source_sizes == {
        "original.zip!/pages/1.png": 42,
        "original.zip!/junk.url": 4,
    }
    assert transformed.archive_origins["current.zip"]["renamed.webp"] == origin


@pytest.mark.parametrize("parent", ["", "custom"])
@pytest.mark.parametrize("input_name", ["", "漫画"])
def test_v1_output_parent_migrates_to_full_directory(
    global_config, tmp_path, parent, input_name
):
    definition = new_definition("旧工作流", global_config)
    definition.nodes[0].params["path"] = (
        str(tmp_path / "来源" / input_name) if input_name else ""
    )
    raw = to_dict(definition)
    raw["schema_version"] = 1
    params = raw["nodes"][-1]["params"]
    params.pop("output_dir")
    params["parent_dir"] = str(tmp_path / "指定位置") if parent else ""
    original = copy.deepcopy(raw)
    loaded = from_dict(raw)
    expected_name = (
        f"(工作流-旧工作流) {input_name}" if input_name else "(工作流-旧工作流)"
    )
    expected = str(tmp_path / "指定位置" / expected_name) if parent else ""
    assert loaded.schema_version == 2
    assert loaded.nodes[-1].params["output_dir"] == expected
    assert "parent_dir" not in to_dict(loaded)["nodes"][-1]["params"]
    assert raw == original


@pytest.mark.parametrize("parent", [False, 1, "relative"])
def test_invalid_v1_output_parent_is_not_silently_migrated(global_config, parent):
    raw = to_dict(new_definition("旧工作流", global_config))
    raw["schema_version"] = 1
    raw["nodes"][-1]["params"].pop("output_dir")
    raw["nodes"][-1]["params"]["parent_dir"] = parent
    with pytest.raises(WorkflowFormatError, match=r"parent_dir|output_dir"):
        from_dict(raw)
