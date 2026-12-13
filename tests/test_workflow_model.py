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


def test_upscale_denoise_roundtrips_and_validates_each_route(global_config):
    definition = new_definition("分开降噪", global_config)
    node = new_node("upscale", global_config)
    definition.nodes.insert(1, node)
    node.params.update(
        bw_model="waifu2x",
        color_model="realcugan",
        scale=4,
        bw_denoise_level=2,
        color_denoise_level=3,
    )
    raw = to_dict(definition)
    assert from_dict(raw).nodes[1].params == node.params
    params = raw["nodes"][1]["params"]
    for value in (True, 0, 1, 2, 4, "3", 3.0):
        params["color_denoise_level"] = value
        with pytest.raises(WorkflowFormatError, match="color_denoise_level"):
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


def test_unknown_node_kind_cannot_be_loaded_as_dedupe(global_config):
    raw = to_dict(new_definition("未知节点", global_config))
    raw["nodes"].insert(
        1,
        {
            "id": "f" * 32,
            "kind": "future_upscale",
            "params": {"mode": "filename", "threshold": 85},
        },
    )
    with pytest.raises(WorkflowFormatError, match="未知节点类型"):
        from_dict(raw)
