import copy
import math

import pytest

from koma.core.workflow.model import (
    WorkflowFormatError,
    from_dict,
    new_definition,
    new_node,
    to_dict,
)


def test_roundtrip_explicit_settings_params_and_positions(global_config, tmp_path):
    definition = new_definition("中文 工作流", global_config)
    definition.nodes[0].params["path"] = str(tmp_path / "输入 空格")
    definition.nodes.insert(1, new_node("scan_clean", global_config, (280.5, -15.0)))
    definition.nodes.insert(2, new_node("rename", global_config, (560.0, 22.0)))
    definition.nodes[2].params.update(prefix="页", start_index=3)
    assert from_dict(to_dict(definition)) == definition
    global_config.extensions.convert.clear()
    assert ".png" in definition.settings["extensions"]["convert"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda value: value.update(schema_version=2),
        lambda value: value.update(schema_version=True),
        lambda value: value.update(extra=True),
        lambda value: value.update(name="  "),
        lambda value: value["nodes"][0]["params"].update(unknown=1),
        lambda value: value["nodes"][0]["params"].update(path="relative/path"),
        lambda value: value["nodes"][0]["params"].update(archive_mode="shell"),
        lambda value: value["nodes"][0].update(position=[math.inf, 0]),
        lambda value: value["nodes"][0].update(position=[True, 0]),
        lambda value: value["nodes"][-1].update(id=value["nodes"][0]["id"]),
        lambda value: value["settings"].update(app={}),
        lambda value: value["settings"]["scanner"].update(enable_ad_scan=1),
    ],
)
def test_invalid_definition_rejected(global_config, mutate):
    raw = to_dict(new_definition("测试", global_config))
    mutate(raw)
    with pytest.raises(WorkflowFormatError):
        from_dict(raw)


def test_drafts_allow_missing_paths_and_out_of_range_values(global_config):
    draft = new_definition("未完成", global_config)
    node = new_node("rename", global_config)
    node.params["start_index"] = -2
    draft.nodes.insert(1, node)
    assert from_dict(to_dict(draft)) == draft
    node.params["start_index"] = True
    with pytest.raises(WorkflowFormatError, match="类型"):
        to_dict(draft)


def test_repeated_module_allowed_endpoints_fixed(global_config):
    draft = new_definition("重复模块", global_config)
    draft.nodes[1:1] = [
        new_node("rename", global_config),
        new_node("rename", global_config),
    ]
    assert from_dict(to_dict(draft)) == draft
    invalid = copy.deepcopy(draft)
    invalid.nodes.insert(1, new_node("input", global_config))
    with pytest.raises(WorkflowFormatError):
        to_dict(invalid)
