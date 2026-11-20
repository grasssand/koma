"""JSON v1 单链定义；数组是唯一执行顺序，不持久化第二套边。"""

import copy
import math
import re
import uuid
from dataclasses import asdict, dataclass, fields
from pathlib import Path, PurePosixPath

from koma.config import (
    DeduplicatorConfig,
    ExtensionsConfig,
    GlobalConfig,
    ScannerConfig,
)
from koma.core.operation_models import (
    BindOptions,
    CleanOptions,
    ConvertOptions,
    DedupeOptions,
    RenameOptions,
)

SCHEMA_VERSION = 1
NODE_OPTIONS = {
    "scan_clean": CleanOptions,
    "rename": RenameOptions,
    "convert": ConvertOptions,
    "dedupe": DedupeOptions,
    "bind": BindOptions,
}
KINDS = {"input", "output", *NODE_OPTIONS}
SETTINGS_TYPES = {
    "extensions": ExtensionsConfig,
    "scanner": ScannerConfig,
    "deduplicator": DeduplicatorConfig,
}


@dataclass
class WorkflowNode:
    id: str
    kind: str
    params: dict
    position: tuple[float, float]


@dataclass
class WorkflowDefinition:
    schema_version: int
    id: str
    name: str
    nodes: list[WorkflowNode]
    settings: dict


@dataclass(frozen=True)
class Origin:
    source_paths: tuple[str, ...]
    mtime_ns: int


@dataclass
class Dataset:
    root: Path
    origins: dict[str, Origin]


@dataclass(frozen=True)
class ValidationIssue:
    node_id: str | None
    field: str
    message: str


class WorkflowFormatError(ValueError):
    """定义损坏、未知版本或含不可解释字段。"""


def validate_id(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise WorkflowFormatError("ID 必须是 32 位小写十六进制")


def _keys(value, expected, context):
    if type(value) is not dict or set(value) != set(expected):
        raise WorkflowFormatError(f"{context}: 字段必须恰好为 {', '.join(expected)}")


def _typed(value, example, context):
    if type(example) is list or type(example) is set:
        if type(value) is not list or any(type(item) is not str for item in value):
            raise WorkflowFormatError(f"{context}: 必须是字符串数组")
    elif type(value) is not type(example):
        raise WorkflowFormatError(f"{context}: 类型错误（不接受 bool 代替整数）")


def validate_node_structure(node: WorkflowNode) -> None:
    validate_id(node.id)
    if type(node.kind) is not str or node.kind not in KINDS:
        raise WorkflowFormatError(f"未知节点类型: {node.kind}")
    if (
        type(node.position) is not tuple
        or len(node.position) != 2
        or any(
            type(value) not in {int, float} or not math.isfinite(value)
            for value in node.position
        )
    ):
        raise WorkflowFormatError("position: 必须是两个有限坐标")
    if node.kind == "input":
        defaults = {"path": "", "archive_mode": "preserve"}
    elif node.kind == "output":
        defaults = {"parent_dir": ""}
    else:
        defaults = asdict(NODE_OPTIONS[node.kind]())
    _keys(node.params, defaults, f"{node.kind}.params")
    for name, example in defaults.items():
        _typed(node.params[name], example, f"{node.kind}.{name}")
    enums = {
        "archive_mode": {"preserve", "extract"},
        "pack_format": {"zip", "cbz", "7z", "cb7"},
        "cleanup_policy": {"review", "auto"},
        "mode": {"filename", "cover"},
        "policy": {"manual", "keep_newest"},
        "format": {"avif (svt)", "avif (aom)", "webp", "jxl"},
    }
    for name, values in enums.items():
        if name in node.params and node.params[name] not in values:
            raise WorkflowFormatError(f"{node.kind}.{name}: 无效枚举值")
    path_name = (
        "path"
        if node.kind == "input"
        else "parent_dir"
        if node.kind == "output"
        else None
    )
    if (
        path_name
        and node.params[path_name]
        and not Path(node.params[path_name]).is_absolute()
    ):
        raise WorkflowFormatError(
            f"{node.kind}.{path_name}: 持久化路径必须绝对，不以 cwd 解释"
        )
    if (
        node.params.get("enable_custom_ad_scan")
        and node.params.get("custom_ad_dir")
        and not Path(node.params["custom_ad_dir"]).is_absolute()
    ):
        raise WorkflowFormatError("custom_ad_dir: 启用的图库路径必须绝对")
    if node.kind == "bind":
        for value in node.params["items"]:
            path = PurePosixPath(value)
            if (
                not value
                or path.is_absolute()
                or ".." in path.parts
                or "\\" in value
                or ":" in value
            ):
                raise WorkflowFormatError("bind.items: 只允许数据集相对 POSIX 路径")


def validate_structure(definition: WorkflowDefinition) -> None:
    if (
        type(definition.schema_version) is not int
        or definition.schema_version != SCHEMA_VERSION
    ):
        raise WorkflowFormatError(f"不支持工作流 schema: {definition.schema_version}")
    validate_id(definition.id)
    if type(definition.name) is not str or not definition.name.strip():
        raise WorkflowFormatError("工作流名称不能为空")
    if (
        type(definition.nodes) is not list
        or len(definition.nodes) < 2
        or any(not isinstance(node, WorkflowNode) for node in definition.nodes)
    ):
        raise WorkflowFormatError("工作流至少包含 input → output")
    if (
        definition.nodes[0].kind != "input"
        or definition.nodes[-1].kind != "output"
        or any(node.kind in {"input", "output"} for node in definition.nodes[1:-1])
    ):
        raise WorkflowFormatError("必须恰好一个 input 首节点和 output 尾节点")
    ids = set()
    for node in definition.nodes:
        validate_node_structure(node)
        if node.id in ids:
            raise WorkflowFormatError("节点 ID 重复")
        ids.add(node.id)
    _keys(definition.settings, SETTINGS_TYPES, "settings")
    for name, model in SETTINGS_TYPES.items():
        defaults = asdict(model())
        section = definition.settings[name]
        _keys(section, defaults, f"settings.{name}")
        for key, example in defaults.items():
            _typed(section[key], example, f"settings.{name}.{key}")


def to_dict(definition: WorkflowDefinition) -> dict:
    validate_structure(definition)
    result = asdict(definition)
    for node in result["nodes"]:
        node["position"] = list(node["position"])
    return result


def from_dict(data: dict) -> WorkflowDefinition:
    _keys(data, ("schema_version", "id", "name", "nodes", "settings"), "workflow")
    if type(data["nodes"]) is not list:
        raise WorkflowFormatError("nodes 必须是数组")
    nodes = []
    for raw in data["nodes"]:
        _keys(raw, ("id", "kind", "params", "position"), "node")
        if type(raw["position"]) is not list:
            raise WorkflowFormatError("position 必须是数组")
        nodes.append(
            WorkflowNode(
                raw["id"],
                raw["kind"],
                copy.deepcopy(raw["params"]),
                tuple(raw["position"]),
            )
        )
    definition = WorkflowDefinition(
        data["schema_version"],
        data["id"],
        data["name"],
        nodes,
        copy.deepcopy(data["settings"]),
    )
    validate_structure(definition)
    return definition


def settings_snapshot(config: GlobalConfig) -> dict:
    result = {}
    for name in SETTINGS_TYPES:
        result[name] = {
            item.name: sorted(value)
            if isinstance(value := getattr(getattr(config, name), item.name), set)
            else copy.deepcopy(value)
            for item in fields(getattr(config, name))
        }
    return result


def new_node(
    kind: str, config: GlobalConfig, position: tuple[float, float] = (0.0, 0.0)
) -> WorkflowNode:
    if kind == "input":
        params = {"path": "", "archive_mode": "preserve"}
    elif kind == "output":
        params = {"parent_dir": ""}
    elif kind == "scan_clean":
        params = asdict(
            CleanOptions(
                enable_ad_scan=config.scanner.enable_ad_scan,
                enable_custom_ad_scan=config.scanner.enable_custom_ad_scan,
                custom_ad_dir=str(config.custom_ad_dir.absolute()),
                enable_archive_scan=config.scanner.enable_archive_scan,
            )
        )
    elif kind == "convert":
        params = asdict(
            ConvertOptions(
                **asdict(config.converter),
                custom_ad_dir=str(config.custom_ad_dir.absolute()),
            )
        )
    elif kind in NODE_OPTIONS:
        params = asdict(NODE_OPTIONS[kind]())
    else:
        raise WorkflowFormatError(f"未知节点类型: {kind}")
    return WorkflowNode(uuid.uuid4().hex, kind, params, position)


def new_definition(name: str, config: GlobalConfig) -> WorkflowDefinition:
    definition = WorkflowDefinition(
        SCHEMA_VERSION,
        uuid.uuid4().hex,
        name,
        [new_node("input", config), new_node("output", config, (280.0, 0.0))],
        settings_snapshot(config),
    )
    validate_structure(definition)
    return definition
