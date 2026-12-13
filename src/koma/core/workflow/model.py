"""JSON v2 单链定义；输出节点保存具体运行目录。"""

import copy
import math
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from koma.config import ARCHIVE_OUTPUT_FORMATS, GlobalConfig, is_upscale_device
from koma.core.operation_models import validate_denoise


@dataclass
class WorkflowCleanOptions:
    enable_ad_scan: bool = False
    enable_custom_ad_scan: bool = False


@dataclass
class WorkflowRenameOptions:
    prefix: str = ""
    start_index: int = 0


@dataclass
class WorkflowConvertOptions:
    format: str = "avif (svt)"
    quality: int = 75
    lossless: bool = False
    custom_params: str = ""
    custom_ext: str = ""
    webp_compression_level: int = 4
    webp_preset: str = "drawing"


@dataclass
class WorkflowUpscaleOptions:
    bw_model: str = "mangajanai"
    color_model: str = "illustrationjanai-denoise"
    color_network: str = "fdat_m"
    scale: int = 2
    device: str = "auto"
    bw_denoise_level: int = -1
    color_denoise_level: int = -1


@dataclass
class WorkflowDedupeOptions:
    mode: str = "filename"
    threshold: int = 85


@dataclass
class WorkflowBindOptions:
    prefix: str = ""
    start_index: int = 0


NODE_OPTIONS = {
    "scan_clean": WorkflowCleanOptions,
    "rename": WorkflowRenameOptions,
    "upscale": WorkflowUpscaleOptions,
    "convert": WorkflowConvertOptions,
    "dedupe": WorkflowDedupeOptions,
    "bind": WorkflowBindOptions,
}
KINDS = {"input", "output", *NODE_OPTIONS}

SCHEMA_VERSION = 2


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


@dataclass(frozen=True)
class Origin:
    source_paths: tuple[str, ...]
    mtime_ns: int


@dataclass
class Dataset:
    """当前路径映射和全程不丢弃的原始文件大小快照。"""

    root: Path
    origins: dict[str, Origin]
    include_archives: bool = False
    preserve_whitelist: bool = True
    # 键是原始来源路径（归档成员使用 archive!/member），删除后仍保留。
    source_sizes: dict[str, int] = field(default_factory=dict)
    # 两级键分别是当前归档相对路径和当前成员名；值始终指向原始来源。
    archive_origins: dict[str, dict[str, Origin]] = field(default_factory=dict)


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
        defaults = {
            "path": "",
            "include_archives": False,
            "preserve_whitelist": True,
        }
    elif node.kind == "output":
        defaults = {"output_dir": "", "archive_mode": "preserve", "pack_format": "zip"}
    else:
        defaults = asdict(NODE_OPTIONS[node.kind]())
    _keys(node.params, defaults, f"{node.kind}.params")
    for name, example in defaults.items():
        _typed(node.params[name], example, f"{node.kind}.{name}")
    enums = {
        "archive_mode": {"preserve", "pack"}
        if node.kind == "output"
        else {"preserve", "extract"},
        "pack_format": ARCHIVE_OUTPUT_FORMATS,
        "mode": {"filename", "cover"},
        "format": {"avif (svt)", "avif (aom)", "webp", "jxl"},
        "bw_model": {"mangajanai", "realcugan", "waifu2x", "none"},
        "color_model": {
            "illustrationjanai-denoise",
            "illustrationjanai-detail",
            "realcugan",
            "waifu2x",
            "none",
        },
        "color_network": {"", "fdat_m", "span_s", "fdat_xl"},
        "scale": {2, 4},
        "webp_preset": {
            "default",
            "drawing",
            "picture",
            "photo",
            "icon",
            "text",
        },
    }
    for name, values in enums.items():
        if name in node.params and node.params[name] not in values:
            raise WorkflowFormatError(f"{node.kind}.{name}: 无效枚举值")
    if node.kind == "upscale":
        if not is_upscale_device(node.params["device"]):
            raise WorkflowFormatError("upscale.device: 无效的运行设备")
        try:
            for route in ("bw", "color"):
                field_name = f"{route}_denoise_level"
                validate_denoise(
                    node.params[field_name],
                    node.params["scale"],
                    node.params[f"{route}_model"],
                    field_name,
                )
        except ValueError as error:
            raise WorkflowFormatError(f"upscale.{error}") from error
    if node.kind == "convert" and not (0 <= node.params["webp_compression_level"] <= 6):
        raise WorkflowFormatError("convert.webp_compression_level: 参数必须在 0–6")
    path_name = (
        "path"
        if node.kind == "input"
        else "output_dir"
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


def to_dict(definition: WorkflowDefinition) -> dict:
    validate_structure(definition)
    return {
        "schema_version": definition.schema_version,
        "id": definition.id,
        "name": definition.name,
        "nodes": [
            {"id": node.id, "kind": node.kind, "params": copy.deepcopy(node.params)}
            for node in definition.nodes
        ],
    }


def from_dict(data: dict) -> WorkflowDefinition:
    if type(data) is not dict:
        raise WorkflowFormatError("workflow 必须是对象")
    _keys(data, ("schema_version", "id", "name", "nodes"), "workflow")
    version = data["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise WorkflowFormatError(f"不支持工作流 schema: {version}")
    if type(data["nodes"]) is not list:
        raise WorkflowFormatError("nodes 必须是数组")
    nodes = []
    for index, raw in enumerate(data["nodes"]):
        if type(raw) is not dict:
            raise WorkflowFormatError("node 必须是对象")
        _keys(raw, ("id", "kind", "params"), "node")
        kind = raw["kind"]
        if type(kind) is not str or kind not in KINDS:
            raise WorkflowFormatError(f"未知节点类型: {kind}")
        params = copy.deepcopy(raw["params"])
        if type(params) is not dict:
            raise WorkflowFormatError("node.params 必须是对象")
        nodes.append(WorkflowNode(raw["id"], kind, params, (280.0 * index, 0.0)))
    definition = WorkflowDefinition(version, data["id"], data["name"], nodes)
    validate_structure(definition)
    return definition


def new_node(
    kind: str, config: GlobalConfig, position: tuple[float, float] = (0.0, 0.0)
) -> WorkflowNode:
    if kind == "input":
        params = {"path": "", "include_archives": False, "preserve_whitelist": True}
    elif kind == "output":
        params = {"output_dir": "", "archive_mode": "preserve", "pack_format": "zip"}
    elif kind == "scan_clean":
        params = {
            "enable_ad_scan": config.scanner.enable_ad_scan,
            "enable_custom_ad_scan": config.scanner.enable_custom_ad_scan,
        }
    elif kind in {"convert", "upscale"}:
        source = asdict(config.converter if kind == "convert" else config.upscaler)
        params = {
            name: source.get(name, default)
            for name, default in asdict(NODE_OPTIONS[kind]()).items()
        }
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
    )
    validate_structure(definition)
    return definition
