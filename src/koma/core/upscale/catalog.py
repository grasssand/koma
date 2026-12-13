"""随程序固定的高清化资源、能力与许可；不从网络读取执行规则。"""

import json
import platform
import re
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from koma.core.operation_models import validate_denoise


@dataclass(frozen=True)
class ResourceFile:
    path: str
    size_bytes: int
    sha256: str
    role: str


@dataclass(frozen=True)
class Asset:
    url: str
    size_bytes: int
    sha256: str
    format: str
    files: tuple[ResourceFile, ...]


@dataclass(frozen=True)
class Weight:
    id: str
    path: str
    scale: int
    dtype: str
    input_multiple: int
    min_input: int = 1
    height_max: int | None = None
    network: str = ""
    denoise_level: int = -1


@dataclass(frozen=True)
class Model:
    id: str
    revision: str
    display_name: str
    runtime: str
    scales: tuple[int, ...]
    platforms: tuple[str, ...]
    license_id: str
    license_source: str
    license_text: str
    assets: tuple[Asset, ...]
    weights: tuple[Weight, ...]
    description: str
    model_directory: str = ""
    executable: str = ""
    # 384px 核心与64px上下文将最大输入限制为原来的512px
    tile: int = 384
    halo: int = 64
    archive_prefix: str = ""
    supports_cpu: bool = True
    project_url: str = ""
    package_id: str = ""
    package_name: str = ""

    @property
    def networks(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(weight.network for weight in self.weights if weight.network)
        )

    def default_network(self, scale: int) -> str:
        """按倍率选用清单中的首个网络。"""
        for weight in self.weights:
            if weight.scale == scale:
                return weight.network
        return ""

    def networks_for_scale(self, scale: int) -> tuple[str, ...]:
        if type(scale) is not int:
            return ()
        return tuple(
            dict.fromkeys(
                weight.network
                for weight in self.weights
                if weight.scale == scale and weight.network
            )
        )

    @property
    def model_bytes(self) -> int:
        return sum(
            member.size_bytes
            for asset in self.assets
            for member in asset.files
            if member.role != "ignored"
        )

    @property
    def download_bytes(self) -> int:
        return sum(asset.size_bytes for asset in self.assets)

    @property
    def weight_bytes(self) -> int:
        return sum(
            member.size_bytes
            for asset in self.assets
            for member in asset.files
            if member.role == "weight"
        )

    @property
    def runtime_bytes(self) -> int:
        return sum(
            member.size_bytes
            for asset in self.assets
            for member in asset.files
            if member.role == "runtime"
        )

    def supports_platform(self) -> bool:
        return f"{sys.platform}-{platform.machine().lower()}" in self.platforms

    def denoise_for(self, level: int) -> int:
        return level if self.runtime == "ncnn" else -1

    def weight(
        self, scale: int, height: int, network: str = "", denoise_level: int = -1
    ) -> Weight:
        if type(scale) is not int or scale not in self.scales:
            raise ValueError(f"{self.display_name} 不支持 {scale} 倍高清化")
        level = self.denoise_for(denoise_level)
        validate_denoise(level, scale, self.id)
        selected_network = network or self.default_network(scale)
        if selected_network not in self.networks:
            if network:
                raise ValueError(f"{self.display_name} 不支持网络 {network}")
            selected_network = ""
        for weight in self.weights:
            if (
                weight.scale == scale
                and weight.network == selected_network
                and weight.denoise_level == level
                and (weight.height_max is None or height <= weight.height_max)
            ):
                return weight
        raise ValueError(
            f"{self.display_name} 不支持网络 {selected_network} 的 {scale} 倍高清化"
        )

    def install_path(self, archive_path: str) -> str:
        """将归档成员映射到稳定且较短的配置目录相对路径。"""
        prefix = f"{self.archive_prefix}/" if self.archive_prefix else ""
        if prefix and not archive_path.startswith(prefix):
            raise ValueError(f"归档成员不在固定根目录下：{archive_path}")
        return relative_path(archive_path[len(prefix) :])


def relative_path(value: str) -> str:
    """清单路径使用可移植相对路径，拒绝盘符、链接逃逸和 Windows 别名。"""
    if not isinstance(value, str) or value in {"", ".", ".."}:
        raise ValueError("资源路径不能为空或指向目录根")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or "\\" in value
        or ":" in value
        or path.as_posix() != value
        or any(part in {".", ".."} or part.endswith((".", " ")) for part in path.parts)
    ):
        raise ValueError(f"非法资源相对路径：{value}")
    for part in path.parts:
        if re.search(r'[<>"|?*\x00-\x1f]', part) or part.split(".")[0].upper() in {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10)),
        }:
            raise ValueError(f"非法资源相对路径：{value}")
    return value


def _digest(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("资源 SHA-256 必须为固定的 64 位十六进制值")
    return value


def _size(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("资源字节数必须为正整数")
    return value


def _official_url(value: str) -> str:
    url = urlsplit(value)
    if (
        url.scheme != "https"
        or url.netloc != "github.com"
        or url.query
        or url.fragment
        or not any(
            url.path.startswith(f"/{repository}/releases/download/")
            for repository in (
                "the-database/MangaJaNai",
                "nihui/realcugan-ncnn-vulkan",
                "nihui/waifu2x-ncnn-vulkan",
            )
        )
    ):
        raise ValueError("高清化资源只允许固定官方 HTTPS 发布地址")
    return value


@cache
def catalog() -> dict[str, Model]:
    """只加载程序内固定清单；模型安装收据不能改变 URL 或文件边界。"""
    resource_root = Path(__file__).resolve().parents[2] / "resources" / "upscale"
    raw = json.loads((resource_root / "catalog.json").read_text(encoding="utf-8"))
    if raw["schema_version"] != 1:
        raise ValueError("不支持的高清化资源清单版本")
    models = {}
    for item in raw["models"]:
        model_id = item["id"]
        if (
            model_id
            not in {
                "mangajanai",
                "illustrationjanai-denoise",
                "illustrationjanai-detail",
                "realcugan",
                "waifu2x",
            }
            or model_id in models
        ):
            raise ValueError("高清化清单含重复或未知模型")
        revision = relative_path(item["revision"])
        if "/" in revision:
            raise ValueError("资源修订必须是单一目录名")
        package_id = item.get("package_id", "")
        package_name = item.get("package_name", "")
        if (
            not isinstance(package_id, str)
            or not isinstance(package_name, str)
            or bool(package_id) != bool(package_name)
            or (
                package_id and not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", package_id)
            )
            or package_name != package_name.strip()
        ):
            raise ValueError("模型管理组需要有效的标识和名称")
        if package_id and any(
            model.package_id == package_id and model.package_name != package_name
            for model in models.values()
        ):
            raise ValueError("同一模型管理组的名称必须一致")
        archive_prefix = item.get("archive_prefix", "")
        if archive_prefix:
            archive_prefix = relative_path(archive_prefix)
            if item["runtime"] != "ncnn" or "/" in archive_prefix:
                raise ValueError("固定归档根目录只允许 NCNN 单层名称")
        assets = []
        paths = set()
        for entry in item["assets"]:
            members = []
            for member in entry["files"]:
                name = relative_path(member["path"])
                if name.casefold() in paths:
                    raise ValueError(f"重复资源路径：{name}")
                if archive_prefix and not name.startswith(f"{archive_prefix}/"):
                    raise ValueError("资源成员不在固定归档根目录下")
                paths.add(name.casefold())
                role = member["role"]
                if role not in {"weight", "runtime", "license", "ignored"}:
                    raise ValueError("资源文件用途无效")
                suffix = PurePosixPath(name).suffix.lower()
                if suffix in {".pth", ".pt", ".py", ".bat", ".cmd", ".ps1", ".sh"}:
                    raise ValueError("不允许导入训练权重或脚本")
                if suffix in {".exe", ".dll"} and (
                    item["runtime"] != "ncnn" or role != "runtime"
                ):
                    raise ValueError("只有固定 NCNN 运行库允许原生组件")
                members.append(
                    ResourceFile(
                        name,
                        _size(member["size_bytes"]),
                        _digest(member["sha256"]),
                        role,
                    )
                )
            if entry["format"] not in {"zip", "7z"} or not members:
                raise ValueError("无效资源包格式或空成员清单")
            assets.append(
                Asset(
                    _official_url(entry["url"]),
                    _size(entry["size_bytes"]),
                    _digest(entry["sha256"]),
                    entry["format"],
                    tuple(members),
                )
            )
        scales = tuple(item["scales"])
        if not scales or any(
            type(scale) is not int or scale not in {2, 4} for scale in scales
        ):
            raise ValueError("高清化清单倍率无效")
        weights = []
        for entry in item["weights"]:
            archive_path = relative_path(entry["path"])
            path = archive_path
            if archive_prefix:
                prefix = f"{archive_prefix}/"
                if not archive_path.startswith(prefix):
                    raise ValueError("NCNN 权重不在固定归档根目录下")
                path = archive_path[len(prefix) :]
            if archive_path.casefold() not in paths or entry["dtype"] not in {
                "float16",
                "float32",
                "ncnn",
            }:
                raise ValueError("权重路径或张量类型无效")
            multiple = _size(entry["input_multiple"])
            minimum = _size(entry.get("minimum_input", 1))
            if type(entry["scale"]) is not int or entry["scale"] not in scales:
                raise ValueError("权重倍率不在模型能力内")
            if entry.get("height_max") is not None:
                _size(entry["height_max"])
            level = entry.get("denoise_level", -1)
            validate_denoise(level, entry["scale"], model_id)
            if (
                entry["dtype"] == "ncnn"
                and archive_path.endswith(".bin")
                and archive_path.removesuffix(".bin").casefold() + ".param" not in paths
            ):
                raise ValueError("NCNN 权重缺少配对的网络参数")
            weights.append(
                Weight(
                    entry["id"],
                    path,
                    entry["scale"],
                    entry["dtype"],
                    multiple,
                    minimum,
                    entry.get("height_max"),
                    entry.get("network", ""),
                    level,
                )
            )
        if any(
            not any(weight.scale == scale for weight in weights) for scale in scales
        ):
            raise ValueError("清单缺少所声明倍率的权重")
        model_directory = (
            relative_path(item["model_directory"])
            if item.get("model_directory")
            else ""
        )
        executable = relative_path(item["executable"]) if item.get("executable") else ""
        if item["runtime"] == "ncnn" and (
            not model_directory
            or "/" in model_directory
            or not executable.endswith(".exe")
            or "/" in executable
        ):
            raise ValueError("NCNN 需要短的固定模型目录及程序名")
        license_info = item["license"]
        license_path = resource_root / relative_path(license_info["file"])
        text = license_path.read_text(encoding="utf-8")
        if (
            not text.strip()
            or not assets
            or not weights
            or item["runtime"] not in {"onnx", "ncnn"}
        ):
            raise ValueError("清单缺少资源、权重、许可或有效后端")
        models[model_id] = Model(
            model_id,
            revision,
            item["display_name"],
            item["runtime"],
            scales,
            tuple(item["platforms"]),
            license_info["id"],
            license_info["source"],
            text,
            tuple(assets),
            tuple(weights),
            item["description"],
            project_url=item.get("project_url", ""),
            model_directory=model_directory,
            executable=executable,
            archive_prefix=archive_prefix,
            supports_cpu=item.get("supports_cpu", True),
            package_id=package_id,
            package_name=package_name,
        )
    if set(models) != {
        "mangajanai",
        "illustrationjanai-denoise",
        "illustrationjanai-detail",
        "realcugan",
        "waifu2x",
    }:
        raise ValueError("高清化资源清单缺少固定模型")
    return models
