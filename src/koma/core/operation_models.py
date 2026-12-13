"""独立工具与工作流共用的显式参数。"""

from dataclasses import dataclass, field, fields
from pathlib import Path

from koma.config import ARCHIVE_OUTPUT_FORMATS, IMG_OUTPUT_FORMATS
from koma.core.file_safety import validate_prefix

DENOISE_LEVELS = (-1, 1, 2, 3)
DENOISE_MODELS = frozenset({"realcugan", "waifu2x"})


def denoise_levels(model_id: str, scale: int) -> tuple[int, ...]:
    return (-1, 3) if model_id == "realcugan" and scale == 4 else DENOISE_LEVELS


def validate_denoise(
    level: int, scale: int, model_id: str, field_name: str = "denoise_level"
) -> None:
    if type(level) is not int or level not in DENOISE_LEVELS:
        raise ValueError(f"{field_name}: 降噪等级必须为 -1（关）、1、2 或 3")
    if level not in denoise_levels(model_id, scale):
        raise ValueError(
            f"{field_name}: Real-CUGAN 4× 不支持降噪等级 1、2，请选择关或 3。"
        )


@dataclass
class CleanOptions:
    enable_ad_scan: bool = False
    enable_custom_ad_scan: bool = False
    custom_ad_dir: str = ""
    include_archives: bool = False
    pack_format: str = "zip"
    cleanup_policy: str = "review"


@dataclass
class RenameOptions:
    prefix: str = ""
    start_index: int = 0
    export_csv: bool = False
    include_archives: bool = False
    pack_format: str = "zip"


@dataclass
class ConvertOptions:
    format: str = "avif (svt)"
    quality: int = 75
    lossless: bool = False
    custom_params: str = ""
    custom_ext: str = ""
    preserve_whitelist: bool = True
    include_archives: bool = False
    pack_format: str = "zip"
    webp_compression_level: int = 4
    webp_preset: str = "drawing"


@dataclass
class UpscaleOptions:
    bw_model: str = "mangajanai"
    color_model: str = "illustrationjanai-denoise"
    color_network: str = "fdat_m"
    scale: int = 2
    include_archives: bool = True
    pack_format: str = "zip"
    preserve_whitelist: bool = True
    export_csv: bool = True
    bw_denoise_level: int = -1
    color_denoise_level: int = -1


@dataclass
class DedupeOptions:
    mode: str = "filename"
    threshold: int = 85
    policy: str = "manual"


@dataclass
class BindOptions:
    prefix: str = ""
    start_index: int = 0
    items: list[str] = field(default_factory=list)
    preserve_whitelist: bool = True


def validate_options(options: object, *, check_paths: bool = True) -> None:
    """拒绝错误类型，不能靠配置 dataclass 的容错静默修正任务参数。"""
    for item in fields(options):
        value = getattr(options, item.name)
        if item.type is bool and type(value) is not bool:
            raise ValueError(f"{item.name}: 必须是布尔值")
        if item.type is int and type(value) is not int:
            raise ValueError(f"{item.name}: 必须是整数")
        if item.type is str and type(value) is not str:
            raise ValueError(f"{item.name}: 必须是字符串")
    if hasattr(options, "prefix"):
        validate_prefix(options.prefix)
        if options.start_index < 0:
            raise ValueError("start_index: 起始编号必须非负")
    if (
        hasattr(options, "pack_format")
        and options.pack_format not in ARCHIVE_OUTPUT_FORMATS
    ):
        raise ValueError("pack_format: 不支持的归档格式")
    if isinstance(options, CleanOptions) and options.cleanup_policy not in {
        "review",
        "auto",
    }:
        raise ValueError("cleanup_policy: 无效的清理策略")
    if isinstance(options, ConvertOptions):
        if options.format not in IMG_OUTPUT_FORMATS:
            raise ValueError("format: 不支持的图片格式")
        if not 1 <= options.quality <= 100:
            raise ValueError("quality: 参数超出范围")
        if not 0 <= options.webp_compression_level <= 6:
            raise ValueError("webp_compression_level: 参数必须在 0–6")
        if options.webp_preset not in {
            "default",
            "drawing",
            "picture",
            "photo",
            "icon",
            "text",
        }:
            raise ValueError("webp_preset: 无效预设")
        if options.custom_ext:
            extension = options.custom_ext.removeprefix(".")
            validate_prefix(extension)
            if not extension or extension[-1] in ". ":
                raise ValueError("custom_ext: 无效的扩展名")
    if isinstance(options, UpscaleOptions):
        if options.bw_model not in {"mangajanai", "realcugan", "waifu2x", "none"}:
            raise ValueError("bw_model: 不支持的黑白页模型")
        if options.color_model not in {
            "illustrationjanai-denoise",
            "illustrationjanai-detail",
            "realcugan",
            "waifu2x",
            "none",
        }:
            raise ValueError("color_model: 不支持的彩色页模型")
        if options.color_network not in {"", "fdat_m", "span_s", "fdat_xl"}:
            raise ValueError("color_network: 不支持的网络")
        if options.scale not in {2, 4}:
            raise ValueError("scale: 倍率必须是 2 或 4")
        validate_denoise(
            options.bw_denoise_level,
            options.scale,
            options.bw_model,
            "bw_denoise_level",
        )
        validate_denoise(
            options.color_denoise_level,
            options.scale,
            options.color_model,
            "color_denoise_level",
        )
        if options.pack_format not in ARCHIVE_OUTPUT_FORMATS:
            raise ValueError("pack_format: 不支持的归档格式")
        if options.bw_model == options.color_model == "none":
            raise ValueError("至少启用一类页面的高清化")
    if isinstance(options, DedupeOptions):
        if options.mode not in {"filename", "cover"} or options.policy not in {
            "manual",
            "keep_newest",
        }:
            raise ValueError("mode/policy: 无效的查重选项")
        if not 80 <= options.threshold <= 99:
            raise ValueError("threshold: 阈值必须在 80–99")
    if isinstance(options, BindOptions):
        if not isinstance(options.items, list) or any(
            type(v) is not str for v in options.items
        ):
            raise ValueError("items: 必须是路径字符串列表")
        from pathlib import PurePosixPath

        for value in options.items:
            path = PurePosixPath(value)
            if (
                not value
                or path.is_absolute()
                or ".." in path.parts
                or "\\" in value
                or ":" in value
            ):
                raise ValueError("items: 只允许数据集相对 POSIX 路径")
    if check_paths and getattr(options, "enable_custom_ad_scan", False):
        from PIL import Image

        from koma.config import ExtensionsConfig

        folder = Path(options.custom_ad_dir)
        if not options.custom_ad_dir or not folder.is_dir():
            raise ValueError("custom_ad_dir: 自定义图库不存在")
        for path in folder.iterdir():
            if (
                path.is_file()
                and path.suffix.lower() in ExtensionsConfig().all_supported_img
            ):
                try:
                    with Image.open(path) as image:
                        image.verify()
                    break
                except (OSError, ValueError):
                    continue
        else:
            raise ValueError("custom_ad_dir: 图库中没有可读支持图片")
