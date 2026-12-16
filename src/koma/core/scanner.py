import logging
import shutil
import tempfile
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from natsort import natsorted
from PIL import Image

from koma.config import ARCHIVE_OUTPUT_FORMATS, ExtensionsConfig
from koma.core.archive import ArchiveHandler
from koma.core.image_matching import normalized_rgb
from koma.core.image_processor import ImageProcessor
from koma.core.results import format_space_shortage
from koma.core.task import TaskCancelled, TaskControl

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _CustomAdFeatures:
    dhash: int
    brightness: float
    aspect_ratio: float
    detail: bytes
    color: bytes
    ambiguous: bool


@dataclass
class ScanResult:
    to_convert: list[Path] = field(default_factory=list)
    to_copy: list[Path] = field(default_factory=list)
    misc: list[Path] = field(default_factory=list)
    ads: list[Path] = field(default_factory=list)
    junk: list[Path] = field(default_factory=list)
    archives: list[Path] = field(default_factory=list)
    scanned_files: list[Path] = field(default_factory=list)
    processed_archives: int = 0
    failed_archives: int = 0


class Scanner:
    def __init__(
        self,
        input_dir: Path,
        ext_config: ExtensionsConfig,
        image_processor: ImageProcessor,
    ):
        """
        初始化扫描器

        Args:
            input_dir: 扫描根目录
            ext_config: 扩展名配置
            image_processor: 图像处理器
        """
        self.input_dir = Path(input_dir)
        self.ext_config = ext_config
        self.image_processor = image_processor
        self.archive_handler = ArchiveHandler(self.ext_config)

        self.supported_img = self.ext_config.all_supported_img
        self.custom_ad_features: list[_CustomAdFeatures] = []

    def run(
        self,
        options: dict[str, Any] | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
        *,
        control: TaskControl | None = None,
        track_all_files: bool = False,
    ) -> Generator[tuple[Path, ScanResult], None, None]:
        options = options or {}
        if control:
            control.checkpoint()
        enable_ad_scan = options.get("enable_ad_scan", False)
        enable_custom_ad_scan = options.get("enable_custom_ad_scan", False)
        clean_non_images = options.get("clean_non_images", False)
        custom_ad_dir = options.get("custom_ad_dir")
        display_archive_source = options.get("display_archive_source")
        include_archives = options.get("include_archives", False)
        out_dir_str = options.get("archive_out_path")
        exclude_path = Path(out_dir_str).resolve() if out_dir_str else None
        if include_archives and exclude_path:
            source = self.input_dir.resolve()
            if source == exclude_path or source.is_relative_to(exclude_path):
                raise ValueError("压缩包输出目录不能是输入目录或其上级目录")

        if enable_ad_scan and enable_custom_ad_scan:
            self.custom_ad_features = self._load_custom_ads(
                custom_ad_dir, control=control
            )
        else:
            self.custom_ad_features = []

        try:
            for root, dirs, files in self.input_dir.walk():
                if control:
                    control.checkpoint()
                root_path = Path(root).resolve()
                if exclude_path:
                    try:
                        if root_path == exclude_path or root_path.is_relative_to(
                            exclude_path
                        ):
                            dirs[:] = []
                            continue
                    except ValueError:
                        pass

                root_path = Path(root)
                if progress_callback:
                    progress_callback(0, 0, f"正在扫描目录：{root_path.name}")
                result = ScanResult()

                # 普通扫描跳过隐藏目录；清理扫描遍历其中的文件并逐项分类。
                if not clean_non_images:
                    dirs[:] = [
                        directory for directory in dirs if not directory.startswith(".")
                    ]

                files = natsorted(files)

                image_candidates = []

                for f in files:
                    if control:
                        control.checkpoint()
                    f_path = root_path / f

                    # 压缩包扫描
                    if self._is_archive(f_path):
                        result.archives.append(f_path)

                        if include_archives:
                            if progress_callback:
                                progress_callback(0, 0, f"正在分析归档：{f_path.name}")
                            outcome = self._process_archive(
                                f_path, options, control=control
                            )
                            if outcome is True:
                                result.processed_archives += 1
                            elif outcome is None:
                                result.failed_archives += 1

                        continue
                    if track_all_files:
                        result.scanned_files.append(f_path)

                    # 垃圾分类只属于扫描清理；其他工具只消费图片和白名单类别。
                    if clean_non_images and self._is_junk(
                        f_path, clean_non_images=True
                    ):
                        logger.info(
                            f"⚠️ 发现杂项文件: "
                            f"{self._display_path(f_path, display_archive_source)}"
                        )
                        result.junk.append(f_path)
                        continue
                    if f_path.name.lower() in self.ext_config.misc_whitelist:
                        result.misc.append(f_path)
                        continue

                    if f_path.suffix.lower() in self.supported_img:
                        image_candidates.append(f)

                # 广告检测
                confirmed_ads = set()
                if image_candidates and enable_ad_scan:
                    confirmed_ads = self._detect_ads_in_folder(
                        root_path,
                        image_candidates,
                        enable_custom_ad_scan,
                        display_archive_source=display_archive_source,
                        control=control,
                    )

                # 结果归类
                self._categorize_files(
                    root_path,
                    image_candidates,
                    confirmed_ads,
                    result,
                    display_archive_source=display_archive_source,
                    control=control,
                )

                if (
                    result.to_convert
                    or result.to_copy
                    or result.misc
                    or result.ads
                    or result.junk
                    or result.archives
                    or result.processed_archives > 0
                    or (track_all_files and result.scanned_files)
                ):
                    yield root_path, result

        finally:
            if progress_callback:
                progress_callback(0, 0, "扫描分析完成")

    def _process_archive(
        self, archive_path: Path, options: dict, *, control: TaskControl | None = None
    ) -> bool | None:
        """返回 True（成功）、False（无需清理）或 None（失败）。"""
        if control:
            control.checkpoint()
        output_dir = options.get("archive_out_path")
        if not output_dir:
            return None

        try:
            required_space = archive_path.stat().st_size * 2.5
            temp_base = Path(tempfile.gettempdir())
            free_space = shutil.disk_usage(temp_base).free

            if free_space < required_space:
                logger.error(
                    f"❌ 跳过压缩包 {archive_path.name}: 磁盘空间不足，"
                    f"{format_space_shortage(required_space, free_space)}"
                )
                return None
        except TaskCancelled:
            raise
        except Exception:
            pass

        try:
            with tempfile.TemporaryDirectory(prefix="koma_extract_") as temp_dir:
                temp_root = Path(temp_dir)

                # 解压
                extracted = self.archive_handler.extract(
                    archive_path, temp_root, control=control
                )
                content_root = extracted.root
                archive_members = {
                    path: member.replace("\\", "/")
                    for member, path in extracted.members.items()
                }
                deleted_paths = []

                # 清理
                deleted_count = self._clean_directory_recursive(
                    content_root,
                    options.get("enable_ad_scan", False),
                    options.get("enable_custom_ad_scan", False),
                    control=control,
                    deleted_paths=deleted_paths,
                    display_archive_source=archive_path,
                    archive_members=archive_members,
                )
                if deleted_count == 0:
                    logger.info(f"⏩ 跳过干净压缩包: {archive_path.name}")
                    return False

                logger.info(f"🚫 发现杂项或广告: {archive_path.name}")

                # 归档清理始终发布可读取的新包；来源不变。
                from koma.core.cleanup import publish_cleaned_archive

                suffix = archive_path.suffix.lower().lstrip(".")
                pack_format = suffix if suffix in ARCHIVE_OUTPUT_FORMATS else "zip"
                final_path = publish_cleaned_archive(
                    content_root,
                    archive_path,
                    self.input_dir,
                    Path(output_dir),
                    pack_format=pack_format,
                    control=control,
                )
                for deleted in deleted_paths:
                    member = next(
                        (
                            name
                            if path == deleted
                            else name.removesuffix(
                                "/" + path.relative_to(deleted).as_posix()
                            )
                            for name, path in extracted.members.items()
                            if path.is_relative_to(deleted)
                        ),
                        deleted.relative_to(content_root).as_posix(),
                    )
                    logger.info(
                        "已删除归档成员: %s!/%s",
                        archive_path.absolute().as_posix(),
                        member,
                    )
                logger.info(
                    "✅ 已清理 %s 个文件: %s -> %s",
                    deleted_count,
                    archive_path.name,
                    final_path.absolute().as_posix(),
                )

                return True

        except TaskCancelled:
            raise

        except OSError as e:
            if e.errno == 28:
                logger.critical(f"⛔ 处理 {archive_path.name} 时磁盘空间耗尽！")
            else:
                logger.error(f"处理压缩包IO错误 {archive_path}: {e}")
            return None

        except Exception as e:
            logger.error(f"处理压缩包失败 {archive_path}: {e}")
            return None

    def _clean_directory_recursive(
        self,
        target_dir: Path,
        enable_ad_scan: bool,
        enable_custom_ad_scan: bool,
        *,
        control: TaskControl | None = None,
        display_archive_source: Path | None = None,
        archive_members: dict[Path, str] | None = None,
        deleted_paths: list[Path] | None = None,
    ) -> int:
        """递归清理临时目录中的垃圾和广告，成功发布后才记录成员删除。"""
        deleted_count = 0
        if deleted_paths is None:
            deleted_paths = []

        def fail_walk(error: OSError) -> None:
            raise error

        for root, _dirs, files in target_dir.walk(on_error=fail_walk):
            if control:
                control.checkpoint()
            root_path = Path(root)
            files = natsorted(files)

            image_candidates = []

            # 删杂项
            for f in files:
                if control:
                    control.checkpoint()
                f_path = root_path / f
                if self._is_junk(f_path, clean_non_images=True):
                    f_path.unlink()
                    deleted_count += 1
                    deleted_paths.append(f_path)
                elif f_path.suffix.lower() in self.supported_img:
                    image_candidates.append(f)

            # 删广告
            if enable_ad_scan and image_candidates:
                ads = self._detect_ads_in_folder(
                    root_path,
                    image_candidates,
                    enable_custom_ad_scan,
                    log_candidates=True,
                    display_archive_source=display_archive_source,
                    archive_members=archive_members,
                    control=control,
                )
                for ad in ads:
                    if control:
                        control.checkpoint()
                    (root_path / ad).unlink()
                    deleted_count += 1
                    deleted_paths.append(root_path / ad)

        return deleted_count

    def _is_junk(self, path: Path, *, clean_non_images: bool = False) -> bool:
        """仅扫描清理将非图片、非白名单文件视为垃圾。"""
        if not clean_non_images:
            return False
        if path.name.lower() in self.ext_config.misc_whitelist:
            return False
        return path.suffix.lower() not in self.supported_img

    def _is_archive(self, path: Path) -> bool:
        return path.suffix.lower() in self.ext_config.archive

    def _detect_ads_in_folder(
        self,
        root: Path,
        images: list[str],
        enable_custom_ad_scan: bool = False,
        *,
        display_archive_source: Path | None = None,
        log_candidates: bool = True,
        archive_members: dict[Path, str] | None = None,
        control: TaskControl | None = None,
    ) -> set[str]:
        """检测结尾二维码和自定义广告图"""
        confirmed = set()

        # 倒序检查最后几张图
        for i in range(len(images) - 1, -1, -1):
            if control:
                control.checkpoint()
            img_name = images[i]
            img_path = root / img_name
            try:
                info = self.image_processor.analyze(img_path)
            except TaskCancelled:
                raise
            except Exception:
                continue

            # 如果是正常漫画页（非动图、非灰度等），停止检测
            # 简单启发式：如果不是二维码广告且内容看起来正常，就认为到底了
            if info.is_animated:
                break

            if self.image_processor.has_ad_qrcode(img_path):
                confirmed.add(img_name)
            else:
                # 遇到第一张非广告图，停止倒序扫描
                break

        # 检测首2尾3自定义图
        if enable_custom_ad_scan and self.custom_ad_features:
            # 排除掉已经被刚才判定为二维码的图片
            remaining = [img for img in images if img not in confirmed]
            first_2 = remaining[:2]
            last_3 = remaining[-3:] if len(remaining) >= 3 else remaining
            candidates_to_check = list(dict.fromkeys(first_2 + last_3))

            for img_name in candidates_to_check:
                if control:
                    control.checkpoint()
                img_path = root / img_name
                features = self._custom_ad_features(img_path)
                if features is None:
                    continue
                if features.ambiguous:
                    if log_candidates:
                        logger.info(
                            "自定义广告候选信息不足，不自动确认，保留供人工判断: %s",
                            self._display_path(
                                img_path, display_archive_source, archive_members
                            ),
                        )
                    continue

                for template in self.custom_ad_features:
                    if control:
                        control.checkpoint()
                    if self._matches_custom_ad(features, template):
                        if log_candidates:
                            logger.debug(
                                "发现自定义广告: %s",
                                self._display_path(
                                    img_path, display_archive_source, archive_members
                                ),
                            )
                        confirmed.add(img_name)
                        break

        return confirmed

    def _display_path(
        self,
        path: Path,
        archive_source: Path | None,
        archive_members: dict[Path, str] | None = None,
    ) -> str:
        if archive_source is None:
            return str(path)
        if archive_members is not None and path in archive_members:
            return f"{archive_source.absolute().as_posix()}!/{archive_members[path]}"
        relative = path.absolute().relative_to(self.input_dir.absolute()).as_posix()
        return f"{archive_source}!/{relative}"

    def _categorize_files(
        self,
        root: Path,
        images: list[str],
        ads: set[str],
        result: ScanResult,
        *,
        display_archive_source: Path | None = None,
        control: TaskControl | None = None,
    ):
        for f_name in images:
            if control:
                control.checkpoint()
            file_path = root / f_name
            suffix = file_path.suffix.lower()
            if f_name in ads:
                logger.info(
                    f"🚫 发现广告图片: "
                    f"{self._display_path(file_path, display_archive_source)}"
                )
                result.ads.append(file_path)
            elif suffix in self.ext_config.convert:
                result.to_convert.append(file_path)
            elif suffix in self.ext_config.passthrough:
                result.to_copy.append(file_path)

    def _custom_ad_features(self, img_path: Path) -> _CustomAdFeatures | None:
        """一次解码提取小尺寸特征；不保留原图，纯色或稀疏标记不自动确认。"""
        try:
            with Image.open(img_path) as source, normalized_rgb(source) as rgb:
                with rgb.convert("L") as gray:
                    with gray.resize((9, 8), Image.Resampling.LANCZOS) as small:
                        pixels = small.tobytes()
                    with gray.resize((64, 64), Image.Resampling.LANCZOS) as detail:
                        histogram = detail.histogram()
                        detail_pixels = detail.tobytes()
                with rgb.resize((8, 8), Image.Resampling.LANCZOS) as color:
                    color_pixels = color.tobytes()

                count = len(detail_pixels)
                brightness = sum(i * n for i, n in enumerate(histogram)) / count
                variance = (
                    sum(i * i * n for i, n in enumerate(histogram)) / count
                    - brightness * brightness
                )
                # 两端各忽略 2% 像素，避免小黑标、噪点或 JPEG 振铃冒充有效结构。
                cumulative = 0
                low = high = 0
                for value, frequency in enumerate(histogram):
                    cumulative += frequency
                    if cumulative <= count * 0.02:
                        low = value + 1
                    if cumulative < count * 0.98:
                        high = value + 1

                dhash = 0
                for row in range(8):
                    for col in range(8):
                        index = row * 9 + col
                        if pixels[index] > pixels[index + 1]:
                            dhash |= 1 << (row * 8 + col)

                return _CustomAdFeatures(
                    dhash=dhash,
                    brightness=brightness,
                    aspect_ratio=rgb.width / rgb.height,
                    detail=detail_pixels,
                    color=color_pixels,
                    ambiguous=variance < 144 or high - low < 48,
                )
        except TaskCancelled:
            raise
        except Exception as exc:
            logger.debug("自定义广告特征提取失败 %s: %s", img_path.name, exc)
            return None

    @staticmethod
    def _matches_custom_ad(
        image: _CustomAdFeatures, template: _CustomAdFeatures
    ) -> bool:
        """dHash 只召回；比例、颜色和局部像素结构共同确认，不尝试裁边。"""
        if image.ambiguous or template.ambiguous:
            return False
        if (image.dhash ^ template.dhash).bit_count() > 5:
            return False
        if abs(image.brightness - template.brightness) > 30:
            return False
        if abs(image.aspect_ratio - template.aspect_ratio) > (
            0.02 * max(image.aspect_ratio, template.aspect_ratio)
        ):
            return False
        if sum(
            abs(a - b) for a, b in zip(image.color, template.color, strict=True)
        ) > 10 * len(image.color):
            return False

        total = outliers = 0
        blocks = [0] * 64
        for index, (a, b) in enumerate(zip(image.detail, template.detail, strict=True)):
            difference = abs(a - b)
            total += difference
            outliers += difference > 24
            blocks[(index // 512) * 8 + (index % 64) // 8] += difference
        # 除整体误差外限制局部差异，避免正文相近但局部标记不同的误删。
        return (
            total <= 8 * len(image.detail)
            and outliers <= 0.04 * len(image.detail)
            and max(blocks) <= 14 * 64
        )

    def _load_custom_ads(
        self, custom_ad_dir: str | None, *, control: TaskControl | None = None
    ) -> list[_CustomAdFeatures]:
        """每次扫描加载一次图库；低信息模板只提示人工判断，不参与确认。"""
        features = []
        if not custom_ad_dir:
            return features

        path = Path(custom_ad_dir)
        if not path.exists() or not path.is_dir():
            path.mkdir(parents=True, exist_ok=True)
            return features

        for file in path.iterdir():
            if control:
                control.checkpoint()
            if file.is_file() and file.suffix.lower() in self.supported_img:
                template = self._custom_ad_features(file)
                if template is None:
                    continue
                if template.ambiguous:
                    logger.info(
                        "自定义广告图库图像信息不足，不自动确认，保留相关页面供人工判断: %s",
                        file,
                    )
                    continue
                features.append(template)
        return features
