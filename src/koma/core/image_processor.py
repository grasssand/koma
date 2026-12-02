import logging
import math
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image

from koma.config import ScannerConfig

logger = logging.getLogger(__name__)


@dataclass
class ImageInfo:
    is_animated: bool = False
    is_grayscale: bool = False
    bit_depth: int | None = None
    has_alpha: bool = False
    frame_rate: tuple[int, int] | None = None
    last_frame_duration: float | None = None


class ImageProcessor:
    def __init__(self, config: ScannerConfig):
        self.config = config

        self._qr_detector = None
        self._qr_engine_type = None
        self._qr_decode_detector = None
        self._qr_decode_attempted = False
        self._qr_standard_detector = None

    def analyze(self, file_path: Path) -> ImageInfo:
        """分析图片的动画、灰度、位深和透明度属性。"""
        pillow_mode: str | None = None
        pillow_alpha = False
        pillow_bit_depth: int | None = None
        is_animated = False
        frame_rate = None

        try:
            # 仅读取 Pillow 头部；像素数据由下面唯一一次 OpenCV 解码提供。
            with Image.open(file_path) as image:
                pillow_mode = image.mode
                is_animated = bool(
                    getattr(image, "is_animated", False)
                    or getattr(image, "n_frames", 1) > 1
                )
                duration = image.info.get("duration")
                if (
                    is_animated
                    and isinstance(duration, (int, float))
                    and math.isfinite(duration)
                    and duration > 0
                ):
                    rate = (Fraction(1000) / Fraction(str(duration))).limit_denominator(
                        1_000_000
                    )
                    frame_rate = rate.numerator, rate.denominator
                bands = image.getbands()
                pillow_alpha = any(band.upper() == "A" for band in bands) or (
                    "transparency" in image.info
                )
                pillow_bit_depth = self._pillow_bit_depth(image)
        except Exception as e:
            pillow_mode = None
            pillow_alpha = False
            pillow_bit_depth = None
            is_animated = False
            frame_rate = None
            logger.debug(f"图片头部读取异常 {file_path.name}: {e}")

        try:
            img_array = np.fromfile(str(file_path), dtype=np.uint8)
            decoded = cv2.imdecode(img_array, cv2.IMREAD_UNCHANGED)
            if decoded is None:
                # 少数动画/调色板格式可能没有 OpenCV 解码器；仅在此处回退，
                # 避免正常路径重复解码整张图。
                try:
                    with Image.open(file_path) as image:
                        image.seek(0)
                        if image.mode == "P":
                            mode = "RGBA" if pillow_alpha else "RGB"
                            decoded = np.asarray(image.convert(mode))
                        else:
                            decoded = np.asarray(image)
                except Exception:
                    return ImageInfo()

            bit_depth = pillow_bit_depth or self._array_bit_depth(decoded)
            channels = decoded.shape[2] if decoded.ndim == 3 else 1
            has_alpha = channels in (2, 4) if pillow_mode is None else pillow_alpha

            is_grayscale = self._array_is_grayscale(decoded)
            if bit_depth is not None and bit_depth > decoded.dtype.itemsize * 8:
                # Pillow 的 RGB 回退可能已降位深，不能据此断言原图严格灰度。
                is_grayscale = False
            # 动图的首帧不能代表整段；消费者应继续按动图路径处理。
            if is_animated:
                is_grayscale = False

            return ImageInfo(
                is_animated=is_animated,
                is_grayscale=is_grayscale,
                bit_depth=bit_depth,
                has_alpha=has_alpha,
                frame_rate=frame_rate,
            )
        except Exception as e:
            logger.debug(f"图片分析异常 {file_path.name}: {e}")
            return ImageInfo()

    def has_ad_qrcode(self, file_path: Path) -> bool:
        """检测广告二维码；神经网络漏检时仍保留无模型解码能力。"""
        try:
            img_array = np.fromfile(str(file_path), dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
            if img is None:
                logger.warning("无法解码二维码扫描图片：%s", file_path)
                return False

            for detector, engine_type in self._iter_qr_detectors():
                for url in self._decode_qr(detector, img, engine_type):
                    if url and not self._is_whitelisted(url):
                        logger.debug("发现二维码广告：%s... 在 %s", url[:30], file_path)
                        return True
                # 仅命中白名单也必须继续，另一引擎可能检出同页的广告码。
            return False
        except (OSError, cv2.error, ValueError, RuntimeError) as e:
            logger.warning("二维码检测出错 %s：%s", file_path, e)
            return False

    @staticmethod
    def _extract_host(url: str) -> str:
        """
        从二维码内容里取出 host。
        """
        text = url.strip()
        if not text:
            return ""

        if "://" not in text:
            text = "http://" + text

        try:
            return urlsplit(text).hostname or ""
        except ValueError:
            # 端口非法等情况下 hostname 会抛异常
            return ""

    def _is_whitelisted(self, url: str) -> bool:
        """
        按 host 做**域名边界**匹配二维码内容是否命中白名单域名。
        """
        host = self._extract_host(url)
        if not host:
            return False

        for domain in self.config.qr_whitelist:
            d = domain.strip().lower().lstrip(".")
            if not d:
                continue
            if host == d or host.endswith("." + d):
                return True
        return False

    @staticmethod
    def _pillow_bit_depth(image: Image.Image) -> int | None:
        """从 Pillow 头部提取明确的位深，避免把 RGB 误判成 8 位。"""
        try:
            if image.format == "PNG":
                stream = getattr(image, "fp", None)
                if stream is not None:
                    position = stream.tell()
                    try:
                        stream.seek(24)  # PNG IHDR 的 bit depth 字节。
                        depth = stream.read(1)
                    finally:
                        stream.seek(position)
                    if depth and depth[0] in {1, 2, 4, 8, 16}:
                        return depth[0]
            bits = image.info.get("bits")
            if isinstance(bits, int) and bits > 0:
                return bits

            # TIFF 的 RGB Pillow mode 可能仍显示为 RGB，必须优先看标签。
            tag_v2 = getattr(image, "tag_v2", None)
            if tag_v2 is not None:
                samples = tag_v2.get(258)  # TIFF BitsPerSample
                if isinstance(samples, int):
                    samples = (samples,)
                if samples:
                    values = {int(value) for value in samples}
                    if len(values) == 1:
                        value = values.pop()
                        if value > 0:
                            return value

            if image.mode in {"I;16", "I;16L", "I;16B", "I;16N"}:
                return 16
            if image.mode == "I":
                return 32
            if image.mode == "F":
                return 32
            if image.mode == "1":
                return 1
        except Exception:
            pass
        return None

    @staticmethod
    def _array_bit_depth(image: np.ndarray) -> int | None:
        """返回解码数组的存储位深；未知 dtype 不臆测为 8 位。"""
        if image.dtype.kind in "uibf":
            return image.dtype.itemsize * 8
        return None

    @staticmethod
    def _array_is_grayscale(image: np.ndarray) -> bool:
        """逐像素比较颜色通道，严格区分近似灰度和彩色。"""
        if image.ndim == 2:
            return True
        if image.ndim != 3 or image.shape[2] < 1:
            return False
        if image.shape[2] <= 2:
            return True

        # OpenCV 的彩色顺序是 BGR(A)，透明通道不影响灰度判断。
        return bool(
            np.array_equal(image[:, :, 0], image[:, :, 1])
            and np.array_equal(image[:, :, 1], image[:, :, 2])
        )

    @staticmethod
    def _qr_model_paths() -> tuple[Path, Path]:
        """使用源码资源或 PyInstaller 解包资源，不在运行时下载模型。"""
        if getattr(sys, "frozen", False):
            base_path = Path(sys._MEIPASS) / "koma"  # type: ignore[attr-defined]
        else:
            base_path = Path(__file__).resolve().parents[1]
        model_dir = base_path / "resources" / "onnx" / "wechat_qr"
        return model_dir / "detect_2026april.onnx", model_dir / "sr_2026april.onnx"

    @staticmethod
    def _qr_native_path(path: Path) -> str | bytes:
        """OpenCV 的 Windows 文件接口使用原生 ANSI 代码页。"""
        value = str(path)
        return value.encode("mbcs") if sys.platform == "win32" else value

    @staticmethod
    def _create_qr_detector(detector_path: Path, sr_path: Path):
        try:
            detector_argument = ImageProcessor._qr_native_path(detector_path)
            sr_argument = ImageProcessor._qr_native_path(sr_path)
        except UnicodeEncodeError:
            root = Path(tempfile.gettempdir())
            try:
                ImageProcessor._qr_native_path(root)
            except UnicodeEncodeError:
                root = Path(os.environ["SYSTEMROOT"]) / "Temp"
            ImageProcessor._qr_native_path(root)
            # 仅清理本次独占的副本；构造器已将两份网络完整读入内存。
            with tempfile.TemporaryDirectory(prefix="koma-qr-", dir=root) as directory:
                detector_copy = Path(directory) / "detect.onnx"
                sr_copy = Path(directory) / "sr.onnx"
                shutil.copyfile(detector_path, detector_copy)
                shutil.copyfile(sr_path, sr_copy)
                return ImageProcessor._create_qr_detector(detector_copy, sr_copy)
        return cv2.wechat_qrcode_WeChatQRCode(
            detector_model_path=detector_argument,
            super_resolution_model_path=sr_argument,
        )

    def _get_qr_detector(self):
        """惰性加载检测与超分 ONNX；WECHAT 状态仅代表已加载两份 NN。"""
        if self._qr_detector is not None:
            return self._qr_detector

        detector_path, sr_path = self._qr_model_paths()
        missing = [str(path) for path in (detector_path, sr_path) if not path.is_file()]
        if missing:
            logger.warning(
                "二维码 NN 模型缺失，使用无模型解码回退：%s", ", ".join(missing)
            )
        else:
            try:
                self._qr_detector = self._create_qr_detector(detector_path, sr_path)
                self._qr_engine_type = "WECHAT"
                logger.debug("微信二维码检测与超分 ONNX 已加载")
                return self._qr_detector
            except (
                cv2.error,
                OSError,
                RuntimeError,
                SystemError,
                AttributeError,
                UnicodeError,
            ) as e:
                logger.warning("二维码 NN 模型加载失败，使用无模型解码回退：%s", e)

        self._qr_detector = self._get_qr_decode_detector()
        if self._qr_detector is not None:
            self._qr_engine_type = "WECHAT_DECODE"
        else:
            self._qr_detector = self._get_standard_qr_detector()
            self._qr_engine_type = "STANDARD"
        return self._qr_detector

    def _get_qr_decode_detector(self):
        """无参 WeChat 只提供解码回退，不代表启用了检测与超分 NN。"""
        if not self._qr_decode_attempted:
            try:
                self._qr_decode_detector = cv2.wechat_qrcode_WeChatQRCode()
            except (cv2.error, OSError, RuntimeError, SystemError, AttributeError) as e:
                logger.warning("微信无模型二维码解码器加载失败，使用标准检测器：%s", e)
            self._qr_decode_attempted = True
        return self._qr_decode_detector

    def _get_standard_qr_detector(self):
        if self._qr_standard_detector is None:
            self._qr_standard_detector = cv2.QRCodeDetector()
        return self._qr_standard_detector

    def _iter_qr_detectors(self):
        """按需回退，发现广告后不再创建或运行后续引擎。"""
        yield self._get_qr_detector(), self._qr_engine_type
        if self._qr_engine_type == "WECHAT":
            decoder = self._get_qr_decode_detector()
            if decoder is not None:
                yield decoder, "WECHAT_DECODE"
        if self._qr_engine_type != "STANDARD":
            yield self._get_standard_qr_detector(), "STANDARD"

    @staticmethod
    def _decode_qr(detector, image: np.ndarray, engine_type: str):
        if engine_type == "STANDARD":
            try:
                _, urls, *_ = detector.detectAndDecodeMulti(image)
                yield from urls
            except (cv2.error, ValueError, RuntimeError) as e:
                logger.warning("标准二维码多码解码异常，继续尝试单码：%s", e)
        try:
            urls, *_ = detector.detectAndDecode(image)
            if engine_type == "STANDARD":
                if urls:
                    yield urls
            else:
                yield from urls
        except (cv2.error, ValueError, RuntimeError) as e:
            logger.warning("二维码解码异常（%s），继续尝试回退引擎：%s", engine_type, e)
