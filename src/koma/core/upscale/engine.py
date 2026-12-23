"""JaNai GPU 调用固定 CLI；CPU ORT 与 NCNN 保留独立的安全页面入口。"""

import contextlib
import ctypes
import os
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from koma.config import is_upscale_device
from koma.core.file_safety import move_no_replace
from koma.core.image_processor import ImageProcessor
from koma.core.results import Status
from koma.core.task import TaskCancelled, TaskControl
from koma.core.upscale.catalog import Model, Weight, catalog
from koma.core.upscale.cli import (
    CLI_BATCH_SIZE,
    CliBackend,
    CliResult,
    copy_png_metadata,
    native_path,
    running_cli,
)
from koma.core.upscale.devices import gpu_devices, selected_device
from koma.core.upscale.models import _ensure_plain_path
from koma.core.upscale.png import compatible_icc_profile, open_result_png
from koma.core.upscale.source import SourceStamp, stamp


def _default_vulkan_index() -> int | None:
    """只枚举硬件，不启动存在 CPU 崩溃风险的外部程序。"""
    indices = (
        device.vulkan_index
        for device in gpu_devices()
        if device.vulkan_index is not None
    )
    return min(indices, default=None)


@dataclass(frozen=True)
class PageInfo:
    input_size: tuple[int, int]
    grayscale: bool  # 页面判色：模型路由与灰度保存共用，允许零星彩点。
    reason: str = ""
    icc_profile: bytes | None = None
    dpi: tuple | None = None


@dataclass(frozen=True)
class DecodedPage:
    info: PageInfo
    pixels: np.ndarray | None
    alpha: np.ndarray | None = None


@dataclass(frozen=True)
class PageResult:
    model_id: str
    revision: str
    weight_id: str
    input_size: tuple[int, int]
    output_size: tuple[int, int]
    duration_ms: int
    result_path: Path | None
    status: Status
    error: str = ""


@dataclass(frozen=True)
class PageRequest:
    source: Path
    target_png: Path
    model_id: str
    scale: int
    network: str = ""
    info: PageInfo | None = None
    # 判型时的文件身份与路径所有权分开，只有独占副本可直接交给 CLI。
    source_stamp: SourceStamp | None = None
    denoise_level: int = -1
    owned_source: bool = False

    def batch_key(self) -> tuple[bool, str, int, str, str]:
        assert self.info is not None
        weight = catalog()[self.model_id].weight(
            self.scale, self.info.input_size[1], self.network, self.denoise_level
        )
        return self.info.grayscale, self.model_id, self.scale, self.network, weight.id


_CLI_INPUT_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".avif", ".jxl", ".bmp", ".tif", ".tiff"}
)


def group_page_requests(
    requests: Iterable[PageRequest],
) -> tuple[tuple[PageRequest, ...], ...]:
    """按页面类型与实际权重稳定分组，只持有路径及元信息。"""
    groups: dict[tuple, list[PageRequest]] = {}
    for request in requests:
        info = request.info
        if info is None:
            info = decode_page(request.source).info
            request = replace(request, info=info)
        groups.setdefault(request.batch_key(), []).append(request)
    return tuple(tuple(group) for group in groups.values())


def _is_monochrome_page(pixels: np.ndarray, alpha: np.ndarray | None = None) -> bool:
    """判断黑白页并允许零星彩点，供模型选择与灰度保存共用。"""
    red, green, blue = np.moveaxis(pixels, -1, 0)
    spread = np.maximum(np.maximum(red, green), blue)
    spread -= np.minimum(np.minimum(red, green), blue)
    visible_count = spread.size
    if alpha is not None:
        hidden = alpha == 0
        visible_count -= np.count_nonzero(hidden)
        spread[hidden] = 0
    if spread.max(initial=0) <= 2:
        return True
    # 可见像素的整页均方根通道差不超过 2/255，不因单个色点否决整页。
    return bool(
        np.einsum("ij,ij->", spread, spread, dtype=np.float64) <= visible_count * 4
    )


def decode_page(source: Path, *, known_grayscale: bool | None = None) -> DecodedPage:
    """解码静态 8-bit 页；已验证快照可复用首次判灰结果。"""
    size = (0, 0)
    try:
        with Path(source).open("rb") as stream:
            header = stream.read(26)
        with Image.open(source) as image:
            size = image.size
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("动图或多帧图片")
            bits = getattr(image, "tag_v2", {}).get(258, (8,))
            if isinstance(bits, int):
                bits = (bits,)
            if (
                image.mode in {"I", "F", "I;16", "I;16B", "I;16L"}
                or any(bit > 8 for bit in bits)
                or (
                    header.startswith(b"\x89PNG\r\n\x1a\n")
                    and len(header) >= 25
                    and header[24] > 8
                )
            ):
                raise ValueError("高位深图片")
            if image.mode not in {"1", "L", "LA", "P", "RGB", "RGBA"}:
                raise ValueError(f"无法可靠解释的色彩模式 {image.mode}")
            image.load()
            icc = image.info.get("icc_profile")
            dpi = image.info.get("dpi")
            if not isinstance(icc, bytes):
                icc = None
            if not (
                isinstance(dpi, tuple)
                and len(dpi) == 2
                and all(
                    isinstance(value, (int, float)) and 0 < value < 1e6 for value in dpi
                )
            ):
                dpi = None
            normalized = ImageOps.exif_transpose(image)
            size = normalized.size
            if "A" not in normalized.getbands() and "transparency" in normalized.info:
                normalized = normalized.convert("RGBA")
            alpha = None
            if "A" in normalized.getbands():
                with normalized.getchannel("A") as channel:
                    if channel.getextrema()[0] != 255:
                        alpha = np.asarray(channel)
            pixels = np.asarray(normalized.convert("RGB"))
            grayscale = (
                normalized.mode in {"1", "L", "LA"}
                or ImageProcessor._array_is_grayscale(pixels)
                or _is_monochrome_page(pixels, alpha)
                if known_grayscale is None
                else known_grayscale
            )
            return DecodedPage(
                PageInfo(
                    size,
                    grayscale=grayscale,
                    icc_profile=icc,
                    dpi=dpi,
                ),
                pixels,
                alpha,
            )
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        return DecodedPage(
            PageInfo(
                size,
                grayscale=False,
                reason=f"未高清化：{error}",
            ),
            None,
        )


@dataclass(frozen=True)
class BackendOutput:
    image: np.ndarray
    model_id: str
    revision: str
    weight_id: str
    provider: str


@dataclass(frozen=True)
class _SessionInfo:
    session: Any
    input_name: str
    output_name: str
    dtype: np.dtype
    provider: str
    tile_shape: tuple[int | None, int | None] = (None, None)


class CpuOnnxBackend:
    """只运行 CPUExecutionProvider；最多缓存两个已验证权重，不保留 GPU 分支。"""

    def __init__(
        self,
        model_root: Path,
        *,
        session_factory: Callable | None = None,
        available_providers: tuple[str, ...] | None = None,
        platform_check: Callable[[Model], bool] | None = None,
    ) -> None:
        self.model_root = Path(model_root).absolute()
        self.session_factory = session_factory
        self.available_providers = available_providers
        self.platform_check = platform_check or (
            lambda model: model.supports_platform()
        )
        self._sessions: OrderedDict[tuple, _SessionInfo] = OrderedDict()
        self._lock = threading.RLock()

    def upscale(
        self,
        image: np.ndarray,
        model: Model,
        weight: Weight,
        *,
        scale: int,
        device: str,
        control: TaskControl,
    ) -> BackendOutput:
        """按固定 tile/halo 推理一张 RGB 页，并编码为 8-bit RGB。"""
        if model.runtime != "onnx":
            raise ValueError(f"{model.display_name} 不是 ONNX 模型")
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("ONNX 输入必须是 HWC 8-bit RGB 图片")
        height, width, _ = image.shape
        if height < 1 or width < 1:
            raise ValueError("ONNX 输入尺寸不能为空")
        if weight.scale != scale:
            raise ValueError("指定权重倍率与任务倍率不一致")
        if not self.platform_check(model):
            raise RuntimeError(f"{model.display_name} 不支持当前运行平台")

        session_info = self._session(model, weight, device)
        result = self._infer_tiled(image, model, weight, scale, session_info, control)
        np.clip(result, 0.0, 1.0, out=result)
        result *= 255.0
        np.rint(result, out=result)
        pixels = result.astype(np.uint8)
        return BackendOutput(
            pixels, model.id, model.revision, weight.id, session_info.provider
        )

    def _session(self, model: Model, weight: Weight, device: str) -> _SessionInfo:
        if not self.platform_check(model):
            raise RuntimeError(f"{model.display_name} 不支持当前运行平台")
        if device not in {"auto", "cpu"}:
            raise ValueError("ORT 数组入口仅供 CPU；GPU 页面必须使用 MangaJaNaiCLI")
        model_path = self._weight_path(model, weight)
        _ensure_plain_path(model_path)
        if not model_path.is_file() or model_path.stat().st_size == 0:
            raise FileNotFoundError(f"高清化权重缺失或为空：{model_path}")
        signature = model_path.stat()
        key = (
            model.id,
            model_path,
            signature.st_size,
            signature.st_mtime_ns,
            signature.st_ctime_ns,
            signature.st_ino,
            device,
        )
        with self._lock:
            if session := self._sessions.get(key):
                self._sessions.move_to_end(key)
                return session

            ort = self._onnxruntime()
            available = (
                self.available_providers
                if self.available_providers is not None
                else tuple(ort.get_available_providers())
            )
            factory = self.session_factory or partial(
                ort.InferenceSession, enable_fallback=False
            )
            options = ort.SessionOptions()
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

            if "CPUExecutionProvider" not in available:
                raise RuntimeError("当前环境没有可用的 CPU ONNX 执行后端")
            info = self._make_cpu_session(
                factory, model_path, options, weight, model.display_name
            )

            self._sessions[key] = info
            if len(self._sessions) > 2:
                self._sessions.popitem(last=False)
            return info

    def _make_cpu_session(
        self,
        factory: Callable,
        model_path: Path,
        options: object,
        weight: Weight,
        display_name: str,
    ) -> _SessionInfo:
        try:
            session = factory(
                str(model_path), options, providers=["CPUExecutionProvider"]
            )
            info = self._session_info(session, weight, "CPUExecutionProvider")
            session.disable_fallback()
            self._smoke_test(info, weight, scale=weight.scale)
            return info
        except Exception as error:
            raise RuntimeError(
                f"当前 JaNai 权重不支持此 CPU 运行环境，请使用兼容 GPU "
                f"或选择支持 CPU 的模型：{display_name}：{error}"
            ) from error

    @staticmethod
    def _session_info(session: Any, weight: Weight, provider: str) -> _SessionInfo:
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError("ONNX 权重必须具有一个输入和一个输出")
        input_info, output_info = inputs[0], outputs[0]
        input_shape = input_info.shape
        output_shape = output_info.shape
        if (
            len(input_shape) != 4
            or (isinstance(input_shape[0], int) and input_shape[0] != 1)
            or (isinstance(input_shape[1], int) and input_shape[1] != 3)
            or len(output_shape) != 4
            or (isinstance(output_shape[0], int) and output_shape[0] != 1)
            or (isinstance(output_shape[1], int) and output_shape[1] != 3)
        ):
            raise RuntimeError("ONNX 权重不是 NCHW、单批次、RGB 输入输出")
        dtype = {
            "tensor(float16)": np.dtype(np.float16),
            "tensor(float)": np.dtype(np.float32),
        }.get(input_info.type)
        if dtype is None:
            raise RuntimeError(f"ONNX 输入精度不受支持：{input_info.type}")
        if provider not in session.get_providers():
            raise RuntimeError(f"ONNX Runtime 未连接指定的 {provider}")
        height, width = (
            value if isinstance(value, int) and value > 0 else None
            for value in input_shape[2:]
        )
        return _SessionInfo(
            session, input_info.name, output_info.name, dtype, provider, (height, width)
        )

    @staticmethod
    def _smoke_test(info: _SessionInfo, weight: Weight, *, scale: int) -> None:
        size = max(16, weight.min_input)
        size = ((size + weight.input_multiple - 1) // weight.input_multiple) * (
            weight.input_multiple
        )
        height, width = (value or size for value in info.tile_shape)
        sample = np.zeros((1, 3, height, width), dtype=info.dtype)
        output = info.session.run([info.output_name], {info.input_name: sample})[0]
        if (
            output.shape != (1, 3, height * scale, width * scale)
            or not np.isfinite(output).all()
        ):
            raise RuntimeError("ONNX 小图自检没有产生有效的固定倍率输出")

    def _infer_tiled(
        self,
        image: np.ndarray,
        model: Model,
        weight: Weight,
        scale: int,
        info: _SessionInfo,
        control: TaskControl,
    ) -> np.ndarray:
        height, width, _ = image.shape
        output_height, output_width = height * scale, width * scale
        accumulation = np.zeros((output_height, output_width, 3), dtype=np.float32)
        weights = np.zeros((output_height, output_width, 1), dtype=np.float32)
        core, halo = model.tile, model.halo
        overlap = core // 8
        stride = core - overlap
        # 保留推理上下文，仅缩小相邻输出的混合区。最后一块覆盖边缘即停止。
        y_starts = tuple(range(0, max(1, height - overlap), stride))
        x_starts = tuple(range(0, max(1, width - overlap), stride))

        for y_index, y0 in enumerate(y_starts):
            y1 = min(y0 + core, height)
            for x_index, x0 in enumerate(x_starts):
                control.checkpoint()
                x1 = min(x0 + core, width)
                tile = self._tile(
                    image, x0, y0, x1, y1, halo, weight, fixed_shape=info.tile_shape
                )
                tensor = np.asarray(
                    tile.transpose(2, 0, 1)[None], dtype=info.dtype, order="C"
                )
                tensor /= info.dtype.type(255)
                with self._lock:
                    output = info.session.run(
                        [info.output_name], {info.input_name: tensor}
                    )[0]
                expected = (1, 3, tile.shape[0] * scale, tile.shape[1] * scale)
                if output.shape != expected or not np.isfinite(output).all():
                    raise RuntimeError("ONNX tile 输出尺寸或数值不符合固定倍率")

                top = left = halo * scale
                tile_rgb = output[
                    0, :, top : top + (y1 - y0) * scale, left : left + (x1 - x0) * scale
                ]
                tile_rgb = np.asarray(tile_rgb.transpose(1, 2, 0), dtype=np.float32)
                y_weights = self._axis_weights(
                    y1 - y0,
                    scale,
                    left_overlap=self._overlap(y_starts, y_index, y0, y1, core),
                    right_overlap=self._right_overlap(y_starts, y_index, y0, y1),
                )
                x_weights = self._axis_weights(
                    x1 - x0,
                    scale,
                    left_overlap=self._overlap(x_starts, x_index, x0, x1, core),
                    right_overlap=self._right_overlap(x_starts, x_index, x0, x1),
                )
                blend = y_weights[:, None] * x_weights[None, :]
                tile_rgb *= blend[..., None]
                out_y0, out_y1 = y0 * scale, y1 * scale
                out_x0, out_x1 = x0 * scale, x1 * scale
                accumulation[out_y0:out_y1, out_x0:out_x1] += tile_rgb
                weights[out_y0:out_y1, out_x0:out_x1] += blend[..., None]
        if np.any(weights <= 0):
            raise RuntimeError("ONNX tile 融合没有覆盖完整画布")
        accumulation /= weights
        return accumulation

    @staticmethod
    def _tile(
        image: np.ndarray,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        halo: int,
        weight: Weight,
        *,
        fixed_shape: tuple[int | None, int | None] = (None, None),
    ) -> np.ndarray:
        height, width, _ = image.shape
        source_x0, source_y0 = max(0, x0 - halo), max(0, y0 - halo)
        source_x1, source_y1 = min(width, x1 + halo), min(height, y1 + halo)
        tile = image[source_y0:source_y1, source_x0:source_x1]
        pad_left, pad_top = max(0, halo - x0), max(0, halo - y0)
        pad_right = max(0, x1 + halo - width)
        pad_bottom = max(0, y1 + halo - height)
        input_height = pad_top + tile.shape[0] + pad_bottom
        input_width = pad_left + tile.shape[1] + pad_right
        target_height = max(
            weight.min_input,
            ((input_height + weight.input_multiple - 1) // weight.input_multiple)
            * weight.input_multiple,
        )
        target_width = max(
            weight.min_input,
            ((input_width + weight.input_multiple - 1) // weight.input_multiple)
            * weight.input_multiple,
        )
        fixed_height, fixed_width = fixed_shape
        if (fixed_height is not None and target_height > fixed_height) or (
            fixed_width is not None and target_width > fixed_width
        ):
            raise RuntimeError("ONNX 固定输入尺寸小于所需的页面块及上下文")
        # 右/下边缘沿用同一输入画布；只裁回有效核心，不改变页面尺寸或倍率。
        target_height = fixed_height or target_height
        target_width = fixed_width or target_width
        pad_bottom += target_height - input_height
        pad_right += target_width - input_width
        mode = "reflect" if tile.shape[0] > 1 and tile.shape[1] > 1 else "edge"
        return np.pad(
            tile,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode=mode,
        )

    @staticmethod
    def _overlap(
        starts: tuple[int, ...], index: int, start: int, end: int, core: int
    ) -> int:
        if index == 0:
            return 0
        previous_end = min(starts[index - 1] + core, end)
        return max(0, previous_end - start)

    @staticmethod
    def _right_overlap(
        starts: tuple[int, ...], index: int, start: int, end: int
    ) -> int:
        if index + 1 == len(starts):
            return 0
        next_start = starts[index + 1]
        return max(0, end - max(start, next_start))

    @staticmethod
    def _axis_weights(
        length: int, scale: int, *, left_overlap: int, right_overlap: int
    ) -> np.ndarray:
        weights = np.ones(length * scale, dtype=np.float32)
        if left_overlap:
            count = left_overlap * scale
            weights[:count] = np.linspace(
                0.0, 1.0, count, endpoint=False, dtype=np.float32
            )
            if count:
                weights[:count] += 1.0 / count
        if right_overlap:
            count = right_overlap * scale
            ramp = np.linspace(0.0, 1.0, count, endpoint=False, dtype=np.float32)
            weights[-count:] = 1.0 - ramp
        return weights

    def _weight_path(self, model: Model, weight: Weight) -> Path:
        storage_id = model.package_id or model.id
        flat_path = self.model_root / storage_id / weight.path
        package_root = self.model_root / storage_id / model.archive_prefix
        return (
            package_root / weight.path
            if model.archive_prefix and package_root.is_dir()
            else flat_path
        )

    @staticmethod
    def _onnxruntime():
        try:
            import onnxruntime
        except ImportError as error:
            raise RuntimeError("ONNX Runtime 当前未安装") from error
        return onnxruntime


class NcnnBackend:
    """单页兼容入口及独占目录批处理，不交付漫画来源的写入路径。"""

    def __init__(
        self,
        model_root: Path,
        *,
        platform_check: Callable[[Model], bool] | None = None,
        vulkan_device_index: Callable[[], int | None] = _default_vulkan_index,
        popen: Callable = subprocess.Popen,
    ) -> None:
        self.model_root = Path(model_root).absolute()
        self.popen = popen
        self.vulkan_device_index = vulkan_device_index
        self.platform_check = platform_check or (
            lambda model: model.supports_platform()
        )

    def _package_root(self, model: Model) -> Path:
        model_root = self.model_root / (model.package_id or model.id)
        package_root = model_root / model.archive_prefix
        return (
            package_root
            if model.archive_prefix and package_root.is_dir()
            else model_root
        )

    def _command(
        self,
        source_png: Path,
        target_png: Path,
        model: Model,
        scale: int,
        device: str,
        denoise_level: int,
    ) -> tuple[list[str], Path, int]:
        if model.runtime != "ncnn":
            raise ValueError(f"{model.display_name} 不是 NCNN 模型")
        weight = model.weight(scale, 1, denoise_level=denoise_level)
        gpu_index = self._device(model, device)
        if not self.platform_check(model):
            raise RuntimeError(f"{model.display_name} 不支持当前运行平台")
        package_root = self._package_root(model)
        executable = package_root / model.executable
        model_directory = package_root / model.model_directory
        _ensure_plain_path(executable)
        _ensure_plain_path(model_directory, directory=True)
        if (
            not executable.is_file()
            or executable.stat().st_size == 0
            or not model_directory.is_dir()
        ):
            raise FileNotFoundError(f"{model.display_name} NCNN 运行资源缺失")
        command = [
            native_path(executable),
            "-i",
            native_path(source_png),
            "-o",
            native_path(target_png),
            "-m",
            model.model_directory,
            "-s",
            str(scale),
            "-n",
            str(weight.denoise_level),
            "-t",
            "0",
            "-f",
            "png",
            "-j",
            "1:1:1",
            "-g",
            str(gpu_index),
        ]
        return command, package_root, gpu_index

    def process(
        self,
        source_png: Path,
        target_png: Path,
        model: Model,
        *,
        scale: int,
        device: str,
        control: TaskControl,
        denoise_level: int = -1,
    ) -> str:
        command, package_root, gpu_index = self._command(
            source_png, target_png, model, scale, device, denoise_level
        )
        control.checkpoint()
        while True:
            detail = ""
            try:
                with running_cli(
                    command, cwd=package_root, control=control, popen=self.popen
                ) as process:
                    assert process.stdout is not None
                    # 按固定大小读取，诊断只保留尾部；无换行或无输出也可取消。
                    while chunk := process.stdout.read(4096):
                        control.checkpoint()
                        detail = (detail + chunk)[-1200:]
                    returncode = process.wait()
                    control.checkpoint()
            except OSError as error:
                raise RuntimeError(f"无法启动固定 NCNN 运行组件：{error}") from error
            detail = detail.strip()
            # 显式 GPU 编号阻止上游在无兼容设备时自行进入不安全的 CPU 分支。
            rejected_gpu = returncode != 0 and detail.endswith("invalid gpu device")
            if device == "auto" and gpu_index >= 0 and rejected_gpu:
                gpu_index = self._device(model, "cpu")
                command[command.index("-g") + 1] = str(gpu_index)
                continue
            break
        if returncode != 0:
            raise RuntimeError(
                f"{model.display_name} NCNN 退出码 {returncode}：{detail}"
            )
        if not Path(target_png).is_file() or Path(target_png).stat().st_size == 0:
            raise RuntimeError(f"{model.display_name} NCNN 没有写出结果 PNG")
        return "NCNN Vulkan" if gpu_index >= 0 else "NCNN CPU"

    @staticmethod
    def _directory_path(path: Path) -> Path | None:
        """NCNN 拼接成员时使用斜杠，不能传入禁用斜杠转换的长路径前缀。"""
        value = native_path(path)
        if not value.startswith("\\\\?\\"):
            return Path(value)
        buffer = ctypes.create_unicode_buffer(32768)
        length = ctypes.windll.kernel32.GetShortPathNameW(value, buffer, len(buffer))
        if not 0 < length < len(buffer):
            return None
        value = buffer.value
        value = (
            "\\\\" + value[8:]
            if value.startswith("\\\\?\\UNC\\")
            else value.removeprefix("\\\\?\\")
        )
        return Path(value) if len(value) < 240 else None

    def run_directory(
        self,
        inputs: tuple[Path, ...],
        model: Model,
        *,
        directory: Path,
        scale: int,
        device: str,
        control: TaskControl,
        denoise_level: int = -1,
    ) -> Iterator[CliResult]:
        """逐页释放结果；取消或停止消费时终止当前子进程，不再处理剩余页。"""
        with tempfile.TemporaryDirectory(
            prefix="koma-ncnn-output-", dir=directory
        ) as folder:
            output = Path(folder)
            incoming = self._directory_path(inputs[0].parent)
            outgoing = self._directory_path(output)
            if incoming is None or outgoing is None:
                # 卷未启用短文件名时逐页调用；临时结果仍在原工作区，不另复制来源。
                for index, source in enumerate(inputs):
                    control.checkpoint()
                    started = time.monotonic()
                    target = output / source.name
                    self.process(
                        source,
                        target,
                        model,
                        scale=scale,
                        device=device,
                        control=control,
                        denoise_level=denoise_level,
                    )
                    yield CliResult(
                        index, target, round((time.monotonic() - started) * 1000)
                    )
                return
            command, package_root, gpu_index = self._command(
                incoming, outgoing, model, scale, device, denoise_level
            )
            command.append("-v")
            expected = {
                os.path.normcase(native_path(outgoing / path.name)): index
                for index, path in enumerate(inputs)
            }
            while True:
                control.checkpoint()
                with running_cli(
                    command, cwd=package_root, control=control, popen=self.popen
                ) as process:
                    pending: dict[int, CliResult] = {}
                    completed: set[int] = set()
                    cursor = 0
                    tail: deque[str] = deque(maxlen=20)
                    last_completed = time.monotonic()
                    assert process.stdout is not None
                    for raw in process.stdout:
                        control.checkpoint()
                        line = raw.strip()
                        tail.append(line)
                        if line.endswith(" done") and " -> " in line:
                            source_text, target_text = line[:-5].rsplit(" -> ", 1)
                            key = os.path.normcase(native_path(Path(target_text)))
                            index = expected.get(key)
                            if index is None or os.path.normcase(
                                native_path(Path(source_text))
                            ) != os.path.normcase(
                                native_path(incoming / inputs[index].name)
                            ):
                                raise RuntimeError(f"NCNN 写出了未请求的文件：{line}")
                            if index in completed:
                                raise RuntimeError(f"NCNN 重复完成页面：{line}")
                            now = time.monotonic()
                            completed.add(index)
                            pending[index] = CliResult(
                                index,
                                output / inputs[index].name,
                                round((now - last_completed) * 1000),
                            )
                            last_completed = now
                        while cursor in pending:
                            control.checkpoint()
                            yield pending.pop(cursor)
                            cursor += 1
                    returncode = process.wait()
                    control.checkpoint()
                detail = "；".join(tail)[-1200:]
                rejected_gpu = returncode != 0 and detail.endswith("invalid gpu device")
                if (
                    device == "auto"
                    and gpu_index >= 0
                    and rejected_gpu
                    and not completed
                ):
                    gpu_index = self._device(model, "cpu")
                    command[command.index("-g") + 1] = str(gpu_index)
                    continue
                if returncode:
                    raise RuntimeError(
                        f"{model.display_name} NCNN 退出码 {returncode}：{detail}"
                    )
                if cursor != len(inputs):
                    raise RuntimeError(
                        f"{model.display_name} NCNN 没有完成请求的 PNG：{detail}"
                    )
                control.checkpoint()
                return

    def _device(self, model: Model, device: str) -> int:
        if not is_upscale_device(device):
            raise ValueError("运行设备必须是 auto、cpu 或有效 GPU 标识")
        if device.startswith("gpu:"):
            selected = selected_device(device)
            if selected.vulkan_index is None:
                raise RuntimeError(f"所选 GPU {selected.name} 没有可用的 Vulkan 后端")
            return selected.vulkan_index
        if device == "auto":
            index = self.vulkan_device_index()
            if index is not None:
                return index
        if not model.supports_cpu:
            raise RuntimeError(f"{model.display_name} 不支持 CPU")
        return -1


class UpscaleEngine:
    """预览与正式处理共用的页面入口；不改变来源与固定权重。"""

    def __init__(
        self,
        model_root: Path,
        *,
        session_factory: Callable | None = None,
        available_providers: tuple[str, ...] | None = None,
        platform_check: Callable[[Model], bool] | None = None,
        vulkan_device_index: Callable[[], int | None] = _default_vulkan_index,
        cli_backend: CliBackend | None = None,
        popen: Callable = subprocess.Popen,
    ) -> None:
        self.models_root = Path(model_root).absolute()
        self.onnx = CpuOnnxBackend(
            self.models_root,
            session_factory=session_factory,
            available_providers=available_providers,
            platform_check=platform_check,
        )
        self.ncnn = NcnnBackend(
            self.models_root,
            vulkan_device_index=vulkan_device_index,
            platform_check=platform_check,
            popen=popen,
        )
        self.cli = cli_backend or CliBackend(self.models_root.parent.parent)

    @staticmethod
    def _cli_device(device: str):
        if not is_upscale_device(device):
            raise ValueError("运行设备必须是 auto、cpu 或有效 GPU 标识")
        if device == "cpu":
            return None
        if device.startswith("gpu:"):
            selected = selected_device(device)
            if selected.dml_index is None:
                raise RuntimeError(f"所选 GPU {selected.name} 没有可用的 DirectML 后端")
            return selected
        return next(
            (item for item in gpu_devices() if item.dml_index is not None), None
        )

    def upscale_rgb(
        self,
        image: np.ndarray,
        *,
        model_id: str,
        scale: int,
        device: str,
        control: TaskControl,
        network: str = "",
    ) -> BackendOutput:
        """供 CPU 数组推理使用；GPU 页面统一走 process/process_batch。"""
        model = catalog().get(model_id)
        if model is None:
            raise ValueError(f"未知高清化模型：{model_id}")
        if model.runtime != "onnx":
            raise ValueError("NCNN 后端需要输入和输出 PNG 路径")
        weight = model.weight(scale, image.shape[0], network)
        return self.onnx.upscale(
            image, model, weight, scale=scale, device=device, control=control
        )

    def upscale_ncnn(
        self,
        source_png: Path,
        target_png: Path,
        *,
        model_id: str,
        scale: int,
        device: str,
        control: TaskControl,
        denoise_level: int = -1,
    ) -> str:
        model = catalog().get(model_id)
        if model is None:
            raise ValueError(f"未知高清化模型：{model_id}")
        return self.ncnn.process(
            source_png,
            target_png,
            model,
            scale=scale,
            denoise_level=denoise_level,
            device=device,
            control=control,
        )

    def prepare(
        self,
        model_id: str,
        *,
        scale: int,
        device: str,
        height: int = 1,
        network: str = "",
        denoise_level: int = -1,
    ) -> None:
        """在复制来源或推理前检查所用权重与实际执行后端。"""
        model = catalog()[model_id]
        weight = model.weight(scale, height, network, denoise_level)
        if model.runtime == "onnx":
            selected = self._cli_device(device)
            path = self.onnx._weight_path(model, weight)
            _ensure_plain_path(path)
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"高清化权重缺失或为空：{path}")
            if not self.onnx.platform_check(model):
                raise RuntimeError(f"{model.display_name} 不支持当前运行平台")
            if selected is not None:
                self.cli.prepare(selected)
            else:
                self.onnx._session(model, weight, "cpu")
            return
        if not self.ncnn.platform_check(model):
            raise RuntimeError(f"{model.display_name} 不支持当前运行平台")
        self.ncnn._device(model, device)
        package_root = self.ncnn._package_root(model)
        executable = package_root / model.executable
        model_directory = package_root / model.model_directory
        _ensure_plain_path(executable)
        _ensure_plain_path(model_directory, directory=True)
        if not executable.is_file() or not model_directory.is_dir():
            raise FileNotFoundError(f"{model.display_name} NCNN 运行资源缺失")

    def release(self, model_id: str | None = None) -> None:
        """串行任务终态后释放会话与 CLI 设备缓存。"""
        with self.onnx._lock:
            for key in tuple(self.onnx._sessions):
                if model_id is None or key[0] == model_id:
                    del self.onnx._sessions[key]
        release_cli = getattr(self.cli, "release", None)
        if callable(release_cli):
            release_cli()

    def process_batch(
        self,
        requests: tuple[PageRequest, ...],
        *,
        device: str,
        control: TaskControl,
    ) -> Iterator[PageResult]:
        """按传入顺序返回结果，同权重的 CLI 请求按批次上限拆分。"""
        if not requests:
            return
        requests = tuple(
            request
            if request.info is not None
            else replace(request, info=decode_page(request.source).info)
            for request in requests
        )
        selected = (
            self._cli_device(device)
            if any(
                catalog()[request.model_id].runtime == "onnx" for request in requests
            )
            else None
        )
        index = 0
        while index < len(requests):
            control.checkpoint()
            request = requests[index]
            model = catalog()[request.model_id]
            if model.runtime == "onnx" and selected is None:
                before = stamp(request.source)
                if request.source_stamp is not None and before != request.source_stamp:
                    raise RuntimeError(f"输入快照发生变化：{request.source}")
                decoded = decode_page(
                    request.source,
                    known_grayscale=(
                        request.info.grayscale
                        if request.source_stamp is not None and request.info is not None
                        else None
                    ),
                )
                if request.info is not None and decoded.info != request.info:
                    raise RuntimeError(f"页面在两遍读取间发生变化：{request.source}")
                result = self.process(
                    request.source,
                    request.target_png,
                    model_id=request.model_id,
                    scale=request.scale,
                    device="cpu",
                    control=control,
                    network=request.network,
                    decoded=decoded,
                )
                if stamp(request.source) != before:
                    if result.status == Status.SUCCEEDED:
                        request.target_png.unlink(missing_ok=True)
                    raise RuntimeError(f"推理期间来源发生变化：{request.source}")
                yield result
                del decoded
                index += 1
                continue
            info = request.info or decode_page(request.source).info
            weight = model.weight(
                request.scale,
                info.input_size[1],
                request.network,
                request.denoise_level,
            )
            end = index + 1
            limit = min(len(requests), index + CLI_BATCH_SIZE)
            while end < limit:
                other = requests[end]
                if (other.model_id, other.scale, other.network) != (
                    request.model_id,
                    request.scale,
                    request.network,
                ):
                    break
                other_info = other.info or decode_page(other.source).info
                if (
                    model.weight(
                        other.scale,
                        other_info.input_size[1],
                        other.network,
                        other.denoise_level,
                    )
                    != weight
                ):
                    break
                end += 1
            yield from self._process_cli(
                requests[index:end], model, weight, selected, control, device=device
            )
            control.checkpoint()
            index = end

    @staticmethod
    def _can_use_cli_snapshot(request: PageRequest, model: Model) -> bool:
        info = request.info
        suffix = request.source.suffix.lower()
        if (
            info is None
            or info.reason
            or suffix not in _CLI_INPUT_SUFFIXES
            or (model.runtime == "ncnn" and suffix != ".png")
        ):
            return False
        try:
            with Image.open(request.source) as image:
                if model.runtime == "ncnn" and (
                    image.format != "PNG" or image.mode != "RGB"
                ):
                    return False
                return (
                    getattr(image, "n_frames", 1) == 1
                    and image.mode in {"1", "L", "P", "RGB"}
                    and "A" not in image.getbands()
                    and "transparency" not in image.info
                    and image.getexif().get(274, 1) == 1
                    and image.size == info.input_size
                )
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            return False

    @staticmethod
    def _stage_input(
        source: Path, target: Path, expected: SourceStamp, control: TaskControl
    ) -> None:
        """只在本批次的只读输入目录建链接，绝不用于结果或恢复副本。"""
        # Windows 清理只读硬链接可能会一并去掉原文件的只读属性。
        if os.name != "nt" or os.access(source, os.W_OK):
            try:
                os.link(source, target, follow_symlinks=False)
            except FileExistsError:
                raise
            except (OSError, NotImplementedError):
                pass  # 跨卷、文件系统不支持或没有建链权限。
            else:
                if stamp(target) != expected:
                    raise RuntimeError(f"准备硬链接时来源发生变化：{source}")
                return
        with source.open("rb") as incoming, target.open("xb") as outgoing:
            while chunk := incoming.read(1024 * 1024):
                control.checkpoint()
                outgoing.write(chunk)

    def _process_cli(
        self, requests, model, weight, selected, control, *, device="auto"
    ) -> Iterator[PageResult]:
        path = self.onnx._weight_path(model, weight)
        if model.runtime == "onnx":
            _ensure_plain_path(path)
            if not self.onnx.platform_check(model):
                raise RuntimeError(f"{model.display_name} 不支持当前运行平台")
        for request in requests:
            _ensure_plain_path(request.source)
            _ensure_plain_path(request.target_png)
        scratch = requests[0].target_png.parent
        with tempfile.TemporaryDirectory(
            prefix="koma-cli-input-", dir=scratch
        ) as directory:
            root = Path(directory)
            inputs, metadata = [], []
            used_stems: set[str] = set()
            for index, request in enumerate(requests):
                control.checkpoint()
                if os.path.lexists(request.target_png):
                    raise FileExistsError(
                        f"结果文件已存在，不能覆盖：{request.target_png}"
                    )
                before = stamp(request.source)
                if request.source_stamp is not None and before != request.source_stamp:
                    raise RuntimeError(f"输入快照发生变化：{request.source}")
                info = request.info
                page = None
                native = self._can_use_cli_snapshot(request, model)
                if native and request.source_stamp is not None:
                    has_alpha = False
                else:
                    page = decode_page(
                        request.source,
                        known_grayscale=(
                            request.info.grayscale
                            if request.source_stamp is not None
                            and request.info is not None
                            else None
                        ),
                    )
                    if page.pixels is None:
                        raise ValueError(page.info.reason)
                    if info is not None and page.info != info:
                        raise RuntimeError(
                            f"页面在两遍读取间发生变化：{request.source}"
                        )
                    info = page.info
                    has_alpha = page.alpha is not None
                assert info is not None
                if (
                    native
                    and model.runtime == "onnx"
                    and request.owned_source
                    and os.path.normcase(request.source.stem) not in used_stems
                ):
                    source = request.source
                else:
                    stem = f"{index:04d}"
                    while stem in used_stems:
                        stem = "_" + stem
                    if native:
                        source = root / f"{stem}{request.source.suffix.lower()}"
                        self._stage_input(request.source, source, before, control)
                    else:
                        assert page is not None
                        source = root / f"{stem}.png"
                        with source.open("xb") as output:
                            Image.fromarray(page.pixels).save(output, format="PNG")
                used_stems.add(os.path.normcase(source.stem))
                if stamp(request.source) != before:
                    raise RuntimeError(f"准备 CLI 输入时来源发生变化：{request.source}")
                inputs.append(source)
                metadata.append((info, has_alpha, before))
                del page
            results = (
                self.ncnn.run_directory(
                    tuple(inputs),
                    model,
                    directory=scratch,
                    scale=requests[0].scale,
                    denoise_level=weight.denoise_level,
                    device=device,
                    control=control,
                )
                if model.runtime == "ncnn"
                else self.cli.run(
                    tuple(inputs),
                    path,
                    directory=scratch,
                    device=selected,
                    control=control,
                )
            )
            try:
                for result in results:
                    request = requests[result.index]
                    info, has_alpha, before = metadata[result.index]
                    output_size = tuple(
                        value * request.scale for value in info.input_size
                    )
                    if result.path is None:
                        yield PageResult(
                            model.id,
                            model.revision,
                            weight.id,
                            info.input_size,
                            (0, 0),
                            result.duration_ms,
                            None,
                            Status.FAILED,
                            result.error,
                        )
                        return
                    created = False
                    try:
                        control.checkpoint()
                        if stamp(request.source) != before:
                            raise RuntimeError(
                                f"推理期间来源发生变化：{request.source}"
                            )
                        with open_result_png(result.path, output_size) as image:
                            output_mode = "L" if info.grayscale else "RGB"
                            rewrite = has_alpha or image.mode != output_mode
                            if rewrite:
                                with (
                                    image.convert(output_mode)
                                    if image.mode != output_mode
                                    else image
                                ) as restored:
                                    if has_alpha:
                                        decoded = decode_page(
                                            request.source,
                                            known_grayscale=(
                                                info.grayscale
                                                if request.source_stamp is not None
                                                else None
                                            ),
                                        )
                                        if (
                                            decoded.alpha is None
                                            or decoded.info != info
                                        ):
                                            raise RuntimeError(
                                                f"透明页在推理期间发生变化：{request.source}"
                                            )
                                        with (
                                            Image.fromarray(decoded.alpha) as alpha,
                                            alpha.resize(
                                                output_size, Image.Resampling.LANCZOS
                                            ) as resized,
                                        ):
                                            restored.putalpha(resized)
                                        del decoded
                                    control.checkpoint()
                                    options = {}
                                    profile = compatible_icc_profile(
                                        info.icc_profile, restored.mode
                                    )
                                    if profile:
                                        options["icc_profile"] = profile
                                    if info.dpi:
                                        options["dpi"] = info.dpi
                                    with request.target_png.open("xb") as output:
                                        created = True
                                        restored.save(output, format="PNG", **options)
                        if not rewrite:
                            copy_png_metadata(
                                result.path,
                                request.target_png,
                                icc_profile=info.icc_profile,
                                dpi=info.dpi,
                                control=control,
                            )
                            created = True
                        with open_result_png(request.target_png, output_size):
                            pass
                        control.checkpoint()
                        if stamp(request.source) != before:
                            raise RuntimeError(f"发布前来源发生变化：{request.source}")
                    except BaseException:
                        if created:
                            request.target_png.unlink(missing_ok=True)
                        raise
                    yield PageResult(
                        model.id,
                        model.revision,
                        weight.id,
                        info.input_size,
                        output_size,
                        result.duration_ms,
                        request.target_png,
                        Status.SUCCEEDED,
                    )
            finally:
                results.close()

    def process(
        self,
        source: Path,
        target_png: Path,
        *,
        model_id: str,
        scale: int,
        device: str,
        control: TaskControl,
        network: str = "",
        decoded: DecodedPage | None = None,
        denoise_level: int = -1,
    ) -> PageResult:
        started = time.monotonic()
        created = False
        input_size = output_size = (0, 0)
        revision = weight_id = ""
        try:
            control.checkpoint()
            model = catalog()[model_id]
            revision = model.revision
            if model.runtime == "onnx" and self._cli_device(device) is not None:
                # 单页入口也必须完整消费退出检查，再发布；失败不留假成功 PNG。
                with tempfile.TemporaryDirectory(
                    prefix=".koma-page-", dir=Path(target_png).parent
                ) as directory:
                    staged = Path(directory) / "result.png"
                    results = self.process_batch(
                        (
                            PageRequest(
                                Path(source),
                                staged,
                                model_id,
                                scale,
                                network,
                                decoded.info if decoded is not None else None,
                            ),
                        ),
                        device=device,
                        control=control,
                    )
                    try:
                        (result,) = results
                    finally:
                        results.close()
                    if result.status == Status.SUCCEEDED:
                        move_no_replace(staged, Path(target_png))
                    return replace(
                        result,
                        result_path=Path(target_png)
                        if result.status == Status.SUCCEEDED
                        else None,
                        duration_ms=round((time.monotonic() - started) * 1000),
                    )
            page = decoded if decoded is not None else decode_page(source)
            input_size = page.info.input_size
            if page.pixels is None:
                raise ValueError(page.info.reason)
            weight = model.weight(scale, input_size[1], network, denoise_level)
            weight_id = weight.id
            if model.runtime == "onnx":
                pixels = self.onnx.upscale(
                    page.pixels,
                    model,
                    weight,
                    scale=scale,
                    device="cpu",
                    control=control,
                ).image
            else:
                with tempfile.TemporaryDirectory(
                    prefix=".koma-page-", dir=target_png.parent
                ) as folder:
                    normalized, result = (
                        Path(folder) / "input.png",
                        Path(folder) / "output.png",
                    )
                    Image.fromarray(page.pixels).save(normalized, format="PNG")
                    self.ncnn.process(
                        normalized,
                        result,
                        model,
                        scale=scale,
                        denoise_level=weight.denoise_level,
                        device=device,
                        control=control,
                    )
                    with open_result_png(
                        result,
                        (input_size[0] * scale, input_size[1] * scale),
                    ) as image:
                        pixels = np.asarray(
                            image if image.mode == "RGB" else image.convert("RGB")
                        )
            output_size = (pixels.shape[1], pixels.shape[0])
            if pixels.dtype != np.uint8 or output_size != tuple(
                v * scale for v in input_size
            ):
                raise ValueError("模型输出画布或位深不符合任务倍率")
            control.checkpoint()
            if page.info.grayscale:
                pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
            with Image.fromarray(pixels) as image:
                del pixels
                if page.alpha is not None:
                    # 模型只处理 RGB；透明度独立缩放，避免丢失或铺底。
                    with (
                        Image.fromarray(page.alpha) as alpha,
                        alpha.resize(
                            output_size, Image.Resampling.LANCZOS
                        ) as resized_alpha,
                    ):
                        image.putalpha(resized_alpha)
                metadata = {}
                profile = compatible_icc_profile(page.info.icc_profile, image.mode)
                if profile:
                    metadata["icc_profile"] = profile
                if page.info.dpi:
                    metadata["dpi"] = page.info.dpi
                control.checkpoint()
                with Path(target_png).open("xb") as stream:
                    created = True
                    image.save(stream, format="PNG", **metadata)
            with open_result_png(target_png, output_size):
                pass
            return PageResult(
                model_id,
                revision,
                weight_id,
                input_size,
                output_size,
                round((time.monotonic() - started) * 1000),
                Path(target_png),
                Status.SUCCEEDED,
            )
        except TaskCancelled:
            if created:
                with contextlib.suppress(OSError):
                    Path(target_png).unlink()
            raise
        except Exception as error:
            if created:
                with contextlib.suppress(OSError):
                    Path(target_png).unlink()
            return PageResult(
                model_id,
                revision,
                weight_id,
                input_size,
                output_size,
                round((time.monotonic() - started) * 1000),
                None,
                Status.FAILED,
                str(error),
            )
