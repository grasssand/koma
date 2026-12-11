import concurrent.futures
import filecmp
import hashlib
import logging
import math
import os
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from collections.abc import Callable, Generator
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from natsort import natsorted
from PIL import Image, ImageSequence

from koma.config import ARCHIVE_OUTPUT_FORMATS, ConverterConfig, ExtensionsConfig
from koma.core.archive import ArchiveHandler
from koma.core.command_generator import (
    CommandGenerator,
    EncodingValidationError,
    alpha_extract_filter,
)
from koma.core.file_safety import atomic_output, move_no_replace, validate_prefix
from koma.core.image_processor import ImageInfo, ImageProcessor
from koma.core.report import write_report
from koma.core.results import ConversionResult, Status, conversion_status, format_size
from koma.core.scanner import ScanResult
from koma.core.task import (
    Issue,
    OperationResult,
    PathChange,
    TaskCancelled,
    TaskControl,
)

logger = logging.getLogger(__name__)

MAX_RETRIES = 3


class ConversionReportError(RuntimeError):
    """转换结果已经产生，但报告未能完成。"""

    def __init__(
        self, message: str, results: list[ConversionResult], report_path: Path
    ):
        self.results = results
        self.report_path = report_path
        super().__init__(message)


class Converter:
    def __init__(
        self,
        input_dir: Path,
        output_dir: Path,
        config: ConverterConfig,
        image_processor: ImageProcessor,
        *,
        include_archives: bool = False,
        pack_format: str = "zip",
        ext_config: ExtensionsConfig | None = None,
        preserve_whitelist: bool = True,
    ):
        """
        初始化转换器

        Args:
            input_dir: 输入根目录
            output_dir: 输出根目录
            config: 转换配置对象
            image_processor: 图像处理器
            include_archives: 是否转换归档中的图片（默认不处理归档）
            pack_format: 输出归档格式
            ext_config: 归档与图片扩展名配置
            preserve_whitelist: 是否复制杂项白名单文件
        """
        if type(include_archives) is not bool:
            raise ValueError("include_archives: 必须是布尔值")
        if type(preserve_whitelist) is not bool:
            raise ValueError("preserve_whitelist: 必须是布尔值")
        if pack_format not in ARCHIVE_OUTPUT_FORMATS:
            raise ValueError("pack_format: 不支持的归档格式")
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.config = config
        self.image_processor = image_processor
        self.include_archives = include_archives
        self.pack_format = pack_format
        self.ext_config = ext_config if ext_config is not None else ExtensionsConfig()
        self.preserve_whitelist = preserve_whitelist
        self.report_paths: list[Path] = []
        self.path_changes: list[PathChange] = []
        self.issues: list[Issue] = []
        self._interrupted_results: list[ConversionResult] = []

        self.cmd_gen = CommandGenerator(
            self.config.format,
            self.config.quality,
            self.config.lossless,
            self.config.custom_params,
            self.config.custom_ext,
            webp_compression_level=self.config.webp_compression_level,
            webp_preset=self.config.webp_preset,
        )

        self.startupinfo = None
        if os.name == "nt":
            self.startupinfo = subprocess.STARTUPINFO()
            self.startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

    def _target_path(self, file_path: Path, *, convert: bool) -> Path:
        """为输入生成单层输出路径，并校验自定义扩展名边界。"""
        try:
            rel_path = file_path.relative_to(self.input_dir)
        except ValueError as e:
            raise ValueError(f"输入文件不在输入目录中: {file_path}") from e

        target_folder = self.output_dir / rel_path.parent
        if not convert:
            return target_folder / rel_path.name

        extension = self.cmd_gen.get_ext()
        if (
            not isinstance(extension, str)
            or not extension.startswith(".")
            or len(extension) < 2
            or extension[-1] in ". "
            or any(char in extension for char in "/\\")
        ):
            raise ValueError(f"无效的输出扩展名: {extension!r}")

        target_name = f"{file_path.stem}{extension}"
        try:
            validate_prefix(target_name)
        except ValueError as e:
            raise ValueError(f"无效的输出文件名: {target_name!r}") from e
        return target_folder / target_name

    def _archive_target_path(self, file_path: Path) -> Path:
        relative_target = self._target_path(file_path, convert=False)
        return relative_target.with_suffix(f".{self.pack_format}")

    @staticmethod
    def _path_key(path: Path) -> str:
        """规范化路径，涵盖符号链接及 Windows 大小写别名。"""
        return os.path.normcase(str(path.resolve(strict=False)))

    def _validate_output_root(self) -> None:
        input_root = self.input_dir.resolve(strict=False)
        output_root = self.output_dir.resolve(strict=False)
        input_key = self._path_key(input_root)
        if input_key == self._path_key(output_root) or input_key in {
            self._path_key(parent) for parent in output_root.parents
        }:
            raise ValueError("输出目录不能位于输入目录内")

    def _plan_tasks(
        self,
        scanner_generator: Generator[tuple[Path, ScanResult], None, None],
        progress_callback: Callable[[int, int, str], None] | None = None,
        *,
        control: TaskControl | None = None,
    ) -> list[tuple[Callable, Path]]:
        plan: list[tuple[Callable, Path]] = []
        whitelist = {name.casefold() for name in self.ext_config.misc_whitelist}
        for root, result in scanner_generator:
            if control:
                control.checkpoint()
            if progress_callback:
                progress_callback(0, 0, f"正在分析目录: {root.name}")
            plan.extend(
                (self._copy_worker, path)
                for path in result.to_copy
                if path.suffix.lower() in self.ext_config.passthrough
            )
            if self.preserve_whitelist:
                plan.extend(
                    (self._copy_worker, path)
                    for path in result.misc
                    if path.name.casefold() in whitelist
                )
            plan.extend(
                (self._convert_worker, path)
                for path in result.to_convert
                if path.suffix.lower() in self.ext_config.convert
            )
            if self.include_archives:
                plan.extend(
                    (self._archive_worker, path)
                    for path in result.archives
                    if path.suffix.lower() in self.ext_config.archive
                )
            planned = {path for _, path in plan}
            for path in result.scanned_files:
                if control:
                    control.checkpoint()
                if path in planned:
                    continue
                if path in result.ads:
                    information = "广告图片已跳过"
                elif path.name.casefold() in whitelist and not self.preserve_whitelist:
                    information = "未勾选保留白名单文件"
                elif path.suffix.lower() not in self.ext_config.all_supported_img:
                    information = "非图片且不在白名单中"
                else:
                    information = "图片格式未配置转换或直通"
                size = path.stat().st_size
                self._skipped_results.append(
                    ConversionResult(
                        file=path,
                        in_size=size,
                        out_size=size,
                        status=Status.SKIPPED,
                        error=information,
                    )
                )

        source_keys = {self._path_key(path) for _, path in plan}
        target_keys: dict[str, Path] = {}
        for worker, path in plan:
            if control:
                control.checkpoint()
            target = (
                self._archive_target_path(path)
                if worker == self._archive_worker
                else self._target_path(path, convert=worker == self._convert_worker)
            )
            key = self._path_key(target)
            if key in source_keys:
                raise ValueError(f"输出目标与输入文件冲突: {target}")
            if key in target_keys:
                raise ValueError(
                    f"多个输入映射到同一输出文件: {target_keys[key]} 和 {path}"
                )
            target_keys[key] = path
        return plan

    def run(
        self,
        scanner_generator: Generator[tuple[Path, ScanResult], None, None],
        progress_callback: Callable[[int, int, str], None] | None = None,
        *,
        control: TaskControl | None = None,
        report_dir: Path | None = None,
        export_report: bool = True,
    ) -> list[ConversionResult]:
        workers = self.config.actual_workers
        logger.info(f"🚀 转换器启动 (并发: {workers})")
        self.report_paths = []
        self.path_changes = []
        self.issues = []
        self._interrupted_results = []
        self._skipped_results = []
        all_results: list[ConversionResult] = []
        global_start = time.monotonic()
        window = max(workers * 4, 16)
        cancelled: TaskCancelled | None = None

        try:
            if control:
                control.checkpoint()
            self._validate_output_root()
            # 完整扫描并预检所有输出，发现别名/碰撞时不启动任何写任务。
            plan = self._plan_tasks(
                scanner_generator, progress_callback, control=control
            )
            total_tasks = (
                0
                if any(worker == self._archive_worker for worker, _ in plan)
                else len(plan) + len(self._skipped_results)
            )
            all_results.extend(self._skipped_results)
            for result in self._skipped_results:
                self._log_result(result)

            # 归档逐包处理，包内图片复用同一线程池，编码并发不超过全局设置。
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                pending: set[concurrent.futures.Future] = set()

                def record_result(res: ConversionResult) -> None:
                    all_results.append(res)
                    if res.output_path is not None:
                        self.path_changes.append(
                            PathChange(Path(res.file).absolute(), Path(res.output_path))
                        )
                    if progress_callback:
                        progress_callback(
                            len(all_results),
                            total_tasks,
                            f"已处理 {len(all_results)} 个文件: {res.file}",
                        )

                def drain_one() -> None:
                    """定期仲裁取消；运行中的外部命令由退出线程池时安全等待。"""
                    if control:
                        control.checkpoint()
                    done, _ = concurrent.futures.wait(
                        pending,
                        timeout=0.1,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for future in done:
                        pending.discard(future)
                        record_result(future.result())

                try:
                    for worker, path in plan:
                        archive_task = worker == self._archive_worker
                        if archive_task:
                            while pending:
                                drain_one()
                            all_results.extend(
                                worker(path, control=control, executor=executor)
                            )
                            if progress_callback:
                                progress_callback(
                                    len(all_results), 0, "归档成员处理完成"
                                )
                            continue
                        if control:
                            control.checkpoint()
                            future = executor.submit(worker, path, control=control)
                        else:
                            future = executor.submit(worker, path)
                        pending.add(future)
                        while len(pending) >= window:
                            drain_one()
                    while pending:
                        drain_one()
                    if control:
                        control.checkpoint()
                except TaskCancelled:
                    for future in pending:
                        future.cancel()
                    # 不强杀 FFmpeg，也不在其退出前释放暂存产物。
                    concurrent.futures.wait(pending)
                    for future in pending:
                        if future.cancelled():
                            continue
                        try:
                            record_result(future.result())
                        except TaskCancelled:
                            pass
                    raise
        except TaskCancelled as e:
            cancelled = e
            all_results.extend(self._interrupted_results)
        report_issue = None
        all_results = natsorted(all_results, key=lambda result: str(result.file))

        if all_results and export_report:
            directory = self.output_dir if report_dir is None else Path(report_dir)
            report_path = directory.absolute() / (
                f"convert_report_{int(time.time())}_{uuid.uuid4().hex[:8]}.csv"
            )
            try:
                self._generate_report(
                    all_results, global_start, report_path=report_path
                )
            except TaskCancelled:
                raise
            except Exception as e:
                if cancelled is None:
                    raise ConversionReportError(
                        f"无法生成报告 {report_path}: {e}", all_results, report_path
                    ) from e
                report_issue = Issue(str(report_path), str(e))

        if cancelled is not None:
            if control:
                issues = self.issues + [
                    Issue(str(result.file), result.error)
                    for result in all_results
                    if result.status == Status.FAILED
                ]
                if report_issue is not None:
                    issues.append(report_issue)
                control.results.append(
                    OperationResult(
                        status="cancelled",
                        issues=tuple(issues),
                        path_changes=tuple(self.path_changes),
                        report_paths=tuple(self.report_paths),
                        conversion_results=tuple(all_results),
                        published_paths=tuple(
                            change.new_path for change in self.path_changes
                        ),
                        stats={
                            "completed": sum(
                                result.output_path is not None for result in all_results
                            ),
                            "failed": sum(
                                result.status == Status.FAILED for result in all_results
                            ),
                        },
                    )
                )
            raise cancelled
        if progress_callback:
            progress_callback(1, 1, "任务全部完成")
        return all_results

    def _log_result(self, res: ConversionResult):
        if res.status == Status.FAILED:
            logger.error(res)
            short_msg = res.error.strip().split("\n")[0][:100]
            logger.error(f"  └── ❌ {short_msg}...")
        elif res.status == Status.WARNING:
            logger.warning(res)
            logger.warning("  └── ⚠️ %s", res.error)
        elif res.status == Status.SKIPPED:
            logger.info("%s | 信息: %s", res, res.error)
        else:
            logger.info(res)

    def _convert_worker(
        self, file_path: Path, *, control: TaskControl | None = None
    ) -> ConversionResult:
        return self._image_worker(file_path, control=control)

    def _pixel_fingerprints(
        self,
        path: Path,
        pix_fmt: str,
        control: TaskControl | None,
        *,
        is_animated: bool = False,
        stream_index: int = 0,
        filter_expr: str | None = None,
    ) -> tuple[tuple[int, int], tuple[bytes, ...]]:
        """只接收逐帧摘要，不把解码后的整张图像传回 Python。"""
        if control:
            control.checkpoint()
        input_options = []
        if is_animated and path.suffix.lower() == ".jxl":
            # 动画解码器需要完整文件包；避开部分 FFmpeg 对短动画的 EOF 解封装缺陷。
            input_options = [
                "-f",
                "image2pipe",
                "-c:v",
                "libjxl_anim",
                "-frame_size",
                str(path.stat().st_size),
            ]
        output_options = ["-vf", filter_expr] if filter_expr is not None else []
        selected_stream = 0
        selector = f"0:v:{stream_index}"
        pixel_options = ["-pix_fmt", pix_fmt]
        if is_animated and path.suffix.lower() == ".avif":
            # AVIF 同时有静态预览与动画轨；handler_name 仅存在于动画轨。
            selector = "0:v:m:handler_name"
            selected_stream = stream_index
            pixel_options = [
                "-c:v",
                "copy",
                f"-c:v:{stream_index}",
                "rawvideo",
                f"-pix_fmt:v:{stream_index}",
                pix_fmt,
            ]
        result = subprocess.run(
            [
                self.cmd_gen.ffmpeg_bin,
                "-hide_banner",
                "-nostdin",
                "-nostats",
                "-loglevel",
                "error",
                "-filter_threads",
                "1",
                "-threads:v",
                "1",
                *input_options,
                "-i",
                str(path),
                "-map",
                selector,
                "-an",
                "-sn",
                "-fps_mode",
                "passthrough",
                *output_options,
                *pixel_options,
                "-f",
                "framemd5",
                "-",
            ],
            check=True,
            capture_output=True,
            startupinfo=self.startupinfo,
        )
        dimensions = None
        fingerprints = []
        for line in result.stdout.splitlines():
            if line.startswith(b"#dimensions"):
                label, value = line.split(b":", 1)
                if int(label.split()[1]) == selected_stream:
                    width, height = value.strip().split(b"x")
                    dimensions = (int(width), int(height))
            elif (
                line
                and not line.startswith(b"#")
                and int(line.split(b",", 1)[0]) == selected_stream
            ):
                fingerprints.append(line.rsplit(b",", 1)[1].strip())
        if dimensions is None or not fingerprints:
            raise EncodingValidationError("无法读取逐帧像素，已拒绝发布无损结果。")
        return dimensions, tuple(fingerprints)

    def _verify_lossless_pixels(
        self,
        source: Path,
        staged: Path,
        bit_depth: int | None,
        control: TaskControl | None,
        *,
        is_animated: bool = False,
        has_alpha: bool = False,
        is_grayscale: bool = False,
    ) -> None:
        """验证目标位深的编码采样；AVIF 的颜色和透明度分别核验。"""
        target_depth = self.cmd_gen.output_bit_depth(bit_depth)
        if self.cmd_gen.is_lossless:
            assert target_depth is not None
            if self.cmd_gen.base_fmt == "avif":
                if "aom" in self.cmd_gen.raw_format:
                    pix_fmt = (
                        "gray" if is_grayscale and not is_animated else "gbrp"
                    ) + ("" if target_depth == 8 else f"{target_depth}le")
                else:
                    pix_fmt = "yuv420p10le"
            else:
                pix_fmt = "rgba" if target_depth <= 8 else "rgba64le"
            expected = self._pixel_fingerprints(source, pix_fmt, control)
            if self.cmd_gen.base_fmt == "webp":
                # Pillow 能解动画 WebP；与 FFmpeg 的已降位源采样比较。
                fingerprints = []
                with Image.open(staged) as image:
                    dimensions = image.size
                    for frame in ImageSequence.Iterator(image):
                        if control:
                            control.checkpoint()
                        with frame.convert("RGBA") as rgba:
                            fingerprints.append(
                                hashlib.md5(rgba.tobytes(), usedforsecurity=False)
                                .hexdigest()
                                .encode("ascii")
                            )
                actual = dimensions, tuple(fingerprints)
            else:
                actual = self._pixel_fingerprints(
                    staged, pix_fmt, control, is_animated=is_animated
                )
            if actual != expected:
                raise EncodingValidationError(
                    "无损校验失败：目标位深的采样发生变化（包括透明像素中的颜色），"
                    "已拒绝发布并保留来源及已有结果；可改用 JXL。"
                )
        if has_alpha and self.cmd_gen.base_fmt == "avif":
            assert target_depth is not None
            alpha_fmt = "gray" + ("" if target_depth == 8 else f"{target_depth}le")
            expected_alpha = self._pixel_fingerprints(
                source, alpha_fmt, control, filter_expr=alpha_extract_filter(bit_depth)
            )
            actual_alpha = self._pixel_fingerprints(
                staged, alpha_fmt, control, stream_index=1, is_animated=is_animated
            )
            if actual_alpha != expected_alpha:
                raise EncodingValidationError(
                    "透明通道校验失败：目标位深的 alpha 采样发生变化，"
                    "已拒绝发布并保留来源及已有结果。"
                )

    @staticmethod
    def _prepare_high_depth_source(
        source: Path, workspace: Path, info: ImageInfo, control: TaskControl | None
    ) -> tuple[Path, ImageInfo, str]:
        """逐帧降为可解码的 PNG16，仅写本次原子输出拥有的暂存目录。"""
        encoded = np.fromfile(str(source), dtype=np.uint8)
        try:
            metadata = Image.open(source)
        except OSError:
            metadata = None
        frames: list[tuple[Path, float, bool]] = []
        floating = False
        gray = True
        depth = info.bit_depth or 0

        def store(path: Path, pixels: np.ndarray) -> None:
            ok, buffer = cv2.imencode(".png", pixels)
            if not ok:
                raise EncodingValidationError("无法生成高位深预处理图像。")
            path.write_bytes(buffer.tobytes())

        try:
            frame_count = (
                getattr(metadata, "n_frames", 1)
                if metadata is not None
                else cv2.imcount(str(source), cv2.IMREAD_UNCHANGED)
            )
            for index in range(frame_count):
                if control:
                    control.checkpoint()
                ok, decoded = cv2.imdecodemulti(
                    encoded, cv2.IMREAD_UNCHANGED, range=(index, index + 1)
                )
                if not ok or not decoded:
                    raise EncodingValidationError(
                        "高位深来源逐帧解码不完整，已保留原图和已有结果。"
                    )
                pixels = decoded[0]
                depth = max(depth, pixels.dtype.itemsize * 8)
                if pixels.dtype.kind == "f":
                    floating = True
                    samples = np.nan_to_num(
                        pixels, copy=False, nan=0.0, posinf=1.0, neginf=0.0
                    )
                    np.clip(samples, 0.0, 1.0, out=samples)
                    samples *= 65535
                else:
                    samples = pixels.astype(np.float64)
                    np.maximum(samples, 0, out=samples)
                    samples *= 65535 / np.iinfo(pixels.dtype).max
                np.rint(samples, out=samples)
                normalized = samples.astype(np.uint16)
                if normalized.ndim == 3 and normalized.shape[2] == 2:
                    normalized = np.dstack(
                        (
                            normalized[:, :, 0],
                            normalized[:, :, 0],
                            normalized[:, :, 0],
                            normalized[:, :, 1],
                        )
                    )
                gray = gray and ImageProcessor._array_is_grayscale(normalized)
                has_alpha = normalized.ndim == 3 and normalized.shape[2] == 4
                duration = 0.04
                if metadata is not None and index < getattr(metadata, "n_frames", 1):
                    metadata.seek(index)
                    value = metadata.info.get("duration")
                    if (
                        isinstance(value, (int, float))
                        and math.isfinite(value)
                        and value > 0
                    ):
                        duration = value / 1000
                path = workspace / f"input16_{index:06d}.png"
                store(path, normalized)
                frames.append((path, duration, has_alpha))
                del decoded, pixels, samples, normalized
        finally:
            if metadata is not None:
                metadata.close()
        if not frames:
            raise EncodingValidationError("无法解码高位深来源，已保留原图和已有结果。")
        has_alpha = any(alpha for _path, _duration, alpha in frames)
        if info.has_alpha and not has_alpha:
            raise EncodingValidationError(
                "高位深透明通道解码不完整，已拒绝丢弃透明度。"
            )
        if has_alpha:
            for path, _duration, alpha in frames:
                if control:
                    control.checkpoint()
                if not alpha:
                    pixels = cv2.imdecode(
                        np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED
                    )
                    conversion = (
                        cv2.COLOR_GRAY2BGRA if pixels.ndim == 2 else cv2.COLOR_BGR2BGRA
                    )
                    store(path, cv2.cvtColor(pixels, conversion))
        animated = len(frames) > 1
        prepared_info = replace(
            info,
            bit_depth=depth,
            has_alpha=has_alpha,
            is_animated=animated,
            is_grayscale=gray and not animated,
            frame_rate=(info.frame_rate or (25, 1)) if animated else None,
            last_frame_duration=frames[-1][1] if animated else None,
        )
        path = frames[0][0]
        if animated:
            path = workspace / "input16.ffconcat"
            lines = ["ffconcat version 1.0"]
            for frame, duration, _alpha in frames:
                lines.extend((f"file '{frame.name}'", f"duration {duration:.12f}"))
            path.write_text("\n".join(lines) + "\n", encoding="ascii")
        note = (
            "浮点值按[0,1]裁剪，非有限值按边界处理，并转为16位整数。"
            if floating
            else "整数输入按有效正范围归一化为16位。"
        )
        return path, prepared_info, note

    def _image_worker(
        self,
        file_path: Path,
        *,
        target_file: Path | None = None,
        control: TaskControl | None = None,
        log_result: bool = True,
    ) -> ConversionResult:
        res = ConversionResult(file=file_path)
        warning = ""

        for attempt in range(MAX_RETRIES):
            try:
                if control:
                    control.checkpoint()
                if not file_path.exists():
                    raise FileNotFoundError("源文件缺失")

                res.error = ""
                res.in_size = file_path.stat().st_size

                if target_file is None:
                    target_file = self._target_path(file_path, convert=True)

                # 使用 ImageProcessor 分析图片属性 (动图/灰度)
                img_info = self.image_processor.analyze(file_path)

                # 转换到暂存文件，失败时不影响已有结果。
                with atomic_output(target_file) as staged_file:
                    encoding_source = file_path
                    preparation_note = ""
                    if (
                        not self.cmd_gen.custom_ext
                        and img_info.bit_depth is not None
                        and img_info.bit_depth > 16
                    ):
                        encoding_source, img_info, preparation_note = (
                            self._prepare_high_depth_source(
                                file_path, staged_file.parent, img_info, control
                            )
                        )
                    output_depth = self.cmd_gen.output_bit_depth(img_info.bit_depth)
                    warning = ""
                    if (
                        img_info.bit_depth is not None
                        and output_depth is not None
                        and img_info.bit_depth > output_depth
                    ):
                        warning = (
                            f"位深降低：{img_info.bit_depth}→{output_depth} 位；"
                            "目标格式或编码器不能保留来源位深，已执行降位转换。"
                        )
                        warning += preparation_note
                        if self.cmd_gen.is_lossless:
                            warning += "无损仅针对降位后的采样，不保证原始像素无损。"
                    last_frame_duration = img_info.last_frame_duration
                    if (
                        not self.cmd_gen.custom_ext
                        and self.cmd_gen.base_fmt == "avif"
                        and "aom" not in self.cmd_gen.raw_format
                        and img_info.is_animated
                        and last_frame_duration is None
                    ):
                        # 仅 SVT 动画需要末帧元数据，避免其他格式额外解码动画。
                        with Image.open(encoding_source) as image:
                            image.seek(image.n_frames - 1)
                            duration = image.info.get("duration")
                        if (
                            isinstance(duration, (int, float))
                            and math.isfinite(duration)
                            and duration > 0
                        ):
                            last_frame_duration = duration / 1000
                    cmd = self.cmd_gen.generate(
                        encoding_source,
                        staged_file,
                        img_info.is_animated,
                        img_info.is_grayscale,
                        bit_depth=img_info.bit_depth,
                        has_alpha=img_info.has_alpha,
                        frame_rate=img_info.frame_rate,
                        last_frame_duration=last_frame_duration,
                    )

                    subprocess.run(
                        cmd,
                        check=True,
                        capture_output=True,
                        startupinfo=self.startupinfo,
                    )

                    if not staged_file.is_file():
                        raise FileNotFoundError("输出文件未生成")
                    out_size = staged_file.stat().st_size
                    if out_size == 0:
                        raise ValueError("转换输出为空")
                    res.out_size = out_size
                    if self.cmd_gen.is_lossless or (
                        not self.cmd_gen.custom_ext
                        and self.cmd_gen.base_fmt == "avif"
                        and img_info.has_alpha
                    ):
                        self._verify_lossless_pixels(
                            encoding_source,
                            staged_file,
                            img_info.bit_depth,
                            control,
                            is_animated=img_info.is_animated,
                            has_alpha=img_info.has_alpha,
                            is_grayscale=img_info.is_grayscale,
                        )
                    if control:
                        control.checkpoint()

                res.status = (
                    Status.WARNING
                    if warning
                    else conversion_status(res.in_size, res.out_size)
                )
                res.error = warning
                res.output_path = target_file.absolute()
                if log_result:
                    self._log_result(res)
                return res

            except TaskCancelled:
                if log_result:
                    raise
                res.status = Status.CANCELLED
                res.error = warning
                res.output_path = None
                res.out_size = 0
                return res
            except (EncodingValidationError, subprocess.CalledProcessError) as error:
                # 编码参数及保真限制不会因重试改变，且暂存输出尚未发布。
                res.error = str(error)
                if isinstance(error, subprocess.CalledProcessError) and error.stderr:
                    res.error = error.stderr.decode("utf-8", errors="replace").strip()
                res.status = Status.FAILED
                res.out_size = 0
                if log_result:
                    self._log_result(res)
                return res
            except Exception as e:
                res.error = str(e)
                if attempt < MAX_RETRIES - 1:
                    logger.warning(
                        f"⚠️ 转换失败，正在重试 ({attempt + 1}/{MAX_RETRIES}): {file_path}"
                    )
                    if control:
                        control.wait_retry(1)
                    else:
                        time.sleep(1)
                else:
                    res.status = Status.FAILED
                    if log_result:
                        self._log_result(res)

        return res

    @staticmethod
    def _archive_tree(
        handler: ArchiveHandler, root: Path, control: TaskControl | None
    ) -> dict[str, Path]:
        return {
            path.relative_to(root).as_posix(): path
            for path in handler._iter_files(
                root, include_directories=True, control=control
            )
        }

    def _convert_archive_images(
        self,
        images: list[tuple[Path, Path]],
        results: dict[Path, ConversionResult],
        *,
        control: TaskControl | None,
        executor: concurrent.futures.ThreadPoolExecutor | None,
    ) -> None:
        """成员结果先留在工作区，所有编码退出后才允许清理或发布。"""
        window = max(self.config.actual_workers * 4, 16)
        with (
            nullcontext(executor)
            if executor is not None
            else concurrent.futures.ThreadPoolExecutor(
                max_workers=self.config.actual_workers
            )
        ) as pool:
            pending: dict[concurrent.futures.Future, tuple[Path, Path]] = {}

            def collect(future: concurrent.futures.Future) -> None:
                member, destination = pending.pop(future)
                converted = future.result()
                results[member] = replace(
                    converted, file=results[member].file, output_path=None
                )
                if converted.status == Status.CANCELLED:
                    raise TaskCancelled()
                if converted.status == Status.FAILED:
                    raise RuntimeError(
                        f"归档图片转换失败 {results[member].file}: {converted.error}"
                    )
                if member != destination:
                    member.unlink()

            def drain_one() -> None:
                if control:
                    control.checkpoint()
                done, _ = concurrent.futures.wait(
                    pending,
                    timeout=0.1,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in done:
                    collect(future)

            try:
                for member, destination in images:
                    if control:
                        control.checkpoint()
                    future = pool.submit(
                        self._image_worker,
                        member,
                        target_file=destination,
                        control=control,
                        log_result=False,
                    )
                    pending[future] = (member, destination)
                    while len(pending) >= window:
                        drain_one()
                while pending:
                    drain_one()
            finally:
                for future in pending:
                    future.cancel()
                concurrent.futures.wait(pending)
                # 即使另一页先失败，也不能丢弃其他已返回的失败及警告。
                for future in tuple(pending):
                    if future.cancelled():
                        continue
                    try:
                        collect(future)
                    except (TaskCancelled, RuntimeError):
                        pass

    @staticmethod
    def _archive_message(message: str, source: Path, roots: list[Path]) -> str:
        """成员错误还原来源身份；底层诊断日志保留真实失败路径。"""
        text = message.replace("\\", "/")
        archive = source.absolute().as_posix()
        for root in roots:
            text = text.replace(root.as_posix() + "/", archive + "!/")
            text = text.replace(root.as_posix(), archive)
        return text

    def _archive_worker(
        self,
        file_path: Path,
        *,
        control: TaskControl | None = None,
        executor: concurrent.futures.ThreadPoolExecutor | None = None,
    ) -> list[ConversionResult]:
        """归档发布映射与成员报告分开，提交前不记录成员成功。"""
        results: dict[Path, ConversionResult] = {}
        destinations: dict[Path, Path] = {}
        roots: list[Path] = []
        target = self._archive_target_path(file_path)
        published = False
        cancelled = False
        failure = ""
        try:
            if control:
                control.checkpoint()
            for ancestor in (target.parent, *target.parent.parents):
                if ancestor.is_symlink() or ancestor.is_junction():
                    raise ValueError(f"归档输出目录不能经过链接: {ancestor}")
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"归档输出已存在: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            handler = ArchiveHandler(self.ext_config)
            with tempfile.TemporaryDirectory(
                prefix=".koma-convert-", dir=target.parent
            ) as folder:
                workspace = Path(folder)
                # 字典成员映射无法表达重复条目，必须在解压前拒绝，避免静默丢失。
                if file_path.suffix.lower() in {".zip", ".cbz"}:
                    with zipfile.ZipFile(file_path) as archive:
                        keys = [
                            self._path_key(workspace / info.filename)
                            for info in archive.infolist()
                        ]
                    if len(keys) != len(set(keys)):
                        raise ValueError("归档含重复或别名成员")
                extracted = handler.extract(
                    file_path,
                    workspace / "input",
                    unwrap_single_directory=False,
                    control=control,
                )
                root = extracted.root.resolve(strict=True)
                roots.append(root)
                if not root.is_relative_to((workspace / "input").resolve()):
                    raise ValueError("归档解压目录不在独占工作区内")
                entries = self._archive_tree(handler, root, control)
                member_files = set()
                for member in extracted.members.values():
                    if control:
                        control.checkpoint()
                    if not member.is_relative_to(root) or not member.exists():
                        raise ValueError("归档内容映射不完整或越界")
                    if member.is_file():
                        member_files.add(member)
                if member_files != {p for p in entries.values() if p.is_file()}:
                    raise ValueError("归档内容映射与解压内容不一致")

                # 保留每个归档成员的结果；不携带的非图片也记为跳过。
                supported_images = self.ext_config.all_supported_img
                whitelist = {name.casefold() for name in self.ext_config.misc_whitelist}
                for member in natsorted(entries.values()):
                    if control:
                        control.checkpoint()
                    if not member.is_file():
                        continue
                    relative = member.relative_to(root).as_posix()
                    source_name = file_path.absolute().as_posix() + "!/" + relative
                    size = member.stat().st_size
                    suffix = member.suffix.lower()
                    is_whitelisted = member.name.casefold() in whitelist
                    if suffix in supported_images or (
                        self.preserve_whitelist
                        and is_whitelisted
                        and suffix not in self.ext_config.archive
                    ):
                        results[member] = ConversionResult(
                            file=source_name,
                            in_size=size,
                            out_size=size,
                            status=Status.COPIED,
                        )
                        destinations[member] = member
                    else:
                        information = (
                            "未勾选保留白名单文件"
                            if is_whitelisted and not self.preserve_whitelist
                            else "嵌套归档未展开"
                            if suffix in self.ext_config.archive
                            else "非图片且不在白名单中"
                        )
                        results[member] = ConversionResult(
                            file=source_name,
                            in_size=size,
                            out_size=size,
                            status=Status.SKIPPED,
                            error=information,
                        )
                        member.unlink()
                entries = self._archive_tree(handler, root, control)

                # 先规划所有成员，避免转换结果覆盖另一图片、杂项或空目录。
                sources = {self._path_key(p): p for p in entries.values()}
                outputs: set[str] = set()
                images: list[tuple[Path, Path]] = []
                for member in natsorted(entries.values()):
                    if control:
                        control.checkpoint()
                    if (
                        not member.is_file()
                        or member.suffix.lower() not in self.ext_config.convert
                    ):
                        continue
                    relative = member.relative_to(root)
                    planned = self._target_path(self.input_dir / relative, convert=True)
                    destination = member.with_name(planned.name)
                    key = self._path_key(destination)
                    if key in outputs or (key in sources and sources[key] != member):
                        raise ValueError(f"归档内容输出冲突: {relative}")
                    outputs.add(key)
                    images.append((member, destination))
                destinations.update(images)
                self._convert_archive_images(
                    images, results, control=control, executor=executor
                )

                staged = workspace / target.name
                if not handler.pack(
                    root,
                    staged,
                    fmt=self.pack_format,
                    include_directories=True,
                    control=control,
                ):
                    raise RuntimeError("转换归档重打包失败")
                if not staged.is_file() or staged.stat().st_size == 0:
                    raise RuntimeError("转换归档输出为空")
                # 复解压验证所有文件、空目录和内容；7z 与 zip 使用同一完整性契约。
                verified = handler.extract(
                    staged,
                    workspace / "verify",
                    unwrap_single_directory=False,
                    control=control,
                )
                roots.append(verified.root)
                expected = self._archive_tree(handler, root, control)
                actual = self._archive_tree(handler, verified.root, control)
                if expected.keys() != actual.keys():
                    raise RuntimeError("转换归档内容与待发布内容不一致")
                for name, original in expected.items():
                    if control:
                        control.checkpoint()
                    restored = actual[name]
                    if original.is_dir() != restored.is_dir() or (
                        original.is_file()
                        and not filecmp.cmp(original, restored, shallow=False)
                    ):
                        raise RuntimeError(f"转换归档内容内容不一致: {name}")
                if control:
                    control.checkpoint()
                move_no_replace(staged, target)
                published = True
                self.path_changes.append(
                    PathChange(file_path.absolute(), target.absolute())
                )
                for member, result in results.items():
                    if result.status != Status.SKIPPED:
                        result.output_path = (
                            target.absolute().as_posix()
                            + "!/"
                            + destinations[member].relative_to(root).as_posix()
                        )
        except TaskCancelled:
            cancelled = True
            failure = "归档处理已取消，成员未发布"
        except Exception as error:
            failure = self._archive_message(str(error), file_path, roots)
            self.issues.append(Issue(file_path.absolute().as_posix(), failure))
            logger.error("归档处理失败 %s: %s", file_path.absolute().as_posix(), error)
        ordered = natsorted(results.values(), key=lambda result: str(result.file))
        for result in ordered:
            result.error = self._archive_message(result.error, file_path, roots)
            if failure and not published:
                if result.status not in {Status.FAILED, Status.SKIPPED}:
                    result.status = Status.CANCELLED if cancelled else Status.FAILED
                if result.status != Status.SKIPPED:
                    result.error = "\n".join(
                        part for part in (result.error, failure) if part
                    )
                    result.output_path = None
                    result.out_size = 0
            self._log_result(result)
        if cancelled:
            self._interrupted_results.extend(ordered)
            raise TaskCancelled()
        return ordered

    def _copy_worker(
        self, file_path: Path, *, control: TaskControl | None = None
    ) -> ConversionResult:
        res = ConversionResult(file=file_path)

        for attempt in range(MAX_RETRIES):
            try:
                if control:
                    control.checkpoint()
                res.error = ""

                if not file_path.exists():
                    raise FileNotFoundError("源文件缺失")

                res.in_size = file_path.stat().st_size
                target_path = self._target_path(file_path, convert=False)
                with atomic_output(target_path) as staged_path:
                    shutil.copy2(file_path, staged_path)
                    if not staged_path.is_file():
                        raise FileNotFoundError("复制后文件未生成")
                    res.out_size = staged_path.stat().st_size
                    if control:
                        control.checkpoint()

                res.status = Status.COPIED
                res.output_path = target_path.absolute()
                self._log_result(res)

                return res

            except TaskCancelled:
                raise
            except Exception as e:
                res.error = str(e)
                if attempt < MAX_RETRIES - 1:
                    logger.warning(
                        f"⚠️ 复制失败，正在重试 ({attempt + 1}/{MAX_RETRIES}): {file_path}"
                    )
                    if control:
                        control.wait_retry(1)
                    else:
                        time.sleep(1)
                else:
                    res.status = Status.FAILED
                    self._log_result(res)

        return res

    def _generate_report(
        self,
        results: list[ConversionResult],
        start_time: float,
        *,
        report_path: Path | None = None,
    ) -> Path | None:
        if not results:
            return

        total_in = 0
        total_out = 0
        failed_in = 0
        failures = []
        cancelled_count = 0
        skipped_count = 0

        for r in results:
            if r.status == Status.CANCELLED:
                cancelled_count += 1
                failed_in += r.in_size
            elif r.status == Status.FAILED:
                failures.append(r)
                failed_in += r.in_size
            elif r.status == Status.SKIPPED:
                skipped_count += 1
            else:
                total_in += r.in_size
                total_out += r.out_size
        total_time = time.monotonic() - start_time
        saved_size = total_in - total_out
        saved_ratio = (saved_size / total_in * 100) if total_in > 0 else 0

        logger.info("=" * 100)
        logger.info(
            f"🏁 任务完成！总计: {len(results)} | 成功: "
            f"{len(results) - len(failures) - cancelled_count - skipped_count} | "
            f"失败: {len(failures)}"
        )
        if skipped_count:
            logger.info("⏭️ 跳过: %s", skipped_count)
        if cancelled_count:
            logger.info("🚫 已取消: %s", cancelled_count)
        logger.info(f"⏱️ 总耗时: {total_time:.1f}s")
        logger.info(f"📈 总原体积: {format_size(total_in)}")
        logger.info(f"📉 总新体积: {format_size(total_out)}")
        if failed_in:
            logger.info(f"🚫 未处理体积: {format_size(failed_in)}")
        if saved_size >= 0:
            logger.info(f"♻️ 节省空间: {format_size(saved_size)} (-{saved_ratio:.1f}%)")
        else:
            logger.info(
                f"⚠️ 体积增加: {format_size(abs(saved_size))} (+{abs(saved_ratio):.1f}%)"
            )

        if failures:
            logger.info("-" * 100)
            logger.warning(f"⚠️ 发现 {len(failures)} 个文件处理失败:")
            for i, f in enumerate(failures, 1):
                if i > 20:
                    logger.warning(
                        f"  ... 以及其他 {len(failures) - 20} 个错误 (详情请见 CSV 报告)"
                    )
                    break
                logger.warning(f"❌ [{i}] {f.file}: {f.error}")

        csv_path = (
            report_path
            if report_path is not None
            else self.output_dir
            / (f"convert_report_{int(time.time())}_{uuid.uuid4().hex[:8]}.csv")
        ).absolute()
        write_report(csv_path, results)

        self.report_paths.append(csv_path)
        logger.info("-" * 100)
        logger.info(f"📊 详细 CSV 报告已生成: {csv_path}")
        return csv_path
