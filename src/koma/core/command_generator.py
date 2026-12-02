import shlex
import shutil
import sys
from functools import lru_cache
from pathlib import Path


class EncodingValidationError(ValueError):
    """内置编码预设无法满足图像的保真要求。"""


def alpha_extract_filter(bit_depth: int | None) -> str:
    """按来源精度展开为 RGBA 后提取 alpha，兼容调色板透明度。"""
    pix_fmt = "rgba" if bit_depth is not None and bit_depth <= 8 else "rgba64le"
    return f"format={pix_fmt},alphaextract"


def _video_option(option: str, stream_index: int) -> str:
    """为指定输出视频流限定编码选项。"""
    if option == "-vf":
        return f"-filter:v:{stream_index}"
    if option.endswith(":v"):
        return f"{option}:{stream_index}"
    return f"{option}:v:{stream_index}"


@lru_cache(maxsize=32)
def _opts_avif(
    quality: int,
    lossless: bool,
    raw_fmt: str,
    is_anim: bool,
    is_gray: bool,
    bit_depth: int | None,
    frame_rate: tuple[int, int] | None = None,
) -> tuple[str, ...]:
    if "aom" in raw_fmt:
        if lossless:
            assert bit_depth is not None
            depth = 8 if bit_depth <= 8 else 10 if bit_depth <= 10 else 12
            pix_fmt = ("gray" if is_gray else "gbrp") + (
                "" if depth == 8 else f"{depth}le"
            )
            crf = 0
        else:
            depth = 12 if bit_depth is not None and bit_depth > 10 else 10
            pix_fmt = ("gray" if is_gray else "yuv420p") + f"{depth}le"
            crf = max(0, min(63, int((100 - quality) * 0.6 + 8)))
        cmd = [
            "-c:v",
            "libaom-av1",
            "-cpu-used",
            "6",
            "-crf",
            str(crf),
            "-pix_fmt",
            pix_fmt,
            "-still-picture",
            "0" if is_anim else "1",
            "-aom-params",
            "tune=ssim",
            "-b:v",
            "0",
            "-threads:v",
            "1",
        ]
        if lossless:
            # 彩色使用 identity matrix；单色不能继承 PNG 的 RGB matrix 标记。
            cmd.extend(
                ["-color_range", "pc", "-colorspace", "bt709" if is_gray else "rgb"]
            )
            if is_gray:
                cmd.extend(["-vf", "setparams=colorspace=bt709:range=full"])
        return tuple(cmd)

    # 保留质量 75 及以上的映射；低质量段平滑覆盖到 CRF 63，不再大段饱和。
    if lossless:
        crf = 0
    elif quality < 75:
        crf = round(63 - (quality - 1) * 28 / 74)
    else:
        crf = int((100 - quality) * 0.76 + 16)
    # SVT 的 lp 是并行等级而非线程数；批量多进程采用最低并行等级。
    svt_params = "tune=0:lp=1" + ("" if is_anim else ":avif=1")
    if is_anim:
        # APNG 的高精度时间基不是帧率；只设置编码器名义帧率，不重采样时间戳。
        numerator, denominator = frame_rate or (25, 1)
        if numerator > 240 * denominator:
            numerator, denominator = 240, 1
        svt_params += f":fps-num={numerator}:fps-denom={denominator}"
    if lossless:
        svt_params += ":lossless=1"
    return (
        "-c:v",
        "libsvtav1",
        "-preset",
        "8" if lossless else "6",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p10le",
        "-svtav1-params",
        svt_params,
    )


@lru_cache(maxsize=32)
def _opts_webp(
    quality: int,
    lossless: bool,
    is_anim: bool,
    compression_level: int,
    preset: str,
) -> tuple[str, ...]:
    cmd = [
        "-c:v",
        "libwebp_anim" if is_anim else "libwebp",
        "-compression_level",
        str(compression_level),
        "-preset",
        "none" if lossless or preset == "default" else preset,
    ]
    if lossless:
        # 无损时 quality 表示压缩努力，不能把图像质量滑条用于此处。
        cmd.extend(["-lossless", "1", "-quality", "75", "-pix_fmt", "bgra"])
    else:
        cmd.extend(["-quality", str(quality)])
    return tuple(cmd)


@lru_cache(maxsize=32)
def _opts_jxl(
    quality: int,
    lossless: bool,
    is_anim: bool,
    is_gray: bool,
    bit_depth: int | None,
    has_alpha: bool,
) -> tuple[str, ...]:
    distance = 0.0 if lossless else max(0.0, (100 - quality) / 10.0)
    cmd = [
        "-c:v",
        "libjxl_anim" if is_anim else "libjxl",
        "-effort",
        "7",
        "-distance",
        f"{distance:.1f}",
        "-threads:v",
        "1",
    ]
    if is_anim:
        cmd.extend(["-f", "image2pipe"])
    if bit_depth is not None and bit_depth <= 16:
        high_depth = bit_depth > 8
        if is_gray:
            pix_fmt = (
                ("ya16le" if high_depth else "ya8")
                if has_alpha
                else ("gray16le" if high_depth else "gray")
            )
        else:
            pix_fmt = (
                ("rgba64le" if high_depth else "rgba")
                if has_alpha
                else ("rgb48le" if high_depth else "rgb24")
            )
        cmd.extend(["-pix_fmt", pix_fmt])
    return tuple(cmd)


class CommandGenerator:
    def __init__(
        self,
        format_name: str,
        quality: int,
        lossless: bool,
        custom_params: str = "",
        custom_ext: str = "",
        *,
        webp_compression_level: int = 4,
        webp_preset: str = "drawing",
    ):
        self.raw_format = format_name.lower()
        self.base_fmt = self.raw_format.split(" ")[0]
        self.quality = quality
        self.lossless = lossless
        self.custom_params = custom_params
        self.custom_ext = custom_ext
        self.is_lossless = not custom_ext and (lossless or quality >= 100)
        if not custom_ext and self.base_fmt not in {"avif", "webp", "jxl"}:
            raise ValueError("format: 不支持的图片格式")
        if (
            type(webp_compression_level) is not int
            or not 0 <= webp_compression_level <= 6
        ):
            raise ValueError("webp_compression_level: 必须是 0–6 的整数")
        if webp_preset not in {
            "default",
            "drawing",
            "picture",
            "photo",
            "icon",
            "text",
        }:
            raise ValueError("webp_preset: 不支持的 WebP 预设")
        if (
            not custom_ext
            and self.base_fmt == "webp"
            and not self.is_lossless
            and webp_preset != "default"
            and webp_compression_level != 4
        ):
            raise ValueError(
                "webp_compression_level: WebP 图像预设固定使用压缩等级 4；"
                "自定义压缩等级请选择通用预设（default）。"
            )
        self.webp_compression_level = webp_compression_level
        self.webp_preset = webp_preset
        self.ffmpeg_bin = self._find_ffmpeg()
        if not self.ffmpeg_bin:
            raise FileNotFoundError("未找到 FFmpeg，请确保已正确安装并配置环境变量。")

        ext_map = {"avif": ".avif", "webp": ".webp", "jxl": ".jxl"}
        self._default_ext = ext_map.get(self.base_fmt, "")

        self._common_head = [
            self.ffmpeg_bin,
            "-hide_banner",
            "-y",
            "-nostdin",
            "-nostats",
            "-loglevel",
            "warning",
            "-filter_threads",
            "1",
            "-threads:v",
            "1",
        ]

    def get_ext(self) -> str:
        return self.custom_ext if self.custom_ext else self._default_ext

    def output_bit_depth(self, source_bit_depth: int | None) -> int | None:
        """返回内置预设实际采用的位深；高级命令不推断或改写。"""
        if self.custom_ext:
            return None
        if self.base_fmt == "webp":
            return 8
        if self.base_fmt == "avif":
            if "aom" not in self.raw_format:
                return 10
            if source_bit_depth is None:
                return None if self.is_lossless else 10
            if self.is_lossless and source_bit_depth <= 8:
                return 8
            return 10 if source_bit_depth <= 10 else 12
        if source_bit_depth is None:
            return None
        return 8 if source_bit_depth <= 8 else 16

    def generate(
        self,
        src: Path,
        dst: Path,
        is_anim: bool,
        is_gray: bool,
        *,
        bit_depth: int | None = None,
        has_alpha: bool = False,
        frame_rate: tuple[int, int] | None = None,
        last_frame_duration: float | None = None,
    ) -> list[str]:
        if self.custom_ext:
            encoding_opts = shlex.split(self.custom_params)
        else:
            if self.is_lossless and (bit_depth is None or bit_depth < 1):
                raise EncodingValidationError(
                    "无法确认源图像位深，不能保证目标采样无损。"
                )
            target_depth = self.output_bit_depth(bit_depth)
            if self.base_fmt == "webp":
                encoding_opts = list(
                    _opts_webp(
                        self.quality,
                        self.is_lossless,
                        is_anim,
                        self.webp_compression_level,
                        self.webp_preset,
                    )
                )
            elif self.base_fmt == "jxl":
                encoding_opts = list(
                    _opts_jxl(
                        self.quality,
                        self.is_lossless,
                        is_anim,
                        is_gray and not is_anim,
                        target_depth,
                        has_alpha,
                    )
                )
            else:
                encoding_opts = list(
                    _opts_avif(
                        self.quality,
                        self.is_lossless,
                        self.raw_format,
                        is_anim,
                        is_gray and not is_anim,
                        target_depth,
                        frame_rate,
                    )
                )
                if has_alpha:
                    alpha_opts = _opts_avif(
                        self.quality, True, "avif (aom)", is_anim, True, target_depth
                    )
                    streams = (encoding_opts, alpha_opts)
                    encoding_opts = ["-map", "0:v:0", "-map", "0:v:0"]
                    for stream_index, options in enumerate(streams):
                        for index in range(0, len(options), 2):
                            option, value = options[index], options[index + 1]
                            if stream_index == 1 and option == "-vf":
                                value = alpha_extract_filter(bit_depth) + "," + value
                            encoding_opts.extend(
                                [_video_option(option, stream_index), value]
                            )
            if is_anim:
                if self.base_fmt == "avif":
                    # 不能让编码器按猜测帧率量化可变帧率动画的 PTS。
                    encoding_opts.extend(["-enc_time_base:v", "demux"])
                if self.base_fmt == "avif" and "aom" not in self.raw_format:
                    # SVT 不传回末包时长；保留中间帧 PTS 差和来源末帧时长。
                    if last_frame_duration is None:
                        numerator, denominator = frame_rate or (25, 1)
                        last_frame_duration = denominator / numerator
                    encoding_opts.extend(
                        [
                            "-bsf:v:0",
                            "setts=duration='if(gt(NEXT_PTS,PTS),NEXT_PTS-PTS,"
                            f"{last_frame_duration:.12f}/TB)'",
                        ]
                    )
                encoding_opts.extend(["-fps_mode", "passthrough"])

        if not is_anim:
            encoding_opts.extend(["-frames:v", "1"])

        return [
            *self._common_head,
            "-i",
            str(src),
            "-an",
            "-sn",
            *encoding_opts,
            str(dst),
        ]

    def _find_ffmpeg(self) -> str | None:
        if path_in_env := shutil.which("ffmpeg"):
            return path_in_env

        if getattr(sys, "frozen", False):
            base_path = Path(sys._MEIPASS) / "koma"  # type: ignore
        else:
            base_path = Path(__file__).parent.parent

        local_ffmpeg = base_path / "resources" / "ffmpeg" / "ffmpeg.exe"
        if local_ffmpeg.exists():
            return str(local_ffmpeg)

        return None
