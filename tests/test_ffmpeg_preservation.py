"""使用真实 FFmpeg 验证编码结果；未安装所需编码器时明确跳过。"""

import csv
import shutil
import subprocess
from contextlib import ExitStack

import cv2
import numpy as np
import pytest
from PIL import Image

from koma.config import ConverterConfig
from koma.core.command_generator import CommandGenerator
from koma.core.converter import Converter
from koma.core.image_processor import ImageProcessor
from koma.core.report import write_report
from koma.core.results import Status


@pytest.fixture(scope="module")
def ffmpeg_encoders():
    binary = shutil.which("ffmpeg")
    if binary is None:
        pytest.skip("真实转码需要 FFmpeg")
    result = subprocess.run(
        [binary, "-hide_banner", "-encoders"], check=True, capture_output=True
    )
    return binary, result.stdout.decode("utf-8", errors="replace")


def _require_encoder(ffmpeg_encoders, name):
    binary, encoders = ffmpeg_encoders
    if name not in encoders:
        pytest.skip(f"FFmpeg 未编译 {name}")
    return binary


def _source(tmp_path, kind):
    source = tmp_path / "漫画 原图.png"
    values = np.arange(64 * 96, dtype=np.uint16).reshape(64, 96)
    gray = (
        (values * 37).astype(np.uint16)
        if "16" in kind
        else (values % 256).astype(np.uint8)
    )
    if kind.startswith("gray"):
        pixels = gray
    else:
        pixels = np.stack((gray, gray // 2, gray // 3 + 11), axis=-1)
        if kind.startswith("rgba"):
            alpha = np.full_like(gray, 128 if gray.dtype == np.uint8 else 32768)
            pixels = np.dstack((pixels, alpha))
    ok, encoded = cv2.imencode(".png", pixels)
    assert ok
    source.write_bytes(encoded.tobytes())
    return source


@pytest.mark.parametrize(
    ("format_name", "kind", "encoder", "quality", "lossless"),
    [
        ("jxl", "gray8", "libjxl", 75, True),
        ("jxl", "gray16", "libjxl", 100, False),
        ("jxl", "rgb8", "libjxl", 100, False),
        ("jxl", "rgb16", "libjxl", 75, True),
        ("jxl", "rgba8", "libjxl", 75, True),
        ("jxl", "rgba16", "libjxl", 100, False),
        ("webp", "gray8", "libwebp", 75, True),
        ("webp", "rgb8", "libwebp", 100, False),
        ("webp", "rgba8", "libwebp", 75, True),
    ],
)
def test_real_lossless_preserves_decoded_pixels(
    tmp_path,
    scanner_config,
    ffmpeg_encoders,
    monkeypatch,
    format_name,
    kind,
    encoder,
    quality,
    lossless,
):
    binary = _require_encoder(ffmpeg_encoders, encoder)
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = _source(tmp_path, kind)
    before = source.read_bytes()
    processor = ImageProcessor(scanner_config)
    converter = Converter(
        tmp_path,
        tmp_path / "out",
        ConverterConfig(format=format_name, quality=quality, lossless=lossless),
        processor,
    )
    result = converter._convert_worker(source)
    assert result.status in {Status.SUCCEEDED, Status.SIZE_INCREASED}, result.error
    assert source.read_bytes() == before
    decoded = cv2.imdecode(
        np.fromfile(str(result.output_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED
    )
    if decoded is not None:
        original = cv2.imdecode(
            np.fromfile(str(source), dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )
        assert decoded.dtype == original.dtype
        if original.ndim == 2 and decoded.ndim == 3:
            original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
        assert np.array_equal(decoded, original)
    else:
        # OpenCV 并非所有构建都含 JXL 解码器，仍通过 FFmpeg 独立比较逐帧摘要。
        bit_depth = processor.analyze(source).bit_depth
        pix_fmt = "rgba64le" if bit_depth > 8 else "rgba"
        assert converter._pixel_fingerprints(
            source, pix_fmt, None
        ) == converter._pixel_fingerprints(result.output_path, pix_fmt, None)
    assert not list((tmp_path / "out").glob(".koma-*"))


@pytest.mark.parametrize("format_name", ["avif (svt)", "avif (aom)"])
@pytest.mark.parametrize("kind", ["gray8", "rgb8"])
def test_real_avif_uses_supported_pixel_format(
    tmp_path, scanner_config, ffmpeg_encoders, monkeypatch, format_name, kind
):
    encoder = "libsvtav1" if "svt" in format_name else "libaom-av1"
    binary = _require_encoder(ffmpeg_encoders, encoder)
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = _source(tmp_path, kind)
    before = source.read_bytes()
    converter = Converter(
        tmp_path,
        tmp_path / "out",
        ConverterConfig(format=format_name),
        ImageProcessor(scanner_config),
    )
    result = converter._convert_worker(source)
    assert result.status in {Status.SUCCEEDED, Status.SIZE_INCREASED}, result.error
    assert source.read_bytes() == before
    dimensions, frames = converter._pixel_fingerprints(result.output_path, "rgba", None)
    assert dimensions == (96, 64)
    assert len(frames) == 1


@pytest.mark.parametrize(
    ("level", "preset", "lossless"),
    [(0, "default", False), (6, "drawing", True)],
)
def test_real_webp_optional_presets(
    tmp_path, scanner_config, ffmpeg_encoders, monkeypatch, level, preset, lossless
):
    binary = _require_encoder(ffmpeg_encoders, "libwebp")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = _source(tmp_path, "rgb8")
    converter = Converter(
        tmp_path,
        tmp_path / "out",
        ConverterConfig(
            format="webp",
            lossless=lossless,
            webp_compression_level=level,
            webp_preset=preset,
        ),
        ImageProcessor(scanner_config),
    )
    result = converter._convert_worker(source)
    assert result.status in {Status.SUCCEEDED, Status.SIZE_INCREASED}, result.error
    with Image.open(result.output_path) as image:
        assert image.size == (96, 64)
        if lossless:
            with Image.open(source) as original:
                assert (
                    image.convert("RGB").tobytes() == original.convert("RGB").tobytes()
                )


@pytest.mark.parametrize(
    ("format_name", "encoder"), [("jxl", "libjxl_anim"), ("webp", "libwebp_anim")]
)
@pytest.mark.parametrize("noisy", [False, True])
def test_real_lossless_animation_keeps_gray_then_color_frames(
    tmp_path, scanner_config, ffmpeg_encoders, monkeypatch, format_name, encoder, noisy
):
    binary = _require_encoder(ffmpeg_encoders, encoder)
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = tmp_path / "动画 原图.gif"
    if noisy:
        rng = np.random.default_rng(7)
        first = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
        second = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
    else:
        first = Image.new("RGB", (64, 64), (100, 100, 100))
        second = Image.new("RGB", (64, 64), (20, 40, 60))
    with first, second:
        first.save(
            source, save_all=True, append_images=[second], duration=[80, 160], loop=0
        )
    before = source.read_bytes()
    converter = Converter(
        tmp_path,
        tmp_path / "out",
        ConverterConfig(format=format_name, lossless=True),
        ImageProcessor(scanner_config),
    )
    result = converter._convert_worker(source)
    assert result.status in {Status.SUCCEEDED, Status.SIZE_INCREASED}, result.error
    assert source.read_bytes() == before
    if format_name == "webp":
        with Image.open(result.output_path) as image, Image.open(source) as original:
            assert image.n_frames == original.n_frames == 2
            for index in range(2):
                image.seek(index)
                original.seek(index)
                assert (
                    image.convert("RGBA").tobytes()
                    == original.convert("RGBA").tobytes()
                )
    else:
        _, frames = converter._pixel_fingerprints(
            result.output_path, "rgba", None, is_animated=True
        )
        assert len(frames) == 2


def test_real_hidden_transparent_color_is_preserved_or_output_rejected(
    tmp_path, scanner_config, ffmpeg_encoders, monkeypatch
):
    binary = _require_encoder(ffmpeg_encoders, "libwebp")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = tmp_path / "隐藏颜色.png"
    with Image.new("RGBA", (64, 64), (17, 31, 53, 0)) as image:
        image.putpixel((0, 0), (20, 40, 60, 255))
        image.save(source)
    before = source.read_bytes()
    output = tmp_path / "out"
    output.mkdir()
    target = output / "隐藏颜色.webp"
    target.write_bytes(b"previous")
    converter = Converter(
        tmp_path,
        output,
        ConverterConfig(format="webp", lossless=True),
        ImageProcessor(scanner_config),
    )
    result = converter._convert_worker(source)
    assert source.read_bytes() == before
    if result.status == Status.FAILED:
        assert "无损校验失败" in result.error
        assert target.read_bytes() == b"previous"
    else:
        assert result.status in {Status.SUCCEEDED, Status.SIZE_INCREASED}
        with Image.open(source) as original, Image.open(target) as converted:
            assert (
                original.convert("RGBA").tobytes()
                == converted.convert("RGBA").tobytes()
            )
    assert not list(output.glob(".koma-*"))


@pytest.mark.parametrize(
    ("format_name", "kind", "lossless"),
    [("webp", "rgba16", True), ("avif (svt)", "rgba8", False)],
)
def test_codec_failure_leaves_high_depth_source_and_previous_output_untouched(
    tmp_path, scanner_config, monkeypatch, format_name, kind, lossless
):
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    source = _source(tmp_path, kind)
    before = source.read_bytes()
    output = tmp_path / "out"
    output.mkdir()
    extension = ".webp" if format_name == "webp" else ".avif"
    target = output / (source.stem + extension)
    target.write_bytes(b"previous")
    converter = Converter(
        tmp_path,
        output,
        ConverterConfig(format=format_name, lossless=lossless),
        ImageProcessor(scanner_config),
    )

    def failing_command(args, **_kwargs):
        raise subprocess.CalledProcessError(1, args, stderr=b"encoder unavailable")

    monkeypatch.setattr("koma.core.converter.subprocess.run", failing_command)
    result = converter._convert_worker(source)
    assert result.status == Status.FAILED
    assert "encoder unavailable" in result.error
    assert source.read_bytes() == before
    assert target.read_bytes() == b"previous"
    assert list(output.iterdir()) == [target]


@pytest.mark.parametrize("format_name", ["avif (aom)", "avif (svt)"])
@pytest.mark.parametrize("kind", ["gray8", "rgb8"])
def test_real_av1_native_lossless(
    tmp_path, scanner_config, ffmpeg_encoders, monkeypatch, format_name, kind
):
    encoder = "libaom-av1" if "aom" in format_name else "libsvtav1"
    binary = _require_encoder(ffmpeg_encoders, encoder)
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = _source(tmp_path, kind)
    before = source.read_bytes()
    converter = Converter(
        tmp_path,
        tmp_path / "out",
        ConverterConfig(format=format_name, lossless=True),
        ImageProcessor(scanner_config),
    )
    result = converter._convert_worker(source)
    assert source.read_bytes() == before
    if (
        "svt" in format_name
        and "lossless coding is not supported by this build" in result.error.lower()
    ):
        assert result.status == Status.FAILED
        assert not list((tmp_path / "out").glob("*.avif"))
        pytest.skip("本机 SVT 编译时没有启用无损支持，已明确拒绝且未发布产物")
    assert result.status in {Status.SUCCEEDED, Status.SIZE_INCREASED}, result.error
    pix_fmt = "rgba" if "aom" in format_name else "yuv420p10le"
    assert converter._pixel_fingerprints(
        source, pix_fmt, None
    ) == converter._pixel_fingerprints(result.output_path, pix_fmt, None)


@pytest.mark.parametrize(
    ("format_name", "kind", "quality", "lossless"),
    [
        ("webp", "gray16", 75, False),
        ("webp", "rgb16", 75, True),
        ("webp", "rgba16", 100, False),
        ("avif (aom)", "gray16", 100, False),
        ("avif (aom)", "rgb16", 75, False),
        ("avif (aom)", "rgba16", 75, True),
        ("avif (svt)", "gray16", 75, True),
        ("avif (svt)", "rgb16", 100, False),
        ("avif (svt)", "rgba16", 75, False),
    ],
)
def test_real_high_depth_is_converted_with_warning_and_unchanged_csv_schema(
    tmp_path,
    scanner_config,
    ffmpeg_encoders,
    monkeypatch,
    format_name,
    kind,
    quality,
    lossless,
):
    encoder = (
        "libwebp"
        if format_name == "webp"
        else "libaom-av1"
        if "aom" in format_name
        else "libsvtav1"
    )
    binary = _require_encoder(ffmpeg_encoders, encoder)
    if kind == "rgba16" and format_name.startswith("avif"):
        _require_encoder(ffmpeg_encoders, "libaom-av1")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = _source(tmp_path, kind)
    before = source.read_bytes()
    converter = Converter(
        tmp_path,
        tmp_path / "out",
        ConverterConfig(format=format_name, quality=quality, lossless=lossless),
        ImageProcessor(scanner_config),
    )
    result = converter._convert_worker(source)
    assert result.status == Status.WARNING, result.error
    depth = 8 if format_name == "webp" else 12 if "aom" in format_name else 10
    assert f"16→{depth} 位" in result.error
    if lossless or quality == 100:
        assert "无损仅针对降位后的采样" in result.error
    assert source.read_bytes() == before
    assert result.output_path.is_file()
    if kind == "rgba16" and format_name.startswith("avif"):
        alpha_fmt = f"gray{depth}le"
        assert converter._pixel_fingerprints(
            source, alpha_fmt, None, filter_expr="alphaextract"
        ) == converter._pixel_fingerprints(
            result.output_path, alpha_fmt, None, stream_index=1
        )
    elif format_name == "webp":
        with Image.open(result.output_path) as image:
            assert image.size == (96, 64)
            assert ("A" in image.getbands()) == (kind == "rgba16")
    report = write_report(tmp_path / "report.csv", [result])
    with report.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert len(row) == 7
    assert row["状态"] == Status.WARNING.value
    assert row["信息"] == result.error
    assert not list((tmp_path / "out").glob(".koma-*"))


@pytest.mark.parametrize(
    ("format_name", "lossless", "grayscale"),
    [
        ("avif (aom)", False, False),
        ("avif (aom)", True, True),
        ("avif (svt)", False, True),
        ("avif (svt)", True, False),
    ],
)
def test_real_avif_alpha_is_associated_and_preserves_transparent_pixels(
    tmp_path,
    scanner_config,
    ffmpeg_encoders,
    monkeypatch,
    format_name,
    lossless,
    grayscale,
):
    binary = _require_encoder(ffmpeg_encoders, "libaom-av1")
    if "svt" in format_name:
        _require_encoder(ffmpeg_encoders, "libsvtav1")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = tmp_path / "渐变透明.png"
    pixels = np.empty((64, 96, 4), dtype=np.uint8)
    pixels[:, :, :3] = (40, 40, 40) if grayscale else (20, 40, 60)
    pixels[:, :, 3] = np.arange(64 * 96, dtype=np.uint16).reshape(64, 96) % 256
    with Image.fromarray(pixels) as image:
        image.save(source)
    before = source.read_bytes()
    converter = Converter(
        tmp_path,
        tmp_path / "out",
        ConverterConfig(format=format_name, lossless=lossless),
        ImageProcessor(scanner_config),
    )
    result = converter._convert_worker(source)
    assert result.status in {Status.SUCCEEDED, Status.SIZE_INCREASED}, result.error
    with Image.open(source) as original, Image.open(result.output_path) as converted:
        assert converted.mode == "RGBA"
        assert converted.getchannel("A").tobytes() == original.getchannel("A").tobytes()
        if lossless and "aom" in format_name:
            assert converted.tobytes() == original.tobytes()
    assert source.read_bytes() == before


@pytest.mark.parametrize(
    ("format_name", "quality", "lossless", "transparency"),
    [
        pytest.param("avif (aom)", 75, False, b"\xfe", id="aom-single-near-opaque"),
        pytest.param(
            "avif (aom)", 75, True, bytes([0, 64, 128, 254]), id="aom-alpha-table"
        ),
        pytest.param("avif (aom)", 100, False, 0, id="aom-transparent-index"),
        pytest.param("avif (svt)", 100, False, b"\xfe", id="svt-single-near-opaque"),
        pytest.param(
            "avif (svt)", 75, False, bytes([0, 64, 128, 254]), id="svt-alpha-table"
        ),
        pytest.param("avif (svt)", 75, True, 0, id="svt-transparent-index"),
    ],
)
def test_real_palette_png_preserves_alpha_in_avif(
    tmp_path,
    scanner_config,
    ffmpeg_encoders,
    monkeypatch,
    format_name,
    quality,
    lossless,
    transparency,
):
    """覆盖 pal8 的单项 tRNS、透明度表和透明索引，不依赖用户图片。"""
    binary = _require_encoder(ffmpeg_encoders, "libaom-av1")
    if "svt" in format_name:
        _require_encoder(ffmpeg_encoders, "libsvtav1")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = tmp_path / "调色板透明.png"
    indices = (np.arange(64 * 96, dtype=np.uint16) % 5).astype(np.uint8)
    with Image.frombytes("P", (96, 64), indices.tobytes()) as image:
        image.putpalette(
            [
                20,
                40,
                60,
                60,
                40,
                20,
                90,
                120,
                30,
                100,
                150,
                200,
                180,
                30,
                120,
            ]
        )
        image.save(source, transparency=transparency, bits=8)
    before = source.read_bytes(), source.stat().st_mtime_ns
    converter = Converter(
        tmp_path,
        tmp_path / "out",
        ConverterConfig(format=format_name, quality=quality, lossless=lossless),
        ImageProcessor(scanner_config),
    )
    result = converter._convert_worker(source)
    assert result.status in {Status.SUCCEEDED, Status.SIZE_INCREASED}, result.error
    with (
        Image.open(source) as original,
        Image.open(result.output_path) as converted,
        original.convert("RGBA") as rgba,
    ):
        assert converted.mode == "RGBA"
        assert converted.size == rgba.size
        assert converted.getchannel("A").tobytes() == rgba.getchannel("A").tobytes()
        if "aom" in format_name and (lossless or quality == 100):
            assert converted.tobytes() == rgba.tobytes()
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before
    assert not list((tmp_path / "out").glob(".koma-*"))


@pytest.mark.parametrize(
    ("format_name", "has_alpha", "durations"),
    [
        ("avif (aom)", False, (80, 160)),
        ("avif (aom)", True, (40, 120, 200)),
        ("avif (svt)", False, (40, 120, 200)),
        ("avif (svt)", True, (80, 160)),
    ],
)
def test_real_animated_avif_keeps_pixels_and_frame_durations(
    tmp_path,
    scanner_config,
    ffmpeg_encoders,
    monkeypatch,
    format_name,
    has_alpha,
    durations,
):
    binary = _require_encoder(ffmpeg_encoders, "libaom-av1")
    if "svt" in format_name:
        _require_encoder(ffmpeg_encoders, "libsvtav1")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = tmp_path / "透明动画.png"
    with ExitStack() as stack:
        frames = []
        for index in range(len(durations)):
            color = (20 + 20 * index, 40, 60, 64 + 64 * index)
            frames.append(
                stack.enter_context(
                    Image.new(
                        "RGBA" if has_alpha else "RGB",
                        (64, 64),
                        color if has_alpha else color[:3],
                    )
                )
            )
        frames[0].save(
            source,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            disposal=0,
            blend=0,
        )
    before = source.read_bytes()
    converter = Converter(
        tmp_path,
        tmp_path / "out",
        ConverterConfig(format=format_name, lossless=True),
        ImageProcessor(scanner_config),
    )
    result = converter._convert_worker(source)
    assert result.status in {Status.SUCCEEDED, Status.SIZE_INCREASED}, result.error
    if has_alpha:
        alpha_fmt = "gray" if "aom" in format_name else "gray10le"
        expected = converter._pixel_fingerprints(
            source, alpha_fmt, None, filter_expr="alphaextract"
        )
        actual = converter._pixel_fingerprints(
            result.output_path, alpha_fmt, None, stream_index=1, is_animated=True
        )
        assert actual == expected
        assert len(actual[1]) == len(durations)
    assert source.read_bytes() == before
    with Image.open(result.output_path) as image:
        actual_durations = []
        for index in range(image.n_frames):
            image.seek(index)
            image.load()
            actual_durations.append(image.info["duration"])
        assert actual_durations == list(durations)


@pytest.mark.parametrize("format_name", ["webp", "jxl", "avif (aom)", "avif (svt)"])
def test_real_float_32_bit_source_is_reduced_with_warning(
    tmp_path, scanner_config, ffmpeg_encoders, monkeypatch, format_name
):
    encoder = (
        "libwebp"
        if format_name == "webp"
        else "libjxl"
        if format_name == "jxl"
        else "libaom-av1"
        if "aom" in format_name
        else "libsvtav1"
    )
    binary = _require_encoder(ffmpeg_encoders, encoder)
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = tmp_path / "32位灰度.tiff"
    with Image.fromarray(
        np.linspace(0, 1, 64 * 96, dtype=np.float32).reshape(64, 96)
    ) as image:
        image.save(source)
    before = source.read_bytes()
    converter = Converter(
        tmp_path,
        tmp_path / "out",
        ConverterConfig(format=format_name, lossless=True),
        ImageProcessor(scanner_config),
    )
    result = converter._convert_worker(source)
    assert result.status == Status.WARNING, result.error
    depth = {"webp": 8, "jxl": 16, "avif (aom)": 12, "avif (svt)": 10}[format_name]
    assert f"32→{depth} 位" in result.error
    assert "无损仅针对降位后的采样" in result.error
    assert source.read_bytes() == before
    assert result.output_path.is_file()


@pytest.mark.parametrize("format_name", ["webp", "avif (aom)", "avif (svt)"])
def test_real_workflow_publishes_downgraded_image_and_warning_csv(
    tmp_path, global_config, ffmpeg_encoders, monkeypatch, format_name
):
    from koma.core.task import TaskControl
    from koma.core.workflow.model import new_definition, new_node
    from koma.core.workflow.runner import WorkflowRunner

    encoder = (
        "libwebp"
        if format_name == "webp"
        else "libaom-av1"
        if "aom" in format_name
        else "libsvtav1"
    )
    binary = _require_encoder(ffmpeg_encoders, encoder)
    if format_name.startswith("avif"):
        _require_encoder(ffmpeg_encoders, "libaom-av1")
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source_dir = tmp_path / "原图"
    source_dir.mkdir()
    source = _source(source_dir, "rgba16")
    before = source.read_bytes(), source.stat().st_mtime_ns
    global_config.converter.format = format_name
    global_config.converter.lossless = True
    global_config.scanner.enable_ad_scan = False
    global_config.scanner.enable_custom_ad_scan = False
    definition = new_definition("高位深降位", global_config)
    definition.nodes[0].params["path"] = str(source_dir)
    definition.nodes[-1].params["output_dir"] = str(tmp_path / "输出")
    definition.nodes.insert(1, new_node("convert", global_config))
    control = TaskControl("real-workflow", lambda _event: None)
    result = WorkflowRunner(global_config).run(
        definition, control=control, emit=lambda _event: None
    )
    assert result.status == "succeeded", result.issues
    assert result.issues == ()
    extension = ".webp" if format_name == "webp" else ".avif"
    assert (result.output_path / (source.stem + extension)).is_file()
    with result.report_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    row = next(
        row
        for row in rows
        if row["源文件"] == source.as_posix() and row["新文件"].endswith(extension)
    )
    assert row["状态"] == Status.WARNING.value
    assert "位深降低：16→" in row["信息"]
    assert len(row) == 7
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before


@pytest.mark.parametrize("format_name", ["webp", "jxl", "avif (aom)", "avif (svt)"])
def test_real_float_32_bit_multipage_keeps_all_frames(
    tmp_path, scanner_config, ffmpeg_encoders, monkeypatch, format_name
):
    encoder = {
        "webp": "libwebp_anim",
        "jxl": "libjxl_anim",
        "avif (aom)": "libaom-av1",
        "avif (svt)": "libsvtav1",
    }[format_name]
    binary = _require_encoder(ffmpeg_encoders, encoder)
    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: binary)
    source = tmp_path / "32位多页.tiff"
    with (
        Image.fromarray(np.full((64, 96), 0.25, dtype=np.float32)) as first,
        Image.fromarray(np.full((64, 96), 0.75, dtype=np.float32)) as second,
    ):
        first.save(source, save_all=True, append_images=[second])
    before = source.read_bytes()
    converter = Converter(
        tmp_path,
        tmp_path / "out",
        ConverterConfig(format=format_name, lossless=True),
        ImageProcessor(scanner_config),
    )
    result = converter._convert_worker(source)
    assert result.status == Status.WARNING, result.error
    assert "32→" in result.error and "浮点" in result.error
    if format_name == "webp":
        with Image.open(result.output_path) as image:
            assert image.n_frames == 2
            first_pixel = image.convert("RGB").getpixel((0, 0))
            image.seek(1)
            assert image.convert("RGB").getpixel((0, 0)) != first_pixel
    else:
        _dimensions, frames = converter._pixel_fingerprints(
            result.output_path, "rgba64le", None, is_animated=True
        )
        assert len(frames) == 2 and frames[0] != frames[1]
    assert source.read_bytes() == before
