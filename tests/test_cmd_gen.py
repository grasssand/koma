from pathlib import Path
from unittest.mock import patch

import pytest

from koma.core.command_generator import CommandGenerator


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    with patch("shutil.which", return_value="/usr/bin/ffmpeg"):
        yield


def test_no_ffmpeg_error():
    """测试未找到 FFmpeg 时的报错"""
    with (
        patch("shutil.which", return_value=None),
        patch("pathlib.Path.exists", return_value=False),
        pytest.raises(FileNotFoundError, match="未找到 FFmpeg"),
    ):
        CommandGenerator("avif", 75, False)


def test_avif_svt_normal():
    """测试 AVIF (SVT) 有损"""
    gen = CommandGenerator("avif (svt)", 75, False)
    cmd = gen.generate(Path("in.png"), Path("out.avif"), is_anim=False, is_gray=False)
    cmd_str = " ".join(cmd)

    assert "-c:v libsvtav1" in cmd_str
    assert "-crf 35" in cmd_str


@pytest.mark.parametrize("format_name", ["avif (svt)", "avif (aom)"])
@pytest.mark.parametrize(("quality", "lossless"), [(75, True), (100, False)])
def test_avif_retains_native_lossless_modes(format_name, quality, lossless):
    """AV1 支持无损；应修正预处理，而不是禁用此选项。"""
    gen = CommandGenerator(format_name, quality, lossless)
    cmd = gen.generate(Path("in.png"), Path("out.avif"), False, False, bit_depth=8)
    assert cmd[cmd.index("-crf") + 1] == "0"
    if "svt" in format_name:
        assert "lossless=1" in cmd[cmd.index("-svtav1-params") + 1]
    else:
        assert cmd[cmd.index("-pix_fmt") + 1] == "gbrp"
        assert cmd[cmd.index("-colorspace") + 1] == "rgb"


def test_avif_aom_normal():
    """测试 AVIF (AOM) 有损"""
    gen = CommandGenerator("avif (aom)", 75, False)
    cmd = gen.generate(Path("in.png"), Path("out.avif"), is_anim=False, is_gray=False)
    cmd_str = " ".join(cmd)

    assert "-c:v libaom-av1" in cmd_str
    assert "-crf 23" in cmd_str
    assert "-cpu-used 6" in cmd_str


def test_webp_lossless_anim():
    """测试 WebP 无损 + 动图"""
    gen = CommandGenerator("webp", 80, True)
    cmd = gen.generate(
        Path("in.gif"), Path("out.webp"), is_anim=True, is_gray=False, bit_depth=8
    )
    cmd_str = " ".join(cmd)

    assert "-c:v libwebp_anim" in cmd_str
    assert "-lossless 1" in cmd_str


def test_webp_lossy_static():
    """测试 WebP 有损 + 静态"""
    gen = CommandGenerator("webp", 60, False)  # Lossless=False
    cmd = gen.generate(Path("in.png"), Path("out.webp"), is_anim=False, is_gray=False)
    cmd_str = " ".join(cmd)

    assert "-c:v libwebp" in cmd_str
    assert "-quality 60" in cmd_str
    assert "-preset drawing" in cmd_str


def test_jxl_normal():
    """测试 JXL 有损"""
    gen = CommandGenerator("jxl", 90, False)
    cmd = gen.generate(Path("in.png"), Path("out.jxl"), is_anim=False, is_gray=False)
    cmd_str = " ".join(cmd)

    assert "-distance 1.0" in cmd_str


def test_custom_params():
    """测试高级参数"""
    gen = CommandGenerator("avif (aom)", 75, False, "", ".png")
    ext = gen.get_ext()
    cmd = gen.generate(Path("in.webp"), Path(f"out{ext}"), is_anim=False, is_gray=False)
    cmd_str = " ".join(cmd)

    assert "libaom" not in cmd_str
    assert ".png" in cmd_str


@pytest.mark.parametrize("format_name", ["avif (svt)", "avif (aom)"])
@pytest.mark.parametrize("bit_depth", [8, 16])
@pytest.mark.parametrize(
    ("quality", "lossless"), [(75, False), (75, True), (100, False)]
)
@pytest.mark.parametrize("is_gray", [False, True])
def test_avif_alpha_has_independent_monochrome_lossless_stream(
    format_name, bit_depth, quality, lossless, is_gray
):
    gen = CommandGenerator(format_name, quality, lossless)
    cmd = gen.generate(
        Path("透明.png"),
        Path("out.avif"),
        False,
        is_gray,
        bit_depth=bit_depth,
        has_alpha=True,
    )
    assert cmd.count("-map") == 2
    assert cmd[cmd.index("-c:v:0") + 1] == (
        "libsvtav1" if "svt" in format_name else "libaom-av1"
    )
    assert cmd[cmd.index("-c:v:1") + 1] == "libaom-av1"
    depth = gen.output_bit_depth(bit_depth)
    assert cmd[cmd.index("-pix_fmt:v:1") + 1] == (
        "gray" if depth == 8 else f"gray{depth}le"
    )
    assert cmd[cmd.index("-crf:v:1") + 1] == "0"
    source_fmt = "rgba" if bit_depth <= 8 else "rgba64le"
    assert (
        cmd[cmd.index("-filter:v:1") + 1]
        == f"format={source_fmt},alphaextract,setparams=colorspace=bt709:range=full"
    )
    assert "-pix_fmt" not in cmd
    assert cmd[cmd.index("-threads:v:1") + 1] == "1"


@pytest.mark.parametrize(
    ("format_name", "expected"),
    [("avif (svt)", "yuv420p10le"), ("avif (aom)", "gray10le")],
)
def test_avif_gray_uses_supported_encoder_format(format_name, expected):
    cmd = CommandGenerator(format_name, 75, False).generate(
        Path("灰度.png"), Path("out.avif"), False, True, bit_depth=8
    )
    assert cmd[cmd.index("-pix_fmt") + 1] == expected


@pytest.mark.parametrize(
    ("bit_depth", "is_gray", "has_alpha", "expected"),
    [
        (8, True, False, "gray"),
        (16, True, False, "gray16le"),
        (8, True, True, "ya8"),
        (16, True, True, "ya16le"),
        (8, False, False, "rgb24"),
        (16, False, False, "rgb48le"),
        (8, False, True, "rgba"),
        (16, False, True, "rgba64le"),
    ],
)
def test_jxl_preserves_depth_and_alpha(bit_depth, is_gray, has_alpha, expected):
    cmd = CommandGenerator("jxl", 75, True).generate(
        Path("原图.png"),
        Path("out.jxl"),
        False,
        is_gray,
        bit_depth=bit_depth,
        has_alpha=has_alpha,
    )
    assert cmd[cmd.index("-pix_fmt") + 1] == expected
    assert cmd[cmd.index("-distance") + 1] == "0.0"


@pytest.mark.parametrize("format_name", ["jxl", "webp"])
@pytest.mark.parametrize("bit_depth", [None, 0])
def test_lossless_rejects_unknown_or_invalid_depth(format_name, bit_depth):
    gen = CommandGenerator(format_name, 75, True)
    with pytest.raises(ValueError, match="位深"):
        gen.generate(Path("in.png"), Path("out"), False, False, bit_depth=bit_depth)


def test_webp_lossless_reduces_16_bit_to_8_bit_samples():
    gen = CommandGenerator("webp", 75, True)
    cmd = gen.generate(Path("16位.png"), Path("out.webp"), False, True, bit_depth=16)
    assert gen.output_bit_depth(16) == 8
    assert cmd[cmd.index("-pix_fmt") + 1] == "bgra"
    assert cmd[cmd.index("-lossless") + 1] == "1"


@pytest.mark.parametrize("format_name", ["jxl", "webp"])
def test_quality_100_uses_same_lossless_depth_guards(format_name):
    gen = CommandGenerator(format_name, 100, False)
    with pytest.raises(ValueError, match="位深"):
        gen.generate(Path("in.png"), Path("out"), False, False)


def test_webp_lossless_explicitly_keeps_rgb_and_alpha():
    cmd = CommandGenerator("webp", 75, True).generate(
        Path("in.png"), Path("out.webp"), False, False, bit_depth=8, has_alpha=True
    )
    assert cmd[cmd.index("-pix_fmt") + 1] == "bgra"
    assert cmd[cmd.index("-lossless") + 1] == "1"


@pytest.mark.parametrize(
    ("level", "preset"),
    [(0, "default"), (4, "default"), (6, "default"), (4, "drawing")],
)
def test_webp_optional_compression(level, preset):
    cmd = CommandGenerator(
        "webp", 75, False, webp_compression_level=level, webp_preset=preset
    ).generate(Path("in.png"), Path("out.webp"), False, False, bit_depth=8)
    assert cmd[cmd.index("-compression_level") + 1] == str(level)
    assert cmd[cmd.index("-preset") + 1] == ("none" if preset == "default" else preset)


@pytest.mark.parametrize("level", [0, 6])
def test_webp_preset_rejects_a_compression_level_it_would_override(level):
    with pytest.raises(ValueError, match="固定使用压缩等级 4"):
        CommandGenerator(
            "webp", 75, False, webp_compression_level=level, webp_preset="drawing"
        )


@pytest.mark.parametrize(("quality", "lossless"), [(75, True), (100, False)])
def test_webp_lossless_does_not_let_preset_override_lossless_or_compression(
    quality, lossless
):
    cmd = CommandGenerator(
        "webp", quality, lossless, webp_compression_level=6, webp_preset="drawing"
    ).generate(Path("in.png"), Path("out.webp"), False, False, bit_depth=8)
    assert cmd[cmd.index("-preset") + 1] == "none"
    assert cmd[cmd.index("-compression_level") + 1] == "6"
    assert cmd[cmd.index("-lossless") + 1] == "1"


@pytest.mark.parametrize("level", [-1, 7, True, 1.5])
def test_webp_rejects_invalid_compression(level):
    with pytest.raises(ValueError, match="webp_compression_level"):
        CommandGenerator("webp", 75, False, webp_compression_level=level)


def test_webp_rejects_invalid_preset():
    with pytest.raises(ValueError, match="webp_preset"):
        CommandGenerator("webp", 75, False, webp_preset="unknown")


@pytest.mark.parametrize("format_name", ["jxl", "avif (aom)"])
def test_batch_encoder_and_decoder_threads_are_bounded(format_name):
    cmd = CommandGenerator(format_name, 75, False).generate(
        Path("in.png"), Path("out"), False, False, bit_depth=8
    )
    input_index = cmd.index("-i")
    assert cmd[:input_index][cmd[:input_index].index("-threads:v") + 1] == "1"
    output = cmd[input_index + 2 :]
    assert output[output.index("-threads:v") + 1] == "1"
    assert "-nostdin" in cmd and "-nostats" in cmd


def test_svt_parallelism_is_lowest_level_not_a_claimed_thread_count():
    cmd = CommandGenerator("avif (svt)", 75, False).generate(
        Path("in.png"), Path("out.avif"), False, False
    )
    assert cmd[cmd.index("-svtav1-params") + 1] == "tune=0:lp=1:avif=1"


@pytest.mark.parametrize(
    ("quality", "expected"), [(1, 63), (38, 49), (75, 35), (99, 16)]
)
def test_svt_quality_covers_low_range_without_changing_default(quality, expected):
    cmd = CommandGenerator("avif (svt)", quality, False).generate(
        Path("in.png"), Path("out.avif"), False, False
    )
    assert cmd[cmd.index("-crf") + 1] == str(expected)


def test_svt_quality_mapping_is_monotonic():
    previous = 64
    for quality in range(1, 100):
        cmd = CommandGenerator("avif (svt)", quality, False).generate(
            Path("in.png"), Path("out.avif"), False, False
        )
        crf = int(cmd[cmd.index("-crf") + 1])
        assert 0 <= crf <= previous
        previous = crf


def test_animated_jxl_does_not_discard_color_based_on_first_frame():
    cmd = CommandGenerator("jxl", 75, True).generate(
        Path("彩色动画.png"),
        Path("out.jxl"),
        True,
        True,
        bit_depth=8,
        has_alpha=True,
    )
    assert cmd[cmd.index("-c:v") + 1] == "libjxl_anim"
    assert cmd[cmd.index("-f") + 1] == "image2pipe"
    assert cmd[cmd.index("-pix_fmt") + 1] == "rgba"
    assert cmd[cmd.index("-fps_mode") + 1] == "passthrough"
    assert "-frames:v" not in cmd


def test_custom_encoder_keeps_user_control_over_threads_and_lossless():
    gen = CommandGenerator(
        "avif (svt)", 100, True, "-c:v libwebp -lossless 1 -threads 3", ".webp"
    )
    cmd = gen.generate(
        Path("in.png"), Path("out.webp"), False, False, bit_depth=16, has_alpha=True
    )
    output = cmd[cmd.index("-i") + 2 :]
    assert output[output.index("-threads") + 1] == "3"
    assert "-threads:v" not in output
    assert not gen.is_lossless


def test_unknown_builtin_format_is_not_silently_encoded_as_avif():
    with pytest.raises(ValueError, match="不支持的图片格式"):
        CommandGenerator("heic", 75, False)


@pytest.mark.parametrize(
    ("bit_depth", "is_gray", "expected"),
    [
        (8, False, "gbrp"),
        (10, False, "gbrp10le"),
        (12, False, "gbrp12le"),
        (8, True, "gray"),
        (10, True, "gray10le"),
        (12, True, "gray12le"),
    ],
)
def test_aom_lossless_avoids_rgb_to_subsampled_yuv(bit_depth, is_gray, expected):
    cmd = CommandGenerator("avif (aom)", 75, True).generate(
        Path("in.png"), Path("out.avif"), False, is_gray, bit_depth=bit_depth
    )
    assert cmd[cmd.index("-pix_fmt") + 1] == expected
    assert cmd[cmd.index("-color_range") + 1] == "pc"
    assert cmd[cmd.index("-crf") + 1] == "0"
    assert cmd[cmd.index("-colorspace") + 1] == ("bt709" if is_gray else "rgb")
    if is_gray:
        assert cmd[cmd.index("-vf") + 1] == "setparams=colorspace=bt709:range=full"
    else:
        assert "-vf" not in cmd


@pytest.mark.parametrize(
    ("format_name", "expected"),
    [("avif (aom)", "gbrp12le"), ("avif (svt)", "yuv420p10le")],
)
def test_av1_lossless_reduces_16_bit_to_supported_samples(format_name, expected):
    cmd = CommandGenerator(format_name, 75, True).generate(
        Path("in.png"), Path("out.avif"), False, False, bit_depth=16
    )
    assert cmd[cmd.index("-pix_fmt") + 1] == expected
    assert cmd[cmd.index("-crf") + 1] == "0"


@pytest.mark.parametrize(
    ("format_name", "expected"),
    [
        ("webp", "bgra"),
        ("jxl", "rgb48le"),
        ("avif (aom)", "gbrp12le"),
        ("avif (svt)", "yuv420p10le"),
    ],
)
def test_32_bit_sources_use_supported_integer_output(format_name, expected):
    cmd = CommandGenerator(format_name, 75, True).generate(
        Path("高位深.tiff"), Path("out"), False, False, bit_depth=32
    )
    assert cmd[cmd.index("-pix_fmt") + 1] == expected


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        (None, "fps-num=25:fps-denom=1"),
        ((25, 2), "fps-num=25:fps-denom=2"),
        ((1000, 1), "fps-num=240:fps-denom=1"),
    ],
)
def test_svt_animation_uses_nominal_rate_without_resampling(rate, expected):
    command = CommandGenerator("avif (svt)", 75, False).generate(
        Path("input.png"),
        Path("output.avif"),
        True,
        False,
        bit_depth=8,
        has_alpha=True,
        frame_rate=rate,
    )
    assert expected in command[command.index("-svtav1-params:v:0") + 1]
    assert command[command.index("-fps_mode") + 1] == "passthrough"
    assert "-r" not in command
