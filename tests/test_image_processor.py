import hashlib
import json
import shutil
from concurrent.futures import CancelledError
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from PIL import Image

import koma.core.image_processor as image_processor_module
from koma.core.image_processor import ImageProcessor


@pytest.fixture
def processor(scanner_config):
    return ImageProcessor(scanner_config)


def _write_qr(path: Path, url: str, size: int = 320) -> None:
    """生成一张真实二维码图片（用 imencode 规避 cv2.imwrite 的非 ASCII 路径问题）"""
    qr = cv2.QRCodeEncoder_create().encode(url)
    qr = cv2.resize(qr, (size, size), interpolation=cv2.INTER_NEAREST)
    qr = cv2.copyMakeBorder(qr, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)
    ok, buf = cv2.imencode(".png", qr)
    assert ok
    path.write_bytes(buf.tobytes())


def _write_encoded(path: Path, extension: str, image: np.ndarray) -> None:
    """用 OpenCV 编码后写入，覆盖 Unicode 路径。"""
    ok, buf = cv2.imencode(extension, image)
    assert ok
    path.write_bytes(buf.tobytes())


def test_analyze_image_color(tmp_path, processor):
    """测试彩色图像识别"""
    img_data = np.zeros((100, 100, 3), dtype=np.uint8)
    img_data[:] = (255, 0, 0)  # Blue
    p = tmp_path / "color.png"
    cv2.imwrite(str(p), img_data)

    info = processor.analyze(p)
    assert info.is_grayscale is False


def test_analyze_strict_grayscale_and_unicode_path(tmp_path, processor):
    """严格逐像素比较颜色通道，不被低饱和度或单像素标记绕过。"""
    output_dir = tmp_path / "图像目录"
    output_dir.mkdir()

    gray = np.full((24, 24, 3), 128, dtype=np.uint8)
    gray_path = output_dir / "严格灰度.png"
    _write_encoded(gray_path, ".png", gray)
    gray_info = processor.analyze(gray_path)
    assert gray_info.is_grayscale is True
    assert gray_info.is_animated is False
    assert gray_info.bit_depth == 8
    assert gray_info.has_alpha is False

    low_saturation = np.full((24, 24, 3), (100, 101, 100), dtype=np.uint8)
    low_saturation_path = output_dir / "低饱和彩色.png"
    _write_encoded(low_saturation_path, ".png", low_saturation)
    low_info = processor.analyze(low_saturation_path)
    assert low_info.is_grayscale is False
    assert low_info.bit_depth == 8

    marked = gray.copy()
    marked[0, 0] = (128, 127, 128)
    marked_path = output_dir / "单像素彩色.png"
    _write_encoded(marked_path, ".png", marked)
    assert processor.analyze(marked_path).is_grayscale is False


@pytest.mark.parametrize(
    ("image", "extension", "expected_depth", "expected_gray"),
    [
        (np.full((12, 12), 200, dtype=np.uint8), ".png", 8, True),
        (np.full((12, 12), 20000, dtype=np.uint16), ".png", 16, True),
        (
            np.full((12, 12, 3), (20000, 20001, 20000), dtype=np.uint16),
            ".png",
            16,
            False,
        ),
        (np.full((12, 12), 20000, dtype=np.uint16), ".tiff", 16, True),
    ],
)
def test_analyze_bit_depth_and_color(
    tmp_path, processor, image, extension, expected_depth, expected_gray
):
    path = tmp_path / f"depth{extension}"
    _write_encoded(path, extension, image)

    info = processor.analyze(path)
    assert info.bit_depth == expected_depth
    assert info.is_grayscale is expected_gray


def test_analyze_rgba_la_and_palette_transparency(tmp_path, processor):
    rgba = np.full((8, 8, 4), (140, 140, 140, 127), dtype=np.uint8)
    rgba_path = tmp_path / "rgba.png"
    _write_encoded(rgba_path, ".png", rgba)
    rgba_info = processor.analyze(rgba_path)
    assert rgba_info.is_grayscale is True
    assert rgba_info.bit_depth == 8
    assert rgba_info.has_alpha is True

    la = Image.new("LA", (8, 8), (140, 127))
    la_path = tmp_path / "la.png"
    la.save(la_path)
    la_info = processor.analyze(la_path)
    assert la_info.is_grayscale is True
    assert la_info.bit_depth == 8
    assert la_info.has_alpha is True

    palette = Image.new("P", (8, 8), 1)
    palette.putpalette([0, 0, 0, 255, 255, 255] + [0] * (256 * 3 - 6))
    palette.info["transparency"] = 0
    palette_path = tmp_path / "palette-transparent.png"
    palette.save(palette_path)
    palette_info = processor.analyze(palette_path)
    assert palette_info.is_grayscale is True
    assert palette_info.bit_depth == 8
    assert palette_info.has_alpha is True


def test_analyze_animation_keeps_metadata_but_not_first_frame_grayscale(
    tmp_path, processor
):
    first = Image.new("L", (8, 8), 0)
    second = Image.new("L", (8, 8), 255)
    path = tmp_path / "animated.gif"
    first.save(path, save_all=True, append_images=[second], duration=20, loop=0)

    info = processor.analyze(path)
    assert info.is_animated is True
    assert info.is_grayscale is False
    assert info.bit_depth == 8
    assert info.has_alpha is False


def test_analyze_damaged_and_missing_files_return_unknown_metadata(tmp_path, processor):
    damaged = tmp_path / "damaged.png"
    damaged.write_bytes(b"not an image")

    assert processor.analyze(damaged) == processor.analyze(tmp_path / "missing.png")
    assert processor.analyze(damaged).bit_depth is None
    assert processor.analyze(damaged).has_alpha is False


def test_ad_detection_logic(tmp_path, processor):
    """测试二维码广告检测逻辑"""
    processor._qr_detector = MagicMock()
    processor._qr_engine_type = "STANDARD"
    processor._qr_detector.detectAndDecodeMulti.return_value = (False, (), None, ())

    # 模拟检测到一个广告链接
    processor._qr_detector.detectAndDecode.return_value = (
        "http://spam.com",
        None,
        None,
    )

    p = tmp_path / "spam.jpg"
    p.touch()

    processor.config.enable_ad_scan = True

    with (
        patch("koma.core.image_processor.np.fromfile"),
        patch("koma.core.image_processor.cv2.imdecode") as m_decode,
    ):
        # 返回一个非 None 的伪造图片对象
        m_decode.return_value = np.zeros((10, 10), dtype=np.uint8)

        is_ad = processor.has_ad_qrcode(p)
        assert is_ad is True


def test_ad_whitelist_pass(tmp_path, processor):
    """测试白名单通过"""
    processor._qr_detector = MagicMock()
    processor._qr_engine_type = "STANDARD"
    processor._qr_detector.detectAndDecodeMulti.return_value = (False, (), None, ())
    # 临时修改配置里的白名单
    processor.config.qr_whitelist = ["pixiv.net"]
    processor.config.enable_ad_scan = True

    processor._qr_detector.detectAndDecode.return_value = (
        "https://pixiv.net/artworks/123",
        None,
        None,
    )

    p = tmp_path / "safe.jpg"
    p.touch()

    with (
        patch("koma.core.image_processor.np.fromfile"),
        patch(
            "koma.core.image_processor.cv2.imdecode", return_value=np.zeros((10, 10))
        ),
    ):
        is_ad = processor.has_ad_qrcode(p)
        assert is_ad is False


@pytest.mark.parametrize(
    "extraction_name",
    [None, "解包资源", "café"],
    ids=["source", "frozen", "frozen_latin"],
)
def test_qr_models_load_lazily_with_real_source_and_frozen_paths(
    tmp_path, scanner_config, monkeypatch, extraction_name
):
    """实际解码并核实两个 ONNX 参数，不能只凭 WeChat 类名声称启用 NN。"""
    source_dir = (
        Path(image_processor_module.__file__).resolve().parents[1]
        / "resources"
        / "onnx"
        / "wechat_qr"
    )
    model_dir = source_dir
    frozen = extraction_name is not None
    if frozen:
        extraction_root = tmp_path / extraction_name
        model_dir = extraction_root / "koma" / "resources" / "onnx" / "wechat_qr"
        model_dir.mkdir(parents=True)
        for name in ("detect_2026april.onnx", "sr_2026april.onnx"):
            shutil.copyfile(source_dir / name, model_dir / name)
        monkeypatch.setattr(
            image_processor_module.sys, "_MEIPASS", str(extraction_root), raising=False
        )
    monkeypatch.setattr(image_processor_module.sys, "frozen", frozen, raising=False)
    paths = (model_dir / "detect_2026april.onnx", model_dir / "sr_2026april.onnx")
    image = tmp_path / "真实模型接线.png"
    _write_qr(image, "https://ads.example.com/promo")

    native_constructor = cv2.wechat_qrcode_WeChatQRCode
    loaded_paths = []

    def load(**arguments):
        for source, name in zip(
            paths, ("detector_model_path", "super_resolution_model_path"), strict=True
        ):
            value = arguments[name]
            supplied = Path(value.decode("mbcs") if isinstance(value, bytes) else value)
            assert supplied.read_bytes() == source.read_bytes()
            loaded_paths.append(supplied)
        return native_constructor(**arguments)

    with patch(
        "koma.core.image_processor.cv2.wechat_qrcode_WeChatQRCode",
        side_effect=load,
    ) as constructor:
        processor = ImageProcessor(scanner_config)
        constructor.assert_not_called()
        assert processor._qr_model_paths() == paths
        assert processor.has_ad_qrcode(image) is True
        assert processor._qr_engine_type == "WECHAT"
        assert processor._get_qr_detector() is processor._qr_detector
        assert processor._qr_decode_detector is None
        assert processor._qr_standard_detector is None
        assert constructor.call_count == 1
    for source, loaded in zip(paths, loaded_paths, strict=True):
        if loaded != source:
            assert not loaded.exists()


@pytest.fixture(params=["temp", "临时缓存"], ids=["native_temp", "unicode_temp"])
def legacy_qr_paths(tmp_path, processor, monkeypatch, request):
    """在真实模型前模拟 CP1252 边界，覆盖 Unicode 临时根的系统目录回退。"""
    model_dir = tmp_path / "模型"
    model_dir.mkdir()
    paths = tuple(model_dir / source.name for source in processor._qr_model_paths())
    for source, destination in zip(processor._qr_model_paths(), paths, strict=True):
        shutil.copyfile(source, destination)
    temporary = tmp_path / request.param
    temporary.mkdir()
    system_temporary = tmp_path / "Windows" / "Temp"
    system_temporary.mkdir(parents=True)
    monkeypatch.setattr(processor, "_qr_model_paths", lambda: paths)
    monkeypatch.setattr(
        ImageProcessor,
        "_qr_native_path",
        staticmethod(lambda path: str(path).encode("cp1252")),
    )
    monkeypatch.setattr(image_processor_module.tempfile, "tempdir", str(temporary))
    monkeypatch.setenv("SYSTEMROOT", str(system_temporary.parent))
    return paths, temporary, system_temporary


def test_qr_legacy_paths_keep_nn_and_remove_staging(
    tmp_path, processor, legacy_qr_paths
):
    paths, temporary, system_temporary = legacy_qr_paths
    original = [path.read_bytes() for path in paths]
    image = tmp_path / "广告.png"
    _write_qr(image, "https://ads.example.com/promo")

    assert processor.has_ad_qrcode(image) is True
    assert processor._qr_engine_type == "WECHAT"
    assert [path.read_bytes() for path in paths] == original
    assert not list(temporary.iterdir())
    assert not list(system_temporary.iterdir())


@pytest.mark.parametrize("failure", ["copy", "corrupt", "cancel"])
def test_qr_staging_failure_preserves_sources_and_cleans_owned_files(
    tmp_path, processor, legacy_qr_paths, monkeypatch, caplog, failure
):
    paths, temporary, system_temporary = legacy_qr_paths
    image = tmp_path / "失败后仍可解码.png"
    _write_qr(image, "https://ads.example.com/promo")
    if failure == "copy":
        original_copy = shutil.copyfile

        def fail_second_copy(source, destination):
            if Path(destination).name == "sr.onnx":
                raise OSError("无法复制超分模型")
            return original_copy(source, destination)

        monkeypatch.setattr(image_processor_module.shutil, "copyfile", fail_second_copy)
    elif failure == "corrupt":
        paths[0].write_bytes(b"invalid ONNX model")
    else:
        monkeypatch.setattr(
            image_processor_module.cv2,
            "wechat_qrcode_WeChatQRCode",
            MagicMock(side_effect=CancelledError()),
        )
    original = [path.read_bytes() for path in paths]

    if failure == "cancel":
        with pytest.raises(CancelledError):
            processor.has_ad_qrcode(image)
    else:
        assert processor.has_ad_qrcode(image) is True
        assert processor._qr_engine_type == "WECHAT_DECODE"
        assert "NN 模型加载失败" in caplog.text
    assert [path.read_bytes() for path in paths] == original
    assert not list(temporary.iterdir())
    assert not list(system_temporary.iterdir())


def test_has_ad_qrcode_detects_real_qrcode(tmp_path, processor):
    """端到端：真实二维码图片应被判为广告（走真实引擎，不用 mock）"""
    p = tmp_path / "ad_page.png"
    _write_qr(p, "https://ads.example.com/promo")

    assert processor.has_ad_qrcode(p) is True
    assert processor._qr_engine_type == "WECHAT"


def test_has_ad_qrcode_whitelist_with_real_qrcode(tmp_path, processor):
    """端到端：白名单内的域名即使解出二维码也不算广告"""
    processor.config.qr_whitelist = ["pixiv.net"]

    p = tmp_path / "cover_page.png"
    _write_qr(p, "https://www.pixiv.net/artworks/12345")

    assert processor.has_ad_qrcode(p) is False
    assert processor._qr_engine_type == "WECHAT"


@pytest.mark.parametrize(
    "url",
    [
        "https://pixiv.net/artworks/1",  # 主域
        "https://www.pixiv.net/artworks/1",  # 子域
        "pixiv.net/artworks/1",  # 二维码里常见的无 scheme 写法
        "HTTPS://WWW.PIXIV.NET/x",  # 大小写
        "https://toranoana.jp/x",  # 新增的日本零售站
        "https://www.melonbooks.co.jp/x",
    ],
)
def test_whitelist_accepts_domain_and_subdomains(processor, url):
    """白名单按 host 域名边界匹配：主域与其子域都算命中"""
    assert processor._is_whitelisted(url) is True


@pytest.mark.parametrize(
    "url",
    [
        # 旧子串匹配会把这两个误判为"安全"，属于广告检测绕过
        "https://notpixiv.net/ad",
        "https://evil.com/?ref=qq.com",
        # 把白名单域名当子域前缀
        "https://pixiv.net.evil.com/x",
        "https://toranoana.jp.evil.com/x",
        # 普通广告
        "https://ads.example.com/promo",
    ],
)
def test_whitelist_rejects_lookalike_and_query_bypass(processor, url):
    """仿冒域名 / query 参数里出现白名单域名，都不能算命中"""
    assert processor._is_whitelisted(url) is False


def test_lookalike_domain_qrcode_is_still_flagged(tmp_path, processor):
    """端到端：仿冒域名的真实二维码必须仍被判为广告"""
    p = tmp_path / "fake_pixiv.png"
    _write_qr(p, "https://notpixiv.net/ad")

    assert processor.has_ad_qrcode(p) is True


def test_whitelist_empty_host_is_not_whitelisted(processor):
    """非 URL 内容（取不出 host）不能因为白名单而放行"""
    assert processor._extract_host("") == ""
    assert processor._is_whitelisted("") is False
    assert processor._is_whitelisted("   ") is False


def test_pillow_fallback_retains_png_depth_without_false_grayscale(
    tmp_path, processor, monkeypatch
):
    source = tmp_path / "16位近灰彩色.png"
    pixels = np.full((12, 12, 3), (20000, 20001, 20000), dtype=np.uint16)
    _write_encoded(source, ".png", pixels)
    monkeypatch.setattr("koma.core.image_processor.cv2.imdecode", lambda *_: None)
    info = processor.analyze(source)
    assert info.bit_depth == 16
    assert info.is_grayscale is False
    assert info.has_alpha is False


@pytest.mark.parametrize(("duration", "expected"), [(80, (25, 2)), (0, None)])
def test_animation_records_nominal_rate_without_using_timebase(
    tmp_path, processor, duration, expected
):
    source = tmp_path / "透明动画.png"
    with (
        Image.new("RGBA", (64, 64), (20, 40, 60, 64)) as first,
        Image.new("RGBA", (64, 64), (60, 40, 20, 192)) as second,
    ):
        first.save(
            source,
            save_all=True,
            append_images=[second],
            duration=[duration, 160],
            loop=0,
        )
    info = processor.analyze(source)
    assert info.is_animated and info.has_alpha
    assert info.frame_rate == expected


def test_bundled_qr_resources_match_fixed_revision_and_hashes():
    model_dir = (
        Path(image_processor_module.__file__).resolve().parents[1]
        / "resources"
        / "onnx"
        / "wechat_qr"
    )
    manifest = json.loads((model_dir / "models.json").read_text(encoding="utf-8"))
    revision = "b4ddbbf96a70734aa677e6df25f3561aa2c694a9"
    assert manifest["revision"] == revision
    expected = {
        "detect_2026april.onnx": (
            985788,
            "a533c75ec6866759eb28ff8cfb11d30b4887f838124a9ff4ac477e25ad6c7f9f",
        ),
        "sr_2026april.onnx": (
            26483,
            "64b978713d249c7ac516e356b1e761390dc81e610ef7f8203c31aab68172fb2c",
        ),
        "LICENSE": (
            20273,
            "f8549a71cfb8bfa34e6b7d6491fbfac8034673294e2fd80493389e460a496cb5",
        ),
    }
    entries = [*manifest["models"], manifest["license"]]
    assert {entry["filename"] for entry in entries} == set(expected)
    for entry in entries:
        path = model_dir / entry["filename"]
        size, digest = expected[entry["filename"]]
        assert entry["size_bytes"] == path.stat().st_size == size
        with path.open("rb") as stream:
            assert (
                entry["sha256"]
                == hashlib.file_digest(stream, "sha256").hexdigest()
                == digest
            )
        assert entry["source_url"] == (
            "https://huggingface.co/opencv/opencv_contribution/resolve/"
            f"{revision}/wechat_qr/{entry['filename']}"
        )


@pytest.mark.parametrize(
    ("height", "width"),
    [(122, 122), (123, 121), (64, 127), (159, 160), (224, 224)],
)
def test_qr_super_resolution_dynamic_crop_has_no_shape_mismatch(height, width, capfd):
    """实际执行残差网络，覆盖原警告尺寸、奇偶及非方形输入。"""
    _, path = ImageProcessor._qr_model_paths()
    network = cv2.dnn.readNetFromONNX(str(path))
    image = np.random.default_rng(0).random((1, 1, height, width), dtype=np.float32)
    network.setInput(image)

    output = network.forward()

    assert output.shape == (1, 1, 2 * height - 1, 2 * width - 1)
    assert np.isfinite(output).all()
    captured = capfd.readouterr()
    messages = captured.out + captured.err
    assert "Shape mismatch" not in messages
    assert "Clamping" not in messages


@pytest.mark.parametrize(
    "missing_indices", [(0,), (1,), (0, 1)], ids=["detector", "sr", "both"]
)
def test_missing_qr_models_warn_and_keep_real_decode_fallback(
    tmp_path, processor, monkeypatch, caplog, missing_indices
):
    source_paths = processor._qr_model_paths()
    paths = tuple(tmp_path / path.name for path in source_paths)
    for index, (source, target) in enumerate(zip(source_paths, paths, strict=True)):
        if index not in missing_indices:
            shutil.copyfile(source, target)
    monkeypatch.setattr(processor, "_qr_model_paths", lambda: paths)
    image = tmp_path / "模型缺失仍可检出.png"
    _write_qr(image, "https://ads.example.com/promo")

    with patch(
        "koma.core.image_processor.cv2.wechat_qrcode_WeChatQRCode",
        wraps=cv2.wechat_qrcode_WeChatQRCode,
    ) as constructor:
        assert processor.has_ad_qrcode(image) is True
        assert processor.has_ad_qrcode(image) is True
        constructor.assert_called_once_with()
    assert processor._qr_engine_type == "WECHAT_DECODE"
    assert "NN 模型缺失" in caplog.text


@pytest.mark.parametrize("corrupt_index", [0, 1], ids=["detector", "sr"])
def test_corrupt_qr_models_warn_and_keep_real_decode_fallback(
    tmp_path, processor, monkeypatch, caplog, corrupt_index
):
    source_paths = processor._qr_model_paths()
    paths = tuple(tmp_path / path.name for path in source_paths)
    for index, (source, target) in enumerate(zip(source_paths, paths, strict=True)):
        if index == corrupt_index:
            target.write_bytes(b"invalid ONNX model")
        else:
            shutil.copyfile(source, target)
    monkeypatch.setattr(processor, "_qr_model_paths", lambda: paths)
    image = tmp_path / "模型损坏仍可检出.png"
    _write_qr(image, "https://ads.example.com/promo")

    with patch(
        "koma.core.image_processor.cv2.wechat_qrcode_WeChatQRCode",
        wraps=cv2.wechat_qrcode_WeChatQRCode,
    ) as constructor:
        assert processor.has_ad_qrcode(image) is True
        assert processor.has_ad_qrcode(image) is True
        assert constructor.call_count == 2
        constructor.assert_called_with()
    assert processor._qr_engine_type == "WECHAT_DECODE"
    assert "NN 模型加载失败" in caplog.text


@pytest.mark.parametrize("primary_result", ["miss", "error", "whitelist"])
def test_nn_miss_error_or_whitelist_does_not_hide_real_fallback_ad(
    tmp_path, processor, caplog, primary_result
):
    image = tmp_path / "神经网络回退.png"
    _write_qr(image, "https://ads.example.com/promo")
    processor.config.qr_whitelist = ["pixiv.net"]
    processor._qr_detector = MagicMock()
    processor._qr_engine_type = "WECHAT"
    if primary_result == "error":
        processor._qr_detector.detectAndDecode.side_effect = cv2.error(
            "模拟 NN 解码错误"
        )
    else:
        urls = (
            ("https://www.pixiv.net/artworks/1",)
            if primary_result == "whitelist"
            else ()
        )
        processor._qr_detector.detectAndDecode.return_value = (urls, ())

    with patch(
        "koma.core.image_processor.cv2.wechat_qrcode_WeChatQRCode",
        wraps=cv2.wechat_qrcode_WeChatQRCode,
    ) as constructor:
        assert processor.has_ad_qrcode(image) is True
        constructor.assert_called_once_with()
    assert processor._qr_decode_detector is not None
    assert processor._qr_standard_detector is None
    if primary_result == "error":
        assert "二维码解码异常（WECHAT）" in caplog.text


def test_real_small_qr_on_large_page_keeps_decode_recall(tmp_path, processor):
    """覆盖 NN 缩图容易漏掉的小码，不把可解码的原图能力换掉。"""
    url = "https://ad.test"
    qr = cv2.QRCodeEncoder_create().encode(url)
    qr = cv2.resize(qr, (64, 64), interpolation=cv2.INTER_NEAREST)
    page = np.full((1800, 1200), 255, dtype=np.uint8)
    page[1500:1564, 1000:1064] = qr
    image = tmp_path / "大页小二维码.png"
    _write_encoded(image, ".png", page)

    assert processor.has_ad_qrcode(image) is True


def test_wechat_decode_error_falls_back_to_real_standard_detector(
    tmp_path, processor, caplog
):
    image = tmp_path / "无模型解码异常.png"
    _write_qr(image, "https://ads.example.com/promo")
    processor._qr_detector = MagicMock()
    processor._qr_engine_type = "WECHAT_DECODE"
    processor._qr_detector.detectAndDecode.side_effect = cv2.error("模拟无模型解码错误")

    assert processor.has_ad_qrcode(image) is True
    assert processor._qr_standard_detector is not None
    assert "二维码解码异常（WECHAT_DECODE）" in caplog.text


@pytest.mark.parametrize(
    "multi_error", [False, True], ids=["multi_miss", "multi_error"]
)
def test_standard_single_decode_still_works_when_multi_does_not(
    tmp_path, processor, caplog, multi_error
):
    image = tmp_path / "标准单码回退.png"
    _write_qr(image, "https://ads.example.com/promo")
    processor._qr_detector = MagicMock(wraps=cv2.QRCodeDetector())
    processor._qr_engine_type = "STANDARD"
    if multi_error:
        processor._qr_detector.detectAndDecodeMulti.side_effect = cv2.error(
            "模拟多码解码错误"
        )
    else:
        processor._qr_detector.detectAndDecodeMulti.return_value = (False, (), None, ())

    assert processor.has_ad_qrcode(image) is True
    processor._qr_detector.detectAndDecode.assert_called_once()
    if multi_error:
        assert "标准二维码多码解码异常" in caplog.text


@pytest.mark.parametrize("engine_type", ["WECHAT", "WECHAT_DECODE", "STANDARD"])
@pytest.mark.parametrize("has_ad", [False, True], ids=["all_whitelisted", "mixed_ad"])
def test_real_multiple_qr_codes_respect_whitelist_without_hiding_ads(
    tmp_path, processor, monkeypatch, caplog, engine_type, has_ad
):
    processor.config.qr_whitelist = ["pixiv.net"]
    urls = (
        "https://www.pixiv.net/artworks/1",
        "https://ads.example.com/promo" if has_ad else "https://pixiv.net/artworks/2",
    )
    page = np.full((700, 1200), 255, dtype=np.uint8)
    for x, url in zip((100, 750), urls, strict=True):
        qr = cv2.QRCodeEncoder_create().encode(url)
        page[150:470, x : x + 320] = cv2.resize(
            qr, (320, 320), interpolation=cv2.INTER_NEAREST
        )
    image = tmp_path / "多码页面.png"
    _write_encoded(image, ".png", page)
    if engine_type == "WECHAT_DECODE":
        monkeypatch.setattr(
            processor,
            "_qr_model_paths",
            lambda: (tmp_path / "missing_detect.onnx", tmp_path / "missing_sr.onnx"),
        )
    elif engine_type == "STANDARD":
        monkeypatch.setattr(
            image_processor_module.cv2,
            "wechat_qrcode_WeChatQRCode",
            MagicMock(side_effect=cv2.error("模拟 WeChat 不可用")),
        )

    assert processor.has_ad_qrcode(image) is has_ad
    assert processor._qr_engine_type == engine_type
    if engine_type == "STANDARD":
        assert "NN 模型加载失败" in caplog.text
        assert "无模型二维码解码器加载失败" in caplog.text


@pytest.mark.parametrize(
    "contents", [None, b"", b"not an image"], ids=["missing", "empty", "damaged"]
)
def test_unreadable_qr_image_returns_false_with_warning(
    tmp_path, processor, caplog, contents
):
    image = tmp_path / "不可读取.png"
    if contents is not None:
        image.write_bytes(contents)

    assert processor.has_ad_qrcode(image) is False
    assert caplog.records
    assert processor._qr_detector is None


@pytest.mark.parametrize("engine_type", ["WECHAT", "WECHAT_DECODE", "STANDARD"])
def test_qr_decode_cancellation_is_not_swallowed(tmp_path, processor, engine_type):
    image = tmp_path / "取消解码.png"
    _write_qr(image, "https://ads.example.com/promo")
    processor._qr_detector = MagicMock()
    processor._qr_engine_type = engine_type
    if engine_type == "STANDARD":
        processor._qr_detector.detectAndDecodeMulti.side_effect = CancelledError()
    else:
        processor._qr_detector.detectAndDecode.side_effect = CancelledError()

    with pytest.raises(CancelledError):
        processor.has_ad_qrcode(image)


@pytest.mark.parametrize("fallback_load", [False, True], ids=["nn_load", "decode_load"])
def test_qr_loading_cancellation_is_not_swallowed(
    tmp_path, processor, monkeypatch, fallback_load
):
    image = tmp_path / "取消加载.png"
    _write_qr(image, "https://ads.example.com/promo")
    if fallback_load:
        processor._qr_detector = MagicMock()
        processor._qr_engine_type = "WECHAT"
        processor._qr_detector.detectAndDecode.return_value = ((), ())
    monkeypatch.setattr(
        image_processor_module.cv2,
        "wechat_qrcode_WeChatQRCode",
        MagicMock(side_effect=CancelledError()),
    )

    with pytest.raises(CancelledError):
        processor.has_ad_qrcode(image)
