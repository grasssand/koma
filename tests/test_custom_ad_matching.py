"""自定义广告以显示内容确认，低信息页面一律保留。"""

import logging

import pytest
from PIL import Image, ImageDraw

from koma.core.scanner import Scanner
from koma.core.task import TaskCancelled, TaskControl


def _template():
    image = Image.new("RGB", (240, 320), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((16, 20, 108, 128), fill="black")
    draw.rectangle((136, 40, 220, 110), fill=(64, 64, 64))
    for row in range(6):
        draw.rectangle(
            (20, 154 + row * 18, 220 - row * 12, 160 + row * 18), fill="black"
        )
    draw.ellipse((142, 246, 220, 304), fill=(120, 120, 120))
    return image


@pytest.fixture
def matching_setup(tmp_path, ext_config, mock_image_processor):
    root = tmp_path / "pages"
    library = tmp_path / "library"
    root.mkdir()
    library.mkdir()
    scanner = Scanner(root, ext_config, mock_image_processor)
    return root, library, scanner


def _options(library):
    return {
        "enable_ad_scan": True,
        "enable_custom_ad_scan": True,
        "custom_ad_dir": str(library),
    }


def _classify(scanner, library):
    ads = set()
    retained = set()
    for _, result in scanner.run(_options(library)):
        ads.update(result.ads)
        retained.update(result.to_convert + result.to_copy)
    return ads, retained


@pytest.mark.parametrize("mark_size", [2, 10])
def test_white_page_is_not_a_sparse_mark_template(matching_setup, caplog, mark_size):
    root, library, scanner = matching_setup
    with Image.new("RGB", (200, 200), "white") as template:
        ImageDraw.Draw(template).rectangle(
            (20, 20, 19 + mark_size, 19 + mark_size), fill="black"
        )
        template.save(library / "small_mark.png")
        template.save(root / "identical_low_information.png")
    with Image.new("RGB", (200, 200), "white") as page:
        page.save(root / "white.png")

    with caplog.at_level(logging.INFO):
        ads, retained = _classify(scanner, library)

    assert not ads
    assert retained == {root / "white.png", root / "identical_low_information.png"}
    assert "信息不足" in caplog.text
    assert "人工判断" in caplog.text


@pytest.mark.parametrize("template_gray,page_gray", [(100, 120), (255, 255), (0, 0)])
def test_uniform_pages_are_retained_even_when_identical(
    matching_setup, caplog, template_gray, page_gray
):
    root, library, scanner = matching_setup
    with Image.new("L", (100, 100), template_gray) as template:
        template.save(library / "uniform.png")
    with Image.new("L", (100, 100), page_gray) as page:
        page.save(root / "page.png")

    with caplog.at_level(logging.INFO):
        ads, retained = _classify(scanner, library)

    assert not ads
    assert retained == {root / "page.png"}
    assert "人工判断" in caplog.text


def test_low_information_candidate_is_retained_with_normal_library(
    matching_setup, caplog
):
    root, library, scanner = matching_setup
    with _template() as template:
        template.save(library / "template.png")
    with Image.new("RGB", (240, 320), "white") as page:
        page.save(root / "white.png")

    with caplog.at_level(logging.INFO):
        ads, retained = _classify(scanner, library)

    assert not ads
    assert retained == {root / "white.png"}
    assert "候选信息不足" in caplog.text
    assert "white.png" in caplog.text


@pytest.mark.parametrize("variant", ["identical", "resized", "jpeg"])
def test_normal_template_matches_common_reencoding(matching_setup, variant):
    root, library, scanner = matching_setup
    filename = "page.jpg" if variant == "jpeg" else "page.png"
    with _template() as template:
        template.save(library / "template.png")
        if variant == "resized":
            with template.resize((480, 640), Image.Resampling.LANCZOS) as resized:
                resized.save(root / filename)
        elif variant == "jpeg":
            template.save(root / filename, quality=75)
        else:
            template.save(root / filename)

    ads, retained = _classify(scanner, library)

    assert ads == {root / filename}
    assert not retained


def test_same_dhash_and_brightness_do_not_confirm_different_structure(matching_setup):
    root, library, scanner = matching_setup
    # 水平分割图每行亮度一致，dHash 都为零，均值也相同，但上下结构相反。
    with Image.new("RGB", (128, 128), "white") as template:
        ImageDraw.Draw(template).rectangle((0, 0, 127, 63), fill="black")
        template.save(library / "top.png")
        with template.transpose(Image.Transpose.FLIP_TOP_BOTTOM) as page:
            page.save(root / "bottom.png")

    ads, retained = _classify(scanner, library)

    assert not ads
    assert retained == {root / "bottom.png"}


def test_small_local_change_is_not_hidden_by_global_hash(matching_setup):
    root, library, scanner = matching_setup
    with _template() as template:
        template.save(library / "template.png")
        # 不改变 9×8 缩略图的主结构，但局部灰块变成白洞，不是同一模板。
        ImageDraw.Draw(template).rectangle((150, 52, 204, 94), fill="white")
        template.save(root / "different_detail.png")

    ads, retained = _classify(scanner, library)

    assert not ads
    assert retained == {root / "different_detail.png"}


def test_stretched_template_is_not_confirmed(matching_setup):
    root, library, scanner = matching_setup
    with _template() as template:
        template.save(library / "template.png")
        with template.resize((480, 320), Image.Resampling.LANCZOS) as page:
            page.save(root / "stretched.png")

    ads, retained = _classify(scanner, library)

    assert not ads
    assert retained == {root / "stretched.png"}


@pytest.mark.parametrize("display_variant", ["exif", "transparent"])
def test_display_equivalent_template_is_confirmed(matching_setup, display_variant):
    root, library, scanner = matching_setup
    with _template() as template:
        template.save(library / "template.png")
        if display_variant == "exif":
            filename = "oriented.jpg"
            with template.transpose(Image.Transpose.ROTATE_90) as stored:
                exif = stored.getexif()
                exif[274] = 6
                stored.save(root / filename, quality=95, exif=exif)
        else:
            filename = "transparent.png"
            with (
                template.convert("L") as gray,
                gray.point(lambda value: 0 if value == 255 else 255) as alpha,
                Image.new("RGBA", template.size, (0, 0, 0, 0)) as page,
            ):
                page.paste(template, (0, 0), alpha)
                page.save(root / filename)

    ads, retained = _classify(scanner, library)

    assert ads == {root / filename}
    assert not retained


def test_custom_matching_only_checks_first_two_and_last_three(matching_setup):
    root, library, scanner = matching_setup
    with _template() as template:
        template.save(library / "template.png")
        for index in range(1, 9):
            template.save(root / f"{index:02}.png")

    ads, retained = _classify(scanner, library)

    assert ads == {root / f"{index:02}.png" for index in (1, 2, 6, 7, 8)}
    assert retained == {root / f"{index:02}.png" for index in (3, 4, 5)}


def test_library_is_a_single_run_snapshot_not_a_cross_run_cache(matching_setup):
    root, library, scanner = matching_setup
    child = root / "chapter"
    child.mkdir()
    with _template() as template:
        template.save(library / "template.png")
        template.save(root / "first.png")
        template.save(child / "second.png")

    run = scanner.run(_options(library))
    _, first = next(run)
    (library / "template.png").unlink()
    with Image.new("RGB", (240, 320), "white") as replacement:
        replacement.save(library / "template.png")
    remaining = list(run)

    assert first.ads == [root / "first.png"]
    assert len(remaining) == 1
    assert remaining[0][1].ads == [child / "second.png"]
    ads, retained = _classify(scanner, library)
    assert not ads
    assert retained == {root / "first.png", child / "second.png"}


def test_damaged_library_entry_does_not_hide_valid_matches(matching_setup):
    root, library, scanner = matching_setup
    (library / "broken.png").write_bytes(b"not an image")
    with _template() as template:
        template.save(library / "valid.png")
        template.save(root / "page.png")

    ads, retained = _classify(scanner, library)

    assert ads == {root / "page.png"}
    assert not retained


def test_cancel_during_library_comparison_propagates(matching_setup, monkeypatch):
    root, library, scanner = matching_setup
    with _template() as template:
        template.save(root / "page.png")
        for index in range(40):
            template.save(library / f"{index:02}.png")
    control = TaskControl("custom-ad-cancel", lambda _event: None)

    def cancel_comparison(_image, _template):
        control.cancel()
        return False

    monkeypatch.setattr(scanner, "_matches_custom_ad", cancel_comparison)

    with pytest.raises(TaskCancelled):
        list(scanner.run(_options(library), control=control))
    assert (root / "page.png").exists()


def test_cancel_during_feature_extraction_is_not_a_broken_image(
    matching_setup, monkeypatch
):
    root, library, scanner = matching_setup
    with _template() as template:
        template.save(library / "template.png")
        template.save(root / "page.png")

    def cancel_normalization(_source):
        raise TaskCancelled("取消特征提取")

    monkeypatch.setattr("koma.core.scanner.normalized_rgb", cancel_normalization)

    with pytest.raises(TaskCancelled, match="取消特征提取"):
        list(scanner.run(_options(library)))
    assert (root / "page.png").exists()
