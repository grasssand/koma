import shutil
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pytest
from PIL import Image

from koma.core.archive import ArchiveHandler
from koma.core.image_processor import ImageInfo
from koma.core.scanner import Scanner
from koma.core.task import TaskCancelled, TaskControl


@pytest.fixture
def scanner_setup(tmp_path):
    root = tmp_path / "manga"
    root.mkdir()

    (root / "01.jpg").touch()
    (root / "02.png").touch()
    (root / "03.avif").touch()
    (root / "script.txt").touch()  # Junk
    (root / ".hidden").touch()

    return root


def test_scanner_classification(scanner_setup, ext_config, mock_image_processor):
    """测试基本的文件分类逻辑"""
    scanner = Scanner(scanner_setup, ext_config, mock_image_processor)
    results = list(scanner.run(track_all_files=True))

    assert len(results) == 1
    _, res = results[0]

    convert_names = [p.name for p in res.to_convert]
    copy_names = [p.name for p in res.to_copy]
    assert "01.jpg" in convert_names
    assert "02.png" in convert_names
    assert "03.avif" in copy_names
    assert res.junk == []
    categorized = res.to_convert + res.to_copy + res.misc + res.ads + res.junk
    assert not any(path.name in {"script.txt", ".hidden"} for path in categorized)
    assert {path.name for path in res.scanned_files} == {
        "01.jpg",
        "02.png",
        "03.avif",
        "script.txt",
        ".hidden",
    }


def test_scanner_preserves_misc_whitelist_as_separate_copy_category(
    scanner_setup, ext_config, mock_image_processor
):
    readme = scanner_setup / "README.TXT"
    readme.write_text("metadata", encoding="utf-8")
    scanner = Scanner(scanner_setup, ext_config, mock_image_processor)

    results = list(scanner.run())

    assert len(results) == 1
    result = results[0][1]
    assert result.misc == [readme]
    assert readme not in result.to_convert + result.to_copy + result.junk


def test_scanner_ad_detection_logic(scanner_setup, ext_config, mock_image_processor):
    """测试广告检测的核心逻辑"""
    (scanner_setup / "04.jpg").touch()
    (scanner_setup / "05.jpg").touch()
    (scanner_setup / "06.jpg").touch()

    def side_effect_qrcode(path):
        return bool("05" in path.name or "06" in path.name)

    mock_image_processor.has_ad_qrcode.side_effect = side_effect_qrcode
    mock_image_processor.analyze.return_value = ImageInfo(False, False)

    scanner = Scanner(scanner_setup, ext_config, mock_image_processor)
    # 启用广告扫描
    options = {"enable_ad_scan": True}
    results = list(scanner.run(options=options))

    res = results[0][1]
    ads_names = [p.name for p in res.ads]
    convert_names = [p.name for p in res.to_convert]

    # 验证广告被识别
    assert "06.jpg" in ads_names
    assert "05.jpg" in ads_names
    # 验证正文没有被误判
    assert "04.jpg" in convert_names
    assert "04.jpg" not in ads_names


def test_scanner_stop_on_special(scanner_setup, ext_config, mock_image_processor):
    """测试遇到动图/灰度图停止扫描"""
    (scanner_setup / "end.gif").touch()

    mock_image_processor.analyze.return_value = ImageInfo(is_animated=True)

    scanner = Scanner(scanner_setup, ext_config, mock_image_processor)
    options = {"enable_ad_scan": True}
    list(scanner.run(options=options))

    mock_image_processor.has_ad_qrcode.assert_not_called()


@pytest.fixture
def archive_options(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    return {
        "include_archives": True,
        "archive_out_path": str(output),
    }


def test_scanner_process_dirty_archive(
    scanner_setup, ext_config, mock_image_processor, archive_options, caplog
):
    """脏包成功发布后才计入成功，原包保持不变。"""
    caplog.set_level("INFO", logger="koma.core.scanner")
    archive = scanner_setup / "dirty.zip"
    with ZipFile(archive, "w") as zf:
        zf.writestr("pages/page.jpg", b"page")
        zf.writestr("pages/ad.url", b"junk")
        zf.writestr("pages/nested/remove.bin", b"junk")
    original = archive.read_bytes()
    scanner = Scanner(scanner_setup, ext_config, mock_image_processor)
    scanner.archive_handler.seven_zip = None
    results = list(scanner.run(options=archive_options))
    assert sum(res.processed_archives for _, res in results) == 1
    assert sum(res.failed_archives for _, res in results) == 0
    assert archive.read_bytes() == original
    with ZipFile(Path(archive_options["archive_out_path"]) / "dirty.zip") as zf:
        assert [info.filename for info in zf.infolist() if not info.is_dir()] == [
            "page.jpg"
        ]
        assert zf.read("page.jpg") == b"page"
    for member in ("pages/ad.url", "pages/nested/remove.bin"):
        assert f"{archive.as_posix()}!/{member}" in caplog.text
    assert "koma_extract_" not in caplog.text


def test_scanner_archive_disk_space_check(
    scanner_setup, ext_config, mock_image_processor, archive_options
):
    """空间不足时报告失败，不解压、不发布，保留来源。"""
    archive = scanner_setup / "big.zip"
    archive.write_bytes(b"original archive")
    scanner = Scanner(scanner_setup, ext_config, mock_image_processor)
    with (
        patch("shutil.disk_usage") as usage,
        patch.object(scanner.archive_handler, "extract") as extract,
    ):
        usage.return_value.free = 0
        results = list(scanner.run(options=archive_options))
    assert sum(result.failed_archives for _, result in results) == 1
    extract.assert_not_called()
    assert archive.read_bytes() == b"original archive"
    assert list(Path(archive_options["archive_out_path"]).iterdir()) == []


def test_scanner_infinite_loop_prevention(
    scanner_setup, ext_config, mock_image_processor
):
    """测试：输出目录在输入目录内部时，应避免递归扫描输出目录"""
    output_dir = scanner_setup / "output"
    output_dir.mkdir()

    (output_dir / "should_ignore.jpg").touch()
    (scanner_setup / "normal.jpg").touch()

    options = {
        "include_archives": True,
        "archive_out_path": str(output_dir),
    }

    scanner = Scanner(scanner_setup, ext_config, mock_image_processor)
    results = list(scanner.run(options=options))

    # 收集所有扫描到的文件
    all_files = []
    for _, res in results:
        all_files.extend(res.to_convert)
        all_files.extend(res.to_copy)

    file_names = [f.name for f in all_files]

    assert "normal.jpg" in file_names
    assert "should_ignore.jpg" not in file_names


def test_clean_directory_recursive_real_logic(
    ext_config, mock_image_processor, tmp_path
):
    """递归清理杂项和广告，不能误删正常图片。"""
    target_dir = tmp_path / "extract_temp"
    target_dir.mkdir()

    # 杂项文件
    junk_file = target_dir / "thumbs.db"
    junk_file.touch()

    # 广告图片
    ad_file = target_dir / "zz_ad.jpg"
    ad_file.touch()

    # 正常图片
    normal_file = target_dir / "01_chapter.jpg"
    normal_file.touch()

    # 子文件夹里的垃圾
    sub_dir = target_dir / "subdir"
    sub_dir.mkdir()
    sub_junk = sub_dir / ".DS_Store"
    sub_junk.touch()

    # 模拟广告检测
    def side_effect_qrcode(path):
        return "ad" in path.name

    mock_image_processor.has_ad_qrcode.side_effect = side_effect_qrcode
    mock_image_processor.analyze.return_value = ImageInfo(False, False)

    scanner = Scanner(tmp_path, ext_config, mock_image_processor)

    deleted_count = scanner._clean_directory_recursive(target_dir, True, False)

    # 根目录和子目录的杂项、广告都应清理。
    assert deleted_count == 3

    # 验证文件物理状态
    assert not junk_file.exists(), "垃圾文件未被删除"
    assert not ad_file.exists(), "广告文件未被删除"
    assert not sub_junk.exists(), "子文件夹垃圾未被删除"
    assert normal_file.exists(), "正常文件被误删"


@pytest.fixture
def custom_ad_dir(tmp_path):
    """生成一个包含两张测试广告的自定义图库目录"""
    ad_dir = tmp_path / "custom_ads"
    ad_dir.mkdir()

    # 生成一张具有明显特征的广告图 (左半白，右半黑)
    img_pattern = Image.new("L", (100, 100), color=255)
    for y in range(100):
        for x in range(50, 100):  # 将右半边涂黑
            img_pattern.putpixel((x, y), 0)
    img_pattern.save(ad_dir / "pattern_ad.jpg")

    # 生成一张纯黑色的广告图
    img_black = Image.new("RGB", (50, 50), "black")
    img_black.save(ad_dir / "black_ad.png")

    return str(ad_dir)


def test_scanner_custom_ad_matching(
    scanner_setup, ext_config, mock_image_processor, custom_ad_dir
):
    """测试自定义广告"""

    # 复制广告图
    shutil.copy(
        Path(custom_ad_dir) / "pattern_ad.jpg", scanner_setup / "08_pattern_ad.jpg"
    )

    # 放一张正常的白色的图片
    Image.new("RGB", (50, 50), "white").save(scanner_setup / "09_white_page.jpg")
    # 放一张正常的灰色图片
    Image.new("RGB", (50, 50), "gray").save(scanner_setup / "01_normal_page.jpg")

    mock_image_processor.analyze.return_value = ImageInfo(False, False)
    mock_image_processor.has_ad_qrcode.return_value = False

    scanner = Scanner(scanner_setup, ext_config, mock_image_processor)
    options = {
        "enable_ad_scan": True,
        "enable_custom_ad_scan": True,
        "custom_ad_dir": custom_ad_dir,
    }

    results = list(scanner.run(options=options))
    res = results[0][1]

    ads_names = [p.name for p in res.ads]
    convert_names = [p.name for p in res.to_convert]

    # 应被识别为广告
    assert "08_pattern_ad.jpg" in ads_names

    # 不被视为广告
    assert "09_white_page.jpg" not in ads_names
    assert "09_white_page.jpg" in convert_names

    assert "01_normal_page.jpg" not in ads_names
    assert "01_normal_page.jpg" in convert_names


def test_archive_repack_keeps_dotted_stem(tmp_path, ext_config, mock_image_processor):
    """带小数点的归档名完整保留。"""
    source = tmp_path / "src"
    source.mkdir()
    with ZipFile(source / "C99 doujin v1.2.zip", "w") as zf:
        zf.writestr("page.jpg", b"page")
        zf.writestr("ad.url", b"junk")
    scanner = Scanner(source, ext_config, mock_image_processor)
    scanner.archive_handler.seven_zip = None
    options = {
        "include_archives": True,
        "archive_out_path": str(tmp_path / "out"),
    }
    list(scanner.run(options))
    with ZipFile(tmp_path / "out" / "C99 doujin v1.2.zip") as zf:
        assert zf.read("page.jpg") == b"page"


def test_directory_name_is_not_a_junk_rule(tmp_path, ext_config, mock_image_processor):
    work_dir = tmp_path / "manga"
    work_dir.mkdir()
    image = work_dir / "01.jpg"
    image.touch()
    nested = work_dir / "__MACOSX"
    nested.mkdir()
    junk = nested / "metadata.url"
    junk.touch()

    scanner = Scanner(work_dir, ext_config, mock_image_processor)
    results = dict(list(scanner.run({"clean_non_images": True})))

    assert work_dir in results
    assert nested in results
    assert results[work_dir].junk == []
    assert results[nested].junk == [junk]
    assert results[work_dir].to_convert == [image]


def test_ad_detection_covers_first_image(tmp_path, ext_config, mock_image_processor):
    """单页文件夹也要检测广告（旧实现 range(len-1, 0, -1) 永远漏掉索引 0）"""
    work_dir = tmp_path / "single_page"
    work_dir.mkdir()
    (work_dir / "only.jpg").touch()

    mock_image_processor.has_ad_qrcode.return_value = True

    scanner = Scanner(work_dir, ext_config, mock_image_processor)
    results = list(scanner.run(options={"enable_ad_scan": True}))

    assert len(results) == 1
    _, res = results[0]
    assert [p.name for p in res.ads] == ["only.jpg"]


def test_failed_repack_preserves_existing_output(
    tmp_path, ext_config, mock_image_processor, caplog
):
    caplog.set_level("INFO", logger="koma.core.scanner")
    source = tmp_path / "source"
    source.mkdir()
    with ZipFile(source / "book.zip", "w") as zf:
        zf.writestr("ad.url", b"junk")
    output = tmp_path / "out"
    output.mkdir()
    old = output / "book.zip"
    old.write_bytes(b"old output")
    scanner = Scanner(source, ext_config, mock_image_processor)

    def fail_pack(content, staged, **kwargs):
        staged.write_bytes(b"partial")
        return False

    with patch.object(ArchiveHandler, "pack", side_effect=fail_pack):
        results = list(
            scanner.run({"include_archives": True, "archive_out_path": str(output)})
        )
    assert sum(res.processed_archives for _, res in results) == 0
    assert sum(res.failed_archives for _, res in results) == 1
    assert old.read_bytes() == b"old output"
    assert sorted(p.name for p in output.iterdir()) == ["book.zip"]
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "koma.core.scanner"
    ]
    assert any("处理压缩包失败" in message for message in messages)
    assert not any("已删除归档成员" in message for message in messages)
    assert any("发现杂项或广告" in message for message in messages)
    assert not any("已清理" in message for message in messages)


def test_scanner_output_conflicts_keep_both_versions(
    tmp_path, ext_config, mock_image_processor
):
    source = tmp_path / "source"
    source.mkdir()
    with ZipFile(source / "book.zip", "w") as zf:
        zf.writestr("page.jpg", b"new page")
        zf.writestr("ad.url", b"junk")
    output = tmp_path / "out"
    output.mkdir()
    existing = output / "book.zip"
    existing.write_bytes(b"old archive")
    scanner = Scanner(source, ext_config, mock_image_processor)
    scanner.archive_handler.seven_zip = None

    results = list(
        scanner.run(
            {
                "include_archives": True,
                "archive_out_path": str(output),
            }
        )
    )

    assert sum(res.processed_archives for _, res in results) == 1
    assert existing.read_bytes() == b"old archive"
    new = next(output.glob("book_*.zip"))
    with ZipFile(new) as zf:
        assert zf.read("page.jpg") == b"new page"


def test_clean_failure_is_not_reported_as_clean_archive(
    tmp_path, ext_config, mock_image_processor
):
    with ZipFile(tmp_path / "book.zip", "w") as zf:
        zf.writestr("junk.url", b"junk")
    scanner = Scanner(tmp_path, ext_config, mock_image_processor)
    with patch.object(
        scanner, "_clean_directory_recursive", side_effect=PermissionError("denied")
    ):
        results = list(
            scanner.run(
                {"include_archives": True, "archive_out_path": str(tmp_path / "out")}
            )
        )
    assert sum(res.failed_archives for _, res in results) == 1
    assert not (tmp_path / "out").exists()


def test_scanner_cancel_before_start_has_no_side_effects(
    tmp_path, ext_config, mock_image_processor
):
    """已取消任务不进行目录扫描或归档处理。"""
    (tmp_path / "01.jpg").write_bytes(b"page")
    scanner = Scanner(tmp_path, ext_config, mock_image_processor)
    control = TaskControl("scan", lambda event: None)
    control.cancel()
    with pytest.raises(TaskCancelled):
        list(scanner.run(control=control))
    mock_image_processor.analyze.assert_not_called()


def test_scanner_cancelled_archive_does_not_publish(
    tmp_path, ext_config, mock_image_processor
):
    """解压取消不能被吞掉并计入失败后继续下一包。"""
    archive = tmp_path / "book.zip"
    archive.write_bytes(b"source")
    scanner = Scanner(tmp_path, ext_config, mock_image_processor)
    control = TaskControl("scan", lambda event: None)
    with (
        patch.object(scanner.archive_handler, "extract", side_effect=TaskCancelled),
        patch("koma.core.cleanup.publish_cleaned_archive") as publish,
        pytest.raises(TaskCancelled),
    ):
        list(
            scanner.run(
                {
                    "include_archives": True,
                    "archive_out_path": str(tmp_path / "out"),
                },
                control=control,
            )
        )
    publish.assert_not_called()
    assert archive.read_bytes() == b"source"
    assert not (tmp_path / "out").exists()


def test_scanner_ad_analysis_does_not_swallow_cancellation(
    tmp_path, ext_config, mock_image_processor
):
    """图像分析层取消必须传播，不继续扫描或误报完成。"""
    (tmp_path / "01.jpg").write_bytes(b"page")
    mock_image_processor.analyze.side_effect = TaskCancelled
    scanner = Scanner(tmp_path, ext_config, mock_image_processor)
    with pytest.raises(TaskCancelled):
        list(scanner.run({"enable_ad_scan": True}))


def test_recursive_cleanup_cancel_keeps_remaining_candidates(
    tmp_path, ext_config, mock_image_processor
):
    """临时内容中逐项响应取消，不扩大后续删除范围。"""
    (tmp_path / "01.url").write_bytes(b"first")
    (tmp_path / "02.url").write_bytes(b"second")
    scanner = Scanner(tmp_path, ext_config, mock_image_processor)
    control = TaskControl("clean", lambda event: None)
    real_unlink = Path.unlink

    def cancel_after_delete(path, *args, **kwargs):
        result = real_unlink(path, *args, **kwargs)
        control.cancel()
        return result

    with (
        patch.object(Path, "unlink", cancel_after_delete),
        pytest.raises(TaskCancelled),
    ):
        scanner._clean_directory_recursive(tmp_path, False, False, control=control)
    assert not (tmp_path / "01.url").exists()
    assert (tmp_path / "02.url").exists()


@pytest.mark.parametrize("dirty", [False, True])
def test_archive_cleanup_preserves_whitelist_and_source(
    tmp_path, ext_config, mock_image_processor, dirty
):
    source = tmp_path / "source"
    source.mkdir()
    archive = source / "画集.cbz"
    with ZipFile(archive, "w") as stream:
        stream.writestr("章节/001.png", b"page")
        stream.writestr("readme.txt", b"metadata")
        if dirty:
            stream.writestr("章节/广告.url", b"junk")
    original = archive.read_bytes()
    output = tmp_path / "output"
    scanner = Scanner(source, ext_config, mock_image_processor)
    scanner.archive_handler.seven_zip = None
    result = scanner._process_archive(archive, {"archive_out_path": str(output)})
    assert result is dirty
    assert archive.read_bytes() == original
    if dirty:
        with ZipFile(output / "画集.cbz") as stream:
            assert {
                info.filename for info in stream.infolist() if not info.is_dir()
            } == {"章节/001.png", "readme.txt"}
