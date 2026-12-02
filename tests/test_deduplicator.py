import io
import logging
import math
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from koma.core.deduplicator import Deduplicator, DuplicateItem
from koma.core.task import TaskCancelled, TaskControl


def test_filename_mode_normalization(tmp_path, ext_config, dedupe_config):
    """正则与文件名模式能否正确归一化并分组"""
    files = [
        "[Group] Title (Vol.1).zip",  # 标准
        "(C99) [Group] Title (Vol.1) [CN].rar",  # 带展会和语言
        "[Group (Author)] Title (Vol.1).7z",  # 带作者名
        "[Group] OtherTitle.zip",  # 干扰项 (不应在同一组)
    ]

    input_dir = tmp_path / "downloads"
    input_dir.mkdir()
    for f in files:
        (input_dir / f).touch()

    deduper = Deduplicator(ext_config, dedupe_config)
    results = deduper.run([input_dir], mode="filename")

    # 应该只发现 1 组重复项
    assert len(results) == 1

    duplicate_keys = list(results.keys())
    target_key = duplicate_keys[0]

    # 验证键名提取是否正确归一化
    assert "group" in target_key
    assert "title" in target_key
    assert "vol.1" in target_key

    # 验证分组内包含的文件
    detected_paths = [item.path.name for item in results[target_key]]
    assert len(detected_paths) == 3
    assert "[Group] Title (Vol.1).zip" in detected_paths
    assert "(C99) [Group] Title (Vol.1) [CN].rar" in detected_paths
    assert "[Group (Author)] Title (Vol.1).7z" in detected_paths
    assert "[Group] OtherTitle.zip" not in detected_paths


@patch("koma.core.deduplicator.Deduplicator._init_onnx")
@patch("koma.core.deduplicator.Deduplicator._extract_embedding")
def test_cover_mode_clustering(
    mock_extract, mock_init, tmp_path, ext_config, dedupe_config
):
    """封面查重模式能否正确根据特征向量聚类"""

    files = ["book_A1.zip", "book_A2.zip", "book_B.zip", "book_C.zip", "corrupt.zip"]
    input_dir = tmp_path / "covers"
    input_dir.mkdir()
    for f in files:
        (input_dir / f).touch()

    # 伪造特征向量
    # A1 和 A2 极其相似
    emb_a1 = np.array([1.0, 0.0, 0.0])
    emb_a2 = np.array([0.95, 0.312, 0.0])
    # B 和 C 是完全不同的图
    emb_b = np.array([0.0, 1.0, 0.0])
    emb_c = np.array([0.0, 0.0, 1.0])

    def mock_extract_side_effect(item):
        if item.path.name == "book_A1.zip":
            return emb_a1
        if item.path.name == "book_A2.zip":
            return emb_a2
        if item.path.name == "book_B.zip":
            return emb_b
        if item.path.name == "book_C.zip":
            return emb_c
        if item.path.name == "corrupt.zip":
            return None  # 模拟无法提取封面的损坏文件
        return None

    mock_extract.side_effect = mock_extract_side_effect

    deduper = Deduplicator(ext_config, dedupe_config)

    # 设定阈值为 85
    results = deduper.run([input_dir], mode="cover", similarity_threshold=85)

    # 验证是否只发现了一组重复项 (A1 和 A2)
    assert len(results) == 1

    group_key = next(iter(results.keys()))
    assert "book_A" in group_key

    detected_paths = [item.path.name for item in results[group_key]]
    assert len(detected_paths) == 2
    assert "book_A1.zip" in detected_paths
    assert "book_A2.zip" in detected_paths

    # B, C, corrupt 不应该出现在重复结果中
    assert "book_B.zip" not in detected_paths
    assert "book_C.zip" not in detected_paths


def test_empty_input(ext_config, dedupe_config):
    """空输入或不存在的路径的异常处理"""
    deduper = Deduplicator(ext_config, dedupe_config)

    # 测试空列表
    results_empty = deduper.run([], mode="filename")
    assert results_empty == {}

    # 测试不存在的路径
    results_invalid = deduper.run(
        [Path("/invalid/path/that/does/not/exist")], mode="cover"
    )
    assert results_invalid == {}


def test_extract_embedding_internal_coverage(tmp_path, ext_config, dedupe_config):
    """_extract_embedding 内部逻辑的测试"""
    deduper = Deduplicator(ext_config, dedupe_config)

    # 伪造 ONNX Session
    mock_session = MagicMock()
    mock_input = MagicMock()
    mock_input.name = "input"
    mock_session.get_inputs.return_value = [mock_input]

    # 伪造模型输出的 576 维特征向量
    fake_embedding = np.random.rand(1, 576).astype(np.float32)
    mock_session.run.return_value = [fake_embedding]
    deduper.ort_session = mock_session

    # 普通文件夹 + RGB 图片
    folder_rgb = tmp_path / "rgb_folder"
    folder_rgb.mkdir()
    img_rgb_path = folder_rgb / "cover.jpg"
    Image.new("RGB", (100, 100), color="red").save(img_rgb_path)

    item_rgb = DuplicateItem(path=folder_rgb, is_archive=False)
    emb_rgb = deduper._extract_embedding(item_rgb)
    assert emb_rgb is not None
    assert emb_rgb.shape == (576,)

    # 透明图片
    folder_rgba = tmp_path / "rgba_folder"
    folder_rgba.mkdir()
    img_rgba_path = folder_rgba / "cover.png"
    Image.new("RGBA", (100, 100), color=(255, 0, 0, 128)).save(img_rgba_path)

    item_rgba = DuplicateItem(path=folder_rgba, is_archive=False)
    emb_rgba = deduper._extract_embedding(item_rgba)
    assert emb_rgba is not None

    # 压缩包提取封面
    item_archive = DuplicateItem(path=tmp_path / "fake.zip", is_archive=True)
    deduper.archive_handler.extract_cover = MagicMock(
        return_value=Image.new("L", (50, 50))
    )
    emb_archive = deduper._extract_embedding(item_archive)
    assert emb_archive is not None

    # 异常处理
    mock_session.run.side_effect = Exception("模拟 ONNX 崩溃")
    emb_error = deduper._extract_embedding(item_rgb)
    assert emb_error is None  # 发生异常时应返回 None


def test_volumes_are_not_grouped(tmp_path, ext_config, dedupe_config):
    """Vol.1 与 Vol.2 是不同卷，不能被合并成一组"""
    input_dir = tmp_path / "volumes"
    input_dir.mkdir()
    for name in (
        "[社团] 标题 (Vol.1).zip",
        "[社团] 标题 (Vol.2).zip",
    ):
        (input_dir / name).touch()

    deduper = Deduplicator(ext_config, dedupe_config)
    results = deduper.run([input_dir], mode="filename")

    # 两卷各自成组、每组只有 1 个成员 → 不构成重复
    assert results == {}


@patch("koma.core.deduplicator.Deduplicator._init_onnx")
@patch("koma.core.deduplicator.Deduplicator._extract_embedding")
def test_cover_mode_requires_similarity_to_every_cluster_member(
    mock_extract, mock_init, tmp_path, ext_config, dedupe_config
):
    """质心不能让低于阈值的候选并入包含不相似成员的簇。"""
    input_dir = tmp_path / "chain"
    input_dir.mkdir()
    for name in ("a.zip", "b.zip", "c.zip"):
        (input_dir / name).touch()

    def unit_at(deg: float) -> np.ndarray:
        r = math.radians(deg)
        return np.array([math.cos(r), math.sin(r)])

    mapping = {
        "a.zip": unit_at(0),
        "b.zip": unit_at(18),
        "c.zip": unit_at(36),
    }
    mock_extract.side_effect = lambda item: mapping.get(item.path.name)

    deduper = Deduplicator(ext_config, dedupe_config)
    results = deduper.run([input_dir], mode="cover", similarity_threshold=85)

    assert len(results) == 1
    key = next(iter(results))
    assert {item.path.name for item in results[key]} == {"a.zip", "b.zip"}


def test_overlapping_roots_and_hardlinks_are_collected_once(
    tmp_path, ext_config, dedupe_config
):
    """重叠输入根及同一文件的硬链接不会制造重复候选。"""
    root = tmp_path / "library"
    child = root / "series"
    child.mkdir(parents=True)
    original = child / "[社团] 作品.zip"
    original.touch()
    hardlink = child / "[社团] 作品-copy.zip"
    hardlink.hardlink_to(original)

    deduper = Deduplicator(ext_config, dedupe_config)
    results = deduper.run([root, child], mode="filename")

    assert results == {}


@patch("koma.core.deduplicator.Deduplicator._init_onnx")
@patch("koma.core.deduplicator.Deduplicator._extract_embedding")
def test_image_bearing_non_leaf_directory_is_candidate(
    mock_extract, mock_init, tmp_path, ext_config, dedupe_config
):
    """含图的非叶子目录也应参与封面查重。"""
    root = tmp_path / "library"
    child = root / "chapter"
    child.mkdir(parents=True)
    (root / "cover.jpg").touch()
    (child / "page.jpg").touch()
    mock_extract.return_value = np.array([1.0, 0.0, 0.0])

    deduper = Deduplicator(ext_config, dedupe_config)
    results = deduper.run([root], mode="cover", similarity_threshold=99)

    assert len(results) == 1
    assert {item.path for item in next(iter(results.values()))} == {root, child}


@patch("koma.core.deduplicator.Deduplicator._init_onnx")
@patch("koma.core.deduplicator.Deduplicator._extract_embedding")
def test_cover_groups_with_same_display_name_keep_both(
    mock_extract, mock_init, tmp_path, ext_config, dedupe_config
):
    """封面组代表文件同名时，结果键仍需唯一。"""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for directory, names in (
        (first, ("book.zip", "first-peer.zip")),
        (second, ("book.zip", "second-peer.zip")),
    ):
        for name in names:
            (directory / name).touch()

    def extract(item):
        if not item.is_archive:
            return None
        if item.path.parent == first:
            return (
                np.array([1.0, 0.0])
                if item.path.name == "book.zip"
                else np.array([0.99, 0.1])
            )
        return (
            np.array([0.0, 1.0])
            if item.path.name == "book.zip"
            else np.array([0.1, 0.99])
        )

    mock_extract.side_effect = extract

    deduper = Deduplicator(ext_config, dedupe_config)
    results = deduper.run([first, second], mode="cover", similarity_threshold=95)

    assert len(results) == 2
    assert len(set(results)) == 2
    assert all(len(items) == 2 for items in results.values())


def test_cancelled_before_collection(ext_config, dedupe_config):
    """预先取消不能启动收集或加载模型。"""
    control = TaskControl("dedupe", lambda event: None)
    control.cancel()
    deduper = Deduplicator(ext_config, dedupe_config)
    with pytest.raises(TaskCancelled):
        deduper.run([], mode="cover", control=control)
    assert deduper.ort_session is None


def test_collection_cancellation_stops_before_analysis(
    tmp_path,
    ext_config,
    dedupe_config,
):
    """收集中的取消不会继续整批分析。"""
    (tmp_path / "a.zip").touch()
    control = TaskControl("dedupe", lambda event: None)
    deduper = Deduplicator(ext_config, dedupe_config)
    with (
        patch.object(deduper, "_run_filename_mode") as analyze,
        pytest.raises(TaskCancelled),
    ):
        deduper.run(
            [tmp_path],
            progress_callback=lambda *_: control.cancel(),
            control=control,
        )
    analyze.assert_not_called()


def test_filename_analysis_cancellation_stops_batch(
    tmp_path,
    ext_config,
    dedupe_config,
):
    """文件名分析取消向外抛出，不作为空的成功结果。"""
    control = TaskControl("dedupe", lambda event: None)
    deduper = Deduplicator(ext_config, dedupe_config)
    items = [DuplicateItem(tmp_path / "a.zip", True)]
    with pytest.raises(TaskCancelled):
        deduper._run_filename_mode(
            items,
            lambda *_: control.cancel(),
            control=control,
        )


def test_cover_cancellation_passes_control_and_stops_after_current_work(
    tmp_path,
    ext_config,
    dedupe_config,
):
    """当前封面返回后才响应取消，后续项不能启动。"""
    control = TaskControl("dedupe", lambda event: None)
    deduper = Deduplicator(ext_config, dedupe_config)
    items = [DuplicateItem(tmp_path / name, True) for name in ("a.zip", "b.zip")]

    def extract(item, *, control):
        control.cancel()
        return np.array([1.0, 0.0])

    with (
        patch.object(
            deduper, "_extract_embedding", side_effect=extract
        ) as extract_mock,
        pytest.raises(TaskCancelled),
    ):
        deduper._run_cover_mode(items, 85, control=control)
    extract_mock.assert_called_once_with(items[0], control=control)


def test_embedding_does_not_swallow_cancellation(
    tmp_path,
    ext_config,
    dedupe_config,
):
    """广泛异常处理必须先重抛取消。"""
    deduper = Deduplicator(ext_config, dedupe_config)
    control = TaskControl("dedupe", lambda event: None)
    item = DuplicateItem(tmp_path / "book.zip", True)
    with (
        patch.object(
            deduper.archive_handler,
            "extract_cover",
            side_effect=TaskCancelled,
        ) as extract,
        pytest.raises(TaskCancelled),
    ):
        deduper._extract_embedding(item, control=control)
    extract.assert_called_once_with(item.path, control=control)


def test_embedding_pre_cancel_does_not_open_archive(
    tmp_path,
    ext_config,
    dedupe_config,
):
    control = TaskControl("dedupe", lambda event: None)
    control.cancel()
    deduper = Deduplicator(ext_config, dedupe_config)
    with (
        patch.object(deduper.archive_handler, "extract_cover") as extract,
        pytest.raises(TaskCancelled),
    ):
        deduper._extract_embedding(
            DuplicateItem(tmp_path / "book.zip", True),
            control=control,
        )
    extract.assert_not_called()


@pytest.fixture
def pixel_deduper(ext_config, dedupe_config):
    """固定模型输出，同时保留真实解码、像素预处理和输出归一化。"""
    deduper = Deduplicator(ext_config, dedupe_config)
    session = MagicMock()
    session.get_inputs.return_value = [MagicMock(name="input")]
    session.get_inputs.return_value[0].name = "input"
    session.run.return_value = [np.array([[1.0, 3.0, 7.0, 11.0]], dtype=np.float32)]
    deduper.ort_session = session
    return deduper


def _expected_cover_tensor(pixels):
    values = np.asarray(pixels, dtype=np.float32) / np.float32(255.0)
    values -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    values /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return values.transpose(2, 0, 1)[None, ...]


@pytest.mark.parametrize("source_kind", ["directory", "zip", "7z"])
def test_cover_exif_matches_displayed_pixels(tmp_path, pixel_deduper, source_kind):
    """同一显示方向的非方形图片必须产生相同的实际模型输入。"""
    pixels = np.arange(9 * 5 * 3, dtype=np.uint8).reshape(5, 9, 3)
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    with Image.fromarray(pixels) as reference:
        reference.save(reference_dir / "page.png")
        with reference.resize((224, 224)) as resized:
            expected = _expected_cover_tensor(resized)
        with reference.transpose(Image.Transpose.ROTATE_90) as raw:
            exif = Image.Exif()
            exif[274] = 6
            with io.BytesIO() as stream:
                raw.save(stream, format="PNG", exif=exif)
                encoded = stream.getvalue()

    reference_embedding = pixel_deduper._extract_embedding(
        DuplicateItem(reference_dir, False)
    )
    reference_tensor = pixel_deduper.ort_session.run.call_args.args[1]["input"]
    np.testing.assert_allclose(reference_tensor, expected, rtol=0, atol=1e-6)

    source = tmp_path / "oriented"
    if source_kind == "directory":
        source.mkdir()
        (source / "page.png").write_bytes(encoded)
    elif source_kind == "zip":
        source = source.with_suffix(".zip")
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("page.png", encoded)
    else:
        source = source.with_suffix(".7z")
        source.touch()
        pixel_deduper.archive_handler.seven_zip = "7z"

    with patch("koma.core.archive.subprocess.run") as run:
        run.side_effect = [
            MagicMock(returncode=0, stdout="Path = page.png\n"),
            MagicMock(returncode=0, stdout=encoded),
        ]
        embedding = pixel_deduper._extract_embedding(
            DuplicateItem(source, source_kind != "directory")
        )
    tensor = pixel_deduper.ort_session.run.call_args.args[1]["input"]
    assert tensor.dtype == np.float32
    assert tensor.shape == (1, 3, 224, 224)
    np.testing.assert_allclose(tensor, reference_tensor, rtol=0, atol=1e-6)
    np.testing.assert_allclose(embedding, reference_embedding, rtol=0, atol=1e-7)
    output = np.array([1.0, 3.0, 7.0, 11.0], dtype=np.float32)
    output = (output - output.mean()) / (output.std() + 1e-8)
    np.testing.assert_allclose(embedding, output / np.linalg.norm(output))


@pytest.mark.parametrize(
    ("mode", "color", "displayed"),
    [
        ("RGB", (12, 34, 56), (12, 34, 56)),
        ("L", 64, (64, 64, 64)),
        ("RGBA", (240, 20, 60, 128), (247, 137, 157)),
        ("LA", (80, 64), (211, 211, 211)),
        ("P", 0, (255, 255, 255)),
    ],
)
def test_cover_grayscale_and_transparency_use_displayed_rgb(
    tmp_path, pixel_deduper, mode, color, displayed
):
    """验证灰度和透明图片的实际输入值，而非仅验证张量维数。"""
    folder = tmp_path / mode
    folder.mkdir()
    with Image.new(mode, (7, 3), color) as image:
        if mode == "P":
            image.putpalette([0, 0, 0] * 256)
            image.info["transparency"] = 0
        image.save(folder / "page.png")
    assert pixel_deduper._extract_embedding(DuplicateItem(folder, False)) is not None
    tensor = pixel_deduper.ort_session.run.call_args.args[1]["input"]
    expected = _expected_cover_tensor(np.full((224, 224, 3), displayed, dtype=np.uint8))
    assert tensor.dtype == np.float32
    np.testing.assert_allclose(tensor, expected, rtol=0, atol=1e-6)


def test_directory_cover_skips_bad_first_image_naturally(
    tmp_path, pixel_deduper, caplog
):
    with Image.new("RGB", (7, 3), "blue") as image, io.BytesIO() as stream:
        image.save(stream, format="PNG")
        encoded = stream.getvalue()
    # 保留 PNG 头，仅截断像素数据，确保连延迟解码失败也会尝试下一张。
    (tmp_path / "1.png").write_bytes(encoded[: encoded.index(b"IDAT") + 5])
    for name, color in [("10.png", "blue"), ("2.png", "red"), ("cover.png", "green")]:
        with Image.new("RGB", (7, 3), color) as image:
            image.save(tmp_path / name)
    with caplog.at_level(logging.WARNING):
        embedding = pixel_deduper._extract_embedding(DuplicateItem(tmp_path, False))
    assert embedding is not None
    tensor = pixel_deduper.ort_session.run.call_args.args[1]["input"]
    expected = _expected_cover_tensor(
        np.full((224, 224, 3), (255, 0, 0), dtype=np.uint8)
    )
    np.testing.assert_allclose(tensor, expected, rtol=0, atol=1e-6)
    assert "1.png" in caplog.text


@pytest.mark.parametrize("has_broken_images", [False, True])
def test_directory_without_readable_cover_is_reported(
    tmp_path, pixel_deduper, caplog, has_broken_images
):
    if has_broken_images:
        for name in ("1.png", "2.png"):
            (tmp_path / name).write_bytes(b"broken")
    with caplog.at_level(logging.WARNING):
        assert pixel_deduper._extract_embedding(DuplicateItem(tmp_path, False)) is None
    pixel_deduper.ort_session.run.assert_not_called()
    assert "未找到可解码封面" in caplog.text
    assert str(tmp_path) in caplog.text


@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
def test_archive_cover_is_closed_after_inference(
    tmp_path, pixel_deduper, caplog, outcome
):
    """返回图片的所有权交给特征提取器，成功、失败和取消均释放。"""
    image = Image.new("RGB", (5, 7), "red")
    control = TaskControl("cover", lambda event: None)
    if outcome == "failure":
        pixel_deduper.ort_session.run.side_effect = RuntimeError("推理失败")
    elif outcome == "cancel":

        def cancel_inference(*args):
            control.cancel()
            return [np.array([[1.0, 2.0, 3.0]], dtype=np.float32)]

        pixel_deduper.ort_session.run.side_effect = cancel_inference
    item = DuplicateItem(tmp_path / "book.zip", True)
    with (
        patch.object(
            pixel_deduper.archive_handler, "extract_cover", return_value=image
        ),
        caplog.at_level(logging.WARNING),
    ):
        if outcome == "cancel":
            with pytest.raises(TaskCancelled):
                pixel_deduper._extract_embedding(item, control=control)
        else:
            embedding = pixel_deduper._extract_embedding(item, control=control)
            assert (embedding is None) == (outcome == "failure")
    with pytest.raises(ValueError):
        image.getpixel((0, 0))
    if outcome == "failure":
        assert "推理失败" in caplog.text
        assert str(item.path) in caplog.text


def test_directory_decode_failure_does_not_hide_cancellation(tmp_path, pixel_deduper):
    (tmp_path / "1.png").touch()
    control = TaskControl("cover", lambda event: None)

    def fail_decode(*args):
        control.cancel()
        raise OSError("解码中断")

    with (
        patch("koma.core.deduplicator.Image.open", side_effect=fail_decode) as decode,
        pytest.raises(TaskCancelled),
    ):
        pixel_deduper._extract_embedding(
            DuplicateItem(tmp_path, False), control=control
        )
    decode.assert_called_once()
    pixel_deduper.ort_session.run.assert_not_called()


def test_cover_short_circuit_preserves_full_pairwise_groups(
    tmp_path, ext_config, dedupe_config
):
    """对照旧的逐簇最小点积结果，拒绝某簇后不再比较其余成员。"""
    vectors = [
        np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
        for angle in (0, 5, 60, 65, 120, 10, 70, 125, 30, 180, 185, 55)
    ]
    items = [
        DuplicateItem(tmp_path / f"book{index}.zip", True)
        for index in range(len(vectors))
    ]
    original_dot = np.dot
    reference = []
    full_comparisons = 0
    for index, vector in enumerate(vectors):
        best_index, best_similarity = -1, -1.0
        for cluster_index, cluster in enumerate(reference):
            similarity = min(
                original_dot(vector, vectors[member]) for member in cluster
            )
            full_comparisons += len(cluster)
            if similarity > best_similarity:
                best_index, best_similarity = cluster_index, similarity
        if best_similarity >= 0.85:
            reference[best_index].append(index)
        else:
            reference.append([index])
    expected = {
        frozenset(items[index].path for index in cluster)
        for cluster in reference
        if len(cluster) > 1
    }
    deduper = Deduplicator(ext_config, dedupe_config)
    with (
        patch.object(deduper, "_extract_embedding", side_effect=vectors),
        patch("koma.core.deduplicator.np.dot", wraps=original_dot) as dot,
    ):
        results = deduper._run_cover_mode(items, 85)
    assert {
        frozenset(item.path for item in group) for group in results.values()
    } == expected
    assert dot.call_count < full_comparisons
    compared = {(id(call.args[0]), id(call.args[1])) for call in dot.call_args_list}
    assert (id(vectors[2]), id(vectors[0])) in compared
    assert (id(vectors[2]), id(vectors[1])) not in compared


@pytest.mark.parametrize(
    ("candidate", "chosen"),
    [([0.6, 0.6, math.sqrt(0.28)], "book2.zip"), ([0.6, 0.8, 0.0], "book10.zip")],
)
def test_cover_natural_order_keeps_best_score_and_first_tie(
    tmp_path, ext_config, dedupe_config, candidate, chosen
):
    for name in ("book10.zip", "book20.zip", "book2.zip"):
        (tmp_path / name).touch()
    vectors = {
        "book2.zip": np.array([1.0, 0.0, 0.0]),
        "book10.zip": np.array([0.0, 1.0, 0.0]),
        "book20.zip": np.array(candidate),
    }
    deduper = Deduplicator(ext_config, dedupe_config)
    with (
        patch.object(deduper, "_init_onnx"),
        patch.object(
            deduper,
            "_extract_embedding",
            side_effect=lambda item: vectors.get(item.path.name),
        ),
    ):
        results = deduper.run([tmp_path], mode="cover", similarity_threshold=50)
    assert [{item.path.name for item in group} for group in results.values()] == [
        {chosen, "book20.zip"}
    ]


def test_cover_comparison_cancellation_stops_within_cluster(
    tmp_path, ext_config, dedupe_config
):
    control = TaskControl("cover", lambda event: None)
    deduper = Deduplicator(ext_config, dedupe_config)
    items = [DuplicateItem(tmp_path / f"book{index}.zip", True) for index in range(4)]
    vectors = [np.array([1.0, 0.0]) for _ in items]
    original_dot = np.dot
    comparisons = 0

    def cancel_during_comparison(left, right):
        nonlocal comparisons
        comparisons += 1
        if comparisons == 3:
            control.cancel()
        return original_dot(left, right)

    with (
        patch.object(deduper, "_extract_embedding", side_effect=vectors) as extract,
        patch("koma.core.deduplicator.np.dot", side_effect=cancel_during_comparison),
        pytest.raises(TaskCancelled),
    ):
        deduper._run_cover_mode(items, 85, control=control)
    assert comparisons == 3
    assert extract.call_count == 3


def test_cover_non_finite_similarity_cannot_join_cluster(
    tmp_path, ext_config, dedupe_config
):
    """非数点积不算过阈值，也不能阻挡后续有效封面正常成组。"""
    items = [DuplicateItem(tmp_path / f"book{index}.zip", True) for index in range(3)]
    vectors = [
        np.array([1.0, 0.0]),
        np.array([np.nan, 0.0]),
        np.array([1.0, 0.0]),
    ]
    deduper = Deduplicator(ext_config, dedupe_config)
    with patch.object(deduper, "_extract_embedding", side_effect=vectors):
        results = deduper._run_cover_mode(items, 85)
    assert [{item.path for item in group} for group in results.values()] == [
        {items[0].path, items[2].path}
    ]
