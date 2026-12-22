"""真实小图与隔离推理后端验证正式处理的文件事务边界。"""

import csv
import hashlib
import json
import logging
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from koma.config import GlobalConfig
from koma.core.operation_models import UpscaleOptions
from koma.core.results import Status, format_size
from koma.core.task import TaskControl
from koma.core.upscale import processor as module
from koma.core.upscale.engine import PageResult, decode_page
from koma.core.upscale.processor import UpscaleProcessor
from koma.core.upscale.source import SourceInventory, stamp


class MemoryStore:
    def __init__(self, root):
        self.root = root
        self.cache_root = root.parent.parent / "cache" / "upscale"
        self.leases = []
        self.verified = []

    @contextmanager
    def lease(self, ids, *, include_cli=False):
        self.leases.append(ids)
        yield

    def verify_files(self, model_id, weight_ids=None):
        self.verified.append((model_id, weight_ids))


class PixelEngine:
    def __init__(self):
        self.calls = []
        self.batches = []
        self.prepared = []
        self.after_page = None
        self.networks = []
        self.prepared_networks = []
        self.failure = None
        self.released = False

    def prepare(
        self, model_id, *, scale, device, height=1, network="", denoise_level=-1
    ):
        self.prepared.append((model_id, scale, height))
        self.prepared_networks.append((model_id, network, device))

    def release(self):
        self.released = True

    def process_batch(self, requests, *, device, control):
        self.batches.append(tuple(requests))
        for request in requests:
            yield self.process(
                request.source,
                request.target_png,
                model_id=request.model_id,
                scale=request.scale,
                device=device,
                control=control,
                network=request.network,
                decoded=decode_page(request.source),
            )

    def process(
        self,
        source,
        target,
        *,
        model_id,
        scale,
        device,
        control,
        decoded=None,
        network="",
    ):
        self.calls.append((source, model_id, scale))
        self.networks.append((model_id, network, device))
        page = decoded or decode_page(source)
        if self.failure:
            return PageResult(
                model_id,
                "test",
                "test",
                page.info.input_size,
                (0, 0),
                1,
                None,
                Status.FAILED,
                self.failure,
            )
        pixels = np.repeat(np.repeat(page.pixels, scale, axis=0), scale, axis=1)
        Image.fromarray(pixels).save(target, format="PNG")
        if self.after_page:
            self.after_page()
        return PageResult(
            model_id,
            "test",
            "test",
            page.info.input_size,
            (pixels.shape[1], pixels.shape[0]),
            1,
            target,
            Status.SUCCEEDED,
        )


@pytest.fixture
def setup(tmp_path):
    config = GlobalConfig(config_dir=tmp_path / "settings")
    source = tmp_path / "漫画 输入"
    source.mkdir()
    store = MemoryStore(config.config_dir / "models" / "upscale")
    engine = PixelEngine()
    processor = UpscaleProcessor(config, store, engine)
    control = TaskControl("upscale", lambda _: None)
    return source, tmp_path / "高清 结果", processor, store, engine, control


def image(path, color=(42, 42, 42), mode="RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, (5, 7), color).save(path)
    return path


def run(setup, options=None, **kwargs):
    source, target, processor, _, _, control = setup
    return processor.run(
        source,
        target,
        options or UpscaleOptions(export_csv=False),
        control=control,
        emit=lambda _: None,
        **kwargs,
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("device", ["cpu", "gpu:" + "1" * 32])
def test_grayscale_rgb_routes_per_page_and_preserves_metadata_source(setup, device):
    source, target, processor, store, engine, _ = setup
    processor.config.upscaler.device = device
    gray = image(source / "正文.jpg")
    color = image(source / "封面.png", (255, 0, 0))
    before = {path: digest(path) for path in (gray, color)}
    result = run(setup)
    assert result.status == "succeeded"
    assert [(path.name, model) for path, model, _ in engine.calls] == [
        ("封面.png", "illustrationjanai-denoise"),
        ("正文.jpg", "mangajanai"),
    ]
    for path in target.glob("*.png"):
        with Image.open(path) as output:
            assert output.format == "PNG" and output.size == (10, 14)
    assert before == {path: digest(path) for path in before}
    assert result.stats["upscaled_bw"] == result.stats["upscaled_color"] == 1
    assert all(
        row.action == "upscale" and row.status == Status.SUCCEEDED
        for row in result.conversion_results
    )
    assert store.leases == [("illustrationjanai-denoise", "mangajanai")]
    assert engine.released
    assert {entry[2] for entry in engine.prepared_networks} == {device}
    assert {entry[2] for entry in engine.networks} == {device}


@pytest.mark.parametrize("preserve", [True, False])
def test_none_and_whitelist_are_byte_preserving(setup, preserve):
    source, target, _, _, engine, _ = setup
    color = image(source / "彩页.jpg", (255, 0, 0))
    gray = image(source / "正文.png")
    (source / "ComicInfo.XML").write_bytes(b"metadata\x00\xff")
    (source / "readme.txt").write_bytes(b"read me")
    (source / "ignored.url").write_bytes(b"ignored")
    result = run(
        setup,
        UpscaleOptions(
            color_model="none", preserve_whitelist=preserve, export_csv=False
        ),
    )
    assert result.status == "succeeded", result.issues
    assert (target / color.name).read_bytes() == color.read_bytes()
    assert len(engine.calls) == 1 and engine.calls[0][0] == gray
    assert not (target / color.name).samefile(color)
    assert (target / "ComicInfo.XML").exists() is preserve
    assert (target / "readme.txt").exists() is preserve
    assert not (target / "ignored.url").exists()
    assert (source / "ignored.url").exists()
    assert result.stats["whitelist_copied"] == (2 if preserve else 0)
    skipped = {
        Path(row.file).name: row
        for row in result.conversion_results
        if row.status == Status.SKIPPED
    }
    expected_skipped = {"ignored.url"}
    if not preserve:
        expected_skipped.update({"ComicInfo.XML", "readme.txt"})
    assert set(skipped) == expected_skipped
    assert all(
        row.action == "skip" and row.output_path is None for row in skipped.values()
    )
    assert all(row.error for row in skipped.values())
    assert result.stats["copied_pages"] == 1


@pytest.mark.parametrize(
    "options",
    [
        UpscaleOptions(bw_model="none", color_model="none"),
        UpscaleOptions(scale=True),
        UpscaleOptions(bw_denoise_level=True),
        UpscaleOptions(color_denoise_level=0),
        UpscaleOptions(bw_model="realcugan", scale=4, bw_denoise_level=1),
    ],
)
def test_invalid_options_never_start_inference(setup, options):
    source, target, _, _, engine, _ = setup
    image(source / "1.png")
    result = run(setup, options)
    assert result.status == "failed" and not engine.calls and not target.exists()


@pytest.mark.parametrize("kind", ["png_name", "file_directory", "case"])
def test_collisions_fail_before_lease_or_inference(setup, kind):
    source, target, _, store, engine, _ = setup
    image(source / "001.jpg")
    if kind == "png_name":
        # 即使前面已经够一整批，仍要在推理前发现后面的冲突。
        for index in range(32):
            image(source / "000" / f"{index}.png")
        image(source / "001.png")
    elif kind == "file_directory":
        image(source / "001.png" / "inner.png")
    else:
        candidate = source / "001.JPG"
        if candidate.exists():
            pytest.skip("大小写不敏感文件系统无法创建独立别名")
        image(candidate)
    result = run(setup)
    assert result.status == "failed"
    assert not target.exists() and not engine.calls and not store.leases
    assert "冲突" in result.issues[0].message


@pytest.mark.parametrize("relation", ["inside", "ancestor", "managed"])
def test_unsafe_output_relationships_are_rejected(setup, relation):
    source, target, processor, store, engine, control = setup
    image(source / "1.png")
    target = (
        source / "output"
        if relation == "inside"
        else source.parent
        if relation == "ancestor"
        else store.root / "output"
    )
    result = processor.run(
        source, target, UpscaleOptions(), control=control, emit=lambda _: None
    )
    assert result.status == "failed" and not engine.calls


def test_source_and_output_parent_links_are_rejected(setup):
    source, target, processor, _, engine, control = setup
    image(source / "1.png")
    link = source.parent / "linked"
    try:
        link.symlink_to(source, target_is_directory=True)
    except OSError:
        pytest.skip("当前环境不能创建符号链接")
    with pytest.raises(ValueError, match="链接"):
        stamp(link / "1.png")
    result = processor.run(
        link, target, UpscaleOptions(), control=control, emit=lambda _: None
    )
    assert result.status == "failed"
    result = processor.run(
        source, link / "out", UpscaleOptions(), control=control, emit=lambda _: None
    )
    assert result.status == "failed" and not engine.calls


def test_recursive_source_link_is_not_followed(setup):
    source, target, _, _, engine, _ = setup
    actual = image(source / "1.png")
    try:
        (source / "2.png").symlink_to(actual)
    except OSError:
        pytest.skip("当前环境不能创建符号链接")
    result = run(setup)
    assert result.status == "failed" and not engine.calls and not target.exists()


def test_chinese_archive_keeps_members_separate_from_same_named_folder(setup):
    source, target, _, _, _, _ = setup
    image(source / "中文 包" / "folder.png")
    picture = image(source.parent / "zip-page.png")
    archive = source / "中文 包.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(picture, "内层/001.jpg")
        stream.writestr("ComicInfo.XML", b"metadata")
        stream.writestr("nested.cbz", b"not expanded")
        stream.writestr("新建 Microsoft Word 文档.docx", b"Word document")
    before = digest(archive)
    result = run(setup)
    assert result.status == "succeeded"
    assert (target / "中文 包" / "folder.png").exists()
    with zipfile.ZipFile(target / "中文 包.zip") as stream:
        assert set(stream.namelist()) >= {"内层/001.png", "ComicInfo.XML"}
        assert stream.read("ComicInfo.XML") == b"metadata"
        assert not {"nested.cbz", "新建 Microsoft Word 文档.docx"} & set(
            stream.namelist()
        )
    change = next(
        change
        for change in result.path_changes
        if change.source_member == "内层/001.jpg"
    )
    assert change.old_path == archive and change.new_member == "内层/001.png"
    assert change.new_path == target / "中文 包.zip"
    assert digest(archive) == before


def test_direct_archive_preserves_internal_root_and_stable_page_id(setup):
    source, target, processor, _, _, control = setup
    picture = image(source / "1.png")
    archive = source.parent / "输入.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(picture, "book/1.png")
    config = processor.config
    first = SourceInventory(
        config,
        archive,
        source.parent / "inventory1",
        include_archives=False,
        preserve_whitelist=True,
        control=control,
    )
    second = SourceInventory(
        config,
        archive,
        source.parent / "inventory2",
        include_archives=False,
        preserve_whitelist=True,
        control=control,
    )
    page = first.batches[archive].pages[0]
    assert page.page_id == second.batches[archive].pages[0].page_id
    assert page.key == archive.as_posix() + "!/book/1.png"
    assert page.relative == Path("book/1.png")
    assert not any((source.parent / "inventory1").iterdir())
    result = processor.run(
        archive,
        target,
        UpscaleOptions(export_csv=False),
        control=control,
        emit=lambda _: None,
    )
    assert result.status == "succeeded"
    with zipfile.ZipFile(target / "输入.zip") as stream:
        assert "book/1.png" in stream.namelist()


@pytest.mark.parametrize(
    "members",
    [
        ["../outside.png"],
        ["/absolute.png"],
        ["A.png", "a.png"],
        ["a.png", "a.png/b.png"],
    ],
)
def test_archive_unsafe_members_fail_before_inference(setup, members):
    source, target, _, _, engine, _ = setup
    archive = source / "bad.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        for name in members:
            stream.writestr(name, b"invalid")
    result = run(setup)
    assert result.status == "failed" and not engine.calls and not target.exists()
    assert not (source.parent / "outside.png").exists()


@pytest.mark.parametrize("kind", ["16bit", "animated", "corrupt", "multiframe"])
def test_unsupported_pages_are_preserved_with_warning(setup, kind):
    source, target, _, _, engine, _ = setup
    if kind == "16bit":
        path = source / "page.png"
        Image.fromarray(np.full((3, 5), 1024, dtype=np.uint16)).save(path)
    elif kind in {"animated", "multiframe"}:
        path = source / ("page.gif" if kind == "animated" else "page.tiff")
        frames = [Image.new("RGB", (5, 7), color) for color in ("black", "white")]
        frames[0].save(path, save_all=True, append_images=frames[1:])
    else:
        path = source / "page.jpg"
        path.write_bytes(b"broken image")
    result = run(setup)
    assert result.status == "succeeded" and not engine.calls
    assert (target / path.name).read_bytes() == path.read_bytes()
    assert result.conversion_results[0].status == Status.WARNING
    assert result.conversion_results[0].error
    assert result.stats["retained_unsupported"] == 1


def test_existing_output_is_not_overwritten(setup):
    source, target, _, _, _, _ = setup
    image(source / "1.png")
    target.mkdir()
    (target / "sentinel").write_bytes(b"unchanged")
    result = run(setup)
    assert result.status == "succeeded"
    assert result.published_paths == (target.with_name(target.name + " (2)"),)
    assert (target / "sentinel").read_bytes() == b"unchanged"


@pytest.mark.parametrize("failure", ["backend", "copy", "wrong_canvas", "corrupt_png"])
def test_page_failure_removes_incomplete_output(setup, monkeypatch, failure):
    source, target, processor, _, engine, _ = setup
    image(source / "1.png")
    options = UpscaleOptions(export_csv=False)
    if failure == "backend":
        engine.failure = "真实后端错误"
    elif failure == "copy":
        options.bw_model = "none"
        monkeypatch.setattr(
            processor,
            "_copy",
            lambda *args: (_ for _ in ()).throw(OSError("copy failed")),
        )
    else:

        def damage():
            output = engine.batches[-1][0].target_png
            if failure == "corrupt_png":
                output.write_bytes(output.read_bytes()[:-12])
            else:
                Image.new("RGB", (1, 1)).save(output)

        engine.after_page = damage
    result = run(setup, options)
    assert result.status == "failed" and not (target / "1.png").exists()
    assert not result.published_paths and not result.path_changes
    assert result.conversion_results[-1].output_path is None
    assert result.stats["failed"] == 1
    assert result.conversion_results[-1].action == (
        "copy" if failure == "copy" else "upscale"
    )
    assert (source / "1.png").exists()


@pytest.mark.parametrize("moment", ["page", "report", "before_commit"])
def test_cancel_removes_only_this_runs_workspace(setup, monkeypatch, moment):
    source, target, _, _, engine, control = setup
    page = image(source / "1.png")
    before = digest(page)
    user_file = target / "保留.txt"
    if moment == "page":

        def cancel():
            user_file.write_bytes(b"owner")
            control.cancel()

        engine.after_page = cancel
    elif moment == "report":
        original = module.write_report

        def write(*args):
            result = original(*args)
            control.cancel()
            return result

        monkeypatch.setattr(module, "write_report", write)
    else:
        original_verify = SourceInventory.verify

        def verify(self, archive=None):
            original_verify(self, archive)
            if any(target.glob(".koma-upscale-*/publish/*.csv")):
                control.cancel()

        monkeypatch.setattr(SourceInventory, "verify", verify)
    result = run(setup, UpscaleOptions(export_csv=True))
    assert result.status == "cancelled" and not result.issues
    assert not list(target.parent.glob(".koma-*"))
    if moment == "page":
        assert list(target.iterdir()) == [user_file]
        assert user_file.read_bytes() == b"owner"
        actual = target.with_name(target.name + " (2)")
    else:
        actual = target
    assert result.published_paths == (actual,)
    assert result.path_changes[0].new_path == actual / page.name
    assert set(actual.iterdir()) == {actual / page.name, result.report_paths[0]}
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        assert next(csv.DictReader(stream))["新文件"] == (actual / page.name).as_posix()
    assert digest(page) == before


def test_late_cancel_after_report_commit_still_succeeds(setup, monkeypatch):
    source, target, _, _, _, control = setup
    image(source / "1.png")
    original = module.publish_staged_contents

    def publish(staged, final, *, check_owned):
        original(staged, final, check_owned=check_owned)
        control.cancel()

    monkeypatch.setattr(module, "publish_staged_contents", publish)
    result = run(setup, UpscaleOptions(export_csv=True))
    assert result.status == "succeeded" and (target / "1.png").exists()
    assert result.report_paths[0].is_file()


@pytest.mark.parametrize("change", ["page", "new_file", "archive"])
def test_source_changes_stop_processing_and_preserve_completed_pages(setup, change):
    source, target, _, _, engine, _ = setup
    page = image(source / "1.png")
    archive = source / "book.cbz"
    if change == "archive":
        with zipfile.ZipFile(archive, "w") as stream:
            stream.write(page, "inside.png")

    def mutate():
        if change == "page":
            page.write_bytes(b"changed")
        elif change == "new_file":
            (source / "new.txt").write_bytes(b"new")
        else:
            with zipfile.ZipFile(archive, "a") as stream:
                stream.writestr("new.txt", b"new")

    engine.after_page = mutate
    result = run(setup)
    assert result.status == "failed" and not (target / "1.png").exists()
    assert not result.path_changes and not result.published_paths
    recovery = next(
        Path(issue.path) for issue in result.issues if "恢复区" in issue.message
    )
    assert list(target.iterdir()) == [recovery]
    with Image.open(recovery / "results/1.png") as output:
        assert output.size == (10, 14)
    assert not (recovery / "inputs").exists()
    assert "变化" in result.issues[0].message


def test_report_groups_images_and_whitelist_in_natural_source_order(setup):
    source, target, _, _, _, _ = setup
    last = image(source / "A 第10册" / "1.png")
    second = image(source / "A 第2册" / "10.png")
    first = image(source / "A 第2册" / "2.png")
    metadata = first.parent / "readme.txt"
    metadata.write_bytes(b"metadata")
    archive = source / "B 第2册.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(second, "章节/10.png")
        stream.write(first, "章节/2.png")
        stream.writestr("章节/ComicInfo.XML", b"archive metadata")
        stream.writestr("新建 Microsoft Word 文档.docx", b"not whitelisted")
    result = run(setup, UpscaleOptions(export_csv=True))
    assert result.status == "succeeded", result.issues
    expected = [
        first.as_posix(),
        second.as_posix(),
        metadata.as_posix(),
        last.as_posix(),
        f"{archive.as_posix()}!/新建 Microsoft Word 文档.docx",
        f"{archive.as_posix()}!/章节/2.png",
        f"{archive.as_posix()}!/章节/10.png",
        f"{archive.as_posix()}!/章节/ComicInfo.XML",
    ]
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["源文件"] for row in rows] == expected
    skipped = next(
        row for row in result.conversion_results if row.status == Status.SKIPPED
    )
    assert skipped.status == Status.SKIPPED
    assert skipped.error == "非图片且不在白名单中"
    assert skipped.output_path is None and skipped.action == "skip"
    assert [row.file for row in result.conversion_results] == expected
    assert all("\\" not in row[field] for row in rows for field in ("源文件", "新文件"))
    with zipfile.ZipFile(target / "B 第2册.zip") as stream:
        assert "新建 Microsoft Word 文档.docx" not in stream.namelist()


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_page_logs_show_relative_path_resolutions_and_status(setup, caplog, outcome):
    source, _, _, _, engine, _ = setup
    image(source / "章节2" / "001.png")
    options = UpscaleOptions(export_csv=False)
    if outcome == "failure":
        engine.failure = "推理失败\n设备错误"
    with caplog.at_level(logging.INFO, logger="koma"):
        result = run(setup, options)
    expected_status = Status.FAILED if outcome == "failure" else Status.SUCCEEDED
    dimensions = "-" if outcome == "failure" else "10×14"
    messages = [record.getMessage() for record in caplog.records]
    pages = [message for message in messages if message.startswith("章节2/001.png | ")]
    assert len(pages) == 1
    assert pages[0].startswith(
        f"章节2/001.png | 5×7 | {dimensions} | {expected_status.value}"
    )
    if outcome == "failure":
        assert result.status == "failed" and not result.published_paths
        assert "推理失败；设备错误" in pages[0]


@pytest.mark.parametrize(
    ("direct_archive", "compression"),
    [(False, zipfile.ZIP_STORED), (True, zipfile.ZIP_DEFLATED)],
)
def test_archive_summary_and_csv_count_member_bytes_only(
    setup, caplog, compression, direct_archive
):
    source, target, processor, _, _, control = setup
    ordinary = image(source / "普通页.png")
    archive = source / "书.cbz"
    metadata = b"metadata" * 100
    with zipfile.ZipFile(archive, "w", compression=compression) as stream:
        stream.write(ordinary, "2.png")
        stream.write(ordinary, "10.png")
        stream.writestr("readme.txt", metadata)
        stream.writestr("ignored.docx", b"not selected" * 100)
    original = archive.read_bytes()
    (source / "ignored.docx").write_bytes(b"not selected" * 100)
    original_size = ordinary.stat().st_size * (2 + (not direct_archive)) + len(metadata)
    with caplog.at_level(logging.INFO, logger="koma"):
        result = processor.run(
            archive if direct_archive else source,
            target,
            UpscaleOptions(export_csv=True),
            control=control,
            emit=lambda _event: None,
        )
    assert result.status == "succeeded", result.issues
    with zipfile.ZipFile(target / "书.zip") as stream:
        output_size = sum(entry.file_size for entry in stream.infolist())
        assert set(stream.namelist()) == {"2.png", "10.png", "readme.txt"}
    if not direct_archive:
        output_size += (target / ordinary.name).stat().st_size
    assert f"总原体积: {format_size(original_size)}" in caplog.text
    assert f"总新体积: {format_size(output_size)}" in caplog.text
    assert "书.cbz!/2.png | 5×7 | 10×14 | ✅ 成功" in caplog.text
    assert "书.cbz!/10.png | 5×7 | 10×14 | ✅ 成功" in caplog.text
    assert "书.cbz!/ignored.docx | - | - | ⏭️ 跳过" in caplog.text
    assert "书.cbz | - | - | ⏭️ 跳过" not in caplog.text
    assert "书.cbz!/readme.txt | - | - | ↔️ 复制" in caplog.text
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as report:
        rows = list(csv.DictReader(report))
    expected = {
        f"{archive.as_posix()}!/2.png",
        f"{archive.as_posix()}!/10.png",
        f"{archive.as_posix()}!/readme.txt",
        f"{archive.as_posix()}!/ignored.docx",
    }
    if not direct_archive:
        expected.update({ordinary.as_posix(), (source / "ignored.docx").as_posix()})
    assert {row["源文件"] for row in rows} == expected
    assert (
        sum(
            row.in_size
            for row in result.conversion_results
            if row.status != Status.SKIPPED
        )
        == original_size
    )
    assert sum(row.out_size for row in result.conversion_results) == output_size
    skipped_rows = [row for row in rows if row["状态"] == Status.SKIPPED.value]
    assert len(skipped_rows) == (1 if direct_archive else 2)
    assert all(row["新文件"] == "" and row["新大小(KB)"] == "" for row in skipped_rows)
    assert all(row["比例%"] == "" for row in skipped_rows)
    assert archive.read_bytes() == original


@pytest.mark.parametrize("members", [{}, {"empty/": b""}, {"ignored.docx": b"ignored"}])
def test_empty_archive_is_not_an_extra_file_or_size_in_summary(setup, caplog, members):
    source, target, _, _, _, _ = setup
    page = image(source / "001.png")
    archive = source / "空包.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        for name, content in members.items():
            stream.writestr(name, content)
    with caplog.at_level(logging.INFO, logger="koma"):
        result = run(setup, UpscaleOptions(export_csv=True))
    expected_rows = 2 if "ignored.docx" in members else 1
    assert len(result.conversion_results) == expected_rows
    assert result.conversion_results[0].file == page.as_posix()
    if expected_rows == 2:
        skipped = result.conversion_results[1]
        assert skipped.file == f"{archive.as_posix()}!/ignored.docx"
        assert skipped.status == Status.SKIPPED
    assert f"总原体积: {format_size(page.stat().st_size)}" in caplog.text
    assert (
        f"总新体积: {format_size((target / page.name).stat().st_size)}" in caplog.text
    )
    assert "总计: 1 | 成功: 1" in caplog.text
    assert not any(
        record.getMessage().startswith("空包.cbz | ") for record in caplog.records
    )


@pytest.mark.parametrize("external", [False, True])
def test_report_failure_respects_whole_directory_commit(setup, monkeypatch, external):
    source, target, processor, _, _, _ = setup
    image(source / "1.png")
    original = processor._publish_report if external else processor._copy

    def publish(staged, final, *args):
        if external or final.suffix == ".csv":
            raise OSError("report denied")
        return original(staged, final, *args)

    monkeypatch.setattr(processor, "_publish_report" if external else "_copy", publish)
    result = run(
        setup,
        UpscaleOptions(export_csv=True),
        report_dir=source.parent / "reports" if external else None,
    )
    assert result.status == ("partial" if external else "failed")
    assert result.published_paths == ((target,) if external else ())
    assert (target / "1.png").exists() is external
    assert Path(result.issues[0].path).is_relative_to(target)
    if external:
        assert any("已发布" in issue.message for issue in result.issues)
    assert "报告" in result.issues[0].message
    assert Path(result.issues[0].path).read_bytes().startswith(b"\xef\xbb\xbf")


def test_target_race_reserves_another_directory_without_merging(setup):
    source, target, _, _, engine, _ = setup
    image(source / "1.png")
    engine.after_page = lambda: (target / "sentinel").write_bytes(b"existing")
    result = run(setup, UpscaleOptions(export_csv=True))
    assert result.status == "succeeded"
    assert (target / "sentinel").read_bytes() == b"existing"
    assert not (target / "1.png").exists()
    actual = target.with_name(target.name + " (2)")
    assert result.published_paths == (actual,)
    assert result.path_changes[0].new_path == actual / "1.png"
    assert (actual / "1.png").is_file()
    assert list(target.iterdir()) == [target / "sentinel"]
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        assert next(csv.DictReader(stream))["新文件"] == (actual / "1.png").as_posix()


def test_archive_staging_does_not_collide_with_real_directory(setup):
    source, target, _, _, _, _ = setup
    page = image(source / "book(cbz)" / "folder.png")
    with zipfile.ZipFile(source / "book.cbz", "w") as stream:
        stream.write(page, "folder.png")
    result = run(setup)
    assert result.status == "succeeded"
    assert (target / "book(cbz)/folder.png").is_file()
    with zipfile.ZipFile(target / "book.zip") as stream:
        assert set(stream.namelist()) == {"folder.png"}
    ordinary_change = next(
        change for change in result.path_changes if change.source_member is None
    )
    archived_change = next(
        change for change in result.path_changes if change.source_member is not None
    )
    assert ordinary_change.new_path == target / "book(cbz)/folder.png"
    assert archived_change.new_path == target / "book.zip"
    assert archived_change.new_member == "folder.png"


def test_include_archives_false_does_not_extract_nested_packages(setup):
    source, target, _, _, engine, _ = setup
    image(source / "1.png")
    (source / "book.cbz").write_bytes(b"not opened")
    result = run(setup, UpscaleOptions(include_archives=False, export_csv=False))
    assert result.status == "succeeded" and len(engine.calls) == 1
    assert not (target / "book(cbz)").exists()
    assert result.stats["ignored_files"] == 1


def test_whitelist_matches_complete_casefold_name_only(setup):
    source, target, _, _, _, _ = setup
    image(source / "1.png")
    (source / "ComicInfo.XML").write_bytes(b"keep")
    (source / "other.ComicInfo.XML").write_bytes(b"ignore")
    (source / "readme.txt.bak").write_bytes(b"ignore")
    result = run(setup)
    assert result.status == "succeeded"
    assert (target / "ComicInfo.XML").read_bytes() == b"keep"
    assert not (target / "other.ComicInfo.XML").exists()
    assert not (target / "readme.txt.bak").exists()
    assert result.stats["whitelist_copied"] == 1


def test_missing_seven_zip_fails_before_extracting_or_inference(setup, monkeypatch):
    from koma.core.archive import ArchiveHandler

    source, target, _, _, engine, _ = setup
    (source / "book.rar").write_bytes(b"archive")
    monkeypatch.setattr(ArchiveHandler, "_find_7z", lambda _: None)
    result = run(setup)
    assert result.status == "failed" and not target.exists() and not engine.calls
    assert "7-Zip" in result.issues[0].message


def test_zip_symbolic_member_is_rejected(setup):
    source, target, _, _, engine, _ = setup
    info = zipfile.ZipInfo("link.png")
    info.create_system = 3
    info.external_attr = 0o120777 << 16
    with zipfile.ZipFile(source / "bad.cbz", "w") as stream:
        stream.writestr(info, "../outside")
    result = run(setup)
    assert result.status == "failed" and not target.exists() and not engine.calls


def test_webp_is_eligible_for_inference_not_passthrough(setup):
    source, target, _, _, engine, _ = setup
    image(source / "page.webp")
    result = run(setup)
    assert result.status == "succeeded" and len(engine.calls) == 1
    assert (target / "page.png").exists() and not (target / "page.webp").exists()


def test_grouped_inference_preserves_identity_and_defers_publication(
    setup, monkeypatch
):
    source, target, processor, _, engine, control = setup
    gray_first = image(source / "1.jpg")
    color = image(source / "2.png", color=(250, 10, 20))
    gray_last = image(source / "10.png")
    unsupported = source / "11.jpg"
    unsupported.write_bytes(b"broken page")
    (source / "readme.txt").write_bytes(b"ordinary metadata")
    archive = source / "book.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(gray_first, "chapter/1.jpg")
        stream.write(color, "chapter/2.png")
        stream.writestr("ComicInfo.XML", b"archive metadata")
    before = {path: digest(path) for path in source.rglob("*") if path.is_file()}
    batches = []
    original = engine.process_batch

    def infer(requests, **kwargs):
        batches.append(tuple(requests))
        (workspace,) = target.iterdir()
        assert workspace.name.startswith(".koma-upscale-")
        assert not list(target.parent.glob(".koma-*"))
        assert all(request.info is not None for request in requests)
        assert not (workspace / "inputs").exists()
        assert all(
            request.source.is_relative_to(workspace if request.owned_source else source)
            for request in requests
        )
        assert all(request.target_png.is_relative_to(workspace) for request in requests)
        yield from original(requests, **kwargs)

    monkeypatch.setattr(engine, "process_batch", infer)
    events = []

    def emit(event):
        if event.kind == "upscale_page" and event.payload["model_id"] != "none":
            assert not (target / "1.png").exists()
            assert event.payload["result_path"].is_file()
            events.append(event)

    result = processor.run(
        source,
        target,
        UpscaleOptions(export_csv=True),
        control=control,
        emit=emit,
    )
    assert result.status == "succeeded", result.issues
    assert [[request.source.name for request in batch] for batch in batches] == [
        [gray_first.name, gray_last.name],
        [color.name],
        ["1.jpg"],
        ["2.png"],
    ]
    assert [event.payload["effective_type"] for event in events] == [
        "bw",
        "bw",
        "color",
        "bw",
        "color",
    ]
    assert [row.file for row in result.conversion_results] == [
        gray_first.as_posix(),
        color.as_posix(),
        gray_last.as_posix(),
        unsupported.as_posix(),
        f"{archive.as_posix()}!/ComicInfo.XML",
        f"{archive.as_posix()}!/chapter/1.jpg",
        f"{archive.as_posix()}!/chapter/2.png",
        (source / "readme.txt").as_posix(),
    ]
    assert [
        change.old_path.as_posix()
        + (f"!/{change.source_member}" if change.source_member else "")
        for change in result.path_changes
    ] == [row.file for row in result.conversion_results]
    assert (target / unsupported.name).read_bytes() == unsupported.read_bytes()
    assert (target / "readme.txt").read_bytes() == b"ordinary metadata"
    with zipfile.ZipFile(target / "book.zip") as stream:
        assert {"chapter/1.png", "chapter/2.png", "ComicInfo.XML"} <= set(
            stream.namelist()
        )
    assert before == {path: digest(path) for path in before}
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        report = list(csv.reader(stream))
    assert all(len(row) == 7 for row in report)
    assert [row[0] for row in report[1:]] == [
        row.file for row in result.conversion_results
    ]


def test_first_batch_finishes_before_classifying_tail_and_keeps_same_stem_copy(
    setup, monkeypatch
):
    source, target, processor, _, engine, control = setup
    for index in range(34):
        image(source / f"{index:03}.png")
    copied = image(source / "033.jpg", (255, 0, 0))
    completed = []

    def decode(path):
        if path.name == "032.png":
            assert len(completed) == 32
            assert not (target / "000.png").exists()
        return decode_page(path)

    def emit(event):
        if event.kind == "upscale_page":
            completed.append(event.current)

    monkeypatch.setattr(module, "decode_page", decode)
    result = processor.run(
        source,
        target,
        UpscaleOptions(color_model="none", export_csv=False),
        control=control,
        emit=emit,
    )
    assert result.status == "succeeded", result.issues
    assert [len(batch) for batch in engine.batches] == [32, 2]
    assert completed == list(range(1, 36))
    assert (target / copied.name).read_bytes() == copied.read_bytes()
    with Image.open(target / "033.png") as output:
        assert output.size == (10, 14)


def test_none_and_whitelist_copy_wait_until_all_inference_succeeds(setup, monkeypatch):
    source, target, processor, _, engine, _ = setup
    gray = image(source / "1.png")
    gray_before = digest(gray)
    color = image(source / "2.jpg", color=(250, 10, 20))
    color_before = digest(color)
    (source / "readme.txt").write_bytes(b"metadata")
    copied = []
    original = processor._copy

    def copy(incoming, outgoing, control):
        copied.append(incoming)
        return original(incoming, outgoing, control)

    monkeypatch.setattr(processor, "_copy", copy)
    engine.failure = "inference failed"
    result = run(setup, UpscaleOptions(color_model="none", export_csv=False))
    assert result.status == "failed" and not (target / "readme.txt").exists()
    assert not copied and digest(gray) == gray_before
    assert digest(color) == color_before
    assert (source / "readme.txt").read_bytes() == b"metadata"


def test_shared_weight_is_prepared_once(setup):
    source, target, _, _, engine, _ = setup
    for index in range(5):
        image(source / f"{index}.png")
    result = run(setup)
    assert result.status == "succeeded"
    assert all((target / f"{index}.png").is_file() for index in range(5))
    assert len(engine.prepared) == 1


def test_source_inventory_tracks_ignored_files_without_altering_workspace(setup):
    source, _, processor, _, _, control = setup
    page = image(source / "1.png")
    ignored = source / "ignored.txt"
    ignored.write_bytes(b"original")
    workspace = source.parent / "inventory"
    workspace.mkdir()
    sentinel = workspace / "sentinel"
    sentinel.write_bytes(b"owner")
    inventory = SourceInventory(
        processor.config,
        source,
        workspace,
        include_archives=True,
        preserve_whitelist=True,
        control=control,
    )
    ignored.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="变化"):
        inventory.verify()
    assert page.exists() and sentinel.read_bytes() == b"owner"
    assert sorted(path.name for path in workspace.iterdir()) == ["sentinel"]


@pytest.mark.parametrize(("scale", "factor"), [(2, 5), (4, 18)])
def test_storage_precheck_uses_files_before_decoding_or_opening_archives(
    setup, monkeypatch, scale, factor
):
    source, target, _, store, engine, _ = setup
    page = source / "1.png"
    Image.new("L", (128, 128), 128).save(page)
    archive = source / "第2话.cbz"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as stream:
        stream.write(page, "2.png")
    (source / "ignored.bin").write_bytes(b"x" * 4096)
    (source / "readme.txt").write_bytes(b"keep")
    required = (page.stat().st_size + archive.stat().st_size) * factor + 4
    usage = SimpleNamespace(free=required + 1024 * 1024 - 1)
    monkeypatch.setattr(module.shutil, "disk_usage", lambda _: usage)
    options = UpscaleOptions(scale=scale, export_csv=False)
    with monkeypatch.context() as early:
        early.setattr(module, "decode_page", lambda *_: pytest.fail("预检前解码了图片"))
        early.setattr(
            "koma.core.upscale.source.open_zip",
            lambda *_: pytest.fail("预检前打开了归档"),
        )
        result = run(setup, options)
    assert result.status == "failed" and "空间不足" in result.issues[0].message
    assert not target.exists() and not store.leases and not engine.calls

    usage.free += 1
    result = run(setup, options)
    assert result.status == "succeeded", result.issues
    with Image.open(target / "1.png") as output:
        assert output.size == (128 * scale, 128 * scale)
    with zipfile.ZipFile(target / "第2话.zip") as stream:
        assert stream.namelist() == ["2.png"]


@pytest.mark.parametrize("completed", [False, True])
def test_archive_space_exhaustion_preserves_only_recoverable_work(
    setup, monkeypatch, completed
):
    source, target, _, _, engine, _ = setup
    archive = source / "漫画.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(image(source.parent / "1.png"), "1.png")
    before = digest(archive)
    usage = SimpleNamespace(free=64 * 1024**2)
    monkeypatch.setattr(module.shutil, "disk_usage", lambda _: usage)

    def exhaust():
        usage.free = 0

    if completed:
        engine.after_page = exhaust
    else:
        extract = SourceInventory.extract

        def extract_then_exhaust(*args):
            batch = extract(*args)
            exhaust()
            return batch

        monkeypatch.setattr(SourceInventory, "extract", extract_then_exhaust)

    result = run(setup)
    assert result.status == "failed" and not result.published_paths
    assert "空间不足" in result.issues[0].message and digest(archive) == before
    if completed:
        recovery = Path(result.issues[-1].path)
        assert list(target.iterdir()) == [recovery]
        with Image.open(next(recovery.rglob("contents/1.png"))) as output:
            assert output.size == (10, 14)
    else:
        assert not engine.calls and not target.exists()


@pytest.mark.parametrize("stage", ["hash", "prepare"])
def test_model_precheck_failure_has_no_output(setup, monkeypatch, stage):
    source, target, _, store, engine, _ = setup
    image(source / "1.png")

    def fail(*args, **kwargs):
        raise RuntimeError("固定权重或后端不兼容")

    monkeypatch.setattr(
        store if stage == "hash" else engine,
        "verify_files" if stage == "hash" else "prepare",
        fail,
    )
    result = run(setup)
    assert result.status == "failed" and not target.exists() and not engine.calls
    assert "不兼容" in result.issues[0].message


def test_report_staging_failure_retains_completed_data(setup, monkeypatch):
    source, target, _, _, _, _ = setup
    image(source / "1.png")

    def fail(*args):
        raise OSError("报告写入失败")

    monkeypatch.setattr(module, "write_report", fail)
    result = run(setup, UpscaleOptions(export_csv=True))
    assert result.status == "failed" and not (target / "1.png").exists()
    assert not result.path_changes and not result.published_paths
    assert result.stats["upscaled_bw"] == 1 and result.stats["failed"] == 1
    assert not result.report_paths
    assert "报告写入失败" in result.issues[0].message
    recovery = Path(result.issues[-1].path)
    assert list(target.iterdir()) == [recovery]
    assert (recovery / "publish/1.png").is_file()


def test_external_report_uses_destination_volume_staging_and_never_overwrites(
    setup, monkeypatch
):
    source, _, _, _, _, _ = setup
    image(source / "1.png")
    from uuid import UUID

    monkeypatch.setattr(module.time, "time", lambda: 123)
    monkeypatch.setattr(
        module.uuid, "uuid4", lambda: UUID("12345678-0000-0000-0000-000000000000")
    )
    directory = source.parent / "reports"
    directory.mkdir()
    existing = directory / "upscale_report_123_12345678.csv"
    existing.write_bytes(b"existing report")
    original = module.move_no_replace

    def publish(staged, final):
        if final.suffix == ".csv":
            assert staged.parent.parent == directory
        return original(staged, final)

    monkeypatch.setattr(module, "move_no_replace", publish)
    result = run(setup, UpscaleOptions(export_csv=True), report_dir=directory)
    assert result.status == "succeeded"
    assert existing.read_bytes() == b"existing report"
    assert result.report_paths[0].name == "upscale_report_123_12345678 (2).csv"
    assert result.report_paths[0].read_bytes().startswith(b"\xef\xbb\xbf")


def test_truncated_png_is_retained_not_a_batch_failure(setup):
    source, target, _, _, engine, _ = setup
    path = source / "truncated.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 8 + b"IHDR")
    result = run(setup)
    assert result.status == "succeeded" and not engine.calls
    assert (target / path.name).read_bytes() == path.read_bytes()
    assert result.conversion_results[0].status == Status.WARNING


def test_automatic_color_routing_does_not_desaturate_pixels(setup):
    source, target, _, _, engine, _ = setup
    image(source / "1.png", (250, 10, 20))
    result = run(setup)
    assert (
        result.status == "succeeded"
        and engine.calls[0][1] == "illustrationjanai-denoise"
    )
    with Image.open(target / "1.png") as output:
        assert output.convert("RGB").getpixel((0, 0)) == (250, 10, 20)


def test_cancelled_before_start_does_not_touch_input_or_publish(setup):
    source, target, _, _, engine, control = setup
    page = image(source / "1.png")
    before = digest(page)
    control.cancel()
    result = run(setup)
    assert result.status == "cancelled" and not target.exists() and not engine.calls
    assert digest(page) == before


def test_late_cancel_does_not_skip_external_report_publication(setup, monkeypatch):
    source, target, _, _, _, control = setup
    image(source / "1.png")
    original = module.move_no_replace

    def publish(staged, final):
        original(staged, final)
        if final.suffix == ".csv":
            control.cancel()

    monkeypatch.setattr(module, "move_no_replace", publish)
    result = run(
        setup, UpscaleOptions(export_csv=True), report_dir=source.parent / "reports"
    )
    assert result.status == "succeeded" and target.exists()
    assert result.report_paths[0].exists()


@pytest.mark.parametrize("fmt", ["zip", "cbz", "7z", "cb7"])
def test_recursive_folder_repacks_only_outer_archives(setup, fmt):
    from koma.core.archive import ArchiveHandler

    source, target, processor, _, _, control = setup
    handler = ArchiveHandler(processor.config.extensions)
    if fmt in {"7z", "cb7"} and not handler.seven_zip:
        pytest.skip("7z/cb7 实际打包需要仓库或系统的 7-Zip")
    ordinary = image(source / "普通 目录" / "深层" / "001.jpg")
    archive = source / "嵌套 目录" / "中文 包.cbz"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(ordinary, "作品/001.jpg")
        stream.writestr("空目录/", b"")
        stream.writestr("unknown.bin", b"untouched member")
        stream.writestr("nested.cbz", b"not recursively extracted")
        stream.writestr("新建 Microsoft Word 文档.docx", b"Word document")
        stream.writestr("ComicInfo.XML", b"metadata")
    before = {
        path: (stamp(path), digest(path))
        for path in source.rglob("*")
        if path.is_file()
    }
    result = run(setup, UpscaleOptions(pack_format=fmt, export_csv=True))
    assert result.status == "succeeded"
    assert (target / "普通 目录/深层/001.png").is_file()
    assert not (target / f"普通 目录.{fmt}").exists()
    output = target / "嵌套 目录" / f"中文 包.{fmt}"
    extracted = handler.extract(
        output,
        source.parent / "verify-output",
        unwrap_single_directory=False,
        control=control,
    )
    with Image.open(extracted.root / "作品/001.png") as page:
        assert page.format == "PNG" and page.size == (10, 14)
    assert (extracted.root / "空目录").is_dir()
    assert not (extracted.root / "unknown.bin").exists()
    assert not (extracted.root / "nested.cbz").exists()
    assert not (extracted.root / "新建 Microsoft Word 文档.docx").exists()
    assert (extracted.root / "ComicInfo.XML").read_bytes() == b"metadata"
    assert not (target / "嵌套 目录/中文 包(cbz)").exists()
    change = next(
        item for item in result.path_changes if item.source_member == "作品/001.jpg"
    )
    assert change.new_path == output and change.new_member == "作品/001.png"
    row = next(
        item
        for item in result.conversion_results
        if item.action == "upscale" and "!/" in str(item.file)
    )
    assert row.output_path == f"{output.as_posix()}!/作品/001.png"
    assert row.status == Status.SUCCEEDED
    assert len(result.report_paths) == 1
    report = result.report_paths[0]
    assert report.read_bytes().startswith(b"\xef\xbb\xbf")
    with report.open(encoding="utf-8-sig", newline="") as stream:
        report_rows = list(csv.reader(stream))
    assert all(len(item) == 7 for item in report_rows)
    assert any(item[1] == row.output_path for item in report_rows[1:])
    assert before == {
        path: (stamp(path), digest(path))
        for path in source.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("fmt", ["zip", "cbz", "7z", "cb7"])
def test_archive_pack_without_seven_zip_has_no_format_fallback(setup, monkeypatch, fmt):
    from koma.core.archive import ArchiveHandler

    source, target, _, _, engine, _ = setup
    picture = image(source.parent / "page.png")
    archive = source / "书.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(picture, "page.jpg")
    before = (stamp(archive), digest(archive))
    monkeypatch.setattr(ArchiveHandler, "_find_7z", lambda _: None)
    result = run(setup, UpscaleOptions(pack_format=fmt, export_csv=False))
    if fmt in {"zip", "cbz"}:
        assert result.status == "succeeded"
        with zipfile.ZipFile(target / f"书.{fmt}") as stream:
            assert "page.png" in stream.namelist()
    else:
        assert result.status == "failed" and not target.exists()
        assert not engine.calls and "7-Zip" in result.issues[0].message
    assert (stamp(archive), digest(archive)) == before


@pytest.mark.parametrize(
    "kind", ["same_stem", "real_directory", "renamed_member", "empty_directory"]
)
def test_archive_output_namespace_conflicts_stop_before_inference(setup, kind):
    source, target, _, store, engine, _ = setup
    picture = image(source.parent / "archive-page.png")
    archive = source / "book.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(picture, "001.jpg")
        if kind == "renamed_member":
            stream.write(picture, "001.png")
        elif kind == "empty_directory":
            stream.writestr("001.png/", b"")
    if kind == "same_stem":
        with zipfile.ZipFile(source / "book.zip", "w") as stream:
            stream.write(picture, "002.jpg")
    elif kind == "real_directory":
        (source / "book.zip").mkdir()
    before = digest(archive)
    result = run(setup, UpscaleOptions(pack_format="zip", export_csv=False))
    assert result.status == "failed" and not target.exists()
    assert not store.leases and not engine.calls
    assert "冲突" in result.issues[0].message
    assert digest(archive) == before


@pytest.mark.parametrize(
    "failure", ["pack", "empty", "missing_member", "changed_member", "cancel"]
)
def test_repack_retains_completed_pages_only_on_failure(setup, monkeypatch, failure):
    from koma.core.archive import ArchiveHandler

    source, target, _, _, _, _ = setup
    picture = image(source / "普通/001.jpg")
    archive = source / "中文 包.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(picture, "001.jpg")
        stream.writestr("readme.txt", b"original")
    before = {
        path: (stamp(path), digest(path))
        for path in source.rglob("*")
        if path.is_file()
    }
    original = ArchiveHandler.pack

    def pack(self, root, destination, **kwargs):
        if failure == "pack":
            return False
        if failure == "empty":
            destination.touch()
            return True
        if failure in {"missing_member", "changed_member"}:
            with zipfile.ZipFile(destination, "w") as stream:
                stream.write(root / "001.png", "001.png")
                if failure == "changed_member":
                    stream.writestr("readme.txt", b"altered")
            return True
        result = original(self, root, destination, **kwargs)
        kwargs["control"].cancel()
        return result

    monkeypatch.setattr(ArchiveHandler, "pack", pack)
    result = run(setup, UpscaleOptions(export_csv=True))
    cancelled = failure == "cancel"
    assert result.status == ("cancelled" if cancelled else "failed")
    members = [row for row in result.conversion_results if "!/" in str(row.file)]
    assert len(members) == 2
    assert result.stats["upscaled_bw"] == 2 and result.stats["whitelist_copied"] == 1
    if cancelled:
        assert result.published_paths == (target,) and not result.issues
        folder = target / "(未完成) 中文 包"
        assert (target / "普通/001.png").is_file()
        assert (folder / "readme.txt").read_bytes() == b"original"
        assert (folder / "001.png").is_file() and not (target / "中文 包.zip").exists()
        assert {row.status for row in members} == {Status.SUCCEEDED, Status.COPIED}
        with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
            assert all(Path(row["新文件"]).is_file() for row in csv.DictReader(stream))
    else:
        assert not result.published_paths and not result.report_paths
        assert not result.path_changes
        assert all(row.status == Status.FAILED for row in members)
        assert all(row.output_path is None for row in members)
        recovery = Path(result.issues[-1].path)
        assert list(target.iterdir()) == [recovery]
        assert (recovery / "publish/普通/001.png").is_file()
        assert "恢复区" in result.issues[-1].message
        with next(recovery.glob("*.csv")).open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            reported = list(csv.DictReader(stream))
        assert all(not row["新文件"] for row in reported if "!/" in row["源文件"])
    assert before == {
        path: (stamp(path), digest(path))
        for path in source.rglob("*")
        if path.is_file()
    }


def test_repack_revalidates_inventory_after_archive_creation(setup, monkeypatch):
    from koma.core.archive import ArchiveHandler

    source, target, _, _, _, _ = setup
    picture = image(source.parent / "page.png")
    archive = source / "book.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(picture, "001.jpg")
    original = ArchiveHandler.pack

    def pack(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        with zipfile.ZipFile(archive, "a") as stream:
            stream.writestr("new.bin", b"external modification")
        return result

    monkeypatch.setattr(ArchiveHandler, "pack", pack)
    result = run(setup)
    assert result.status == "failed" and not (target / "book.zip").exists()
    assert "变化" in result.issues[0].message


def test_archive_whitelist_opt_out_carries_only_images(setup):
    source, target, _, _, _, _ = setup
    picture = image(source.parent / "page.png")
    archive = source / "book.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(picture, "001.jpg")
        stream.writestr("ComicInfo.XML", b"metadata")
        stream.writestr("unknown.bin", b"original")
        stream.writestr("nested.cbz", b"not expanded")
        stream.writestr("empty/", b"")
    before = digest(archive)
    result = run(setup, UpscaleOptions(preserve_whitelist=False, export_csv=False))
    assert result.status == "succeeded"
    with zipfile.ZipFile(target / "book.zip") as stream:
        assert not {"ComicInfo.XML", "unknown.bin", "nested.cbz"} & set(
            stream.namelist()
        )
        assert "001.png" in stream.namelist()
        assert "empty/" in stream.namelist()
    assert result.stats["whitelist_copied"] == 0
    assert digest(archive) == before


def test_color_network_is_not_passed_to_models_without_network_choices(setup):
    source, _, _, store, engine, _ = setup
    image(source / "bw.png")
    image(source / "color.png", color=(250, 20, 10))
    result = run(
        setup,
        UpscaleOptions(
            bw_model="realcugan",
            color_model="realcugan",
            color_network="span_s",
            export_csv=False,
        ),
    )
    assert result.status == "succeeded"
    assert engine.prepared_networks == [("realcugan", "", "auto")]
    assert engine.networks == [("realcugan", "", "auto")] * 2
    assert store.leases == [("realcugan",)]


@pytest.mark.parametrize(
    ("scale", "network", "expected_network"),
    [(2, "span_s", "span_s"), (2, "", "fdat_m"), (4, "", "fdat_m")],
)
def test_selected_color_network_reaches_weight_preparation_and_inference(
    setup, scale, network, expected_network
):
    source, target, _, _, engine, _ = setup
    image(source / "color.png", color=(250, 20, 10))
    result = run(
        setup, UpscaleOptions(color_network=network, scale=scale, export_csv=False)
    )
    assert result.status == "succeeded", result.issues
    expected = [("illustrationjanai-denoise", expected_network, "auto")]
    assert engine.prepared_networks == expected
    assert engine.networks == expected
    with Image.open(target / "color.png") as output:
        assert output.size == (5 * scale, 7 * scale)


def test_output_cannot_be_inside_managed_cache(setup):
    source, _, processor, store, engine, control = setup
    image(source / "1.png")
    result = processor.run(
        source,
        store.cache_root / "result",
        UpscaleOptions(export_csv=False),
        control=control,
        emit=lambda _: None,
    )
    assert result.status == "failed" and not engine.calls
    assert not (store.cache_root / "result").exists()


def test_four_x_publication_revalidates_output_above_source_limit(setup, monkeypatch):
    from koma.core.upscale.png import open_result_png

    source, target, _, _, _, _ = setup
    original = image(source / "1.png")
    before = digest(original)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)

    result = run(setup, UpscaleOptions(scale=4, export_csv=False))

    assert result.status == "succeeded"
    with open_result_png(target / "1.png", (20, 28)) as output:
        assert output.getpixel((0, 0)) == (42, 42, 42)
    assert digest(original) == before
    with pytest.raises(Image.DecompressionBombError):
        Image.open(target / "1.png")


def test_inference_results_arrive_before_assembly_and_failure_keeps_recovery(setup):
    source, target, processor, _, engine, control = setup
    image(source / "1.png")
    image(source / "2.png")
    (source / "readme.txt").write_bytes(b"metadata")
    events = []

    def after_page(event):
        if event.kind == "upscale_page":
            events.append(event)
            assert not (target / "1.png").exists()
            assert event.payload["result_path"].is_file()
            recovery = event.payload["result_path"].parents[1]
            assert not (recovery / "publish").exists()
            engine.failure = "第二页失败"

    result = processor.run(
        source,
        target,
        UpscaleOptions(export_csv=True),
        control=control,
        emit=after_page,
    )
    assert result.status == "failed" and not (target / "1.png").exists()
    assert not result.published_paths and not result.path_changes
    assert len(events) == 1
    recovery = next(
        Path(issue.path) for issue in result.issues if "恢复区" in issue.message
    )
    assert (recovery / "results/1.png").is_file()
    assert not (recovery / "publish").exists()
    identities = [
        json.loads(line)
        for line in (recovery / "recovery-pages.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [entry["source"] for entry in identities] == [
        (source / "1.png").as_posix(),
        (source / "2.png").as_posix(),
        (source / "readme.txt").as_posix(),
    ]
    assert Path(identities[0]["result"]).is_file()
    assert result.stats["upscaled_bw"] == 1 and result.stats["failed"] == 2
    assert all(row.output_path is None for row in result.conversion_results)
    assert (source / "1.png").is_file() and (source / "2.png").is_file()


@pytest.mark.parametrize("deny_publish", [False, True])
def test_cancel_retains_only_delivered_pages_from_cli_batch(
    setup, monkeypatch, deny_publish
):
    source, target, processor, _, engine, control = setup
    pages = [image(source / "卷" / f"{index:03}.png") for index in range(3)]
    retained = target / "(未完成) 卷" / pages[0].name
    original = engine.process_batch
    closed = []

    def cli_batch(requests, **kwargs):
        requests = tuple(requests)
        results = tuple(original(requests, **kwargs))
        try:
            yield from results
        finally:
            closed.append(
                all(request.target_png.is_file() for request in requests)
                and all(request.target_png.parent.is_dir() for request in requests)
            )

    monkeypatch.setattr(engine, "process_batch", cli_batch)
    if deny_publish:

        def deny(*args, **kwargs):
            raise PermissionError("无法发布")

        monkeypatch.setattr(module, "publish_staged_contents", deny)

    def cancel_after_first(event):
        if event.kind == "upscale_page" and event.current == 1:
            control.cancel()

    result = processor.run(
        source,
        target,
        UpscaleOptions(export_csv=True),
        control=control,
        emit=cancel_after_first,
    )
    assert closed == [True]
    assert all(page.is_file() for page in pages)
    if deny_publish:
        assert result.status == "failed" and not result.published_paths
        recovery = next(
            Path(issue.path) for issue in result.issues if "恢复区" in issue.message
        )
        folder = recovery / "publish/(未完成) 卷"
        assert (folder / pages[0].name).is_file()
        assert not (folder / pages[1].name).exists()
        assert not result.path_changes and not result.report_paths
        return

    assert result.status == "cancelled" and not result.issues
    assert result.published_paths == (target,)
    assert [change.old_path for change in result.path_changes] == [pages[0]]
    assert [change.new_path for change in result.path_changes] == [retained]
    by_name = {Path(row.file).name: row for row in result.conversion_results}
    assert by_name[pages[0].name].status == Status.SUCCEEDED
    assert by_name[pages[0].name].output_path == retained.as_posix()
    assert by_name[pages[1].name].status == Status.CANCELLED
    assert by_name[pages[1].name].output_path is None
    assert pages[2].name not in by_name
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["新文件"] for row in rows if row["新文件"]] == [retained.as_posix()]
    cancelled_row = next(row for row in rows if row["源文件"].endswith(pages[1].name))
    assert cancelled_row["新文件"] == ""
    assert not list(target.parent.glob(".koma-*"))


def test_cancel_marks_partial_folder_before_all_pages_are_classified(
    setup, monkeypatch
):
    source, target, processor, _, _, control = setup
    complete = image(source / "01 完整/001.png")
    partial = [image(source / "02 未完" / f"{index:03}.png") for index in range(3)]
    before = {page: (stamp(page), digest(page)) for page in (complete, *partial)}
    monkeypatch.setattr(module, "CLI_BATCH_SIZE", 2)

    def cancel(event):
        if event.kind == "upscale_page" and event.current == 2:
            control.cancel()

    result = processor.run(
        source, target, UpscaleOptions(export_csv=True), control=control, emit=cancel
    )
    assert result.status == "cancelled" and not result.issues
    outputs = {target / "01 完整/001.png", target / "(未完成) 02 未完/000.png"}
    assert {change.new_path for change in result.path_changes} == outputs
    assert set(target.rglob("*.png")) == outputs
    assert not (target / "02 未完").exists() and not list(target.glob(".koma-*"))
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        assert {Path(row["新文件"]) for row in csv.DictReader(stream)} == outputs
    assert before == {page: (stamp(page), digest(page)) for page in before}


def test_cancel_marks_input_root_without_overwriting_existing_output(setup):
    source, target, processor, _, _, control = setup
    pages = [image(source / f"{index:03}.png") for index in range(2)]
    occupied = target.with_name(f"(未完成) {target.name}")
    occupied.mkdir()
    marker = occupied / "保留.txt"
    marker.write_bytes(b"existing result")

    def cancel(event):
        if event.kind == "upscale_page":
            control.cancel()

    result = processor.run(
        source,
        target,
        UpscaleOptions(bw_model="none", export_csv=True),
        control=control,
        emit=cancel,
    )
    actual = occupied.with_name(f"{occupied.name} (2)")
    assert result.status == "cancelled" and not result.issues
    assert result.published_paths == (actual,) and not target.exists()
    assert (actual / pages[0].name).read_bytes() == pages[0].read_bytes()
    assert not (actual / pages[1].name).exists()
    assert result.path_changes[0].new_path == actual / pages[0].name
    with result.report_paths[0].open(encoding="utf-8-sig", newline="") as stream:
        assert (
            next(csv.DictReader(stream))["新文件"]
            == (actual / pages[0].name).as_posix()
        )
    assert marker.read_bytes() == b"existing result"
    assert all(page.is_file() for page in pages) and not list(actual.glob(".koma-*"))


def test_copy_cancellation_removes_only_new_partial_file(setup):
    from koma.core.task import TaskCancelled

    source, target, processor, _, _, control = setup
    page = source / "readme.txt"
    page.write_bytes(b"x" * (1024 * 1024 + 1))
    original = page.read_bytes()
    calls = 0

    def checkpoint():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise TaskCancelled("复制中取消")

    control.checkpoint = checkpoint
    with pytest.raises(TaskCancelled):
        processor._copy(page, target, control)
    assert not target.exists() and page.read_bytes() == original
    assert not list(target.parent.glob(".koma-upscale-copy-*"))
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        processor._copy(page, target, control)
    assert target.read_bytes() == b"existing"


def test_archive_publication_race_does_not_overwrite_user_file(setup, monkeypatch):
    source, target, _, _, _, _ = setup
    page = image(source.parent / "page.png")
    archive = source / "book.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(page, "1.png")
    before = digest(archive)
    original = module.publish_staged_contents

    def occupy(staged, final, *, check_owned):
        (final / "book.zip").write_bytes(b"existing user file")
        return original(staged, final, check_owned=check_owned)

    monkeypatch.setattr(module, "publish_staged_contents", occupy)
    result = run(setup)
    assert result.status == "succeeded"
    assert (target / "book.zip").read_bytes() == b"existing user file"
    actual = target.with_name(target.name + " (2)")
    assert result.published_paths == (actual,)
    assert result.path_changes[0].new_path == actual / "book.zip"
    assert (
        result.conversion_results[0].output_path
        == f"{actual.as_posix()}/book.zip!/1.png"
    )
    with zipfile.ZipFile(actual / "book.zip") as stream:
        assert stream.namelist() == ["1.png"]
    assert digest(archive) == before


@pytest.mark.parametrize("cancel", [False, True])
def test_finished_archive_released_before_next_extraction(setup, monkeypatch, cancel):
    source, target, _, _, engine, control = setup
    page = image(source.parent / "page.png")
    archives = [source / f"第{i}话.cbz" for i in (2, 10)]
    for archive in archives:
        with zipfile.ZipFile(archive, "w") as stream:
            stream.write(page, "001.png")
    before = [digest(path) for path in archives]
    # 每本解压占 1 份、2× 输出预计占 5 份，11 份空间放不下两本。
    monkeypatch.setattr(module, "_ARCHIVE_WINDOW_BYTES", page.stat().st_size * 11)
    extracted = []
    extract = SourceInventory.extract

    def inspect(inventory, archive, directory):
        assert directory.is_relative_to(target)
        assert not list(target.parent.glob(".koma-*"))
        if extracted:
            assert not extracted[0].exists()
            assert not engine.calls[0][0].exists()
            assert not engine.batches[0][0].target_png.exists()
            assert not (target / "第2话.zip").exists()
            if cancel:
                control.cancel()
        extracted.append(directory)
        return extract(inventory, archive, directory)

    monkeypatch.setattr(SourceInventory, "extract", inspect)
    result = run(setup)
    assert len(extracted) == 2, result.issues
    assert all(not path.exists() for path in extracted)
    assert [digest(path) for path in archives] == before
    assert result.status == ("cancelled" if cancel else "succeeded"), result.issues
    retained = archives[:1] if cancel else archives
    assert set(target.iterdir()) == {target / f"{a.stem}.zip" for a in retained}
    for archive in retained:
        with zipfile.ZipFile(target / f"{archive.stem}.zip") as stream:
            assert "001.png" in stream.namelist()


@pytest.mark.parametrize("deny_publish", [False, True])
def test_cancel_during_archive_batch_retains_only_verified_pages(
    setup, monkeypatch, deny_publish
):
    source, target, processor, _, _, control = setup
    page = image(source / "(未完成) 卷/001.png")
    archive = source / "卷.cbz"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(page, "正文/001.jpg")
        stream.write(page, "正文/002.jpg")
    before = digest(archive)
    monkeypatch.setattr(module, "CLI_BATCH_SIZE", 2)

    def cancel(event):
        if event.kind == "upscale_page" and event.current == 2:
            control.cancel()

    if deny_publish:

        def deny(*args, **kwargs):
            raise PermissionError("无法发布")

        monkeypatch.setattr(module, "publish_staged_contents", deny)
    result = processor.run(
        source, target, UpscaleOptions(export_csv=True), control=control, emit=cancel
    )
    assert digest(archive) == before
    if deny_publish:
        assert result.status == "failed" and not result.published_paths
        assert not result.path_changes and not result.report_paths
        recovery = Path(result.issues[-1].path)
        assert list(target.iterdir()) == [recovery]
        assert (recovery / "publish/(未完成) 卷 (2)/正文/001.png").is_file()
        return
    assert result.status == "cancelled" and not result.issues
    assert (target / "(未完成) 卷/001.png").is_file()
    folder = target / "(未完成) 卷 (2)/正文"
    assert list(folder.iterdir()) == [folder / "001.png"]
    change = next(c for c in result.path_changes if c.old_path == archive)
    assert change.source_member == "正文/001.jpg" and change.new_member is None
    assert change.new_path == folder / "001.png"
    assert not (target / "卷.zip").exists() and not list(target.glob(".koma-*"))


def test_rolling_archives_group_matching_weights_and_keep_same_names_separate(
    setup, monkeypatch
):
    source, target, _, _, engine, _ = setup
    page = source.parent / "page.png"
    for index in range(33):
        with zipfile.ZipFile(source / f"第{index}话.cbz", "w") as stream:
            # 最后两本用另一档黑白权重，32 本时只有彩页能凑满一批。
            height = 7 if index < 31 else 2000
            Image.new("RGB", (5, height), (index,) * 3).save(page)
            stream.write(page, "正文/001.png")
            stream.write(image(page, (250, index, 50)), "封面/001.png")
    extract = SourceInventory.extract
    roots = []

    def inspect(inventory, archive, directory):
        if len(roots) == 32:
            assert all(not root.exists() for root in roots[:-1])
            assert roots[-1].exists() and not list(target.glob("*.zip"))
        roots.append(directory)
        return extract(inventory, archive, directory)

    monkeypatch.setattr(SourceInventory, "extract", inspect)
    result = run(setup)
    assert result.status == "succeeded", result.issues
    assert [len(batch) for batch in engine.batches] == [32, 31, 2, 1]
    assert all(
        len({item.info.input_size for item in batch}) == 1 for batch in engine.batches
    )
    assert not list(target.glob(".koma-*"))
    for index in range(33):
        with zipfile.ZipFile(target / f"第{index}话.zip") as stream:
            with stream.open("正文/001.png") as file, Image.open(file) as output:
                assert output.getpixel((0, 0)) == (index,) * 3
            with stream.open("封面/001.png") as file, Image.open(file) as output:
                assert output.getpixel((0, 0)) == (250, index, 50)


def test_batch_exit_failure_keeps_completed_pages_but_cannot_report_success(
    setup, monkeypatch
):
    source, target, _, _, engine, _ = setup
    page = image(source / "1.png")
    original = page.read_bytes()
    process_batch = engine.process_batch

    def fail_after_output(*args, **kwargs):
        yield from process_batch(*args, **kwargs)
        raise RuntimeError("CLI late failure")

    monkeypatch.setattr(engine, "process_batch", fail_after_output)
    result = run(setup)
    assert result.status == "failed" and not (target / "1.png").exists()
    assert not result.path_changes and not result.published_paths
    assert any("CLI late failure" in issue.message for issue in result.issues)
    recovery = next(
        Path(issue.path) for issue in result.issues if "恢复区" in issue.message
    )
    assert (recovery / "results/1.png").is_file()
    assert page.read_bytes() == original
