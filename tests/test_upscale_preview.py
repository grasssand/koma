"""固定样本、快照生命周期、真实输出导出的隔离行为证明。"""

import hashlib
import io
import random
import zipfile
from contextlib import contextmanager
from pathlib import Path

import pytest
from natsort import natsorted
from PIL import Image

from koma.config import GlobalConfig
from koma.core.operation_models import UpscaleOptions
from koma.core.results import Status
from koma.core.task import TaskControl
from koma.core.upscale.catalog import catalog
from koma.core.upscale.engine import (
    BackendOutput,
    PageResult,
    UpscaleEngine,
    decode_page,
)
from koma.core.upscale.models import ModelStore
from koma.core.upscale.preview import PreviewSession, export_preview
from koma.core.upscale.processor import UpscaleProcessor


class PreviewStore(ModelStore):
    @contextmanager
    def lease(self, model_ids, *, include_cli=False):
        yield

    def verify_files(self, model_id, weight_ids=None):
        return None


class PreviewEngine(UpscaleEngine):
    def __init__(self):
        self.calls = []
        self.batches = []
        self.fail = set()
        self.prepared = []
        self.networks = []
        self.levels = []

    def prepare(self, model_id, **kwargs):
        self.prepared.append((model_id, kwargs["network"], kwargs["device"]))

    def release(self):
        return None

    def process_batch(self, requests, *, device, control):
        self.batches.append(tuple(request.model_id for request in requests))
        self.levels.extend(request.denoise_level for request in requests)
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
        control.checkpoint()
        self.calls.append((source, model_id, scale))
        self.networks.append((model_id, network, device))
        page = decoded or decode_page(source)
        size = page.info.input_size
        assert page.pixels is not None
        if Path(source).name in self.fail:
            return PageResult(
                model_id,
                catalog()[model_id].revision,
                "test",
                size,
                (0, 0),
                2,
                None,
                Status.FAILED,
                "测试页失败",
            )
        pixels = page.pixels.repeat(scale, axis=0).repeat(scale, axis=1)
        if network == "span_s" or model_id in {"realcugan", "waifu2x"}:
            pixels = 255 - pixels
        Image.fromarray(pixels).save(target, format="PNG")
        return PageResult(
            model_id,
            catalog()[model_id].revision,
            "test",
            size,
            (size[0] * scale, size[1] * scale),
            2,
            target,
            Status.SUCCEEDED,
        )


def control():
    return TaskControl("preview", lambda _event: None)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def session(tmp_path, count=6, *, broken_cover=False):
    config = GlobalConfig(config_dir=tmp_path / "配置")
    source = tmp_path / "漫画 来源"
    source.mkdir()
    for index in range(count):
        Image.new("RGB", (6, 8), (index * 15,) * 3).save(source / f"{index:03}.png")
    if broken_cover:
        (source / "000.png").write_bytes(b"corrupt")
    store = PreviewStore(config.config_dir)
    engine = PreviewEngine()
    result = PreviewSession(config, store, engine, seed=13)
    result.load(source, UpscaleOptions(), control=control(), emit=lambda _event: None)
    return result, engine, source


def generate(item, options=None, *, device="cpu"):
    request = item.request(options or UpscaleOptions(), device=device)
    result = item.generate(request, control=control(), emit=lambda _event: None)
    assert result.status in {"succeeded", "partial"}, result.issues
    return item.current


def test_preview_groups_mixed_bw_color_pages_and_restores_sample_order(tmp_path):
    config = GlobalConfig(config_dir=tmp_path / "配置")
    source = tmp_path / "混合样本"
    source.mkdir()
    Image.new("RGB", (6, 8), (240, 40, 20)).save(source / "000.png")
    for index, value in enumerate((42, 70, 100), 1):
        Image.new("RGB", (6, 8), (value, value, value)).save(source / f"{index:03}.png")
    store = PreviewStore(config.config_dir)
    engine = PreviewEngine()
    item = PreviewSession(config, store, engine, seed=13)
    try:
        options = UpscaleOptions(
            bw_model="realcugan",
            color_model="waifu2x",
            bw_denoise_level=1,
            color_denoise_level=2,
        )
        item.load(source, options, control=control(), emit=lambda _event: None)
        sample_labels = [page.relative.name for page in item.samples]
        current = generate(item, options)

        assert engine.batches == [
            ("waifu2x",),
            ("realcugan", "realcugan", "realcugan"),
        ]
        assert [page.model_id for page in current.pages] == [
            "waifu2x",
            "realcugan",
            "realcugan",
            "realcugan",
        ]
        assert all(page.exportable for page in current.pages)
        assert [page.label for page in current.pages] == sample_labels
        assert engine.levels == [2, 1, 1, 1]
        original = current.parameters
        options.color_denoise_level = 3
        changed = generate(item, options)
        assert changed.parameters.fingerprint != original.fingerprint
        assert original.color_denoise_level == 2
        assert engine.levels[-4:] == [3, 1, 1, 1]
    finally:
        item.close()


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 8])
def test_samples_are_fixed_unique_and_models_do_not_resample(tmp_path, count):
    item, _, _ = session(tmp_path, count)
    try:
        ids = tuple(page.page_id for page in item.samples)
        assert len(set(ids)) == min(4, count)
        assert item.samples[0].relative.name == "000.png"
        last_id = item.groups[0].pages[-1].page_id
        assert (last_id in ids) is (count <= 4)
        generate(item)
        generate(
            item, UpscaleOptions(bw_model="realcugan", color_model="realcugan", scale=4)
        )
        assert tuple(page.page_id for page in item.samples) == ids
        assert all(
            page.model_id == "realcugan" and page.output_size == (24, 32)
            for page in item.current.pages
        )
        item.resample()
        resampled_ids = {page.page_id for page in item.samples}
        assert len(resampled_ids) == min(4, count)
        assert item.samples[0].relative.name == "000.png"
        assert (last_id in resampled_ids) is (count <= 4)
    finally:
        item.close()


def test_replace_excludes_duplicates_and_preserves_automatic_routing(tmp_path):
    item, _, _ = session(tmp_path)
    try:
        ids = {page.page_id for page in item.samples}
        replacement = next(
            page for page in item.groups[0].pages if page.page_id not in ids
        )
        old = item.samples[-1]
        item.replace_page(old.page_id, replacement.page_id)
        with pytest.raises(ValueError, match="重复"):
            item.replace_page(item.samples[0].page_id, replacement.page_id)
        page = item.samples[-1]
        current = generate(item)
        row = next(row for row in current.pages if row.page_id == page.page_id)
        assert row.detected_type == row.effective_type == "bw"
        assert row.model_id == "mangajanai"
    finally:
        item.close()


@pytest.mark.parametrize(
    ("bw_model", "color_model", "device", "scale"),
    [
        ("mangajanai", "illustrationjanai-denoise", "cpu", 2),
        ("none", "illustrationjanai-denoise", "gpu:" + "1" * 32, 4),
        ("mangajanai", "none", "cpu", 2),
    ],
)
def test_preview_and_processor_share_automatic_routing(
    tmp_path, bw_model, color_model, device, scale
):
    config = GlobalConfig(config_dir=tmp_path / "配置")
    config.upscaler.device = device
    source = tmp_path / "来源"
    source.mkdir()
    gray = Image.new("RGB", (12, 12), (42, 42, 43))
    gray.putpixel((6, 6), (42, 42, 55))
    gray.save(source / "000.png")
    color = gray.copy()
    color.putpixel((0, 0), (42, 42, 90))
    color.save(source / "001.png")
    options = UpscaleOptions(
        bw_model=bw_model,
        color_model=color_model,
        color_network="",
        scale=scale,
        export_csv=False,
    )
    store = PreviewStore(config.config_dir)
    engine = PreviewEngine()
    item = PreviewSession(config, store, engine, seed=13)
    try:
        item.load(source, options, control=control(), emit=lambda _event: None)
        current = generate(item, options, device=device)
        assert [
            (page.detected_type, page.effective_type, page.model_id)
            for page in current.pages
        ] == [("bw", "bw", bw_model), ("color", "color", color_model)]
        preview_models = [model for _, model, _ in engine.calls]
        assert current.parameters.device == device
        assert engine.prepared and {entry[2] for entry in engine.prepared} == {device}
        assert engine.networks and {entry[2] for entry in engine.networks} == {device}
        engine.prepared.clear()
        engine.networks.clear()
        engine.calls.clear()
        target = tmp_path / "结果"
        result = UpscaleProcessor(config, store, engine).run(
            source, target, options, control=control(), emit=lambda _event: None
        )
        assert result.status == "succeeded", result.issues
        assert [model for _, model, _ in engine.calls] == preview_models
        assert engine.prepared and {entry[2] for entry in engine.prepared} == {device}
        assert engine.networks and {entry[2] for entry in engine.networks} == {device}
        for page in current.pages:
            output = target / page.label
            if page.model_id == "none":
                assert page.status == Status.COPIED and page.result_path is None
                assert (
                    output.read_bytes()
                    == (source / page.label).read_bytes()
                    == page.original_path.read_bytes()
                )
            else:
                assert page.status == Status.SUCCEEDED
                with (
                    Image.open(output) as actual,
                    Image.open(page.result_path) as preview,
                ):
                    assert actual.size == preview.size == (12 * scale, 12 * scale)
                    assert (
                        actual.convert("RGB").tobytes()
                        == preview.convert("RGB").tobytes()
                    )
    finally:
        item.close()


def _cpu_engine(store, monkeypatch):
    """保留引擎的输入快照校验，仅替换模型准备和推理。"""
    engine = UpscaleEngine(store.root)
    monkeypatch.setattr(engine, "prepare", lambda *_args, **_kwargs: None)

    def backend(pixels, model, weight, *, scale, **kwargs):
        result = 255 - pixels.repeat(scale, axis=0).repeat(scale, axis=1)
        return BackendOutput(result, model.id, model.revision, weight.id, "测试后端")

    monkeypatch.setattr(engine.onnx, "upscale", backend)
    return engine


@pytest.mark.parametrize(
    ("scale", "model_id"), [(4, "illustrationjanai-denoise"), (2, "none")]
)
def test_transparent_preview_and_processor_preserve_alpha_and_source(
    tmp_path, monkeypatch, scale, model_id
):
    config = GlobalConfig(config_dir=tmp_path / "配置")
    config.upscaler.device = "cpu"
    source = tmp_path / "来源"
    source.mkdir()
    path = source / "001.png"
    image = Image.new("RGBA", (7, 5), (20, 40, 60, 254))
    image.putpixel((0, 0), (20, 40, 60, 0))
    image.save(path)
    original = path.read_bytes()
    options = UpscaleOptions(color_model=model_id, scale=scale, export_csv=False)
    store = PreviewStore(config.config_dir)
    engine = _cpu_engine(store, monkeypatch)
    item = PreviewSession(config, store, engine, seed=13)
    try:
        item.load(source, options, control=control(), emit=lambda _event: None)
        preview = generate(item, options).pages[0]
        target = tmp_path / "结果"
        result = UpscaleProcessor(config, store, engine).run(
            source, target, options, control=control(), emit=lambda _event: None
        )
        assert result.status == "succeeded" and not result.issues
        assert result.stats["retained_unsupported"] == 0
        assert path.read_bytes() == original
        if model_id == "none":
            assert preview.status == Status.COPIED and preview.result_path is None
            assert result.conversion_results[0].status == Status.COPIED
            assert (target / "001.png").read_bytes() == original
        else:
            assert preview.status == Status.SUCCEEDED
            assert result.conversion_results[0].status == Status.SUCCEEDED
            assert result.stats["upscaled_color"] == 1
            with (
                Image.open(target / "001.png") as actual,
                Image.open(preview.result_path) as generated,
            ):
                assert actual.mode == generated.mode == "RGBA"
                assert actual.size == generated.size == (7 * scale, 5 * scale)
                assert actual.tobytes() == generated.tobytes()
                assert actual.getpixel((actual.width - 1, actual.height - 1)) == (
                    235,
                    215,
                    195,
                    254,
                )
                assert actual.getpixel((0, 0))[3] == 0
    finally:
        item.close()


def test_pinned_a_survives_b_regeneration_source_change_and_main_close(tmp_path):
    item, _, source = session(tmp_path)
    generate(item)
    frozen = item.pin()
    original_hashes = tuple(
        (digest(page.original_path), digest(page.result_path)) for page in frozen.pages
    )
    first_parameters = frozen.parameters
    generate(item, UpscaleOptions(bw_model="realcugan", color_model="realcugan"))
    assert frozen.parameters == first_parameters
    assert frozen.parameters != item.current.parameters
    assert digest(frozen.pages[0].result_path) != digest(
        item.current.pages[0].result_path
    )
    (source / "000.png").write_bytes(b"source later changed")
    item.invalidate_model("realcugan")
    item.close()
    assert (
        tuple(
            (digest(page.original_path), digest(page.result_path))
            for page in frozen.pages
        )
        == original_hashes
    )
    assert frozen.pages[0].original_path.exists()
    roots = tuple(owner.path for owner in frozen._files)
    frozen.close()
    assert all(not root.exists() for root in roots)


def test_queued_generations_run_and_source_changes_do_not_publish(tmp_path):
    item, engine, _ = session(tmp_path)
    frozen = None
    try:
        first = item.request(UpscaleOptions(), device="cpu")
        second = item.request(UpscaleOptions(scale=4), device="cpu")
        assert first.sample_set_id == second.sample_set_id

        result = item.generate(first, control=control(), emit=lambda _event: None)
        assert result.status == "succeeded"
        frozen = item.current.retain()
        result = item.generate(second, control=control(), emit=lambda _event: None)
        assert result.status == "succeeded"
        assert frozen.parameters.scale == 2
        assert item.current.parameters.scale == 4
        assert frozen.pages[0].result_path.is_file()
        assert engine.calls

        previous = item.current
        request = item.request(UpscaleOptions(), device="cpu")
        item.samples[1].source.write_bytes(b"modified")
        result = item.generate(request, control=control(), emit=lambda _event: None)
        assert result.status == "failed"
        assert item.current is previous
    finally:
        if frozen is not None:
            frozen.close()
        item.close()


def test_corrupt_cover_stays_visible_and_only_successful_pages_export(tmp_path):
    item, _, _ = session(tmp_path, broken_cover=True)
    try:
        current = generate(item)
        assert current.pages[0].label == "000.png"
        assert current.pages[0].status == Status.WARNING
        assert len(current.successful) == 3
        result = export_preview(
            current,
            tmp_path,
            (current.pages[0].page_id,),
            control=control(),
            emit=lambda _event: None,
        )
        assert result.status == "failed"
    finally:
        item.close()


def test_exports_match_cache_bytes_and_never_overwrite(tmp_path):
    item, _, _ = session(tmp_path, 3)
    generate(item)
    queued = item.pin()  # 提交前持有，模拟排队后关窗。
    current = item.current
    page = current.pages[0]
    expected = digest(page.result_path)
    item.close()
    try:
        destination = tmp_path / page.export_name
        destination.write_bytes(b"existing")
        result = export_preview(
            queued,
            destination,
            (page.page_id,),
            control=control(),
            emit=lambda _event: None,
        )
        assert result.status == "succeeded", result.issues
        saved = result.published_paths[0]
        assert saved.name.endswith(" (2).png")
        assert digest(saved) == expected
        assert destination.read_bytes() == b"existing"
        grouped = export_preview(
            queued,
            tmp_path,
            tuple(page.page_id for page in queued.successful),
            control=control(),
            emit=lambda _event: None,
        )
        assert grouped.status == "succeeded", grouped.issues
        folder = grouped.published_paths[0]
        assert {digest(path) for path in folder.iterdir()} == {
            digest(page.result_path) for page in queued.successful
        }
        assert grouped.stats == {"exported": 3, "samples": 3}
    finally:
        queued.close()
    assert saved.exists() and folder.exists()


@pytest.mark.parametrize(
    "target_kind",
    ["source", "cache", "wrong_suffix", "cancel", "space", "copy_failure"],
)
def test_export_failure_preserves_snapshots_and_existing_files(
    tmp_path, monkeypatch, target_kind
):
    item, _, source = session(tmp_path, 1)
    try:
        current = generate(item)
        page = current.pages[0]
        expected = digest(page.result_path)
        destination = tmp_path / "out.png"
        destination.write_bytes(b"existing")
        task = control()
        if target_kind == "source":
            destination = source / "out.png"
        elif target_kind == "cache":
            destination = item.store.cache_root / "out.png"
        elif target_kind == "wrong_suffix":
            destination = tmp_path / "out.jpg"
        elif target_kind == "cancel":
            task.cancel()
        elif target_kind == "space":
            monkeypatch.setattr(
                "koma.core.upscale.preview.shutil.disk_usage",
                lambda _path: type("Usage", (), {"free": 0})(),
            )
        else:
            monkeypatch.setattr(
                "koma.core.upscale.preview._copy",
                lambda *_args: (_ for _ in ()).throw(OSError("copy failed")),
            )
        result = export_preview(
            current,
            destination,
            (page.page_id,),
            control=task,
            emit=lambda _event: None,
        )
        assert result.status == ("cancelled" if target_kind == "cancel" else "failed")
        assert digest(page.result_path) == expected
        assert (tmp_path / "out.png").read_bytes() == b"existing"
    finally:
        item.close()


def test_active_snapshot_blocks_manual_cache_cleanup_but_not_model_use(tmp_path):
    item, _, _ = session(tmp_path, 1)
    try:
        generate(item)
        pinned = item.pin()
        item.close()
        assert item.store.cleanup_cache().status == "failed"
        pinned.close()
        assert item.store.cleanup_cache().status == "succeeded"
    finally:
        item.close()


def test_network_changes_keep_samples_but_freeze_identity_pixels_and_export(tmp_path):
    item, engine, source = session(tmp_path, 2)
    pinned = None
    try:
        Image.new("RGB", (6, 8), (120, 20, 40)).save(source / "000.png")
        # 在修改来源后重新枚举，避免将新来源混入旧会话。
        item.close()
        item = PreviewSession(item.config, item.store, engine, seed=13)
        item.load(source, UpscaleOptions(), control=control(), emit=lambda _: None)
        first = generate(item, UpscaleOptions(color_network="fdat_m"))
        pinned = item.pin()
        page = next(page for page in pinned.pages if page.effective_type == "color")
        old_bytes = page.result_path.read_bytes()
        ids = tuple(row.page_id for row in first.pages)
        second = generate(item, UpscaleOptions(color_network="span_s"))
        current = next(row for row in second.pages if row.page_id == page.page_id)
        assert tuple(row.page_id for row in second.pages) == ids
        assert pinned.parameters.color_network == page.network == "fdat_m"
        assert second.parameters.color_network == current.network == "span_s"
        assert pinned.parameters.fingerprint != second.parameters.fingerprint
        assert current.result_path.read_bytes() != old_bytes
        assert page.result_path.read_bytes() == old_bytes
        assert "__fdat_m__" in page.export_name
        assert "__span_s__" in current.export_name
        assert ("illustrationjanai-denoise", "span_s", "cpu") in engine.prepared
        assert ("illustrationjanai-denoise", "span_s", "cpu") in engine.networks
        item.close()
        result = export_preview(
            pinned,
            tmp_path / page.export_name,
            (page.page_id,),
            control=control(),
            emit=lambda _: None,
        )
        assert result.status == "succeeded", result.issues
        assert result.published_paths[0].read_bytes() == old_bytes
    finally:
        item.close()
        if pinned is not None:
            pinned.close()


@pytest.mark.parametrize(
    ("count", "suffix", "image_format"), [(1, "jpg", "JPEG"), (3, "png", "PNG")]
)
def test_random_initial_group_includes_archives_and_pins_short_groups(
    tmp_path, monkeypatch, count, suffix, image_format
):
    config = GlobalConfig(config_dir=tmp_path / "settings")
    source = tmp_path / "source"
    (source / "a").mkdir(parents=True)
    Image.new("RGB", (6, 8), "black").save(source / "a/001.png")
    archive = source / "z.cbz"
    data = io.BytesIO()
    Image.new("RGB", (6, 8), "white").save(data, format=image_format)
    with zipfile.ZipFile(archive, "w") as stream:
        for index in range(count):
            stream.writestr(f"chapter/ac_{index:03}.{suffix}", data.getvalue())
    original = digest(archive)
    group_ids = natsorted(["a", str(archive)])
    seed = next(
        seed
        for seed in range(10)
        if random.Random(seed).choice(group_ids) == str(archive)
    )
    store = PreviewStore(config.config_dir)
    item = PreviewSession(config, store, _cpu_engine(store, monkeypatch), seed=seed)
    first = second = None
    try:
        item.load(source, UpscaleOptions(), control=control(), emit=lambda _: None)
        assert item.group_id == str(archive)
        assert item.samples[0].member == f"chapter/ac_000.{suffix}"
        assert len({page.page_id for page in item.samples}) == count
        preview = generate(item)
        assert len(preview.successful) == count
        with Image.open(preview.pages[0].result_path) as result:
            assert result.size == (12, 16) and result.getpixel((0, 0)) == 0
        first, second = item.pin(), item.pin()
        hashes = [
            (digest(page.original_path), digest(page.result_path))
            for page in first.pages
        ]
        item.select_group("a", control=control())
        generate(item)
        item.close()
        first.close()
        assert [
            (digest(page.original_path), digest(page.result_path))
            for page in second.pages
        ] == hashes
        roots = tuple(owner.path for owner in second._files)
        second.close()
        assert all(not root.exists() for root in roots)
        assert digest(archive) == original
    finally:
        item.close()
        if first is not None:
            first.close()
        if second is not None:
            second.close()


def test_library_preview_only_extracts_and_tracks_sampled_pages(tmp_path, monkeypatch):
    config = GlobalConfig(config_dir=tmp_path / "配置")
    source = tmp_path / "书库"
    source.mkdir()
    page = io.BytesIO()
    Image.new("L", (6, 8), 127).save(page, format="PNG")
    books = [source / f"卷 {index}.cbz" for index in range(5)]
    for book in books:
        with zipfile.ZipFile(book, "w") as archive:
            for number in (10, 9, 8, 7, 6, 5, 4, 3, 2):
                archive.writestr(f"内页/{number}.png", page.getvalue())
            archive.writestr("ComicInfo.xml", b"metadata")
    opened_archives = []
    opened_members = []
    zip_init = zipfile.ZipFile.__init__
    zip_open = zipfile.ZipFile.open

    def track_archive(self, file, *args, **kwargs):
        if Path(file).parent == source:
            opened_archives.append(Path(file))
        zip_init(self, file, *args, **kwargs)

    def track_member(self, name, *args, **kwargs):
        if Path(self.filename).parent == source:
            opened_members.append(
                name.filename if isinstance(name, zipfile.ZipInfo) else name
            )
        return zip_open(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "__init__", track_archive)
    monkeypatch.setattr(zipfile.ZipFile, "open", track_member)
    store = PreviewStore(config.config_dir)
    item = PreviewSession(config, store, PreviewEngine(), seed=13)
    try:
        item.load(source, UpscaleOptions(), control=control(), emit=lambda _: None)
        chosen = item.samples[0].source
        assert opened_archives == [chosen]
        assert set(opened_members) == {sample.member for sample in item.samples}
        assert len(opened_members) == len(item.samples) <= 4
        assert {sample.source for sample in item.samples} == {chosen}
        assert item.samples[0].member == "内页/2.png"
        assert "内页/10.png" not in {sample.member for sample in item.samples}
        cached = {path for path in item.root.rglob("*") if path.is_file()}
        assert len(cached) == 4
        for book in books:
            if book != chosen:
                book.unlink()
        first = generate(item)
        assert {row.original_path for row in first.successful} == cached
        second = generate(item, UpscaleOptions(scale=4))
        assert {row.original_path for row in second.successful} == cached
        monkeypatch.setattr(zipfile.ZipFile, "__init__", zip_init)
        monkeypatch.setattr(zipfile.ZipFile, "open", zip_open)
        with zipfile.ZipFile(chosen, "a") as archive:
            archive.writestr("new.txt", b"changed")
        request = item.request(UpscaleOptions(), device="cpu")
        result = item.generate(request, control=control(), emit=lambda _: None)
        assert result.status == "failed" and item.current is second
    finally:
        item.close()


@pytest.mark.parametrize("eager", [False, True])
def test_cancelled_regeneration_keeps_existing_pinned_and_main_results(
    tmp_path, monkeypatch, eager
):
    item, engine, _ = session(tmp_path, 2)
    pinned = None
    try:
        first = generate(item)
        pinned = item.pin()
        hashes = [digest(page.result_path) for page in pinned.pages]
        request = item.request(UpscaleOptions(scale=4), device="cpu")
        task = control()
        closed = []
        if eager:
            original_batch = engine.process_batch

            def process_batch(requests, **kwargs):
                results = tuple(original_batch(requests, **kwargs))
                try:
                    yield from results
                finally:
                    closed.append(
                        all(request.target_png.parent.is_dir() for request in requests)
                    )

            monkeypatch.setattr(engine, "process_batch", process_batch)

        def cancel_after_first(event):
            if event.kind == "upscale_preview":
                task.cancel()

        result = item.generate(request, control=task, emit=cancel_after_first)
        assert result.status == "cancelled"
        assert item.current is first
        assert [digest(page.result_path) for page in pinned.pages] == hashes
        assert not tuple(item.root.glob(f"generation-{request.generation}-*"))
        if eager:
            assert closed == [True]
    finally:
        item.close()
        if pinned is not None:
            pinned.close()


def test_batch_exit_failure_keeps_previous_preview_snapshot(tmp_path, monkeypatch):
    item, engine, _ = session(tmp_path, 2)
    try:
        previous = generate(item)
        hashes = [digest(page.result_path) for page in previous.pages]
        process_batch = engine.process_batch

        def fail_after_output(*args, **kwargs):
            yield from process_batch(*args, **kwargs)
            raise RuntimeError("CLI late failure")

        monkeypatch.setattr(engine, "process_batch", fail_after_output)
        request = item.request(UpscaleOptions(), device="cpu")
        result = item.generate(request, control=control(), emit=lambda _event: None)
        assert result.status == "failed"
        assert any("CLI late failure" in issue.message for issue in result.issues)
        assert item.current is previous
        assert [digest(page.result_path) for page in previous.pages] == hashes
    finally:
        item.close()
