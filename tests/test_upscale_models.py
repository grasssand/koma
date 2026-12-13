"""固定资源能力与路径边界；不联网，也不加载实际模型。"""

import hashlib
import io
import json
import multiprocessing
import os
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from io import BytesIO
from threading import Event
from types import SimpleNamespace

import pytest

from koma.core.task import TaskControl
from koma.core.upscale.catalog import (
    Asset,
    Model,
    ResourceFile,
    Weight,
    catalog,
    relative_path,
)
from koma.core.upscale.models import ModelStore


@pytest.fixture(autouse=True)
def isolated_system_temp(tmp_path, monkeypatch):
    temporary = tmp_path / "系统临时"
    temporary.mkdir()
    # 子进程沿环境变量使用同一临时根，跨实例锁测试不依赖真实用户缓存。
    for name in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(name, str(temporary))
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))


@pytest.mark.parametrize(
    "path",
    [
        "../model.onnx",
        "/model.onnx",
        "C:/model.onnx",
        "model\\page.onnx",
        "models/../outside",
        "models//page.onnx",
        "models/./page.onnx",
        "model:stream",
        "models/file.",
        "models/file ",
        "models/CON.onnx",
        "models/NUL",
        "models/COM1.bin",
        "models/invalid?.onnx",
        "",
    ],
)
def test_managed_resource_paths_cannot_escape_or_alias(path):
    with pytest.raises(ValueError):
        relative_path(path)


@pytest.mark.parametrize(
    ("height", "bucket"),
    [
        (1, 1200),
        (1250, 1200),
        (1251, 1300),
        (1350, 1300),
        (1351, 1400),
        (1450, 1400),
        (1451, 1500),
        (1550, 1500),
        (1551, 1600),
        (1760, 1600),
        (1761, 1920),
        (1984, 1920),
        (1985, 2048),
        (10000, 2048),
    ],
)
@pytest.mark.parametrize("scale", [2, 4])
def test_manga_weight_routes_by_full_corrected_page_height(height, bucket, scale):
    weight = catalog()["mangajanai"].weight(scale, height)
    assert f"_{bucket}p_" in weight.path
    assert weight.scale == scale


def _synthetic_model(archive_format="zip", *, native=False, model_id="realcugan"):
    files = {
        "weights/test.onnx": b"abcdefghij",
        "LICENSE.txt": b"fixture license",
    }
    if native:
        files["runtime/upscale.exe"] = b"native test runtime"
    package = BytesIO()
    with zipfile.ZipFile(package, "w") as archive:
        for name, contents in files.items():
            archive.writestr(name, contents)
        archive.writestr("unlisted.exe", b"must not be installed")
    payload = package.getvalue()
    members = tuple(
        ResourceFile(
            name,
            len(contents),
            hashlib.sha256(contents).hexdigest(),
            "runtime"
            if name.startswith("runtime/")
            else "weight"
            if name.startswith("weights/")
            else "license",
        )
        for name, contents in files.items()
    )
    asset = Asset(
        "https://github.com/nihui/realcugan-ncnn-vulkan/releases/download/test/model.zip",
        len(payload),
        hashlib.sha256(payload).hexdigest(),
        archive_format,
        members,
    )
    model = Model(
        model_id,
        "test",
        "测试模型",
        "ncnn" if native else "onnx",
        (2,),
        ("win32-amd64",),
        "MIT",
        "https://github.com/nihui/realcugan-ncnn-vulkan/tree/test",
        "MIT test license",
        (asset,),
        (Weight("selected", "weights/test.onnx", 2, "float16", 1),),
        "test fixture",
    )
    return model, payload


class _DownloadResponse(io.BytesIO):
    status = 200

    def __init__(self, payload, url):
        super().__init__(payload)
        self.url = url

    def geturl(self):
        return self.url


def _store(tmp_path, model, opener, **kwargs):
    store = ModelStore(
        tmp_path / "模型库",
        catalog_loader=lambda: {model.id: model},
        open_url=opener,
        platform_check=lambda _model: True,
        runtime_check=lambda _model: True,
        **kwargs,
    )
    store._cli_runtime = SimpleNamespace(supported=False)
    return store


def test_model_store_accepts_untouched_official_archive_tree(tmp_path):
    model = catalog()["realcugan"]
    store = ModelStore(
        tmp_path / "模型库",
        platform_check=lambda _model: True,
        runtime_check=lambda _model: True,
    )
    root = store.model_path(model.id, create=True)
    for member in model.assets[0].files:
        path = root.joinpath(*member.path.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"manual archive extraction")

    assert store.status(model.id).state == "ready"
    assert all(
        root.joinpath(*member.path.split("/")).is_file()
        for member in model.assets[0].files
    )
    with store.lease((model.id,)):
        store.verify_files(model.id)

    # 旧安装缺少新增文件时默认放大仍可用，选中降噪才必须有配对的参数文件。
    denoise = model.weight(2, 1, denoise_level=2)
    (root / model.archive_prefix / denoise.path).with_suffix(".param").unlink()
    with store.lease((model.id,)):
        store.verify_files(model.id, (model.weight(2, 1).id,))
        with pytest.raises(RuntimeError, match=r"up2x-denoise2x\.param"):
            store.verify_files(model.id, (denoise.id,))


@pytest.mark.parametrize("layout", ["config", "models"])
def test_model_store_installs_only_fixed_members_and_leases_use(
    tmp_path, directory_link, layout
):
    model, payload = _synthetic_model()
    calls = []

    def opener(url, timeout):
        calls.append((url, timeout))
        return _DownloadResponse(payload, url)

    actual = tmp_path / "实际模型库"
    actual.mkdir()
    alias = tmp_path / "模型库"
    if layout == "config":
        directory_link(alias, actual)
    else:
        alias.mkdir()
        (actual / "models").mkdir()
        directory_link(alias / "models", actual / "models")
    store = _store(tmp_path, model, opener)
    events = []
    result = store.install(
        model.id, TaskControl("install-test", events.append), events.append
    )
    assert result.status == "succeeded"
    assert store.status(model.id).state == "ready"
    model_root = store.root / model.id
    weight = model_root / "weights" / "test.onnx"
    assert weight == actual / "models/upscale" / model.id / "weights/test.onnx"
    assert weight.read_bytes() == b"abcdefghij"
    assert (model_root / "LICENSE.txt").read_bytes() == b"fixture license"
    assert not list(store.root.rglob("unlisted.exe"))
    assert len(calls) == 1

    again = store.install(
        model.id, TaskControl("install-again", events.append), events.append
    )
    assert again.status == "succeeded"
    assert again.stats["already_ready"] == 1
    assert len(calls) == 1

    with store.lease((model.id,)):
        assert store.status(model.id).state == "in_use"
        store.verify_files(model.id, ("selected",))
        blocked = store.remove(
            model.id,
            TaskControl("remove-while-leased", events.append),
            events.append,
        )
        assert blocked.status == "failed"
        assert weight.is_file()
    weight.write_bytes(b"ABCDEFGHIJ")
    with store.lease((model.id,)):
        store.verify_files(model.id, ("selected",))

    removed = store.remove(
        model.id, TaskControl("remove-test", events.append), events.append
    )
    assert removed.status == "succeeded"
    assert store.status(model.id).state == "not_installed"


def test_model_store_rejects_bad_download_without_publishing(tmp_path):
    model, payload = _synthetic_model()
    broken = payload[:-1] + bytes([payload[-1] ^ 1])
    store = _store(
        tmp_path,
        model,
        lambda url, _timeout: _DownloadResponse(broken, url),
    )
    result = store.install(
        model.id, TaskControl("bad-download", lambda _event: None), lambda _event: None
    )
    assert result.status == "failed"
    assert "SHA-256" in result.issues[0].message
    assert not store.model_path(model.id).exists()
    assert not list(store.downloads_root.rglob("*.part.*"))


def _hold_model_file_lock(root, ready, release, model_id="mangajanai"):
    store = ModelStore(root)
    with store._model_lock(model_id):
        ready.set()
        if not release.wait(10):
            raise TimeoutError("model lock test timed out")


@pytest.mark.parametrize("layout", ["config", "models"])
def test_model_store_reports_cross_process_lease_as_in_use(
    tmp_path, directory_link, layout
):
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    actual = tmp_path / "实际配置"
    actual.mkdir()
    alias = tmp_path / "配置链接"
    if layout == "config":
        directory_link(alias, actual)
        entry = alias / "尚未创建"
        target = actual / "尚未创建"
    else:
        alias.mkdir()
        (actual / "models").mkdir()
        directory_link(alias / "models", actual / "models")
        entry, target = alias, actual
    child = context.Process(
        target=_hold_model_file_lock,
        args=(str(entry), ready, release),
    )
    child.start()
    try:
        assert ready.wait(10)
        store = ModelStore(target)
        assert store.status("mangajanai").state == "in_use"
    finally:
        release.set()
        child.join(10)
    assert not child.is_alive()
    assert child.exitcode == 0


def test_model_store_cancellation_before_download_has_no_side_effects(tmp_path):
    model, _ = _synthetic_model()
    requests = []
    store = _store(
        tmp_path,
        model,
        lambda url, timeout: requests.append((url, timeout)),
    )
    control = TaskControl("cancel-install", lambda _event: None)
    control.cancel()
    result = store.install(model.id, control, lambda _event: None)
    assert result.status == "cancelled"
    assert requests == []
    assert not store.root.exists()


def _silent(_event):
    pass


def _control(name="models-boundary"):
    return TaskControl(name, _silent)


def _installed_store(tmp_path, *, native=False, model_id="realcugan"):
    model, payload = _synthetic_model(native=native, model_id=model_id)
    store = _store(
        tmp_path, model, lambda url, _timeout: _DownloadResponse(payload, url)
    )
    assert store.install(model.id, _control(), _silent).status == "succeeded"
    return store, model, payload


class _ChunkedResponse(_DownloadResponse):
    def read(self, size=-1):
        return super().read(min(size, 32))


@pytest.mark.parametrize("force", [False, True])
def test_archive_traversal_cannot_publish_or_replace_existing_model(tmp_path, force):
    model, payload = _synthetic_model()
    if force:
        store, model, payload = _installed_store(tmp_path)
    else:
        store = _store(tmp_path, model, None)
    package = BytesIO(payload)
    with zipfile.ZipFile(package, "a") as archive:
        archive.writestr("../../escaped.txt", b"must not escape")
    payload = package.getvalue()
    asset = replace(
        model.assets[0],
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    modified = replace(model, assets=(asset,))
    store._catalog_loader = lambda: {model.id: modified}
    store._open_url = lambda url, _timeout: _DownloadResponse(payload, url)
    result = store.install(model.id, _control(), _silent, force=force)
    assert result.status == "failed"
    assert not list(tmp_path.rglob("escaped.txt"))
    weight = store.model_path(model.id) / "weights/test.onnx"
    assert weight.exists() == force
    if force:
        assert weight.read_bytes() == b"abcdefghij"
        assert store.status(model.id).state == "ready"


def test_member_hash_failure_keeps_previous_ready_installation(tmp_path):
    store, model, payload = _installed_store(tmp_path)
    damaged = BytesIO()
    with (
        zipfile.ZipFile(BytesIO(payload)) as original,
        zipfile.ZipFile(damaged, "w") as archive,
    ):
        for name in original.namelist():
            contents = original.read(name)
            archive.writestr(
                name, b"ABCDEFGHIJ" if name.endswith(".onnx") else contents
            )
    data = damaged.getvalue()
    asset = replace(
        model.assets[0], size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
    )
    modified = replace(model, assets=(asset,))
    store._catalog_loader = lambda: {model.id: modified}
    store._open_url = lambda url, _timeout: _DownloadResponse(data, url)
    result = store.install(model.id, _control(), _silent, force=True)
    assert result.status == "failed"
    assert "成员 SHA-256" in result.issues[0].message
    assert store.status(model.id).state == "ready"
    with store.lease((model.id,)):
        store.verify_files(model.id)


def test_cancel_after_member_validation_leaves_old_installation_untouched(tmp_path):
    store, model, _ = _installed_store(tmp_path, native=True)
    control = _control()
    marker = store.model_path(model.id) / "old.txt"
    marker.write_bytes(b"old")

    def emit(event):
        if event.message.startswith("已校验模型成员") and event.current == event.total:
            control.cancel()

    assert store.install(model.id, control, emit, force=True).status == "cancelled"
    assert marker.read_bytes() == b"old"
    assert store.status(model.id).state == "ready"
    assert not list(store.staging_root.iterdir())


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_force_publication_failure_restores_old_version_or_keeps_recovery(
    tmp_path, monkeypatch, rollback_fails
):
    from koma.core.upscale import models as module

    store, model, _ = _installed_store(tmp_path, native=True)
    original_publish = module.publish_directory_no_replace
    marker = store.model_path(model.id) / "old.txt"
    marker.write_bytes(b"old installation")

    def publish(source, target):
        if source.is_relative_to(store.staging_root):
            if source.name == "model":
                raise OSError("fixture model publication failed")
            if rollback_fails and source.name == "backup-0":
                raise OSError("fixture rollback failed")
        return original_publish(source, target)

    monkeypatch.setattr(module, "publish_directory_no_replace", publish)
    result = store.install(model.id, _control(), _silent, force=True)
    assert result.status == "failed"
    assert "publication failed" in result.issues[0].message
    if rollback_fails:
        recovery = list(store.staging_root.iterdir())
        assert len(recovery) == 1
        assert str(recovery[0]) in result.issues[0].message
        assert (recovery[0] / "backup-0/old.txt").read_bytes() == b"old installation"
    else:
        assert marker.read_bytes() == b"old installation"
        assert store.status(model.id).state == "ready"
        assert not list(store.staging_root.iterdir())
        with store.lease((model.id,)):
            store.verify_files(model.id)


def test_submission_lease_reenters_on_worker_and_outlives_queue_reference(tmp_path):
    store, model, payload = _installed_store(tmp_path, native=True)
    worker_store = _store(
        tmp_path, model, lambda url, _timeout: _DownloadResponse(payload, url)
    )
    queued = store.lease((model.id, model.id))
    queued.__enter__()
    ready, release = Event(), Event()

    def work():
        with worker_store.lease((model.id,)):
            worker_store.verify_files(model.id)
            ready.set()
            assert release.wait(5)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(work)
        try:
            assert ready.wait(5)
            queued.__exit__(None, None, None)
            status = store.status(model.id)
            assert status.state == "in_use"
            assert status.installed_weight_bytes == model.weight_bytes
            assert status.installed_runtime_bytes == model.runtime_bytes
            assert store.remove(model.id, _control(), _silent).status == "failed"
            assert (
                store.install(model.id, _control(), _silent, force=True).status
                == "failed"
            )
            assert store.cleanup_cache().status == "failed"
        finally:
            release.set()
        future.result(timeout=5)
    assert store.status(model.id).state == "ready"
    with store._model_lock(model.id):
        pass


def test_native_components_are_colocated_and_removed_with_only_their_model(tmp_path):
    store, model, _ = _installed_store(tmp_path, native=True)
    runtime = store.model_path(model.id) / "runtime/upscale.exe"
    other = store.root / "waifu2x" / "runtime.exe"
    other.parent.mkdir()
    other.write_bytes(b"other model runtime")
    outside = tmp_path / "important.txt"
    outside.write_bytes(b"must survive")
    receipt = store.model_path(model.id) / ".koma-installed.json"
    receipt.write_text(
        json.dumps({"model_path": str(outside), "runtime_path": str(other.parent)}),
        encoding="utf-8",
    )
    assert runtime.read_bytes() == b"native test runtime"
    assert store.remove(model.id, _control(), _silent).status == "succeeded"
    assert not runtime.exists()
    assert store.status(model.id).state == "not_installed"
    assert outside.read_bytes() == b"must survive"
    assert other.read_bytes() == b"other model runtime"


def test_cache_references_protect_fixed_and_queued_exports_until_last_release(tmp_path):
    store, model, payload = _installed_store(tmp_path)
    another = _store(
        tmp_path, model, lambda url, _timeout: _DownloadResponse(payload, url)
    )
    cached = store.cache_root / "previews" / "session" / "result.png"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"preview output")
    fixed = store.retain_cache(cached.parent)
    queued = another.retain_cache(cached)
    fixed.__enter__()
    queued.__enter__()
    try:
        assert store.cleanup_cache().status == "failed"
        fixed.__exit__(None, None, None)
        assert another.cleanup_cache((model.id,)).status == "failed"
        assert cached.read_bytes() == b"preview output"
    finally:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(queued.__exit__, None, None, None).result(timeout=5)
    assert store.cleanup_cache().status == "succeeded"
    assert not cached.exists()


@pytest.mark.parametrize("kind", ["cache", "model"])
def test_cache_and_model_refuse_links_or_junctions(tmp_path, directory_link, kind):
    store, model, _ = _installed_store(tmp_path, native=True)
    outside = tmp_path / "unmanaged"
    outside.mkdir()
    original = outside / "keep.png"
    original.write_bytes(b"external bytes")
    if kind == "cache":
        linked = store.cache_root / "linked"
        directory_link(linked, outside)
        with (
            pytest.raises(ValueError, match=r"链接|junction"),
            store.retain_cache(linked / "keep.png"),
        ):
            pytest.fail("不能引用经过链接的缓存")
        assert store.cleanup_cache().status == "failed"
    else:
        assert store.remove(model.id, _control(), _silent).status == "succeeded"
        linked = store.model_path(model.id)
        directory_link(linked, outside)
        result = store.remove(model.id, _control(), _silent)
        assert result.status == "failed"
        assert (
            "链接" in result.issues[0].message or "junction" in result.issues[0].message
        )
    assert original.read_bytes() == b"external bytes"


def test_manual_named_weights_accept_custom_size_and_changed_hash_without_receipt(
    tmp_path,
):
    model, _ = _synthetic_model()
    store = _store(tmp_path, model, lambda *_args: pytest.fail("手动权重不应联网"))
    folder = store.model_path(model.id, create=True)
    weight = folder / "weights/test.onnx"
    weight.parent.mkdir()
    weight.write_bytes(b"user trained ONNX with a different size")
    assert store.status(model.id).state == "ready"
    assert store.status(model.id).installed_weight_bytes == weight.stat().st_size
    assert not (folder / ".koma-installed.json").exists()
    with store.lease((model.id,)):
        store.verify_files(model.id, ("selected",))
        weight.write_bytes(b"updated")
        store.verify_files(model.id, ("selected",))
        assert store.status(model.id).installed_weight_bytes == len(b"updated")
    assert store.install(model.id, _control(), _silent).stats["already_ready"] == 1
    assert weight.read_bytes() == b"updated"


@pytest.fixture
def grouped_store(tmp_path):
    base, _ = _synthetic_model(model_id="illustrationjanai-denoise")
    contents = {
        "weights/denoise.onnx": b"denoise official weight",
        "weights/detail.onnx": b"detail official weight",
        "LICENSE.txt": b"fixture license",
    }
    package = BytesIO()
    with zipfile.ZipFile(package, "w") as archive:
        for name, content in contents.items():
            archive.writestr(name, content)
    payload = package.getvalue()
    models = []
    for model_id, weight in (
        ("illustrationjanai-denoise", "weights/denoise.onnx"),
        ("illustrationjanai-detail", "weights/detail.onnx"),
    ):
        members = tuple(
            ResourceFile(
                name,
                len(contents[name]),
                hashlib.sha256(contents[name]).hexdigest(),
                role,
            )
            for name, role in ((weight, "weight"), ("LICENSE.txt", "license"))
        )
        asset = replace(
            base.assets[0],
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            files=members,
        )
        models.append(
            replace(
                base,
                id=model_id,
                assets=(asset,),
                weights=(replace(base.weights[0], path=weight),),
                package_id="illustrationjanai",
                package_name="IllustrationJaNai V3",
            )
        )
    requests, extractions = [], []

    def opener(url, _timeout):
        requests.append(url)
        return _DownloadResponse(payload, url)

    store = ModelStore(
        tmp_path / "模型库",
        catalog_loader=lambda: {model.id: model for model in models},
        open_url=opener,
        platform_check=lambda _model: True,
        runtime_check=lambda _model: True,
    )
    store._cli_runtime = SimpleNamespace(supported=False)
    handler = store._archive_factory()

    def extract(*args, **kwargs):
        extractions.append(args[0])
        return handler.extract(*args, **kwargs)

    store._archive_factory = lambda: SimpleNamespace(
        seven_zip=handler.seven_zip, extract=extract
    )
    yield store, tuple(models), requests, extractions, payload
    # fixture 自己的临时下载库不留到其他测试；失败恢复区仍由 tmp_path 接管。
    shutil.rmtree(store.cache_root, ignore_errors=True)


def _group_snapshot(store, models):
    return {
        path: path.read_bytes()
        for model in models
        for path in store.model_path(model.id).rglob("*")
        if path.is_file()
    }


def _install_custom_group(store, models):
    assert store.install(models[0].id, _control(), _silent).status == "succeeded"
    for model in models:
        (store.model_path(model.id) / model.weights[0].path).write_bytes(
            b"custom weight " + model.id.encode()
        )
        (store.model_path(model.id) / f"custom-{model.id}.txt").write_bytes(
            model.id.encode()
        )
    return _group_snapshot(store, models)


def test_group_download_extracts_once_and_complete_group_never_redownloads(
    grouped_store, monkeypatch
):
    from koma.core.upscale import models as module

    store, models, requests, extractions, payload = grouped_store
    publications, verified, events = [], [], []
    publish, sha256 = module.publish_directory_no_replace, module._sha256_file

    def record_publish(source, target):
        publications.append((source, target))
        return publish(source, target)

    def record_hash(path):
        verified.append(path.name)
        return sha256(path)

    monkeypatch.setattr(module, "publish_directory_no_replace", record_publish)
    monkeypatch.setattr(module, "_sha256_file", record_hash)
    result = store.install(models[1].id, _control(), events.append)
    assert result.status == "succeeded"
    assert result.stats["downloaded_bytes"] == len(payload)
    assert result.stats["installed_weight_bytes"] == sum(
        model.weight_bytes for model in models
    )
    assert len(requests) == len(extractions) == 1
    assert [target for _, target in publications] == [store.root / "illustrationjanai"]
    assert sorted(verified) == ["LICENSE.txt", "denoise.onnx", "detail.onnx"]
    progress = [event for event in events if event.message.startswith("已校验模型成员")]
    assert [(event.current, event.total) for event in progress] == [
        (1, 3),
        (2, 3),
        (3, 3),
    ]
    assert len(list(store.root.glob("illustrationjanai*"))) == 1
    for model in models:
        assert store.status(model.id).state == "ready"
        assert store.model_path(model.id) == store.root / "illustrationjanai"
        with store.lease((model.id,)):
            store.verify_files(model.id)
    again = store.install(models[0].id, _control(), _silent)
    assert again.status == "succeeded" and again.stats["already_ready"] == 1
    assert len(requests) == len(extractions) == 1


def test_group_completion_preserves_ready_custom_variant(grouped_store):
    store, models, requests, extractions, _ = grouped_store
    ready = models[0]
    folder = store.model_path(ready.id, create=True)
    weight = folder / ready.weights[0].path
    weight.parent.mkdir()
    weight.write_bytes(b"irreplaceable custom trained model")
    (folder / "custom.txt").write_bytes(b"keep me")
    before = _group_snapshot(store, (ready,))
    assert store.install(models[1].id, _control(), _silent).status == "succeeded"
    assert all(path.read_bytes() == content for path, content in before.items())
    assert all(store.status(model.id).state == "ready" for model in models)
    assert len(requests) == len(extractions) == 1


def test_group_incomplete_custom_directory_requires_explicit_removal(grouped_store):
    store, models, requests, extractions, _ = grouped_store
    folder = store.model_path(models[1].id, create=True)
    custom = folder / "custom.txt"
    custom.write_bytes(b"never replace this implicitly")
    result = store.install(models[0].id, _control(), _silent)
    assert result.status == "failed"
    assert "先明确删除" in result.issues[0].message
    assert requests == extractions == []
    assert custom.read_bytes() == b"never replace this implicitly"
    assert store.model_path(models[0].id) == folder


@pytest.mark.parametrize("fault", ["cancel", "member_hash", "backup", "publish"])
def test_group_preparation_or_publication_failure_preserves_all_old_files(
    grouped_store, monkeypatch, fault
):
    from koma.core.upscale import models as module

    store, models, _, _, _ = grouped_store
    before = _install_custom_group(store, models)
    control = _control()
    emit = _silent
    if fault == "cancel":

        def emit(event):
            if (
                event.message.startswith("已校验模型成员")
                and event.current == event.total
            ):
                control.cancel()
    elif fault == "member_hash":
        bad = replace(models[1].assets[0].files[0], sha256="0" * 64)
        broken = replace(
            models[1],
            assets=(
                replace(
                    models[1].assets[0],
                    files=(
                        bad,
                        models[1].assets[0].files[1],
                    ),
                ),
            ),
        )
        store._catalog_loader = lambda: {models[0].id: models[0], broken.id: broken}
    else:
        publish = module.publish_directory_no_replace

        def fail(source, target):
            if (fault == "backup" and target.name == "backup-0") or (
                fault == "publish" and source.name == "model"
            ):
                raise OSError("fixture grouped publication failure")
            return publish(source, target)

        monkeypatch.setattr(module, "publish_directory_no_replace", fail)
    result = store.install(models[0].id, control, emit, force=True)
    assert result.status == ("cancelled" if fault == "cancel" else "failed")
    assert _group_snapshot(store, models) == before
    assert all(store.status(model.id).state == "ready" for model in models)
    assert not list(store.staging_root.iterdir())
    assert not list(store.downloads_root.iterdir())


def test_partial_group_removal_does_not_touch_other_model(grouped_store, monkeypatch):
    from koma.core.upscale import models as module

    store, models, _, _, _ = grouped_store
    moves = []
    publish = module.publish_directory_no_replace

    def record(source, target):
        moves.append((source, target))
        return publish(source, target)

    monkeypatch.setattr(module, "publish_directory_no_replace", record)
    partial = store.model_path(models[1].id, create=True) / "custom.txt"
    partial.write_bytes(b"partial custom installation")
    other = store.root / "waifu2x/custom.txt"
    other.parent.mkdir()
    other.write_bytes(b"unrelated model")
    result = store.remove(models[0].id, _control(), _silent)
    assert result.status == "succeeded" and result.stats["removed"] == 1
    assert [source for source, _ in moves] == [store.root / "illustrationjanai"]
    assert all(store.status(model.id).state == "not_installed" for model in models)
    assert other.read_bytes() == b"unrelated model"


@pytest.fixture
def cli_runtime(tmp_path, monkeypatch):
    from koma.core.upscale import runtime as module

    model, payload = _synthetic_model(native=True, model_id="mangajanai-cli")
    model = replace(model, runtime="cli", executable="runtime/upscale.exe")
    monkeypatch.setattr(module, "_runtime_model", lambda: model)
    runtime = module.CliRuntime(tmp_path / "模型库")
    runtime._store._platform_check = lambda _model: True
    runtime._store._open_url = lambda url, _timeout: _DownloadResponse(payload, url)
    return runtime, model, payload


@pytest.mark.parametrize("model_id", ["mangajanai", "illustrationjanai-denoise"])
def test_cli_completion_keeps_manual_weights_and_model_removal_keeps_components(
    tmp_path, cli_runtime, directory_link, model_id
):
    runtime, _, payload = cli_runtime
    actual_models = tmp_path / "持久化模型库"
    actual_models.mkdir()
    runtime._store.config_dir.mkdir()
    directory_link(runtime._store.config_dir / "models", actual_models)
    linked_runtime = type(runtime)(runtime._store.config_dir)
    linked_runtime._store._platform_check = runtime._store._platform_check
    runtime = linked_runtime
    model, _ = _synthetic_model(model_id=model_id)
    requests = []
    store = _store(tmp_path, model, lambda *_: pytest.fail("不能重下已装权重"))
    store._cli_runtime = runtime
    weight = store.model_path(model.id, create=True) / "weights/test.onnx"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"user custom weights")

    def opener(url, _timeout):
        requests.append(url)
        return _DownloadResponse(payload, url)

    runtime._store._open_url = opener
    assert store.status(model.id).state == "ready"
    assert store.install(model.id, _control(), _silent).status == "succeeded"
    executable = runtime.verify()
    from koma.core.upscale.runtime import CliRuntime

    alias = tmp_path / "链接配置目录"
    directory_link(alias, runtime._store.config_dir)
    observer = CliRuntime(alias)
    observer._store._platform_check = runtime._store._platform_check
    assert observer.verify() == executable
    assert executable.is_relative_to(actual_models / "runtimes" / "mangajanai-cli")
    assert executable.read_bytes() == b"native test runtime"
    assert weight.read_bytes() == b"user custom weights"
    assert not (runtime.root / "unlisted.exe").exists()
    assert store.install(model.id, _control(), _silent).status == "succeeded"
    assert len(requests) == 1
    assert store.remove(model.id, _control(), _silent).status == "succeeded"
    assert runtime.verify() == executable


@pytest.mark.parametrize("fault", ["hash", "cancel", "publish"])
def test_cli_repair_failure_preserves_previous_components_and_weights(
    tmp_path, cli_runtime, monkeypatch, fault
):
    from koma.core.upscale import models as module

    runtime, model, payload = cli_runtime
    assert runtime.install(_control(), _silent).status == "succeeded"
    marker = runtime.root / "keep.txt"
    marker.write_bytes(b"existing component data")
    # 模拟某个组件缺失，触发安全重装；其余旧组件必须一直可恢复。
    missing = runtime.root / model.assets[0].files[0].path
    missing.unlink()
    original = {
        path.relative_to(runtime.root): path.read_bytes()
        for path in runtime.root.rglob("*")
        if path.is_file()
    }
    weight = runtime._store.config_dir / "models/upscale/mangajanai/manual.onnx"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"manual weight must survive")
    control = _control()

    def emit(event):
        if fault == "cancel" and event.message.startswith("已校验模型成员"):
            control.cancel()

    if fault == "hash":
        broken = payload[:-1] + bytes([payload[-1] ^ 1])
        runtime._store._open_url = lambda url, _timeout: _DownloadResponse(broken, url)
    if fault == "publish":
        publish = module.publish_directory_no_replace

        def fail_new_publication(source, target):
            if source.name == "model" and target == runtime.root:
                raise OSError("模拟组件发布失败")
            return publish(source, target)

        monkeypatch.setattr(
            module, "publish_directory_no_replace", fail_new_publication
        )
    result = runtime.install(control, emit)
    assert result.status == ("cancelled" if fault == "cancel" else "failed")
    assert {
        path.relative_to(runtime.root): path.read_bytes()
        for path in runtime.root.rglob("*")
        if path.is_file()
    } == original
    assert weight.read_bytes() == b"manual weight must survive"


def test_cli_verify_rejects_same_size_tampering_after_cached_validation(cli_runtime):
    runtime, _, _ = cli_runtime
    assert runtime.install(_control(), _silent).status == "succeeded"
    executable = runtime.verify()
    executable.write_bytes(b"x" * executable.stat().st_size)
    timestamp = executable.stat().st_mtime_ns + 1_000_000_000
    os.utime(executable, ns=(timestamp, timestamp))
    assert runtime.available()
    with pytest.raises(RuntimeError, match="SHA-256"):
        runtime.verify()


@pytest.mark.parametrize("include_cli", [False, True])
def test_cli_removal_waits_for_queued_and_worker_model_references(
    tmp_path, cli_runtime, include_cli
):
    runtime, _, _ = cli_runtime
    assert runtime.install(_control(), _silent).status == "succeeded"
    model, _ = _synthetic_model(model_id="mangajanai")
    store = _store(tmp_path, model, lambda *_: pytest.fail("不能下载已有权重"))
    worker_store = _store(tmp_path, model, lambda *_: pytest.fail("不能下载已有权重"))
    weight = store.model_path(model.id, create=True) / "weights/test.onnx"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"manual weight must survive")
    executable = runtime.verify()
    original = executable.read_bytes()
    with ExitStack() as worker:
        with store.lease((model.id,), include_cli=include_cli):
            assert runtime.status().state == ("in_use" if include_cli else "ready")
            result = runtime.remove(_control(), _silent)
            assert result.status == ("failed" if include_cli else "succeeded")
            worker.enter_context(
                worker_store.lease((model.id,), include_cli=include_cli)
            )
        if include_cli:
            assert runtime.remove(_control(), _silent).status == "failed"
            from koma.core.upscale.runtime import CliUpdate

            result = runtime.update(
                CliUpdate(model.revision, model), _control(), _silent
            )
            assert result.status == "failed" and "使用" in result.issues[0].message
            assert executable.read_bytes() == original
    assert runtime.remove(_control(), _silent).status == "succeeded"
    assert not runtime.root.exists()
    assert weight.read_bytes() == b"manual weight must survive"


def test_cli_removal_rejects_another_instance_using_the_runtime(cli_runtime):
    runtime, model, _ = cli_runtime
    assert runtime.install(_control(), _silent).status == "succeeded"
    executable = runtime.verify()
    original = executable.read_bytes()
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    child = context.Process(
        target=_hold_model_file_lock,
        args=(str(runtime._store.config_dir), ready, release, model.id),
    )
    child.start()
    try:
        assert ready.wait(10)
        assert runtime.status().state == "in_use"
        assert runtime.remove(_control(), _silent).status == "failed"
        from koma.core.upscale.runtime import CliUpdate

        result = runtime.update(CliUpdate(model.revision, model), _control(), _silent)
        assert result.status == "failed" and "占用" in result.issues[0].message
        assert executable.read_bytes() == original
    finally:
        release.set()
        child.join(10)
    assert not child.is_alive() and child.exitcode == 0
    assert runtime.remove(_control(), _silent).status == "succeeded"


@pytest.fixture
def cli_update_case(tmp_path, monkeypatch):
    from koma.config import ExtensionsConfig
    from koma.core.archive import ArchiveHandler
    from koma.core.upscale import runtime as module

    base = module._runtime_model()
    packages = {}
    versions = []
    for version, tag in (("v0.10.0", "runtime-1"), ("v0.11.0", "runtime-2")):
        assets = []
        for repo, release, name, names in (
            (
                module._CLI_REPO,
                version,
                "mangajanai-windows-x64.zip",
                ("mangajanai.exe", "aji.dll", "aji_dml.dll"),
            ),
            (
                module._RUNTIME_REPO,
                tag,
                "dml-runtime-windows-x64.7z",
                ("DirectML.dll", "onnxruntime.dll", "DirectML_LICENSE.txt"),
            ),
        ):
            files = {name: f"{version}:{name}".encode() for name in names}
            archive = BytesIO()
            with zipfile.ZipFile(archive, "w") as package:
                for path, content in files.items():
                    package.writestr(path, content)
                package.writestr("models/unrequested.onnx", b"must not be installed")
                package.writestr("aji_cuda.dll", b"must not be installed")
            payload = archive.getvalue()
            url = f"https://github.com/{repo}/releases/download/{release}/{name}"
            packages[url] = payload
            assets.append(
                Asset(
                    url,
                    len(payload),
                    hashlib.sha256(payload).hexdigest(),
                    "zip" if name.endswith("zip") else "7z",
                    tuple(
                        ResourceFile(
                            path,
                            len(content),
                            hashlib.sha256(content).hexdigest(),
                            "runtime" if path.endswith((".exe", ".dll")) else "license",
                        )
                        for path, content in files.items()
                    ),
                )
            )
        versions.append(
            replace(
                base,
                revision=f"{version}-{tag}",
                assets=tuple(assets),
                license_source=f"https://github.com/{module._CLI_REPO}/tree/{version}",
            )
        )
    old, new = versions
    monkeypatch.setattr(module, "_runtime_model", lambda: old)
    runtime = module.CliRuntime(tmp_path / "模型库")
    runtime._store._platform_check = lambda _: True
    handler = ArchiveHandler(ExtensionsConfig())
    # 两个小 ZIP 分别模拟 CLI 与 7z 内容，仍复用真实安全解压和事务发布。
    handler.seven_zip = "fixture"
    monkeypatch.setattr(handler, "_extract_7z", handler._extract_zipfile)
    runtime._store._archive_factory = lambda: handler
    downloads = []

    def download(url, _timeout):
        downloads.append(url)
        return _DownloadResponse(packages[url], url)

    runtime._store._open_url = download
    assert runtime.install(_control(), _silent).status == "succeeded"
    downloads.clear()
    latest_url = f"https://api.github.com/repos/{module._CLI_REPO}/releases/latest"
    source_url = (
        f"https://raw.githubusercontent.com/{module._CLI_REPO}/v0.11.0/src/setup.rs"
    )
    index_url = f"https://github.com/{module._RUNTIME_REPO}/releases/download/runtime-2/packs-windows-x64.json"
    cli, dml = new.assets
    release = {
        "tag_name": "v0.11.0",
        "draft": False,
        "prerelease": False,
        "assets": [
            {
                "name": "mangajanai-windows-x64.zip",
                "size": cli.size_bytes,
                "digest": f"sha256:{cli.sha256}",
                "browser_download_url": cli.url,
            }
        ],
    }
    index = json.dumps(
        {
            "packs": [
                {
                    "name": "dml-runtime",
                    "url": dml.url,
                    "bytes": dml.size_bytes,
                    "sha256": dml.sha256,
                    "files": [
                        {
                            "path": member.path,
                            "bytes": member.size_bytes,
                            "sha256": member.sha256,
                        }
                        for member in dml.files
                    ],
                }
            ]
        }
    ).encode()
    metadata = {
        latest_url: json.dumps(release).encode(),
        index_url: index,
        source_url: (
            f'const RUNTIME_REPO: &str = "{module._RUNTIME_REPO}";\n'
            'const RUNTIME_TAG: &str = "runtime-2";\n'
            f'const RUNTIME_INDEX_SHA256_WINDOWS: &str = "{hashlib.sha256(index).hexdigest()}";'
        ).encode(),
    }
    metadata_requests = []

    def fetch(url, _timeout):
        metadata_requests.append(url)
        return _DownloadResponse(metadata[url], url)

    runtime._open_metadata = fetch
    help_text = """--no-config --model --aji-dir --backend --device --native --format
--no-auto-levels --gray-threshold --tile --overlap --streams --workers --cache-dir
--progress --verbose --list-devices"""
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda args, **_: subprocess.CompletedProcess(
            args,
            0,
            help_text if "--help" in args else '[{"id": 0, "name": "fixture GPU"}]',
            "",
        ),
    )
    weight = runtime._store.config_dir / "models/upscale/mangajanai/custom.onnx"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"custom model")
    (runtime.root / "user.ini").write_bytes(b"user settings")
    return SimpleNamespace(
        runtime=runtime,
        old=old,
        new=new,
        weight=weight,
        packages=packages,
        downloads=downloads,
        metadata=metadata,
        release=release,
        latest_url=latest_url,
        index_url=index_url,
        metadata_requests=metadata_requests,
    )


def test_cli_update_persists_across_instances_and_repairs_without_downgrading(
    cli_update_case,
):
    from koma.core.upscale.runtime import CliRuntime

    case = cli_update_case
    runtime = case.runtime
    observer = CliRuntime(runtime._store.config_dir)
    observer._store._platform_check = lambda _: True
    assert observer.model.revision == case.old.revision
    assert case.metadata_requests == []
    events = []
    assert (
        runtime.check_update(_control(), events.append).stats["update_available"] == 1
    )
    assert case.downloads == []
    result = runtime.update(events[-1].payload, _control(), _silent)
    assert result.status == "succeeded", result.issues
    assert observer.model.revision == case.new.revision
    assert observer.verify().read_bytes() == b"v0.11.0:mangajanai.exe"
    assert case.weight.read_bytes() == b"custom model"
    assert (runtime.root / "user.ini").read_bytes() == b"user settings"
    assert not (runtime.root / "models").exists()
    assert not (runtime.root / "aji_cuda.dll").exists()
    assert runtime.install(_control(), _silent).stats["already_ready"] == 1
    assert len(case.downloads) == 2
    # 后续补齐模型或修复运行库，必须继续使用已确认的新版本而不是内置旧版。
    (runtime.root / "aji.dll").unlink()
    assert runtime.install(_control(), _silent).status == "succeeded"
    assert observer.verify().read_bytes() == b"v0.11.0:mangajanai.exe"
    assert observer.model.revision == case.new.revision
    assert runtime.check_update(_control(), _silent).stats["update_available"] == 0


@pytest.mark.parametrize("version", ["v0.10.0", "v0.9.9"])
def test_cli_update_does_not_download_or_offer_a_downgrade(cli_update_case, version):
    case = cli_update_case
    case.release["tag_name"] = version
    case.metadata[case.latest_url] = json.dumps(case.release).encode()
    events = []
    result = case.runtime.check_update(_control(), events.append)
    assert result.stats["update_available"] == 0
    assert events[-1].payload is None
    assert case.downloads == [] and case.metadata_requests == [case.latest_url]
    assert case.runtime.verify().read_bytes() == b"v0.10.0:mangajanai.exe"


@pytest.mark.parametrize(
    "fault", ["index", "archive", "interface", "cancel", "publish"]
)
def test_cli_update_failure_keeps_previous_version_and_user_files(
    cli_update_case, monkeypatch, fault
):
    from koma.core.upscale import models as module
    from koma.core.upscale import runtime as runtime_module

    case = cli_update_case
    runtime = case.runtime
    before = {
        path.relative_to(runtime.root): path.read_bytes()
        for path in runtime.root.rglob("*")
        if path.is_file()
    }
    if fault == "index":
        case.metadata[case.index_url] += b"tampered"
    events = []
    result = runtime.check_update(_control(), events.append)
    if fault != "index":
        assert result.status == "succeeded", result.issues
        if fault == "archive":
            url = case.new.assets[0].url
            case.packages[url] = case.packages[url][:-1] + b"x"
        elif fault == "interface":
            monkeypatch.setattr(
                runtime_module.subprocess,
                "run",
                lambda args, **_: subprocess.CompletedProcess(
                    args, 0, "incompatible CLI", ""
                ),
            )
        elif fault == "publish":
            publish = module.publish_directory_no_replace

            def fail_new(source, target):
                if source.name == "model" and target == runtime.root:
                    raise OSError("模拟更新发布失败")
                return publish(source, target)

            monkeypatch.setattr(module, "publish_directory_no_replace", fail_new)
        control = _control()

        def emit(event):
            if fault == "cancel" and event.message.startswith("已校验更新包：2"):
                control.cancel()

        result = runtime.update(events[-1].payload, control, emit)
    assert result.status == ("cancelled" if fault == "cancel" else "failed")
    assert {
        path.relative_to(runtime.root): path.read_bytes()
        for path in runtime.root.rglob("*")
        if path.is_file()
    } == before
    assert runtime.model.revision == case.old.revision
    assert runtime.verify().read_bytes() == b"v0.10.0:mangajanai.exe"
    assert case.weight.read_bytes() == b"custom model"
