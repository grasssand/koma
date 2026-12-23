"""无模型/无 Qt 的后端张量、路由、取消与参数测试。"""

import io
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageCms, ImageOps

from koma.core.results import Status
from koma.core.task import TaskCancelled, TaskControl
from koma.core.upscale import devices
from koma.core.upscale.catalog import catalog
from koma.core.upscale.cli import CliBackend, CliResult, running_cli
from koma.core.upscale.engine import (
    BackendOutput,
    PageRequest,
    UpscaleEngine,
    decode_page,
    group_page_requests,
)
from koma.core.upscale.source import stamp


@pytest.fixture(autouse=True)
def no_real_gpu(monkeypatch):
    monkeypatch.setattr("koma.core.upscale.engine.gpu_devices", lambda: ())
    monkeypatch.setattr(devices, "gpu_devices", lambda: ())


class FakeCli:
    def __init__(self):
        self.devices = []
        self.weights = []
        self.inputs = []

    def prepare(self, device):
        self.devices.append(device)

    def run(self, inputs, weight, *, directory, device, control):
        self.inputs.append(tuple(inputs))
        self.weights.append(weight)
        self.devices.append(device)
        scale = 4 if weight.name.startswith("4x") else 2
        for index, source in enumerate(inputs):
            control.checkpoint()
            target = directory / (source.stem + "-result.png")
            with Image.open(source) as image:
                image.resize(
                    tuple(value * scale for value in image.size),
                    Image.Resampling.NEAREST,
                ).save(target)
            yield CliResult(index, target, 1)


class FakeProcess:
    """已启动的小型假进程；保留终止、回收和管道关闭的独立生命周期。"""

    def __init__(self, returncode=0, output=""):
        self.exitcode = returncode
        self.returncode = None
        self.stdout = io.StringIO(output)
        self.output_length = len(output)
        self.killed = False
        self.waited = False

    def poll(self):
        if self.returncode is None and self.stdout.tell() == self.output_length:
            self.returncode = self.exitcode
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self):
        self.waited = True
        if self.returncode is None:
            self.returncode = self.exitcode
        return self.returncode


class FakeSession:
    def __init__(self, scale, value=0.5, *, fail=False):
        self.scale = scale
        self.value = value
        self.fail = fail
        self.calls = []

    def get_inputs(self):
        return [
            SimpleNamespace(
                name="input", type="tensor(float16)", shape=[1, 3, "height", "width"]
            )
        ]

    def get_outputs(self):
        return [
            SimpleNamespace(
                name="output", type="tensor(float16)", shape=[1, 3, "height", "width"]
            )
        ]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def disable_fallback(self):
        return None

    def run(self, _output_names, feeds):
        tensor = feeds["input"]
        self.calls.append(tensor.shape)
        if self.fail:
            raise RuntimeError("CPU FP16 self-test failed")
        batch, channels, height, width = tensor.shape
        return [
            np.full(
                (batch, channels, height * self.scale, width * self.scale),
                self.value,
                dtype=tensor.dtype,
            )
        ]


class StopAfterOneTile:
    def __init__(self):
        self.calls = 0

    def checkpoint(self):
        self.calls += 1
        if self.calls == 2:
            raise TaskCancelled("tile boundary")


def control():
    return TaskControl("upscale-test", lambda _event: None)


def prepare_model(model_root: Path, model_id: str, scale: int) -> None:
    model = catalog()[model_id]
    weight = model.weight(scale, 64)
    path = model_root / (model.package_id or model.id) / weight.path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"verified by the injected test backend")


def factory_for(sessions):
    def create(path, options, *, providers):
        scale = 4 if Path(path).name.startswith("4x") else 2
        value = 0.25 if "mangajanai" in Path(path).parts else 0.75
        session = FakeSession(scale, value)
        sessions.append((session, options, providers))
        return session

    return create


def make_engine(model_root, factory, providers=("CPUExecutionProvider",), popen=None):
    return UpscaleEngine(
        model_root,
        session_factory=factory,
        available_providers=providers,
        platform_check=lambda _model: True,
        popen=popen if popen is not None else subprocess.Popen,
    )


def test_onnx_routes_fixed_rgb_float16_scale_and_blended_canvas(tmp_path):
    model_root = tmp_path / "models"
    prepare_model(model_root, "mangajanai", 2)
    prepare_model(model_root, "illustrationjanai-denoise", 2)
    sessions = []
    engine = make_engine(model_root, factory_for(sessions))
    page = np.full((64, 70, 3), 127, dtype=np.uint8)

    manga = engine.upscale_rgb(
        page,
        model_id="mangajanai",
        scale=2,
        device="cpu",
        control=control(),
    )
    color = engine.upscale_rgb(
        page,
        model_id="illustrationjanai-denoise",
        scale=2,
        device="cpu",
        control=control(),
    )

    assert manga.image.shape == (128, 140, 3)
    assert color.image.shape == (128, 140, 3)
    assert manga.model_id == "mangajanai"
    assert color.model_id == "illustrationjanai-denoise"
    assert np.all(manga.image == 64)
    assert np.all(color.image == 191)
    assert len(sessions) == 2
    assert all(options.enable_mem_pattern is False for _, options, _ in sessions)
    assert all(
        options.execution_mode.name == "ORT_SEQUENTIAL" for _, options, _ in sessions
    )
    assert all(session.calls[0][0:2] == (1, 3) for session, _, _ in sessions)


def test_onnx_runs_exact_four_x_on_cpu_when_gpu_provider_unavailable(tmp_path):
    model_root = tmp_path / "models"
    prepare_model(model_root, "mangajanai", 4)
    sessions = []
    engine = make_engine(
        model_root,
        factory_for(sessions),
        providers=("CPUExecutionProvider",),
    )
    result = engine.upscale_rgb(
        np.full((32, 32, 3), 100, dtype=np.uint8),
        model_id="mangajanai",
        scale=4,
        device="auto",
        control=control(),
    )

    assert result.image.shape == (128, 128, 3)
    assert result.provider == "CPUExecutionProvider"
    assert len(sessions) == 1


def test_onnx_cpu_rejects_incompatible_fp16_weight(tmp_path):
    model_root = tmp_path / "models"
    prepare_model(model_root, "illustrationjanai-denoise", 2)

    def create(_path, _options, *, providers):
        assert providers == ["CPUExecutionProvider"]
        return FakeSession(2, fail=True)

    engine = make_engine(model_root, create)
    with pytest.raises(RuntimeError, match="当前 JaNai 权重不支持此 CPU 运行环境"):
        engine.upscale_rgb(
            np.zeros((32, 32, 3), dtype=np.uint8),
            model_id="illustrationjanai-denoise",
            scale=2,
            device="cpu",
            control=control(),
        )


def test_onnx_cancellation_is_checked_before_next_tile(tmp_path):
    model_root = tmp_path / "models"
    prepare_model(model_root, "mangajanai", 2)
    sessions = []
    engine = make_engine(model_root, factory_for(sessions))

    with pytest.raises(TaskCancelled, match="tile boundary"):
        engine.upscale_rgb(
            np.zeros((300, 600, 3), dtype=np.uint8),
            model_id="mangajanai",
            scale=2,
            device="cpu",
            control=StopAfterOneTile(),
        )

    assert len(sessions[0][0].calls) == 2  # CPU 自检一次，实际 tile 一次


def test_known_four_x_output_can_exceed_source_pixel_limit(tmp_path, monkeypatch):
    from koma.core.upscale.png import open_result_png

    source = tmp_path / "source.png"
    target = tmp_path / "output.png"
    Image.new("RGB", (10, 10)).save(source)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 400)
    prepare_model(tmp_path, "mangajanai", 4)
    sessions = []
    engine = make_engine(tmp_path, factory_for(sessions))

    result = engine.process(
        source, target, model_id="mangajanai", scale=4, device="cpu", control=control()
    )

    assert result.status is Status.SUCCEEDED
    assert result.output_size == (40, 40)
    with open_result_png(target, (40, 40)) as output:
        assert output.getpixel((0, 0)) == 64
    with pytest.raises(Image.DecompressionBombError):
        Image.open(target)


def test_input_bomb_is_rejected_before_inference(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    target = tmp_path / "output.png"
    Image.new("RGB", (10, 10)).save(source)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 40)
    sessions = []
    engine = make_engine(tmp_path, factory_for(sessions))

    result = engine.process(
        source, target, model_id="mangajanai", scale=4, device="cpu", control=control()
    )

    assert result.status is Status.FAILED
    assert not sessions and not target.exists()


@pytest.mark.parametrize("output", ["valid", "wrong_size", "corrupt", "jpeg", "16bit"])
def test_native_four_x_output_is_checked_against_task_canvas(
    tmp_path, monkeypatch, output
):
    from koma.core.upscale.png import open_result_png

    prepare_native(tmp_path)
    source = tmp_path / "source.png"
    target = tmp_path / "result.png"
    Image.new("RGB", (10, 10), (10, 20, 30)).save(source)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 400)

    def runner(args, **kwargs):
        path = Path(args[args.index("-o") + 1])
        size = (40, 39) if output == "wrong_size" else (40, 40)
        if output == "16bit":
            Image.new("I;16", size, 1024).save(path)
        else:
            Image.new("RGB", size, (10, 20, 30)).save(
                path, format="JPEG" if output == "jpeg" else "PNG"
            )
        if output == "corrupt":
            path.write_bytes(path.read_bytes()[:-12])
        return FakeProcess()

    engine = make_engine(tmp_path, lambda *_args, **_kwargs: None, popen=runner)
    result = engine.process(
        source, target, model_id="realcugan", scale=4, device="cpu", control=control()
    )

    if output == "valid":
        assert result.status is Status.SUCCEEDED
        with open_result_png(target, (40, 40)) as image:
            assert image.getpixel((39, 39)) == (10, 20, 30)
        with pytest.raises(Image.DecompressionBombError):
            Image.open(target)
    else:
        assert result.status is Status.FAILED
        assert not target.exists()


@pytest.mark.parametrize(
    ("model_id", "scale", "device", "nested_package", "level"),
    [
        ("realcugan", 2, "auto", False, -1),
        ("realcugan", 4, "cpu", True, -1),
        ("waifu2x", 2, "cpu", False, -1),
        ("waifu2x", 4, "auto", True, -1),
        ("realcugan", 2, "cpu", False, 1),
        ("realcugan", 4, "cpu", True, 3),
        ("waifu2x", 2, "auto", False, 2),
        ("waifu2x", 4, "auto", True, 3),
    ],
)
def test_ncnn_uses_fixed_single_page_arguments_and_no_tta(
    tmp_path, model_id, scale, device, nested_package, level
):
    model = catalog()[model_id]
    model_root = tmp_path / "models"
    package_root = model_root / model.id
    if nested_package:
        package_root /= model.archive_prefix
    model_directory = package_root / model.model_directory
    executable = package_root / model.executable
    model_directory.mkdir(parents=True)
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_bytes(b"fixed test binary")
    source = tmp_path / "input page.png"
    target = tmp_path / "output page.png"
    source.write_bytes(b"source PNG")
    commands = []

    def runner(args, **kwargs):
        commands.append((args, kwargs))
        Path(args[args.index("-o") + 1]).write_bytes(b"output PNG")
        return FakeProcess()

    engine = UpscaleEngine(
        model_root,
        session_factory=lambda *_args, **_kwargs: None,
        available_providers=("CPUExecutionProvider",),
        platform_check=lambda _model: True,
        popen=runner,
        vulkan_device_index=lambda: 0,
    )
    engine.prepare(model_id, scale=scale, device=device, denoise_level=level)
    provider = engine.upscale_ncnn(
        source,
        target,
        denoise_level=level,
        model_id=model_id,
        scale=scale,
        device=device,
        control=control(),
    )
    args, kwargs = commands[0]

    assert kwargs["shell"] is False
    assert kwargs["stdout"] is subprocess.PIPE
    assert kwargs["stderr"] is subprocess.STDOUT
    assert args[args.index("-i") + 1] == str(source.absolute())
    assert args[args.index("-o") + 1] == str(target.absolute())
    assert args[args.index("-m") + 1] == model.model_directory
    assert Path(kwargs["cwd"]) == package_root
    assert args[args.index("-s") + 1] == str(scale)
    assert args[args.index("-n") + 1] == str(level)
    assert args[args.index("-f") + 1] == "png"
    assert args[args.index("-j") + 1] == "1:1:1"
    assert "-t" in args and args[args.index("-t") + 1] == "0"
    assert args[args.index("-g") + 1] == ("-1" if device == "cpu" else "0")
    assert "-x" not in args
    assert target.read_bytes() == b"output PNG"
    assert provider == ("NCNN CPU" if device == "cpu" else "NCNN Vulkan")


class DirectoryProcess:
    """按读取事件写出小图；终止不再产出，回收时输入/输出必须仍存在。"""

    def __init__(
        self,
        command,
        *,
        records,
        expected_level=-1,
        order=None,
        corrupt=None,
        returncode=0,
        on_complete=None,
        **kwargs,
    ):
        self.command = tuple(command)
        self.input = Path(command[command.index("-i") + 1])
        self.output = Path(command[command.index("-o") + 1])
        self.inputs = sorted(self.input.iterdir())
        self.exitcode = returncode
        self.returncode = None
        self.waited = False
        self.closed = False
        self.drained = False
        self.killed = False
        self.completed = []
        assert self.input.is_dir() and self.output.is_dir()
        assert kwargs["shell"] is False
        assert kwargs["stderr"] is subprocess.STDOUT
        assert command[command.index("-n") + 1] == str(expected_level)
        assert command[command.index("-t") + 1] == "0"
        assert command[command.index("-j") + 1] == "1:1:1"
        assert command[command.index("-f") + 1] == "png"
        assert "-v" in command and "-x" not in command
        records.append(self)
        scale = int(command[command.index("-s") + 1])

        def lines():
            for index in order if order is not None else range(len(self.inputs)):
                source = self.inputs[index]
                target = self.output / source.name
                with Image.open(source) as image:
                    assert image.mode == "RGB" and image.format == "PNG"
                    size = tuple(value * scale for value in image.size)
                    if index == corrupt:
                        size = (size[0] + 1, size[1])
                    image.resize(size, Image.Resampling.NEAREST).save(target)
                self.completed.append(index)
                if on_complete is not None:
                    on_complete(index)
                yield f"{source} -> {target} done\n"
            self.drained = True

        self.lines = lines()
        self.stdout = self

    def __iter__(self):
        return self

    def __next__(self):
        if self.killed:
            raise StopIteration
        try:
            return next(self.lines)
        except StopIteration:
            self.returncode = self.exitcode
            raise

    def close(self):
        self.closed = True
        self.lines.close()

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self):
        assert self.input.is_dir() and self.output.is_dir()
        assert self.drained or self.killed
        self.waited = True
        if self.returncode is None:
            self.returncode = self.exitcode
        return self.returncode


def directory_requests(tmp_path, count=3, model_id="realcugan"):
    requests = []
    for index in range(count):
        folder = tmp_path / str(index)
        folder.mkdir()
        source = folder / "same page.png"
        Image.new("RGB", (3, 5), (20 + index, 40, 60)).save(source)
        requests.append(PageRequest(source, folder / "result.png", model_id, 2))
    return tuple(requests)


@pytest.mark.parametrize("level", [0, True, 1.0, "1", 1, 2, 4])
def test_ncnn_rejects_invalid_denoise_before_launch(tmp_path, level):
    engine = UpscaleEngine(tmp_path)
    with pytest.raises(ValueError, match="denoise_level"):
        engine.upscale_ncnn(
            tmp_path / "input.png",
            tmp_path / "output.png",
            model_id="realcugan",
            scale=4,
            device="cpu",
            control=control(),
            denoise_level=level,
        )


@pytest.mark.parametrize("model_id", ["realcugan", "waifu2x"])
def test_ncnn_denoise_separates_directory_batches_and_reports_weights(
    tmp_path, model_id
):
    prepare_native(tmp_path, model_id)
    records = []
    levels = (1, 2, 3)
    requests = tuple(
        PageRequest(page.source, page.target_png, model_id, 2, denoise_level=level)
        for page, level in zip(
            directory_requests(tmp_path, count=3), levels, strict=True
        )
    )

    def popen(command, **kwargs):
        return DirectoryProcess(
            command, records=records, expected_level=levels[len(records)], **kwargs
        )

    engine = UpscaleEngine(tmp_path, platform_check=lambda _: True, popen=popen)
    assert len(group_page_requests(requests)) == 3
    results = tuple(engine.process_batch(requests, device="cpu", control=control()))
    assert [result.weight_id for result in results] == [
        f"up2x-denoise{level}x.bin"
        if model_id == "realcugan"
        else f"noise{level}_scale2.0x_model.bin"
        for level in levels
    ]


def test_grouped_interleaved_pages_use_actual_models_and_bounded_directory_chunks(
    tmp_path,
):
    prepare_native(tmp_path, "realcugan")
    prepare_native(tmp_path, "waifu2x")
    requests = directory_requests(tmp_path, count=12)
    requests = tuple(
        PageRequest(
            request.source,
            request.target_png,
            "realcugan" if index % 2 == 0 else "waifu2x",
            2,
        )
        for index, request in enumerate(requests)
    )
    for index, request in enumerate(requests):
        if index % 2 == 0:
            Image.new("RGB", (3, 5), (23, 23, 24)).save(request.source)
    original = [request.source.read_bytes() for request in requests]
    calls = []
    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        vulkan_device_index=lambda: 0,
        popen=lambda command, **kwargs: DirectoryProcess(
            command, records=calls, **kwargs
        ),
    )
    groups = group_page_requests(iter(requests))
    assert [[request.source for request in group] for group in groups] == [
        [request.source for request in requests[::2]],
        [request.source for request in requests[1::2]],
    ]
    results = [
        result
        for group in groups
        for result in engine.process_batch(group, device="auto", control=control())
    ]
    assert [len(call.inputs) for call in calls] == [6, 6]
    assert all(call.waited and call.closed for call in calls)
    assert [result.result_path for result in results] == [
        request.target_png for group in groups for request in group
    ]
    for index, request in enumerate(requests):
        with Image.open(request.target_png) as output:
            assert output.size == (6, 10)
            assert output.mode == ("L" if request.model_id == "realcugan" else "RGB")
            assert output.getpixel((0, 0)) == (
                23 if request.model_id == "realcugan" else (20 + index, 40, 60)
            )
    assert [request.source.read_bytes() for request in requests] == original


@pytest.mark.parametrize("action", ["cancel", "close"])
def test_ncnn_cancel_or_close_stops_current_batch_without_remaining_pages(
    tmp_path, action
):
    prepare_native(tmp_path)
    requests = directory_requests(tmp_path, count=33)
    calls = []
    original = [request.source.read_bytes() for request in requests]
    task_control = control()
    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        popen=lambda command, **kwargs: DirectoryProcess(
            command, records=calls, **kwargs
        ),
    )
    results = engine.process_batch(requests, device="cpu", control=task_control)
    assert next(results).result_path == requests[0].target_png
    assert calls[0].inputs[0].samefile(requests[0].source)
    if action == "cancel":
        task_control.cancel()
        with pytest.raises(TaskCancelled):
            tuple(results)
    results.close()
    assert len(calls) == 1
    assert len(calls[0].inputs) == 32
    assert (
        calls[0].input.parent == calls[0].output.parent == requests[0].target_png.parent
    )
    assert calls[0].killed and calls[0].waited and calls[0].closed
    assert not calls[0].drained and calls[0].completed == [0]
    assert requests[0].target_png.exists()
    assert not any(request.target_png.exists() for request in requests[1:])
    assert [request.source.read_bytes() for request in requests] == original
    assert all(request.source.stat().st_nlink == 1 for request in requests)
    assert not calls[0].input.exists() and not calls[0].output.exists()


def test_group_requests_reuses_info_and_separates_height_network_scale_and_gray(
    tmp_path,
    monkeypatch,
):
    from dataclasses import replace

    from koma.core.upscale.engine import PageInfo

    request = PageRequest(
        tmp_path / "not-read.png",
        tmp_path / "out.png",
        "mangajanai",
        2,
        info=PageInfo((3, 1200), grayscale=True),
    )
    high = replace(request, info=PageInfo((3, 2000), grayscale=True))
    four = replace(request, scale=4)
    color = replace(request, info=PageInfo((3, 1200), grayscale=False))
    illustration = replace(
        request, model_id="illustrationjanai-denoise", network="span_s"
    )
    other_network = replace(illustration, network="fdat_m")

    def unexpected(_path):
        raise AssertionError("已有 info 不应再次解码")

    monkeypatch.setattr("koma.core.upscale.engine.decode_page", unexpected)
    groups = group_page_requests(
        (request, high, four, color, illustration, other_network, request)
    )
    assert groups == (
        (request, request),
        (high,),
        (four,),
        (color,),
        (illustration,),
        (other_network,),
    )


@pytest.mark.parametrize("model_id", ["realcugan", "waifu2x"])
@pytest.mark.parametrize("long_path", [False, True])
def test_ncnn_directory_stream_orders_and_validates_before_yield(
    tmp_path, model_id, long_path
):
    prepare_native(tmp_path, model_id)
    source_root = tmp_path
    if long_path:
        source_root = tmp_path / ("漫画" * 30) / ("深层" * 30) / ("路径" * 30)
        source_root.mkdir(parents=True)
    requests = directory_requests(source_root, model_id=model_id)
    calls = []
    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        vulkan_device_index=lambda: 0,
        popen=lambda command, **kwargs: DirectoryProcess(
            command,
            records=calls,
            order=(1, 0, 2),
            **kwargs,
        ),
    )
    if engine.ncnn._directory_path(requests[0].target_png.parent) is None:
        pytest.skip("当前卷不支持长目录的短文件名")
    results = engine.process_batch(requests, device="auto", control=control())
    first = next(results)
    assert first.result_path == requests[0].target_png
    assert not calls[0].waited  # 第一页在进程自然退出前可用。
    assert not requests[1].target_png.exists()
    assert [result.result_path for result in results] == [
        request.target_png for request in requests[1:]
    ]
    assert calls[0].waited and calls[0].closed
    assert not calls[0].input.exists() and not calls[0].output.exists()


@pytest.mark.parametrize("cancel", [False, True])
def test_ncnn_long_directory_without_short_names_keeps_results_and_cancellation(
    tmp_path, monkeypatch, cancel
):
    prepare_native(tmp_path)
    requests = directory_requests(tmp_path)
    original = [request.source.read_bytes() for request in requests]
    calls = []
    processes = []

    def launch(command, **_kwargs):
        source = Path(command[command.index("-i") + 1])
        target = Path(command[command.index("-o") + 1])
        calls.append((source, target))
        with Image.open(source) as image:
            image.resize((6, 10)).save(target)
        process = FakeProcess()
        processes.append(process)
        return process

    engine = UpscaleEngine(tmp_path, platform_check=lambda _: True, popen=launch)
    monkeypatch.setattr(engine.ncnn, "_directory_path", lambda _: None)
    task_control = control()
    results = engine.process_batch(requests, device="cpu", control=task_control)
    first = next(results)
    assert first.result_path == requests[0].target_png
    if cancel:
        task_control.cancel()
        with pytest.raises(TaskCancelled):
            tuple(results)
    else:
        assert [result.result_path for result in results] == [
            request.target_png for request in requests[1:]
        ]
    results.close()
    assert len(calls) == (1 if cancel else 3)
    assert all(process.waited and process.stdout.closed for process in processes)
    for request in requests[: len(calls)]:
        with Image.open(request.target_png) as image:
            assert image.size == (6, 10)
    assert not any(request.target_png.exists() for request in requests[len(calls) :])
    assert [request.source.read_bytes() for request in requests] == original
    assert all(not path.exists() for call in calls for path in call)


@pytest.mark.parametrize("gray", [False, True])
def test_ncnn_directory_restores_alpha_gray_and_compatible_metadata(tmp_path, gray):
    prepare_native(tmp_path)
    source, target = tmp_path / "alpha.png", tmp_path / "result.png"
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image = Image.new("RGBA", (3, 5), (23, 23, 23, 128) if gray else (20, 40, 60, 128))
    image.save(source, icc_profile=profile, dpi=(144, 144))
    calls = []
    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        popen=lambda command, **kwargs: DirectoryProcess(
            command, records=calls, **kwargs
        ),
    )
    (result,) = engine.process_batch(
        (PageRequest(source, target, "realcugan", 2),),
        device="cpu",
        control=control(),
    )
    assert result.status is Status.SUCCEEDED
    with Image.open(target) as output:
        assert output.mode == ("LA" if gray else "RGBA")
        assert output.getpixel((0, 0)) == ((23, 128) if gray else (20, 40, 60, 128))
        assert output.info.get("icc_profile") == (None if gray else profile)
        assert output.info["dpi"] == pytest.approx((144, 144), abs=0.02)


@pytest.mark.parametrize("model_id", ["realcugan", "waifu2x"])
@pytest.mark.parametrize("device", ["auto", "manual"])
def test_ncnn_directory_retries_cpu_only_for_auto_gpu_rejection(
    tmp_path,
    physical_gpus,
    model_id,
    device,
):
    prepare_native(tmp_path, model_id)
    requests = directory_requests(tmp_path, model_id=model_id)
    calls = []

    def launch(command, **kwargs):
        if command[command.index("-g") + 1] == "-1":
            return DirectoryProcess(command, records=calls, **kwargs)
        calls.append(tuple(command))
        output = Path(command[command.index("-o") + 1])

        class Rejected(FakeProcess):
            def wait(self):
                assert output.is_dir()
                return super().wait()

        return Rejected(-1, "invalid gpu device\n")

    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        vulkan_device_index=lambda: 0,
        popen=launch,
    )
    selected = "auto" if device == "auto" else physical_gpus[0].id
    if device == "auto":
        results = tuple(
            engine.process_batch(requests, device=selected, control=control())
        )
        assert [result.result_path for result in results] == [
            request.target_png for request in requests
        ]
        assert all(result.status is Status.SUCCEEDED for result in results)
        gpu, cpu = calls
        assert gpu[gpu.index("-g") + 1] == "0"
        assert cpu.command[cpu.command.index("-g") + 1] == "-1"
        assert cpu.drained and cpu.closed and cpu.waited
    else:
        with pytest.raises(RuntimeError, match="退出码"):
            tuple(engine.process_batch(requests, device=selected, control=control()))
        assert len(calls) == 1
        assert not any(request.target_png.exists() for request in requests)


@pytest.mark.parametrize(
    "failure", ["cancel", "close", "bad_png", "source_changed", "exit"]
)
def test_ncnn_directory_failure_reaps_before_cleanup_without_unchecked_outputs(
    tmp_path,
    failure,
):
    prepare_native(tmp_path)
    requests = directory_requests(tmp_path)
    original = [request.source.read_bytes() for request in requests]
    task_control = control()
    calls = []

    def changed(index):
        if failure == "source_changed" and index == 1:
            requests[1].source.write_bytes(b"source replaced during inference")

    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        popen=lambda command, **kwargs: DirectoryProcess(
            command,
            records=calls,
            corrupt=1 if failure == "bad_png" else None,
            returncode=1 if failure == "exit" else 0,
            on_complete=changed,
            **kwargs,
        ),
    )
    results = engine.process_batch(requests, device="cpu", control=task_control)
    assert next(results).status is Status.SUCCEEDED
    try:
        if failure == "cancel":
            task_control.cancel()
            with pytest.raises(TaskCancelled):
                next(results)
        elif failure == "close":
            results.close()
        elif failure == "bad_png":
            with pytest.raises(ValueError, match="尺寸"):
                next(results)
        elif failure == "source_changed":
            with pytest.raises(RuntimeError, match="来源发生变化"):
                next(results)
        else:
            assert next(results).status is Status.SUCCEEDED
            assert next(results).status is Status.SUCCEEDED
            with pytest.raises(RuntimeError, match="NCNN 退出码 1"):
                next(results)
    finally:
        results.close()
    assert calls[0].waited and calls[0].closed
    assert calls[0].killed is (failure != "exit")
    assert calls[0].drained is (failure == "exit")
    assert requests[0].target_png.exists()
    assert requests[1].target_png.exists() is (failure == "exit")
    assert requests[2].target_png.exists() is (failure == "exit")
    if failure != "source_changed":
        assert [request.source.read_bytes() for request in requests] == original
    assert all(request.source.stat().st_nlink == 1 for request in requests)
    assert not calls[0].input.exists() and not calls[0].output.exists()


def test_ncnn_directory_existing_target_rejected_before_launch(tmp_path):
    prepare_native(tmp_path)
    requests = directory_requests(tmp_path)
    requests[1].target_png.write_bytes(b"existing user file")
    calls = []
    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        popen=lambda *args, **kwargs: calls.append(args),
    )
    with pytest.raises(FileExistsError):
        tuple(engine.process_batch(requests, device="cpu", control=control()))
    assert not calls
    assert requests[1].target_png.read_bytes() == b"existing user file"
    assert not requests[0].target_png.exists()


def test_janai_splits_requests_at_cli_batch_limit(tmp_path, physical_gpus):
    prepare_model(tmp_path, "mangajanai", 2)
    requests = directory_requests(tmp_path, count=33, model_id="mangajanai")
    cli = FakeCli()
    engine = UpscaleEngine(
        tmp_path, cli_backend=cli, platform_check=lambda _model: True
    )
    results = tuple(
        engine.process_batch(
            requests,
            device=physical_gpus[0].id,
            control=control(),
        )
    )
    assert [result.result_path for result in results] == [
        request.target_png for request in requests
    ]
    assert [len(batch) for batch in cli.inputs] == [32, 1]


@pytest.mark.parametrize(
    ("shape", "scale", "model_id"),
    [
        ((1, 1), 2, "mangajanai"),
        ((1, 17), 4, "illustrationjanai-denoise"),
        ((19, 1), 2, "mangajanai"),
        ((259, 263), 2, "mangajanai"),
        ((259, 263), 4, "illustrationjanai-denoise"),
    ],
)
def test_onnx_tiles_preserve_content_coordinates_and_edges(
    tmp_path, shape, scale, model_id
):
    class CoordinateSession(FakeSession):
        def run(self, _output_names, feeds):
            return [
                feeds["input"].repeat(self.scale, axis=2).repeat(self.scale, axis=3)
            ]

    prepare_model(tmp_path, model_id, scale)
    engine = make_engine(tmp_path, lambda *_args, **_kwargs: CoordinateSession(scale))
    page = np.random.default_rng(42).integers(0, 256, (*shape, 3), dtype=np.uint8)
    result = engine.upscale_rgb(
        page, model_id=model_id, scale=scale, device="cpu", control=control()
    )
    np.testing.assert_array_equal(
        result.image, page.repeat(scale, axis=0).repeat(scale, axis=1)
    )


@pytest.mark.parametrize(
    ("model_id", "scale", "network"),
    [
        ("mangajanai", 4, ""),
        ("illustrationjanai-denoise", 2, "span_s"),
        ("illustrationjanai-detail", 2, "fdat_m"),
        ("illustrationjanai-detail", 4, "fdat_xl"),
    ],
)
@pytest.mark.parametrize(("alpha", "orientation"), [(True, 1), (False, 6)])
def test_cli_keeps_selected_weight_canvas_color_alpha_and_metadata(
    tmp_path, monkeypatch, physical_gpus, model_id, scale, network, alpha, orientation
):
    model = catalog()[model_id]
    weight = model.weight(scale, 7, network)
    path = tmp_path / (model.package_id or model.id) / weight.path
    path.parent.mkdir(parents=True)
    path.write_bytes(b"user custom weights")
    source, target = tmp_path / "透明 彩色水印.png", tmp_path / "result.png"
    mode = "RGBA" if alpha else "RGB"
    image = Image.new(mode, (5, 7), (23, 23, 23, 128) if alpha else (23, 23, 23))
    image.putpixel((2, 3), (250, 10, 20, 128) if alpha else (250, 10, 20))
    exif = Image.Exif()
    exif[274] = orientation
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image.save(source, icc_profile=profile, dpi=(144, 144), exif=exif)
    with Image.open(source) as stored, ImageOps.exif_transpose(stored) as oriented:
        expected = np.asarray(oriented).repeat(scale, axis=0).repeat(scale, axis=1)
    original = source.read_bytes()
    backend = FakeCli()
    engine = UpscaleEngine(
        tmp_path, cli_backend=backend, platform_check=lambda _model: True
    )
    info = decode_page(source).info
    monkeypatch.setattr(
        "koma.core.upscale.engine._is_monochrome_page",
        lambda *_args: pytest.fail("snapshot gray classification should be reused"),
    )
    request = PageRequest(
        source,
        target,
        model_id,
        scale,
        network,
        info,
        source_stamp=stamp(source),
    )
    (result,) = engine.process_batch(
        (request,), device=physical_gpus[0].id, control=control()
    )
    assert result.status == Status.SUCCEEDED
    assert backend.weights == [path]
    with Image.open(target) as output:
        assert output.mode == mode
        np.testing.assert_array_equal(np.asarray(output), expected)
        assert output.info["icc_profile"] == profile
        assert output.info["dpi"] == pytest.approx((144, 144), abs=0.02)
    assert source.read_bytes() == original


def test_cli_device_enumeration_is_cached_until_engine_release(
    tmp_path, monkeypatch, physical_gpus
):
    executable = tmp_path / "mangajanai.exe"
    executable.write_bytes(b"test program")
    calls = []
    monkeypatch.setattr(
        "koma.core.upscale.cli.directml_cli_device_id", lambda _device: 123
    )
    backend = CliBackend(
        tmp_path,
        runtime=SimpleNamespace(verify=lambda: executable),
        run_subprocess=lambda *args, **kwargs: (
            calls.append((args, kwargs))
            or SimpleNamespace(
                returncode=0, stdout=json.dumps([{"id": 123}]), stderr=""
            )
        ),
    )
    engine = UpscaleEngine(tmp_path, cli_backend=backend)

    backend.prepare(physical_gpus[0])
    backend.prepare(physical_gpus[0])
    assert len(calls) == 1

    engine.release()
    backend.prepare(physical_gpus[0])
    assert len(calls) == 2


@pytest.mark.parametrize("suffix", [".png", ".jpg"])
def test_cli_reuses_owned_snapshot_without_decode_or_copy(
    tmp_path, monkeypatch, physical_gpus, suffix
):
    prepare_model(tmp_path, "mangajanai", 2)
    source = tmp_path / f"input{suffix}"
    Image.new("RGB", (4, 6), (20, 40, 60)).save(source)
    request = PageRequest(
        source,
        tmp_path / "result.png",
        "mangajanai",
        2,
        info=decode_page(source).info,
        source_stamp=stamp(source),
        owned_source=True,
    )
    backend = FakeCli()
    engine = UpscaleEngine(
        tmp_path, cli_backend=backend, platform_check=lambda _model: True
    )
    monkeypatch.setattr(
        "koma.core.upscale.engine.decode_page",
        lambda _source: pytest.fail("owned RGB snapshot should reuse PageInfo"),
    )

    (result,) = engine.process_batch(
        (request,), device=physical_gpus[0].id, control=control()
    )

    assert result.status == Status.SUCCEEDED
    assert backend.inputs == [(source,)]


@pytest.mark.parametrize("fallback", [False, True])
def test_cli_stages_same_named_pages_only_for_current_batch(
    tmp_path, monkeypatch, physical_gpus, fallback
):
    prepare_model(tmp_path, "mangajanai", 2)
    sources = tuple(tmp_path / name / "page.png" for name in ("left", "right", "loose"))
    requests = []
    for index, source in enumerate(sources):
        source.parent.mkdir()
        Image.new("RGB", (4, 6), (20 + index, 40, 60)).save(source)
        requests.append(
            PageRequest(
                source,
                tmp_path / f"result-{index}.png",
                "mangajanai",
                2,
                info=decode_page(source).info,
                source_stamp=stamp(source),
                owned_source=index < 2,
            )
        )

    class InspectCli(FakeCli):
        def run(self, inputs, weight, **kwargs):
            assert inputs[0] == sources[0]
            assert len({path.stem for path in inputs}) == len(inputs)
            for staging, source in zip(inputs[1:], sources[1:], strict=True):
                assert staging != source and staging.read_bytes() == source.read_bytes()
                assert staging.samefile(source) is not fallback
            yield from super().run(inputs, weight, **kwargs)

    if fallback:
        import errno

        def cross_volume(*args, **kwargs):
            raise OSError(errno.EXDEV, "cross-device link")

        monkeypatch.setattr("koma.core.upscale.engine.os.link", cross_volume)
    backend = InspectCli()
    engine = UpscaleEngine(
        tmp_path, cli_backend=backend, platform_check=lambda _model: True
    )
    monkeypatch.setattr(
        "koma.core.upscale.engine.decode_page",
        lambda _source: pytest.fail("owned RGB snapshots should reuse PageInfo"),
    )

    results = tuple(
        engine.process_batch(
            tuple(requests), device=physical_gpus[0].id, control=control()
        )
    )

    assert all(result.status == Status.SUCCEEDED for result in results)
    assert all(not path.exists() for path in backend.inputs[0][1:])
    for index, request in enumerate(requests):
        with Image.open(request.target_png) as output:
            assert output.getpixel((0, 0)) == (20 + index, 40, 60)
        assert request.source.stat().st_nlink == 1


@pytest.mark.parametrize(
    "failure", ["cancel", "close", "error", "wrong_canvas", "late_error", "exit"]
)
def test_cli_reaps_before_cleanup_and_never_publishes_unconsumed_pages(
    tmp_path, monkeypatch, physical_gpus, failure
):
    prepare_model(tmp_path, "mangajanai", 2)
    sources = [tmp_path / f"source{index}.png" for index in range(2)]
    for source in sources:
        Image.new("RGB", (3, 5), (20, 40, 60)).save(source)
    executable = tmp_path / "mangajanai.exe"
    executable.write_bytes(b"test program")
    processes = []
    original = [source.read_bytes() for source in sources]
    task_control = control()

    class Process(FakeProcess):
        def __init__(self, command, **_kwargs):
            output = Path(command[command.index("-o") + 1])
            inputs = [Path(value) for value in command[2 : command.index("-o")]]
            assert output.parent == tmp_path
            assert all(path.is_relative_to(tmp_path) for path in inputs)
            lines = []
            for index, source in enumerate(inputs):
                target = output / (source.stem + ".png")
                if failure == "error" and index == 1:
                    lines.append(f"ERROR {source}: GPU failed\n")
                else:
                    Image.new(
                        "RGB", (5 if failure == "wrong_canvas" else 6, 10), (20, 40, 60)
                    ).save(target)
                    lines.append(f"save image: {target}\n")
            if failure == "late_error":
                lines.append("ERROR GPU backend failed after encoding\n")
            super().__init__(1 if failure == "exit" else 0, "".join(lines))
            self.output = output
            self.inputs = inputs
            processes.append(self)

        def wait(self):
            assert self.output.is_dir()
            assert all(path.exists() for path in self.inputs)
            return super().wait()

    monkeypatch.setattr(
        "koma.core.upscale.cli.directml_cli_device_id", lambda _device: 123
    )
    backend = CliBackend(
        tmp_path,
        runtime=SimpleNamespace(verify=lambda: executable),
        run_subprocess=lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout=json.dumps([{"id": 123}]), stderr=""
        ),
        popen=Process,
    )
    engine = UpscaleEngine(
        tmp_path, cli_backend=backend, platform_check=lambda _model: True
    )
    requests = tuple(
        PageRequest(source, tmp_path / f"out{index}.png", "mangajanai", 2)
        for index, source in enumerate(sources)
    )
    results = engine.process_batch(
        requests, device=physical_gpus[0].id, control=task_control
    )
    try:
        if failure == "wrong_canvas":
            with pytest.raises(ValueError, match="尺寸"):
                next(results)
        else:
            assert next(results).status == Status.SUCCEEDED
            if failure == "cancel":
                task_control.cancel()
                with pytest.raises(TaskCancelled):
                    next(results)
            elif failure == "close":
                results.close()
            elif failure in {"late_error", "exit"}:
                assert next(results).status == Status.SUCCEEDED
                with pytest.raises(RuntimeError, match="MangaJaNaiCLI"):
                    next(results)
            else:
                assert next(results).status == Status.FAILED
    finally:
        results.close()
    (process,) = processes
    assert process.waited and process.stdout.closed
    assert process.killed is (failure in {"cancel", "close", "wrong_canvas"})
    assert requests[1].target_png.exists() is (failure in {"late_error", "exit"})
    assert requests[0].target_png.exists() is (failure != "wrong_canvas")
    assert [source.read_bytes() for source in sources] == original
    assert all(source.stat().st_nlink == 1 for source in sources)
    assert not process.output.exists()
    assert all(not path.exists() for path in process.inputs)


def test_waifu_cpu_crash_reports_exit_code_without_publishing(tmp_path):
    prepare_native(tmp_path, "waifu2x")
    (request,) = directory_requests(tmp_path, count=1, model_id="waifu2x")
    original = request.source.read_bytes()
    devices_used = []

    def runner(args, **kwargs):
        devices_used.append(args[args.index("-g") + 1])
        Path(args[args.index("-o") + 1]).write_bytes(b"partial PNG")
        return FakeProcess(3221225477)

    engine = make_engine(tmp_path, None, popen=runner)
    result = engine.process(
        request.source,
        request.target_png,
        model_id=request.model_id,
        scale=request.scale,
        device="cpu",
        control=control(),
    )
    assert devices_used == ["-1"]
    assert result.status is Status.FAILED and result.result_path is None
    assert "NCNN 退出码 3221225477" in result.error
    assert not request.target_png.exists()
    assert request.source.read_bytes() == original


def test_waifu_cpu_directory_crash_leaves_no_results(tmp_path):
    prepare_native(tmp_path, "waifu2x")
    requests = directory_requests(tmp_path, model_id="waifu2x")
    original = [request.source.read_bytes() for request in requests]
    calls = []
    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        popen=lambda command, **kwargs: DirectoryProcess(
            command, records=calls, order=(), returncode=3221225477, **kwargs
        ),
    )
    with pytest.raises(RuntimeError, match="NCNN 退出码 3221225477"):
        tuple(engine.process_batch(requests, device="cpu", control=control()))
    (process,) = calls
    assert process.command[process.command.index("-g") + 1] == "-1"
    assert process.drained and process.closed and process.waited
    assert not process.input.exists() and not process.output.exists()
    assert not any(request.target_png.exists() for request in requests)
    assert [request.source.read_bytes() for request in requests] == original


def test_manual_weight_edit_reloads_session_without_changing_model_or_scale(tmp_path):
    prepare_model(tmp_path, "mangajanai", 2)
    sessions = []

    def factory(path, _options, *, providers):
        value = 0.25 if Path(path).read_bytes() == b"first custom model" else 0.75
        session = FakeSession(2, value)
        sessions.append(session)
        return session

    model = catalog()["mangajanai"]
    weight = tmp_path / model.id / model.weight(2, 16).path
    weight.write_bytes(b"first custom model")
    engine = make_engine(tmp_path, factory)
    page = np.zeros((16, 16, 3), dtype=np.uint8)
    first = engine.upscale_rgb(
        page, model_id=model.id, scale=2, device="cpu", control=control()
    )
    weight.write_bytes(b"second user trained model")
    second = engine.upscale_rgb(
        page, model_id=model.id, scale=2, device="cpu", control=control()
    )
    assert np.all(first.image == 64)
    assert np.all(second.image == 191)
    assert len(sessions) == 2


def test_unavailable_registered_gpu_falls_back_to_cpu_self_test(tmp_path):
    prepare_model(tmp_path, "mangajanai", 2)
    sessions = []
    engine = make_engine(
        tmp_path,
        factory_for(sessions),
        providers=("DmlExecutionProvider", "CPUExecutionProvider"),
    )
    result = engine.upscale_rgb(
        np.zeros((16, 16, 3), dtype=np.uint8),
        model_id="mangajanai",
        scale=2,
        device="auto",
        control=control(),
    )
    assert result.provider == "CPUExecutionProvider"
    assert sessions[-1][2] == ["CPUExecutionProvider"]
    assert len(sessions[-1][0].calls) == 2


@pytest.mark.parametrize("model_id", ["realcugan", "waifu2x"])
def test_native_auto_without_gpu_uses_cpu(tmp_path, model_id):
    model = catalog()[model_id]
    folder = tmp_path / model.id
    (folder / model.model_directory).mkdir(parents=True)
    (folder / model.executable).write_bytes(b"native fixture")
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        Path(args[args.index("-o") + 1]).write_bytes(b"PNG fixture")
        return FakeProcess()

    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        popen=runner,
        vulkan_device_index=lambda: None,
    )
    provider = engine.upscale_ncnn(
        tmp_path / "in.png",
        tmp_path / "out.png",
        model_id=model_id,
        scale=2,
        device="auto",
        control=control(),
    )
    assert provider == "NCNN CPU"
    assert [args[args.index("-g") + 1] for args in calls] == ["-1"]


@pytest.mark.parametrize(
    ("returncode", "diagnostic", "message"),
    [
        (1, "Vulkan out of memory", "Vulkan out of memory"),
        (1, "x" * 8192 + "last diagnostic", "last diagnostic"),
        (0, "", "没有写出结果 PNG"),
    ],
)
def test_native_failure_is_not_retried_on_cpu(
    tmp_path, returncode, diagnostic, message
):
    model = catalog()["realcugan"]
    folder = tmp_path / model.id
    (folder / model.model_directory).mkdir(parents=True)
    (folder / model.executable).write_bytes(b"native fixture")
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        return FakeProcess(returncode, diagnostic)

    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        popen=runner,
        vulkan_device_index=lambda: 0,
    )
    with pytest.raises(RuntimeError, match=message) as raised:
        engine.upscale_ncnn(
            tmp_path / "in.png",
            tmp_path / "out.png",
            model_id=model.id,
            scale=2,
            device="auto",
            control=control(),
        )
    assert len(str(raised.value)) <= 1300
    assert not (tmp_path / "out.png").exists()
    assert len(calls) == 1
    assert calls[0][calls[0].index("-g") + 1] == "0"


def test_selected_network_uses_its_actual_weight_file(tmp_path):
    model = catalog()["illustrationjanai-denoise"]
    selected = model.weight(2, 32, "span_s")
    path = tmp_path / (model.package_id or model.id) / selected.path
    path.parent.mkdir(parents=True)
    path.write_bytes(b"custom SPAN weights")
    sessions = []
    engine = make_engine(tmp_path, factory_for(sessions))
    engine.prepare(model.id, scale=2, device="cpu", height=32, network="span_s")
    result = engine.upscale_rgb(
        np.zeros((32, 32, 3), dtype=np.uint8),
        model_id=model.id,
        scale=2,
        device="cpu",
        network="span_s",
        control=control(),
    )
    assert result.weight_id == selected.id
    assert result.image.shape == (64, 64, 3)
    assert len(sessions) == 1


def test_manual_float32_onnx_uses_actual_input_dtype_instead_of_official_precision(
    tmp_path,
):
    prepare_model(tmp_path, "mangajanai", 2)

    class Float32Session(FakeSession):
        def get_inputs(self):
            return [
                SimpleNamespace(
                    name="input", type="tensor(float)", shape=[1, 3, "height", "width"]
                )
            ]

        def run(self, names, feeds):
            assert feeds["input"].dtype == np.float32
            return super().run(names, feeds)

    engine = make_engine(tmp_path, lambda *_args, **_kwargs: Float32Session(2))
    result = engine.upscale_rgb(
        np.zeros((16, 16, 3), dtype=np.uint8),
        model_id="mangajanai",
        scale=2,
        device="cpu",
        control=control(),
    )
    assert np.all(result.image == 128)


@pytest.mark.parametrize("model_id", ["realcugan", "waifu2x"])
def test_native_auto_retries_cpu_on_gpu_rejection(tmp_path, model_id):
    model = catalog()[model_id]
    folder = tmp_path / model.id
    (folder / model.model_directory).mkdir(parents=True)
    (folder / model.executable).write_bytes(b"native fixture")
    calls = []

    def runner(args, **kwargs):
        calls.append(tuple(args))
        if args[args.index("-g") + 1] == "0":
            return FakeProcess(-1, "invalid gpu device\n")
        Path(args[args.index("-o") + 1]).write_bytes(b"PNG fixture")
        return FakeProcess()

    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        popen=runner,
        vulkan_device_index=lambda: 0,
    )
    provider = engine.upscale_ncnn(
        tmp_path / "in.png",
        tmp_path / "out.png",
        model_id=model_id,
        scale=2,
        device="auto",
        control=control(),
    )
    assert provider == "NCNN CPU"
    assert [args[args.index("-g") + 1] for args in calls] == ["0", "-1"]


@pytest.fixture
def physical_gpus(monkeypatch):
    current = [
        devices.Device("gpu:" + "1" * 32, "GPU A", dml_index=5, vulkan_index=1),
        devices.Device("gpu:" + "2" * 32, "GPU B", dml_index=2, vulkan_index=4),
    ]
    monkeypatch.setattr(devices, "gpu_devices", lambda: tuple(current))
    monkeypatch.setattr("koma.core.upscale.engine.gpu_devices", lambda: tuple(current))
    return current


def prepare_native(model_root, model_id="realcugan"):
    model = catalog()[model_id]
    folder = model_root / model.id
    (folder / model.model_directory).mkdir(parents=True)
    (folder / model.executable).write_bytes(b"native fixture")
    return model


@pytest.mark.parametrize("gpu_number", [0, 1])
def test_manual_gpu_maps_same_hardware_to_different_backend_indices(
    tmp_path, physical_gpus, gpu_number
):
    selected = physical_gpus[gpu_number]
    prepare_model(tmp_path, "mangajanai", 2)
    prepare_native(tmp_path)
    backend = FakeCli()
    commands = []

    def runner(args, **_kwargs):
        commands.append(tuple(args))
        Image.new("RGB", (16, 16)).save(args[args.index("-o") + 1])
        return FakeProcess()

    engine = UpscaleEngine(
        tmp_path,
        cli_backend=backend,
        platform_check=lambda _model: True,
        popen=runner,
        vulkan_device_index=lambda: None,
    )
    engine.prepare("mangajanai", scale=2, device=selected.id)
    source, target = tmp_path / "page.png", tmp_path / "result.png"
    Image.new("RGB", (8, 8), (20, 40, 60)).save(source)
    manga = engine.process(
        source,
        target,
        model_id="mangajanai",
        scale=2,
        device=selected.id,
        control=control(),
    )
    engine.prepare("realcugan", scale=2, device=selected.id)
    native = engine.upscale_ncnn(
        tmp_path / "in.png",
        tmp_path / "out.png",
        model_id="realcugan",
        scale=2,
        device=selected.id,
        control=control(),
    )
    assert manga.status == Status.SUCCEEDED
    with Image.open(target) as image:
        assert image.size == (16, 16)
    assert all(device.id == selected.id for device in backend.devices)
    assert commands[0][commands[0].index("-g") + 1] == str(selected.vulkan_index)
    assert native == "NCNN Vulkan"


def test_manual_gpu_reenumeration_does_not_reuse_session_on_old_adapter(
    tmp_path, physical_gpus
):
    prepare_model(tmp_path, "mangajanai", 2)
    selected = physical_gpus[0]
    backend = FakeCli()
    engine = UpscaleEngine(
        tmp_path, cli_backend=backend, platform_check=lambda _model: True
    )
    engine.prepare("mangajanai", scale=2, device=selected.id)
    physical_gpus[0] = devices.Device(selected.id, selected.name, dml_index=3)
    engine.prepare("mangajanai", scale=2, device=selected.id)
    assert [device.dml_index for device in backend.devices] == [5, 3]
    physical_gpus.pop(0)
    with pytest.raises(RuntimeError, match="所选 GPU 已不可用"):
        engine.prepare("mangajanai", scale=2, device=selected.id)
    assert [device.dml_index for device in backend.devices] == [5, 3]


@pytest.mark.parametrize("runtime", ["onnx", "ncnn"])
@pytest.mark.parametrize("state", ["missing", "wrong_backend", "provider_missing"])
def test_manual_gpu_unavailable_never_uses_another_device(
    tmp_path, physical_gpus, runtime, state
):
    selected = physical_gpus[0]
    model_id = "mangajanai" if runtime == "onnx" else "realcugan"
    prepare_model(tmp_path, "mangajanai", 2)
    prepare_native(tmp_path)
    if state == "missing":
        physical_gpus.pop(0)
    elif state == "wrong_backend":
        physical_gpus[0] = devices.Device(
            selected.id,
            selected.name,
            dml_index=None if runtime == "onnx" else 5,
            vulkan_index=1 if runtime == "onnx" else None,
        )
    elif runtime == "ncnn":
        physical_gpus[0] = devices.Device(selected.id, selected.name, dml_index=5)
    sessions, commands = [], []
    backend = FakeCli()
    if state == "provider_missing":

        def unavailable(_device):
            raise RuntimeError("所选 GPU 没有可用的 CLI DirectML 后端")

        backend.prepare = unavailable
    engine = UpscaleEngine(
        tmp_path,
        session_factory=lambda *args, **kwargs: sessions.append(args),
        available_providers=("CPUExecutionProvider",),
        platform_check=lambda _model: True,
        popen=lambda *args, **kwargs: commands.append(args),
        vulkan_device_index=lambda: 0,
        cli_backend=backend,
    )
    with pytest.raises(RuntimeError, match="所选 GPU"):
        engine.prepare(model_id, scale=2, device=selected.id)
    assert not sessions and not commands


def test_cli_failure_is_not_retried_on_cpu(tmp_path, physical_gpus):
    prepare_model(tmp_path, "mangajanai", 2)
    source, target = tmp_path / "page.png", tmp_path / "result.png"
    Image.new("RGB", (3, 5), (20, 40, 60)).save(source)
    backend = FakeCli()
    sessions = []

    def failed(*_args, **_kwargs):
        raise RuntimeError("CLI GPU failed")

    backend.run = failed
    engine = UpscaleEngine(
        tmp_path,
        cli_backend=backend,
        session_factory=lambda *_args, **_kwargs: sessions.append(True),
        platform_check=lambda _model: True,
    )
    result = engine.process(
        source,
        target,
        model_id="mangajanai",
        scale=2,
        device=physical_gpus[0].id,
        control=control(),
    )
    assert result.status == Status.FAILED and "CLI GPU failed" in result.error
    assert not sessions and not target.exists()


@pytest.mark.parametrize("error", ["invalid gpu device\n", "Vulkan out of memory"])
def test_manual_native_gpu_failure_is_not_retried_on_cpu(
    tmp_path, physical_gpus, error
):
    prepare_native(tmp_path)
    calls = []

    def runner(args, **_kwargs):
        calls.append(tuple(args))
        return FakeProcess(1, error)

    engine = make_engine(tmp_path, None, popen=runner)
    with pytest.raises(RuntimeError, match=error.strip()):
        engine.upscale_ncnn(
            tmp_path / "in.png",
            tmp_path / "out.png",
            model_id="realcugan",
            scale=2,
            device=physical_gpus[0].id,
            control=control(),
        )
    assert len(calls) == 1
    assert calls[0][calls[0].index("-g") + 1] == "1"


def test_auto_native_uses_actual_gpu_index_after_non_gpu_icd(tmp_path, monkeypatch):
    prepare_native(tmp_path)
    monkeypatch.setattr(
        "koma.core.upscale.engine.gpu_devices",
        lambda: (devices.Device("gpu:" + "1" * 32, "GPU", vulkan_index=3),),
    )
    commands = []

    def runner(args, **_kwargs):
        commands.append(tuple(args))
        Image.new("RGB", (2, 2)).save(args[args.index("-o") + 1])
        return FakeProcess()

    engine = make_engine(tmp_path, None, popen=runner)
    provider = engine.upscale_ncnn(
        tmp_path / "in.png",
        tmp_path / "out.png",
        model_id="realcugan",
        scale=2,
        device="auto",
        control=control(),
    )
    assert provider == "NCNN Vulkan"
    assert commands[0][commands[0].index("-g") + 1] == "3"


def test_explicit_cpu_is_honored_when_dml_provider_is_installed(tmp_path):
    prepare_model(tmp_path, "mangajanai", 2)
    sessions = []
    engine = make_engine(
        tmp_path,
        factory_for(sessions),
        providers=("DmlExecutionProvider", "CPUExecutionProvider"),
    )
    result = engine.upscale_rgb(
        np.zeros((8, 8, 3), dtype=np.uint8),
        model_id="mangajanai",
        scale=2,
        device="cpu",
        control=control(),
    )
    assert result.provider == "CPUExecutionProvider"
    assert sessions[0][2] == ["CPUExecutionProvider"]


def _engine(tmp_path, monkeypatch, *, wrong_size=False):
    engine = UpscaleEngine(tmp_path)

    def run(pixels, model, weight, *, scale, device, control):
        output = pixels.repeat(scale, axis=0).repeat(scale, axis=1)
        if wrong_size:
            output = output[:-1]
        return BackendOutput(output, model.id, model.revision, weight.id, "测试后端")

    monkeypatch.setattr(engine.onnx, "upscale", run)
    return engine


@pytest.mark.parametrize(
    ("mode", "scale"), [("RGBA", 4), ("LA", 2), ("P", 2), ("RGB", 2), ("L", 2)]
)
def test_transparent_pages_preserve_oriented_alpha_and_model_pixels(
    tmp_path, monkeypatch, mode, scale
):
    source, target = tmp_path / "透明 原页.png", tmp_path / "result.png"
    values = bytes([0, 64, 128, 254, 255, 255, 255])
    metadata = {}
    if mode == "P":
        image = Image.frombytes("P", (7, 5), bytes(range(7)) * 5)
        image.putpalette(
            [component for i in range(7) for component in (i * 20, i * 30, i * 40)]
            + [0] * (768 - 21)
        )
        metadata["transparency"] = values
    elif mode in {"RGBA", "LA"}:
        image = Image.new(
            mode, (7, 5), (20, 40, 60, 255) if mode == "RGBA" else (23, 255)
        )
        with Image.frombytes("L", image.size, values * 5) as alpha:
            image.putalpha(alpha)
    else:
        image = Image.new(mode, (7, 5), (20, 40, 60) if mode == "RGB" else 23)
        transparent = (1, 2, 3) if mode == "RGB" else 1
        image.putpixel((0, 0), transparent)
        metadata["transparency"] = transparent
    exif = image.getexif()
    exif[274] = 6
    image.save(source, exif=exif, **metadata)
    original = source.read_bytes()
    with (
        Image.open(source) as stored,
        ImageOps.exif_transpose(stored) as oriented,
        oriented.convert("RGBA") as rgba,
    ):
        expected_rgb = np.asarray(rgba.convert("RGB"))
        expected_alpha = rgba.getchannel("A")
    page = decode_page(source)
    assert not page.info.reason
    np.testing.assert_array_equal(page.alpha, np.asarray(expected_alpha))
    model_id = "mangajanai" if page.info.grayscale else "illustrationjanai-denoise"
    result = _engine(tmp_path, monkeypatch).process(
        source, target, model_id=model_id, scale=scale, device="cpu", control=control()
    )
    assert result.status == Status.SUCCEEDED, result.error
    with Image.open(target) as output:
        assert output.size == (5 * scale, 7 * scale)
        assert output.mode == ("LA" if mode in {"LA", "L"} else "RGBA")
        np.testing.assert_array_equal(
            np.asarray(output.convert("RGBA"))[:, :, 3],
            np.asarray(expected_alpha.resize(output.size, Image.Resampling.LANCZOS)),
        )
        np.testing.assert_array_equal(
            np.asarray(output.convert("RGB")),
            expected_rgb.repeat(scale, axis=0).repeat(scale, axis=1),
        )
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    ("patch_size", "channel_difference", "expected_bw"),
    [(1, 128, True), (1, 129, False), (16, 128, False)],
)
def test_bw_routing_tolerates_sparse_color_below_rms_limit(
    tmp_path, patch_size, channel_difference, expected_bw
):
    source = tmp_path / "零星彩点.png"
    image = Image.new("RGB", (64, 64), (128, 128, 128))
    image.paste((0, 0, channel_difference), (0, 0, patch_size, patch_size))
    image.save(source)
    page = decode_page(source)
    assert not page.info.reason
    assert page.info.grayscale is expected_bw


@pytest.mark.parametrize("visible", [None, (23, 23, 23), (20, 40, 60)])
def test_transparent_hidden_colors_do_not_choose_page_model(tmp_path, visible):
    source = tmp_path / "hidden.png"
    image = Image.new("RGBA", (16, 16), (255, 0, 0, 0))
    if visible is not None:
        image.putpixel((2, 3), (*visible, 128))
    image.save(source)
    page = decode_page(source)
    assert not page.info.reason
    assert page.info.grayscale is (visible is None or visible[0] == visible[1])


def test_ncnn_page_restores_transparency_after_rgb_inference(tmp_path, monkeypatch):
    scale = 2
    source, target = tmp_path / "alpha.png", tmp_path / "result.png"
    Image.new("RGBA", (5, 7), (20, 40, 60, 128)).save(source)
    engine = UpscaleEngine(tmp_path)

    def native(source_png, target_png, model, **kwargs):
        with Image.open(source_png) as image:
            assert image.mode == "RGB"
            image.resize((5 * scale, 7 * scale), Image.Resampling.NEAREST).save(
                target_png
            )
        return "测试 NCNN"

    monkeypatch.setattr(engine.ncnn, "process", native)
    result = engine.process(
        source,
        target,
        model_id="realcugan",
        scale=scale,
        device="cpu",
        control=control(),
    )
    assert result.status == Status.SUCCEEDED, result.error
    with Image.open(target) as output:
        assert output.mode == "RGBA" and output.size == (5 * scale, 7 * scale)
        assert output.getpixel((0, 0)) == (20, 40, 60, 128)


def test_page_cannot_overwrite_and_rejects_bad_backend_canvas(tmp_path, monkeypatch):
    source, target = tmp_path / "page.png", tmp_path / "result.png"
    Image.new("RGBA", (7, 9), (255, 0, 0, 128)).save(source)
    target.write_bytes(b"existing-user-file")
    engine = _engine(tmp_path, monkeypatch)
    result = engine.process(
        source,
        target,
        model_id="illustrationjanai-denoise",
        scale=4,
        device="cpu",
        control=control(),
    )
    assert result.status == Status.FAILED
    assert target.read_bytes() == b"existing-user-file"
    engine = _engine(tmp_path, monkeypatch, wrong_size=True)
    result = engine.process(
        source,
        tmp_path / "wrong.png",
        model_id="illustrationjanai-denoise",
        scale=2,
        device="cpu",
        control=control(),
    )
    assert result.status == Status.FAILED
    assert "画布" in result.error
    assert not (tmp_path / "wrong.png").exists()


def test_cancelling_after_alpha_resize_never_writes_png(tmp_path, monkeypatch):
    source, target = tmp_path / "alpha.png", tmp_path / "result.png"
    Image.new("RGBA", (3, 5), (23, 23, 23, 128)).save(source)
    original = source.read_bytes()
    task_control = control()
    putalpha = Image.Image.putalpha

    def attach_alpha(image, alpha):
        putalpha(image, alpha)
        task_control.cancel()

    monkeypatch.setattr(Image.Image, "putalpha", attach_alpha)
    with pytest.raises(TaskCancelled):
        _engine(tmp_path, monkeypatch).process(
            source,
            target,
            model_id="mangajanai",
            scale=2,
            device="cpu",
            control=task_control,
        )
    assert not target.exists()
    assert source.read_bytes() == original


def test_native_cancellation_during_launch_reaps_before_removing_page_scratch(tmp_path):
    model = catalog()["realcugan"]
    folder = tmp_path / model.id
    (folder / model.model_directory).mkdir(parents=True)
    (folder / model.executable).write_bytes(b"native fixture")
    source = tmp_path / "source.png"
    target = tmp_path / "result.png"
    Image.new("RGB", (7, 11), (20, 40, 60)).save(source)
    task_control = control()
    calls = []

    class Process(FakeProcess):
        def poll(self):
            return self.returncode

        def wait(self):
            assert normalized.is_file() and partial.is_file()
            return super().wait()

    normalized = partial = None
    original = source.read_bytes()

    def runner(args, **kwargs):
        nonlocal normalized, partial
        normalized = Path(args[args.index("-i") + 1])
        partial = Path(args[args.index("-o") + 1])
        partial.write_bytes(b"unfinished PNG")
        process = Process()
        calls.append(process)
        task_control.cancel()
        return process

    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        popen=runner,
        vulkan_device_index=lambda: 0,
    )
    with pytest.raises(TaskCancelled):
        engine.process(
            source,
            target,
            model_id=model.id,
            scale=2,
            device="auto",
            control=task_control,
        )
    (process,) = calls
    assert process.killed and process.waited and process.stdout.closed
    assert not normalized.exists() and not partial.exists()
    assert not target.exists()
    assert source.read_bytes() == original


@pytest.mark.parametrize("during_launch", [False, True])
def test_running_cli_cancel_terminates_silent_child_even_before_registration(
    tmp_path, during_launch
):
    task_control = control()
    launch_ready = threading.Event()
    release_launch = threading.Event()
    read_ready = threading.Event()
    processes, errors = [], []

    def popen(command, **kwargs):
        process = subprocess.Popen(command, **kwargs)
        processes.append(process)
        launch_ready.set()
        # Popen 已创建进程，但尚未返回给 running_cli，取消钩子还未注册。
        if during_launch and not release_launch.wait(3):
            raise TimeoutError("未收到返回 Popen 的握手")
        return process

    def consume():
        try:
            with running_cli(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                cwd=tmp_path,
                control=task_control,
                popen=popen,
            ) as process:
                read_ready.set()
                assert process.stdout is not None
                assert process.stdout.read() == ""
                task_control.checkpoint()
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=consume, daemon=True)
    cancelling = threading.Thread(target=task_control.cancel, daemon=True)
    worker.start()
    try:
        assert launch_ready.wait(3)
        if not during_launch:
            assert read_ready.wait(3)
        assert processes[0].poll() is None
        cancelling.start()
        cancelling.join(3)
        assert not cancelling.is_alive()  # 取消调用方不等待推理进程退出。
        release_launch.set()
        worker.join(3)
        assert not worker.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], TaskCancelled)
        assert read_ready.is_set() is (not during_launch)
        assert processes[0].poll() is not None
        assert processes[0].stdout.closed
    finally:
        release_launch.set()
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=3)
        worker.join(3)
        if cancelling.ident is not None:
            cancelling.join(3)
        assert not worker.is_alive() and not cancelling.is_alive()


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("late_error", [False, True])
def test_single_cli_page_checks_exit_and_cannot_overwrite(
    tmp_path, physical_gpus, existing, late_error
):
    prepare_model(tmp_path, "mangajanai", 2)
    source, target = tmp_path / "source.png", tmp_path / "result.png"
    Image.new("RGB", (3, 5), (20, 40, 60)).save(source)
    if existing:
        target.write_bytes(b"existing user file")
    backend = FakeCli()
    run = backend.run

    def finish(*args, **kwargs):
        yield from run(*args, **kwargs)
        if late_error:
            raise RuntimeError("CLI late failure")

    backend.run = finish
    engine = UpscaleEngine(
        tmp_path, cli_backend=backend, platform_check=lambda _model: True
    )
    result = engine.process(
        source,
        target,
        model_id="mangajanai",
        scale=2,
        device=physical_gpus[0].id,
        control=control(),
    )
    assert result.status == (
        Status.FAILED if existing or late_error else Status.SUCCEEDED
    )
    if existing:
        assert target.read_bytes() == b"existing user file"
    elif late_error:
        assert not target.exists()
    else:
        with Image.open(target) as image:
            assert image.size == (6, 10)


@pytest.mark.parametrize(
    "backend", ["cli-rgb", "cli-gray", "cpu", "realcugan", "waifu2x"]
)
@pytest.mark.parametrize("alpha", [False, True])
@pytest.mark.parametrize("neutral", [False, True])
def test_bw_pages_save_gray_without_backend_tint_or_rgb_profile(
    tmp_path, monkeypatch, physical_gpus, backend, alpha, neutral
):
    source, target = tmp_path / "source.png", tmp_path / "result.png"
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    color = (23, 23, 23) if neutral else (23, 23, 24)
    image = Image.new(
        "RGBA" if alpha else "RGB", (3, 5), (*color, 128) if alpha else color
    )
    image.save(source, icc_profile=profile, dpi=(144, 144))
    original = source.read_bytes()
    page = decode_page(source)
    assert page.info.grayscale
    cli = FakeCli()
    engine = UpscaleEngine(
        tmp_path, cli_backend=cli, platform_check=lambda _model: True
    )
    model_id, device = "mangajanai", "cpu"
    if backend.startswith("cli-"):
        prepare_model(tmp_path, model_id, 2)
        run = cli.run

        def output_pages(*args, **kwargs):
            for result in run(*args, **kwargs):
                with Image.open(result.path) as output:
                    size = output.size
                mode = "L" if backend == "cli-gray" and neutral else "RGB"
                with Image.new(
                    mode, size, 24 if mode == "L" else (23, 24, 25)
                ) as output:
                    output.save(result.path)
                yield result

        cli.run = output_pages
        device = physical_gpus[0].id
    elif backend == "cpu":

        def upscale(pixels, model, weight, *, scale, **kwargs):
            output = np.full(
                (pixels.shape[0] * scale, pixels.shape[1] * scale, 3),
                (23, 24, 25),
                dtype=np.uint8,
            )
            return BackendOutput(
                output, model.id, model.revision, weight.id, "测试 CPU"
            )

        monkeypatch.setattr(engine.onnx, "upscale", upscale)
    else:
        model_id = backend

        def native(source_png, target_png, model, **kwargs):
            with Image.new("RGB", (6, 10), (23, 24, 25)) as output:
                output.save(target_png)

        monkeypatch.setattr(engine.ncnn, "process", native)
    result = engine.process(
        source,
        target,
        model_id=model_id,
        scale=2,
        device=device,
        control=control(),
    )
    assert result.status == Status.SUCCEEDED, result.error
    with Image.open(target) as output:
        assert output.size == (6, 10)
        assert output.mode == ("LA" if alpha else "L")
        assert output.getpixel((0, 0)) == ((24, 128) if alpha else 24)
        assert "icc_profile" not in output.info
        assert output.info["dpi"] == pytest.approx((144, 144), abs=0.02)
    assert source.read_bytes() == original
