"""无模型/无 Qt 的后端张量、路由、取消与参数测试。"""

import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageCms, ImageOps

from koma.core.results import Status
from koma.core.task import TaskCancelled, TaskControl
from koma.core.upscale import devices
from koma.core.upscale.catalog import catalog
from koma.core.upscale.cli import CliBackend, CliResult
from koma.core.upscale.engine import (
    BackendOutput,
    PageRequest,
    UpscaleEngine,
    decode_page,
)


@pytest.fixture(autouse=True)
def no_real_gpu(monkeypatch):
    monkeypatch.setattr("koma.core.upscale.engine.gpu_devices", lambda: ())
    monkeypatch.setattr(devices, "gpu_devices", lambda: ())


class FakeCli:
    def __init__(self):
        self.devices = []
        self.weights = []

    def prepare(self, device):
        self.devices.append(device)

    def run(self, inputs, weight, *, device, control):
        self.weights.append(weight)
        self.devices.append(device)
        scale = 4 if weight.name.startswith("4x") else 2
        for index, source in enumerate(inputs):
            control.checkpoint()
            target = source.with_name(source.stem + "-result.png")
            with Image.open(source) as image:
                image.resize(
                    tuple(value * scale for value in image.size),
                    Image.Resampling.NEAREST,
                ).save(target)
            yield CliResult(index, target, 1)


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


def make_engine(model_root, factory, providers=("CPUExecutionProvider",), runner=None):
    return UpscaleEngine(
        model_root,
        session_factory=factory,
        available_providers=providers,
        platform_check=lambda _model: True,
        run_subprocess=runner if runner is not None else subprocess.run,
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
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    engine = make_engine(tmp_path, lambda *_args, **_kwargs: None, runner=runner)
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
    ("model_id", "scale", "device", "nested_package"),
    [
        ("realcugan", 2, "auto", False),
        ("realcugan", 4, "cpu", True),
        ("waifu2x", 4, "auto", True),
    ],
)
def test_ncnn_uses_fixed_single_page_arguments_and_no_tta(
    tmp_path, model_id, scale, device, nested_package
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
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    engine = UpscaleEngine(
        model_root,
        session_factory=lambda *_args, **_kwargs: None,
        available_providers=("CPUExecutionProvider",),
        platform_check=lambda _model: True,
        run_subprocess=runner,
        vulkan_device_index=lambda: 0,
    )
    engine.prepare(model_id, scale=scale, device=device)
    provider = engine.upscale_ncnn(
        source,
        target,
        model_id=model_id,
        scale=scale,
        device=device,
        control=control(),
    )
    args, kwargs = commands[0]

    assert kwargs["shell"] is False
    assert kwargs["check"] is False
    assert args[args.index("-i") + 1] == str(source.absolute())
    assert args[args.index("-o") + 1] == str(target.absolute())
    assert args[args.index("-m") + 1] == model.model_directory
    assert Path(kwargs["cwd"]) == package_root
    assert args[args.index("-s") + 1] == str(scale)
    assert args[args.index("-n") + 1] == "-1"
    assert args[args.index("-f") + 1] == "png"
    assert args[args.index("-j") + 1] == "1:1:1"
    assert "-t" in args and args[args.index("-t") + 1] == "0"
    assert args[args.index("-g") + 1] == ("-1" if device == "cpu" else "0")
    assert "-x" not in args
    assert target.read_bytes() == b"output PNG"
    assert provider == ("NCNN CPU" if device == "cpu" else "NCNN Vulkan")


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
    tmp_path, physical_gpus, model_id, scale, network, alpha, orientation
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
    request = PageRequest(
        source, target, model_id, scale, network, decode_page(source).info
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


@pytest.mark.parametrize(
    "failure", ["cancel", "error", "wrong_canvas", "late_error", "exit"]
)
def test_cli_waits_for_batch_and_never_publishes_unconsumed_pages(
    tmp_path, monkeypatch, physical_gpus, failure
):
    prepare_model(tmp_path, "mangajanai", 2)
    sources = [tmp_path / f"source{index}.png" for index in range(2)]
    for source in sources:
        Image.new("RGB", (3, 5), (20, 40, 60)).save(source)
    executable = tmp_path / "mangajanai.exe"
    executable.write_bytes(b"test program")
    waited = []
    task_control = control()

    class Process:
        def __init__(self, command, **_kwargs):
            output = Path(command[command.index("-o") + 1])
            inputs = [Path(value) for value in command[2 : command.index("-o")]]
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
            self.stdout = io.StringIO("".join(lines))
            self.output = output

        def wait(self):
            assert self.output.is_dir()
            waited.append(True)
            return 1 if failure == "exit" else 0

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
            elif failure in {"late_error", "exit"}:
                assert next(results).status == Status.SUCCEEDED
                with pytest.raises(RuntimeError, match="MangaJaNaiCLI"):
                    next(results)
            else:
                assert next(results).status == Status.FAILED
    finally:
        results.close()
    assert waited
    assert requests[1].target_png.exists() is (failure in {"late_error", "exit"})
    assert requests[0].target_png.exists() is (failure != "wrong_canvas")
    assert all(source.exists() for source in sources)


def test_waifu_cpu_is_rejected_before_launching_broken_official_component(tmp_path):
    called = []
    engine = make_engine(
        tmp_path, None, runner=lambda *_args, **_kwargs: called.append(True)
    )
    with pytest.raises(RuntimeError, match="仅支持 Vulkan GPU"):
        engine.upscale_ncnn(
            tmp_path / "in.png",
            tmp_path / "out.png",
            model_id="waifu2x",
            scale=2,
            device="cpu",
            control=control(),
        )
    assert not called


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
def test_native_auto_without_gpu_never_launches_unsafe_waifu_cpu(tmp_path, model_id):
    model = catalog()[model_id]
    folder = tmp_path / model.id
    (folder / model.model_directory).mkdir(parents=True)
    (folder / model.executable).write_bytes(b"native fixture")
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        Path(args[args.index("-o") + 1]).write_bytes(b"PNG fixture")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        run_subprocess=runner,
        vulkan_device_index=lambda: None,
    )
    if model_id == "waifu2x":
        with pytest.raises(RuntimeError, match="仅支持 Vulkan GPU"):
            engine.upscale_ncnn(
                tmp_path / "in.png",
                tmp_path / "out.png",
                model_id=model_id,
                scale=2,
                device="auto",
                control=control(),
            )
        assert not calls
    else:
        provider = engine.upscale_ncnn(
            tmp_path / "in.png",
            tmp_path / "out.png",
            model_id=model_id,
            scale=2,
            device="auto",
            control=control(),
        )
        assert provider == "NCNN CPU"
        assert calls[0][calls[0].index("-g") + 1] == "-1"


def test_native_gpu_failure_is_not_retried_on_cpu(tmp_path):
    model = catalog()["realcugan"]
    folder = tmp_path / model.id
    (folder / model.model_directory).mkdir(parents=True)
    (folder / model.executable).write_bytes(b"native fixture")
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=1, stdout="", stderr="Vulkan out of memory")

    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        run_subprocess=runner,
        vulkan_device_index=lambda: 0,
    )
    with pytest.raises(RuntimeError, match="Vulkan out of memory"):
        engine.upscale_ncnn(
            tmp_path / "in.png",
            tmp_path / "out.png",
            model_id=model.id,
            scale=2,
            device="auto",
            control=control(),
        )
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
def test_native_gpu_rejection_only_retries_cpu_for_safe_component(tmp_path, model_id):
    model = catalog()[model_id]
    folder = tmp_path / model.id
    (folder / model.model_directory).mkdir(parents=True)
    (folder / model.executable).write_bytes(b"native fixture")
    calls = []

    def runner(args, **kwargs):
        calls.append(tuple(args))
        if args[args.index("-g") + 1] == "0":
            return SimpleNamespace(
                returncode=-1, stdout="", stderr="invalid gpu device\n"
            )
        Path(args[args.index("-o") + 1]).write_bytes(b"PNG fixture")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        run_subprocess=runner,
        vulkan_device_index=lambda: 0,
    )
    if model_id == "waifu2x":
        with pytest.raises(RuntimeError, match="没有可用的兼容 Vulkan GPU"):
            engine.upscale_ncnn(
                tmp_path / "in.png",
                tmp_path / "out.png",
                model_id=model_id,
                scale=2,
                device="auto",
                control=control(),
            )
        assert len(calls) == 1
    else:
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
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    engine = UpscaleEngine(
        tmp_path,
        cli_backend=backend,
        platform_check=lambda _model: True,
        run_subprocess=runner,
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
        run_subprocess=lambda *args, **kwargs: commands.append(args),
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
        return SimpleNamespace(returncode=1, stdout="", stderr=error)

    engine = make_engine(tmp_path, None, runner=runner)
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
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    engine = make_engine(tmp_path, None, runner=runner)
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


def test_native_cancellation_waits_for_page_and_never_publishes_final_png(tmp_path):
    model = catalog()["realcugan"]
    folder = tmp_path / model.id
    (folder / model.model_directory).mkdir(parents=True)
    (folder / model.executable).write_bytes(b"native fixture")
    source = tmp_path / "source.png"
    target = tmp_path / "result.png"
    Image.new("RGB", (7, 11), (20, 40, 60)).save(source)
    task_control = control()
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        Image.new("RGB", (14, 22), (20, 40, 60)).save(args[args.index("-o") + 1])
        task_control.cancel()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    engine = UpscaleEngine(
        tmp_path,
        platform_check=lambda _model: True,
        run_subprocess=runner,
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
    assert len(calls) == 1
    assert not target.exists()
    with Image.open(source) as original:
        assert original.size == (7, 11)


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
def test_black_white_pages_save_gray_without_backend_tint_or_rgb_profile(
    tmp_path, monkeypatch, physical_gpus, backend, alpha
):
    source, target = tmp_path / "source.png", tmp_path / "result.png"
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image = Image.new(
        "RGBA" if alpha else "RGB", (3, 5), (23, 23, 24, 128) if alpha else (23, 23, 24)
    )
    image.save(source, icc_profile=profile, dpi=(144, 144))
    original = source.read_bytes()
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
                mode = "L" if backend == "cli-gray" else "RGB"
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
        assert output.mode == ("LA" if alpha else "L")
        assert output.size == (6, 10)
        assert output.getpixel((0, 0)) == ((24, 128) if alpha else 24)
        assert "icc_profile" not in output.info
        assert output.info["dpi"] == pytest.approx((144, 144), abs=0.02)
    assert source.read_bytes() == original
