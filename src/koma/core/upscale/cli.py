"""固定官方 MangaJaNaiCLI 的有界批处理；不下载、不强杀、不接管漫画文件。"""

import contextlib
import json
import os
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from struct import pack, unpack
from zlib import compress, crc32

from koma.core.task import TaskControl
from koma.core.upscale.devices import Device, directml_cli_device_id
from koma.core.upscale.models import _ensure_plain_path
from koma.core.upscale.png import compatible_icc_profile
from koma.utils import logger


@dataclass(frozen=True)
class CliResult:
    index: int
    path: Path | None
    duration_ms: int
    error: str = ""


def native_path(path: Path) -> str:
    value = str(Path(path).absolute())
    if os.name == "nt" and len(value) >= 240 and not value.startswith("\\\\?\\"):
        return (
            "\\\\?\\UNC\\" + value[2:]
            if value.startswith("\\\\")
            else "\\\\?\\" + value
        )
    return value


class CliBackend:
    """每批最多四页；流式读取完成事件，退出消费后也等待本批自然结束。"""

    def __init__(
        self,
        config_dir: Path,
        *,
        runtime=None,
        run_subprocess: Callable = subprocess.run,
        popen: Callable = subprocess.Popen,
    ) -> None:
        if runtime is None:
            from koma.core.upscale.runtime import CliRuntime

            runtime = CliRuntime(config_dir)
        self.runtime = runtime
        self.run_subprocess = run_subprocess
        self.popen = popen
        self._device_lock = threading.Lock()
        self._device_cache: dict[tuple[Path, tuple[int, ...]], frozenset[int]] = {}

    def prepare(self, device: Device) -> tuple[Path, int]:
        executable = self.runtime.verify()
        identifier = directml_cli_device_id(device)
        info = executable.stat()
        key = (
            executable,
            (
                info.st_dev,
                info.st_ino,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            ),
        )
        with self._device_lock:
            devices = self._device_cache.get(key)
            if devices is None:
                result = self.run_subprocess(
                    [
                        native_path(executable),
                        "--list-devices",
                        "--backend",
                        "directml",
                        "--aji-dir",
                        native_path(executable.parent),
                    ],
                    shell=False,
                    cwd=executable.parent,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if result.returncode:
                    raise RuntimeError(
                        "MangaJaNaiCLI 无法枚举 DirectML 显卡："
                        f"{result.stderr or result.stdout}"
                    )
                devices = frozenset(
                    int(item["id"]) for item in json.loads(result.stdout)
                )
                if identifier not in devices:
                    raise RuntimeError(
                        f"所选 GPU {device.name} 没有可用的 MangaJaNaiCLI DirectML 后端；未回退 CPU"
                    )
                self._device_cache[key] = devices
            elif identifier not in devices:
                raise RuntimeError(
                    f"所选 GPU {device.name} 没有可用的 MangaJaNaiCLI DirectML 后端；未回退 CPU"
                )
        return executable, identifier

    def release(self) -> None:
        """任务终态时清除设备枚举缓存。"""
        with self._device_lock:
            self._device_cache.clear()

    def run(
        self,
        inputs: tuple[Path, ...],
        weight: Path,
        *,
        device: Device,
        control: TaskControl,
    ) -> Iterator[CliResult]:
        if not inputs or len(inputs) > 4:
            raise ValueError("CLI 推理批次必须包含 1 到 4 页")
        executable, identifier = self.prepare(device)
        _ensure_plain_path(weight)
        control.checkpoint()
        with tempfile.TemporaryDirectory(prefix="koma-cli-output-") as directory:
            root = Path(directory)
            command = [
                native_path(executable),
                "--no-config",
                *map(native_path, inputs),
                "-o",
                native_path(root),
                "--model",
                native_path(weight),
                "--aji-dir",
                native_path(executable.parent),
                "--backend",
                "directml",
                "--device",
                str(identifier),
                "--native",
                "--format",
                "png",
                "--no-auto-levels",
                "--gray-threshold",
                "0",
                "--tile",
                "auto",
                "--overlap",
                "128",
                "--streams",
                "1",
                "--workers",
                "2",
                "--cache-dir",
                native_path(root / "engines"),
                "--progress",
                "lines",
                "--verbose",
            ]
            started = last_completed = time.monotonic()
            process = self.popen(
                command,
                shell=False,
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            pending: dict[int, CliResult] = {}
            cursor = 0
            errors: deque[str] = deque(maxlen=20)
            tail: deque[str] = deque(maxlen=20)
            expected = {
                os.path.normcase(str(root / f"{path.stem}.png")): index
                for index, path in enumerate(inputs)
            }
            assert process.stdout is not None
            stream = process.stdout
            try:
                for raw in stream:
                    line = raw.rstrip()
                    tail.append(line)
                    logger.debug("MangaJaNaiCLI：%s", line)
                    control.checkpoint()
                    if line.startswith("ERROR "):
                        errors.append(line[6:])
                        for index, source in enumerate(inputs):
                            if native_path(source) in line or str(source) in line:
                                pending[index] = CliResult(index, None, 0, line[6:])
                    elif line.startswith("save image: "):
                        path = Path(line.removeprefix("save image: "))
                        key = os.path.normcase(str(path))
                        if key not in expected:
                            raise RuntimeError(
                                f"MangaJaNaiCLI 写出了未请求的文件：{path}"
                            )
                        index = expected[key]
                        now = time.monotonic()
                        pending[index] = CliResult(
                            index, path, round((now - last_completed) * 1000)
                        )
                        last_completed = now
                    while cursor in pending:
                        result = pending.pop(cursor)
                        yield result
                        cursor += 1
                returncode = process.wait()
                control.checkpoint()
                for index in range(cursor, len(inputs)):
                    detail = "；".join(errors) or "MangaJaNaiCLI 没有写出请求的 PNG"
                    yield pending.pop(
                        index,
                        CliResult(
                            index,
                            None,
                            round((time.monotonic() - started) * 1000),
                            detail,
                        ),
                    )
                if returncode:
                    raise RuntimeError(
                        f"MangaJaNaiCLI 退出码 {returncode}：" + "；".join(tail)
                    )
                if errors:
                    raise RuntimeError("MangaJaNaiCLI 处理失败：" + "；".join(errors))
            finally:
                # 发布失败、取消及提前关闭生成器都必须先排空管道、等本批结束。
                # 不 terminate/kill，也不能先删掉子进程仍在读写的临时目录。
                try:
                    for raw in stream:
                        logger.debug("MangaJaNaiCLI：%s", raw.rstrip())
                finally:
                    stream.close()
                    process.wait()


def copy_png_metadata(
    source: Path,
    target: Path,
    *,
    icc_profile: bytes | None,
    dpi: tuple | None,
    control: TaskControl,
) -> None:
    """复制已校验 PNG 压缩数据，只替换 ICC/DPI，不重新编码整页。"""
    created = False

    def chunk(output, kind, data):
        output.write(
            pack(">I", len(data)) + kind + data + pack(">I", crc32(data, crc32(kind)))
        )

    try:
        with source.open("rb") as incoming, target.open("xb") as outgoing:
            created = True
            header = incoming.read(33)
            outgoing.write(header)
            icc_profile = compatible_icc_profile(
                icc_profile, "L" if header[25] in {0, 4} else "RGB"
            )
            if icc_profile:
                chunk(outgoing, b"iCCP", b"ICC Profile\0\0" + compress(icc_profile))
            if dpi:
                chunk(
                    outgoing,
                    b"pHYs",
                    pack(">IIB", round(dpi[0] / 0.0254), round(dpi[1] / 0.0254), 1),
                )
            while block := incoming.read(8):
                if len(block) != 8:
                    raise ValueError("结果 PNG 数据块不完整")
                size, kind = unpack(">I4s", block)
                keep = kind not in {b"iCCP", b"pHYs", b"eXIf"}
                if keep:
                    outgoing.write(block)
                remaining = size + 4
                while remaining:
                    control.checkpoint()
                    data = incoming.read(min(remaining, 1024 * 1024))
                    if not data:
                        raise ValueError("结果 PNG 数据块不完整")
                    if keep:
                        outgoing.write(data)
                    remaining -= len(data)
            control.checkpoint()
    except BaseException:
        if created:
            with contextlib.suppress(OSError):
                target.unlink()
        raise
