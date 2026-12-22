"""固定官方 MangaJaNaiCLI 的有界批处理；取消时终止独占子进程。"""

import contextlib
import json
import os
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from struct import pack, unpack
from zlib import compress, crc32

from koma.core.task import TaskControl
from koma.core.upscale.devices import Device, directml_cli_device_id
from koma.core.upscale.models import _ensure_plain_path
from koma.core.upscale.png import compatible_icc_profile
from koma.utils import logger

CLI_BATCH_SIZE = 32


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


@contextlib.contextmanager
def running_cli(
    command: list[str],
    *,
    cwd: Path,
    control: TaskControl,
    popen: Callable,
) -> Generator[subprocess.Popen[str], None, None]:
    """只终止本次子进程；等待及关闭管道在 worker 内完成，先退出再清理文件。"""
    control.checkpoint()
    process = popen(
        command,
        shell=False,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    stopped = False

    def stop() -> None:
        nonlocal stopped
        if not stopped and process.poll() is None:
            # poll 与 kill 之间可能自然退出，POSIX 会报告进程已不存在。
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            stopped = True

    try:
        with control.interrupt_on_cancel(stop):
            control.checkpoint()
            yield process
    finally:
        try:
            stop()
        finally:
            try:
                process.wait()
            finally:
                if process.stdout is not None:
                    process.stdout.close()


class CliBackend:
    """流式接收逐页结果；取消后终止 CLI，不再收集后续页面。"""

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
        directory: Path,
        device: Device,
        control: TaskControl,
    ) -> Iterator[CliResult]:
        if not 1 <= len(inputs) <= CLI_BATCH_SIZE:
            raise ValueError(f"CLI 推理批次必须包含 1 到 {CLI_BATCH_SIZE} 页")
        executable, identifier = self.prepare(device)
        _ensure_plain_path(weight)
        control.checkpoint()
        with tempfile.TemporaryDirectory(
            prefix="koma-cli-output-", dir=directory
        ) as folder:
            root = Path(folder)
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
            # Windows 创建子进程时工作目录有长度限制。输入、输出及缓存均传绝对路径。
            with running_cli(
                command, cwd=executable.parent, control=control, popen=self.popen
            ) as process:
                pending: dict[int, CliResult] = {}
                cursor = 0
                errors: deque[str] = deque(maxlen=20)
                tail: deque[str] = deque(maxlen=20)
                expected = {
                    os.path.normcase(native_path(root / f"{path.stem}.png")): index
                    for index, path in enumerate(inputs)
                }
                assert process.stdout is not None
                for raw in process.stdout:
                    control.checkpoint()
                    line = raw.rstrip()
                    tail.append(line)
                    logger.debug("MangaJaNaiCLI：%s", line)
                    if line.startswith("ERROR "):
                        errors.append(line[6:])
                        for index, source in enumerate(inputs):
                            if native_path(source) in line or str(source) in line:
                                pending[index] = CliResult(index, None, 0, line[6:])
                    elif line.startswith("save image: "):
                        path = Path(line.removeprefix("save image: "))
                        key = os.path.normcase(native_path(path))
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
                        control.checkpoint()
                        yield pending.pop(cursor)
                        cursor += 1
                returncode = process.wait()
                control.checkpoint()
                for index in range(cursor, len(inputs)):
                    control.checkpoint()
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
