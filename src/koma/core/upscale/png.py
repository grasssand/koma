"""按任务预期画布校验自产 PNG，不放宽任何来源图片的解码限制。"""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from struct import unpack
from typing import BinaryIO
from zlib import crc32

from PIL import PngImagePlugin


def compatible_icc_profile(profile: bytes | None, mode: str) -> bytes | None:
    """只携带与输出通道一致的 ICC，不能给灰度 PNG 附上 RGB 配置。"""
    color_space = b"GRAY" if mode in {"L", "LA"} else b"RGB "
    return profile if profile and profile[16:20] == color_space else None


def _validate_png(stream: BinaryIO, expected_size: tuple[int, int]) -> None:
    if len(expected_size) != 2 or any(
        type(value) is not int or value <= 0 for value in expected_size
    ):
        raise ValueError("结果 PNG 缺少有效的预期尺寸")
    header = stream.read(33)
    if (
        len(header) != 33
        or header[:8] != b"\x89PNG\r\n\x1a\n"
        or header[8:16] != b"\x00\x00\x00\rIHDR"
    ):
        raise ValueError("高清化结果不是有效 PNG")
    if unpack(">II", header[16:24]) != expected_size:
        raise ValueError("结果 PNG 尺寸不符合任务的精确倍率")
    if header[24] != 8 or header[25] not in {0, 2, 3, 4, 6}:
        raise ValueError("结果 PNG 必须是 8-bit 图片")

    # Pillow 的 load 不检查所有 IDAT CRC，也可能接受缺少 IEND 的文件。
    # 分块检查整个容器，避免 verify 对单个巨大压缩块分配整块内存。
    stream.seek(8)
    first = True
    has_pixels = False
    while True:
        chunk = stream.read(8)
        if len(chunk) != 8:
            raise ValueError("结果 PNG 不完整，缺少 IEND")
        length, kind = unpack(">I4s", chunk)
        if length > 0x7FFFFFFF or (kind == b"IHDR" and not first):
            raise ValueError("结果 PNG 数据块无效")
        if kind in {b"acTL", b"fcTL", b"fdAT"}:
            raise ValueError("结果 PNG 必须是静态图片")
        checksum = crc32(kind)
        remaining = length
        while remaining:
            data = stream.read(min(remaining, 65536))
            if not data:
                raise ValueError("结果 PNG 数据块不完整")
            checksum = crc32(data, checksum)
            remaining -= len(data)
        stored_crc = stream.read(4)
        if len(stored_crc) != 4 or unpack(">I", stored_crc)[0] != checksum:
            raise ValueError("结果 PNG 校验失败，数据已损坏")
        has_pixels |= kind == b"IDAT"
        if kind == b"IEND":
            if length or not has_pixels:
                raise ValueError("结果 PNG 缺少有效像素数据")
            break
        first = False
    stream.seek(0)


@contextmanager
def open_result_png(
    path: Path, expected_size: tuple[int, int]
) -> Generator[PngImagePlugin.PngImageFile, None, None]:
    """仅供受管自产结果；预期尺寸必须来自任务，不能来自待打开的文件。

    直接使用 PNG 解码器，仅避开 Image.open 的通用面积门槛；尺寸、位深、
    静态容器与完整像素均先校验。Pillow 的文本/元数据安全限制保持不变。
    """
    with Path(path).open("rb") as stream:
        _validate_png(stream, expected_size)
        with PngImagePlugin.PngImageFile(stream) as image:
            if image.size != expected_size or image.n_frames != 1:
                raise ValueError("结果 PNG 画布或帧数不符合任务")
            image.load()
            yield image
