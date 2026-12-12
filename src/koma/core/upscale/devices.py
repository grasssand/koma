"""物理显卡目录：DXGI 与 Vulkan 编号独立，按设备 LUID 关联。"""

import ctypes as ct
import hashlib
import os
import sys
import uuid
from collections import Counter
from ctypes.util import find_library
from dataclasses import dataclass

from koma.utils import logger


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    dml_index: int | None = None
    vulkan_index: int | None = None
    memory_bytes: int = 0


@dataclass(frozen=True)
class _Adapter:
    name: str
    vendor: int
    device: int
    subsystem: int
    revision: int
    luid: bytes
    index: int
    memory: int


@dataclass(frozen=True)
class _Vulkan:
    name: str
    uuid: bytes
    luid: bytes | None
    index: int


def _dxgi_adapters() -> tuple[_Adapter, ...]:
    if sys.platform != "win32":
        return ()

    class Description(ct.Structure):
        _fields_ = [
            ("name", ct.c_wchar * 128),
            ("vendor", ct.c_uint32),
            ("device", ct.c_uint32),
            ("subsystem", ct.c_uint32),
            ("revision", ct.c_uint32),
            ("video_memory", ct.c_size_t),
            ("system_memory", ct.c_size_t),
            ("shared_memory", ct.c_size_t),
            ("luid", ct.c_ubyte * 8),
            ("flags", ct.c_uint32),
        ]

    def method(pointer, index, result, *args):
        table = ct.cast(pointer, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
        return ct.WINFUNCTYPE(result, ct.c_void_p, *args)(table[index])

    factory = ct.c_void_p()
    guid = (ct.c_ubyte * 16).from_buffer_copy(
        uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
    )
    create = ct.WinDLL("dxgi").CreateDXGIFactory1
    create.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
    create.restype = ct.c_int32
    if create(ct.byref(guid), ct.byref(factory)) < 0:
        raise RuntimeError("无法枚举 DXGI 显卡")
    adapters = []
    try:
        index = 0
        while True:
            pointer = ct.c_void_p()
            result = method(
                factory, 12, ct.c_int32, ct.c_uint32, ct.POINTER(ct.c_void_p)
            )(factory, index, ct.byref(pointer))
            if result == -2005270526:  # DXGI_ERROR_NOT_FOUND
                break
            if result < 0:
                raise RuntimeError(f"DXGI 显卡枚举失败（{result}）")
            try:
                desc = Description()
                if (
                    method(pointer, 10, ct.c_int32, ct.POINTER(Description))(
                        pointer, ct.byref(desc)
                    )
                    < 0
                ):
                    raise RuntimeError("无法读取 DXGI 显卡信息")
                if not desc.flags & 2:  # 不列出软件渲染器，编号仍保留原始 DXGI 序号。
                    adapters.append(
                        _Adapter(
                            desc.name,
                            desc.vendor,
                            desc.device,
                            desc.subsystem,
                            desc.revision,
                            bytes(desc.luid),
                            index,
                            desc.video_memory,
                        )
                    )
            finally:
                method(pointer, 2, ct.c_uint32)(pointer)
            index += 1
    finally:
        method(factory, 2, ct.c_uint32)(factory)
    return tuple(adapters)


def _vulkan_adapters() -> tuple[_Vulkan, ...]:
    library = "vulkan-1.dll" if os.name == "nt" else find_library("vulkan")
    if not library:
        return ()
    try:
        loader = ct.CDLL(library)
    except OSError:
        return ()

    class Application(ct.Structure):
        _fields_ = [
            ("sType", ct.c_uint32),
            ("pNext", ct.c_void_p),
            ("pApplicationName", ct.c_char_p),
            ("applicationVersion", ct.c_uint32),
            ("pEngineName", ct.c_char_p),
            ("engineVersion", ct.c_uint32),
            ("apiVersion", ct.c_uint32),
        ]

    class CreateInfo(ct.Structure):
        _fields_ = [
            ("sType", ct.c_uint32),
            ("pNext", ct.c_void_p),
            ("flags", ct.c_uint32),
            ("pApplicationInfo", ct.POINTER(Application)),
            ("enabledLayerCount", ct.c_uint32),
            ("ppEnabledLayerNames", ct.c_void_p),
            ("enabledExtensionCount", ct.c_uint32),
            ("ppEnabledExtensionNames", ct.c_void_p),
        ]

    class Identity(ct.Structure):
        _fields_ = [
            ("sType", ct.c_uint32),
            ("pNext", ct.c_void_p),
            ("deviceUUID", ct.c_ubyte * 16),
            ("driverUUID", ct.c_ubyte * 16),
            ("deviceLUID", ct.c_ubyte * 8),
            ("deviceNodeMask", ct.c_uint32),
            ("deviceLUIDValid", ct.c_uint32),
        ]

    class Properties(ct.Structure):
        _fields_ = [
            ("sType", ct.c_uint32),
            ("pNext", ct.c_void_p),
            # Vulkan 1.x VkPhysicalDeviceProperties 含固定 limits；预留对齐缓冲区。
            ("properties", ct.c_uint64 * 128),
        ]

    create = loader.vkCreateInstance
    create.argtypes = [ct.POINTER(CreateInfo), ct.c_void_p, ct.POINTER(ct.c_void_p)]
    create.restype = ct.c_int32
    destroy = loader.vkDestroyInstance
    destroy.argtypes = [ct.c_void_p, ct.c_void_p]
    destroy.restype = None
    instance = ct.c_void_p()
    app = Application(sType=0, apiVersion=(1 << 22) | (1 << 12))
    result = create(
        ct.byref(CreateInfo(sType=1, pApplicationInfo=ct.pointer(app))),
        None,
        ct.byref(instance),
    )
    if result in {-3, -9}:
        return ()
    if result:
        raise RuntimeError(f"Vulkan 初始化失败（{result}）")
    try:
        enumerate_devices = loader.vkEnumeratePhysicalDevices
        enumerate_devices.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_uint32),
            ct.POINTER(ct.c_void_p),
        ]
        enumerate_devices.restype = ct.c_int32
        count = ct.c_uint32()
        result = enumerate_devices(instance, ct.byref(count), None)
        if result:
            raise RuntimeError(f"Vulkan 设备枚举失败（{result}）")
        if not count.value:
            return ()
        pointers = (ct.c_void_p * count.value)()
        result = enumerate_devices(instance, ct.byref(count), pointers)
        if result:
            raise RuntimeError(f"Vulkan 设备枚举失败（{result}）")
        get_properties = loader.vkGetPhysicalDeviceProperties2
        get_properties.argtypes = [ct.c_void_p, ct.POINTER(Properties)]
        get_properties.restype = None
        devices = []
        for index, pointer in enumerate(pointers):
            identity = Identity(sType=1000071004)
            properties = Properties(sType=1000059001, pNext=ct.addressof(identity))
            get_properties(pointer, ct.byref(properties))
            data = ct.string_at(ct.addressof(properties.properties), 276)
            device_type = int.from_bytes(data[16:20], "little")
            if device_type in {
                1,
                2,
                3,
            }:  # integrated/discrete/virtual GPU；不列 CPU ICD。
                devices.append(
                    _Vulkan(
                        data[20:276].split(b"\0", 1)[0].decode("utf-8", "replace"),
                        bytes(identity.deviceUUID),
                        bytes(identity.deviceLUID)
                        if identity.deviceLUIDValid
                        else None,
                        index,
                    )
                )
        return tuple(devices)
    finally:
        destroy(instance, None)


def _merge(
    adapters: tuple[_Adapter, ...], vulkan: tuple[_Vulkan, ...]
) -> tuple[Device, ...]:
    result = []
    matched = set()
    signatures = tuple(
        (
            adapter.vendor,
            adapter.device,
            adapter.subsystem,
            adapter.revision,
            adapter.name,
        )
        for adapter in adapters
    )
    duplicates = Counter(signatures)
    for adapter, signature in zip(adapters, signatures, strict=True):
        native = next((gpu for gpu in vulkan if gpu.luid == adapter.luid), None)
        if native is not None:
            matched.add(native.index)
        if native is not None and any(native.uuid):
            key = native.uuid.hex()
        else:
            # 同型号多卡缺少持久 UUID 时绑定本次 LUID；重启后宁可重新选择，不能换卡。
            identity = (
                (*signature, adapter.luid) if duplicates[signature] > 1 else signature
            )
            key = hashlib.sha256(repr(identity).encode()).hexdigest()[:32]
        result.append(
            Device(
                f"gpu:{key}",
                adapter.name,
                adapter.index,
                native.index if native is not None else None,
                adapter.memory,
            )
        )
    for gpu in vulkan:
        if gpu.index not in matched:
            result.append(
                Device(f"gpu:{gpu.uuid.hex()}", gpu.name, vulkan_index=gpu.index)
            )
    return tuple(result)


def gpu_devices() -> tuple[Device, ...]:
    """只枚举硬件；重新解析当前编号，避免拔卡或枚举顺序变化后选错设备。"""
    try:
        adapters = _dxgi_adapters()
    except (OSError, RuntimeError, AttributeError) as error:
        logger.warning("无法枚举 DirectML 显卡：%s", error)
        adapters = ()
    try:
        vulkan = _vulkan_adapters()
    except (OSError, RuntimeError, AttributeError) as error:
        logger.warning("无法枚举 Vulkan 显卡：%s", error)
        vulkan = ()
    return _merge(adapters, vulkan)


def selected_device(device_id: str) -> Device:
    for device in gpu_devices():
        if device.id == device_id:
            return device
    raise RuntimeError("所选 GPU 已不可用，请重新选择运行设备")


def directml_cli_device_id(device: Device) -> int:
    """按同一 DXGI LUID 查询 PCI 身份，不把两套后端的枚举序号混用。"""
    adapter = next(
        (
            item
            for item in _dxgi_adapters()
            if item.index == device.dml_index and item.name == device.name
        ),
        None,
    )
    if adapter is None:
        raise RuntimeError(f"所选 GPU {device.name} 的 DirectML 身份已不可用")

    class OpenAdapter(ct.Structure):
        _fields_ = [("luid", ct.c_ubyte * 8), ("handle", ct.c_uint32)]

    class Address(ct.Structure):
        _fields_ = [
            ("bus", ct.c_uint32),
            ("device", ct.c_uint32),
            ("function", ct.c_uint32),
        ]

    class Query(ct.Structure):
        _fields_ = [
            ("handle", ct.c_uint32),
            ("kind", ct.c_uint32),
            ("data", ct.c_void_p),
            ("size", ct.c_uint32),
        ]

    library = ct.WinDLL("gdi32")
    opened = OpenAdapter((ct.c_ubyte * 8).from_buffer_copy(adapter.luid), 0)
    if library.D3DKMTOpenAdapterFromLuid(ct.byref(opened)) == 0:
        try:
            address = Address()
            query = Query(opened.handle, 6, ct.addressof(address), ct.sizeof(address))
            if library.D3DKMTQueryAdapterInfo(ct.byref(query)) == 0:
                return (1 << 63) | (address.bus << 8) | (address.device & 0xFF)
        finally:
            library.D3DKMTCloseAdapter(ct.byref(ct.c_uint32(opened.handle)))
    # 上游也在 PCI 查询失败时使用 LUID（最高位清零）。
    return int.from_bytes(adapter.luid, "little") & ((1 << 63) - 1)


def device_label(device: Device) -> str:
    memory = f" · {device.memory_bytes / 2**30:.0f} GB" if device.memory_bytes else ""
    return f"GPU · {device.name}{memory}"


def device_choices() -> tuple[tuple[str, str], ...]:
    return (
        ("自动选择", "auto"),
        *((device_label(device), device.id) for device in gpu_devices()),
        ("CPU", "cpu"),
    )
