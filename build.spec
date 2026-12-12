"""唯一 Qt 入口的 Lite / Full 单文件构建；依赖缺失必须在打包前失败。"""

import hashlib
import importlib.util
import json
import logging
import os
import platform
import re
import shutil
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

logger = logging.getLogger("koma.build")
ROOT = Path(SPECPATH)
RESOURCES = ROOT / "src" / "koma" / "resources"
BUILD_WITH_FFMPEG = os.environ.get("BUILD_WITH_FFMPEG", "false").lower() == "true"


def resolve_executable(value, filename):
    """解析真实程序及 Scoop .shim，绝不把启动包装器作为程序打包。"""
    candidate = Path(value).expanduser()
    seen = set()
    while True:
        key = os.path.normcase(str(candidate.absolute()))
        if key in seen:
            raise RuntimeError(f"程序 shim 循环引用：{candidate}")
        seen.add(key)
        shim = candidate.with_suffix(".shim")
        if shim.is_file():
            fields = {}
            for line in shim.read_text(encoding="utf-8-sig").splitlines():
                match = re.match(r"^\s*(path|args)\s*=\s*(.*?)\s*$", line)
                if match:
                    fields[match[1]] = match[2]
            target = fields.get("path", "").strip('"')
            # 部分 shim 通过命令解释器的 args 指向真实二进制。
            if Path(target).name.casefold() != filename.casefold():
                tokens = re.findall(r'"([^"]+)"|(\S+)', fields.get("args", ""))
                targets = [a or b for a, b in tokens]
                targets = [
                    p for p in targets if Path(p).name.casefold() == filename.casefold()
                ]
                if len(targets) != 1:
                    raise RuntimeError(f"无法从 {shim} 解析 {filename} 的真实路径")
                target = targets[0]
            target = target.replace("%~dp0", str(shim.parent) + os.sep)
            candidate = Path(os.path.expandvars(target))
            if not candidate.is_absolute():
                candidate = shim.parent / candidate
            continue
        if candidate.parent.name.casefold() == "shims":
            raise RuntimeError(f"拒绝打包缺少 .shim 描述的包装器：{candidate}")
        candidate = candidate.resolve(strict=True)
        if not candidate.is_file() or candidate.name.casefold() != filename.casefold():
            raise RuntimeError(f"不是所需的真实程序 {filename}：{candidate}")
        with candidate.open("rb") as stream:
            if stream.read(2) != b"MZ":
                raise RuntimeError(f"不是 Windows 可执行文件：{candidate}")
        return candidate


def find_executable(filename, local=None):
    """项目资源优先，其次 PATH，最后 Windows 注册的安装位置。"""
    if local is not None and local.is_file():
        return resolve_executable(local, filename)
    found = shutil.which(filename)
    if found:
        return resolve_executable(found, filename)
    if filename == "7z.exe" and os.name == "nt":
        import winreg

        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
                try:
                    with winreg.OpenKey(
                        hive, r"SOFTWARE\7-Zip", 0, winreg.KEY_READ | view
                    ) as key:
                        folder, _ = winreg.QueryValueEx(key, "Path")
                    return resolve_executable(Path(folder) / filename, filename)
                except OSError:
                    continue
    raise RuntimeError(
        f"构建依赖缺失：未找到真实 {filename}（项目资源 / PATH / 安装注册表）"
    )


# 资源目录里的可执行文件只能经下方显式选择，避免 Lite 混入 FFmpeg。
datas = [
    (str(path), str(Path("koma/resources") / path.relative_to(RESOURCES).parent))
    for path in sorted(RESOURCES.rglob("*"))
    if path.is_file() and path.suffix.casefold() not in {".exe", ".dll"}
]
for filename in (
    "onnx/mobilenet/mobilenet_v3_small_features.onnx",
    "onnx/mobilenet/mobilenet_v3_small_features.onnx.data",
    "onnx/wechat_qr/detect_2026april.onnx",
    "onnx/wechat_qr/sr_2026april.onnx",
    "onnx/wechat_qr/models.json",
    "onnx/wechat_qr/LICENSE",
    "upscale/catalog.json",
    "upscale/cli-runtime.json",
    "upscale/mangajanai-cli-GPL-3.0.txt",
    "upscale/cli-NOTICES.txt",
    "upscale/mangajanai-1.0.0-LICENSE.txt",
    "upscale/illustrationjanai-3.0.0-LICENSE.txt",
    "upscale/ncnn-MIT-LICENSE.txt",
    "koma.ico",
    "licenses/Qt-NOTICES.txt",
    "licenses/THIRD-PARTY-NOTICES.txt",
    "licenses/Qt-SOURCE-EVIDENCE.txt",
):
    if (
        not (RESOURCES / filename).is_file()
        or not (RESOURCES / filename).stat().st_size
    ):
        raise RuntimeError(f"构建资源缺失或为空：{RESOURCES / filename}")

# 新增 QR 权重与目录许可按固定来源清单校验，不改动封面模型。
qr_resources = RESOURCES / "onnx" / "wechat_qr"
qr_manifest = json.loads((qr_resources / "models.json").read_text(encoding="utf-8"))
for entry in [*qr_manifest["models"], qr_manifest["license"]]:
    path = qr_resources / entry["filename"]
    if path.stat().st_size != entry["size_bytes"]:
        raise RuntimeError(f"二维码资源大小校验失败：{path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise RuntimeError(f"二维码资源 SHA256 校验失败：{path}")

local_7z = RESOURCES / "7z" / "7z.exe"
local_dll = local_7z.with_suffix(".dll")
if local_7z.is_file() != local_dll.is_file():
    raise RuntimeError("项目 7-Zip 资源必须同时提供 7z.exe 与 7z.dll")
seven_zip = find_executable("7z.exe", local_7z)
seven_zip_dll = seven_zip.with_suffix(".dll")
if not seven_zip_dll.is_file():
    raise RuntimeError(f"7-Zip 配套 DLL 缺失：{seven_zip_dll}")

ort_spec = importlib.util.find_spec("onnxruntime")
if ort_spec is None or not ort_spec.submodule_search_locations:
    raise RuntimeError("构建依赖缺失：未安装唯一的 ONNX Runtime 包")
ort_root = Path(next(iter(ort_spec.submodule_search_locations)))
ort_binaries = collect_dynamic_libs("onnxruntime")
if not ort_binaries:
    raise RuntimeError(f"ONNX Runtime DLL 未收集：{ort_root}")
if sys.platform == "win32" and platform.machine().casefold() == "amd64":
    if not any(
        Path(source).name.casefold() == "directml.dll" for source, _ in ort_binaries
    ):
        raise RuntimeError("Windows x64 构建缺少 DirectML.dll；检查互斥 ORT 依赖")
binaries = [
    *ort_binaries,
    (str(seven_zip), "koma/resources/7z"),
    (str(seven_zip_dll), "koma/resources/7z"),
]
logger.info("7-Zip 真实程序：%s", seven_zip)
if BUILD_WITH_FFMPEG:
    ffmpeg = find_executable("ffmpeg.exe", RESOURCES / "ffmpeg" / "ffmpeg.exe")
    binaries.append((str(ffmpeg), "koma/resources/ffmpeg"))
    logger.info("Full FFmpeg 真实程序：%s", ffmpeg)

# 使用官方 Qt hooks 收集 Widgets / Network / Svg 的 DLL 与所需插件，
# 不 collect_all(PySide6)，不把未使用的 QML / Quick / WebEngine 带入发行包。
a = Analysis(
    [str(ROOT / "src" / "koma" / "main.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "PySide6.QtWidgets",
        "PySide6.QtNetwork",
        "PySide6.QtSvg",
        "onnxruntime",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "_tkinter",
        "tkinterdnd2",
        "PIL.ImageTk",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6.QtQml",
        "PySide6.QtQmlCore",
        "PySide6.QtQmlMeta",
        "PySide6.QtQmlModels",
        "PySide6.QtQmlWorkerScript",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.QtQuickControls2",
        "PySide6.QtQuick3D",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtTest",
    ],
    noarchive=False,
)

# QtGui 官方 hook 会枚举 imageformats；本应用不提供 PDF 渲染，
# 不携带 qpdf 插件及其 PDFium 引擎，也不影响 JPEG / TIFF / WebP / SVG。
a.binaries = [
    entry
    for entry in a.binaries
    if Path(entry[0]).name.casefold() != "qpdf.dll"
    and not Path(entry[0]).name.casefold().startswith("qt6pdf")
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="Koma",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(RESOURCES / "koma.ico"),
)
