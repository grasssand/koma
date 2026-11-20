"""Windows 真 EXE 验收；不导入源码 GUI，不注入状态，不把无桌面跳过算成功。

uv run --with pywinauto python scripts/exe_smoke.py --exe staging/Lite/Koma.exe \
    --variant lite --artifacts smoke-artifacts/Lite

每次使用独占的中文/空格路径、配置与无外部工具的 PATH，保留截图和失败诊断。
这不是永久 UI 单测；必须针对两个独立保存的真实发行 EXE 各运行一次。
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import logging
import os
import shutil
import struct
import subprocess
import time
import traceback
import uuid
from ctypes import wintypes
from pathlib import Path

from PIL import Image, ImageDraw
from PyInstaller.archive.readers import CArchiveReader

logger = logging.getLogger("koma.exe_smoke")


def require(condition: object, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(root: Path) -> dict:
    result = {}
    for path in [root, *sorted(root.rglob("*"))]:
        stat = path.stat()
        result[path.relative_to(root).as_posix()] = {
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size if path.is_file() else None,
            "sha256": digest(path) if path.is_file() else None,
        }
    return result


def inspect_package(exe: Path, variant: str, artifacts: Path) -> dict:
    """读取元数据仅证明打包内容；功能仍必须由后续真窗口操作证明。"""
    archive = CArchiveReader(str(exe))
    names = {name.replace("\\", "/").casefold(): name for name in archive.toc}
    (artifacts / "archive-contents.txt").write_text(
        "\n".join(sorted(names)), encoding="utf-8"
    )
    required = (
        "pyside6/qtwidgets.pyd",
        "pyside6/qtnetwork.pyd",
        "pyside6/qtsvg.pyd",
        "pyside6/plugins/platforms/qwindows.dll",
        "pyside6/plugins/imageformats/qjpeg.dll",
        "pyside6/plugins/imageformats/qwebp.dll",
        "pyside6/plugins/imageformats/qsvg.dll",
        "koma/resources/onnx/mobilenet_v3_small_features.onnx",
        "koma/resources/onnx/mobilenet_v3_small_features.onnx.data",
        "koma/resources/7z/7z.exe",
        "koma/resources/7z/7z.dll",
        "koma/resources/koma.ico",
        "koma/resources/licenses/qt-notices.txt",
        "koma/resources/licenses/qt/licenses/lgpl-3.0-only.txt",
        "koma/resources/licenses/qt/licenses/gpl-3.0-only.txt",
    )
    for name in required:
        require(name in names, f"EXE 缺少必要资源：{name}")
        require(archive.toc[names[name]][2] > 0, f"EXE 资源为空：{name}")
    ffmpeg = "koma/resources/ffmpeg/ffmpeg.exe"
    require((ffmpeg in names) == (variant == "full"), "Lite / Full FFmpeg 内容不符")
    forbidden = (
        "tkinter",
        "tkdnd",
        "pyqt5",
        "pyqt6",
        "pyside2",
        "qt6qml",
        "qt6quick",
        "qt6webengine",
        "/qpdf.dll",
        "qt6pdf",
        "pyside6/qtpdf",
    )
    require(
        not any(token in name for name in names for token in forbidden),
        "EXE 混入旧 GUI、其它 Qt binding 或未使用的 QML / Quick / WebEngine / PDF",
    )
    pyz_names = [name for name, item in archive.toc.items() if item[4] == "z"]
    require(len(pyz_names) == 1, "发行 EXE 应仅有一个 PYZ")
    modules = sorted(archive.open_embedded_archive(pyz_names[0]).toc)
    (artifacts / "python-modules.txt").write_text("\n".join(modules), encoding="utf-8")
    require("koma.qt.app" in modules, "未打包正式 Qt 应用")
    forbidden_modules = (
        "koma.ui",
        "tkinter",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtWebEngine",
        "PySide6.QtPdf",
    )
    require(
        not any(name.startswith(forbidden_modules) for name in modules),
        "PYZ 混入旧 UI 或未使用的 Qt 模块",
    )
    scripts = [
        name
        for name, item in archive.toc.items()
        if item[4] == "s" and not name.startswith(("pyiboot", "pyi_rth_"))
    ]
    require(scripts == ["main"], f"不是唯一正式入口：{scripts}")
    with exe.open("rb") as stream:
        stream.seek(0x3C)
        pe_offset = struct.unpack("<I", stream.read(4))[0]
        stream.seek(pe_offset)
        require(stream.read(4) == b"PE\0\0", "不是有效 Windows PE")
        stream.seek(pe_offset + 24 + 68)
        subsystem = struct.unpack("<H", stream.read(2))[0]
    require(subsystem == 2, "发行 EXE 必须使用 Windows GUI 子系统")
    return {"sha256": digest(exe), "entries": len(names), "gui_subsystem": subsystem}


def create_fixtures(root: Path) -> dict[str, Path]:
    fixtures = {
        name: root / name
        for name in ("扫描 只读源", "转换 只读源", "查重 只读源", "重命名 独立副本")
    }
    for folder in fixtures.values():
        folder.mkdir(parents=True)
    image = Image.new("RGB", (320, 240), "white")
    draw = ImageDraw.Draw(image)
    for index in range(12):
        draw.rectangle(
            (index * 25, 0, index * 25 + 12, 239),
            fill=(index * 20, 100, 240 - index * 15),
        )
    for suffix in ("png", "jpg", "webp"):
        image.save(fixtures["扫描 只读源"] / f"preview.{suffix}")
    (fixtures["扫描 只读源"] / "z-junk.url").write_text(
        "smoke fixture", encoding="utf-8"
    )
    for name in ("转换 只读源", "重命名 独立副本"):
        image.save(fixtures[name] / "2.png")
        image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(fixtures[name] / "10.png")
    for parent in ("甲", "乙"):
        folder = fixtures["查重 只读源"] / parent / "共同作品"
        folder.mkdir(parents=True)
        image.save(folder / "cover.png")
    return fixtures


class PackagedUI:
    def __init__(self, exe: Path, root: Path, timeout: float):
        from pywinauto import Desktop

        self.desktop = Desktop(backend="uia")
        self.exe = exe
        self.root = root
        self.timeout = timeout
        self.main = None
        self.process = None
        self.output = None

    def wait(self, description, predicate):
        deadline = time.monotonic() + self.timeout
        last_error = None
        while time.monotonic() < deadline:
            try:
                value = predicate()
                if value:
                    return value
            except Exception as error:
                last_error = error
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(
                    f"EXE 提前退出：{self.process.returncode}；{description}"
                )
            time.sleep(0.2)
        raise RuntimeError(f"等待超时：{description}；最近错误：{last_error}")

    @staticmethod
    def text(control):
        return control.window_text().replace("&", "")

    @staticmethod
    def controls(root, kind):
        return [
            control
            for control in root.descendants(control_type=kind)
            if control.is_visible()
        ]

    def button(self, root, title):
        return self.wait(
            f"按钮 {title}",
            lambda: next(
                (
                    control
                    for control in self.controls(root, "Button")
                    if self.text(control) == title
                ),
                None,
            ),
        )

    def press(self, root, title):
        button = self.button(root, title)
        self.wait(f"按钮可用 {title}", button.is_enabled)
        button.invoke()
        return button

    def windows(self):
        # Qt owned dialogs 在 UIA 中通常是主窗口的后代，而非 Desktop 根节点。
        windows = self.desktop.windows()
        if self.main is not None:
            windows += self.main.descendants(control_type="Window")
        return [window for window in windows if window.is_visible()]

    def window(self, title):
        return self.wait(
            f"真实窗口 {title}",
            lambda: next(
                (
                    window
                    for window in self.windows()
                    if self.text(window).startswith(title)
                    and window.element_info.process_id
                    == self.main.element_info.process_id
                ),
                None,
            ),
        )

    def texts(self, root):
        return [
            self.text(control) for control in root.descendants() if control.is_visible()
        ]

    def has_text(self, root, value):
        return any(value in text for text in self.texts(root))

    def evidence(self, name, root=None):
        root = root or self.main
        root.capture_as_image().save(self.root / f"{name}.png")
        controls = [
            {
                "type": control.element_info.control_type,
                "name": self.text(control),
                "class": control.element_info.class_name,
            }
            for control in root.descendants()
            if control.is_visible()
        ]
        (self.root / f"{name}.json").write_text(
            json.dumps(controls, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def launch(self, config: Path):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.QueryFullProcessImageNameW.argtypes = (
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        )
        kernel.QueryFullProcessImageNameW.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)

        def matches(window):
            if not self.text(window).startswith("Koma "):
                return False
            handle = kernel.OpenProcess(0x1000, False, window.element_info.process_id)
            if not handle:
                return False
            try:
                buffer = ctypes.create_unicode_buffer(32768)
                length = wintypes.DWORD(len(buffer))
                return (
                    bool(
                        kernel.QueryFullProcessImageNameW(
                            handle, 0, buffer, ctypes.byref(length)
                        )
                    )
                    and Path(buffer.value).resolve() == self.exe
                )
            finally:
                kernel.CloseHandle(handle)

        env = {name.upper(): value for name, value in os.environ.items()}
        for name in (
            "VIRTUAL_ENV",
            "PYTHONHOME",
            "PYTHONPATH",
            "QT_PLUGIN_PATH",
            "QT_QPA_PLATFORM_PLUGIN_PATH",
            "QT_QPA_PLATFORM",
            "QML2_IMPORT_PATH",
            "QML_IMPORT_PATH",
        ):
            env.pop(name, None)
        system = Path(env["SYSTEMROOT"])
        env["PATH"] = os.pathsep.join((str(system / "System32"), str(system)))
        require(
            shutil.which("ffmpeg", path=env["PATH"]) is None,
            "隔离 PATH 意外存在外部 FFmpeg",
        )
        env["KOMA_CONFIG"] = str(config)
        self.output = (self.root / "process-output.log").open("wb")
        self.process = subprocess.Popen(
            [str(self.exe)],
            cwd=self.root,
            env=env,
            stdout=self.output,
            stderr=subprocess.STDOUT,
        )
        self.main = self.wait(
            "打包 Qt 主窗口；需要可访问的真实 Windows 桌面",
            lambda: next(
                (window for window in self.desktop.windows() if matches(window)), None
            ),
        )
        self.evidence("01-startup")

    def navigate(self, title, start_button):
        item = self.wait(
            f"导航 {title}",
            lambda: min(
                (
                    control
                    for control in self.controls(self.main, "ListItem")
                    if self.text(control) == title
                ),
                key=lambda control: control.rectangle().left,
                default=None,
            ),
        )
        navigation = item.parent()
        self.main.set_focus()
        navigation.set_focus()
        index = [
            "工作流",
            "扫描清理",
            "重命名",
            "格式转换",
            "归档查重",
            "合集装订",
        ].index(title)
        navigation.type_keys("{HOME}" + "{DOWN}" * index, set_foreground=True)
        self.button(self.main, start_button)

    def edits(self, root):
        result = []
        for control in self.controls(root, "Edit"):
            try:
                editable = (
                    control.is_enabled() and not control.iface_value.CurrentIsReadOnly
                )
            except Exception:
                # 日志等只读文本控件可能只提供 TextPattern，不是路径输入框。
                continue
            if editable:
                result.append(control)
        return sorted(
            result,
            key=lambda control: (control.rectangle().top, control.rectangle().left),
        )

    def set_paths(self, *paths):
        edits = self.edits(self.main)
        require(len(edits) >= len(paths), "没有找到真实路径输入框")
        for control, path in zip(edits[: len(paths)], paths, strict=True):
            control.set_edit_text(str(path))
            require(control.get_value() == str(path), "路径输入未生效")

    def finish_review(self, name):
        review = self.window("审核候选")
        self.press(review, "全部保留并继续")
        self.wait(
            "审核任务完成",
            lambda: (
                not any(
                    self.text(window).startswith("审核候选")
                    for window in self.windows()
                )
            ),
        )
        self.wait(
            "工具按钮恢复",
            lambda: any(
                control.is_enabled()
                and self.text(control) in {"开始查重", "分析并预览候选"}
                for control in self.controls(self.main, "Button")
            ),
        )
        self.evidence(name)

    def scan_and_preview(self, source):
        self.navigate("扫描清理", "分析并预览候选")
        self.set_paths(source)
        self.press(self.main, "分析并预览候选")
        review = self.window("审核候选")
        require(
            self.has_text(review, "preview.png")
            and self.has_text(review, "z-junk.url"),
            "扫描没有产生预期真实候选",
        )
        table = self.wait(
            "候选表格",
            lambda: next(
                (
                    control
                    for kind in ("Table", "DataGrid")
                    for control in self.controls(review, kind)
                ),
                None,
            ),
        )
        first = self.wait(
            "可预览图片候选",
            lambda: next(
                (
                    control
                    for control in self.controls(review, "DataItem")
                    if self.text(control).endswith("preview.png")
                ),
                None,
            ),
        )
        first.select()
        table.set_focus()
        self.press(review, "预览")
        preview = self.window("图片预览")
        self.wait("图片解码完成", self.button(preview, "100%").is_enabled)
        self.press(preview, "100%")
        self.evidence("02-preview-actual", preview)
        self.press(preview, "+")
        self.press(preview, "适应窗口")
        preview.close()
        self.finish_review("03-scan-keep-source")

    def rename(self, source):
        expected = [digest(source / name) for name in ("2.png", "10.png")]
        self.navigate("重命名", "开始原地重命名")
        self.set_paths(source)
        self.press(self.main, "开始原地重命名")
        confirm = self.window("确认原地重命名")
        yes = self.wait(
            "确认改名按钮",
            lambda: next(
                (
                    button
                    for button in self.controls(confirm, "Button")
                    if self.text(button).casefold() in {"yes", "是", "是(y)"}
                ),
                None,
            ),
        )
        yes.invoke()
        self.wait(
            "真实改名成功", lambda: self.has_text(self.main, "重命名完成：已成功")
        )
        files = sorted(source.glob("*.png"))
        require(
            [file.name for file in files] == ["000.png", "001.png"],
            f"改名结果不正确：{files}",
        )
        require([digest(file) for file in files] == expected, "改名破坏内容或自然顺序")
        self.evidence("04-rename")

    def dedupe(self, source, cover):
        self.navigate("归档查重", "开始查重")
        self.press(self.main, "添加目录")
        chooser = self.window("添加查重目录")
        edits = self.edits(chooser)
        require(edits, "原生目录选择器没有路径字段；需要真实可访问的 Windows 会话")
        edits[-1].set_edit_text(str(source))
        accept = self.wait(
            "目录选择确认按钮",
            lambda: next(
                (
                    button
                    for button in self.controls(chooser, "Button")
                    if button.element_info.automation_id == "1"
                    or self.text(button) in {"选择文件夹", "Select Folder"}
                ),
                None,
            ),
        )
        accept.invoke()
        self.wait("目录已加入", lambda: self.has_text(self.main, str(source)))
        self.press(self.main, "开始查重")
        self.finish_review("05-filename-dedupe")
        if cover:
            combos = self.controls(self.main, "ComboBox")
            require(combos, "缺少查重模式选择框")
            combos[0].select("封面")
            self.press(self.main, "开始查重")
            review = self.window("审核候选")
            require(self.has_text(review, "共同作品"), "封面推理未产生相同封面的重复组")
            self.finish_review("06-cover-onnx-inference")

    def convert(self, source, target, full):
        self.navigate("格式转换", "开始转换")
        self.set_paths(source, target)
        self.press(self.main, "开始转换")
        if not full:
            error = self.window("无法开始转换")
            require(self.has_text(error, "未找到 FFmpeg"), "Lite 未明确显示缺少 FFmpeg")
            self.evidence("07-lite-missing-ffmpeg", error)
            error.close()
            require(not target.exists(), "Lite 缺依赖却开始写转换输出")
            require(
                self.button(self.main, "开始转换").is_enabled(), "依赖错误后按钮未恢复"
            )
            return
        self.wait(
            "随包 FFmpeg 完成转换",
            lambda: self.has_text(self.main, "转换完成：成功输出 2 项，问题 0 项"),
        )
        outputs = sorted(target.rglob("*.webp"))
        require(len(outputs) == 2, "Full 没有实际生成两张 WebP")
        for path in outputs:
            with Image.open(path) as image:
                image.load()
                require(
                    image.format == "WEBP" and image.size == (320, 240),
                    f"实际转换结果无效：{path}",
                )
        require(list(target.rglob("*.csv")), "转换 CSV 报告缺失")
        self.evidence("07-full-bundled-ffmpeg")

    def close(self):
        if self.main is not None:
            self.main.close()
        if self.process is not None:
            self.process.wait(timeout=self.timeout)
            require(
                self.process.returncode == 0, f"EXE 退出码：{self.process.returncode}"
            )
        if self.output is not None:
            self.output.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--variant", choices=("lite", "full"), required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument(
        "--timeout", type=float, default=180, help="每个真实窗口/操作的等待秒数"
    )
    args = parser.parse_args()
    require(os.name == "nt", "EXE 验收只支持真实 Windows 会话；不能跳过后视为成功")
    require(args.timeout > 0, "timeout 必须为正数")
    exe = args.exe.resolve(strict=True)
    root = args.artifacts.resolve() / f"{args.variant}-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    report = {
        "variant": args.variant,
        "exe": str(exe),
        "status": "failed",
        "checks": [],
    }
    ui = None
    fixtures = {}
    before = {}
    try:
        report["package"] = inspect_package(exe, args.variant, root)
        report["checks"].append(
            "archive, plugins, notices, model/data, unique windowed Qt entry"
        )
        fixtures = create_fixtures(root / "中文 路径验收")
        before = {
            name: snapshot(folder)
            for name, folder in fixtures.items()
            if name != "重命名 独立副本"
        }
        config = root / "独立配置" / "config.toml"
        config.parent.mkdir()
        config.write_text(
            '[app]\nwidth = 1200\nheight = 950\ntheme = "light"\nenable_file_log = true\n'
            "[scanner]\nenable_ad_scan = false\nenable_custom_ad_scan = false\nenable_archive_scan = false\n"
            '[extensions]\nsystem_junk = ["preview.png", "preview.jpg", "preview.webp", "z-junk.url"]\n'
            '[converter]\nformat = "webp"\nquality = 75\nmax_workers = 1\n',
            encoding="utf-8",
        )
        ui = PackagedUI(exe, root, args.timeout)
        ui.launch(config)
        report["checks"].append(
            "real staged EXE startup without developer environment/PATH"
        )
        ui.scan_and_preview(fixtures["扫描 只读源"])
        report["checks"].append("real scan, decoded preview, zoom, keep-all review")
        ui.rename(fixtures["重命名 独立副本"])
        report["checks"].append(
            "in-place rename on disposable copy, natural order/content"
        )
        ui.dedupe(fixtures["查重 只读源"], args.variant == "full")
        report["checks"].append(
            "filename dedupe"
            + (", actual cover ONNX inference" if args.variant == "full" else "")
        )
        ui.convert(
            fixtures["转换 只读源"], root / "实际 转换输出", args.variant == "full"
        )
        report["checks"].append(
            "bundled FFmpeg actual WebP + CSV"
            if args.variant == "full"
            else "missing FFmpeg actionable error; scan/rename/dedupe still work"
        )
        require(
            before == {name: snapshot(fixtures[name]) for name in before},
            "扫描/查重/转换改动了只读源内容或时间",
        )
        report["checks"].append(
            "all read-only source hashes, timestamps and directory entries unchanged"
        )
        ui.close()
        ui = None
        report["status"] = "passed"
    except Exception:
        report["error"] = traceback.format_exc()
        logger.exception("真实 EXE 验收失败；证据目录：%s", root)
        if ui is not None and ui.main is not None:
            try:
                ui.evidence("failure")
            except Exception:
                logger.exception("无法捕获真实窗口；请检查 Windows 桌面可访问性")
    finally:
        if before:
            try:
                report["source_unchanged"] = before == {
                    name: snapshot(fixtures[name]) for name in before
                }
            except OSError:
                report["source_unchanged"] = False
                report["source_check_error"] = traceback.format_exc()
            if not report["source_unchanged"]:
                report["status"] = "failed"
        if ui is not None and ui.process is not None and ui.process.poll() is None:
            # 失败也通过真实 UI 请求安全退出，不强杀活动文件任务或伪造完成。
            try:
                ui.main.close()
                for window in ui.windows():
                    buttons = ui.controls(window, "Button")
                    for button in buttons:
                        if "安全取消后退出" in ui.text(button):
                            button.invoke()
                ui.process.wait(timeout=args.timeout)
            except Exception:
                report["shutdown_error"] = traceback.format_exc()
        (root / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    logger.info("EXE acceptance %s: %s", report["status"], root)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
