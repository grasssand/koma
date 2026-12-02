import os
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock
from zipfile import ZipFile, ZipInfo

import pytest


@pytest.mark.parametrize("include_archives", [False, True])
def test_independent_tool_pages_render_expected_controls(
    tmp_path, monkeypatch, include_archives
):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QCheckBox

    from koma.config import GlobalConfig
    from koma.ui.pages.bind import BindPage
    from koma.ui.pages.convert import ConvertPage
    from koma.ui.pages.dedupe import DedupePage
    from koma.ui.pages.rename import RenamePage
    from koma.ui.pages.scan import ScanPage

    class Signal:
        def connect(self, _callback):
            pass

    class Tasks:
        event = Signal()
        finished = Signal()

    application = QApplication.instance() or QApplication([])
    config = GlobalConfig()
    config.converter.webp_compression_level = 3
    config.converter.webp_preset = "icon"
    config.scanner.enable_archive_scan = include_archives
    pages = [
        RenamePage(config, Tasks()),
        ConvertPage(config, Tasks()),
        DedupePage(config, Tasks()),
        BindPage(config, Tasks()),
        ScanPage(config, Tasks()),
    ]
    rename, convert, _dedupe, bind, scan = pages
    for page in (scan, rename):
        archive = page.options.controls["include_archives"]
        pack_format = page.options.controls["pack_format"]
        assert archive.isChecked() == include_archives
        assert pack_format.isEnabled() == include_archives
        assert [pack_format.itemData(i) for i in range(pack_format.count())] == [
            "zip",
            "cbz",
            "7z",
            "cb7",
        ]
        assert page.options.value().pack_format == "zip"
        archive.setChecked(True)
        pack_format.setCurrentIndex(pack_format.findData("cbz"))
        assert page.options.value().pack_format == "cbz"
        archive.setChecked(False)
        assert not pack_format.isEnabled()

    assert "preserve_whitelist" in convert.options.controls
    assert "skip_ads" not in convert.options.controls
    assert convert.options.controls["preserve_whitelist"].isChecked()
    level = convert.options.controls["webp_compression_level"]
    preset = convert.options.controls["webp_preset"]
    assert level.value() == config.converter.webp_compression_level
    assert preset.currentData() == config.converter.webp_preset
    assert not level.isVisibleTo(convert.options) and not preset.isVisibleTo(
        convert.options
    )
    format_control = convert.options.controls["format"]
    format_control.setCurrentIndex(format_control.findData("webp"))
    assert level.isVisibleTo(convert.options) and preset.isVisibleTo(convert.options)
    assert level.value() == 4 and not level.isEnabled()
    preset.setCurrentIndex(preset.findData("default"))
    assert level.isEnabled()
    level.setValue(6)
    convert.options.controls["quality"].setValue(100)
    assert level.value() == 6 and not preset.isVisibleTo(convert.options)
    convert.options.controls["quality"].setValue(75)
    assert preset.isVisibleTo(convert.options)
    convert.options.controls["lossless"].setChecked(True)
    assert level.isEnabled() and not preset.isVisibleTo(convert.options)
    convert.options.controls["lossless"].setChecked(False)
    format_control.setCurrentIndex(format_control.findData("avif (svt)"))
    assert not level.isVisibleTo(convert.options) and not preset.isVisibleTo(
        convert.options
    )
    lossless_hint = convert.options.controls["lossless"].toolTip()
    assert "色彩转换仍可能改变原图像素" in lossless_hint
    assert "AVIF SVT 仅支持 4:2:0" in lossless_hint

    source = tmp_path / "漫画"
    convert.input.setText(str(source))
    assert convert.output.text().endswith("(转换) 漫画")
    assert "\\" not in convert.output.text()

    whitelist = bind.options.controls["preserve_whitelist"]
    assert isinstance(whitelist, QCheckBox)
    assert whitelist.isChecked()

    for page in pages:
        page.resize(900, 700)
        page.show()
    application.processEvents()
    assert all(page.isVisible() for page in pages)
    for page in pages:
        page.close()
        page.deleteLater()
    application.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("custom_output", [False, True])
@pytest.mark.parametrize("occupied_kind", ["directory", "file"])
def test_convert_numbers_existing_outputs_without_overwriting(
    tmp_path, global_config, qt_application, monkeypatch, custom_output, occupied_kind
):
    from PySide6.QtWidgets import QMessageBox

    from koma.core.command_generator import CommandGenerator
    from koma.core.task import TaskControl
    from koma.ui.pages.convert import ConvertPage

    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    source = tmp_path / "漫画"
    source.mkdir()
    original = source / "readme.txt"
    original.write_bytes(b"original")
    before = original.read_bytes(), original.stat().st_mtime_ns
    base = tmp_path / ("手动输出" if custom_output else "(转换) 漫画")
    retained = []
    for path in (base, base.with_name(f"{base.name} (2)")):
        if occupied_kind == "directory":
            path.mkdir()
            path = path / "readme.txt"
        path.write_bytes(b"existing")
        retained.append(path)
    tasks = SimpleNamespace(
        event=Mock(), finished=Mock(), submit=Mock(return_value="convert-task")
    )
    page = ConvertPage(global_config, tasks)
    try:
        page.input.setText(str(source))
        if custom_output:
            page.output.setText(str(base))
        else:
            assert Path(page.output.text()) == base.with_name(f"{base.name} (3)")
        late = base.with_name(f"{base.name} (3)")
        assert not late.exists()
        late.mkdir()
        (late / "readme.txt").write_bytes(b"late arrival")
        for index in (4, 5):
            page.start.click()
            warning.assert_not_called()
            target = base.with_name(f"{base.name} ({index})")
            assert Path(page.output.text()) == target
            assert target.is_dir()
            work = tasks.submit.call_args.args[0]
            result = work(TaskControl("convert-task", lambda _: None), lambda _: None)
            assert result.status == "succeeded", result.issues
            assert (target / "readme.txt").read_bytes() == b"original"
            assert all(path.is_relative_to(target) for path in result.report_paths)
            page._finished("convert-task", result)
            assert str(target) in page.details.toPlainText()
            (target / "readme.txt").write_bytes(b"previous result")
        assert (
            base.with_name(f"{base.name} (4)") / "readme.txt"
        ).read_bytes() == b"previous result"
        assert all(path.read_bytes() == b"existing" for path in retained)
        assert (late / "readme.txt").read_bytes() == b"late arrival"
        assert (original.read_bytes(), original.stat().st_mtime_ns) == before
        previous = target
        next_source = tmp_path / "其他来源"
        next_source.mkdir()
        (next_source / "readme.txt").write_bytes(b"next source")
        page.input.setText(str(next_source))
        page.output.setText(str(previous))
        page.start.click()
        warning.assert_not_called()
        target = base.with_name(f"{base.name} (6)")
        assert Path(page.output.text()) == target
        work = tasks.submit.call_args.args[0]
        result = work(TaskControl("convert-task", lambda _: None), lambda _: None)
        assert result.status == "succeeded", result.issues
        assert (target / "readme.txt").read_bytes() == b"next source"
        assert (previous / "readme.txt").read_bytes() == b"previous result"
        page._finished("convert-task", result)
    finally:
        page.close()
        page.deleteLater()
        qt_application.processEvents()


def test_convert_retries_directory_taken_during_creation(
    tmp_path, global_config, qt_application, monkeypatch
):
    from PySide6.QtWidgets import QMessageBox

    from koma.core.command_generator import CommandGenerator
    from koma.ui.pages.convert import ConvertPage

    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    source = tmp_path / "漫画"
    source.mkdir()
    base = tmp_path / "(转换) 漫画"
    tasks = SimpleNamespace(
        event=Mock(), finished=Mock(), submit=Mock(return_value="convert-task")
    )
    page = ConvertPage(global_config, tasks)
    mkdir = Path.mkdir
    taken = False

    def reserve_elsewhere(path, *args, **kwargs):
        nonlocal taken
        if path == base and not taken:
            taken = True
            mkdir(path, *args, **kwargs)
            (path / "readme.txt").write_bytes(b"other task")
            raise FileExistsError(str(path))
        return mkdir(path, *args, **kwargs)

    try:
        page.input.setText(str(source))
        monkeypatch.setattr(Path, "mkdir", reserve_elsewhere)
        page.start.click()
        warning.assert_not_called()
        target = base.with_name(f"{base.name} (2)")
        assert Path(page.output.text()) == target
        assert target.is_dir()
        assert (base / "readme.txt").read_bytes() == b"other task"
    finally:
        page.close()
        page.deleteLater()
        qt_application.processEvents()


@pytest.mark.parametrize("failure", ["parent-file", "permission", "submit"])
def test_convert_output_creation_failure_preserves_existing_files(
    tmp_path, global_config, qt_application, monkeypatch, failure
):
    from PySide6.QtWidgets import QMessageBox

    from koma.core.command_generator import CommandGenerator
    from koma.ui.pages.convert import ConvertPage

    monkeypatch.setattr(CommandGenerator, "_find_ffmpeg", lambda self: "ffmpeg")
    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    source = tmp_path / "漫画"
    source.mkdir()
    base = tmp_path / "(转换) 漫画"
    base.mkdir()
    (base / "readme.txt").write_bytes(b"existing")
    target = base.with_name(f"{base.name} (2)")
    tasks = SimpleNamespace(
        event=Mock(), finished=Mock(), submit=Mock(return_value="convert-task")
    )
    page = ConvertPage(global_config, tasks)
    mkdir = Path.mkdir

    def deny_creation(path, *args, **kwargs):
        if path == target:
            raise PermissionError("输出目录不可写")
        return mkdir(path, *args, **kwargs)

    try:
        page.input.setText(str(source))
        if failure == "parent-file":
            blocker = tmp_path / "阻塞文件"
            blocker.write_bytes(b"retained")
            target = blocker / "输出"
            page.output.setText(str(target))
        elif failure == "permission":
            monkeypatch.setattr(Path, "mkdir", deny_creation)
        else:
            tasks.submit.side_effect = RuntimeError("队列正在退出")
        page.start.click()
        warning.assert_called_once()
        assert page.task_id is None
        assert page.start.isEnabled() and page.output.isEnabled()
        assert not target.exists()
        assert (base / "readme.txt").read_bytes() == b"existing"
        if failure == "parent-file":
            assert blocker.read_bytes() == b"retained"
        if failure != "submit":
            tasks.submit.assert_not_called()
    finally:
        page.close()
        page.deleteLater()
        qt_application.processEvents()


def test_workflow_bottom_actions_open_only_current_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication, QPushButton

    from koma.config import GlobalConfig
    from koma.core.task import Issue, OperationResult, RunResult
    from koma.core.workflow.model import new_definition
    from koma.ui.pages.workflow import WorkflowPage

    class Signal:
        def connect(self, _callback):
            pass

    class Tasks:
        event = Signal()
        finished = Signal()
        records: ClassVar[dict] = {}

    application = QApplication.instance() or QApplication([])
    config = GlobalConfig(config_dir=tmp_path / "config")
    page = WorkflowPage(config, Tasks())
    page.resize(1000, 700)
    page.show()
    application.processEvents()
    assert page.empty_new_button.isVisible()
    assert not page.open_output_button.isVisible()
    assert not page.open_report_button.isVisible()
    assert not page.run_button.isVisible()
    center = page.empty_new_button.geometry().center()
    assert abs(center.x() - page.empty_page.rect().center().x()) <= 1
    assert abs(center.y() - page.empty_page.rect().center().y()) <= 1
    page.empty_new_button.click()
    application.processEvents()
    assert page.editor.isVisible()
    assert page.run_button.isVisible()
    assert not page.empty_new_button.isVisible()
    page.editor.set_definition(new_definition("测试", config))
    labels = [button.text() for button in page.findChildren(QPushButton)]
    assert labels.count("运行") == 1
    assert labels.count("安全取消") == 1
    assert labels.count("打开输出文件夹") == 1
    assert labels.count("打开 CSV 报告") == 1
    assert not any("历史" in label for label in labels)
    assert not page.open_output_button.isEnabled()
    assert not page.open_report_button.isEnabled()

    output = tmp_path / "published"
    output.mkdir()
    report = tmp_path / "workflow.csv"
    report.write_text("源文件,新文件\n", encoding="utf-8")
    opened = []
    monkeypatch.setattr(
        "koma.ui.pages.workflow.open_path",
        lambda path: opened.append(path) or True,
    )
    page.task_id = "task-id"
    definition = page.editor.draft
    page._finished(
        "task-id",
        RunResult(
            "partial",
            "run-id",
            output,
            report,
            issues=(Issue("page.jpg", "编码失败"),),
            node_results={
                definition.nodes[0].id: OperationResult(
                    "succeeded", stats={"pages": 2}
                ),
                definition.nodes[-1].id: OperationResult("failed"),
            },
        ),
    )
    assert "图片 2 项" in page.details.toPlainText()
    assert "编码失败" in page.details.toPlainText()
    assert str(output) in page.details.toPlainText()
    assert page.open_output_button.isEnabled()
    assert page.open_report_button.isEnabled()
    page.open_output_button.click()
    page.open_report_button.click()
    assert opened == [output, report]
    page._install(new_definition("另一个工作流", config), persisted=False)
    assert page.details.toPlainText() == ""
    assert not page.open_output_button.isEnabled()
    assert not page.open_report_button.isEnabled()
    page.close()
    application.processEvents()


def test_main_window_status_actions_and_about_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import QEventLoop
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QScrollArea

    from koma.config import GlobalConfig
    from koma.ui.app import MainWindow

    application = QApplication.instance() or QApplication([])
    window = MainWindow(GlobalConfig(config_dir=tmp_path / "config"), object())
    controls = window.statusBar().findChildren(QPushButton)
    assert not any(button.text() in {"安全取消", "打开审核"} for button in controls)
    window.settings_navigation.setCurrentRow(0)
    about_index = next(
        index
        for index in range(window.settings.tabs.count())
        if window.settings.tabs.tabText(index) == "关于"
    )
    window.settings.tabs.setCurrentIndex(about_index)
    about = window.settings.tabs.widget(about_index)
    assert isinstance(about, QScrollArea)
    content = about.widget()
    labels = content.findChildren(QLabel)
    version = next(label for label in labels if label.text().startswith("v"))
    disclaimer = next(label for label in labels if label.text().startswith("免责声明"))
    assert not version.isEnabled()
    assert not disclaimer.isEnabled()

    window.resize(1100, 760)
    window.show()
    application.processEvents()
    about_buttons = content.findChildren(QPushButton)
    assert len({button.width() for button in about_buttons}) == 1
    quality = window.settings.quality
    quality.slider.setValue(63)
    assert quality.value() == quality.number.value() == 63
    window.settings.lossless.setChecked(True)
    assert not quality.isEnabled()
    window.settings.lossless.setChecked(False)
    assert quality.isEnabled()
    update_status = next(
        label for label in labels if label.text().startswith("默认仅手动检查")
    )
    assert disclaimer.geometry().top() > update_status.geometry().top()

    stopped = QEventLoop()
    window.tasks.shutdown_finished.connect(stopped.quit)
    window.close()
    if not window._thread_stopped:
        stopped.exec()
    application.processEvents()


@pytest.fixture
def qt_application(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication([])
    yield application
    application.processEvents()


def test_webp_settings_save_restore_and_reset(
    qt_application, tmp_path, global_config, monkeypatch
):
    from PySide6.QtWidgets import QLabel, QMessageBox

    from koma.config import ConfigManager
    from koma.ui.pages.settings import SettingsPage

    manager = ConfigManager()
    manager.config_path = tmp_path / "config.toml"
    page = SettingsPage(global_config, object(), manager)
    assert any(
        label.text() == "同时转换的图片/任务数" for label in page.findChildren(QLabel)
    )
    page.output_format.setCurrentText("webp")
    page.webp_preset.setCurrentIndex(page.webp_preset.findData("default"))
    page.webp_compression_level.setValue(2)

    candidate = page._candidate()
    manager.save(candidate)
    loaded = manager.load()
    assert loaded.converter.webp_compression_level == 2
    assert loaded.converter.webp_preset == "default"

    page._load_section("converter", loaded.converter)
    assert page.webp_compression_level.value() == 2
    assert page.webp_preset.currentData() == "default"
    page.webp_preset.setCurrentIndex(page.webp_preset.findData("drawing"))
    assert page.webp_compression_level.value() == 4
    assert not page.webp_compression_level.isEnabled()
    page.lossless.setChecked(True)
    assert page.webp_compression_level.isEnabled()
    assert page.webp_preset.isHidden()
    page.webp_compression_level.setValue(6)
    page.lossless.setChecked(False)
    assert page.webp_compression_level.value() == 4
    page.quality.setValue(100)
    assert page.webp_preset.isHidden()

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes,
    )
    page._reset_section("converter")
    assert page.webp_compression_level.value() == 4
    assert page.webp_preset.currentData() == "drawing"
    page.close()
    page.deleteLater()


@pytest.mark.parametrize(
    "kind", ["workflow", "scan", "rename", "convert", "dedupe", "bind"]
)
def test_running_status_stays_single_line_without_expanding_page(
    kind, qt_application, tmp_path, global_config
):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel

    from koma.core.workflow.model import new_definition
    from koma.ui.pages.bind import BindPage
    from koma.ui.pages.convert import ConvertPage
    from koma.ui.pages.dedupe import DedupePage
    from koma.ui.pages.rename import RenamePage
    from koma.ui.pages.scan import ScanPage
    from koma.ui.pages.workflow import WorkflowPage

    class Signal:
        def connect(self, callback):
            pass

    class Tasks:
        event = Signal()
        finished = Signal()
        records: ClassVar[dict] = {}

    global_config.config_dir = tmp_path / "config"
    page_class = {
        "workflow": WorkflowPage,
        "scan": ScanPage,
        "rename": RenamePage,
        "convert": ConvertPage,
        "dedupe": DedupePage,
        "bind": BindPage,
    }[kind]
    page = page_class(global_config, Tasks())
    if kind == "workflow":
        page._install(new_definition("单行状态", global_config), persisted=False)
    page.status.setText("就绪")
    if kind == "workflow":
        page._update_controls()
    page.show()
    message = (
        "处理: X:/中文 漫画/" + "很长的目录/" * 100 + "page.png\n下一行\r\n错误详情"
    )
    try:
        for width in (900, 640):
            page.status.setText("就绪")
            page.resize(width, 750)
            qt_application.processEvents()
            assert page.status.isVisible()
            size = page.size()
            status_height = page.status.height()
            page.status.setText(message)
            qt_application.processEvents()
            assert page.size() == size
            assert page.status.height() == status_height
            assert not page.status.wordWrap()
            assert page.status.text() == message
            assert page.status.toolTip() == message
            displayed = QLabel.text(page.status)
            expected = page.status.fontMetrics().elidedText(
                " ".join(message.splitlines()),
                Qt.TextElideMode.ElideRight,
                page.status.contentsRect().width(),
            )
            assert displayed == expected
        page.status.clear()
        assert page.status.text() == page.status.toolTip() == ""
    finally:
        page.close()
        page.deleteLater()


@pytest.fixture(params=["scan", "dedupe"])
def review_tool(request, tmp_path, global_config, qt_application):
    from koma.core.task import OperationResult
    from koma.ui.pages.dedupe import DedupePage
    from koma.ui.pages.scan import ScanPage

    class Signal:
        def __init__(self):
            self.callbacks = []

        def connect(self, callback):
            self.callbacks.append(callback)

        def emit(self, *args):
            for callback in self.callbacks:
                callback(*args)

    class Tasks:
        def __init__(self):
            self.event = Signal()
            self.finished = Signal()
            self.submissions = 0
            self.cancelled = []
            self.control = None
            self.finish_on_cancel = False

        def submit(self, work, *, title):
            self.work = work
            self.submissions += 1
            return f"task-{self.submissions}"

        def cancel(self, task_id):
            self.cancelled.append(task_id)
            if self.control is not None:
                self.control.cancel()
            if self.finish_on_cancel:
                self.finished.emit(task_id, OperationResult("cancelled"))

    root = tmp_path / "input"
    root.mkdir()
    tasks = Tasks()
    page = (
        ScanPage(global_config, tasks)
        if request.param == "scan"
        else DedupePage(global_config, tasks)
    )
    if request.param == "scan":
        page.input.setText(str(root))
    else:
        page.inputs.add_paths([root])
    yield page, tasks, root
    page.close()


def test_review_tool_cancel_waits_for_matching_terminal_result(review_tool):
    from koma.core.task import OperationResult, TaskEvent

    page, tasks, _root = review_tool
    assert not page.cancel.isEnabled()
    page.run()
    task_id = page.task_id
    assert task_id is not None
    assert page.cancel.isEnabled()
    assert not page.start.isEnabled()

    page.cancel.click()
    cancelling = page.status.text()
    page._cancel()
    page.run()
    assert tasks.cancelled == [task_id]
    assert tasks.submissions == 1
    assert not page.cancel.isEnabled()
    assert not page.start.isEnabled()
    tasks.event.emit(TaskEvent(task_id, None, "progress", "late progress"))
    tasks.finished.emit("another-task", OperationResult("succeeded"))
    assert page.status.text() == cancelling
    assert page.task_id == task_id
    tasks.finished.emit(task_id, OperationResult("cancelled"))
    assert page.task_id is None
    assert page.start.isEnabled()
    assert not page.cancel.isEnabled()

    page.run()
    task_id = page.task_id
    tasks.event.emit(TaskEvent(task_id, None, "state", "cancel", payload="cancelling"))
    cancelling = page.status.text()
    tasks.event.emit(TaskEvent(task_id, None, "progress", "late progress"))
    page._cancel()
    assert page.status.text() == cancelling
    assert tasks.cancelled == ["task-1"]
    assert not page.cancel.isEnabled()
    tasks.finished.emit(task_id, OperationResult("cancelled"))
    assert page.start.isEnabled()


def test_scan_keeps_directory_only_in_page_memory(tmp_path, qt_application):
    from koma.config import GlobalConfig
    from koma.ui.pages.scan import ScanPage

    tasks = Mock()
    tasks.submit.return_value = "scan-task"
    config = GlobalConfig(config_dir=tmp_path / "config")
    source = tmp_path / "漫画 路径"
    source.mkdir()
    first = ScanPage(config, tasks)
    first.input.setText(str(source))
    first.run()
    first.resize(1000, 850)
    first.show()
    qt_application.processEvents()
    first.hide()
    first.show()
    qt_application.processEvents()
    assert first.input.text() == str(source)
    second = ScanPage(config, tasks)
    assert second.input.text() == ""
    assert not (config.config_dir / "ui-state.ini").exists()
    first.close()
    second.close()


def test_review_tool_queued_cancel_can_finish_synchronously(review_tool):
    page, tasks, _root = review_tool
    tasks.finish_on_cancel = True
    page.run()
    page.cancel.click()
    assert page.task_id is None
    assert page.start.isEnabled()
    assert not page.cancel.isEnabled()
    page.run()
    assert tasks.submissions == 2
    assert page.cancel.isEnabled()
    page.cancel.click()


@pytest.mark.parametrize("phase", ["analysis", "review"])
def test_review_tool_cancel_never_applies_unapproved_candidates(
    review_tool, monkeypatch, phase
):
    from koma.core.task import OperationResult, TaskCancelled, TaskControl

    page, tasks, root = review_tool
    source = root / "book.zip"
    source.write_bytes(b"original")
    candidate = SimpleNamespace(id="book", path=source)
    plan = SimpleNamespace(candidates=(candidate,), groups={"group": ("book",)})
    applied = []
    workspaces = []

    def analyze():
        if phase == "analysis":
            page._cancel()
        return plan

    class Service:
        def __init__(self, _config, _control, _emit):
            pass

        def analyze_clean(self, _root, _options, workspace):
            workspaces.append(workspace)
            return analyze()

        def analyze_duplicates(self, _roots, _options):
            return analyze()

        def apply_clean(self, _plan, decision):
            applied.append(decision)
            return OperationResult("succeeded")

        apply_duplicates = apply_clean

    monkeypatch.setattr(f"{type(page).__module__}.OperationService", Service)
    page.run()

    def emit(event):
        tasks.event.emit(event)
        if event.kind == "review":
            page._cancel()

    control = TaskControl(page.task_id, emit)
    tasks.control = control
    with pytest.raises(TaskCancelled):
        tasks.work(control, tasks.event.emit)
    assert tasks.cancelled == [page.task_id]
    assert applied == []
    assert source.read_bytes() == b"original"
    assert all(not workspace.exists() for workspace in workspaces)
    tasks.finished.emit(page.task_id, OperationResult("cancelled"))


def test_dedupe_review_groups_use_entity_mtime_and_shared_selection(
    tmp_path, qt_application, monkeypatch
):
    from PySide6.QtCore import Qt

    from koma.core.deduplicator import DuplicateItem
    from koma.core.selection import build_duplicate_plan
    from koma.core.task import ReviewRequest
    from koma.ui.review import ReviewDialog
    from koma.ui.widgets import CandidateModel

    monkeypatch.setattr(CandidateModel, "_request_thumbnail", lambda *_args: None)
    paths = {}
    for name, stamp, member_year in (
        ("old", 1_700_000_000_000_000_000, 2030),
        ("shared", 1_700_000_000_001_000_000, 2020),
        ("newest", 1_700_000_000_002_000_000, 2000),
    ):
        path = tmp_path / f"{name}.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr(ZipInfo("cover.jpg", (member_year, 1, 1, 0, 0, 0)), b"img")
        os.utime(path, ns=(stamp, stamp))
        paths[name] = path
    plan = build_duplicate_plan(
        {
            "组10": [DuplicateItem(paths[name], True) for name in ("shared", "newest")],
            "组2": [DuplicateItem(paths[name], True) for name in ("old", "shared")],
        }
    )
    candidates = {candidate.path.stem: candidate for candidate in plan.candidates}
    request = ReviewRequest(
        "review", None, "dedupe", plan.candidates, plan.groups, "审核重复项"
    )
    dialog = ReviewDialog(Mock(), "task-id", request)
    try:
        assert dialog.views.currentWidget() is dialog.tree
        assert dialog.tree.topLevelItemCount() == 2
        for index, names in enumerate((("shared", "old"), ("newest", "shared"))):
            group = dialog.tree.topLevelItem(index)
            assert group.font(0).bold()
            assert group.isFirstColumnSpanned()
            assert [
                group.child(row).data(0, Qt.ItemDataRole.UserRole)
                for row in range(group.childCount())
            ] == [candidates[name].id for name in names]
        assert "组2" in dialog.tree.topLevelItem(0).text(0)
        assert "组10" in dialog.tree.topLevelItem(1).text(0)
        assert [
            dialog._candidate_at(dialog._view_model.index(row, 0)).id
            for row in range(dialog._view_model.rowCount())
        ] == [candidates[name].id for name in ("newest", "shared", "old")]

        dialog._select_old()
        assert set(dialog.model.checked_ids()) == {candidates["old"].id}
        shared_items = dialog._tree_rows[candidates["shared"].id]
        shared_items[0].setCheckState(0, Qt.CheckState.Checked)
        assert all(item.checkState(0) == Qt.CheckState.Checked for item in shared_items)
        assert set(dialog.model.checked_ids()) == {
            candidates["old"].id,
            candidates["shared"].id,
        }
        dialog._invert()
        assert set(dialog.model.checked_ids()) == {candidates["newest"].id}

        old_item = dialog._tree_rows[candidates["old"].id][0]
        dialog.tree.setCurrentItem(old_item)
        assert (
            dialog._candidate_at(dialog.table.currentIndex()).id == candidates["old"].id
        )
        dialog._toggle()
        dialog.table.setCurrentIndex(dialog._view_model.index(0, 0))
        dialog._toggle()
        dialog._toggle()
        assert (
            dialog.tree.currentItem().data(0, Qt.ItemDataRole.UserRole)
            == candidates["newest"].id
        )
        dialog.remove_ids((candidates["shared"].id,))
        assert all(item.isHidden() for item in shared_items)
        dialog._select_old()
        assert dialog.model.checked_ids() == ()
    finally:
        dialog.close()


def test_workflow_output_path_follows_input_even_after_manual_override(
    qt_application, tmp_path, global_config
):
    from koma.core.workflow.model import new_definition
    from koma.ui.workflow.editor import WorkflowEditor

    global_config.config_dir = tmp_path / "config"
    editor = WorkflowEditor(global_config)
    definition = new_definition("输出路径", global_config)
    editor.set_definition(definition)
    editor.select_node(definition.nodes[-1].id)
    assert editor.form.controls["output_dir"].text() == ""
    assert editor.snapshot().nodes[-1].params["output_dir"] == ""
    editor.select_node(definition.nodes[0].id)
    editor.form.controls["path"].setText(str(tmp_path / "来源" / "漫画"))
    editor.select_node(definition.nodes[-1].id)
    output = editor.form.controls["output_dir"]
    assert Path(output.text()) == tmp_path / "来源" / "(工作流-输出路径) 漫画"
    assert editor.snapshot().nodes[-1].params["output_dir"] == str(
        tmp_path / "来源" / "(工作流-输出路径) 漫画"
    )
    output.setText(str(tmp_path / "手动输出"))
    editor.select_node(definition.nodes[0].id)
    editor.form.controls["path"].setText(str(tmp_path / "其他来源" / "另一部漫画"))
    editor.select_node(definition.nodes[-1].id)
    assert Path(editor.form.controls["output_dir"].text()) == (
        tmp_path / "其他来源" / "(工作流-输出路径) 另一部漫画"
    )
    assert Path(editor.snapshot().nodes[-1].params["output_dir"]) == (
        tmp_path / "其他来源" / "(工作流-输出路径) 另一部漫画"
    )
    editor.select_node(definition.nodes[0].id)
    editor.form.controls["path"].setText("")
    editor.select_node(definition.nodes[-1].id)
    assert editor.form.controls["output_dir"].text() == ""
    assert editor.snapshot().nodes[-1].params["output_dir"] == ""
    editor.deleteLater()


@pytest.mark.parametrize("selected_kind", ["input", "output", "rename"])
def test_workflow_rename_updates_automatic_output_without_rebuilding_form(
    qt_application, tmp_path, global_config, selected_kind
):
    from koma.core.workflow.model import new_definition, new_node
    from koma.ui.pages.workflow import _run_summary
    from koma.ui.workflow.editor import WorkflowEditor

    editor = WorkflowEditor(global_config)
    definition = new_definition("旧名称", global_config)
    definition.nodes[0].params["path"] = str(tmp_path / "来源" / "漫画")
    definition.nodes.insert(1, new_node("rename", global_config))
    editor.set_definition(definition)
    selected = next(node for node in definition.nodes if node.kind == selected_kind)
    editor.select_node(selected.id)
    form = editor.form
    if selected_kind == "rename":
        form.controls["prefix"].setText("保留此前编辑")
    editor.rename_definition("  新 名称/整理:  ")
    expected = str(tmp_path / "来源" / "(工作流-新 名称_整理_) 漫画")
    assert editor.form is form
    if selected_kind == "output":
        assert form.controls["output_dir"].text() == expected
        mode = form.controls["archive_mode"]
        mode.setCurrentIndex(mode.findData("pack"))
    elif selected_kind == "rename":
        assert form.controls["prefix"].text() == "保留此前编辑"
    snapshot = editor.snapshot()
    assert snapshot.nodes[-1].params["output_dir"] == expected
    if selected_kind == "output":
        assert snapshot.nodes[-1].params["archive_mode"] == "pack"
    elif selected_kind == "rename":
        assert snapshot.nodes[1].params["prefix"] == "保留此前编辑"
    assert expected in editor.scene._cards[definition.nodes[-1].id].toolTip()
    assert f"输出目录：{expected}" in _run_summary(snapshot)
    snapshot.nodes[-1].params["output_dir"] = ""
    assert f"输出目录：{expected}" in _run_summary(snapshot)
    editor.deleteLater()


def test_workflow_rename_preserves_manual_output_in_visible_form(
    qt_application, tmp_path, global_config
):
    from koma.core.workflow.model import new_definition
    from koma.ui.workflow.editor import WorkflowEditor

    editor = WorkflowEditor(global_config)
    definition = new_definition("旧名称", global_config)
    definition.nodes[0].params["path"] = str(tmp_path / "来源" / "漫画")
    editor.set_definition(definition)
    editor.select_node(definition.nodes[-1].id)
    form = editor.form
    manual = str(tmp_path / "手动输出")
    form.controls["output_dir"].setText(manual)
    editor.rename_definition("新名称")
    assert editor.form is form
    assert form.controls["output_dir"].text() == manual
    mode = form.controls["archive_mode"]
    mode.setCurrentIndex(mode.findData("pack"))
    snapshot = editor.snapshot()
    assert snapshot.name == "新名称"
    assert snapshot.nodes[-1].params["output_dir"] == manual
    assert snapshot.nodes[-1].params["archive_mode"] == "pack"
    assert manual in editor.scene._cards[definition.nodes[-1].id].toolTip()
    editor.deleteLater()


@pytest.mark.parametrize("accept", [False, True])
@pytest.mark.parametrize("duplicate", [False, True])
def test_workflow_name_collision_requires_confirmation(
    qt_application, tmp_path, global_config, monkeypatch, accept, duplicate
):
    from koma.core.workflow.model import new_definition
    from koma.ui.pages.workflow import WorkflowPage

    class Signal:
        def connect(self, callback):
            pass

    class Tasks:
        event = Signal()
        finished = Signal()
        records: ClassVar[dict] = {}

    global_config.config_dir = tmp_path / "config"
    page = WorkflowPage(global_config, Tasks())
    existing = new_definition("漫画整理", global_config)
    page.store.save(existing, create=True)
    target = page.store.directory / "漫画整理.json"
    original = target.read_bytes()
    draft = new_definition(
        "漫画整理" if not duplicate else "另一个工作流", global_config
    )
    page._install(draft, persisted=False)
    prompts = []

    def confirm(parent, title, text, action):
        prompts.append((title, text))
        return accept

    monkeypatch.setattr("koma.ui.pages.workflow._confirm", confirm)
    if duplicate:
        monkeypatch.setattr(
            "koma.ui.pages.workflow.QInputDialog.getText",
            lambda *args, **kwargs: (existing.name, True),
        )
        page._duplicate()
    else:
        assert page.save() is accept
    assert len(prompts) == 1
    assert str(target) in prompts[0][1]
    if accept:
        saved = page.store.load(page.editor.draft.id)
        assert saved.name == existing.name
        assert saved.id != existing.id
    else:
        assert target.read_bytes() == original
    assert list(page.store.directory.glob("*.json")) == [target]
    page.deleteLater()


@pytest.mark.parametrize("report_only", [False, True])
def test_workflow_failure_keeps_open_directory_action_available(
    qt_application, tmp_path, global_config, monkeypatch, report_only
):
    from koma.core.task import RunResult
    from koma.core.workflow.model import new_definition
    from koma.ui.pages.workflow import WorkflowPage

    class Signal:
        def connect(self, callback):
            pass

    class Tasks:
        event = Signal()
        finished = Signal()
        records: ClassVar[dict] = {}

    global_config.config_dir = tmp_path / "config"
    page = WorkflowPage(global_config, Tasks())
    page._install(new_definition("失败运行", global_config), persisted=False)
    run_dir = tmp_path / "(工作流-input)"
    work = run_dir / ".work"
    work.mkdir(parents=True)
    report = run_dir / "workflow.csv"
    if report_only:
        report.write_text("源文件,错误\n", encoding="utf-8")
        work.rmdir()
    else:
        (work / "page.png").write_bytes(b"recoverable")
    opened = []
    monkeypatch.setattr(
        "koma.ui.pages.workflow.open_path", lambda path: opened.append(path) or True
    )
    page.task_id = "task-id"
    page._finished(
        "task-id",
        RunResult("failed", "run", None, report, None if report_only else work),
    )
    assert page.open_output_button.isEnabled()
    page.open_output_button.click()
    assert opened == [run_dir]
    page.deleteLater()


@pytest.mark.parametrize("same_content", [False, True])
def test_automatic_cover_page_verifies_content_before_recycling(
    tmp_path, global_config, qt_application, monkeypatch, same_content
):
    import shutil

    from PySide6.QtWidgets import QMessageBox

    from koma.core.deduplicator import DuplicateItem
    from koma.core.task import TaskControl
    from koma.ui.pages.dedupe import DedupePage

    class Tasks:
        event = SimpleNamespace(connect=lambda _: None)
        finished = SimpleNamespace(connect=lambda _: None)

        def submit(self, work, *, title):
            self.work = work
            return "auto-cover"

    root = tmp_path / "books"
    books = []
    for index, name in enumerate(("old", "new"), start=1):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "000.png").write_bytes(b"same cover")
        (folder / "001.png").write_bytes(
            b"same body" if same_content else name.encode()
        )
        os.utime(folder, ns=(index, index))
        books.append(folder)
    monkeypatch.setattr(
        "koma.core.deduplicator.Deduplicator.run",
        lambda *args, **kwargs: {
            "same cover": [DuplicateItem(path, False) for path in books]
        },
    )
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes
    )
    recycled = []

    def recycle(value):
        recycled.append(Path(value))
        shutil.rmtree(value)

    monkeypatch.setattr("koma.core.operations.send2trash", recycle)
    tasks = Tasks()
    page = DedupePage(global_config, tasks)
    try:
        page.inputs.add_paths([root])
        for name, value in (("mode", "cover"), ("policy", "keep_newest")):
            control = page.options.controls[name]
            control.setCurrentIndex(control.findData(value))
        page.run()
        assert page.task_id == "auto-cover"
        result = tasks.work(TaskControl("auto-cover", lambda _: None), lambda _: None)
        assert result.status == "succeeded"
        assert books[1].is_dir()
        assert result.stats["removed"] == int(same_content)
        assert recycled == ([books[0]] if same_content else [])
        assert books[0].exists() is (not same_content)
    finally:
        page.close()
        page.deleteLater()
