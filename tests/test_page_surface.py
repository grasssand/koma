import os
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock
from zipfile import ZipFile, ZipInfo

import pytest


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


@pytest.fixture
def qt_application(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication([])
    yield application
    application.processEvents()


@pytest.fixture(params=["scan", "dedupe"])
def review_tool(request, tmp_path, global_config, qt_application, monkeypatch):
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

        def submit(self, work, *, title, show_in_tasks=False):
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
    monkeypatch.setattr(f"{type(page).__module__}.confirm_cancel", lambda *_: True)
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
        dialog.deleteLater()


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
    editor.select_node(definition.nodes[0].id)
    editor.form.controls["path"].setText(str(tmp_path / "来源" / "漫画"))
    editor.select_node(definition.nodes[-1].id)
    output = editor.form.controls["output_dir"]
    assert Path(output.text()) == tmp_path / "来源" / "(工作流-输出路径) 漫画"
    assert (
        editor.snapshot().nodes[-1].params["output_dir"]
        == (tmp_path / "来源" / "(工作流-输出路径) 漫画").as_posix()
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
    expected = (tmp_path / "来源" / "(工作流-新 名称_整理_) 漫画").as_posix()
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
    manual = (tmp_path / "手动输出").as_posix()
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

        def submit(self, work, *, title, show_in_tasks=False):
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


@pytest.fixture
def upscale_surface(qt_application, tmp_path, monkeypatch):
    from collections import deque
    from contextlib import contextmanager
    from dataclasses import replace

    import numpy as np
    from PIL import Image
    from PySide6.QtCore import QObject, Signal

    from koma.config import GlobalConfig
    from koma.core.results import Status
    from koma.core.task import OperationResult, TaskControl, TaskEvent
    from koma.core.upscale.catalog import catalog
    from koma.core.upscale.engine import PageResult, decode_page
    from koma.core.upscale.models import ModelStore
    from koma.core.upscale.preview import PreviewSession
    from koma.ui import upscale as components
    from koma.ui.pages import upscale as module

    class Store(ModelStore):
        def __init__(self, root):
            super().__init__(root)
            self.ready = {"mangajanai"}
            self.held = {}

        def status(self, model_id):
            status = super().status(model_id)
            state = "in_use" if self.held.get(model_id, 0) else "ready"
            return replace(status, state=state) if model_id in self.ready else status

        @contextmanager
        def lease(self, model_ids, *, include_cli=False):
            for model_id in model_ids:
                assert model_id in self.ready
                self.held[model_id] = self.held.get(model_id, 0) + 1
            try:
                yield
            finally:
                for model_id in model_ids:
                    self.held[model_id] -= 1

        def verify_files(self, model_id, weight_ids=None):
            if model_id not in self.ready:
                raise RuntimeError(f"模型 {model_id} 未就绪，请主动安装")

    class Engine:
        def __init__(self):
            self.calls = []

        def prepare(self, model_id, **kwargs):
            return None

        def release(self):
            return None

        def process_batch(self, requests, *, device, control):
            for request in requests:
                yield self.process(
                    request.source,
                    request.target_png,
                    model_id=request.model_id,
                    scale=request.scale,
                    device=device,
                    control=control,
                    network=request.network,
                    decoded=decode_page(request.source),
                )

        def process(
            self,
            source,
            target,
            *,
            model_id,
            scale,
            device,
            control,
            network="",
            decoded=None,
        ):
            self.calls.append((model_id, scale, device))
            pixels = np.repeat(np.repeat(decoded.pixels, scale, axis=0), scale, axis=1)
            if model_id == "realcugan":
                pixels = 255 - pixels
            Image.fromarray(pixels).save(target, format="PNG")
            return PageResult(
                model_id,
                catalog()[model_id].revision,
                "test-weight",
                decoded.info.input_size,
                (pixels.shape[1], pixels.shape[0]),
                1,
                target,
                Status.SUCCEEDED,
            )

    class Tasks(QObject):
        event = Signal(object)
        finished = Signal(str, object)

        def __init__(self):
            super().__init__()
            self.submissions = []
            self.visibility = {}
            self.completed = set()
            self.synchronous_cancel = True

        def submit(self, work, *, title, show_in_tasks=False):
            task_id = f"upscale-{len(self.submissions)}"
            self.submissions.append((task_id, work, title))
            self.visibility[task_id] = show_in_tasks
            self.event.emit(
                TaskEvent(task_id, None, "state", "已排队", payload="queued")
            )
            return task_id

        def cancel(self, task_id):
            if self.synchronous_cancel:
                self.completed.add(task_id)
                self.finished.emit(task_id, OperationResult("cancelled"))

        def finish(self):
            task_id, work, _title = next(
                entry for entry in self.submissions if entry[0] not in self.completed
            )
            result = work(TaskControl(task_id, self.event.emit), self.event.emit)
            self.completed.add(task_id)
            self.finished.emit(task_id, result)
            return result

    class Pool:
        def __init__(self):
            self.jobs = deque()

        def start(self, task):
            self.jobs.append(task)

        def drain(self):
            while self.jobs:
                self.jobs.popleft().run()
                qt_application.processEvents()

    config = GlobalConfig(config_dir=tmp_path / "配置")
    store, engine, tasks, pool = (
        Store(config.config_dir),
        Engine(),
        Tasks(),
        Pool(),
    )
    monkeypatch.setattr(
        module,
        "device_choices",
        lambda: (
            ("自动选择", "auto"),
            ("CPU", "cpu"),
            ("GPU · 测试显卡甲 · 8 GB", "gpu:" + "1" * 32),
            ("GPU · 测试显卡乙 · 12 GB", "gpu:" + "2" * 32),
        ),
    )
    monkeypatch.setattr(components, "_PREVIEW_POOL", pool)
    monkeypatch.setattr(
        module,
        "PreviewSession",
        lambda config, store: PreviewSession(config, store, engine, seed=13),
    )
    page = module.UpscalePage(config, tasks, store)
    source = tmp_path / "漫画 来源"
    source.mkdir()
    Image.new("RGB", (650, 6), (42, 42, 42)).save(source / "000.png")
    yield SimpleNamespace(
        page=page,
        tasks=tasks,
        pool=pool,
        source=source,
        store=store,
        engine=engine,
        config=config,
    )
    for task_id in tuple(page._jobs):
        tasks.synchronous_cancel = True
        tasks.cancel(task_id)
    page.close_sessions()
    pool.drain()
    page.close()
    page.deleteLater()
    qt_application.processEvents()


def _load_upscale(surface):
    surface.page.input.setText(str(surface.source))
    surface.page.preview_button.click()
    assert surface.tasks.finish().status == "succeeded"


@pytest.mark.parametrize("synchronous", [False, True])
def test_upscale_queued_cancel_releases_models_once_and_rejects_late_progress(
    upscale_surface, synchronous, monkeypatch
):
    from koma.core.task import OperationResult, TaskEvent

    monkeypatch.setattr("koma.ui.pages.upscale.confirm_cancel", lambda *_: True)
    surface = upscale_surface
    _load_upscale(surface)
    page = surface.page
    task_id = page._active_job
    surface.tasks.synchronous_cancel = synchronous
    page.cancel.click()
    assert not page.cancel.isEnabled()
    if not synchronous:
        message = page.status.text()
        surface.tasks.event.emit(TaskEvent(task_id, None, "progress", "旧进度", 1, 1))
        assert page.status.text() == message
        surface.tasks.completed.add(task_id)
        surface.tasks.finished.emit(task_id, OperationResult("cancelled"))
    final = page.status.text()
    surface.tasks.event.emit(TaskEvent(task_id, None, "progress", "晚到进度", 1, 1))
    surface.tasks.finished.emit(task_id, OperationResult("cancelled"))
    assert page.status.text() == final
    assert page._active_job is None and surface.store.held["mangajanai"] == 0
    assert surface.engine.calls == []


def test_upscale_preview_ignores_wrong_session_generation_and_page(upscale_surface):
    from koma.core.task import TaskEvent

    surface = upscale_surface
    _load_upscale(surface)
    page = surface.page
    task_id = page._active_job
    request = page._jobs[task_id].request
    expected = page.status.text()
    valid = {
        "session_id": request.session_id,
        "generation": request.generation,
        "page_id": request.pages[0].page_id,
    }
    for key, value in (
        ("session_id", "old-session"),
        ("generation", -1),
        ("page_id", "old-page"),
    ):
        payload = {**valid, key: value}
        surface.tasks.event.emit(
            TaskEvent(task_id, None, "upscale_preview", "不能显示", payload=payload)
        )
        assert page.status.text() == expected
    assert surface.tasks.finish().status == "succeeded"
    surface.pool.drain()


def test_upscale_run_and_preview_do_not_persist_preferences(
    upscale_surface, monkeypatch
):
    from koma.core.task import OperationResult
    from koma.ui.pages import upscale as module

    surface = upscale_surface
    page = surface.page
    page.input.setText(str(surface.source))
    selected_device = "gpu:" + "2" * 32
    page.device.setCurrentIndex(page.device.findData(selected_device))
    captured = []

    class Service:
        def __init__(self, config, control, emit):
            self.config = config

        def upscale(self, source, target, options):
            captured.append(
                (options.scale, self.config.upscaler.scale, self.config.upscaler.device)
            )
            return OperationResult("succeeded")

    monkeypatch.setattr(module, "OperationService", Service)
    scale = page.options.controls["scale"]
    scale.setCurrentIndex(scale.findData(4))
    page.start.click()
    page.device.setCurrentIndex(page.device.findData("cpu"))
    assert surface.tasks.finish().status == "succeeded"
    assert captured == [(4, 4, selected_device)]
    assert surface.config.upscaler.scale == 2
    assert surface.config.upscaler.device == "auto"
    page.preview_button.click()
    page.device.setCurrentIndex(page.device.findData(selected_device))
    assert surface.tasks.finish().status == "succeeded"
    assert surface.tasks.finish().status == "succeeded"
    surface.pool.drain()
    assert surface.engine.calls == [("mangajanai", 4, "cpu")]
    assert page.preview_windows[0].snapshot.parameters.device == "cpu"
    assert surface.config.upscaler.device == "auto"


def test_upscale_denoise_is_independent_when_models_or_scale_change(upscale_surface):
    form = upscale_surface.page.options
    controls = form.controls
    bw = controls["bw_denoise_level"]
    color = controls["color_denoise_level"]
    assert not bw.isVisibleTo(form) and not color.isVisibleTo(form)
    for field in ("bw_model", "color_model"):
        controls[field].setCurrentIndex(controls[field].findData("waifu2x"))
    bw.setCurrentIndex(bw.findData(1))
    color.setCurrentIndex(color.findData(2))
    controls["color_model"].setCurrentIndex(
        controls["color_model"].findData("realcugan")
    )
    scale = controls["scale"]
    scale.setCurrentIndex(scale.findData(4))
    assert [color.itemData(i) for i in range(color.count())] == [-1, 3]
    options = form.value()
    assert (options.bw_denoise_level, options.color_denoise_level) == (1, -1)
    color.setCurrentIndex(color.findData(3))
    scale.setCurrentIndex(scale.findData(2))
    assert [color.itemData(i) for i in range(color.count())] == [-1, 1, 2, 3]
    scale.setCurrentIndex(scale.findData(4))
    options = form.value()
    assert (options.bw_denoise_level, options.color_denoise_level) == (1, 3)
    controls["bw_model"].setCurrentIndex(controls["bw_model"].findData("realcugan"))
    options = form.value()
    assert (options.bw_denoise_level, options.color_denoise_level) == (-1, 3)


def test_upscale_network_falls_back_to_fdat_m_when_scale_changes(upscale_surface):
    form = upscale_surface.page.options
    color = form.controls["color_model"]
    scale = form.controls["scale"]
    network = form.controls["color_network"]
    for model in ("illustrationjanai-denoise", "illustrationjanai-detail"):
        color.setCurrentIndex(color.findData(model))
        for factor, alternate in ((2, "span_s"), (4, "fdat_xl"), (2, "span_s")):
            scale.setCurrentIndex(scale.findData(factor))
            assert [network.itemData(i) for i in range(network.count())] == [
                "fdat_m",
                alternate,
            ]
            assert form.value().color_network == "fdat_m"
            network.setCurrentIndex(network.findData(alternate))
            assert form.value().color_network == alternate


def test_ncnn_preview_click_queues_new_model_without_cancelling_current(
    upscale_surface,
):
    from koma.core.task import TaskEvent

    surface = upscale_surface
    surface.store.ready.add("realcugan")
    page = surface.page
    page.options.controls["bw_model"].setCurrentIndex(
        page.options.controls["bw_model"].findData("realcugan")
    )
    _load_upscale(surface)
    surface.store.ready.add("waifu2x")
    first_window = page.preview_windows[0]
    first_task_id = page._active_job
    assert first_task_id is not None
    surface.tasks.event.emit(
        TaskEvent(first_task_id, None, "state", "正在生成模型结果", payload="running")
    )
    assert first_window._status_message == "正在生成模型结果"

    page.options.controls["bw_model"].setCurrentIndex(
        page.options.controls["bw_model"].findData("waifu2x")
    )
    assert first_task_id not in page._cancelling
    assert page.preview_button.isEnabled()
    page.preview_button.click()

    second_task_id = surface.tasks.submissions[-1][0]
    assert second_task_id != first_task_id
    assert page._active_job == first_task_id
    second_window = page.preview_windows[1]
    surface.pool.drain()
    assert second_window.snapshot.parameters.bw_model == "waifu2x"
    assert second_window.surface.canvas.original.pixelColor(0, 0).red() == 42
    assert second_window.surface.canvas.result.isNull()
    assert not second_window.snapshot.successful
    assert surface.tasks.finish().status == "succeeded"
    surface.pool.drain()
    assert first_window.snapshot.complete
    assert first_window.snapshot.pages[0].model_id == "realcugan"
    assert first_window.surface.canvas.result.pixelColor(0, 0).red() == 213
    assert second_window.surface.canvas.result.isNull()
    assert first_window._status_message != "正在生成模型结果"
    assert page._active_job == second_task_id

    assert surface.tasks.finish().status == "succeeded"
    surface.pool.drain()
    assert surface.engine.calls == [
        ("realcugan", 2, "auto"),
        ("waifu2x", 2, "auto"),
    ]
    assert second_window.snapshot.pages[0].model_id == "waifu2x"
    assert second_window.surface.canvas.result.pixelColor(0, 0).red() == 42
    assert not page._preview_requested


def test_upscale_windows_share_samples_and_queued_export_survives_close(
    upscale_surface, tmp_path, monkeypatch, qt_application
):
    from PIL import Image
    from PySide6.QtWidgets import QFileDialog

    surface = upscale_surface
    page = surface.page
    Image.new("RGB", (8, 6), (20, 40, 60)).save(surface.source / "001.png")
    model = page.options.controls["color_model"]
    model.setCurrentIndex(model.findData("none"))
    _load_upscale(surface)
    assert surface.tasks.finish().status == "succeeded"
    surface.pool.drain()
    window = page.preview_windows[0]
    original = window.snapshot
    original_bytes = original.successful[0].result_path.read_bytes()
    session = page._sample_session
    surface.store.ready.add("realcugan")
    model = page.options.controls["bw_model"]
    model.setCurrentIndex(model.findData("realcugan"))
    page.preview_button.click()
    assert surface.tasks.finish().status == "succeeded"
    surface.pool.drain()
    second = page.preview_windows[1]
    assert second.snapshot.sample_set_id == original.sample_set_id
    assert second.snapshot.successful[0].result_path.read_bytes() != original_bytes
    Image.new("RGB", (650, 6), "white").save(surface.source / "000.png")
    assert window.surface.canvas.original.pixelColor(0, 0).red() == 42
    surface.store.ready.remove("mangajanai")
    page.model_changed()
    assert window.snapshot.successful[0].result_path.read_bytes() == original_bytes
    exports = tmp_path / "外部预览"
    exports.mkdir()
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *_args: str(exports)
    )
    second.close()
    assert page._sample_session is session
    window.save_all_button.click()
    window.close()
    assert page._sample_session is None
    surface.pool.drain()
    qt_application.processEvents()
    result = surface.tasks.finish()
    assert result.status == "succeeded" and result.stats == {
        "exported": 1,
        "samples": 2,
    }
    saved = next(result.published_paths[0].glob("*.png"))
    assert saved.read_bytes() == original_bytes
    assert not original.successful[0].result_path.exists()
    page.preview_button.click()
    assert page._sample_session is not session
    assert surface.tasks.finish().status == "succeeded"
    assert surface.tasks.finish().status == "succeeded"
    surface.pool.drain()
    assert page.preview_windows[0].surface.canvas.original.pixelColor(0, 0).red() == 255


def test_upscale_closing_pending_window_cancels_without_reopening(upscale_surface):
    surface = upscale_surface
    surface.page.input.setText(str(surface.source))
    surface.page.preview_button.click()
    surface.page.preview_windows[0].close()
    assert surface.page.preview_windows == []
    assert surface.page._sample_session is None
    assert surface.page._jobs == {}
    assert surface.engine.calls == []


def test_upscale_worker_does_not_downgrade_publication_after_late_cancel(
    tmp_path, global_config, qt_application, monkeypatch
):
    from PIL import Image

    from koma.core.operation_models import UpscaleOptions
    from koma.core.operations import OperationService
    from koma.core.task import TaskControl
    from koma.ui.tasks import TaskRecord, _Worker

    global_config.config_dir = tmp_path / "配置"
    source = tmp_path / "漫画"
    source.mkdir()
    Image.new("L", (3, 5), 42).save(source / "000.png")
    target = tmp_path / "结果"
    control = TaskControl("late-upscale", lambda _: None)
    finish = OperationService._finish

    def finish_then_cancel(service, result):
        completed = finish(service, result)
        control.cancel()
        return completed

    monkeypatch.setattr(OperationService, "_finish", finish_then_cancel)
    worker = _Worker()
    results = []
    worker.finished.connect(lambda _task_id, result: results.append(result))

    def work(control, emit):
        return OperationService(global_config, control, emit).upscale(
            source, target, UpscaleOptions(bw_model="none", export_csv=False)
        )

    worker.execute(TaskRecord(control.task_id, work, control, "高清放大"))
    assert results[0].status == "succeeded" and results[0].published_paths == (target,)
    assert (target / "000.png").read_bytes() == (source / "000.png").read_bytes()


@pytest.mark.parametrize("policy_value", ["review", "auto"])
def test_scan_applies_only_reviewed_candidates_unless_auto_selected(
    tmp_path, global_config, qt_application, monkeypatch, policy_value
):
    from unittest.mock import patch

    from koma.core.task import OperationResult, ReviewDecision, TaskControl
    from koma.ui.pages.scan import ScanPage

    root = tmp_path / "input"
    root.mkdir()
    tasks = SimpleNamespace(
        event=Mock(), finished=Mock(), submit=Mock(return_value="scan-task")
    )
    candidates = (SimpleNamespace(id="first"), SimpleNamespace(id="second"))
    plan = SimpleNamespace(candidates=candidates)
    applied = []

    class Service:
        def __init__(self, _config, _control, _emit):
            pass

        def analyze_clean(self, _root, _options, _workspace):
            return plan

        def apply_clean(self, _plan, decision):
            applied.append(decision.selected_ids)
            return OperationResult("succeeded")

    monkeypatch.setattr("koma.ui.pages.scan.OperationService", Service)
    page = ScanPage(global_config, tasks)
    try:
        page.input.setText(str(root))
        policy = page.options.controls["cleanup_policy"]
        policy.setCurrentIndex(policy.findData(policy_value))
        page.run()
        control = TaskControl("scan-task", lambda _event: None)
        with patch.object(
            control,
            "request_review",
            return_value=ReviewDecision("apply", ("first",)),
        ) as review:
            result = tasks.submit.call_args.args[0](control, lambda _event: None)
        assert result.status == "succeeded"
        if policy_value == "auto":
            review.assert_not_called()
            assert applied == [("first", "second")]
        else:
            review.assert_called_once()
            assert review.call_args.args[0].candidates == candidates
            assert applied == [("first",)]
    finally:
        page.close()
        page.deleteLater()
        qt_application.processEvents()


@pytest.mark.parametrize(
    ("resource", "operation"),
    [
        ("model", "install"),
        ("runtime", "install"),
        ("runtime", "check_update"),
        ("runtime", "update"),
    ],
)
@pytest.mark.parametrize("synchronous", [False, True])
def test_model_manager_cancel_waits_for_own_terminal_and_allows_sync_completion(
    upscale_surface, qt_application, monkeypatch, synchronous, resource, operation
):
    from dataclasses import replace

    from PySide6.QtCore import Qt

    from koma.core.task import OperationResult, TaskEvent
    from koma.ui.upscale import ModelManagerDialog

    surface = upscale_surface
    status = surface.store.status
    monkeypatch.setattr(
        surface.store,
        "status",
        lambda model_id: replace(status(model_id), state="not_installed"),
    )
    monkeypatch.setattr(
        surface.store.cli_runtime._store, "_platform_check", lambda _model: True
    )
    changes = []
    dialog = ModelManagerDialog(
        surface.store, surface.tasks, lambda: changes.append("changed")
    )
    try:
        if resource == "runtime":
            row = next(
                row
                for row in range(dialog.models.count())
                if dialog.models.item(row).data(Qt.ItemDataRole.UserRole)
                == surface.store.cli_runtime.model.id
            )
            dialog.models.setCurrentRow(row)
        surface.tasks.synchronous_cancel = synchronous
        if operation == "install":
            dialog.install_button.click()
        else:
            if operation == "update":
                from koma.core.upscale.runtime import CliUpdate

                model = surface.store.cli_runtime.model
                dialog._cli_update = CliUpdate(model.revision, model)
                dialog._update_buttons()
                monkeypatch.setattr(dialog, "_confirm", lambda *_: True)
            dialog.update_button.click()
        task_id = dialog.task_id
        assert task_id is not None
        before = dialog.status.text()
        surface.tasks.event.emit(TaskEvent("foreign", None, "progress", "其他任务"))
        assert dialog.status.text() == before
        monkeypatch.setattr("koma.ui.upscale.confirm_cancel", lambda *_: True)
        dialog.cancel_button.click()
        assert not dialog.cancel_button.isEnabled()
        if not synchronous:
            cancelling = dialog.status.text()
            surface.tasks.event.emit(TaskEvent(task_id, None, "progress", "旧进度"))
            surface.tasks.finished.emit("foreign", OperationResult("succeeded"))
            assert dialog.status.text() == cancelling
            assert dialog.busy
            assert not dialog.install_button.isEnabled()
            surface.tasks.completed.add(task_id)
            surface.tasks.finished.emit(task_id, OperationResult("cancelled"))
        terminal = dialog.status.text()
        surface.tasks.event.emit(TaskEvent(task_id, None, "progress", "迟到进度"))
        assert dialog.status.text() == terminal
        assert dialog.task_id is None and not dialog.busy
        assert dialog.install_button.isEnabled()
        qt_application.processEvents()
        assert changes == ["changed"]
    finally:
        dialog.close()
        dialog.deleteLater()
        qt_application.processEvents()


def test_upscale_window_close_retains_files_until_cancelled_decode_finishes(
    upscale_surface, monkeypatch
):
    from koma.ui import upscale

    surface = upscale_surface
    _load_upscale(surface)
    assert surface.tasks.finish().status == "succeeded"
    window = surface.page.preview_windows[0]
    original = window.snapshot.pages[0].original_path
    result = window.snapshot.pages[0].result_path
    monkeypatch.setattr(
        upscale, "decode_image", lambda _path: pytest.fail("关闭后不应再解码")
    )
    window.close()
    assert original.exists() and result.exists()
    surface.pool.drain()
    assert not original.exists() and not result.exists()


def test_upscale_fast_selection_discards_old_decode_without_preloading_all_pages(
    upscale_surface, monkeypatch
):
    from PIL import Image
    from PySide6.QtGui import QImage

    from koma.ui import upscale

    surface = upscale_surface
    Image.new("RGB", (650, 6), (55, 55, 55)).save(surface.source / "001.png")
    _load_upscale(surface)
    assert surface.tasks.finish().status == "succeeded"
    window = surface.page.preview_windows[0]
    decoded = []

    def decode(path):
        decoded.append(path)
        return QImage(str(path)), False, ""

    monkeypatch.setattr(upscale, "decode_image", decode)
    monkeypatch.setattr(
        upscale, "decode_result_image", lambda path, _size: decode(path)
    )
    window.selector.setCurrentIndex(1)
    selected = window.snapshot.pages[1]
    surface.pool.drain()
    assert decoded == [selected.original_path, selected.result_path]
    assert window.surface.canvas.original.pixelColor(0, 0).red() == 55


@pytest.mark.parametrize(
    ("mode", "color", "expected"),
    [
        ("L", 73, (73, 73, 73, 255)),
        ("RGB", (17, 83, 149), (17, 83, 149, 255)),
        ("RGBA", (17, 83, 149, 201), (17, 83, 149, 201)),
    ],
)
def test_result_decoder_keeps_native_pixels_above_source_limit(
    tmp_path, monkeypatch, mode, color, expected
):
    pytest.importorskip("PySide6.QtGui")
    from PIL import Image

    from koma.core.upscale.engine import decode_page
    from koma.ui.preview import decode_result_image

    path = tmp_path / "result.png"
    # 奇数宽度覆盖 QImage 行对齐；超过一个编码块覆盖末行完整性。
    original = Image.new(mode, (145, 169), color)
    original.putpixel((144, 168), 29 if mode == "L" else (29,) * len(color))
    original.save(path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)

    image, animated, message = decode_result_image(path, (145, 169))

    assert not image.isNull(), message
    assert (image.width(), image.height()) == (145, 169)
    assert image.pixelColor(0, 0).getRgb() == expected
    assert image.pixelColor(144, 168).getRgb() == (
        (29, 29, 29, 29) if mode == "RGBA" else (29, 29, 29, 255)
    )
    assert not animated and not message
    assert decode_page(path).pixels is None


@pytest.mark.parametrize("damage", ["size", "corrupt", "not_png"])
def test_result_decoder_rejects_unverified_output(tmp_path, damage):
    pytest.importorskip("PySide6.QtGui")
    from PIL import Image

    from koma.ui.preview import decode_result_image

    path = tmp_path / "result.png"
    Image.new("RGB", (13, 17), "red").save(path)
    expected = (13, 17)
    if damage == "size":
        expected = (17, 13)
    elif damage == "corrupt":
        path.write_bytes(path.read_bytes()[:-12])
    else:
        Image.new("RGB", (13, 17)).save(path, format="JPEG")

    image, animated, message = decode_result_image(path, expected)

    assert image.isNull()
    assert not animated
    assert message
