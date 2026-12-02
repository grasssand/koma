from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from PIL import Image

from koma.core.task import TaskControl


@pytest.fixture
def qt_application(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication([])
    yield application
    application.processEvents()


@pytest.fixture
def bind_ui(global_config, qt_application, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from koma.ui.pages import bind

    tasks = SimpleNamespace(
        event=Mock(), finished=Mock(), submit=Mock(return_value="bind-task")
    )
    warning = Mock()
    question = Mock(return_value=QMessageBox.StandardButton.No)
    opened = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    monkeypatch.setattr(QMessageBox, "question", question)
    monkeypatch.setattr(bind, "open_path", opened)
    page = bind.BindPage(global_config, tasks)
    yield SimpleNamespace(
        page=page, tasks=tasks, warning=warning, question=question, opened=opened
    )
    page.close()
    page.deleteLater()
    qt_application.processEvents()


def _image(path):
    Image.new("RGB", (3, 2), "red").save(path)
    return path.read_bytes()


def _complete(ui):
    work = ui.tasks.submit.call_args.args[0]
    result = work(TaskControl("bind-task", lambda _: None), lambda _: None)
    ui.page._finished("bind-task", result)
    return result


@pytest.mark.parametrize("occupied_kind", ["directory", "file"])
def test_default_output_preserves_existing_paths_and_numbers_repeated_runs(
    tmp_path, bind_ui, occupied_kind
):
    source = tmp_path / "comic.png"
    original = _image(source)
    base = tmp_path / "(合集) comic"
    retained = base
    if occupied_kind == "directory":
        base.mkdir()
        retained = base / "retained.txt"
    retained.write_bytes(b"existing")
    ui = bind_ui
    page = ui.page
    page.inputs.add_paths([source])
    assert Path(page.output.text()) == tmp_path / "(合集) comic (2)"
    assert not Path(page.output.text()).exists()

    for index in (2, 3):
        page.start.click()
        target = tmp_path / f"(合集) comic ({index})"
        assert Path(page.output.text()) == target
        assert target.is_dir()
        result = _complete(ui)
        assert result.status == "succeeded", result.issues
        assert (target / "000.png").read_bytes() == original
        assert {change.new_path.parent for change in result.path_changes} == {target}
        page.open_output.click()
        ui.opened.assert_called_with(str(target))
        (target / "000.png").write_bytes(b"previous result")

    assert ui.tasks.submit.call_count == 2
    ui.warning.assert_not_called()
    ui.question.assert_not_called()
    assert retained.read_bytes() == b"existing"
    assert (
        tmp_path / "(合集) comic (2)" / "000.png"
    ).read_bytes() == b"previous result"
    assert source.read_bytes() == original
    assert not (tmp_path / "(合集) comic (2) (2)").exists()


@pytest.mark.parametrize("occupied_kind", ["directory", "file"])
def test_default_output_rechecks_suggestion_before_submission(
    tmp_path, bind_ui, occupied_kind
):
    source = tmp_path / "comic.png"
    original = _image(source)
    page = bind_ui.page
    page.inputs.add_paths([source])
    suggestion = Path(page.output.text())
    retained = suggestion
    if occupied_kind == "directory":
        suggestion.mkdir()
        retained = suggestion / "retained.txt"
    retained.write_bytes(b"late arrival")

    page.start.click()

    target = tmp_path / "(合集) comic (2)"
    assert Path(page.output.text()) == target
    assert target.is_dir()
    result = _complete(bind_ui)
    assert result.status == "succeeded", result.issues
    assert (target / "000.png").read_bytes() == original
    assert retained.read_bytes() == b"late arrival"
    bind_ui.warning.assert_not_called()
    bind_ui.question.assert_not_called()


def test_default_output_reservation_handles_creation_race(
    tmp_path, bind_ui, monkeypatch
):
    source = tmp_path / "comic.png"
    original = _image(source)
    page = bind_ui.page
    page.inputs.add_paths([source])
    base = Path(page.output.text())
    mkdir = Path.mkdir
    occupied = False

    def reserve_elsewhere(path, *args, **kwargs):
        nonlocal occupied
        if path == base and not occupied:
            occupied = True
            mkdir(path, *args, **kwargs)
            (path / "retained.txt").write_bytes(b"other task")
            raise FileExistsError(str(path))
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", reserve_elsewhere)
    page.start.click()

    target = tmp_path / "(合集) comic (2)"
    assert Path(page.output.text()) == target
    result = _complete(bind_ui)
    assert result.status == "succeeded", result.issues
    assert (target / "000.png").read_bytes() == original
    assert (base / "retained.txt").read_bytes() == b"other task"
    bind_ui.warning.assert_not_called()
    bind_ui.question.assert_not_called()


@pytest.mark.parametrize(
    ("source_name", "kind", "output_name"),
    [
        ("comic.v1.png", "image", "(合集) comic.v1"),
        ("comic.v1.cbz", "archive", "(合集) comic.v1"),
        ("comic.v1", "directory", "(合集) comic.v1"),
    ],
)
def test_default_output_names_images_archives_and_dotted_directories(
    tmp_path, bind_ui, source_name, kind, output_name
):
    source = tmp_path / source_name
    if kind == "directory":
        source.mkdir()
        original = _image(source / "page.png")
    elif kind == "archive":
        image = tmp_path / "page.png"
        original = _image(image)
        with ZipFile(source, "w") as archive:
            archive.write(image, "nested/page.png")
    else:
        original = _image(source)
    page = bind_ui.page
    page.inputs.add_paths([source])
    target = tmp_path / output_name
    assert Path(page.output.text()) == target

    page.start.click()

    result = _complete(bind_ui)
    assert result.status == "succeeded", result.issues
    assert (target / "000.png").read_bytes() == original
    assert Path(page.output.text()) == target
    bind_ui.warning.assert_not_called()


@pytest.mark.parametrize("manual_output", [False, True])
def test_output_follows_first_input_changes_unless_manually_overridden(
    tmp_path, bind_ui, manual_output
):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    _image(first)
    _image(second)
    (tmp_path / "(合集) first").mkdir()
    page = bind_ui.page
    page.inputs.add_paths([first, second])
    assert Path(page.output.text()) == tmp_path / "(合集) first (2)"
    custom = tmp_path / "custom"
    if manual_output:
        page.output.setText(str(custom))
    page.inputs.item(1).setSelected(True)

    page._move(-1)

    assert page.inputs.paths() == [second, first]
    assert Path(page.output.text()) == (
        custom if manual_output else tmp_path / "(合集) second"
    )
    page._remove()
    assert page.inputs.paths() == [first]
    assert Path(page.output.text()) == (
        custom if manual_output else tmp_path / "(合集) first (2)"
    )
    page._clear()
    assert page.output.text() == ""
    page.inputs.add_paths([second])
    assert Path(page.output.text()) == tmp_path / "(合集) second"


@pytest.mark.parametrize("accept", [False, True])
def test_custom_nonempty_output_keeps_confirmation_and_merges_unrelated_files(
    tmp_path, bind_ui, accept
):
    from PySide6.QtWidgets import QMessageBox

    source = tmp_path / "comic.png"
    original = _image(source)
    custom = tmp_path / "custom"
    custom.mkdir()
    retained = custom / "retained.txt"
    retained.write_bytes(b"existing")
    ui = bind_ui
    ui.question.return_value = (
        QMessageBox.StandardButton.Yes if accept else QMessageBox.StandardButton.No
    )
    page = ui.page
    page.inputs.add_paths([source])
    page.output.setText(str(custom))

    page.start.click()

    ui.question.assert_called_once()
    assert Path(page.output.text()) == custom
    if accept:
        result = _complete(ui)
        assert result.status == "succeeded", result.issues
        assert (custom / "000.png").read_bytes() == original
    else:
        ui.tasks.submit.assert_not_called()
        assert not (custom / "000.png").exists()
    assert retained.read_bytes() == b"existing"
    assert not (tmp_path / "custom (2)").exists()
    assert not (tmp_path / "(合集) comic").exists()
    ui.warning.assert_not_called()


def test_custom_output_still_rejects_a_file(tmp_path, bind_ui):
    source = tmp_path / "comic.png"
    _image(source)
    custom = tmp_path / "custom"
    custom.write_bytes(b"existing")
    page = bind_ui.page
    page.inputs.add_paths([source])
    page.output.setText(str(custom))

    page.start.click()

    bind_ui.tasks.submit.assert_not_called()
    bind_ui.warning.assert_called_once()
    assert custom.read_bytes() == b"existing"
    assert not (tmp_path / "custom (2)").exists()


def test_default_reservation_failure_does_not_submit_or_touch_existing_data(
    tmp_path, bind_ui, monkeypatch
):
    source = tmp_path / "comic.png"
    original = _image(source)
    base = tmp_path / "(合集) comic"
    base.mkdir()
    retained = base / "retained.txt"
    retained.write_bytes(b"existing")
    page = bind_ui.page
    page.inputs.add_paths([source])
    target = Path(page.output.text())
    mkdir = Path.mkdir

    def deny_reservation(path, *args, **kwargs):
        if path == target:
            raise PermissionError("output unavailable")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", deny_reservation)
    page.start.click()

    bind_ui.tasks.submit.assert_not_called()
    bind_ui.warning.assert_called_once()
    assert page.task_id is None
    assert page.start.isEnabled() and page.output.isEnabled()
    assert not target.exists()
    assert retained.read_bytes() == b"existing"
    assert source.read_bytes() == original


@pytest.mark.parametrize("new_content", [False, True])
def test_failed_submission_only_removes_new_empty_default_directory(
    tmp_path, bind_ui, new_content
):
    source = tmp_path / "comic.png"
    original = _image(source)
    base = tmp_path / "(合集) comic"
    base.mkdir()
    retained = base / "retained.txt"
    retained.write_bytes(b"existing")
    page = bind_ui.page
    page.inputs.add_paths([source])
    target = Path(page.output.text())

    def reject_submission(*_args, **_kwargs):
        assert target.is_dir()
        if new_content:
            (target / "arrived.txt").write_bytes(b"do not delete")
        raise RuntimeError("queue closing")

    bind_ui.tasks.submit.side_effect = reject_submission
    page.start.click()

    bind_ui.warning.assert_called_once()
    assert page.task_id is None
    assert page.start.isEnabled() and page.output.isEnabled()
    if new_content:
        assert (target / "arrived.txt").read_bytes() == b"do not delete"
    else:
        assert not target.exists()
    assert retained.read_bytes() == b"existing"
    assert source.read_bytes() == original


@pytest.mark.parametrize("nonempty", [False, True])
def test_failed_submission_does_not_remove_custom_directory(
    tmp_path, bind_ui, nonempty
):
    from PySide6.QtWidgets import QMessageBox

    source = tmp_path / "comic.png"
    _image(source)
    custom = tmp_path / "custom"
    custom.mkdir()
    if nonempty:
        (custom / "retained.txt").write_bytes(b"existing")
    ui = bind_ui
    ui.question.return_value = QMessageBox.StandardButton.Yes
    ui.tasks.submit.side_effect = RuntimeError("queue closing")
    page = ui.page
    page.inputs.add_paths([source])
    page.output.setText(str(custom))

    page.start.click()

    ui.warning.assert_called_once()
    assert custom.is_dir()
    if nonempty:
        assert (custom / "retained.txt").read_bytes() == b"existing"
    assert not (tmp_path / "(合集) comic").exists()
