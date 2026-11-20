import pytest

from koma.core.operation_models import (
    BindOptions,
    CleanOptions,
    ConvertOptions,
    RenameOptions,
    validate_options,
)
from koma.core.operations import OperationService
from koma.core.task import ReviewDecision, TaskCancelled, TaskControl


def test_service_snapshots_config(global_config, mock_image_processor):
    service = OperationService(
        global_config, TaskControl("one", lambda _: None), lambda _: None
    )
    global_config.extensions.convert.clear()
    assert ".png" in service.config.extensions.convert


@pytest.mark.parametrize(
    "options",
    [
        RenameOptions(start_index=True),
        ConvertOptions(quality=0),
        CleanOptions(pack_format="rar"),
        BindOptions(items=["../outside"]),
        CleanOptions(enable_custom_ad_scan=True),
    ],
)
def test_invalid_options_are_rejected(options):
    with pytest.raises(ValueError):
        validate_options(options)


def test_rename_returns_real_paths_and_external_report(
    tmp_path, global_config, mock_image_processor
):
    root = tmp_path / "input"
    root.mkdir()
    (root / "2.png").write_bytes(b"two")
    (root / "10.png").write_bytes(b"ten")
    service = OperationService(
        global_config, TaskControl("one", lambda _: None), lambda _: None
    )
    service.processor = mock_image_processor
    report = tmp_path / "reports"
    result = service.rename(root, RenameOptions(export_csv=True), report_dir=report)
    assert result.status == "succeeded"
    assert {
        (change.old_path.name, change.new_path.name) for change in result.path_changes
    } == {("2.png", "000.png"), ("10.png", "001.png")}
    assert all(path.parent == report for path in result.report_paths)
    assert not list(root.glob("*.csv"))


def test_cancel_cleanup_retains_committed_count(
    tmp_path, global_config, mock_image_processor, monkeypatch
):
    import koma.core.operations as operations

    root = tmp_path / "input"
    root.mkdir()
    (root / "one.url").write_text("one")
    (root / "two.url").write_text("two")
    workspace = tmp_path / "session"
    workspace.mkdir()
    control = TaskControl("clean", lambda _: None)
    service = OperationService(global_config, control, lambda _: None)
    service.processor = mock_image_processor
    plan = service.analyze_clean(root, CleanOptions(), workspace)
    original = operations.delete_owned_path

    def delete_and_cancel(path, owned):
        original(path, owned)
        control.cancel()

    monkeypatch.setattr(operations, "delete_owned_path", delete_and_cancel)
    with pytest.raises(TaskCancelled):
        service.apply_clean(
            plan,
            ReviewDecision(
                "apply", tuple(candidate.id for candidate in plan.candidates)
            ),
            owned_root=root,
        )
    assert control.results[-1].status == "cancelled"
    assert control.results[-1].stats["removed"] == 1
    assert not (root / "one.url").exists()
    assert (root / "two.url").read_text() == "two"


def test_protected_ancestor_is_reported_without_failed_operation(
    tmp_path, global_config
):
    from koma.core.selection import DuplicateCandidate, DuplicatePlan, path_stamp

    root = tmp_path / "work"
    parent = root / "parent"
    child = parent / "retained"
    child.mkdir(parents=True)
    candidates = tuple(
        DuplicateCandidate(
            value, path, ("group",), path_stamp(path), path.stat().st_mtime_ns, False
        )
        for value, path in (("parent", parent), ("child", child))
    )
    plan = DuplicatePlan(candidates, {"group": ("parent", "child")})
    service = OperationService(
        global_config, TaskControl("dedupe", lambda _: None), lambda _: None
    )
    result = service.apply_duplicates(
        plan, ReviewDecision("apply", ("parent",)), owned_root=root
    )
    assert result.status == "succeeded"
    assert result.stats == {"removed": 0, "blocked": 1}
    assert result.issues and child.is_dir()
