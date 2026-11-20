import pytest

from koma.core.operation_models import (
    BindOptions,
    CleanOptions,
    ConvertOptions,
    RenameOptions,
    validate_options,
)
from koma.core.operations import OperationService
from koma.core.task import TaskControl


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
