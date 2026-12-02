from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("policy_value", ["review", "auto"])
def test_scan_policy_select_controls_review_and_automatic_cleanup(
    tmp_path, global_config, monkeypatch, policy_value
):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication, QComboBox

    from koma.core.task import OperationResult, ReviewDecision, TaskControl
    from koma.ui.pages.scan import ScanPage

    application = QApplication.instance() or QApplication([])
    root = tmp_path / "input"
    root.mkdir()

    class Signal:
        def connect(self, _callback):
            pass

    class Tasks:
        finished = Signal()
        event = Signal()

        def submit(self, work, *, title):
            self.work = work
            return "task-id"

    candidates = (SimpleNamespace(id="first"), SimpleNamespace(id="second"))
    plan = SimpleNamespace(candidates=candidates)
    applied = []

    class Service:
        def __init__(self, _config, _control, _emit):
            pass

        def analyze_clean(self, _root, _options, _workspace):
            return plan

        def apply_clean(self, _plan, decision):
            applied.append(decision)
            return OperationResult(
                "succeeded", stats={"removed": len(decision.selected_ids)}
            )

    monkeypatch.setattr("koma.ui.pages.scan.OperationService", Service)
    tasks = Tasks()
    page = ScanPage(global_config, tasks)
    try:
        page.input.setText(str(root))
        policy = page.options.controls["cleanup_policy"]
        assert isinstance(policy, QComboBox) and not policy.isEditable()
        assert policy.currentData() == "review"
        policy.setCurrentIndex(policy.findData(policy_value))
        assert page.options.value().cleanup_policy == policy_value
        page.run()

        control = TaskControl("task-id", lambda _event: None)
        with (
            patch.object(
                control,
                "request_review",
                return_value=ReviewDecision("apply", ("first",)),
            ) as review,
            patch("koma.ui.pages.scan.logger.info") as log_info,
        ):
            result = tasks.work(control, lambda _event: None)

        assert result.status == "succeeded"
        if policy_value == "auto":
            review.assert_not_called()
            assert applied[0].selected_ids == ("first", "second")
            assert result.stats["removed"] == 2
            assert log_info.call_args.args == (
                "自动清理结果：%s",
                "完成：清理/删除 2 项",
            )
        else:
            review.assert_called_once()
            assert review.call_args.args[0].candidates == candidates
            assert applied[0].selected_ids == ("first",)
            assert result.stats["removed"] == 1
            log_info.assert_not_called()
    finally:
        page.close()
        application.processEvents()
