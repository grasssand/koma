"""任务审核的响应/取消竞态，不依赖 GUI。"""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from koma.core.task import ReviewDecision, ReviewRequest, TaskCancelled, TaskControl


def request():
    return ReviewRequest(
        "review", None, "cleanup", (SimpleNamespace(id="one"),), {}, "审核"
    )


def test_immediate_answer_is_not_lost():
    control = None

    def emit(event):
        control.resolve_review(event.payload.id, ReviewDecision("apply", ("one",)))
        with pytest.raises(ValueError):
            control.resolve_review(event.payload.id, ReviewDecision("skip"))

    control = TaskControl("task", emit)
    assert control.request_review(request()).selected_ids == ("one",)
    with pytest.raises(ValueError):
        control.resolve_review("review", ReviewDecision("skip"))
    with pytest.raises(RuntimeError):
        control.request_review(request())


def test_cancel_beats_answer_before_consumption():
    control = None

    def emit(event):
        control.resolve_review(event.payload.id, ReviewDecision("apply", ("one",)))
        control.cancel()

    control = TaskControl("task", emit)
    with pytest.raises(TaskCancelled):
        control.request_review(request())


def test_cancel_wakes_waiting_worker():
    ready = threading.Event()
    control = TaskControl("task", lambda _: ready.set())
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(control.request_review, request())
        assert ready.wait(2)
        control.cancel()
        with pytest.raises(TaskCancelled):
            future.result(2)


def test_retry_wait_is_interruptible():
    control = TaskControl("task", lambda _: None)
    control.cancel()
    with pytest.raises(TaskCancelled):
        control.wait_retry(60)


def test_commit_arbitrates_cancel_without_late_exception():
    control = TaskControl("task", lambda _: None)
    with control.commit_section():
        control.cancel()
        control.checkpoint()
    with pytest.raises(TaskCancelled):
        control.checkpoint()
    with pytest.raises(TaskCancelled), control.commit_section():
        pytest.fail("不能在取消后发布")
