"""与界面无关的任务、审核和结果契约。"""

import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from koma.core.results import ConversionResult


class TaskCancelled(Exception):  # noqa: N818 — 公共取消契约
    """任务已请求安全取消。"""


@dataclass(frozen=True)
class TaskEvent:
    task_id: str
    node_id: str | None
    kind: str
    message: str
    current: int = 0
    total: int | None = None
    payload: object | None = None


@dataclass(frozen=True)
class Issue:
    path: str | None
    message: str


@dataclass(frozen=True)
class PathChange:
    old_path: Path
    new_path: Path
    source_member: str | None = None
    new_member: str | None = None


@dataclass(frozen=True)
class OperationResult:
    status: str
    issues: tuple[Issue, ...] = ()
    path_changes: tuple[PathChange, ...] = ()
    report_paths: tuple[Path, ...] = ()
    published_paths: tuple[Path, ...] = ()
    stats: dict[str, int] = field(default_factory=dict)
    conversion_results: tuple[ConversionResult, ...] = ()


@dataclass(frozen=True)
class RunResult:
    status: str
    run_id: str
    output_path: Path | None
    report_path: Path
    recovery_path: Path | None = None
    issues: tuple[Issue, ...] = ()
    node_results: dict[str, OperationResult] = field(default_factory=dict)


@dataclass(frozen=True)
class ReviewDecision:
    action: str
    selected_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if self.action not in {"apply", "skip", "cancel"}:
            raise ValueError("无效的审核动作")


@dataclass(frozen=True)
class ReviewRequest:
    id: str
    node_id: str | None
    kind: str
    candidates: tuple
    groups: dict[str, tuple[str, ...]]
    message: str


class TaskControl:
    """审核先注册后通知；取消优先于尚未消费的审核答案。"""

    def __init__(self, task_id: str, emit: Callable[[TaskEvent], None]):
        self.task_id = task_id
        self._emit = emit
        self._cancel = threading.Event()
        self._condition = threading.Condition(threading.RLock())
        self._request: ReviewRequest | None = None
        self._answer: ReviewDecision | None = None
        self._committing = 0
        self._cancel_handlers: set[Callable[[], None]] = set()
        self.results: list[OperationResult] = []
        self._review_ids: set[str] = set()

    def cancel(self) -> None:
        with self._condition:
            self._cancel.set()
            self._condition.notify_all()
            for handler in self._cancel_handlers:
                handler()

    def checkpoint(self) -> None:
        with self._condition:
            if self._cancel.is_set() and not self._committing:
                raise TaskCancelled("已取消")

    def wait_retry(self, seconds: float) -> None:
        if self._cancel.wait(seconds):
            self.checkpoint()

    def request_review(self, request: ReviewRequest) -> ReviewDecision:
        with self._condition:
            self.checkpoint()
            if self._request is not None or request.id in self._review_ids:
                raise RuntimeError("已有待审核请求或重复请求 ID")
            self._review_ids.add(request.id)
            self._request = request
            self._answer = None
        try:
            self._emit(
                TaskEvent(
                    self.task_id,
                    request.node_id,
                    "review",
                    request.message,
                    payload=request,
                )
            )
            with self._condition:
                self._condition.wait_for(
                    lambda: self._cancel.is_set() or self._answer is not None
                )
                self.checkpoint()
                answer = self._answer
                if answer is None:
                    raise RuntimeError("审核答案缺失")
                if answer.action == "cancel":
                    self.cancel()
                    self.checkpoint()
                return answer
        finally:
            with self._condition:
                self._request = None
                self._answer = None

    def resolve_review(self, request_id: str, decision: ReviewDecision) -> None:
        with self._condition:
            if (
                self._request is None
                or self._request.id != request_id
                or self._answer is not None
                or self._cancel.is_set()
            ):
                raise ValueError("审核请求已过期、已回答或已取消")
            valid = {candidate.id for candidate in self._request.candidates}
            if not set(decision.selected_ids) <= valid:
                raise ValueError("审核包含未知候选 ID")
            self._answer = decision
            self._condition.notify_all()

    @contextmanager
    def interrupt_on_cancel(
        self, handler: Callable[[], None]
    ) -> Generator[None, None, None]:
        """注册不等待的中断动作；注销后不会再调用，注册前已取消则立即触发。"""
        try:
            with self._condition:
                self._cancel_handlers.add(handler)
                if self._cancel.is_set():
                    handler()
            yield
        finally:
            with self._condition:
                self._cancel_handlers.discard(handler)

    @contextmanager
    def commit_section(self) -> Generator[None, None, None]:
        with self._condition:
            self.checkpoint()
            self._committing += 1
        try:
            yield
        finally:
            with self._condition:
                self._committing -= 1
