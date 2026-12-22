"""应用唯一串行文件任务队列；审核答案不经过 worker 事件循环。"""

import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot

from koma.core.task import (
    Issue,
    OperationResult,
    ReviewDecision,
    RunResult,
    TaskCancelled,
    TaskControl,
    TaskEvent,
)

Work = Callable[[TaskControl, Callable[[TaskEvent], None]], OperationResult | RunResult]
TERMINAL = {"succeeded", "partial", "failed", "cancelled"}


@dataclass
class TaskRecord:
    id: str
    work: Work
    control: TaskControl
    title: str
    node_id: str | None = None
    message: str = "已排队"
    result: OperationResult | RunResult | None = None

    started_at: datetime | None = None
    finished_at: datetime | None = None
    started_monotonic: float | None = None
    finished_monotonic: float | None = None
    show_in_tasks: bool = False

    @property
    def elapsed_seconds(self) -> int:
        if self.started_monotonic is None:
            return 0
        end = self.finished_monotonic
        if end is None:
            end = time.monotonic()
        return int(end - self.started_monotonic)


class _Worker(QObject):
    event = Signal(object)
    finished = Signal(str, object)

    @Slot(object)
    def execute(self, record: TaskRecord) -> None:
        try:
            record.control.checkpoint()
            result = record.work(record.control, self.event.emit)
            # 已发布的结果和取消收尾时的真实错误都不能被晚到的取消覆盖。
            if (
                isinstance(result, OperationResult)
                and result.status == "succeeded"
                and not result.published_paths
            ):
                record.control.checkpoint()
        except TaskCancelled:
            committed = record.control.results
            stats = {}
            for part in committed:
                for key, value in part.stats.items():
                    stats[key] = stats.get(key, 0) + value
            result = OperationResult(
                "cancelled",
                tuple(issue for part in committed for issue in part.issues),
                tuple(change for part in committed for change in part.path_changes),
                tuple(path for part in committed for path in part.report_paths),
                tuple(path for part in committed for path in part.published_paths),
                stats,
                conversion_results=tuple(
                    converted
                    for part in committed
                    for converted in part.conversion_results
                ),
            )
        except Exception as error:
            result = OperationResult("failed", (Issue(None, str(error)),))
        self.finished.emit(record.id, result)


class TaskManager(QObject):
    event = Signal(object)
    changed = Signal()
    finished = Signal(str, object)
    shutdown_finished = Signal()
    _dispatch = Signal(object)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.records: dict[str, TaskRecord] = {}
        self._queue = deque()
        self._active: str | None = None
        self._closing = False
        self._thread = QThread(self)
        self._worker = _Worker()
        self._worker.moveToThread(self._thread)
        self._dispatch.connect(self._worker.execute, Qt.ConnectionType.QueuedConnection)
        self._worker.event.connect(self._receive, Qt.ConnectionType.QueuedConnection)
        self._worker.finished.connect(
            self._complete, Qt.ConnectionType.QueuedConnection
        )
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self.shutdown_finished)
        self._thread.start()

    def submit(
        self, work: Work, *, title: str = "文件任务", show_in_tasks: bool = False
    ) -> str:
        if self._closing:
            raise RuntimeError("应用正在退出，不能提交新任务")
        task_id = uuid.uuid4().hex
        control = TaskControl(task_id, self._worker.event.emit)
        record = TaskRecord(task_id, work, control, title, show_in_tasks=show_in_tasks)
        self.records[task_id] = record
        self._queue.append(task_id)
        self._state(record, "queued", "已排队")
        self._next()
        return task_id

    def _state(self, record: TaskRecord, state: str, message: str) -> None:
        record.state = state
        record.message = message
        if state == "running" and record.started_at is None:
            record.started_at = datetime.now().astimezone()
            record.started_monotonic = time.monotonic()
        if state in TERMINAL and record.finished_at is None:
            record.finished_at = datetime.now().astimezone()
            record.finished_monotonic = time.monotonic()
        self.event.emit(
            TaskEvent(record.id, record.node_id, "state", message, payload=state)
        )
        self.changed.emit()

    def _next(self) -> None:
        if self._active is not None:
            return
        while self._queue:
            task_id = self._queue.popleft()
            record = self.records[task_id]
            if record.state != "queued":
                continue
            self._active = task_id
            self._state(record, "running", "正在运行")
            self._dispatch.emit(record)
            return
        if self._closing:
            self._thread.quit()

    def cancel(self, task_id: str) -> None:
        record = self.records[task_id]
        if record.state in TERMINAL:
            return
        record.control.cancel()
        if record.state == "queued":
            self._finalize(record, OperationResult("cancelled"))
            self._next()
        else:
            self._state(record, "cancelling", "正在取消，请稍等片刻……")

    def answer_review(
        self, task_id: str, request_id: str, decision: ReviewDecision
    ) -> None:
        record = self.records[task_id]
        record.control.resolve_review(request_id, decision)
        if decision.action == "cancel":
            self.cancel(task_id)
        else:
            self._state(record, "running", "继续运行")

    def has_pending_tasks(self) -> bool:
        return any(record.state not in TERMINAL for record in self.records.values())

    def shutdown(self) -> None:
        if self.has_pending_tasks():
            raise RuntimeError("还有任务未结束，请稍候再退出")
        self._closing = True
        self._thread.quit()

    @Slot(object)
    def _receive(self, event: TaskEvent) -> None:
        record = self.records.get(event.task_id)
        if record is None or record.state in TERMINAL:
            return
        if event.kind == "review" and record.state == "cancelling":
            return
        record.node_id = event.node_id
        if event.kind == "review" and record.state != "cancelling":
            self._state(record, "waiting_review", event.message)
        record.message = event.message
        self.event.emit(event)
        self.changed.emit()

    def _finalize(
        self, record: TaskRecord, result: OperationResult | RunResult
    ) -> None:
        record.result = result
        self._state(record, result.status, result.status)
        self.event.emit(
            TaskEvent(
                record.id, record.node_id, "result", result.status, payload=result
            )
        )
        self.finished.emit(record.id, result)

    @Slot(str, object)
    def _complete(self, task_id: str, result: OperationResult | RunResult) -> None:
        record = self.records[task_id]
        self._finalize(record, result)
        self._active = None
        self._next()
