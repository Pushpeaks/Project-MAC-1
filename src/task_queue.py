"""Background job queue with embedded ThreadPool worker and optional Celery adapter."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from .event_bus import EventBus

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class JobRecord:
    job_id: str
    kind: str
    target: str
    backend: str
    status: str = "queued"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: str | None = None
    finished_at: str | None = None
    duration_ms: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TaskQueueManager:
    """Runs heavy OCR/sync jobs asynchronously with status polling & WebSocket events."""

    def __init__(
        self,
        backend: str = "thread",
        max_workers: int = 2,
        bus: EventBus | None = None,
        max_history: int = 50,
    ) -> None:
        self.backend = backend
        self.bus = bus
        self._executor = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="diff-worker")
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._order: deque[str] = deque(maxlen=max_history)

    def submit_local(self, kind: str, target: str, fn: Callable[[], dict[str, Any]]) -> JobRecord:
        job_id = str(uuid.uuid4())[:8]
        record = JobRecord(job_id=job_id, kind=kind, target=target, backend=self.backend)
        with self._lock:
            self._jobs[job_id] = record
            self._order.appendleft(job_id)

        if self.bus:
            self.bus.publish("job_queued", f"Queued {kind} job {job_id} for {target}", record.to_dict())

        def _runner() -> None:
            t0 = time.perf_counter()
            with self._lock:
                record.status = "running"
                record.started_at = datetime.now(timezone.utc).isoformat()
            if self.bus:
                self.bus.publish("job_running", f"Running {kind} job {job_id} ({target})", record.to_dict())
            try:
                out = fn()
                with self._lock:
                    record.status = "completed"
                    record.result = out
                    record.duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    record.finished_at = datetime.now(timezone.utc).isoformat()
                if self.bus:
                    self.bus.publish(
                        "job_completed",
                        f"Completed {kind} job {job_id} ({target}) in {record.duration_ms}ms",
                        record.to_dict(),
                    )
            except Exception as exc:
                logger.exception("Job %s (%s) failed", job_id, target)
                with self._lock:
                    record.status = "failed"
                    record.error = str(exc)
                    record.duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    record.finished_at = datetime.now(timezone.utc).isoformat()
                if self.bus:
                    self.bus.publish("job_failed", f"Job {job_id} failed: {exc}", record.to_dict())

        self._executor.submit(_runner)
        return record

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].to_dict() for jid in self._order if jid in self._jobs]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            return rec.to_dict() if rec else None

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
