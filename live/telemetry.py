"""Bounded optional output worker. Storage/export failure cannot block STOP."""
from __future__ import annotations

import queue
import threading
import math
from typing import Callable


class OptionalOutputWorker:
    def __init__(self, on_error: Callable[[str], None], capacity: int = 2) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 256:
            raise ValueError("optional output capacity must be in [1, 256]")
        self._queue: queue.Queue = queue.Queue(maxsize=capacity)
        self._closed = False
        self._lock = threading.Lock()
        self._on_error = on_error
        self._finalizer: Callable[[], None] | None = None
        self.dropped = 0
        self.failed = 0
        self.reporter_failures = 0
        self._thread = threading.Thread(target=self._run, name="optional-outputs", daemon=True)
        self._thread.start()

    def submit(self, job: Callable[[], None]) -> bool:
        with self._lock:
            if self._closed:
                return False
            try:
                self._queue.put_nowait(job)
                return True
            except queue.Full:
                self.dropped += 1
                return False

    def _run(self) -> None:
        while True:
            try:
                job = self._queue.get(timeout=0.05)
            except queue.Empty:
                with self._lock:
                    if self._closed:
                        break
                continue
            try:
                job()
            except Exception as exc:  # optional storage/export boundary
                self._report_error(exc)
            finally:
                self._queue.task_done()
        if self._finalizer is not None:
            try:
                self._finalizer()
            except Exception as exc:
                self._report_error(exc)

    def _report_error(self, exc: Exception) -> None:
        self.failed += 1
        try:
            self._on_error(f"optional output: {type(exc).__name__}: {exc}")
        except Exception:
            # Error reporting is also optional and cannot kill the owner of
            # queued exports or prevent its database finalizer from running.
            self.reporter_failures += 1

    def close(self, finalizer: Callable[[], None] | None = None, timeout_s: float = 2.0) -> None:
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("close timeout must be finite and non-negative")
        with self._lock:
            if self._closed:
                return
            self._closed = True
            # The closed worker drains its bounded queue, then owns finalizing
            # storage. No blocking sentinel put and no dropped final frames.
            # A hung native job may outlive this bounded join as a daemon.
            self._finalizer = finalizer
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=timeout_s)
