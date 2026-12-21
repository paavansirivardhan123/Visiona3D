"""Explicit compute policy and bounded, same-frame model execution.

Parallel execution is opt-in. Three dedicated daemon workers service at most
one frame at a time; no historical frame backlog is retained. Backend results
are joined before dependent postprocessing can run. Closing invalidates an
in-flight result; Python cannot forcibly interrupt a blocked native model call.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import queue
import re
import threading
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class InferenceExecutionConfig:
    device: str = "cpu"
    cpu_threads: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.device, str) or not re.fullmatch(
            r"cpu|auto|cuda(?::\d+)?|mps", self.device
        ):
            raise ValueError("device must be cpu, auto, cuda, cuda:N, or mps")
        if self.cpu_threads is not None and (
            isinstance(self.cpu_threads, bool)
            or not isinstance(self.cpu_threads, int)
            or self.cpu_threads < 1
        ):
            raise ValueError("cpu_threads must be a positive integer or None")


def configure_inference(config: InferenceExecutionConfig) -> dict[str, Any]:
    """Resolve hardware and optionally cap Torch intra-op CPU threads.

    Invoke before model loading. Explicit unavailable accelerators fail rather
    than silently switching compute. ``auto`` alone permits a CPU fallback.
    No precision changes, weight loading, or network access occur here.
    """
    torch = importlib.import_module("torch")
    requested = config.device
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if requested == "auto":
        resolved = (
            "cuda:0" if torch.cuda.is_available()
            else "mps" if mps is not None and mps.is_available()
            else "cpu"
        )
    else:
        resolved = "cuda:0" if requested == "cuda" else requested
    if resolved.startswith("cuda"):
        index = int(resolved.split(":")[1])
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError(f"requested inference device {requested!r} is unavailable")
    elif resolved == "mps" and (mps is None or not mps.is_available()):
        raise RuntimeError("requested inference device 'mps' is unavailable")
    if config.cpu_threads is not None and torch.get_num_threads() != config.cpu_threads:
        torch.set_num_threads(config.cpu_threads)
    return {
        "requested_device": requested,
        "resolved_device": resolved,
        "cpu_threads": int(torch.get_num_threads()),
        "precision": "default-fp32",
    }


@dataclass
class BackendResult:
    value: Any = None
    error: Exception | None = None
    elapsed_ms: float = 0.0


@dataclass
class _Job:
    stage: str
    backend: Any
    image: np.ndarray
    done: threading.Event
    result: BackendResult | None = None


def _invoke(stage: str, backend: Any, image: np.ndarray) -> BackendResult:
    started = time.perf_counter()
    try:
        value = backend.predict(image) if backend is not None else None
        # Materialize generators inside the worker so errors and latency belong
        # to this frame's detector execution rather than the planner thread.
        if stage == "detector" and value is not None:
            value = list(value)
        return BackendResult(value=value, elapsed_ms=(time.perf_counter() - started) * 1000)
    except Exception as exc:
        return BackendResult(error=exc, elapsed_ms=(time.perf_counter() - started) * 1000)


class SameFrameExecutor:
    """Synchronous join with bounded optional model branch concurrency."""

    STAGES = ("seg", "depth", "detector")

    def __init__(self, parallel: bool = False) -> None:
        self.parallel = bool(parallel)
        self._flight = threading.Lock()
        self._lifecycle = threading.Lock()
        self._closed = threading.Event()
        self._queues: dict[str, queue.Queue] = {}
        self._threads: list[threading.Thread] = []

    def _start_workers(self) -> None:
        with self._lifecycle:
            if self._closed.is_set():
                raise RuntimeError("inference executor is closed")
            if self._threads:
                return
            for stage in self.STAGES:
                inbox = queue.Queue(maxsize=1)
                worker = threading.Thread(
                    target=self._worker, args=(inbox,),
                    name=f"visiona-inference-{stage}", daemon=True,
                )
                self._queues[stage] = inbox
                self._threads.append(worker)
                worker.start()

    def _worker(self, inbox: queue.Queue) -> None:
        while not self._closed.is_set():
            try:
                job = inbox.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                job.result = (BackendResult(error=RuntimeError("inference executor is closed"))
                              if self._closed.is_set() else _invoke(job.stage, job.backend, job.image))
            finally:
                job.done.set()
                inbox.task_done()

    def run(self, backends: dict[str, Any], image: np.ndarray) -> dict[str, BackendResult]:
        if not self._flight.acquire(blocking=False):
            raise RuntimeError("inference already has an in-flight frame")
        try:
            if self._closed.is_set():
                raise RuntimeError("inference executor is closed")
            if not self.parallel:
                results = {}
                for stage in self.STAGES:
                    if self._closed.is_set():
                        raise RuntimeError("inference executor closed during frame")
                    results[stage] = _invoke(stage, backends.get(stage), image)
            else:
                self._start_workers()
                # Own the snapshot for the lifetime of all three predictions;
                # capture may reuse its original array while models execute.
                snapshot = np.array(image, copy=True, order="C")
                snapshot.setflags(write=False)
                jobs = {
                    stage: _Job(stage, backends.get(stage), snapshot, threading.Event())
                    for stage in self.STAGES
                }
                for stage, job in jobs.items():
                    self._queues[stage].put_nowait(job)
                for job in jobs.values():
                    while not job.done.wait(0.05):
                        if self._closed.is_set():
                            raise RuntimeError("inference executor closed during frame")
                results = {stage: job.result for stage, job in jobs.items()}
            if self._closed.is_set():
                raise RuntimeError("inference executor closed during frame")
            return results
        finally:
            self._flight.release()

    def close(self) -> None:
        """Invalidate results immediately; workers exit when native calls return."""
        self._closed.set()


__all__ = ["InferenceExecutionConfig", "configure_inference", "SameFrameExecutor"]
