"""Small, independent safety primitives; no camera, models, storage or GUI."""
from __future__ import annotations

import math
import threading
import time
from typing import Callable

from planning.guidance import Guidance


def stop_guidance(reason: str, *, blocked: bool = False) -> Guidance:
    return Guidance(
        decision="STOP_BLOCKED" if blocked else "STOP_UNCLEAR",
        heading_deg=0.0, lookahead_point_g=(0.0, 0.0, 0.0),
        distance_to_turn_m=0.0, left_clearance_m=0.0, right_clearance_m=0.0,
        nearest_obstacle={"label": "unknown", "distance_nominal_m": math.nan, "bearing_deg": 0.0},
        reasons=[reason], abstain_features={},
    )


class GuidanceWatchdog:
    """Expire movement permission independently of a blocked inference worker.

    Only an accepted, fresh result may renew the deadline. Stopping states
    explicitly disarm it; capture activity alone cannot renew permission.
    """

    def __init__(self, on_expire: Callable[[], None], max_age_s: float) -> None:
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("max_age_s must be finite and positive")
        self.max_age_s = float(max_age_s)
        self.on_expire = on_expire
        self._lock = threading.Lock()
        self._deadline: float | None = None
        self._closed = threading.Event()
        self._thread: threading.Thread | None = None

    def renew(self, capture_ts: float, *, now: float | None = None) -> bool:
        moment = time.monotonic() if now is None else float(now)
        deadline = float(capture_ts) + self.max_age_s
        if not math.isfinite(moment) or not math.isfinite(deadline) or capture_ts > moment or deadline <= moment:
            return False
        with self._lock:
            if self._closed.is_set():
                return False
            self._deadline = deadline
        return True

    def disarm(self) -> None:
        with self._lock:
            self._deadline = None

    def check(self, now: float | None = None) -> bool:
        moment = time.monotonic() if now is None else float(now)
        with self._lock:
            expired = not self._closed.is_set() and self._deadline is not None and moment >= self._deadline
            if expired:
                self._deadline = None
        if expired:
            self.on_expire()
        return expired

    def start(self) -> None:
        with self._lock:
            if self._closed.is_set() or self._thread is not None:
                return
            self._thread = threading.Thread(target=self._run, name="guidance-watchdog", daemon=True)
            # Serialize publication/start with close, which must never try to
            # join an allocated thread before it has actually been started.
            self._thread.start()

    def _run(self) -> None:
        while not self._closed.wait(min(0.05, self.max_age_s / 4)):
            self.check()

    def close(self) -> None:
        with self._lock:
            self._closed.set()
            self._deadline = None
            thread = self._thread
        if thread is not None and thread.ident is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
