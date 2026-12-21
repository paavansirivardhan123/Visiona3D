"""Confirm fresh movement directions without retaining old movement commands.

This gate never changes a STOP into movement or averages steering headings.
It only withholds GUIDE until successive observations support its direction.
CAUTION remains immediate when fresh. It does not replace the runtime's
independent freshness watchdog or establish that a route is safe.
"""
from __future__ import annotations

from dataclasses import replace
import math
from numbers import Real
import time

from planning.guidance import Guidance


def _finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _category(heading: float) -> str:
    return "left" if heading < -10 else "right" if heading > 10 else "forward"


def _stop(current: Guidance, reason: str) -> Guidance:
    return replace(
        current, decision="STOP_UNCLEAR", heading_deg=0.0,
        lookahead_point_g=(0.0, 0.0, 0.0), distance_to_turn_m=0.0,
        reasons=[reason] + list(current.reasons),
    )


class GuidanceStabilizer:
    """Require distinct, fresh observations before releasing GUIDE.

    ``reset`` clears direction evidence while preserving the capture timestamp
    watermark. Construct a new instance for a new capture clock or session.
    Callers serialize ``filter`` and ``reset`` with their guidance safety lock.
    """

    def __init__(self, confirmations=2, max_age_s=1, heading_tolerance_deg=15):
        if isinstance(confirmations, bool) or not isinstance(confirmations, int) or not 1 <= confirmations <= 5:
            raise ValueError("confirmations must be an integer in [1, 5]")
        if not _finite_number(max_age_s) or max_age_s <= 0:
            raise ValueError("max_age_s must be finite and positive")
        if not _finite_number(heading_tolerance_deg) or not 0 <= heading_tolerance_deg <= 180:
            raise ValueError("heading_tolerance_deg must be finite and in [0, 180]")
        self.confirmations = confirmations
        self.max_age_s = float(max_age_s)
        self.heading_tolerance_deg = float(heading_tolerance_deg)
        self._last_capture_ts = None
        self.reset()

    def reset(self):
        self._pending_category = None
        self._anchor_heading = None
        self._previous_heading = None
        self._evidence_capture_ts = None
        self._count = 0

    def filter(self, guidance: Guidance, capture_ts, *, now=None) -> Guidance:
        moment = time.monotonic() if now is None else now
        fresh = (_finite_number(capture_ts) and _finite_number(moment)
                 and 0 <= moment - capture_ts < self.max_age_s)
        if guidance.decision in ("STOP_UNCLEAR", "STOP_BLOCKED"):
            self.reset()
            if fresh and (self._last_capture_ts is None or capture_ts > self._last_capture_ts):
                self._last_capture_ts = float(capture_ts)
            return guidance
        if guidance.decision not in ("GUIDE", "CAUTION"):
            self.reset()
            return _stop(guidance, "invalid movement decision")
        if not fresh:
            self.reset()
            return _stop(guidance, "movement guidance expired or has invalid capture time")
        capture_ts = float(capture_ts)
        if self._last_capture_ts is not None and capture_ts <= self._last_capture_ts:
            self.reset()
            return _stop(guidance, "movement guidance capture timestamp did not increase")
        self._last_capture_ts = capture_ts
        heading = guidance.heading_deg
        if not _finite_number(heading) or not -180 <= heading <= 180:
            self.reset()
            return _stop(guidance, "movement guidance heading is invalid")
        if guidance.decision == "CAUTION":
            self.reset()
            return guidance

        if (self._evidence_capture_ts is not None
                and (moment - self._evidence_capture_ts >= self.max_age_s
                     or capture_ts - self._evidence_capture_ts >= self.max_age_s)):
            self.reset()
        category = _category(heading)
        consistent = (category == self._pending_category
                      and abs(heading - self._anchor_heading) <= self.heading_tolerance_deg
                      and abs(heading - self._previous_heading) <= self.heading_tolerance_deg)
        if not consistent:
            self.reset()
            self._pending_category = category
            self._anchor_heading = heading
        self._count = min(self.confirmations, self._count + 1)
        self._previous_heading = heading
        self._evidence_capture_ts = capture_ts
        if self._count >= self.confirmations:
            self._anchor_heading = heading
            return guidance
        return _stop(guidance, "confirming movement direction")


__all__ = ["GuidanceStabilizer"]
