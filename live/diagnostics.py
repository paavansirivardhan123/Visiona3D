"""Bounded frame decisions for offline comparison with independent annotations."""
from collections import deque
from copy import deepcopy
import math
import threading


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class FrameDiagnostics:
    def __init__(self, capacity=4096):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 4096:
            raise ValueError("frame diagnostics capacity must be in [1, 4096]")
        self._records = deque(maxlen=capacity)
        self._count = 0
        self._lock = threading.Lock()

    def record(self, *, frame_index, source_time_s, guidance, process_ms, capture_age_ms, statuses):
        item = _plain({
            "frame_index": int(frame_index), "source_time_s": float(source_time_s),
            "decision": str(guidance.decision), "heading_deg": float(guidance.heading_deg),
            "process_ms": float(process_ms), "capture_age_ms": float(capture_age_ms),
            "nearest": dict(guidance.nearest_obstacle),
            "statuses": {str(k): str(v)[:256] for k, v in statuses.items()},
            "reasons": [str(v)[:256] for v in guidance.reasons[:16]],
        })
        with self._lock:
            self._records.append(item)
            self._count += 1

    def snapshot(self):
        with self._lock:
            return {"frame_record_count": self._count,
                    "frame_records_truncated": self._count > len(self._records),
                    "frame_records": deepcopy(list(self._records))}
