"""Bounded, thread-safe application timings; never used to authorize movement."""
from collections import defaultdict, deque
import math
import threading

import numpy as np


class RuntimeMetrics:
    def __init__(self, capacity=4096):
        if capacity < 1:
            raise ValueError("metrics capacity must be positive")
        self.capacity = capacity
        self._samples = defaultdict(lambda: deque(maxlen=capacity))
        self._counts = defaultdict(int)
        self._lock = threading.Lock()

    def record(self, name, milliseconds):
        value = float(milliseconds)
        if not math.isfinite(value) or value < 0:
            return
        with self._lock:
            self._samples[name].append(value)
            self._counts[name] += 1

    def snapshot(self):
        with self._lock:
            samples = {k: (list(v), self._counts[k]) for k, v in self._samples.items()}
        return {name: {
            "count": count, "retained": len(values),
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "mean_ms": float(np.mean(values)),
            "max_ms": float(max(values)),
        } for name, (values, count) in sorted(samples.items()) if values}
