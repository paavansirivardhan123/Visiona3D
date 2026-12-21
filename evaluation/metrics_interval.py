"""Prediction interval metrics, including zero bounds and unbounded one-sided intervals.

Coverage includes valid one-sided intervals. Their widths and interval scores are infinite;
finite_width_count makes that distinction explicit rather than silently dropping them.
"""
from __future__ import annotations

from typing import Any, Optional
import numpy as np

from core.config import RANGE_BIN_EDGES

_KEYS = ("coverage", "mean_width", "mean_rel_width", "coverage_gap", "interval_score")
_BIN_NAMES = ("0-2m", "2-4m", "4-6m", "6+m")


def _summary(gt, lo, hi, nominal):
    if not len(gt):
        return {**dict.fromkeys(_KEYS, float("nan")), "count": 0, "finite_width_count": 0,
                "one_sided_count": 0}
    inside = (gt >= lo) & (gt <= hi)
    width = hi - lo
    penalty = (2.0 / (1.0 - nominal)) * (np.maximum(lo - gt, 0) + np.maximum(gt - hi, 0))
    coverage = float(inside.mean())
    return {"coverage": coverage, "mean_width": float(width.mean()),
            "mean_rel_width": float((width / gt).mean()), "coverage_gap": coverage - nominal,
            "interval_score": float((width + penalty).mean()), "count": int(len(gt)),
            "finite_width_count": int(np.isfinite(width).sum()),
            "one_sided_count": int((~np.isfinite(lo) | ~np.isfinite(hi)).sum())}


def compute_interval_metrics(
    gt: np.ndarray,
    pred_lo: np.ndarray,
    pred_hi: np.ndarray,
    nominal_coverage: float = 0.95,
    valid_mask: Optional[np.ndarray] = None,
    depths: Optional[np.ndarray] = None,
    tags: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compute inclusive coverage, width and Gneiting-Raftery scores.

    Truth must be finite and positive; bounds must be non-NaN and ordered. Zero
    lower bounds and an infinite upper/lower endpoint are valid. Invalid samples
    are counted even when a caller supplies a validity mask. Shapes must match.
    Tags may be scalar frame tags or arrays matching gt. Per-tag summaries group
    each tag's values; they use the same validated observations as the total.
    """
    if not np.isfinite(nominal_coverage) or not 0 < nominal_coverage < 1:
        raise ValueError("nominal_coverage must be between 0 and 1")
    truth = np.asarray(gt, dtype=np.float64)
    shape = truth.shape

    def matching(value, name, dtype=np.float64):
        arr = np.asarray(value, dtype=dtype)
        if arr.shape != shape:
            raise ValueError(f"{name} shape {arr.shape} must match ground truth {shape}")
        return arr.ravel()

    gt_arr = truth.ravel()
    lo, hi = matching(pred_lo, "pred_lo"), matching(pred_hi, "pred_hi")
    selected = np.ones(gt_arr.size, bool) if valid_mask is None else matching(valid_mask, "valid_mask", bool)
    truth_ok = np.isfinite(gt_arr) & (gt_arr > 0)
    interval_ok = ~np.isnan(lo) & ~np.isnan(hi) & (lo <= hi) & (lo != np.inf) & (hi != -np.inf)
    valid = selected & truth_ok & interval_ok
    result = _summary(gt_arr[valid], lo[valid], hi[valid], nominal_coverage)
    result.update(input_count=int(gt_arr.size), excluded_count=int((~selected).sum()),
                  invalid_count=int((selected & ~valid).sum()),
                  invalid_truth_count=int((selected & ~truth_ok).sum()),
                  invalid_interval_count=int((selected & ~interval_ok).sum()))
    result["per_bin"] = {}
    if depths is not None:
        ranges = matching(depths, "depths")
        for i, name in enumerate(_BIN_NAMES):
            mask = valid & np.isfinite(ranges) & (ranges >= RANGE_BIN_EDGES[i])
            if i < 3:
                mask &= ranges < RANGE_BIN_EDGES[i + 1]
            result["per_bin"][name] = _summary(gt_arr[mask], lo[mask], hi[mask], nominal_coverage)
    result["per_tag"] = {}
    for key, values in (tags or {}).items():
        raw = np.asarray(values)
        tag_values = np.full(gt_arr.size, raw.item(), dtype=object) if raw.ndim == 0 else matching(values, f"tag {key}", object)
        result["per_tag"][key] = {}
        for value in sorted(set(str(v) for v in tag_values[valid])):
            mask = valid & (tag_values.astype(str) == value)
            result["per_tag"][key][value] = _summary(gt_arr[mask], lo[mask], hi[mask], nominal_coverage)
    return result


def _empty_interval_metrics() -> dict[str, Any]:
    empty = _summary(np.array([]), np.array([]), np.array([]), 0.95)
    return {**empty, "input_count": 0, "excluded_count": 0, "invalid_count": 0,
            "invalid_truth_count": 0, "invalid_interval_count": 0,
            "per_bin": {name: dict(empty) for name in _BIN_NAMES}, "per_tag": {}}


def _aggregate_summaries(items):
    result = {}
    for key in _KEYS:
        pairs = [(m[key], m.get("count", 1)) for m in items if not np.isnan(m[key]) and m.get("count", 1) > 0]
        total = sum(n for _, n in pairs)
        result[key] = float(sum(v * n for v, n in pairs) / total) if total else float("nan")
    for key in ("count", "finite_width_count", "one_sided_count", "input_count", "excluded_count",
                "invalid_count", "invalid_truth_count", "invalid_interval_count"):
        result[key] = sum(m.get(key, 0) for m in items)
    return result


def aggregate_interval_metrics(frame_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate observations by sample count, retaining infinite width/score values."""
    if not frame_metrics:
        return _empty_interval_metrics()
    result = _aggregate_summaries(frame_metrics)
    result["per_bin"] = {name: _aggregate_summaries([m["per_bin"][name] for m in frame_metrics
                                                  if name in m.get("per_bin", {})]) for name in _BIN_NAMES}
    result["per_tag"] = {}
    tag_keys = set().union(*(m.get("per_tag", {}).keys() for m in frame_metrics))
    for key in tag_keys:
        values = set().union(*(m.get("per_tag", {}).get(key, {}).keys() for m in frame_metrics))
        result["per_tag"][key] = {value: _aggregate_summaries([m["per_tag"][key][value] for m in frame_metrics
                                                            if value in m.get("per_tag", {}).get(key, {})]) for value in values}
    return result
