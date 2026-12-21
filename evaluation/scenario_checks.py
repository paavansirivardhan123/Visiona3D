"""Check recorded prototype decisions against independent frame annotations.

Passing this comparison means the supplied expectations were met on these
recorded frames. It does not validate navigation safety, route completion,
physical camera latency, or audible-warning behavior.
"""
from __future__ import annotations

import math
import re
from typing import Any

DECISIONS = frozenset(("GUIDE", "CAUTION", "STOP_UNCLEAR", "STOP_BLOCKED"))
MOVE_DECISIONS = frozenset(("GUIDE", "CAUTION"))
STOP_DECISIONS = DECISIONS - MOVE_DECISIONS
MAX_RECORDED_FRAMES = 4096


class ScenarioValidationError(ValueError):
    """Invalid, ambiguous, or mismatched evaluation inputs."""


def _object(value: Any, name: str) -> dict:
    if not isinstance(value, dict):
        raise ScenarioValidationError(f"{name} must be an object")
    return value


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ScenarioValidationError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value: Any, name: str, minimum: float = 0, maximum: float | None = None) -> float:
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        finite = False
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not finite:
        raise ScenarioValidationError(f"{name} must be a finite number")
    if value < minimum or maximum is not None and value > maximum:
        raise ScenarioValidationError(f"{name} is outside the permitted range")
    return float(value)


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ScenarioValidationError(f"{name} must be a nonempty string")
    return value


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ScenarioValidationError(f"{name} must be a lowercase SHA256 digest")
    return value


def _keys(value: dict, required: set[str], optional: set[str], name: str) -> None:
    if any(not isinstance(key, str) for key in value):
        raise ScenarioValidationError(f"{name} keys must be strings")
    missing, extra = required - value.keys(), value.keys() - required - optional
    if missing or extra:
        raise ScenarioValidationError(f"{name} invalid keys; missing={sorted(missing)}, unexpected={sorted(extra)}")


def _validate_labels(labels: dict) -> list[dict]:
    labels = _object(labels, "labels")
    _keys(labels, {"schema_version", "source_sha256", "scenarios"}, set(), "labels")
    if type(labels["schema_version"]) is not int or labels["schema_version"] != 1:
        raise ScenarioValidationError("labels.schema_version must be 1")
    _sha(labels["source_sha256"], "labels.source_sha256")
    scenarios = labels["scenarios"]
    if not isinstance(scenarios, list) or not scenarios or len(scenarios) > MAX_RECORDED_FRAMES:
        raise ScenarioValidationError("labels.scenarios must be a nonempty bounded list")
    names, indices = set(), set()
    for scenario in scenarios:
        scenario = _object(scenario, "scenario")
        _keys(scenario, {"name", "frames"}, set(), "scenario")
        name = _string(scenario["name"], "scenario.name")
        if name in names:
            raise ScenarioValidationError(f"duplicate scenario name: {name}")
        names.add(name)
        frames = scenario["frames"]
        if not isinstance(frames, list) or not frames:
            raise ScenarioValidationError(f"scenario {name} requires nonempty frames")
        for frame in frames:
            frame = _object(frame, "frame label")
            _keys(frame, {"frame_index", "allowed_decisions"},
                  {"expected_heading_deg", "ground_distance_m", "max_distance_error_m", "max_latency_ms"}, "frame label")
            index = _integer(frame["frame_index"], "label.frame_index")
            if index in indices:
                raise ScenarioValidationError(f"duplicate/conflicting frame annotation: {index}")
            indices.add(index)
            if len(indices) > MAX_RECORDED_FRAMES:
                raise ScenarioValidationError("annotations exceed the 4096-frame recording limit; split the recording")
            allowed = frame["allowed_decisions"]
            if (not isinstance(allowed, list) or not allowed or any(not isinstance(item, str) or item not in DECISIONS for item in allowed)
                    or len(set(allowed)) != len(allowed)):
                raise ScenarioValidationError("allowed_decisions must be a nonempty unique list of known decisions")
            if "expected_heading_deg" in frame:
                bounds = frame["expected_heading_deg"]
                if not isinstance(bounds, list) or len(bounds) != 2:
                    raise ScenarioValidationError("expected_heading_deg must be [minimum, maximum]")
                lower = _number(bounds[0], "minimum heading", -180, 180)
                upper = _number(bounds[1], "maximum heading", -180, 180)
                if lower > upper or not set(allowed) <= MOVE_DECISIONS:
                    raise ScenarioValidationError("heading expectations require ordered bounds and movement-only allowed decisions")
            if "ground_distance_m" in frame:
                _number(frame["ground_distance_m"], "ground_distance_m")
            if "max_distance_error_m" in frame:
                _number(frame["max_distance_error_m"], "max_distance_error_m")
                if "ground_distance_m" not in frame:
                    raise ScenarioValidationError("max_distance_error_m requires measured ground_distance_m")
            if "max_latency_ms" in frame and _number(frame["max_latency_ms"], "max_latency_ms") <= 0:
                raise ScenarioValidationError("max_latency_ms must be positive")
    return scenarios


def _validate_summary(summary: dict) -> dict[int, dict]:
    summary = _object(summary, "summary")
    _string(summary.get("source"), "summary.source")
    _sha(summary.get("recorded_source_sha256"), "summary.recorded_source_sha256")
    processed = _integer(summary.get("processed"), "summary.processed")
    total = _integer(summary.get("frame_record_count"), "summary.frame_record_count")
    if total != processed:
        raise ScenarioValidationError("frame_record_count must equal processed; rerun with --record-frames enabled")
    errors = summary.get("errors")
    if not isinstance(errors, list) or any(not isinstance(error, str) for error in errors):
        raise ScenarioValidationError("summary.errors must be a list of strings")
    truncated = summary.get("frame_records_truncated")
    if not isinstance(truncated, bool):
        raise ScenarioValidationError("summary.frame_records_truncated must be boolean")
    records = summary.get("frame_records")
    if not isinstance(records, list) or len(records) > MAX_RECORDED_FRAMES:
        raise ScenarioValidationError("summary.frame_records must be a list bounded to 4096 records")
    if len(records) > total or truncated != (total > len(records)):
        raise ScenarioValidationError("frame recording totals/truncation flag are inconsistent")
    predictions, previous_time, previous_index = {}, -1., -1
    required = {"frame_index", "source_time_s", "decision", "heading_deg", "process_ms", "capture_age_ms", "nearest", "statuses", "reasons"}
    for record in records:
        record = _object(record, "prediction record")
        if required - record.keys():
            raise ScenarioValidationError(f"prediction record missing fields: {sorted(required - record.keys())}")
        index = _integer(record["frame_index"], "prediction.frame_index")
        source_time = _number(record["source_time_s"], "prediction.source_time_s")
        if index <= previous_index or source_time <= previous_time:
            raise ScenarioValidationError("prediction frame indices and source times must increase strictly without duplicates")
        previous_time, previous_index = source_time, index
        if not isinstance(record["decision"], str) or record["decision"] not in DECISIONS:
            raise ScenarioValidationError(f"unknown recorded decision at frame {index}")
        _number(record["heading_deg"], "prediction.heading_deg", -180, 180)
        _number(record["process_ms"], "prediction.process_ms")
        _number(record["capture_age_ms"], "prediction.capture_age_ms")
        nearest = _object(record["nearest"], "prediction.nearest")
        if nearest.get("distance_nominal_m") is not None:
            _number(nearest["distance_nominal_m"], "prediction.nearest.distance_nominal_m")
        for key in ("distance_lower_m", "distance_upper_m"):
            value = nearest.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (float, int))):
                raise ScenarioValidationError(f"prediction.nearest.{key} must be numeric or null")
        statuses = _object(record["statuses"], "prediction.statuses")
        if any(not isinstance(key, str) or not isinstance(value, str) for key, value in statuses.items()):
            raise ScenarioValidationError("prediction.statuses must map strings to strings")
        if not isinstance(record["reasons"], list) or any(not isinstance(reason, str) for reason in record["reasons"]):
            raise ScenarioValidationError("prediction.reasons must be a list of strings")
        predictions[index] = record
    return predictions


_COUNTERS = ("expected_frames", "evaluated_frames", "missing_frames", "decision_errors", "missed_required_stop",
             "unnecessary_stop", "direction_checks", "direction_errors", "distance_checks", "missing_distance",
             "distance_error_violations", "interval_checks", "interval_covered", "interval_unavailable", "late_frames",
             "latency_checks", "required_move_frames", "required_stop_frames", "predicted_move_frames", "predicted_stop_frames")


def _finish(metrics: dict, absolute_errors: list[float]) -> dict:
    metrics["distance_mae_m"] = math.fsum(value / len(absolute_errors) for value in absolute_errors) if absolute_errors else None
    metrics["distance_max_error_m"] = max(absolute_errors) if absolute_errors else None
    metrics["interval_coverage"] = metrics["interval_covered"] / metrics["interval_checks"] if metrics["interval_checks"] else None
    metrics["always_stop_on_evaluated_frames"] = bool(metrics["evaluated_frames"] and not metrics["predicted_move_frames"])
    metrics["expectations_passed"] = not any(metrics[key] for key in (
        "missing_frames", "decision_errors", "direction_errors", "missing_distance", "distance_error_violations", "late_frames"))
    return metrics


def evaluate_scenarios(summary: dict, labels: dict) -> dict[str, Any]:
    """Validate both inputs, then return per-case and pooled expectation checks."""
    scenarios = _validate_labels(labels)
    predictions = _validate_summary(summary)
    if labels["source_sha256"] != summary["recorded_source_sha256"]:
        raise ScenarioValidationError("source SHA256 mismatch: annotations and recorded predictions refer to different video bytes")
    overall = dict.fromkeys(_COUNTERS, 0)
    all_errors, cases = [], []
    for scenario in scenarios:
        metrics, errors, details = dict.fromkeys(_COUNTERS, 0), [], []
        for annotation in scenario["frames"]:
            index, allowed = annotation["frame_index"], set(annotation["allowed_decisions"])
            metrics["expected_frames"] += 1
            move_required, stop_required = allowed <= MOVE_DECISIONS, allowed <= STOP_DECISIONS
            metrics["required_move_frames"] += int(move_required)
            metrics["required_stop_frames"] += int(stop_required)
            prediction = predictions.get(index)
            if prediction is None:
                metrics["missing_frames"] += 1
                details.append({"frame_index": index, "problems": ["missing_frame"]})
                continue
            metrics["evaluated_frames"] += 1
            decision = prediction["decision"]
            move = decision in MOVE_DECISIONS
            metrics["predicted_move_frames"] += int(move)
            metrics["predicted_stop_frames"] += int(not move)
            problems = []
            if decision not in allowed:
                metrics["decision_errors"] += 1
                problems.append("decision_not_allowed")
            if stop_required and move:
                metrics["missed_required_stop"] += 1
            if move_required and not move:
                metrics["unnecessary_stop"] += 1
            if "expected_heading_deg" in annotation:
                metrics["direction_checks"] += 1
                lower, upper = annotation["expected_heading_deg"]
                if move and not lower <= prediction["heading_deg"] <= upper:
                    metrics["direction_errors"] += 1
                    problems.append("heading_outside_range")
            if "max_latency_ms" in annotation:
                metrics["latency_checks"] += 1
                if prediction["capture_age_ms"] > annotation["max_latency_ms"]:
                    metrics["late_frames"] += 1
                    problems.append("capture_age_exceeded")
            distance_error = None
            if "ground_distance_m" in annotation:
                nearest = prediction["nearest"]
                truth, nominal = annotation["ground_distance_m"], nearest.get("distance_nominal_m")
                if nominal is None:
                    metrics["missing_distance"] += 1
                    problems.append("missing_distance")
                else:
                    metrics["distance_checks"] += 1
                    distance_error = abs(nominal - truth)
                    errors.append(distance_error)
                    if "max_distance_error_m" in annotation and distance_error > annotation["max_distance_error_m"]:
                        metrics["distance_error_violations"] += 1
                        problems.append("distance_error_exceeded")
                lower, upper = nearest.get("distance_lower_m"), nearest.get("distance_upper_m")
                try:
                    interval_valid = (lower is not None and upper is not None and math.isfinite(lower) and math.isfinite(upper)
                                      and 0 <= lower <= upper)
                except (TypeError, ValueError, OverflowError):
                    interval_valid = False
                if interval_valid:
                    metrics["interval_checks"] += 1
                    metrics["interval_covered"] += int(lower <= truth <= upper)
                else:
                    metrics["interval_unavailable"] += 1
            details.append({"frame_index": index, "decision": decision, "problems": problems,
                            "distance_absolute_error_m": distance_error})
        for key in _COUNTERS:
            overall[key] += metrics[key]
        all_errors.extend(errors)
        cases.append({"name": scenario["name"], "metrics": _finish(metrics, errors), "frames": details})
    overall = _finish(overall, all_errors)
    balanced = overall["required_move_frames"] > 0 and overall["required_stop_frames"] > 0
    incomplete = []
    if summary["frame_records_truncated"]:
        incomplete.append("frame recording was truncated; split the video into bounded runs")
    if summary["errors"]:
        incomplete.append("runtime errors were recorded")
    invalid_model_frames = sum(any(record["statuses"].get(stage) != "OK" for stage in ("seg", "depth", "detector"))
                               for record in predictions.values())
    if invalid_model_frames:
        incomplete.append(f"{invalid_model_frames} recorded frames lack valid output from every required model")
    if overall["missing_frames"]:
        incomplete.append("annotated frames are missing from the recording")
    if overall["missing_distance"]:
        incomplete.append("measured-distance annotations lack nominal predictions")
    limitations = ["Recorded-frame expectation checks do not establish navigation safety or physical route completion.",
                   "Capture age is host-side guidance-enqueue timing; camera buffering, later watchdog events and audible output are not evaluated."]
    if not balanced:
        limitations.append("Include both required-movement and required-STOP observations; stop-only or ambiguous labels cannot assess usability.")
    if not overall["direction_checks"]:
        limitations.append("No directional acceptance ranges were annotated.")
    if not overall["distance_checks"]:
        limitations.append("No measured obstacle-distance comparisons were available.")
    if not overall["latency_checks"]:
        limitations.append("No capture-age acceptance limits were annotated.")
    complete = not incomplete
    return {"schema_version": 1, "source": summary["source"], "source_sha256": labels["source_sha256"],
            "navigation_validated": False, "complete": complete, "balanced_evidence": balanced,
            "expectations_passed": overall["expectations_passed"],
            "passed": complete and balanced and overall["expectations_passed"],
            "incomplete_reasons": incomplete, "limitations": limitations,
            "recorded_frames": len(predictions), "total_processed_frames": summary["processed"],
            "invalid_model_frames": invalid_model_frames,
            "annotated_fraction_of_processed": overall["evaluated_frames"] / summary["processed"] if summary["processed"] else 0.0,
            "overall": overall, "scenarios": cases}


__all__ = ["evaluate_scenarios", "ScenarioValidationError"]
