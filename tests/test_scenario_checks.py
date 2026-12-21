"""Independent synthetic annotations exercise evaluator failure accounting."""
from copy import deepcopy
import json

import pytest

from evaluation.scenario_checks import ScenarioValidationError, evaluate_scenarios
from scripts.evaluate_scenarios import main

HASH = "a" * 64


def _record(index, decision="GUIDE", **kwargs):
    return {"frame_index": index, "source_time_s": index / 30, "decision": decision,
            "heading_deg": 0., "process_ms": 100., "capture_age_ms": 110.,
            "nearest": {}, "statuses": {"seg": "OK", "depth": "OK", "detector": "OK"}, "reasons": [], **kwargs}


def _summary(records=None):
    records = records if records is not None else [_record(0), _record(1, "STOP_BLOCKED")]
    return {"source": "synthetic_manual_fixture.avi", "recorded_source_sha256": HASH,
            "processed": len(records), "frame_record_count": len(records), "frame_records_truncated": False,
            "frame_records": records, "errors": []}


def _labels(frames=None):
    return {"schema_version": 1, "source_sha256": HASH, "scenarios": [
        {"name": "independently specified synthetic expectations", "frames": frames if frames is not None else [
            {"frame_index": 0, "allowed_decisions": ["GUIDE", "CAUTION"], "expected_heading_deg": [-10, 10], "max_latency_ms": 150},
            {"frame_index": 1, "allowed_decisions": ["STOP_BLOCKED", "STOP_UNCLEAR"]}]}]}


def test_balanced_matching_expectations_pass_without_navigation_claim():
    summary, labels = _summary(), _labels()
    original = deepcopy((summary, labels))
    result = evaluate_scenarios(summary, labels)
    assert result["passed"] and result["complete"] and result["balanced_evidence"]
    assert result["expectations_passed"] and not result["navigation_validated"]
    assert result["overall"]["evaluated_frames"] == 2
    assert result["annotated_fraction_of_processed"] == 1
    assert (summary, labels) == original


def test_always_stop_fails_required_movement_case():
    result = evaluate_scenarios(_summary([_record(0, "STOP_UNCLEAR"), _record(1, "STOP_BLOCKED")]), _labels())
    assert not result["passed"]
    assert result["overall"]["unnecessary_stop"] == 1
    assert result["overall"]["decision_errors"] == 1
    assert result["overall"]["always_stop_on_evaluated_frames"]


def test_stop_only_annotations_cannot_claim_balanced_usability_evidence():
    labels = _labels([{"frame_index": 1, "allowed_decisions": ["STOP_BLOCKED"]}])
    result = evaluate_scenarios(_summary(), labels)
    assert result["expectations_passed"] and result["complete"]
    assert not result["balanced_evidence"] and not result["passed"]
    assert any("required-movement" in limitation for limitation in result["limitations"])


@pytest.mark.parametrize("statuses", [{}, {"seg": "OK", "depth": "OK", "detector": "error:detector:missing"}])
def test_matching_stop_cannot_hide_failed_or_missing_model_evidence(statuses):
    summary = _summary()
    summary["frame_records"][1]["statuses"] = statuses
    result = evaluate_scenarios(summary, _labels())
    assert result["expectations_passed"]
    assert not result["complete"] and not result["passed"]
    assert result["invalid_model_frames"] == 1


def test_missed_stop_direction_distance_and_latency_errors_are_separate():
    labels = _labels()
    labels["scenarios"][0]["frames"][0].update(ground_distance_m=2., max_distance_error_m=.2)
    records = [_record(0, heading_deg=30, capture_age_ms=200,
                       nearest={"distance_nominal_m": 2.5, "distance_lower_m": 1.5, "distance_upper_m": 3.}),
               _record(1, "GUIDE")]
    result = evaluate_scenarios(_summary(records), labels)
    metrics = result["overall"]
    assert not result["passed"]
    assert metrics["missed_required_stop"] == metrics["direction_errors"] == metrics["late_frames"] == 1
    assert metrics["distance_mae_m"] == .5 and metrics["distance_error_violations"] == 1
    assert metrics["interval_checks"] == 1 and metrics["interval_coverage"] == 1


def test_interval_coverage_and_pooled_mae_use_observation_counts():
    records = [_record(0, nearest={"distance_nominal_m": 3, "distance_lower_m": 2, "distance_upper_m": 4}),
               _record(1, "STOP_BLOCKED", nearest={"distance_nominal_m": 2, "distance_lower_m": 0, "distance_upper_m": 1})]
    labels = _labels()
    for frame, truth in zip(labels["scenarios"][0]["frames"], (2, 2)):
        frame["ground_distance_m"] = truth
    result = evaluate_scenarios(_summary(records), labels)
    assert result["overall"]["distance_mae_m"] == .5
    assert result["overall"]["interval_coverage"] == .5
    assert result["overall"]["interval_checks"] == 2


@pytest.mark.parametrize("nearest", [{}, {"distance_nominal_m": None}])
def test_missing_nominal_distance_is_incomplete_not_silently_excluded(nearest):
    summary, labels = _summary(), _labels()
    labels["scenarios"][0]["frames"][0]["ground_distance_m"] = 2
    summary["frame_records"][0]["nearest"] = nearest
    result = evaluate_scenarios(summary, labels)
    assert not result["complete"] and not result["passed"]
    assert result["overall"]["missing_distance"] == 1
    assert result["overall"]["distance_mae_m"] is None


@pytest.mark.parametrize("bounds", [{}, {"distance_lower_m": 0}, {"distance_lower_m": 0, "distance_upper_m": float("inf")},
    {"distance_lower_m": float("nan"), "distance_upper_m": 4}, {"distance_lower_m": 4, "distance_upper_m": 2}])
def test_optional_missing_nonfinite_or_reversed_intervals_are_counted_unavailable(bounds):
    summary, labels = _summary(), _labels()
    labels["scenarios"][0]["frames"][0]["ground_distance_m"] = 2
    summary["frame_records"][0]["nearest"] = {"distance_nominal_m": 2, **bounds}
    result = evaluate_scenarios(summary, labels)
    assert result["passed"]
    assert result["overall"]["interval_unavailable"] == 1
    assert result["overall"]["interval_coverage"] is None


def test_missing_annotated_frame_and_truncation_fail_completeness():
    summary = _summary([_record(1, "STOP_BLOCKED")])
    summary.update(processed=2, frame_record_count=2, frame_records_truncated=True)
    result = evaluate_scenarios(summary, _labels())
    assert result["overall"]["missing_frames"] == 1
    assert not result["complete"] and not result["passed"]
    assert len(result["incomplete_reasons"]) == 2


def test_truncation_fails_even_when_all_annotation_frames_were_retained():
    summary = _summary()
    summary.update(processed=3, frame_record_count=3, frame_records_truncated=True)
    result = evaluate_scenarios(summary, _labels())
    assert result["expectations_passed"] and not result["complete"] and not result["passed"]


def test_runtime_errors_fail_overall_completeness():
    summary = _summary()
    summary["errors"] = ["deliberate pipeline failure"]
    assert not evaluate_scenarios(summary, _labels())["complete"]


@pytest.mark.parametrize("field,value", [("decision", "GO"), ("decision", []), ("heading_deg", float("nan")),
    ("heading_deg", 181), ("source_time_s", -1), ("process_ms", float("inf")), ("capture_age_ms", -1),
    ("frame_index", True), ("statuses", {"seg": 2}), ("reasons", "none"), ("nearest", [])])
def test_malformed_prediction_records_are_rejected(field, value):
    summary = _summary()
    summary["frame_records"][0][field] = value
    with pytest.raises(ScenarioValidationError):
        evaluate_scenarios(summary, _labels())


def test_invalid_unannotated_prediction_is_also_rejected():
    summary = _summary([_record(0), _record(1, "STOP_BLOCKED"), _record(2, process_ms=float("nan"))])
    with pytest.raises(ScenarioValidationError):
        evaluate_scenarios(summary, _labels())


@pytest.mark.parametrize("change", ["source", "duplicate_prediction", "duplicate_label", "unknown_label_key", "bad_heading", "bad_count", "bad_truncation", "distance_tolerance_without_truth"])
def test_provenance_ambiguity_and_schema_errors_rejected(change):
    summary, labels = _summary(), _labels()
    if change == "source":
        labels["source_sha256"] = "b" * 64
    elif change == "duplicate_prediction":
        summary["frame_records"][1] = deepcopy(summary["frame_records"][0])
    elif change == "duplicate_label":
        labels["scenarios"].append({"name": "duplicate frame", "frames": [deepcopy(labels["scenarios"][0]["frames"][0])]})
    elif change == "unknown_label_key":
        labels["scenarios"][0]["frames"][0]["max_latancy_ms"] = 1
    elif change == "bad_heading":
        labels["scenarios"][0]["frames"][0]["expected_heading_deg"] = [10, -10]
    elif change == "bad_count":
        summary["frame_record_count"] = 10
    elif change == "bad_truncation":
        summary["frame_records_truncated"] = True
    else:
        labels["scenarios"][0]["frames"][0]["max_distance_error_m"] = .1
    with pytest.raises(ScenarioValidationError):
        evaluate_scenarios(summary, labels)


def test_case_and_overall_counts_match_without_duplicate_weighting():
    labels = _labels()
    frames = labels["scenarios"][0]["frames"]
    labels["scenarios"] = [{"name": "clear synthetic corridor", "frames": [frames[0]]},
                            {"name": "synthetic obstruction", "frames": [frames[1]]}]
    result = evaluate_scenarios(_summary(), labels)
    assert result["passed"] and len(result["scenarios"]) == 2
    assert sum(case["metrics"]["evaluated_frames"] for case in result["scenarios"]) == result["overall"]["evaluated_frames"]


def _files(tmp_path, summary=None, labels=None):
    paths = [tmp_path / filename for filename in ("summary.json", "labels.json", "checks.json")]
    paths[0].write_text(json.dumps(summary if summary is not None else _summary()))
    paths[1].write_text(json.dumps(labels if labels is not None else _labels()))
    return paths, ["--summary", str(paths[0]), "--labels", str(paths[1]), "--out", str(paths[2])]


def test_cli_success_and_failed_expectations_return_meaningful_exit_codes(tmp_path):
    paths, args = _files(tmp_path)
    assert main(args) == 0
    assert json.loads(paths[2].read_text())["passed"]
    failed = _summary([_record(0, "STOP_UNCLEAR"), _record(1, "STOP_BLOCKED")])
    paths[0].write_text(json.dumps(failed))
    assert main(args) == 1
    assert not json.loads(paths[2].read_text())["passed"]


@pytest.mark.parametrize("bad_json", ['{"source":1,"source":2}', '{"bad": NaN}'])
def test_cli_rejects_duplicate_json_keys_and_nonstandard_numbers(tmp_path, bad_json):
    paths, args = _files(tmp_path)
    paths[0].write_text(bad_json)
    assert main(args) == 2
    assert not paths[2].exists()


def test_cli_does_not_overwrite_inputs(tmp_path):
    paths, args = _files(tmp_path)
    original = paths[0].read_bytes()
    args[-1] = str(paths[0])
    assert main(args) == 2
    assert paths[0].read_bytes() == original
