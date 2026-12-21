"""Optional training diagnostics expose failures without relaxing checkpoint selection."""
import copy
import json
from pathlib import Path

import pytest
import torch

from notebooks.visiona_mtl import pipeline as P, train as training, workflow as W


BASELINE = {"box_map50_95": 0.5, "mask_map50_95": 0.4}


@pytest.fixture
def semantic_metrics(monkeypatch):
    metrics = {"miou": 0.8, "false_walkable_of_predicted_walkable": 0.01,
               "per_class": {
                   "floor": {"ground_truth_pixels": 100, "pixel_recall": 0.8},
                   "walkable_path": {"ground_truth_pixels": 100, "pixel_recall": 0.8, "iou": 0.7},
                   "glass": {"ground_truth_pixels": 100, "pixel_miss_rate": 0.1},
                   "staircase": {"ground_truth_pixels": 100, "pixel_miss_rate": 0.1}}}
    monkeypatch.setattr(P, "unified_predict_fn", lambda *a, **k: None)
    monkeypatch.setattr(P, "evaluate_semantic_records", lambda *a, **k: copy.deepcopy(metrics))
    return metrics


def validator(callback, **options):
    return P.make_semantic_val_fn({"selection_val": [{}]}, Path("."), torch.device("cpu"),
                                  instance_val_fn=callback, baseline=BASELINE, **options)


@pytest.mark.parametrize("improved", [False, True])
def test_failed_semantic_candidates_expose_actual_instance_and_per_class_metrics(semantic_metrics, improved):
    semantic_metrics["per_class"]["glass"]["pixel_miss_rate"] = 0.9
    calls = []
    measured = {"box_map50_95": 0.43, "mask_map50_95": 0.31}
    diagnostic = validator(lambda model: calls.append(model.training) or measured, report_diagnostics=True)
    ordinary = validator(lambda model: pytest.fail("default must skip failed semantic candidates"))
    if not improved:
        diagnostic.best_score = ordinary.best_score = 0.9
    model = torch.nn.Linear(1, 1)
    result, expected = diagnostic(model), ordinary(model)
    assert not result["eligible"]
    assert result["reasons"] == expected["reasons"]
    assert result["score"] == expected["score"]
    assert result["per_set"] == expected["per_set"]
    assert result["semantic"]["selection_val"]["per_class"]["glass"]["pixel_miss_rate"] == 0.9
    assert result["instance"] == measured
    assert "semantic" not in expected and "instance" not in expected
    assert calls == [True] and model.training


@pytest.mark.parametrize("retained", [False, True])
def test_diagnostic_measurement_preserves_eligible_and_retention_decisions(semantic_metrics, retained):
    measured = BASELINE if retained else {"box_map50_95": 0.1, "mask_map50_95": 0.1}
    calls = []
    callback = lambda model: calls.append(1) or measured
    diagnostic = validator(callback, report_diagnostics=True)
    ordinary = validator(callback)
    model = torch.nn.Linear(1, 1).eval()
    result, expected = diagnostic(model), ordinary(model)
    assert {k: v for k, v in result.items() if k != "semantic"} == expected
    assert result["eligible"] is retained
    assert calls == [1, 1]  # No duplicate instance evaluation within either validation call.
    assert not model.training


def test_diagnostic_history_is_complete_atomic_and_appends_after_resume(tmp_path, semantic_metrics):
    report_dir = tmp_path / "validation_diagnostics"
    fn = validator(lambda model: BASELINE, report_diagnostics=True, diagnostics_dir=report_dir)
    model = torch.nn.Linear(1, 1)
    first = fn(model)
    semantic_metrics["per_class"]["glass"]["pixel_miss_rate"] = 0.9
    second = fn(model)
    resumed = validator(lambda model: BASELINE, report_diagnostics=True, diagnostics_dir=report_dir)
    resumed(model)
    files = sorted(report_dir.glob("*.json"))
    assert [p.name for p in files] == [f"validation_{n:04d}.json" for n in range(1, 4)]
    assert not list(report_dir.glob("*.tmp"))
    reports = [json.loads(p.read_text()) for p in files]
    assert [r["validation_call"] for r in reports] == [1, 2, 3]
    assert reports[0]["validation"] == first
    assert reports[1]["validation"] == second
    assert reports[0]["validation"]["eligible"]
    assert not reports[1]["validation"]["eligible"]


def test_unscorable_diagnostic_report_uses_null_without_changing_result(tmp_path, semantic_metrics):
    semantic_metrics["miou"] = None
    fn = validator(lambda model: BASELINE, report_diagnostics=True, diagnostics_dir=tmp_path)
    result = fn(torch.nn.Linear(1, 1))
    assert result["score"] != result["score"]  # Checkpoint contract keeps its nonfinite score.
    report = json.loads((tmp_path / "validation_0001.json").read_text(),
                        parse_constant=lambda value: pytest.fail(f"nonstandard JSON value: {value}"))
    assert report["validation"]["score"] is None
    assert not report["validation"]["eligible"]
    assert report["validation"]["instance"] == BASELINE


def test_disabled_diagnostics_never_creates_history(tmp_path, semantic_metrics):
    report_dir = tmp_path / "disabled"
    result = validator(lambda model: BASELINE, diagnostics_dir=report_dir)(torch.nn.Linear(1, 1))
    assert not report_dir.exists()
    assert "semantic" not in result


@pytest.mark.parametrize("sets", [{"locked_test": [{}]}, {"selection_val": [{"source": "locked_test"}]}])
def test_diagnostics_cannot_read_final_test_records(tmp_path, monkeypatch, sets):
    monkeypatch.setattr(P, "evaluate_semantic_records", lambda *a, **k: pytest.fail("test data must not be read"))
    with pytest.raises(ValueError, match="final test"):
        P.make_semantic_val_fn(sets, Path("."), torch.device("cpu"),
                               report_diagnostics=True, diagnostics_dir=tmp_path / "history")
    assert not (tmp_path / "history").exists()


@pytest.mark.parametrize("enabled", [False, True])
def test_workflow_forwards_diagnostics_only_when_requested(tmp_path, monkeypatch, enabled):
    weights = tmp_path / "base.pt"
    weights.write_bytes(b"test local model identifier")
    cfg = W.make_config(lib=tmp_path, data=tmp_path / "data", ckpt=tmp_path / "checkpoints",
                        base_weights=weights, name="visibility", diagnostic_validation=enabled)
    captured = {}
    monkeypatch.setattr(W, "seed_experiment", lambda cfg: None)
    monkeypatch.setattr(W, "training_device", lambda cfg: torch.device("cpu"))
    monkeypatch.setattr(W.D, "make_instance_loader", lambda *a, **k: (None, {}))
    monkeypatch.setattr(W.D, "make_semantic_loader", lambda *a, **k: None)
    monkeypatch.setattr(W, "_write_experiment_manifest", lambda *a: None)
    monkeypatch.setattr(W, "_selection_validator", lambda *a: ({}, None))
    monkeypatch.setattr(W.P, "make_semantic_val_fn", lambda *a, **k: captured.update(k))
    monkeypatch.setattr(W, "UnifiedYOLO26", lambda *a: object())
    monkeypatch.setattr(training, "fit", lambda *a, **k: None)
    W.train(cfg, {})
    assert captured["report_diagnostics"] is enabled
    assert captured["diagnostics_dir"] == (cfg["ckpt"] / "visibility" / "validation_diagnostics" if enabled else None)
