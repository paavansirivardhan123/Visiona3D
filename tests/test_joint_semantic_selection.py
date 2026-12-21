"""Joint-model selection needs useful walkable recall and auditable, labeled metric support."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from notebooks.visiona_mtl.evaluate import SemanticMeter
from notebooks.visiona_mtl.pipeline import checkpoint_eligibility


BASE = {"box_map50_95": 0.5, "mask_map50_95": 0.4}


def _good():
    return {"val": {"false_walkable_of_predicted_walkable": 0.01, "per_class": {
        "floor": {"ground_truth_pixels": 100, "pixel_recall": 0.8},
        "walkable_path": {"ground_truth_pixels": 100, "pixel_recall": 0.8, "iou": 0.7},
        "glass": {"ground_truth_pixels": 100, "pixel_miss_rate": 0.1},
        "staircase": {"ground_truth_pixels": 100, "pixel_miss_rate": 0.1},
    }}}


def test_precision_counts_and_support_have_their_correct_denominators():
    gt = np.array([[0, 0, 0, 1], [0, 3, 254, 1], [4, 5, 255, 1]], np.uint8)
    pred = np.array([[0, 0, 3, 1], [1, 0, 0, 255], [4, 0, 0, 1]], np.uint8)
    meter = SemanticMeter()
    meter.update(pred, gt, range(8))
    summary = meter.summary()
    floor = summary["per_class"]["floor"]
    assert floor["true_positive_pixels"] == 2
    assert floor["false_positive_pixels"] == 3
    assert floor["false_negative_pixels"] == 2
    assert floor["ground_truth_pixels"] == 4
    assert floor["predicted_pixels"] == 5
    assert floor["iou_union_pixels"] == 7
    assert floor["supervised_pixels"] == 11
    assert floor["pixel_precision"] == pytest.approx(2 / 5)
    assert floor["pixel_recall"] == pytest.approx(2 / 4)
    assert floor["pixel_f1"] == pytest.approx(4 / 9)
    assert floor["iou"] == pytest.approx(2 / 7)
    path = summary["per_class"]["walkable_path"]
    assert path["pixel_precision"] == pytest.approx(2 / 3)
    assert path["pixel_recall"] == pytest.approx(2 / 3)
    assert summary["predicted_walkable_pixels"] == 8
    assert summary["false_walkable_pixels"] == 3
    assert summary["labeled_nonwalkable_pixels"] == 4
    assert summary["false_walkable_of_predicted_walkable"] == pytest.approx(3 / 8)
    assert summary["false_walkable_rate_on_nonwalkable_gt"] == pytest.approx(3 / 4)


def test_partial_label_source_does_not_create_negative_floor_evidence():
    meter = SemanticMeter()
    meter.update(np.array([[4, 0], [0, 0]], np.uint8),
                 np.array([[4, 254], [254, 255]], np.uint8), [4])
    summary = meter.summary()
    glass = summary["per_class"]["glass"]
    assert glass["true_positive_pixels"] == 1
    assert glass["supervised_pixels"] == 3
    floor = summary["per_class"]["floor"]
    assert floor["false_positive_pixels"] == 0
    assert floor["images_supervising_class"] == 0
    assert floor["pixel_recall"] is None
    assert floor["pixel_precision"] is None
    assert summary["walkable_validation_images"] == 0
    assert summary["false_walkable_of_predicted_walkable"] is None


def test_ignored_pixels_and_abstentions_do_not_hide_missed_positive_labels():
    meter = SemanticMeter()
    meter.update(np.array([[255, 255, 0]], np.uint8), np.array([[0, 0, 255]], np.uint8), [0])
    floor = meter.summary()["per_class"]["floor"]
    assert floor["ground_truth_pixels"] == floor["false_negative_pixels"] == 2
    assert floor["predicted_pixels"] == 0
    assert floor["pixel_precision"] is None
    assert floor["pixel_recall"] == 0
    assert floor["iou"] == 0


def test_tiny_class_support_is_visible_separately_from_image_miss_area_threshold():
    gt = np.full((10, 10), 254, np.uint8)
    gt[0, 0] = 1
    meter = SemanticMeter(min_area=0.02)
    meter.update(gt, gt, [1, 1])
    path = meter.summary()["per_class"]["walkable_path"]
    assert path["ground_truth_pixels"] == 1
    assert path["images_with_any_class"] == 1
    assert path["images_with_class"] == 0
    assert path["images_supervising_class"] == 1


def test_supervised_generator_is_supported_for_false_walkable_accounting():
    meter = SemanticMeter()
    meter.update(np.zeros((2, 2), np.uint8), np.full((2, 2), 3, np.uint8), iter(range(8)))
    assert meter.summary()["false_walkable_of_predicted_walkable"] == 1


def test_zero_path_model_cannot_be_eligible_despite_good_other_metrics():
    metrics = _good()
    metrics["val"]["per_class"]["walkable_path"].update(pixel_recall=0.0, iou=0.0)
    eligible, reasons = checkpoint_eligibility(metrics, BASE, BASE)
    assert not eligible
    assert "walkable_path pixel_recall below minimum" in reasons
    assert "walkable_path iou below minimum" in reasons


@pytest.mark.parametrize("name", ["floor", "walkable_path", "glass", "staircase"])
@pytest.mark.parametrize("support", [None, 0, -1, 100.0, True])
def test_missing_labeled_critical_class_support_is_ineligible(name, support):
    metrics = _good()
    metrics["val"]["per_class"][name]["ground_truth_pixels"] = support
    eligible, reasons = checkpoint_eligibility(metrics, BASE, BASE)
    assert not eligible
    assert f"no labeled validation support for {name}" in reasons


def test_missing_semantic_class_entirely_is_ineligible():
    metrics = _good()
    del metrics["val"]["per_class"]["walkable_path"]
    assert not checkpoint_eligibility(metrics, BASE, BASE)[0]


def test_passing_source_cannot_hide_another_sources_bad_path_recall():
    metrics = _good()
    metrics["other_domain"] = copy.deepcopy(metrics["val"])
    metrics["other_domain"]["per_class"]["walkable_path"]["pixel_recall"] = 0.4
    assert not checkpoint_eligibility(metrics, BASE, BASE)[0]


def test_unlabeled_partial_source_does_not_veto_other_sources_evidence():
    metrics = _good()
    metrics["glass_only"] = {"false_walkable_of_predicted_walkable": None, "per_class": {
        "glass": {"ground_truth_pixels": 50, "pixel_miss_rate": 0.1},
        "floor": {"ground_truth_pixels": 0, "pixel_recall": None},
        "walkable_path": {"ground_truth_pixels": 0, "pixel_recall": None, "iou": None},
    }}
    assert checkpoint_eligibility(metrics, BASE, BASE) == (True, [])


def test_minimum_recall_and_iou_limits_are_configurable_and_inclusive():
    metrics = _good()
    metrics["val"]["per_class"]["walkable_path"].update(pixel_recall=0.60, iou=0.30)
    metrics["val"]["per_class"]["floor"]["pixel_recall"] = 0.60
    assert checkpoint_eligibility(metrics, BASE, BASE)[0]
    assert not checkpoint_eligibility(metrics, BASE, BASE, min_path_recall=0.61)[0]
    assert not checkpoint_eligibility(metrics, BASE, BASE, min_path_iou=0.31)[0]
    assert not checkpoint_eligibility(metrics, BASE, BASE, min_floor_recall=0.61)[0]


@pytest.mark.parametrize("key", ["min_instance_retention", "max_false_walkable", "max_hazard_miss",
                                 "min_path_recall", "min_path_iou", "min_floor_recall"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1, True, "0.6"])
def test_selection_limits_must_be_finite_numeric_probabilities(key, value):
    with pytest.raises(ValueError, match="invalid checkpoint selection limits"):
        checkpoint_eligibility(_good(), BASE, BASE, **{key: value})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1, True, "0.6", None])
def test_path_metric_requires_a_finite_probability(value):
    metrics = _good()
    metrics["val"]["per_class"]["walkable_path"]["pixel_recall"] = value
    assert not checkpoint_eligibility(metrics, BASE, BASE)[0]


def test_metric_rejects_mismatched_masks_without_mutating_counts():
    meter = SemanticMeter()
    with pytest.raises(ValueError, match="matching 2D"):
        meter.update(np.zeros((2, 2), np.uint8), np.zeros((3, 2), np.uint8), [0])
    assert meter.summary()["images"] == 0
