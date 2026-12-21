"""Research split/claim controls; no dataset download or full model training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from notebooks.visiona_mtl import experiment as E


def _record(image, *, group=None):
    record = {"image": image, "sem_mask": "mask.png", "supervised": list(range(8))}
    if group is not None:
        record["group_id"] = group
    return record


def _partition_fixture(root):
    images = [root / f"{index:012d}.jpg" for index in range(6)]
    records = {"coco_stuff_val": [_record(path.name) for path in images],
               "ade20k_val": [_record(f"ade{index}.jpg", group=f"scene{index // 2}") for index in range(8)],
               "ade20k_train": [_record("train.jpg")], "gdd_val": [_record("glass.jpg")],
               "gdd_test": [_record("historical_glass.jpg")]}
    for name, rows in records.items():
        for record in rows:
            (root / record["image"]).write_bytes(record["image"].encode())
    (root / "mask.png").write_bytes(b"test masks need only exist for membership auditing")
    cfg = {"seed": 17, "split_seed": 29, "instance_val_images": 2}
    return images, records, cfg


def test_partition_aligns_instance_seed_and_preserves_groups_and_inputs(tmp_path):
    images, original, cfg = _partition_fixture(tmp_path)
    before = json.dumps(original, sort_keys=True)
    records, updates, policy = E.partition_semantic_holdouts(original, cfg, instance_val_images=reversed(images))
    expected = sorted(images, key=lambda p: hashlib.sha256(f"17:{p.name}".encode()).hexdigest())[:2]
    assert {row["image"] for row in records["coco_stuff_val"]} == {path.name for path in expected}
    assert {Path(path) for path in policy["instance_selection_images"]} == set(expected)
    assert len(records["coco_stuff_test"]) == 4
    assert not ({row["group_id"] for row in records["ade20k_val"]}
                & {row["group_id"] for row in records["ade20k_test"]})
    assert "gdd_test" not in updates["semantic_test_sets"]
    assert "gdd_val" in updates["semantic_val_sets"]
    assert json.dumps(original, sort_keys=True) == before


@pytest.mark.parametrize("count", [0, -1, True, 1.5, 6])
def test_partition_requires_a_real_instance_test_remainder(tmp_path, count):
    images, records, cfg = _partition_fixture(tmp_path)
    with pytest.raises(ValueError):
        E.partition_semantic_holdouts(records, {**cfg, "instance_val_images": count}, instance_val_images=images)


def test_partition_rejects_unknown_coco_images_and_existing_test_names(tmp_path):
    images, records, cfg = _partition_fixture(tmp_path)
    records["coco_stuff_val"].append(_record("unlisted.jpg"))
    with pytest.raises(ValueError, match="absent from the instance list"):
        E.partition_semantic_holdouts(records, cfg, instance_val_images=images)
    records["coco_stuff_val"].pop()
    records["ade20k_test"] = [_record("existing.jpg")]
    with pytest.raises(ValueError, match="overwrite an existing test"):
        E.partition_semantic_holdouts(records, cfg, instance_val_images=images)


def test_audit_aligns_two_tasks_and_rejects_identical_bytes_under_another_name(tmp_path):
    images, rows, cfg = _partition_fixture(tmp_path)
    records, updates, policy = E.partition_semantic_holdouts(rows, cfg, instance_val_images=images)
    kwargs = dict(cfg=updates, instance_val_images=policy["instance_selection_images"],
                  instance_test_images=policy["instance_final_images"])
    audit = E.audit_splits(records, tmp_path, **kwargs)
    assert audit["passed"], audit
    (tmp_path / "copy.jpg").write_bytes((tmp_path / "train.jpg").read_bytes())
    records["ade20k_test"].append(_record("copy.jpg"))
    failed = E.audit_splits(records, tmp_path, **kwargs)
    assert not failed["passed"]
    assert any("cross-role identical image bytes" in issue for issue in failed["problems"])


def test_audit_rejects_escaped_assets_and_invalid_supervision(tmp_path):
    images, rows, cfg = _partition_fixture(tmp_path)
    records, updates, policy = E.partition_semantic_holdouts(rows, cfg, instance_val_images=images)
    records["ade20k_train"][0]["sem_mask"] = "../outside.png"
    records["ade20k_train"][0]["supervised"] = [True]
    report = E.audit_splits(records, tmp_path, cfg=updates)
    assert not report["passed"]
    assert any("path outside dataset root" in issue for issue in report["problems"])
    assert any("invalid supervision" in issue for issue in report["problems"])


def test_parallel_hashing_keeps_identical_duplicate_findings_and_fingerprint(tmp_path):
    images, original, cfg = _partition_fixture(tmp_path)
    rows, updates, _ = E.partition_semantic_holdouts(original, cfg, instance_val_images=images)
    (tmp_path / "copy.jpg").write_bytes((tmp_path / "train.jpg").read_bytes())
    rows["ade20k_test"].append(_record("copy.jpg"))
    serial = E.audit_splits(rows, tmp_path, cfg=updates, hash_workers=1)
    parallel = E.audit_splits(rows, tmp_path, cfg=updates, hash_workers=4)
    assert serial == parallel
    assert not parallel["passed"]
    assert any("identical image bytes" in issue for issue in parallel["problems"])
    with pytest.raises(ValueError, match="hash_workers"):
        E.audit_splits(rows, tmp_path, hash_workers=True)


def test_external_images_require_explicitly_declared_source_root(tmp_path):
    base, external = tmp_path / "data", tmp_path / "linked_source"
    base.mkdir()
    external.mkdir()
    (external / "train.jpg").write_bytes(b"training photo in a configured source directory")
    (base / "validation.jpg").write_bytes(b"separate validation photo")
    (base / "mask.png").write_bytes(b"mask membership")
    records = {"ade20k_train": [_record(str(external / "train.jpg"))],
               "ade20k_val": [_record("validation.jpg")]}
    assert not E.audit_splits(records, base)["passed"]
    assert E.audit_splits(records, base, cfg={"allowed_image_roots": [external]})["passed"]
    # Whitelisting images never permits masks to escape the dataset root.
    records["ade20k_train"][0]["sem_mask"] = str(external / "train.jpg")
    assert not E.audit_splits(records, base, cfg={"allowed_image_roots": [external]})["passed"]


def test_preregistration_is_immutable_and_requires_content_hashes(tmp_path):
    audit = {"passed": True, "hash_images": True}
    path = tmp_path / "plan.json"
    stages = [{"name": "warmup", "epochs": 2}]
    first = E.register_experiment(path, {"seed": 17, "data": tmp_path}, audit, stages=stages)
    assert E.register_experiment(path, {"seed": 17, "data": tmp_path}, audit, stages=stages) == first
    with pytest.raises(ValueError, match="different inputs"):
        E.register_experiment(path, {"seed": 18}, audit, stages=stages)
    with pytest.raises(ValueError, match="content-hashed"):
        E.register_experiment(path, {}, {"passed": True, "hash_images": False}, stages=stages)


def test_common_taxonomy_combines_path_and_floor_and_preserves_false_walkable(tmp_path):
    image = np.zeros((8, 8, 3), np.uint8)
    truth = np.zeros((8, 8), np.uint8)
    truth[:4] = 1      # path and floor are one common walkable class
    truth[4:, 4:] = 2  # road must remain a negative
    cv2.imwrite(str(tmp_path / "image.png"), image)
    cv2.imwrite(str(tmp_path / "mask.png"), truth)
    record = _record("image.png")
    report = E.evaluate_common_semantics(lambda rgb: np.zeros(rgb.shape[:2], np.uint8), [record], tmp_path)
    assert report["images"] == 1
    assert report["false_walkable_of_predicted_walkable"] == .25
    assert report["per_class"]["floor"]["ground_truth_pixels"] == 48
    assert report["per_class"]["floor"]["pixel_recall"] == 1.
    partial = {**record, "supervised": [4]}
    assert E.evaluate_common_semantics(lambda rgb: None, [partial], tmp_path)["images"] == 0


def test_common_taxonomy_rejects_illegal_prediction_ids(tmp_path):
    cv2.imwrite(str(tmp_path / "image.png"), np.zeros((8, 8, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "mask.png"), np.zeros((8, 8), np.uint8))
    with pytest.raises(ValueError, match="legal semantic"):
        E.evaluate_common_semantics(lambda rgb: np.full((8, 8), 19), [_record("image.png")], tmp_path)


def test_stage_transfer_requires_explicit_review_of_ineligible_last(tmp_path):
    import torch

    torch.save({"checkpoint_version": 2, "model": {"test": torch.ones(1)}}, tmp_path / "last_resume.pt")
    with pytest.raises(ValueError, match="explicitly review"):
        E.stage_checkpoint(tmp_path)
    assert E.stage_checkpoint(tmp_path, allow_unqualified_last=True).name == "last_resume.pt"
    torch.save({"checkpoint_version": 2, "validation": {"eligible": False}}, tmp_path / "best_resume.pt")
    with pytest.raises(ValueError, match="eligible v2"):
        E.stage_checkpoint(tmp_path, allow_unqualified_last=True)


def _candidate_report(role):
    classes = ["floor", "walkable_path", "road", "wall", "glass", "staircase", "door", "sky"]
    semantic = {"false_walkable_of_predicted_walkable": .01,
                "per_class": {name: {"ground_truth_pixels": 100, "pixel_recall": .9, "iou": .8,
                                     "pixel_miss_rate": .1} for name in classes}}
    return {"name": "candidate", "baseline_pretrained": {"box_map50_95": .4, "mask_map50_95": .3},
            "candidate_instance_branch": {"box_map50_95": .39, "mask_map50_95": .29}, "semantic": {role: semantic}}


def _limits():
    return {"min_instance_retention": .95, "max_false_walkable": .05, "max_hazard_miss": .20,
            "min_path_recall": .60, "min_path_iou": .30, "min_floor_recall": .60,
            "semantic_val_sets": ["selection"], "semantic_test_sets": ["heldout"]}


def test_candidate_assessment_never_authorizes_replacement_and_requires_final_class_support():
    report = _candidate_report("selection")
    assessment = E.assess_research_candidate(report, _limits())
    assert assessment["research_gates_passed"]
    assert not assessment["runtime_replacement_authorized"]
    assert not assessment["navigation_validated"]
    final = _candidate_report("heldout")
    assert E.assess_research_candidate(final, _limits(), final_test=True)["research_gates_passed"]
    final["semantic"]["heldout"]["per_class"]["door"]["ground_truth_pixels"] = True
    failure = E.assess_research_candidate(final, _limits(), final_test=True)
    assert not failure["research_gates_passed"]
    assert "no positive final-test support: door" in failure["reasons"]
