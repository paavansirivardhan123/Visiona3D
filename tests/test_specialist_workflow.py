"""Teacher selection must not grant unseen classes/domains deployment approval."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from notebooks.visiona_mtl import specialists as S, taxonomy as T


INSTANCE = {"box_map50_95": .4, "mask_map50_95": .3}
LIMITS = {"min_iou": .3, "min_recall": .5, "min_precision": .5,
          "min_ground_truth_pixels": 100, "min_positive_images": 3, "min_iou_improvement": .02}


def metric(tp=80, fp=10, fn=20, positives=4, name="glass"):
    return {"per_class": {name: {"true_positive_pixels": tp, "false_positive_pixels": fp,
            "false_negative_pixels": fn, "ground_truth_pixels": tp + fn,
            "images_with_any_class": positives, "images_supervising_class": 5}}}


def assess(current, reference, **kwargs):
    return S.assess_teacher(current, reference, ["glass"], LIMITS, INSTANCE, INSTANCE, **kwargs)


@pytest.fixture
def cfg(tmp_path):
    nano, small = tmp_path / "yolo26n-seg.pt", tmp_path / "yolo26s-seg.pt"
    nano.write_bytes(b"test architecture nano")
    small.write_bytes(b"test architecture small")
    reference = tmp_path / "reference.pt"
    reference.write_bytes(b"trained reference checkpoint")
    return {"base_weights": nano, "teacher_base_weights": small, "ckpt": tmp_path / "checkpoints",
            "seed": 17, "steps_per_epoch": 500, "imgsz": 416, "reference_checkpoint": reference,
            "reference_base_weights": nano, "semantic_val_sets": ("ade20k_val",),
            "semantic_test_sets": ("ade20k_test",), "data": tmp_path / "data"}


def test_plan_is_json_safe_independent_and_preserves_source_taxonomies(cfg):
    plan = S.build_plan(cfg)
    json.dumps(plan, allow_nan=False)
    assert [spec["domain"] for spec in plan] == ["outdoor", "indoor", "hazards"]
    assert len({spec["name"] for spec in plan}) == 3
    assert all(spec["base_weights"] == str(cfg["teacher_base_weights"]) for spec in plan)
    assert all(spec["freeze"] == 11 and not spec["deployment_qualified"] for spec in plan)
    assert set(plan[0]["sources"]) == {"coco_stuff", "bdd100k", "hf_sidewalk"}
    assert set(plan[2]["sources"]) == {"gdd_train", "stairs_kaist", "ade20k"}
    plan[0]["selection_limits"]["min_iou"] = .9
    assert plan[1]["selection_limits"]["min_iou"] == .3


@pytest.mark.parametrize("invalid", ["../run", "run/subdir", "run\\subdir", "run name"])
def test_plan_rejects_path_run_names(cfg, invalid):
    with pytest.raises(ValueError, match="identifier"):
        S.build_plan({**cfg, "specialist_experiment": invalid})


def test_teacher_qualification_is_explicitly_non_deployment_and_needs_trained_reference():
    current = {"gdd_val": metric()}
    assert not assess(current, None)["eligible"]
    result = assess(current, {"gdd_val": metric(tp=20, fn=80)})
    assert result["eligible"] and result["distillation_eligible"]
    assert result["deployment_qualified"] is False
    assert result["selection_role"] == "specialist_teacher_only"
    assert result["qualified_by_source"] == {"gdd_val": [4]}


def test_gdd_improvement_does_not_authorize_ade_glass_predictions():
    current = {"gdd_val": metric(), "ade20k_val": metric(tp=10, fn=90)}
    reference = {"gdd_val": metric(tp=20, fn=80), "ade20k_val": metric(tp=30, fn=70)}
    result = assess(current, reference, source_routes={"gdd_val": "gdd_train", "ade20k_val": "ade20k"})
    assert result["eligible"]
    assert result["qualified_by_source"] == {"ade20k": [], "gdd_train": [4]}
    assert "iou below preregistered minimum" in result["class_reasons"]["ade20k"]["glass"]


@pytest.mark.parametrize("kwargs", [{"positives": 1}, {"tp": 40, "fn": 10},
                                   {"tp": 40, "fn": 60}, {"tp": 80, "fp": 150, "fn": 20}])
def test_sparse_or_weak_classes_are_not_used_as_teachers(kwargs):
    assert not assess({"val": metric(**kwargs)}, {"val": metric(tp=1, fn=99)})["eligible"]


def test_teacher_needs_useful_improvement_not_just_high_absolute_score():
    assert not assess({"val": metric()}, {"val": metric()})["eligible"]


def test_retention_failure_excludes_every_semantic_route():
    result = S.assess_teacher({"val": metric()}, {"val": metric(tp=10, fn=90)}, ["glass"], LIMITS,
                              {"box_map50_95": .1, "mask_map50_95": .3}, INSTANCE,
                              require_instance_retention=True)
    assert not result["eligible"]
    assert result["qualified_by_source"] == {"val": []}
    assert "instance retention failed: box_map50_95" in result["reasons"]


def test_semantic_only_teacher_retention_is_diagnostic_by_default():
    result = S.assess_teacher({"val": metric()}, {"val": metric(tp=10, fn=90)}, ["glass"], LIMITS,
                              {"box_map50_95": .1, "mask_map50_95": .3}, INSTANCE)
    assert result["eligible"]
    assert result["qualified_by_source"] == {"val": [4]}
    assert result["instance_retention_policy"] == "diagnostic_only"
    assert result["instance_diagnostic_reasons"] == ["instance retention failed: box_map50_95"]
    assert result["reasons"] == []


def test_negative_only_source_is_counted_in_class_precision():
    rows = S.aggregate_classes({"positive": metric(), "negative": metric(tp=0, fp=100, fn=0, positives=0)}, ["glass"])
    assert rows["glass"]["pixel_precision"] == pytest.approx(80 / 190)


def test_empty_positive_support_stays_unscorable():
    result = assess({"val": metric(tp=0, fp=0, fn=0, positives=0)}, {"val": metric()})
    assert not result["eligible"]
    assert result["qualified_classes"] == []


@pytest.mark.parametrize("value", [-1, True, float("nan"), "100"])
def test_invalid_metric_support_fails_closed(value):
    metrics = {"val": metric()}
    metrics["val"]["per_class"]["glass"]["ground_truth_pixels"] = value
    with pytest.raises(ValueError, match="support"):
        assess(metrics, {"val": metric()})


def _best_checkpoint(path, *, routes=None):
    validation = assess({"ade20k_val": metric()}, {"ade20k_val": metric(tp=10, fn=90)},
                        source_routes={"ade20k_val": "ade20k"})
    if routes is not None:
        validation["qualified_by_source"] = routes
    torch.save({"checkpoint_version": 2, "model": {"weight": torch.ones(1)}, "validation": validation}, path)


def test_specialist_runs_fresh_and_registers_exact_domain_metadata(cfg, monkeypatch):
    from notebooks.visiona_mtl import workflow as W

    records = {"ade20k_train": [{"image": "train.jpg", "sem_mask": "train.png", "source": "ade20k", "supervised": [0]}],
               "ade20k_val": [{"image": "val.jpg", "sem_mask": "val.png", "source": "ade20k", "supervised": [0]}]}
    captured = {}

    def train(prepared, rows, **kwargs):
        captured.update(config=prepared, records=rows, hooks=kwargs)
        _best_checkpoint(Path(prepared["ckpt"]) / prepared["name"] / "best_resume.pt")

    monkeypatch.setattr(W, "train", train)
    spec = S.build_plan(cfg)[1]
    report = S.train_specialist({**cfg, "init_checkpoint": "old_student_should_not_transfer.pt"}, records, spec,
                                audit={"passed": True, "hash_images": True})
    assert captured["config"]["init_checkpoint"] is None
    assert captured["config"]["base_weights"] == cfg["teacher_base_weights"]
    assert captured["config"]["source_weights"] == {"ade20k_train": 1.0}
    assert callable(captured["hooks"]["val_fn_factory"])
    assert report["distillation_eligible"] and report["deployment_qualified"] is False
    assert report["qualified_by_source"] == {"ade20k": [4]}
    pool = S.load_teacher_pool(cfg, [spec])
    assert pool[0]["checkpoint_sha256"] == report["checkpoint_sha256"]
    assert pool[0]["class_ids"] == [4]
    # A changed byte sequence invalidates use even though filenames match.
    cfg["teacher_base_weights"].write_bytes(b"different architecture bytes")
    with pytest.raises(ValueError, match="hash changed"):
        S.load_teacher_pool(cfg, [spec])


def test_missing_audit_or_trained_reference_blocks_training(cfg):
    spec = S.build_plan(cfg)[1]
    with pytest.raises(ValueError, match="audit"):
        S.train_specialist(cfg, {}, spec, audit={"passed": False})
    with pytest.raises(ValueError, match="trained reference"):
        S.train_specialist({**cfg, "reference_checkpoint": None}, {}, spec,
                           audit={"passed": True, "hash_images": True})


def test_specialist_test_split_is_rejected_before_training(cfg):
    spec = S.build_plan(cfg)[1]
    spec["validation_sets"] = ["ade20k_test"]
    with pytest.raises(ValueError, match="validation only"):
        S.train_specialist(cfg, {}, spec, audit={"passed": True, "hash_images": True})


def test_unqualified_last_checkpoint_never_enters_teacher_pool(cfg, monkeypatch):
    from notebooks.visiona_mtl import workflow as W

    monkeypatch.setattr(W, "train", lambda *_args, **_kwargs: None)
    spec = S.build_plan(cfg)[1]
    records = {"ade20k_train": [{"image": "a", "sem_mask": "b"}],
               "ade20k_val": [{"image": "c", "sem_mask": "d"}]}
    result = S.train_specialist(cfg, records, spec, audit={"passed": True, "hash_images": True})
    _best_checkpoint(Path(cfg["ckpt"]) / spec["name"] / "last_resume.pt")
    assert result["distillation_eligible"] is False
    with pytest.raises(ValueError, match="no useful"):
        S.load_teacher_pool(cfg, [spec])
    assert S.load_teacher_pool(cfg, [spec], require_all=False) == []


def test_student_binds_teachers_and_retains_standard_validation(cfg, monkeypatch):
    from notebooks.visiona_mtl import model as models, workflow as W

    descriptor = {"name": "hazards", "spec": S.build_plan(cfg)[2], "metadata_sha256": "reporthash",
                  "checkpoint_sha256": "teacherhash", "base_weights_sha256": "basehash",
                  "registration_sha256": "registrationhash", "plan_sha256": "planhash",
                  "qualified_by_source": {"gdd_train": [4], "ade20k": []},
                  "checkpoint": Path("teacher.pt"), "base_weights": cfg["teacher_base_weights"]}

    class FakeTeacher(torch.nn.Module):
        def __init__(self, *_args, **_kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.rand(1))

        def features(self, image):
            return [image]

        def forward_semantic(self, image):
            return image

    captured = {}
    monkeypatch.setattr(S, "load_teacher_pool", lambda *_args, **_kwargs: [descriptor])
    monkeypatch.setattr(models, "UnifiedYOLO26", FakeTeacher)
    monkeypatch.setattr(models, "load_unified", FakeTeacher)
    monkeypatch.setattr(W, "training_device", lambda _cfg: torch.device("cpu"))

    def train(prepared, records, **kwargs):
        captured.update(config=prepared, hooks=kwargs, rng=torch.get_rng_state().clone())
        return Path(prepared["ckpt"]) / prepared["name"]

    monkeypatch.setattr(W, "train", train)
    before = torch.get_rng_state().clone()
    result = S.train_student({**cfg, "max_hazard_miss": .2, "max_false_walkable": .05,
                              "min_path_recall": .6}, {}, [descriptor], audit={"passed": True, "hash_images": True})
    assert result.name.endswith("_student")
    assert "val_fn_factory" not in captured["hooks"]
    assert captured["config"]["max_hazard_miss"] == .2
    assert captured["config"]["min_path_recall"] == .6
    assert captured["config"]["diagnostic_validation"] is True
    assert captured["config"]["init_checkpoint"] is None
    assert captured["hooks"]["loss_signature"] == captured["config"]["distillation_signature"]
    loss = captured["hooks"]["loss_fn"]
    assert loss.semantic_teachers[0]["sources"] == {"gdd_train"}
    assert loss.semantic_teachers[0]["classes"] == (T.SEM_ID["glass"],)
    assert len(loss.semantic_teachers) == 1  # ADE glass was not validated.
    assert all(not p.requires_grad for p in loss.object_teacher.parameters())
    torch.testing.assert_close(before, captured["rng"], rtol=0, atol=0)
    json.dumps(captured["hooks"]["loss_signature"], allow_nan=False)


def test_duplicate_teacher_is_not_silently_overweighted(cfg):
    descriptor = {"name": "hazards"}
    with pytest.raises(ValueError, match="duplicate"):
        S.train_student(cfg, {}, [descriptor, descriptor], audit={"passed": True, "hash_images": True})


def test_student_requires_a_nonempty_qualified_pool(cfg):
    with pytest.raises(ValueError, match="at least one"):
        S.train_student(cfg, {}, [], audit={"passed": True, "hash_images": True})
