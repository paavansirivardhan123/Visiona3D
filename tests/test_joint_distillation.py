"""Teacher routing and annotation boundaries without pretrained downloads or GPUs."""
import json

import pytest
import torch

from notebooks.visiona_mtl import taxonomy as T, train
from notebooks.visiona_mtl.distillation import DistillationLoss


class TinyModel(torch.nn.Module):
    def __init__(self, feature=(0.7, -0.4), logits=None):
        super().__init__()
        self.marker = torch.nn.Parameter(torch.tensor(0.0))
        self.feature = torch.nn.Parameter(torch.tensor(feature))
        self.logits = torch.nn.Parameter(torch.zeros(1, T.N_SEM, 2, 2) if logits is None else logits.clone())
        self.feature_calls = 0
        self.semantic_batches = []

    def features(self, images):
        self.feature_calls += 1
        return [images[:, :2] * self.feature[None, :, None, None] + 1]

    def forward_semantic(self, images):
        self.semantic_batches.append(images.shape[0])
        return self.logits.expand(images.shape[0], -1, -1, -1)


@pytest.fixture
def ground_truth_loss(monkeypatch):
    calls = []

    def compute(model, inst_batch, sem_batch, device, w_inst=1.0, w_sem=1.0, pos_weight=None, *, context=None):
        calls.append((inst_batch, sem_batch, w_inst, w_sem, pos_weight))
        if inst_batch is not None:
            images = inst_batch["img"].to(device).float() / 255
            context["instance_images"] = images
            context["instance_features"] = model.features(images)
        if sem_batch is not None:
            images = sem_batch["img"].to(device).float() / 255
            context["semantic_images"] = images
            context["semantic_logits"] = model.forward_semantic(images)
        return model.marker * 0, {"ground_truth_kept": True}

    monkeypatch.setattr(train, "compute_losses", compute)
    return calls


def semantic_batch(target, *, batch=1, sources=None, supervised=None):
    target = torch.as_tensor(target, dtype=torch.uint8).reshape(1, 2, 2)
    target = target.repeat_interleave(4, 1).repeat_interleave(4, 2).expand(batch, -1, -1)
    return {"img": torch.full((batch, 3, 8, 8), 100, dtype=torch.uint8), "sem": target,
            "supervised": torch.ones(batch, T.N_SEM, dtype=torch.bool) if supervised is None else supervised,
            "source": ["outdoor"] * batch if sources is None else sources}


def spec(model, *, name="street", sources=("outdoor",), classes=(0,)):
    return {"model": model, "name": name, "sources": list(sources), "classes": list(classes)}


def test_object_teacher_is_frozen_and_student_reuses_ground_truth_forward(ground_truth_loss):
    student, teacher = TinyModel(), TinyModel(feature=(-0.8, 1.1))
    teacher.feature.grad = torch.ones_like(teacher.feature)
    loss_fn = DistillationLoss(teacher, object_weight=0.4)
    teacher.train()  # The loss must restore inference mode even if a caller toggles it.
    batch = {"img": torch.full((2, 3, 8, 8), 100, dtype=torch.uint8)}
    loss, parts = loss_fn(student, batch, None, "cpu", w_inst=2, w_sem=3, pos_weight=4)
    loss.backward()
    assert parts["distillation_object"] > 0
    assert parts["ground_truth_kept"]
    assert student.feature.grad.abs().sum() > 0
    assert student.feature_calls == teacher.feature_calls == 1
    assert ground_truth_loss[0][2:] == (2, 3, 4)
    assert not teacher.training
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in teacher.parameters())


def test_semantic_distillation_excludes_contradictions_void_and_unsupported_classes(ground_truth_loss):
    logits = torch.full((1, T.N_SEM, 2, 2), 6.0)
    logits[0, 0] = torch.tensor([[6.0, -6.0], [-6.0, -6.0]])
    teacher, student = TinyModel(logits=logits), TinyModel()
    batch = semantic_batch([[0, 0], [T.OTHER_LABELED, T.IGNORE]])
    loss, parts = DistillationLoss(semantic_teachers=[spec(teacher)])(student, None, batch, "cpu")
    loss.backward()
    gradient = student.logits.grad
    assert parts["distillation_semantic_pixels"] == 2
    assert parts["distillation_semantic_teacher_pixels"] == {"street": 2}
    assert gradient[0, 0, 0, 0] < 0  # Known positive, agreeing confident teacher.
    assert gradient[0, 0, 1, 0] > 0  # OTHER_LABELED is a known negative.
    assert gradient[0, 0, 0, 1] == 0  # Confident teacher contradicts positive GT.
    assert gradient[0, 0, 1, 1] == 0  # Padding/unknown is never distilled.
    assert torch.count_nonzero(gradient[:, 1:]) == 0  # Unsupported teacher classes.
    assert student.semantic_batches == [1]  # No second student forward/BN update.
    assert teacher.semantic_batches == [1]
    assert all(parameter.grad is None for parameter in teacher.parameters())


def test_teacher_cannot_invent_supervision_for_unannotated_classes(ground_truth_loss):
    teacher = TinyModel(logits=torch.full((1, T.N_SEM, 2, 2), -8.0))
    student = TinyModel()
    supervised = torch.zeros(1, T.N_SEM, dtype=torch.bool)
    supervised[:, 4] = True
    batch = semantic_batch([[T.OTHER_LABELED] * 2] * 2, supervised=supervised)
    loss, parts = DistillationLoss(semantic_teachers=[spec(teacher, classes=(0, 4))])(student, None, batch, "cpu")
    loss.backward()
    assert parts["distillation_semantic_pixels"] == 4
    assert torch.count_nonzero(student.logits.grad[:, :4]) == 0
    assert torch.all(student.logits.grad[:, 4] > 0)


def test_domain_routing_runs_teacher_only_on_matching_samples(ground_truth_loss):
    teacher = TinyModel(logits=torch.full((1, T.N_SEM, 2, 2), 7.0))
    unrelated_teacher = TinyModel(logits=torch.full((1, T.N_SEM, 2, 2), 7.0))
    student = TinyModel()
    batch = semantic_batch([[0] * 2] * 2, batch=3, sources=["outdoor", "glass", "outdoor"])
    loss_fn = DistillationLoss(semantic_teachers=[spec(teacher), spec(unrelated_teacher, name="stairs", sources=("stairs",))])
    loss, parts = loss_fn(student, None, batch, "cpu")
    loss.backward()
    assert teacher.semantic_batches == [2]
    assert unrelated_teacher.semantic_batches == []
    assert parts["distillation_semantic_teacher_pixels"] == {"street": 8}
    assert parts["distillation_semantic_pixels"] == 8


@pytest.mark.parametrize("teacher_value", [0.0, float("nan"), float("inf"), -7.0])
def test_uncertain_nonfinite_or_contradictory_teacher_has_graph_safe_zero(ground_truth_loss, teacher_value):
    teacher = TinyModel(logits=torch.full((1, T.N_SEM, 2, 2), teacher_value))
    student = TinyModel()
    batch = semantic_batch([[0] * 2] * 2)
    loss, parts = DistillationLoss(semantic_teachers=[spec(teacher)])(student, None, batch, "cpu")
    assert torch.isfinite(loss)
    assert parts["distillation_semantic_pixels"] == parts["distillation_semantic"] == 0
    loss.backward()
    assert torch.count_nonzero(student.logits.grad) == 0


def test_empty_batch_does_not_run_teachers_and_keeps_backward_graph(ground_truth_loss):
    student, teacher = TinyModel(), TinyModel()
    loss_fn = DistillationLoss(teacher, [spec(teacher)])
    empty = {"img": torch.zeros(0, 3, 8, 8, dtype=torch.uint8)}
    loss, parts = loss_fn(student, empty, empty, "cpu")
    loss.backward()
    assert loss == 0
    assert parts == {"ground_truth_kept": True}
    assert ground_truth_loss[0][:2] == (None, None)
    assert teacher.feature_calls == 0 and teacher.semantic_batches == []


def test_no_matching_domain_skips_teacher_and_has_zero_loss(ground_truth_loss):
    teacher, student = TinyModel(), TinyModel()
    batch = semantic_batch([[0] * 2] * 2, sources=["unrelated"])
    loss, parts = DistillationLoss(semantic_teachers=[spec(teacher)])(student, None, batch, "cpu")
    loss.backward()
    assert loss == 0 and parts["distillation_semantic_pixels"] == 0
    assert teacher.semantic_batches == []


def test_policy_is_json_safe_and_records_routes_and_masking():
    policy = DistillationLoss(semantic_teachers=[spec(TinyModel(), classes=(4, 0))]).policy()
    assert json.loads(json.dumps(policy)) == policy
    assert policy["semantic_teachers"] == [{"name": "street", "sources": ["outdoor"], "classes": [4, 0]}]
    assert policy["unannotated_classes"] == "excluded"


@pytest.mark.parametrize("kwargs", [{"temperature": 0}, {"temperature": float("nan")},
                                    {"confidence": 0.5}, {"confidence": 1.1},
                                    {"object_weight": -1}, {"semantic_weight": float("inf")}])
def test_invalid_loss_controls_fail_before_training(kwargs):
    with pytest.raises(ValueError):
        DistillationLoss(**kwargs)


@pytest.mark.parametrize("change", [{"classes": [T.N_SEM]}, {"classes": [True]}, {"classes": [0, 0]},
                                     {"sources": []}, {"sources": "outdoor"}, {"name": ""}])
def test_invalid_teacher_routes_fail_before_training(change):
    teacher = spec(TinyModel())
    teacher.update(change)
    with pytest.raises(ValueError):
        DistillationLoss(semantic_teachers=[teacher])


def test_actual_partial_label_ground_truth_loss_is_unchanged_when_teacher_disagrees():
    teacher = TinyModel(logits=torch.full((1, T.N_SEM, 2, 2), -7.0))
    student = TinyModel()
    batch = semantic_batch([[0] * 2] * 2)
    expected, expected_parts = train.compute_losses(student, None, batch, "cpu", w_sem=1.7, pos_weight=2)
    actual, parts = DistillationLoss(semantic_teachers=[spec(teacher)])(
        student, None, batch, "cpu", w_sem=1.7, pos_weight=2)
    torch.testing.assert_close(actual, expected)
    assert parts["semantic"] == expected_parts["semantic"]
    assert parts["semantic_per_class"] == expected_parts["semantic_per_class"]
    assert parts["distillation_semantic_pixels"] == 0
