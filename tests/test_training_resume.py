"""Tiny CPU fixture: full interrupted/resumed training must match an uninterrupted run."""
from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from notebooks.visiona_mtl import train as T


class Samples(Dataset):
    def __len__(self):
        return 9
    def __getitem__(self, i):
        return {"x": torch.tensor([i / 9 + random.random() + np.random.random() + torch.rand(()).item()])}


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.det = torch.nn.Linear(1, 1)
        self.sem = torch.nn.Linear(1, 1)
        self.feature_channels = [1]
    def set_freeze(self, freeze):
        pass
    def frozen_to_eval(self):
        pass


def _seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _loader(seed):
    return DataLoader(Samples(), batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(seed))


def _optimizer(model, lr):
    return torch.optim.AdamW([{"params": list(model.parameters()), "lr": lr, "initial_lr": lr}])


def _loss(model, ib, sb, device, *args):
    # Exercise optimizer moments, Python/NumPy/Torch RNG, dropout-like noise and both loaders.
    x = ib["x"] + sb["x"] + torch.rand(())
    return (model.det(x) + model.sem(x) - 1).square().mean(), {}


def _validation(model):
    random.random()
    np.random.random()
    torch.rand(5)
    return {"score": 1.0, "eligible": True}


@pytest.fixture
def tiny_training(monkeypatch):
    monkeypatch.setattr(T, "make_optimizer", _optimizer)
    monkeypatch.setattr(T, "instance_hyp", lambda: {})
    monkeypatch.setattr(T, "compute_losses", _loss)
    return dict(device=torch.device("cpu"), epochs=5, steps_per_epoch=1, amp=False, warmup_steps=2,
                patience=2, save_every=0, log_every=100)


def test_full_resume_matches_continuous_and_budget_keeps_best(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "make_optimizer", _optimizer)
    monkeypatch.setattr(T, "instance_hyp", lambda: {})
    monkeypatch.setattr(T, "compute_losses", _loss)
    kwargs = dict(device=torch.device("cpu"), epochs=3, steps_per_epoch=3, amp=False, warmup_steps=2,
                  val_fn=_validation, patience=5, save_every=0, log_every=100)
    _seed()
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path / "continuous", **kwargs)
    _seed()
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path / "resumed", time_budget_s=0, **kwargs)
    path = tmp_path / "resumed" / "last_resume.pt"
    interrupted = torch.load(path, weights_only=True)
    assert interrupted["best"] == 1.0 and interrupted["bad"] == 0 and interrupted["step"] == 3
    assert interrupted["progress_best"] == 1.0
    assert interrupted["config"]["early_stopping_policy"] == T.EARLY_STOPPING_POLICY
    assert (tmp_path / "resumed" / "best_resume.pt").exists()
    _seed(999)  # Fresh process/model/loader initialization must not replace the saved training RNG/EMA.
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path / "resumed", resume=path, **kwargs)
    continuous = torch.load(tmp_path / "continuous" / "last_resume.pt", weights_only=True)
    resumed = torch.load(path, weights_only=True)
    assert resumed["epoch"] == 2 and resumed["bad"] == 2 and resumed["step"] == 9
    assert resumed["ema_updates"] == continuous["ema_updates"] == 9
    for key in ("model", "ema"):
        for name, value in continuous[key].items():
            torch.testing.assert_close(value, resumed[key][name], rtol=0, atol=0)
    for key in continuous["optimizer"]["state"]:
        for field, value in continuous["optimizer"]["state"][key].items():
            if torch.is_tensor(value):
                torch.testing.assert_close(value, resumed["optimizer"]["state"][key][field], rtol=0, atol=0)
    assert torch.equal(continuous["rng"]["torch"], resumed["rng"]["torch"])


def test_ineligible_improvement_keeps_learning_without_qualified_best(tmp_path, tiny_training):
    scores = iter([0.39, 0.405, 0.42, 0.425, 0.435])
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path,
          val_fn=lambda model: {"score": next(scores), "eligible": False}, **tiny_training)
    checkpoint = torch.load(tmp_path / "last_resume.pt", weights_only=True)
    assert checkpoint["epoch"] == 4  # Quality gates failed for longer than patience, but learning continued.
    assert checkpoint["progress_best"] == 0.435 and checkpoint["bad"] == 0
    assert checkpoint["validation"]["eligible"] is False
    assert not (tmp_path / "best_resume.pt").exists()
    assert not (tmp_path / "best_instance.pt").exists()
    assert not (tmp_path / "best_semantic_head.pt").exists()


def test_validation_logging_is_concise_and_checkpoint_keeps_full_metrics(tmp_path, tiny_training, capsys):
    result = {"score": 0.4, "eligible": False, "per_set": {"paths": 0.4}, "reasons": ["path recall"],
              "instance": {"map50": 0.7}, "diagnostic_path": "validation_diagnostics/validation_0001.json",
              "semantic": {"paths": {"per_class": {"path": {"recall": 0.6}},
                                      "detail_marker": "large-nested-semantic-metrics"}}}
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path, val_fn=lambda model: result,
          **{**tiny_training, "epochs": 1})
    output = capsys.readouterr().out
    assert "large-nested-semantic-metrics" not in output
    for key in ("score", "per_set", "eligible", "reasons", "instance", "diagnostic_path"):
        assert key in output
    checkpoint = torch.load(tmp_path / "last_resume.pt", weights_only=True)
    assert checkpoint["validation"] == result
    assert "semantic" in result  # Logging must not mutate the validator's result.


@pytest.mark.parametrize("non_improvement", [0.42, float("nan"), float("inf"), None])
def test_patience_stops_unqualified_plateau_and_nonfinite_scores(tmp_path, tiny_training, non_improvement):
    scores = iter([0.4, 0.42, non_improvement, 0.41])
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path,
          val_fn=lambda model: {"score": next(scores), "eligible": False}, **tiny_training)
    checkpoint = torch.load(tmp_path / "last_resume.pt", weights_only=True)
    assert checkpoint["epoch"] == 3 and checkpoint["step"] == 4
    assert checkpoint["progress_best"] == 0.42 and checkpoint["bad"] == tiny_training["patience"]
    assert not (tmp_path / "best_resume.pt").exists()


def test_qualified_selection_is_separate_from_learning_progress(tmp_path, tiny_training):
    results = iter([{"score": 0.4, "eligible": True}, {"score": 0.5, "eligible": False},
                    {"score": 0.45, "eligible": True}])
    prior_qualified_best = []

    def validation(model):
        prior_qualified_best.append(validation.best_score)
        return next(results)

    validation.best_score = None
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path, val_fn=validation,
          **{**tiny_training, "epochs": 3})
    best = torch.load(tmp_path / "best_resume.pt", weights_only=True)
    last = torch.load(tmp_path / "last_resume.pt", weights_only=True)
    assert prior_qualified_best == [-1e9, 0.4, 0.4]
    assert best["epoch"] == 2 and best["best"] == 0.45 and best["validation"]["eligible"] is True
    assert last["progress_best"] == 0.5 and last["bad"] == 1


def test_unqualified_progress_and_patience_resume_faithfully(tmp_path, tiny_training):
    def validation(scores):
        values = iter(scores)
        return lambda model: {"score": next(values), "eligible": False}

    _seed()
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path / "continuous",
          val_fn=validation([0.4, 0.42, 0.42, 0.42]), **tiny_training)
    _seed()
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path / "resumed", time_budget_s=0,
          val_fn=validation([0.4]), **tiny_training)
    path = tmp_path / "resumed" / "last_resume.pt"
    _seed(999)
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path / "resumed", resume=path,
          val_fn=validation([0.42, 0.42, 0.42]), **tiny_training)
    continuous = torch.load(tmp_path / "continuous" / "last_resume.pt", weights_only=True)
    resumed = torch.load(path, weights_only=True)
    assert resumed["epoch"] == continuous["epoch"] == 3
    assert resumed["progress_best"] == continuous["progress_best"] == 0.42
    assert resumed["bad"] == continuous["bad"] == 2
    assert resumed["ema_updates"] == continuous["ema_updates"] == 4
    for key in ("model", "ema"):
        for name, value in continuous[key].items():
            torch.testing.assert_close(value, resumed[key][name], rtol=0, atol=0)
    assert torch.equal(continuous["rng"]["torch"], resumed["rng"]["torch"])
    assert not (tmp_path / "resumed" / "best_resume.pt").exists()

    # A completed plateau must not restart just because the checkpoint is loaded again.
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path / "resumed", resume=path,
          val_fn=lambda model: pytest.fail("exhausted patience unexpectedly resumed validation"), **tiny_training)
    assert torch.load(path, weights_only=True)["step"] == 4


@pytest.mark.parametrize("legacy_field", ["progress_best", "early_stopping_policy"])
def test_previous_stopping_policy_requires_new_run(tmp_path, tiny_training, legacy_field):
    T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path, time_budget_s=0,
          val_fn=_validation, **tiny_training)
    path = tmp_path / "last_resume.pt"
    checkpoint = torch.load(path, weights_only=True)
    if legacy_field == "early_stopping_policy":
        checkpoint["config"].pop(legacy_field)
    else:
        checkpoint.pop(legacy_field)
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="incomplete legacy checkpoint|schedule/config differs"):
        T.fit(Toy(), _loader(1), _loader(2), out_dir=tmp_path, resume=path,
              val_fn=_validation, **tiny_training)


def test_legacy_partial_resume_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "instance_hyp", lambda: {})
    model = Toy()
    path = tmp_path / "legacy.pt"
    torch.save({"model": model.state_dict(), "epoch": 0}, path)
    with pytest.raises(ValueError, match="incomplete legacy checkpoint"):
        T.fit(model, _loader(1), _loader(2), torch.device("cpu"), 2, 1, tmp_path, resume=path)
