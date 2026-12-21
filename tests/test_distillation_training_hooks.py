"""A changed teacher/objective cannot silently reuse an optimizer trajectory."""
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from notebooks.visiona_mtl import train as T
from notebooks.visiona_mtl import workflow as W


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.det = torch.nn.Linear(1, 1)
        self.sem = torch.nn.Linear(1, 1)
        self.feature_channels = [1]

    def set_freeze(self, _):
        pass

    def frozen_to_eval(self):
        pass


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setattr(T, "instance_hyp", lambda: {})
    monkeypatch.setattr(T, "make_optimizer", lambda model, lr: torch.optim.AdamW(
        [{"params": list(model.parameters()), "lr": lr, "initial_lr": lr}]))
    loader = DataLoader(TensorDataset(torch.ones(2, 1)), batch_size=1)
    return loader, dict(device=torch.device("cpu"), epochs=2, steps_per_epoch=1,
                        amp=False, patience=5, warmup_steps=0, out_dir=tmp_path, save_every=0)


def objective(model, instance, semantic, device, *weights):
    return (model.det(instance[0]) + model.sem(semantic[0])).square().mean(), {"kd": 1.0}


def test_custom_objective_identity_is_saved_and_changed_teacher_cannot_resume(setup):
    loader, options = setup
    identity = {"policy": "test_kd", "teacher_sha256": "a" * 64}
    T.fit(Toy(), loader, loader, loss_fn=objective, loss_signature=identity,
          time_budget_s=0, **options)
    path = options["out_dir"] / "last_resume.pt"
    saved = torch.load(path, weights_only=True)
    assert saved["config"]["loss_signature"] == identity
    assert saved["step"] == 1
    with pytest.raises(ValueError, match="config differs"):
        T.fit(Toy(), loader, loader, resume=path, loss_fn=objective,
              loss_signature={**identity, "teacher_sha256": "b" * 64}, **options)
    T.fit(Toy(), loader, loader, resume=path, loss_fn=objective,
          loss_signature=identity, **options)
    assert torch.load(path, weights_only=True)["step"] == 2


@pytest.mark.parametrize("kwargs", [{"loss_fn": objective}, {"loss_signature": {"policy": "x"}},
                                     {"loss_fn": objective, "loss_signature": {}},
                                     {"loss_fn": objective, "loss_signature": {"weight": float("nan")}}])
def test_unbound_or_invalid_custom_objective_is_rejected_before_training(setup, kwargs):
    loader, options = setup
    with pytest.raises(ValueError):
        T.fit(Toy(), loader, loader, **kwargs, **options)
    assert not (options["out_dir"] / "last_resume.pt").exists()


@pytest.mark.parametrize("entrypoint", [W.evaluate, W.write_final])
@pytest.mark.parametrize("validation", [
    {"eligible": True, "selection_role": "specialist_teacher_only"},
    {"eligible": True, "deployment_qualified": False},
])
def test_teacher_eligibility_cannot_be_used_for_joint_evaluation_or_export(tmp_path, entrypoint, validation):
    cfg = W.make_config(ckpt=tmp_path, final=tmp_path / "final", name="teacher", device="cpu")
    out = tmp_path / "teacher"
    out.mkdir()
    torch.save({"checkpoint_version": 2, "validation": validation}, out / "best_resume.pt")
    with pytest.raises(ValueError, match="specialist teacher qualification"):
        if entrypoint is W.evaluate:
            entrypoint(cfg, {}, include_final_test=True)
        else:
            entrypoint(cfg)
    assert not cfg["final"].exists()
