"""Portable experiment setup, leakage boundaries and staged training contracts."""
from pathlib import Path
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from notebooks.visiona_mtl import convert as C, taxonomy as T, workflow as W, train as training


@pytest.fixture
def config(tmp_path):
    weights = tmp_path / "base.pt"
    weights.write_bytes(b"local test model identifier")
    return W.make_config(lib=tmp_path, data=tmp_path / "data", ckpt=tmp_path / "checkpoints",
                         final=tmp_path / "final", base_weights=weights, name="new_experiment",
                         device="cpu", cpu_threads=2, seed=17, instance_val_images=2)


@pytest.fixture(autouse=True)
def restore_randomness():
    state = training._rng_state()
    deterministic = torch.are_deterministic_algorithms_enabled()
    yield
    training._restore_rng(state)
    torch.use_deterministic_algorithms(deterministic)


def test_declared_seed_reconstructs_all_three_random_streams(config):
    def sample():
        return random.random(), np.random.random(), torch.rand(4)
    W.seed_experiment(config)
    first = sample()
    W.seed_experiment(config)
    second = sample()
    assert first[:2] == second[:2]
    torch.testing.assert_close(first[2], second[2], rtol=0, atol=0)


@pytest.mark.parametrize("seed", [-1, True, 2**32, 1.5])
def test_invalid_seed_fails_before_training(config, seed):
    with pytest.raises(ValueError, match="seed"):
        W.seed_experiment({**config, "seed": seed})


def test_stage_transfer_loads_weights_without_optimizer_or_rng(tmp_path):
    model = torch.nn.Linear(2, 1)
    raw = {name: torch.ones_like(value) for name, value in model.state_dict().items()}
    ema = {name: torch.full_like(value, 2) for name, value in model.state_dict().items()}
    path = tmp_path / "old_stage.pt"
    torch.save({"checkpoint_version": 2, "model": raw, "ema": ema, "epoch": 99}, path)
    W.initialize_stage_weights(model, path)
    assert torch.all(model.weight == 2)
    W.initialize_stage_weights(model, path, use_ema=False)
    assert torch.all(model.weight == 1)
    torch.save({"model": raw}, path)
    with pytest.raises(ValueError, match="version-2"):
        W.initialize_stage_weights(model, path)


def test_training_forwards_device_seed_loss_controls_and_explicit_unfreeze(config, monkeypatch):
    captured = {}
    fake_loader = SimpleNamespace()

    def instance(*args, **kwargs):
        captured["instance"] = kwargs
        return fake_loader, {}

    def semantic(*args, **kwargs):
        captured["semantic"] = kwargs
        return fake_loader

    def fit(*args, **kwargs):
        captured["device"] = str(args[3])
        captured["fit"] = kwargs

    monkeypatch.setattr(W.D, "make_instance_loader", instance)
    monkeypatch.setattr(W.D, "make_semantic_loader", semantic)
    monkeypatch.setattr(W, "_write_experiment_manifest", lambda *args: None)
    monkeypatch.setattr(W, "_selection_validator", lambda *_: ({}, lambda _: {}))
    monkeypatch.setattr(W.P, "make_semantic_val_fn", lambda *args, **kwargs: None)
    monkeypatch.setattr(W, "UnifiedYOLO26", lambda *_: torch.nn.Linear(2, 1))
    monkeypatch.setattr(training, "fit", fit)
    records = {"gdd_train": [{"image": "train.jpg"}], "gdd_val": [{"image": "val.jpg"}]}
    out = W.train({**config, "w_sem": 2.5, "lr": 1e-4}, records, freeze=None)
    assert out == config["ckpt"] / config["name"]
    assert captured["device"] == "cpu"
    assert captured["instance"]["overrides"]["seed"] == captured["semantic"]["seed"] == 17
    assert captured["fit"]["freeze"] is None
    assert captured["fit"]["lr"] == 1e-4 and captured["fit"]["w_sem"] == 2.5


def test_existing_resume_uses_faithful_state_instead_of_stage_initialization(config, monkeypatch):
    out = config["ckpt"] / config["name"]
    out.mkdir()
    (out / "last_resume.pt").write_bytes(b"existing resume is passed through to fit")
    initialization = out.parent / "previous_stage.pt"
    initialization.write_bytes(b"new run initializer")
    captured = []
    monkeypatch.setattr(W.D, "make_instance_loader", lambda *a, **k: (None, {}))
    monkeypatch.setattr(W.D, "make_semantic_loader", lambda *a, **k: None)
    monkeypatch.setattr(W, "_write_experiment_manifest", lambda *a: None)
    monkeypatch.setattr(W, "_selection_validator", lambda *a: ({}, None))
    monkeypatch.setattr(W.P, "make_semantic_val_fn", lambda *a, **k: None)
    monkeypatch.setattr(W, "UnifiedYOLO26", lambda *_: object())
    monkeypatch.setattr(W, "initialize_stage_weights", lambda *a, **k: pytest.fail("resume may not reinitialize weights"))
    monkeypatch.setattr(training, "fit", lambda *a, **k: captured.append(k))
    W.train({**config, "init_checkpoint": initialization}, {})
    assert captured[0]["resume"] == out / "last_resume.pt"


def test_instance_selection_and_final_test_are_disjoint_and_portable(config, monkeypatch):
    images = [str(config["data"] / "coco" / "images" / "val2017" / f"{n:012}.jpg") for n in range(6)]
    monkeypatch.setattr(W.D, "make_instance_loader", lambda *a, **k: (SimpleNamespace(dataset=SimpleNamespace(im_files=images)), {}))
    out = config["ckpt"] / config["name"]
    out.mkdir()
    _, selected = W._evaluation_instance_yaml(config, out)
    _, final = W._evaluation_instance_yaml(config, out, final_test=True)
    assert len(selected) == 2 and len(final) == 4
    assert not set(selected) & set(final)
    portable = {**config, "data": Path("/other/gpu/mount")}
    other = [str(portable["data"] / Path(path).name) for path in images]
    monkeypatch.setattr(W.D, "make_instance_loader", lambda *a, **k: (SimpleNamespace(dataset=SimpleNamespace(im_files=other)), {}))
    _, alternate = W._evaluation_instance_yaml(portable, out)
    assert {Path(p).name for p in selected} == {Path(p).name for p in alternate}


def test_loading_removes_augmented_stair_leakage_and_repairs_partial_supervision(config, monkeypatch):
    def row(source, filename):
        return {"source": source, "image": filename, "sem_mask": filename + ".png", "supervised": list(range(8))}
    coverage = config["data"] / "_converted"
    C.write_coverage(coverage / "stairs_kaist_train" / "coverage.jsonl",
                     [row("stairs_kaist", "train/a_jpg.rf.aaa.jpg"), row("stairs_kaist", "train/b_jpg.rf.bbb.jpg")])
    C.write_coverage(coverage / "stairs_kaist_valid" / "coverage.jsonl", [row("stairs_kaist", "valid/a_jpg.rf.ccc.jpg")])
    C.write_coverage(coverage / "hf_sidewalk" / "coverage.jsonl",
                     [row("hf_sidewalk", f"walkway/{n}.jpg") for n in range(10)])
    monkeypatch.setattr(W.P, "convert_all", lambda *a, **k: None)
    records = W.load_records(config)
    assert [r["image"] for r in records["stairs_kaist_train"]] == ["train/b_jpg.rf.bbb.jpg"]
    assert not {r["group_id"] for r in records["stairs_kaist_train"]} & {r["group_id"] for r in records["stairs_kaist_valid"]}
    for item in records["hf_sidewalk"] + records["hf_sidewalk_val"]:
        assert T.SEM_ID["glass"] not in item["supervised"]
        assert T.SEM_ID["floor"] not in item["supervised"]
    policy = json.loads((coverage / "split_manifest.json").read_text())["_policy"]
    assert policy["stairs_augmented_training_records_removed"] == 1


@pytest.mark.parametrize("scale_after,expected", [(4, False), (8, True), (16, True)])
def test_amp_overflow_can_skip_optimizer_without_advancing_ema(scale_after, expected):
    model = torch.nn.Linear(2, 1)
    model(torch.ones(1, 2)).sum().backward()

    class Scaler:
        scale = 8
        def unscale_(self, _):
            pass
        def get_scale(self):
            return self.scale
        def step(self, _):
            pass
        def update(self):
            self.scale = scale_after

    assert training.optimizer_step(model, None, Scaler(), amp_enabled=True, clip=10) is expected


def test_nonfinite_full_precision_gradient_fails_instead_of_silently_training():
    model = torch.nn.Linear(2, 1)
    model.weight.grad = torch.full_like(model.weight, float("inf"))
    scaler = torch.amp.GradScaler(enabled=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    with pytest.raises(RuntimeError, match="non-finite"):
        training.optimizer_step(model, optimizer, scaler, amp_enabled=False, clip=10)


def test_nested_bdd_records_require_readiness_and_are_included(config, monkeypatch):
    from notebooks.visiona_mtl import dataset_setup as setup
    coverage = config["data"] / "_converted" / "bdd100k"
    for split in ("train", "val"):
        C.write_coverage(coverage / split / "coverage.jsonl", [{
            "source": "bdd100k", "image": f"bdd100k/{split}/a.jpg",
            "sem_mask": f"bdd100k/{split}/a.png", "supervised": list(T.SUPERVISED["bdd100k"])}])
    monkeypatch.setattr(W.P, "convert_all", lambda *a, **k: None)
    checked = []
    monkeypatch.setattr(setup, "validate_bdd100k_ready", lambda root: checked.append(root))
    records = W.load_records(config)
    assert checked == [config["data"]]
    assert len(records["bdd100k_train"]) == len(records["bdd100k_val"]) == 1
    assert records["bdd100k_val"][0]["image"] == "bdd100k/val/a.jpg"

    def incomplete(_):
        raise setup.DatasetSetupError("incomplete preparation")
    monkeypatch.setattr(setup, "validate_bdd100k_ready", incomplete)
    with pytest.raises(setup.DatasetSetupError, match="incomplete"):
        W.load_records(config)


def test_known_duplicate_excludes_training_copy_only_when_both_hashes_match(config, monkeypatch):
    base = config["data"]
    base.mkdir(parents=True)
    for image in ("train.jpg", "validation.jpg"):
        (base / image).write_bytes(b"same official photo")
    coverage = base / "_converted"
    for split, image in (("ade20k_train", "train.jpg"), ("ade20k_val", "validation.jpg")):
        C.write_coverage(coverage / split / "coverage.jsonl", [{"source": "ade20k", "image": image,
            "sem_mask": image + ".png", "supervised": list(range(8))}])
    plan = config["lib"] / "analysis/known_duplicate_exclusions.json"
    plan.parent.mkdir(parents=True)
    plan.write_text(json.dumps({"schema_version": 1, "entries": [{"train_split": "ade20k_train",
        "holdout_split": "ade20k_val", "train_image": "train.jpg", "holdout_image": "validation.jpg",
        "sha256": W.file_hash(base / "train.jpg")}]}))
    monkeypatch.setattr(W.P, "convert_all", lambda *a, **k: None)
    records = W.load_records(config)
    assert records["ade20k_train"] == []
    assert len(records["ade20k_val"]) == 1
    assert (base / "train.jpg").is_file()
    (base / "train.jpg").write_bytes(b"different release or corrected image")
    assert len(W.load_records(config)["ade20k_train"]) == 1


def test_evaluation_uses_one_resume_for_both_heads(config, monkeypatch):
    import ultralytics
    out = config["ckpt"] / config["name"]
    out.mkdir(parents=True)
    checkpoint = out / "best_resume.pt"
    torch.save({"checkpoint_version": 2, "model": {}}, checkpoint)
    # Deliberately omit best_instance.pt: it may be absent/stale after interruption.
    model = SimpleNamespace(det=torch.nn.Linear(2, 1))
    loaded, wrappers = [], []

    def load(path, weights, device):
        loaded.append(path)
        return model

    class Wrapper:
        def __init__(self, weights):
            assert str(weights) == str(config["base_weights"])
            self.model = None
            wrappers.append(self)
        def val(self, **kwargs):
            return SimpleNamespace(box=SimpleNamespace(map=.4), seg=SimpleNamespace(map=.3))

    monkeypatch.setattr(ultralytics, "YOLO", Wrapper)
    monkeypatch.setattr(W, "load_unified", load)
    monkeypatch.setattr(W, "_evaluation_instance_yaml", lambda *a, **k: (out / "data.yaml", ["a.jpg"]))
    monkeypatch.setattr(W.P, "unified_predict_fn", lambda candidate, *a: candidate)
    report = W.evaluate(config, {})
    assert loaded == [checkpoint]
    assert any(isinstance(wrapper.model, torch.nn.Linear) for wrapper in wrappers)
    assert report["checkpoint_sha256"] == W.file_hash(checkpoint)
