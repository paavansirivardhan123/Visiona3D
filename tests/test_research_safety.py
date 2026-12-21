"""Research regressions: protect labels/test splits, checkpoint eligibility and archive destinations."""
from __future__ import annotations

import io
import json
import stat
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from notebooks.visiona_mtl import convert as C, data as D, own_frames as O, pipeline as P, workflow as W


def _pair(root, stem="one", suffix="jpg"):
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    image = np.arange(32 * 48 * 3, dtype=np.uint16).reshape(32, 48, 3).astype(np.uint8)
    cv2.imwrite(str(root / "images" / f"{stem}.{suffix}"), image)
    cv2.imwrite(str(root / "labels" / f"{stem}.png"), np.zeros((32, 48), np.uint8))
    return {"image": f"images/{stem}.{suffix}", "sem_mask": f"labels/{stem}.png", "source": "ade20k", "supervised": list(range(8))}


def test_augmentation_advances_but_replays_by_epoch(tmp_path):
    record = _pair(tmp_path)
    first = D.SemanticDataset([record], tmp_path, imgsz=32, seed=5)
    replay = D.SemanticDataset([record], tmp_path, imgsz=32, seed=5)
    a, b = first[0]["img"], first[0]["img"]
    assert not torch.equal(a, b)
    assert torch.equal(a, replay[0]["img"])
    assert torch.equal(b, replay[0]["img"])
    first.set_epoch(1)
    replay.set_epoch(1)
    assert torch.equal(first[0]["img"], replay[0]["img"])


def test_instance_epoch_reset_covers_vendor_buffer_and_private_rng():
    class PrivateTransform:
        def set_random_seed(self, seed):
            self.rng = np.random.default_rng(seed)
    class VendorDataset:
        cache = False
        def __init__(self):
            self.buffer = [99]
            self.ims, self.im_hw0, self.im_hw = ["stale"], ["stale"], ["stale"]
            self.transforms = PrivateTransform()
        def __len__(self):
            return 1
        def __getitem__(self, index):
            value = self.transforms.rng.random() + len(self.buffer)
            self.buffer.append(index)
            return value
    continued = D.EpochInstanceDataset(VendorDataset(), seed=3)
    continued[0]
    continued[0]
    continued.set_epoch(1)
    resumed = D.EpochInstanceDataset(VendorDataset(), seed=3)
    resumed.set_epoch(1)
    assert continued[0] == resumed[0]
    assert continued.dataset.ims == [None]


def test_missing_and_malformed_polygons_never_become_negative_labels(tmp_path):
    _pair(tmp_path)
    out = tmp_path / "converted"
    args = ("stairs_kaist", tmp_path / "images", tmp_path / "labels", out, {0: "staircase"}, tmp_path)
    with pytest.raises(ValueError, match="missing label"):
        C.convert_yolo_polygons(*args)
    label = tmp_path / "labels" / "one.txt"
    label.write_text("0 0.1 0.1 0.9 0.1 0.5 0.9\n0 0.1 0.2 0.3 0.4\n")
    with pytest.raises(ValueError, match="expected a polygon"):
        C.convert_yolo_polygons(*args)
    records, counts, skipped = C.convert_yolo_polygons(*args, strict=False)
    assert records == [] and counts.sum() == 0 and skipped == 1
    assert not (out / "sem" / "one.png").exists()
    label.write_text("")
    records, counts, skipped = C.convert_yolo_polygons(*args)
    assert len(records) == 1 and counts[254] == 32 * 48 and skipped == 0


@pytest.mark.parametrize("row", ["0 0 0 1 0 nan 1", "0.5 0 0 1 0 1 1", "0 0 0 2 0 1 1", "0 0 0 0 0 0 0"])
def test_invalid_polygon_numbers_rejected(tmp_path, row):
    _pair(tmp_path)
    (tmp_path / "labels" / "one.txt").write_text(row)
    with pytest.raises(ValueError, match="invalid annotation"):
        C.convert_yolo_polygons("stairs_kaist", tmp_path / "images", tmp_path / "labels", tmp_path / "out", {0: "staircase"}, tmp_path)


def test_conversion_rejects_failed_write_and_bad_pair(tmp_path, monkeypatch):
    _pair(tmp_path)
    lut = np.arange(256, dtype=np.uint8)
    monkeypatch.setattr(C.cv2, "imwrite", lambda *a, **k: False)
    with pytest.raises(OSError, match="could not write"):
        C.convert_png_masks("ade20k", tmp_path / "images", tmp_path / "labels", tmp_path / "out", lut, tmp_path)


def test_own_label_validation_requires_every_frame_and_readable_images(tmp_path):
    _pair(tmp_path, "one", "png")
    _pair(tmp_path, "two", "jpeg")
    assert O.validate_own_labels(tmp_path, "labels")["ok"]
    (tmp_path / "labels" / "two.png").unlink()
    report = O.validate_own_labels(tmp_path, "labels")
    assert not report["ok"] and report["missing"] == ["two.jpeg"]
    cv2.imwrite(str(tmp_path / "labels" / "two.png"), np.zeros((32, 48), np.uint8))
    (tmp_path / "images" / "two.jpeg").write_bytes(b"broken image")
    report = O.validate_own_labels(tmp_path, "labels")
    assert not report["ok"] and report["unreadable"] == ["two.jpeg"]


@pytest.mark.parametrize("name", ["../outside.txt", "/outside.txt", "C:/outside.txt", "C:outside.txt", "..\\outside.txt", "dir/../../outside.txt", "file:stream", "\\\\server\\share\\file", "dir/CON", "dir/name. "])
def test_archive_paths_rejected_before_network_or_writes(tmp_path, monkeypatch, name):
    info = zipfile.ZipInfo(name)
    monkeypatch.setattr(P, "HTTPRangeFile", lambda *a: pytest.fail("unsafe archive must be rejected before network"))
    with pytest.raises(ValueError):
        P.fetch_zip_members("unused", [info], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_local_zip_prevalidates_all_members_and_rejects_symlinks(tmp_path):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("safe/file.txt", "ok")
        link = zipfile.ZipInfo("link")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(link, "../outside")
    archive.seek(0)
    with pytest.raises(ValueError, match="unsupported archive member"):
        P.extract_zip_safely(archive, tmp_path)
    assert not (tmp_path / "safe").exists()


def test_custom_zip_checks_existing_crc_and_accepts_iterators(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("dir/file.txt", b"right")
    raw = archive.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        infos = zf.infolist()
    class Range:
        def __init__(self, *args):
            pass
        def _range(self, start, end):
            return raw[start:end + 1]
    monkeypatch.setattr(P, "HTTPRangeFile", Range)
    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "file.txt").write_bytes(b"wrong")
    assert P.fetch_zip_members("unused", iter(infos), tmp_path, retries=1) == (1, [])
    assert (tmp_path / "dir" / "file.txt").read_bytes() == b"right"


def test_holdout_is_stable_disjoint_and_grouped():
    records = [{"image": f"frame{i}", "route_id": f"route{i // 3}"} for i in range(12)]
    train, val = W.stable_holdout(records, fraction=0.25, seed=7)
    train2, val2 = W.stable_holdout(list(reversed(records)), fraction=0.25, seed=7)
    assert {r["image"] for r in train} == {r["image"] for r in train2}
    assert {r["image"] for r in val} == {r["image"] for r in val2}
    assert not {r["route_id"] for r in train} & {r["route_id"] for r in val}
    assert "gdd_test" not in W.SEMANTIC_VAL and "gdd_val" in W.SEMANTIC_VAL
    assert W.SEMANTIC_TEST == ("gdd_test",)
    with pytest.raises(ValueError, match="final test"):
        P.make_semantic_val_fn({"gdd_test": [{}]}, Path("."), torch.device("cpu"))


def test_glass_test_remains_untouched_by_loading_training_splits(tmp_path, monkeypatch):
    for source, n in (("gdd_train", 20), ("gdd_test", 4), ("hf_sidewalk", 20)):
        rows = [{"source": source, "image": f"{source}/image{i}.jpg", "sem_mask": f"{source}/mask{i}.png",
                 "supervised": [4]} for i in range(n)]
        C.write_coverage(tmp_path / "_converted" / source / "coverage.jsonl", rows)
    monkeypatch.setattr(P, "convert_all", lambda *a, **k: None)
    cfg = {"data": tmp_path, "lib": tmp_path, "validation_fraction": 0.2, "split_seed": 8}
    records = W.load_records(cfg)
    assert len(records["gdd_train"]) == 16 and len(records["gdd_val"]) == 4
    assert len(records["gdd_test"]) == 4
    assert records == W.load_records(cfg)
    manifest = json.loads((tmp_path / "_converted" / "split_manifest.json").read_text())
    assert manifest["_policy"]["final_test"] == ["gdd_test"]


def test_experiment_manifest_detects_in_place_label_changes(tmp_path):
    record = _pair(tmp_path)
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"model contents")
    out = tmp_path / "run"
    out.mkdir()
    cfg = {"data": tmp_path, "base_weights": weights}
    W._write_experiment_manifest(cfg, {"train": [record]}, out)
    W._write_experiment_manifest(cfg, {"train": [record]}, out)
    (tmp_path / record["sem_mask"]).write_bytes(b"changed label contents")
    with pytest.raises(ValueError, match="differs from this run"):
        W._write_experiment_manifest(cfg, {"train": [record]}, out)


@pytest.mark.parametrize("mutation", ["label", "membership", "augmentation"])
def test_manifest_binds_instance_training_labels_membership_and_augmentation(tmp_path, mutation):
    record = _pair(tmp_path)
    image = tmp_path / record["image"]
    label = tmp_path / "labels" / "one.txt"
    label.write_text("0 0.1 0.1 0.9 0.1 0.5 0.9")
    weights, yaml = tmp_path / "weights.pt", tmp_path / "data.yaml"
    weights.write_bytes(b"model contents")
    yaml.write_text("train: images/one.jpg")
    loader = SimpleNamespace(dataset=SimpleNamespace(im_files=[image], label_files=[label]),
                             visiona_data_yaml=yaml, visiona_data_config={"mosaic": 1.0, "seed": 0})
    out = tmp_path / "run"
    out.mkdir()
    cfg = {"data": tmp_path, "base_weights": weights}
    W._write_experiment_manifest(cfg, {}, out, loader)
    if mutation == "label":
        label.write_text("0 0.2 0.2 0.9 0.1 0.5 0.9")
    elif mutation == "membership":
        other = tmp_path / "images" / "other.jpg"
        other.write_bytes(image.read_bytes())
        loader.dataset.im_files = [other]
    else:
        loader.visiona_data_config["mosaic"] = 0.0
    with pytest.raises(ValueError, match="differs from this run"):
        W._write_experiment_manifest(cfg, {}, out, loader)


def test_final_export_rejects_ineligible_checkpoint(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    torch.save({"checkpoint_version": 2, "validation": {"eligible": False}}, run / "best_resume.pt")
    with pytest.raises(ValueError, match="selection gates"):
        W.write_final({"name": "run", "ckpt": tmp_path, "final": tmp_path / "final"})
    assert not (tmp_path / "final").exists()


def _metrics():
    return {"set": {"miou": 0.8, "false_walkable_of_predicted_walkable": 0.01,
                    "per_class": {
                        "floor": {"ground_truth_pixels": 100, "pixel_recall": 0.8},
                        "walkable_path": {"ground_truth_pixels": 100, "pixel_recall": 0.8, "iou": 0.7},
                        "glass": {"ground_truth_pixels": 100, "pixel_miss_rate": 0.1},
                        "staircase": {"ground_truth_pixels": 100, "pixel_miss_rate": 0.1}}}}


def test_checkpoint_selection_requires_instance_retention_and_hazard_limits():
    base = {"box_map50_95": 0.5, "mask_map50_95": 0.4}
    assert P.checkpoint_eligibility(_metrics(), base, base)[0]
    assert not P.checkpoint_eligibility(_metrics(), {**base, "mask_map50_95": 0.2}, base)[0]
    metrics = _metrics()
    metrics["set"]["false_walkable_of_predicted_walkable"] = 0.5
    assert not P.checkpoint_eligibility(metrics, base, base)[0]
    metrics = _metrics()
    metrics["set"]["per_class"]["glass"]["pixel_miss_rate"] = 0.8
    assert not P.checkpoint_eligibility(metrics, base, base)[0]
    assert not P.checkpoint_eligibility({}, base, base)[0]


def test_instance_validation_only_runs_for_semantic_candidates(monkeypatch):
    metrics = _metrics()["set"]
    monkeypatch.setattr(P, "unified_predict_fn", lambda *a, **k: None)
    monkeypatch.setattr(P, "evaluate_semantic_records", lambda *a, **k: metrics)
    base = {"box_map50_95": 0.5, "mask_map50_95": 0.4}
    calls = []
    fn = P.make_semantic_val_fn({"val": [{}]}, Path("."), torch.device("cpu"),
                              instance_val_fn=lambda m: calls.append(1) or base, baseline=base)
    model = torch.nn.Linear(1, 1)
    assert fn(model)["eligible"]
    fn.best_score = 0.9
    assert not fn(model)["eligible"]
    assert calls == [1]
    assert model.training
