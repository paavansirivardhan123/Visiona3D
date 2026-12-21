"""High-level steps used by the notebook, so the notebook itself stays short.

Every function takes the config dict from `make_config()`. Nothing here runs on import. Training only happens in `train()`.
"""
from __future__ import annotations

import json
import hashlib
import copy
import importlib.metadata
import platform
import os
import random
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import torch

from . import convert as C
from . import data as D
from . import pipeline as P
from .model import UnifiedYOLO26, export_onnx, load_unified
from . import taxonomy as T

SEMANTIC_VAL = ("coco_stuff_val", "ade20k_val", "gdd_val", "stairs_kaist_valid", "hf_sidewalk_val", "bdd100k_val")
SEMANTIC_TEST = ("gdd_test",)  # Final reporting only; never consulted by train/threshold/checkpoint selection.
SOURCE_WEIGHTS = {"coco_stuff_train": 0.25, "ade20k_train": 0.20, "gdd_train": 0.10,
                  "stairs_kaist_train": 0.10, "hf_sidewalk": 0.15, "bdd100k_train": 0.20}
STUFF_URL = "https://calvin-vision.net/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip"
LABELS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-segments.zip"
ADE_URL = "https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"


def make_config(**overrides) -> dict:
    """Paths and training settings. Override any key by keyword."""
    lib = Path(__file__).resolve().parents[1]                     # .../notebooks
    cfg = dict(
        lib=lib, data=lib / "Datasets", base_weights=lib.parent / "weights" / "yolo26n-seg.pt",
        ckpt=lib / "work" / "checkpoints", final=lib / "work" / "final",
        name="E1b_frozen_backbone_sidewalk", freeze=11,
        imgsz=320, batch=4, steps_per_epoch=500, epochs=20, time_budget_hours=9.0, patience=8,
        workers=0 if sys.platform == "win32" else 2, n_coco_images=20000, val_per_set=50, eval_limit=300,
        split_seed=0, validation_fraction=0.1, semantic_groups=None, instance_val_images=100,
        min_instance_retention=0.95, max_false_walkable=0.05, max_hazard_miss=0.20,
        min_path_recall=0.60, min_path_iou=0.30, min_floor_recall=0.60,
        device="cpu", cpu_threads=None, seed=0, deterministic=True,
        init_checkpoint=None, init_use_ema=True, lr=2e-4, w_inst=1.0, w_sem=1.0,
        amp=True, warmup_steps=300, pos_weight=None, clip=10.0,
    )
    cfg.update(overrides)
    for k in ("lib", "data", "base_weights", "ckpt", "final"):
        cfg[k] = Path(cfg[k])
    cfg["ckpt"].mkdir(parents=True, exist_ok=True)
    return cfg


def training_device(cfg):
    """Resolve an explicit compute policy without fetching weights or data."""
    from perception.execution import InferenceExecutionConfig, configure_inference
    report = configure_inference(InferenceExecutionConfig(cfg.get("device", "cpu"), cfg.get("cpu_threads")))
    return torch.device(report["resolved_device"])


def seed_experiment(cfg):
    seed = cfg.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    if cfg.get("deterministic", True):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    # Unsupported deterministic kernels fail explicitly; a published experiment
    # must record an intentional opt-out instead of silently changing policy.
    torch.use_deterministic_algorithms(bool(cfg.get("deterministic", True)))
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


def semantic_split_names(cfg, role):
    default = SEMANTIC_VAL if role == "val" else SEMANTIC_TEST
    return tuple(cfg.get(f"semantic_{role}_sets", default))


def initialize_stage_weights(model, checkpoint_path, *, use_ema=True):
    """Transfer weights to a NEW stage, without inheriting optimizer/RNG/epoch."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("checkpoint_version") != 2 or "model" not in checkpoint:
        raise ValueError("stage initialization requires a version-2 unified checkpoint")
    state = checkpoint.get("ema") if use_ema else None
    model.load_state_dict(checkpoint["model"] if state is None else state, strict=True)
    return model


# ----------------------------------------------------------------------------- data
def download_verified(url: str, dst: Path, size: int):
    """Resumable download that only appends when the server confirms the same offset, then checks exact size and zip CRC."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(200):
        have = dst.stat().st_size if dst.exists() else 0
        if have == size:
            break
        if have > size:
            dst.unlink()
            have = 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.4.0", "Accept": "*/*", "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and (r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {have}-")):
                    dst.unlink()
                    continue
                with open(dst, "ab" if have else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
        except Exception:
            time.sleep(3)
    if dst.stat().st_size != size or zipfile.ZipFile(dst).testzip() is not None:
        raise RuntimeError(f"could not get a verified copy of {url}")
    return dst


def fetch_coco_and_ade(cfg: dict):
    """COCO labels, COCO-Stuff maps, ADE20K and the COCO training images (skips whatever is already on disk)."""
    d, coco = cfg["data"], cfg["data"] / "coco"
    dl = d / "_dl"
    if not (coco / "labels" / "train2017").exists():
        P.extract_zip_safely(download_verified(LABELS_URL, dl / "coco2017labels-segments.zip", 176694178), d)
    stuff = d / "COCO-Stuff" / "stuffthingmaps"
    if len(list((stuff / "train2017").glob("*.png"))) < 117000 if (stuff / "train2017").exists() else True:
        z = download_verified(STUFF_URL, dl / "stuffthingmaps_trainval2017.zip", 659008564)
        with zipfile.ZipFile(z) as zf:
            members = [m for m in zf.namelist() if m.endswith(".png") and m.startswith(("train2017/", "val2017/"))]
        P.extract_zip_safely(z, stuff, members)
    if not (d / "ADEChallengeData2016" / "images" / "training").exists():
        P.extract_zip_safely(download_verified(ADE_URL, dl / "ADEChallengeData2016.zip", 967382037), d)
    labels = cfg["lib"] / "analysis" / "cocostuff_labels.txt"
    if not (coco / "train_subset.txt").exists():
        keep, scanned = P.select_coco_subset(stuff / "train2017", C.cocostuff_lut(labels), cfg["n_coco_images"], 0.25, seed=0,
                                             label_dir=coco / "labels" / "train2017")
        print(f"selected {len(keep)} of {scanned} COCO train images")
        print("downloaded / failed:", P.download_images(keep, "http://images.cocodataset.org/train2017/{stem}.jpg",
                                                         coco / "images" / "train2017", workers=8))
        have = sorted(p.stem for p in (coco / "images" / "train2017").glob("*.jpg"))
        (coco / "train_subset.txt").write_text("\n".join(f"./images/train2017/{s}.jpg" for s in have) + "\n")
    val_list = "val_subset1000.txt" if (coco / "val_subset1000.txt").exists() else "val2017.txt"
    P.write_instance_yaml(coco / "coco_instance.yaml", coco, "train_subset.txt", val_list)


def fetch_sidewalk(cfg: dict):
    """Hugging Face sidewalk-semantic: gated + CC BY-NC. Needs YOUR login (`huggingface-cli login`) and accepted terms."""
    root = cfg["data"] / "hf_sidewalk_semantic"
    if (root / "images").exists():
        return
    try:
        from huggingface_hub import hf_hub_download
        for f in ("id2label.json", "data/train-00000-of-00001.parquet"):
            hf_hub_download("segments/sidewalk-semantic", f, repo_type="dataset", local_dir=str(root))
        print("sidewalk images exported:", P.export_hf_sidewalk(root / "data" / "train-00000-of-00001.parquet", root))
        shutil.rmtree(root / "data", ignore_errors=True)
    except Exception as e:
        print("sidewalk dataset NOT available (needs your Hugging Face login and accepted terms):", type(e).__name__)


def load_records(cfg: dict) -> dict:
    """Convert every available dataset to the 8-class labels (skips converted ones) and return {name: records}."""
    d = cfg["data"]
    todo = [n for n in ("gdd_train", "gdd_test", "stairs_kaist_train", "stairs_kaist_valid", "ade20k_train", "ade20k_val",
                        "coco_stuff_train", "coco_stuff_val", "hf_sidewalk") if not (d / "_converted" / n / "coverage.jsonl").exists()]
    if todo:
        P.convert_all(d, cfg["lib"] / "analysis" / "cocostuff_labels.txt", only=todo)
    rec = {p.parent.name: C.read_coverage(p) for p in sorted((d / "_converted").glob("*/coverage.jsonl"))}
    bdd_root = d / "_converted" / "bdd100k"
    if bdd_root.exists():
        # The official BDD preparation preserves its train/val directory level.
        # Never silently consume an interrupted conversion or omit this source.
        from .dataset_setup import validate_bdd100k_ready
        validate_bdd100k_ready(d)
        for split in ("train", "val"):
            rec[f"bdd100k_{split}"] = C.read_coverage(bdd_root / split / "coverage.jsonl")
    # Official-source duplicates identified by a full content audit. Exclude
    # only the training copy, only while both current files match the saved hash.
    # This is a virtual exclusion: raw images/labels are never deleted.
    known_exclusions = cfg["lib"] / "analysis" / "known_duplicate_exclusions.json"
    excluded_images = []
    if known_exclusions.is_file():
        exclusion_plan = json.loads(known_exclusions.read_text(encoding="utf-8"))
        if exclusion_plan.get("schema_version") != 1:
            raise ValueError("unsupported known-duplicate exclusion manifest")
        for entry in exclusion_plan["entries"]:
            train_key, holdout_key = entry["train_split"], entry["holdout_split"]
            if not any(r["image"] == entry["train_image"] for r in rec.get(train_key, [])):
                continue
            if not any(r["image"] == entry["holdout_image"] for r in rec.get(holdout_key, [])):
                continue
            if (file_hash(d / entry["train_image"]) == entry["sha256"] ==
                    file_hash(d / entry["holdout_image"])):
                rec[train_key] = [r for r in rec[train_key] if r["image"] != entry["train_image"]]
                excluded_images.append(entry["train_image"])
    # Rebind metadata for older converted masks whose export declared classes
    # that their source taxonomy never actually annotated.
    for rows in rec.values():
        for row in rows:
            if row.get("source") in T.SUPERVISED:
                row["supervised"] = list(T.SUPERVISED[row["source"]])
    removed_stair_duplicates = 0
    stairs = ("stairs_kaist_train", "stairs_kaist_valid")
    for split in stairs:
        for row in rec.get(split, []):
            stem = re.sub(r"\.rf\.[^.]+$", "", Path(row["image"]).stem)
            row["group_id"] = f"stairs-original:{stem}"
    validation_groups = {row["group_id"] for row in rec.get(stairs[1], [])}
    if validation_groups and stairs[0] in rec:
        before = len(rec[stairs[0]])
        rec[stairs[0]] = [row for row in rec[stairs[0]] if row["group_id"] not in validation_groups]
        removed_stair_duplicates = before - len(rec[stairs[0]])
    for source, val_name in (("gdd_train", "gdd_val"), ("hf_sidewalk", "hf_sidewalk_val")):
        if source in rec:
            rec[source], rec[val_name] = stable_holdout(rec[source], cfg.get("validation_fraction", 0.1),
                                                       cfg.get("split_seed", 0), cfg.get("semantic_groups"))
    manifest = {name: {"count": len(rows), "records_sha256": records_hash(rows),
                       "images": sorted(r["image"] for r in rows)} for name, rows in rec.items()}
    manifest["_policy"] = {"final_test": list(SEMANTIC_TEST), "seed": cfg.get("split_seed", 0),
                            "validation_fraction": cfg.get("validation_fraction", 0.1),
                            "grouping": "route_id/scene_id/group_id or explicit semantic_groups; otherwise image identity",
                            "limitation": "image-only holdouts do not establish scene/route independence",
                            "stairs_augmented_training_records_removed": removed_stair_duplicates,
                            "known_duplicate_training_images_removed": excluded_images,
                            "stairs_group_policy": "remove training copies of canonical original filenames present in validation"}
    (d / "_converted" / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print({k: len(v) for k, v in rec.items()})
    return rec


def records_hash(records):
    rows = sorted((dict(r) for r in records), key=lambda r: (r["image"], r["sem_mask"]))
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_holdout(records, fraction=0.1, seed=0, groups=None):
    """Stable split independent of record order; supplied route/scene groups never cross the split."""
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    grouped = {}
    for record in records:
        group = (groups or {}).get(record["image"])
        if group is None:
            group = next((record[k] for k in ("route_id", "scene_id", "group_id") if record.get(k)), record["image"])
        grouped.setdefault(str(group), []).append(record)
    if len(grouped) < 2:
        raise ValueError("a disjoint validation holdout requires at least two independent groups/images")
    keys = sorted(grouped, key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest())
    n_val = min(len(keys) - 1, max(1, int(round(len(keys) * fraction))))
    val_keys = set(keys[:n_val])
    train = [r for key in keys if key not in val_keys for r in grouped[key]]
    val = [r for key in keys if key in val_keys for r in grouped[key]]
    return train, val


# ----------------------------------------------------------------------------- model and baseline
def save_baseline(cfg: dict) -> dict:
    """Bind a baseline to this experiment's exact instance selection subset."""
    out = cfg["ckpt"] / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    baseline, _ = _selection_validator(cfg, out)
    return baseline


def show_model(cfg: dict):
    model = UnifiedYOLO26(str(cfg["base_weights"]))
    for name, freeze in (("E1 (backbone frozen)", 11), ("E2 (first 6 layers frozen)", 6), ("E3 (nothing frozen)", None)):
        model.set_freeze(freeze)
        rep = model.param_report()
        print(f"{name:28s} trainable {rep['params_trainable']:>9,} of {rep['params_total']:,}")


# ----------------------------------------------------------------------------- training
def _selection_validator(cfg, out):
    """Use the SAME deterministic COCO subset/settings for baseline and candidate retention measurements."""
    from ultralytics import YOLO
    yaml = cfg["data"] / "coco" / "coco_instance.yaml"
    loader, _ = D.make_instance_loader(str(yaml), cfg["imgsz"], cfg["batch"], mode="val", workers=0)
    files = sorted(loader.dataset.im_files, key=lambda name: hashlib.sha256(
        f"{cfg.get('seed', 0)}:{Path(name).name}".encode()).hexdigest())
    n = int(cfg.get("instance_val_images", 100))
    if n <= 0 or not files:
        raise ValueError("instance-retention validation needs a positive, nonempty held-out image subset")
    files = files[:n]
    subset = out / "instance_selection_images.txt"
    subset.write_text("\n".join(str(Path(p).resolve()) for p in files) + "\n", encoding="utf-8")
    selection_yaml = out / "instance_selection.yaml"
    P.write_instance_yaml(selection_yaml, cfg["data"] / "coco", "train_subset.txt", subset.resolve().as_posix())
    label_paths = dict(zip(loader.dataset.im_files, loader.dataset.label_files))
    identity = {"weights_sha256": file_hash(cfg["base_weights"]), "imgsz": cfg["imgsz"],
                "device": str(training_device(cfg)), "seed": cfg.get("seed", 0),
                "ultralytics": importlib.metadata.version("ultralytics"),
                "images": [{"path": str(p), "sha256": file_hash(p), "label_sha256": file_hash(label_paths[p])}
                           for p in files]}
    cache = out / "selection_baseline.json"
    previous = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else None

    def score(wrapper):
        r = wrapper.val(data=str(selection_yaml), imgsz=cfg["imgsz"], batch=cfg["batch"], workers=0,
                        device=str(training_device(cfg)), plots=False, verbose=False, project=str(out), name="selection_validation",
                        exist_ok=True)
        return {"box_map50_95": float(r.box.map), "mask_map50_95": float(r.seg.map)}

    if previous is not None and previous.get("identity") == identity:
        baseline = previous["metrics"]
    else:
        baseline = score(YOLO(str(cfg["base_weights"])))
        cache.write_text(json.dumps({"identity": identity, "metrics": baseline}, indent=2), encoding="utf-8")

    def candidate(model):
        wrapper = YOLO(str(cfg["base_weights"]))
        # Standalone validation may fuse/convert the model; isolate it from the training EMA.
        wrapper.model = copy.deepcopy(model.det).cpu().float().eval()
        return score(wrapper)

    return baseline, candidate


def _write_experiment_manifest(cfg, records, out, instance_loader=None):
    path = out / "experiment_manifest.json"
    if not path.exists() and any(out.glob("*_resume.pt")):
        raise ValueError("legacy experiment has no reproducibility manifest; choose a new run name")
    packages = {}
    for name in ("torch", "numpy", "opencv-python", "ultralytics", "albumentations", "pyarrow", "onnx", "onnxscript"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    # Bind the run to file contents as well as membership. A label edited in place must invalidate resume/cache.
    digests = {}
    splits = {}
    for name, rows in records.items():
        content = []
        for record in sorted(rows, key=lambda r: r["image"]):
            pair = []
            for field in ("image", "sem_mask"):
                asset_path = (cfg["data"] / record[field]).resolve()
                if str(asset_path) not in digests:
                    digests[str(asset_path)] = file_hash(asset_path)
                pair.append((record[field], digests[str(asset_path)]))
            content.append(pair)
        splits[name] = {"count": len(rows), "records_sha256": records_hash(rows),
                        "content_sha256": hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()}
    source = Path(__file__).parent
    manifest = {"python": platform.python_version(), "platform": platform.platform(), "packages": packages,
                "config": {k: v for k, v in cfg.items() if k != "semantic_groups"},
                "base_weights_sha256": file_hash(cfg["base_weights"]),
                "source_sha256": {path.name: file_hash(path) for path in sorted(source.glob("*.py"))},
                "splits": splits,
                "final_test_policy": "gdd_test excluded from training, early stopping and checkpoint selection"}
    if cfg.get("init_checkpoint"):
        manifest["initial_checkpoint_sha256"] = file_hash(cfg["init_checkpoint"])
    if instance_loader is not None:
        ds = instance_loader.dataset
        if len(ds.im_files) != len(ds.label_files):
            raise ValueError("instance training image/label lists differ in length")
        content = []
        for image, label in zip(ds.im_files, ds.label_files):
            # Preserve order as well as membership: it influences the random sampler's meaning.
            content.append([(str(Path(p).resolve()), file_hash(p)) for p in (image, label)])
        manifest["instance_training"] = {
            "count": len(content), "content_and_order_sha256": hashlib.sha256(json.dumps(content).encode()).hexdigest(),
            "data_yaml_sha256": file_hash(instance_loader.visiona_data_yaml),
            "augmentation_and_loader_config": instance_loader.visiona_data_config,
        }
    serialized = json.dumps(manifest, indent=2, default=str, sort_keys=True)
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != json.loads(serialized):
        raise ValueError("experiment environment/model/data/config differs from this run's manifest; use a new run name")
    path.write_text(serialized, encoding="utf-8")


_CONFIG_FREEZE = object()


def train(cfg: dict, records: dict, name: str | None = None, freeze=_CONFIG_FREEZE, *,
          val_fn_factory=None, loss_fn=None, loss_signature: dict | None = None):
    """THE TRAINING RUN. Resumes from last_resume.pt when present. Checkpoints are written every epoch."""
    from .train import fit
    if (loss_fn is None) != (loss_signature is None):
        raise ValueError("a custom loss requires an immutable loss_signature, and vice versa")
    if val_fn_factory is not None and not cfg.get("validation_policy"):
        raise ValueError("a custom validator requires a declared validation_policy")
    name = name or cfg["name"]
    freeze = cfg["freeze"] if freeze is _CONFIG_FREEZE else freeze
    if not Path(cfg["base_weights"]).is_file():
        raise FileNotFoundError(f"local base weights are required: {cfg['base_weights']}")
    if cfg.get("init_checkpoint") and not Path(cfg["init_checkpoint"]).is_file():
        raise FileNotFoundError(f"initial stage checkpoint missing: {cfg['init_checkpoint']}")
    seed_experiment(cfg)
    device = training_device(cfg)
    out = cfg["ckpt"] / name
    out.mkdir(parents=True, exist_ok=True)
    source_weights = cfg.get("source_weights", SOURCE_WEIGHTS)
    validation_sets, test_sets = semantic_split_names(cfg, "val"), semantic_split_names(cfg, "test")
    if set(source_weights) & (set(validation_sets) | set(test_sets)) or set(validation_sets) & set(test_sets):
        raise ValueError("training, validation and final test split names must be disjoint")
    training_images = {r["image"] for key in source_weights for r in records.get(key, [])}
    validation_images = {r["image"] for key in validation_sets for r in records.get(key, [])}
    test_images = {r["image"] for key in test_sets for r in records.get(key, [])}
    if training_images & validation_images or training_images & test_images or validation_images & test_images:
        raise ValueError("training, validation and final test images must be disjoint")
    if "gdd_train" in records and "gdd_val" not in records:
        raise ValueError("derive gdd_val from glass training data with load_records before training")
    resume = out / "last_resume.pt"
    resume = resume if resume.exists() else None
    inst_loader, _ = D.make_instance_loader(str(cfg["data"] / "coco" / "coco_instance.yaml"), cfg["imgsz"], cfg["batch"],
                                            mode="train", workers=cfg["workers"], overrides={"seed": cfg.get("seed", 0)})
    _write_experiment_manifest({**cfg, "name": name, "freeze": freeze, "resolved_device": str(device),
                                "source_weights": source_weights, "semantic_val_sets": validation_sets,
                                "semantic_test_sets": test_sets, "loss_signature": loss_signature}, records, out, inst_loader)
    sources = {k: {"records": records[k], "weight": w} for k, w in source_weights.items() if records.get(k)}
    sem_loader = D.make_semantic_loader(sources, cfg["data"], cfg["batch"], imgsz=cfg["imgsz"], workers=cfg["workers"], seed=cfg.get("seed", 0))
    baseline, instance_val_fn = _selection_validator(cfg, out)
    val_fn = (val_fn_factory(cfg, out, baseline, instance_val_fn) if val_fn_factory is not None else
              P.make_semantic_val_fn({k: records[k] for k in validation_sets if records.get(k)}, cfg["data"], device,
                                    per_set=cfg["val_per_set"], imgsz=cfg["imgsz"], baseline=baseline,
                                    instance_val_fn=instance_val_fn,
                                    report_diagnostics=cfg.get("diagnostic_validation", False),
                                    diagnostics_dir=out / "validation_diagnostics" if cfg.get("diagnostic_validation", False) else None,
                                    selection_limits={key: cfg[key] for key in
                                                      ("min_instance_retention", "max_false_walkable", "max_hazard_miss",
                                                       "min_path_recall", "min_path_iou", "min_floor_recall")}))
    model = UnifiedYOLO26(str(cfg["base_weights"]))
    if cfg.get("init_checkpoint") and resume is None:
        initialize_stage_weights(model, cfg["init_checkpoint"], use_ema=cfg.get("init_use_ema", True))
    fit(model, inst_loader, sem_loader, device, epochs=cfg["epochs"],
        steps_per_epoch=cfg["steps_per_epoch"], out_dir=out, freeze=freeze, patience=cfg["patience"], val_fn=val_fn,
        save_every=5, resume=resume, time_budget_s=cfg["time_budget_hours"] * 3600,
        loss_fn=loss_fn, loss_signature=loss_signature,
        **{key: cfg[key] for key in ("lr", "w_inst", "w_sem", "amp", "warmup_steps", "pos_weight", "clip") if key in cfg})
    print(name, "files:", sorted(x.name for x in out.iterdir()))
    return out


# ----------------------------------------------------------------------------- evaluation, speed, final files
def _reject_teacher_as_deployment(cfg, checkpoint):
    validation = checkpoint.get("validation") or {}
    if (cfg.get("checkpoint_role") == "specialist_teacher_only"
            or validation.get("selection_role") == "specialist_teacher_only"
            or validation.get("deployment_qualified") is False):
        raise ValueError("specialist teacher qualification does not authorize joint-model evaluation or final export")


def _evaluation_instance_yaml(cfg, out, *, final_test=False):
    loader, _ = D.make_instance_loader(str(cfg["data"] / "coco" / "coco_instance.yaml"),
                                     cfg["imgsz"], cfg["batch"], mode="val", workers=0)
    files = sorted(loader.dataset.im_files, key=lambda p: hashlib.sha256(
        f"{cfg.get('seed', 0)}:{Path(p).name}".encode()).hexdigest())
    n = cfg.get("instance_val_images", 100)
    if isinstance(n, bool) or not isinstance(n, int) or not 0 < n <= len(files):
        raise ValueError("instance_val_images must select a positive subset of available images")
    selected = files[n:] if final_test else files[:n]
    if not selected:
        raise ValueError("no disjoint instance final-test images remain after checkpoint selection")
    role = "final_test" if final_test else "validation"
    image_list = out / f"instance_{role}_images.txt"
    image_list.write_text("\n".join(str(Path(p).resolve()) for p in selected) + "\n", encoding="utf-8")
    data_yaml = out / f"instance_{role}.yaml"
    P.write_instance_yaml(data_yaml, cfg["data"] / "coco", "train_subset.txt", image_list.resolve().as_posix())
    return data_yaml, selected


def evaluate(cfg: dict, records: dict, name: str | None = None, *, include_final_test=False) -> dict:
    """Evaluate validation by default. Final test requires an explicit eligible candidate and disjoint roles."""
    from ultralytics import YOLO
    name = name or cfg["name"]
    out = cfg["ckpt"] / name
    device = training_device(cfg)
    checkpoint = torch.load(out / "best_resume.pt", map_location="cpu", weights_only=True)
    _reject_teacher_as_deployment(cfg, checkpoint)
    if include_final_test and not (checkpoint.get("validation") or {}).get("eligible", False):
        raise ValueError("final test requires a candidate that passed the preregistered validation gates")
    yaml_path, instance_images = _evaluation_instance_yaml(cfg, out, final_test=include_final_test)
    if include_final_test:
        validation_images = {(cfg["data"] / row["image"]).resolve()
                             for key in semantic_split_names(cfg, "val") for row in records.get(key, [])}
        if validation_images & {Path(p).resolve() for p in instance_images}:
            raise ValueError("instance final test overlaps semantic checkpoint selection; align COCO task split roles first")
    res = {"name": name, "scope": "final_test" if include_final_test else "validation",
           "device": str(device), "imgsz": cfg["imgsz"], "instance_images": len(instance_images),
           "checkpoint_sha256": file_hash(out / "best_resume.pt")}
    # Reconstruct BOTH branches from one atomic resume checkpoint. An interrupted
    # export may leave best_instance.pt from a different epoch than best_resume.pt.
    candidate_model = load_unified(out / "best_resume.pt", cfg["base_weights"], device)
    candidate_instance = YOLO(str(cfg["base_weights"]))
    candidate_instance.model = copy.deepcopy(candidate_model.det).cpu().float().eval()
    for tag, wrapper in (("baseline_pretrained", YOLO(str(cfg["base_weights"]))),
                         (name + "_instance_branch", candidate_instance)):
        r = wrapper.val(data=str(yaml_path), imgsz=cfg["imgsz"], batch=cfg["batch"],
                        device=str(device), workers=0, plots=False, verbose=False)
        res[tag] = {"box_map50_95": float(r.box.map), "mask_map50_95": float(r.seg.map)}
    res["instance_mask_map_change_vs_baseline"] = res[name + "_instance_branch"]["mask_map50_95"] - res["baseline_pretrained"]["mask_map50_95"]
    fn = P.unified_predict_fn(candidate_model, device, cfg["imgsz"])
    res["semantic"] = {}
    split_names = semantic_split_names(cfg, "test" if include_final_test else "val")
    res["semantic_split_roles"] = {key: res["scope"] for key in split_names if key in records}
    res["historical_run_warning"] = "Legacy runs that used gdd_test for checkpoint selection cannot claim an untouched glass test result."
    for k in split_names:
        if k in records:
            s = P.evaluate_semantic_records(fn, records[k], cfg["data"], limit=cfg["eval_limit"])
            res["semantic"][k] = s
            print(f"--- {k}: mIoU {s['miou']} | false-walkable (of predicted walkable): {s['false_walkable_of_predicted_walkable']}")
            for c, v in s["per_class"].items():
                if v["images_with_class"]:
                    print(f"   {c:14s} IoU {v['iou']} | pixel miss {v['pixel_miss_rate']} | image miss {v['image_miss_rate']}")
    (out / f"evaluation_{res['scope']}.json").write_text(json.dumps(res, indent=1, default=str, allow_nan=False), encoding="utf-8")
    print("instance:", {k: v for k, v in res.items() if k.startswith(("baseline", name))})
    print("instance mask mAP50-95 change vs pretrained baseline:", round(res["instance_mask_map_change_vs_baseline"], 4))
    return res


def speed(cfg: dict, name: str | None = None) -> dict:
    """Model-forward timing only (no pre/post-processing, no depth, no lifting): NOT the application's FPS."""
    from ultralytics import YOLO
    name = name or cfg["name"]
    device = training_device(cfg)
    model = load_unified(cfg["ckpt"] / name / "best_resume.pt", cfg["base_weights"], device)
    base = YOLO(str(cfg["base_weights"])).model.to(device).eval()
    synchronize = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else None
    res = {}
    for s in (320, 416, 480):
        x = torch.zeros(1, 3, s, s, device=device)
        with torch.inference_mode():
            res[f"baseline_yolo26n_seg_{s}"] = P.time_callable(lambda: base(x), repeat=20, synchronize=synchronize)
            res[f"unified_{s}"] = P.time_callable(lambda: model(x), repeat=20, synchronize=synchronize)
    res["WARNING"] = "model forward only on this computer; not the full pipeline"
    res["device"] = str(device)
    (cfg["ckpt"] / name / "speed_forward_only.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:30s} median {v['median_ms']:.0f} ms")
    return res


def write_final(cfg: dict, name: str | None = None):
    name = name or cfg["name"]
    src, dst = cfg["ckpt"] / name, cfg["final"]
    checkpoint = torch.load(src / "best_resume.pt", map_location="cpu", weights_only=True)
    _reject_teacher_as_deployment(cfg, checkpoint)
    if checkpoint.get("checkpoint_version") != 2 or not (checkpoint.get("validation") or {}).get("eligible", False):
        raise ValueError("final export requires a best checkpoint that passed the declared multi-task selection gates")
    dst.mkdir(parents=True, exist_ok=True)
    for a, b in (("best_resume.pt", "visiona_unified_best_resume.pt"), ("best_instance.pt", "visiona_unified_best_instance.pt"),
                 ("best_semantic_head.pt", "visiona_semantic_head.pt")):
        shutil.copy(src / a, dst / b)
    try:
        export_onnx(load_unified(src / "best_resume.pt", cfg["base_weights"], "cpu"), 416, dst / "visiona_unified_416.onnx")
    except Exception as e:
        print("ONNX export failed (the .pt files are still saved):", type(e).__name__, e)
    print("final files:", sorted(f.name for f in dst.iterdir()))
