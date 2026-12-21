"""Small, explicit research controls for the joint-training notebook.

Importing this module does not load weights, access datasets, download, or train.
The smoke check is synthetic software validation, never an accuracy result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def partition_semantic_holdouts(records: dict, cfg: dict, *, instance_val_images,
                               test_fraction: float = 0.30) -> tuple[dict, dict, dict]:
    """Separate selection and final reporting before any training is enabled.

    COCO semantic and instance roles use the exact same filename/seed selection
    key. Other available validation sources split whole scene/group identities.
    Historical GDD test is retained as legacy data, excluded from fresh claims.
    This helper never rewrites input coverage files or mutates ``records``.
    """
    from .workflow import SEMANTIC_VAL, SOURCE_WEIGHTS

    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must lie strictly between zero and one")
    seed = int(cfg.get("split_seed", 0))
    instance_seed = int(cfg.get("seed", 0))
    count = cfg.get("instance_val_images", 100)
    if type(count) is not int or count <= 0:
        raise ValueError("instance_val_images must be a positive integer")
    all_instance = sorted({str(Path(path).resolve()) for path in instance_val_images},
                          key=lambda path: hashlib.sha256(f"{instance_seed}:{Path(path).name}".encode()).hexdigest())
    if len(all_instance) <= count:
        raise ValueError("COCO needs additional validation images beyond the instance selection subset")
    selection_files = {Path(path).name for path in all_instance[:count]}
    final_files = {Path(path).name for path in all_instance[count:]}
    if selection_files & final_files:
        raise ValueError("COCO validation basenames are not unique across image directories")
    out = {name: list(rows) for name, rows in records.items()}
    val_names, test_names, manifest = [], [], {}
    for name in cfg.get("semantic_val_sets", SEMANTIC_VAL):
        if not out.get(name):
            continue
        rows = out[name]
        # This holdout came from a glass training set previously used in E1;
        # grouping it now cannot retroactively make it untouched research data.
        if name == "gdd_val":
            val_names.append(name)
            manifest[name] = {"validation": len(rows), "test": 0,
                              "limitation": "glass holdout has historical exposure; selection only"}
            continue
        test_name = name.removesuffix("_val").removesuffix("_valid") + "_test"
        if test_name in out and test_name != "gdd_test":
            raise ValueError(f"refusing to overwrite an existing test split: {test_name}")
        if name == "coco_stuff_val":
            unknown = [row["image"] for row in rows
                       if Path(row["image"]).name not in selection_files | final_files]
            if unknown:
                raise ValueError(f"COCO semantic validation images are absent from the instance list: {unknown[:3]}")
            val = [row for row in rows if Path(row["image"]).name in selection_files]
            test = [row for row in rows if Path(row["image"]).name in final_files]
            grouping = "same filename/seed key and exact selection membership as instance validation"
        else:
            groups = {}
            for row in rows:
                group = (cfg.get("semantic_groups") or {}).get(row["image"])
                if group is None:
                    group = next((row[key] for key in ("route_id", "scene_id", "group_id") if row.get(key)), row["image"])
                groups.setdefault(str(group), []).append(row)
            if len(groups) < 2:
                val_names.append(name)
                manifest[name] = {"validation": len(rows), "test": 0,
                                  "limitation": "too few independent groups for an additional test split"}
                continue
            ordered = sorted(groups, key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest())
            n_test = max(1, min(len(ordered) - 1, round(len(ordered) * test_fraction)))
            test_groups = set(ordered[:n_test])
            val = [row for group in ordered if group not in test_groups for row in groups[group]]
            test = [row for group in ordered if group in test_groups for row in groups[group]]
            grouping = "explicit route/scene/group identity when available, otherwise image identity"
        if not val or not test:
            raise ValueError(f"nonempty selection and final-test partitions are required: {name}")
        out[name], out[test_name] = val, test
        val_names.append(name)
        test_names.append(test_name)
        manifest[name] = {"validation": len(val), "test": len(test), "test_name": test_name,
                          "grouping": grouping,
                          "validation_images_sha256": hashlib.sha256(json.dumps(sorted(row["image"] for row in val)).encode()).hexdigest(),
                          "test_images_sha256": hashlib.sha256(json.dumps(sorted(row["image"] for row in test)).encode()).hexdigest()}
    updates = {"semantic_val_sets": tuple(val_names), "semantic_test_sets": tuple(test_names),
               "source_weights": dict(cfg.get("source_weights", SOURCE_WEIGHTS))}
    policy = {"schema_version": 1, "seed": seed, "instance_seed": instance_seed, "test_fraction_non_coco": test_fraction,
              "sources": manifest, "instance_selection_images": all_instance[:count],
              "instance_final_images": all_instance[count:], "legacy_exposed_test": ["gdd_test"],
              "limitation": "New partitions cannot erase historical dataset exposure; scene independence requires metadata."}
    return out, updates, policy


def audit_splits(records: dict, base: Path, *, hash_images: bool = True, cfg: dict | None = None,
                 instance_train_images=(), instance_val_images=(), instance_test_images=(), hash_workers: int = 4) -> dict:
    """Reject cross-role path/content overlap, including the instance stream.

    Repeated images in the two TRAINING streams are expected. A semantic training
    image in the COCO validation list is leakage, even when its filename differs.
    Byte hashes catch exact duplicates; they do not establish scene independence
    or detect crops/re-encoded near duplicates. Route grouping remains necessary.
    """
    from .workflow import SEMANTIC_TEST, SEMANTIC_VAL, SOURCE_WEIGHTS

    if type(hash_workers) is not int or not 1 <= hash_workers <= 4:
        raise ValueError("hash_workers must be an integer between 1 and 4")

    base = Path(base).resolve()
    cfg = cfg or {}
    image_roots = [base] + [Path(root).resolve() for root in cfg.get("allowed_image_roots", [])]
    roles = {**{name: "train" for name in cfg.get("source_weights", SOURCE_WEIGHTS)},
             **{name: "validation" for name in cfg.get("semantic_val_sets", SEMANTIC_VAL)},
             **{name: "final_test" for name in cfg.get("semantic_test_sets", SEMANTIC_TEST)}}
    assets, problems, counts, ignored = {}, [], {}, []
    supervision = {role: [0] * 8 for role in ("train", "validation", "final_test")}

    def add_image(path, role, source):
        path = Path(path).resolve()
        if not any(path.is_relative_to(root) for root in image_roots) or not path.is_file():
            problems.append(f"missing image or path outside dataset root: {path}")
            return
        item = assets.setdefault(str(path), {"path": path, "roles": set(), "sources": set()})
        item["roles"].add(role)
        item["sources"].add(source)

    for name, rows in records.items():
        if name not in roles:
            ignored.append(name)
            continue
        role = roles[name]
        counts[name] = len(rows)
        seen = set()
        for record in rows:
            image = str(record["image"])
            if image in seen:
                problems.append(f"duplicate image within {name}: {image}")
            seen.add(image)
            add_image(base / image, role, name)
            mask = (base / record["sem_mask"]).resolve()
            if not mask.is_relative_to(base) or not mask.is_file():
                problems.append(f"missing mask or path outside dataset root: {mask}")
            supervised = record.get("supervised", [])
            if (not supervised or len(set(supervised)) != len(supervised)
                    or any(type(class_id) is not int or not 0 <= class_id < 8 for class_id in supervised)):
                problems.append(f"invalid supervision in {name}: {image}")
            else:
                for class_id in supervised:
                    supervision[role][class_id] += 1

    for role, paths in (("train", instance_train_images), ("validation", instance_val_images),
                        ("final_test", instance_test_images)):
        for path in paths:
            add_image(path, role, "coco_instance_" + role)

    ordered_assets = sorted(assets.items())

    def content_hashes():
        if not hash_images:
            yield from (key for key, _ in ordered_assets)
        elif hash_workers == 1:
            yield from (_hash(item["path"]) for _, item in ordered_assets)
        else:
            from concurrent.futures import ThreadPoolExecutor
            # Bound queued work as well as live workers on memory-limited hosts.
            # map retains input order, so the fingerprint is worker-independent.
            with ThreadPoolExecutor(max_workers=hash_workers) as executor:
                for start in range(0, len(ordered_assets), 128):
                    paths = [item["path"] for _, item in ordered_assets[start:start + 128]]
                    yield from executor.map(_hash, paths)

    identities = {}
    for (key, item), digest in zip(ordered_assets, content_hashes()):
        if len(item["roles"]) > 1:
            problems.append(f"cross-role image: {key}: {sorted(item['roles'])}")
        identity = identities.setdefault(digest, {"roles": set(), "paths": []})
        identity["roles"].update(item["roles"])
        identity["paths"].append(key)
    for digest, item in identities.items():
        if len(item["roles"]) > 1 and len(item["paths"]) > 1:
            problems.append(f"cross-role identical image bytes: {digest}: {item['paths'][:3]}")
    for role in ("train", "validation"):
        if not any(item["roles"] == {role} for item in assets.values()):
            problems.append(f"no usable {role} images")
    fingerprint = [{"identity": key, "roles": sorted(value["roles"]), "paths": value["paths"]}
                   for key, value in sorted(identities.items())]
    return {"schema_version": 1, "passed": not problems, "problems": problems,
            "split_counts": counts, "unique_images": len(assets), "hash_images": hash_images,
            "supervised_image_counts_not_positive_counts": supervision,
            "image_membership_sha256": hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest(),
            "ignored_sources": ignored,
            "limitations": ["Byte hashes do not find re-encoded/cropped near duplicates.",
                            "Image-level holdouts do not prove route/scene independence.",
                            "Supervision counts do not measure positive class coverage."]}


def register_experiment(path: Path, cfg: dict, audit: dict, *, stages: list[dict]) -> dict:
    """Write an immutable plan before training; a changed plan needs a new name."""
    if not audit.get("passed") or not audit.get("hash_images"):
        raise ValueError("research registration requires a passing content-hashed split audit")
    if not stages or len({stage["name"] for stage in stages}) != len(stages):
        raise ValueError("declare distinct training stage names")
    for stage in stages:
        if type(stage.get("epochs")) is not int or stage["epochs"] <= 0:
            raise ValueError("each stage needs a positive integer epoch budget")
    value = _jsonable({"schema_version": 1, "config": cfg, "audit": audit, "stages": stages,
                      "policy": {"checkpoint_selection": "validation only",
                                 "final_test": "once, after the candidate and thresholds are locked",
                                 "promotion": "manual; requires independent runtime evaluation and recalibration",
                                 "seeds_for_confirmatory_runs": [17, 29, 43],
                                 "claims": "experimental gates are not a navigation safety certificate"}})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError("registration already exists with different inputs; choose a new experiment name")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    return value


def stage_checkpoint(stage_dir: Path, *, allow_unqualified_last: bool = False) -> Path:
    """Choose research-stage initialization without mislabelling it as approval."""
    import torch

    stage_dir = Path(stage_dir)
    best = stage_dir / "best_resume.pt"
    if best.is_file():
        checkpoint = torch.load(best, map_location="cpu", weights_only=True)
        if (checkpoint.get("checkpoint_version") != 2
                or not (checkpoint.get("validation") or {}).get("eligible", False)):
            raise ValueError("best checkpoint lacks an eligible v2 validation record")
        return best
    last = stage_dir / "last_resume.pt"
    if allow_unqualified_last and last.is_file():
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        if checkpoint.get("checkpoint_version") != 2 or "model" not in checkpoint:
            raise ValueError("stage initialization requires a complete v2 model checkpoint")
        return last
    raise ValueError("no eligible best checkpoint; explicitly review last checkpoint before research-only transfer")


def smoke_joint_model(base_weights: Path, *, seed: int = 17, device="cpu", amp: bool = False) -> dict:
    """One synthetic optimizer step; no dataset, checkpoint, or accuracy claim.

    CPU is the local default. An explicit CUDA run preflights the GPU kernels
    and mixed-precision policy before the notebook starts full training.
    """
    import torch
    from .model import UnifiedYOLO26
    from . import train as training

    weights = Path(base_weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"local base weights required (no implicit download): {weights}")
    device = torch.device(device)
    amp_enabled = bool(amp and device.type == "cuda")
    state, threads = training._rng_state(), torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        torch.manual_seed(seed)
        model = UnifiedYOLO26(str(weights)).to(device)
        model.det.args = training.instance_hyp()
        model.set_freeze(11)
        model.train()
        model.frozen_to_eval()
        image = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
        masks = torch.zeros(2, 16, 16)
        masks[:, 4:12, 4:12] = 1
        instance = {"img": image, "batch_idx": torch.tensor([0, 1]),
                    "cls": torch.tensor([[0.], [0.]]), "bboxes": torch.tensor([[.5, .5, .5, .5]] * 2),
                    "masks": masks, "sem_masks": torch.zeros(2, 16, 16)}
        semantic = {"img": image, "sem": (torch.arange(64)[None, None, :] // 8).expand(2, 64, 64),
                    "supervised": torch.ones(2, 8, dtype=torch.bool)}
        optimizer = training.make_optimizer(model, lr=1e-4)
        # A conservative preflight scale avoids mistaking normal initial AMP
        # overflow/backoff for a broken GPU kernel. Full training tunes its scale.
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled, init_scale=1.)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            loss, parts = training.compute_losses(model, instance, semantic, device)
        if not torch.isfinite(loss):
            raise FloatingPointError("synthetic joint loss is not finite")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradients = {}
        for name, module in (("instance", model.det.model[-1]), ("semantic", model.sem)):
            values = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
            if (not values or not all(torch.isfinite(value).all() for value in values)
                    or not any(torch.count_nonzero(value) > 0 for value in values)):
                raise FloatingPointError(f"missing or nonfinite {name} gradients")
            gradients[name] = len(values)
        scaler.step(optimizer)
        scaler.update()
        model.eval()
        with torch.no_grad():
            output = model(image[:1].to(device).float() / 255.)
        shape = list(output["sem"].shape)
        if shape[0:2] != [1, 8] or not torch.isfinite(output["sem"]).all() or "det" not in output:
            raise ValueError("joint inference did not produce finite 8-class semantics and instance output")
        return {"passed": True, "device": str(device), "amp": amp_enabled,
                "synthetic_images": 2, "optimizer_steps": 1,
                "loss": float(loss.detach()), "loss_parts": parts, "gradient_tensors": gradients,
                "semantic_output_shape": shape, "weights_sha256": _hash(weights),
                "trained_checkpoint_written": False, "accuracy_evaluated": False}
    finally:
        training._restore_rng(state)
        torch.set_num_threads(threads)


def evaluate_common_semantics(predict_fn, records, base: Path, *, limit: int | None = None) -> dict:
    """Compare old/new semantic models only where both can represent the labels.

    Fully supervised masks are collapsed to walkable (floor/path), barrier
    (wall/glass), and sky. Other labeled pixels remain negatives. Glass-only or
    stairs-only masks cannot supervise these merged categories and are excluded.
    The original eight-class candidate results must also be reported separately.
    """
    import time
    import cv2
    import numpy as np
    from . import taxonomy as taxonomy
    from .evaluate import SemanticMeter

    meter, timings = SemanticMeter(), []

    def collapse(values):
        result = np.full(values.shape, taxonomy.OTHER_LABELED, np.uint8)
        result[values == taxonomy.IGNORE] = taxonomy.IGNORE
        result[np.isin(values, (0, 1))] = 0
        result[np.isin(values, (3, 4))] = 3
        result[values == 7] = 7
        return result

    for record in records:
        if set(record["supervised"]) != set(range(8)):
            continue
        if limit is not None and meter.images >= limit:
            break
        rgb = cv2.imread(str(Path(base) / record["image"]))
        truth = cv2.imread(str(Path(base) / record["sem_mask"]), cv2.IMREAD_UNCHANGED)
        if rgb is None or truth is None:
            raise ValueError(f"unreadable common-taxonomy evaluation pair: {record['image']}")
        if truth.ndim == 3 and truth.shape[2] == 1:
            truth = truth[..., 0]
        if truth.ndim != 2 or truth.shape != rgb.shape[:2]:
            raise ValueError("common-taxonomy ground-truth dimensions differ from the image")
        started = time.perf_counter()
        pred = np.asarray(predict_fn(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)))
        timings.append((time.perf_counter() - started) * 1000.)
        if pred.ndim != 2 or not np.isin(pred, list(range(8)) + [254, 255]).all():
            raise ValueError("common-taxonomy prediction must contain legal semantic class ids")
        if pred.shape != truth.shape:
            pred = cv2.resize(pred, (truth.shape[1], truth.shape[0]), interpolation=cv2.INTER_NEAREST)
        # Class 1 is an empty alias after collapse; supervising both walkable ids
        # lets SemanticMeter calculate the shared false-walkable denominator.
        meter.update(collapse(pred), collapse(truth), (0, 1, 3, 7))
    report = meter.summary()
    report["common_category_names"] = {"floor": "walkable (floor/path)", "wall": "barrier (wall/glass)", "sky": "sky"}
    report["predict_ms_median"] = float(np.median(timings)) if timings else None
    report["limitation"] = "Only three shared categories on fully supervised masks; not eight-class mIoU."
    return report


def assess_research_candidate(evaluation: dict, cfg: dict, *, final_test: bool = False) -> dict:
    """Apply declared gates to one locked report; never changes runtime files."""
    from .pipeline import checkpoint_eligibility
    from .workflow import SEMANTIC_TEST, SEMANTIC_VAL

    name = evaluation["name"]
    role_names = cfg.get("semantic_test_sets", SEMANTIC_TEST) if final_test else cfg.get("semantic_val_sets", SEMANTIC_VAL)
    semantic = {key: value for key, value in evaluation.get("semantic", {}).items() if key in role_names}
    reasons = []
    if not semantic:
        reasons.append("no metrics in the requested split role")
    if final_test:
        for class_name in ("floor", "walkable_path", "road", "wall", "glass", "staircase", "door", "sky"):
            support = [value.get("per_class", {}).get(class_name, {}).get("ground_truth_pixels", 0)
                       for value in semantic.values()]
            if not any(type(count) is int and count > 0 for count in support):
                reasons.append(f"no positive final-test support: {class_name}")
    limits = {key: cfg[key] for key in ("min_instance_retention", "max_false_walkable", "max_hazard_miss",
                                       "min_path_recall", "min_path_iou", "min_floor_recall")}
    eligible, gate_reasons = checkpoint_eligibility(semantic, evaluation[name + "_instance_branch"],
                                                   evaluation["baseline_pretrained"], **limits)
    reasons.extend(gate_reasons)
    passed = bool(eligible) and not reasons
    return {"research_gates_passed": passed, "split_role": "final_test" if final_test else "validation",
            "gate_report": {"eligible": eligible, "reasons": gate_reasons}, "reasons": reasons,
            "runtime_replacement_authorized": False, "navigation_validated": False}
