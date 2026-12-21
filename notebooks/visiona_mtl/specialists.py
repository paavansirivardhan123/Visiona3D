"""Auditable domain specialists and a single deployment-sized student.

Nothing trains, downloads, or loads a model on import. Specialist selection is
validation-only and authorizes a teacher's *named classes and domains* only;
it never authorizes deployment. The student retains the ordinary joint-model
validation gates.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from . import taxonomy as T


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value, *, immutable=False):
    path = Path(path)
    value = _jsonable(value)
    if immutable and path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"changed research inputs require a new run name: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_plan(cfg):
    """Return a JSON-safe preregisterable plan; never silently download weights."""
    prefix = cfg.get("specialist_experiment", "MTD1_seed" + str(cfg.get("seed", 17)))
    if not re.fullmatch(r"[A-Za-z0-9_-]+", prefix):
        raise ValueError("specialist_experiment must be a plain run identifier")
    base = str(cfg.get("teacher_base_weights", Path(cfg["base_weights"]).with_name("yolo26s-seg.pt")))
    shared = dict(base_weights=base, epochs=cfg.get("specialist_epochs", 20), freeze=11,
                  steps_per_epoch=cfg.get("specialist_steps_per_epoch", cfg.get("steps_per_epoch", 500)),
                  lr=cfg.get("specialist_lr", 2e-4), imgsz=cfg.get("imgsz", 416),
                  purpose="semantic specialist for validated domain/class distillation only",
                  instance_retention_policy=cfg.get("teacher_instance_retention_policy", "diagnostic_only"),
                  deployment_qualified=False)
    policies = dict(min_iou=0.30, min_recall=0.50, min_precision=0.50,
                    min_ground_truth_pixels=100, min_positive_images=3, min_iou_improvement=0.02)
    policies.update(cfg.get("teacher_selection_limits", {}))
    domains = [
        ("outdoor", {"coco_stuff_train": .35, "bdd100k_train": .40, "hf_sidewalk": .25},
         ["coco_stuff_val", "bdd100k_val", "hf_sidewalk_val"],
         ["coco_stuff", "bdd100k", "hf_sidewalk"],
         ["walkable_path", "road", "wall", "staircase", "door", "sky"]),
        ("indoor", {"ade20k_train": 1.0}, ["ade20k_val"], ["ade20k"], list(T.SEM_CLASSES)),
        ("hazards", {"gdd_train": .45, "stairs_kaist_train": .35, "ade20k_train": .20},
         ["gdd_val", "stairs_kaist_valid", "ade20k_val"],
         ["gdd_train", "stairs_kaist", "ade20k"], ["glass", "staircase"]),
    ]
    plan = [{**shared, "name": f"{prefix}_{domain}", "domain": domain,
             "source_weights": weights, "validation_sets": validation,
             "sources": sources, "classes": classes, "selection_limits": dict(policies)}
            for domain, weights, validation, sources, classes in domains]
    for spec in plan:
        _validate_spec(spec)
    return plan


def _validate_spec(spec):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", spec["name"]):
        raise ValueError("specialist name must be a plain run identifier")
    if not spec["classes"] or len(set(spec["classes"])) != len(spec["classes"]) or set(spec["classes"]) - set(T.SEM_CLASSES):
        raise ValueError("specialist classes must be distinct taxonomy names")
    if not spec["validation_sets"] or any("test" in name.lower() for name in spec["validation_sets"]):
        raise ValueError("specialist selection must use validation only")
    if set(spec["source_weights"]) & set(spec["validation_sets"]):
        raise ValueError("specialist training and validation sources overlap")
    if not spec["source_weights"] or any(not _finite_unit(w) or w <= 0 for w in spec["source_weights"].values()):
        raise ValueError("specialist source weights must be finite and positive")
    for key in ("epochs", "steps_per_epoch"):
        if type(spec[key]) is not int or spec[key] <= 0:
            raise ValueError(f"specialist {key} must be a positive integer")
    limits = spec["selection_limits"]
    if spec.get("instance_retention_policy", "diagnostic_only") not in ("diagnostic_only", "required"):
        raise ValueError("unknown specialist instance retention policy")
    for key in ("min_iou", "min_recall", "min_precision", "min_iou_improvement"):
        if not _finite_unit(limits[key]):
            raise ValueError(f"invalid specialist selection limit: {key}")
    for key in ("min_ground_truth_pixels", "min_positive_images"):
        if type(limits[key]) is not int or limits[key] < 1:
            raise ValueError(f"invalid specialist support limit: {key}")


def _finite_unit(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def aggregate_classes(metrics, classes):
    """Aggregate confusion counts, including negative-only sources for precision."""
    result = {}
    count_keys = ("true_positive_pixels", "false_positive_pixels", "false_negative_pixels",
                  "ground_truth_pixels", "images_with_any_class", "images_supervising_class")
    for name in classes:
        counts = {key: 0 for key in count_keys}
        for source, summary in metrics.items():
            row = summary.get("per_class", {}).get(name, {})
            for key in count_keys:
                value = row.get(key, 0)
                if type(value) is not int or value < 0:
                    raise ValueError(f"invalid validation support: {source}/{name}/{key}")
                counts[key] += value
        tp, fp, fn = (counts[key] for key in count_keys[:3])
        result[name] = {**counts, "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
                        "pixel_precision": tp / (tp + fp) if tp + fp else None,
                        "pixel_recall": tp / (tp + fn) if tp + fn else None}
    return result


def assess_teacher(metrics, reference, classes, limits, instance, baseline, *, min_instance_retention=.95,
                   source_routes=None, require_instance_retention=False):
    """Class-level usefulness evidence; this is deliberately not a deployment gate."""
    if not _finite_unit(min_instance_retention) or min_instance_retention <= 0:
        raise ValueError("invalid instance retention threshold")
    source_routes = source_routes or {name: name for name in metrics}
    if set(source_routes) != set(metrics):
        raise ValueError("validation source routes must cover exactly the evaluated splits")
    rows, reasons, qualified_by_source, scores = {}, {}, {}, []
    for source in sorted(set(source_routes.values())):
        names = [name for name, route in source_routes.items() if route == source]
        source_metrics = {name: metrics[name] for name in names}
        previous = aggregate_classes({name: reference[name] for name in names}, classes) if reference is not None else {}
        rows[source] = aggregate_classes(source_metrics, classes)
        reasons[source], qualified_by_source[source] = {}, []
        for name, row in rows[source].items():
            failures = []
            if row["ground_truth_pixels"] < limits["min_ground_truth_pixels"] or row["images_with_any_class"] < limits["min_positive_images"]:
                failures.append("insufficient positive validation support")
            for key, threshold in (("iou", "min_iou"), ("pixel_recall", "min_recall"), ("pixel_precision", "min_precision")):
                if not _finite_unit(row[key]) or row[key] < limits[threshold]:
                    failures.append(f"{key} below preregistered minimum")
            old = previous.get(name, {}).get("iou")
            if not _finite_unit(old):
                failures.append("no trained reference-model validation evidence")
            elif _finite_unit(row["iou"]) and row["iou"] < old + limits["min_iou_improvement"]:
                failures.append("IoU did not improve over trained reference")
            reasons[source][name] = failures
            if not failures:
                qualified_by_source[source].append(T.SEM_ID[name])
            if row["ground_truth_pixels"] > 0 and _finite_unit(row["iou"]):
                scores.append(row["iou"])
    instance_reasons = []
    for key in ("box_map50_95", "mask_map50_95"):
        value, initial = instance.get(key), baseline.get(key)
        if not _finite_unit(initial) or initial <= 0 or not _finite_unit(value):
            instance_reasons.append(f"missing informative instance evidence: {key}")
        elif value < initial * min_instance_retention:
            instance_reasons.append(f"instance retention failed: {key}")
    if instance_reasons and require_instance_retention:
        qualified_by_source = {source: [] for source in qualified_by_source}
    qualified = [name for name in classes if any(T.SEM_ID[name] in ids for ids in qualified_by_source.values())]
    return {"score": sum(scores) / len(scores) if scores else float("nan"),
            "eligible": bool(qualified), "distillation_eligible": bool(qualified),
            "deployment_qualified": False, "selection_role": "specialist_teacher_only",
            "qualified_classes": qualified, "qualified_by_source": qualified_by_source,
            "per_source_class": rows, "class_reasons": reasons,
            "instance": instance, "instance_diagnostic_reasons": instance_reasons,
            "instance_retention_policy": "required" if require_instance_retention else "diagnostic_only",
            "reasons": (instance_reasons if require_instance_retention else [])
                       + ([] if qualified else ["no useful validated teacher classes"])}


def _specialist_validator(cfg, out, baseline, instance_val_fn, *, records):
    import torch
    from . import pipeline as P, workflow as W, train as training
    from .model import load_unified

    spec = cfg["specialist_spec"]
    # Records are already bound by the ordinary experiment manifest. Keep the
    # same fixed membership for reference and every teacher evaluation.
    subsets = {name: records[name][:cfg["val_per_set"]] for name in cfg["semantic_val_sets"]}
    source_routes = {}
    for name, rows in subsets.items():
        sources = {row["source"] for row in rows}
        if len(sources) != 1 or not sources <= set(spec["sources"]):
            raise ValueError("specialist validation split must bind one declared coverage source")
        source_routes[name] = next(iter(sources))
    device = W.training_device(cfg)
    reference = None
    checkpoint = cfg.get("reference_checkpoint")
    if checkpoint:
        base = cfg.get("reference_base_weights")
        if not base or not Path(base).is_file() or not Path(checkpoint).is_file():
            raise FileNotFoundError("reference checkpoint and its original architecture weights are required")
        identity = {"checkpoint_sha256": _hash(checkpoint), "base_weights_sha256": _hash(base),
                    "imgsz": cfg["imgsz"], "membership": {key: W.records_hash(rows) for key, rows in subsets.items()}}
        path = out / "trained_reference_validation.json"
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached["identity"] != identity:
                raise ValueError("reference inputs changed; start a new specialist experiment")
            reference = cached["semantic"]
        else:
            rng = training._rng_state()
            try:
                teacher = load_unified(checkpoint, str(base), device=device)
                predict = P.unified_predict_fn(teacher, device, cfg["imgsz"])
                reference = {name: P.evaluate_semantic_records(predict, rows, cfg["data"], imgsz=cfg["imgsz"])
                             for name, rows in subsets.items()}
                _write_json(path, {"identity": identity, "semantic": reference}, immutable=True)
                del predict, teacher
            finally:
                training._restore_rng(rng)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    report_dir = out / "validation_diagnostics"
    report_dir.mkdir(parents=True, exist_ok=True)
    indices = [int(p.stem.split("_")[-1]) for p in report_dir.glob("validation_*.json") if p.stem.split("_")[-1].isdigit()]
    index = max(indices, default=0)

    def validate(model):
        nonlocal index
        was_training = model.training
        try:
            model.eval()
            predict = P.unified_predict_fn(model, device, cfg["imgsz"])
            metrics = {name: P.evaluate_semantic_records(predict, rows, cfg["data"], imgsz=cfg["imgsz"])
                       for name, rows in subsets.items()}
            instance = instance_val_fn(model)
        finally:
            model.train(was_training)
        result = assess_teacher(metrics, reference, spec["classes"], spec["selection_limits"], instance, baseline,
                                min_instance_retention=cfg["min_instance_retention"], source_routes=source_routes,
                                require_instance_retention=spec.get("instance_retention_policy") == "required")
        result.update(semantic=metrics, domain=spec["domain"])
        index += 1
        report = dict(result)
        if not math.isfinite(report["score"]):
            report["score"] = None
        _write_json(report_dir / f"validation_{index:04d}.json", report)
        return result
    return validate


def train_specialist(cfg, records, spec, *, audit):
    """Run/resume one independent specialist with immutable provenance and gates."""
    from . import experiment as E, workflow as W
    from functools import partial

    _validate_spec(spec)
    if not audit.get("passed") or not audit.get("hash_images"):
        raise ValueError("specialists require a passing content-hashed split audit")
    if not cfg.get("reference_checkpoint") or not cfg.get("reference_base_weights"):
        raise ValueError("specialist qualification requires a trained reference checkpoint and its architecture weights")
    validation = tuple(name for name in spec["validation_sets"] if name in cfg.get("semantic_val_sets", W.SEMANTIC_VAL))
    missing = [name for name in spec["source_weights"] if not records.get(name)]
    if missing or not validation or any(not records.get(name) for name in validation):
        raise ValueError(f"specialist requires prepared nonempty train/selection sources: {missing or validation}")
    if set(spec["validation_sets"]) - set(validation):
        raise ValueError("specialist selection sources must belong to the preregistered validation partition")
    base = Path(spec["base_weights"])
    if not base.is_file():
        raise FileNotFoundError(f"download and verify the declared pretrained teacher weights first: {base}")
    prepared = {**cfg, **{key: spec[key] for key in ("name", "epochs", "freeze", "steps_per_epoch", "lr", "imgsz")},
                "base_weights": base, "init_checkpoint": None, "source_weights": dict(spec["source_weights"]),
                "semantic_val_sets": validation, "specialist_spec": _jsonable(spec),
                "diagnostic_validation": True, "checkpoint_role": "specialist_teacher_only",
                "validation_policy": {"kind": "source_class_specialist", "deployment_qualified": False,
                                      "classes": list(spec["classes"]), "sources": list(spec["sources"]),
                                      "selection_limits": dict(spec["selection_limits"]),
                                      "trained_reference_improvement_required": True,
                                      "instance_retention_policy": spec.get("instance_retention_policy", "diagnostic_only"),
                                      "min_instance_retention": cfg.get("min_instance_retention", .95)}}
    if cfg.get("reference_checkpoint"):
        prepared["reference_checkpoint_sha256"] = _hash(cfg["reference_checkpoint"])
        prepared["reference_base_weights_sha256"] = _hash(cfg["reference_base_weights"])
    out = Path(cfg["ckpt"]) / spec["name"]
    # Store membership hashes in registration, not tens of thousands of rows.
    registration_cfg = dict(prepared)
    registration_cfg["validation_membership"] = {name: W.records_hash(records[name]) for name in validation}
    E.register_experiment(out / "registration.json", registration_cfg, audit,
                          stages=[{"name": spec["name"], "epochs": spec["epochs"], "freeze": spec["freeze"]}])
    _write_json(out / "teacher_plan.json", {"schema_version": 1, "spec": spec,
                "base_weights_sha256": _hash(base), "registration_sha256": _hash(out / "registration.json"),
                "deployment_qualified": False}, immutable=True)
    W.train(prepared, records, val_fn_factory=partial(_specialist_validator, records=records))
    return export_teacher_report(prepared, spec)


def export_teacher_report(cfg, spec):
    """Export only an eligible best checkpoint; last checkpoints remain research data."""
    import torch

    out = Path(cfg["ckpt"]) / spec["name"]
    path = out / "best_resume.pt"
    report = {"schema_version": 1, "name": spec["name"], "domain": spec["domain"],
              "sources": list(spec["sources"]), "declared_classes": list(spec["classes"]),
              "deployment_qualified": False, "distillation_eligible": False, "classes": [],
              "base_weights": str(Path(spec["base_weights"]).resolve()),
              "base_weights_sha256": _hash(spec["base_weights"]), "spec": spec,
              "registration_sha256": _hash(out / "registration.json"),
              "plan_sha256": _hash(out / "teacher_plan.json")}
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        validation = checkpoint.get("validation") or {}
        if (checkpoint.get("checkpoint_version") != 2 or validation.get("selection_role") != "specialist_teacher_only"
                or not validation.get("eligible") or not validation.get("distillation_eligible")
                or validation.get("deployment_qualified") is not False):
            raise ValueError("specialist best checkpoint lacks teacher-only qualification evidence")
        classes = validation.get("qualified_classes", [])
        if not classes or set(classes) - set(spec["classes"]):
            raise ValueError("teacher checkpoint classes differ from the declared domain")
        report.update(checkpoint=str(path.resolve()), checkpoint_sha256=_hash(path),
                      validation=validation, classes=classes, class_ids=[T.SEM_ID[name] for name in classes],
                      qualified_by_source=validation["qualified_by_source"],
                      distillation_eligible=True)
    else:
        report["reason"] = "no eligible best teacher; last checkpoints are excluded from distillation"
    _write_json(out / "teacher_report.json", report)
    return report


def load_teacher_pool(cfg, specs=None, *, require_all=True):
    """Verify provenance before returning descriptors. Does not load GPU models."""
    import torch

    descriptors = []
    for spec in specs or build_plan(cfg):
        _validate_spec(spec)
        out = Path(cfg["ckpt"]) / spec["name"]
        report_path = out / "teacher_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        if not report.get("distillation_eligible"):
            if require_all:
                raise ValueError(f"specialist has no useful validation-qualified teacher: {spec['name']}")
            continue
        if report.get("spec") != _jsonable(spec) or report.get("deployment_qualified") is not False:
            raise ValueError("teacher report differs from the declared experiment")
        for path, expected in ((report["checkpoint"], report["checkpoint_sha256"]),
                               (report["base_weights"], report["base_weights_sha256"]),
                               (out / "registration.json", report["registration_sha256"]),
                               (out / "teacher_plan.json", report["plan_sha256"])):
            if _hash(path) != expected:
                raise ValueError(f"teacher provenance hash changed: {path}")
        checkpoint = torch.load(report["checkpoint"], map_location="cpu", weights_only=True)
        validation = checkpoint.get("validation") or {}
        if (checkpoint.get("checkpoint_version") != 2 or validation != report["validation"]
                or not validation.get("eligible") or not validation.get("distillation_eligible")
                or validation.get("selection_role") != "specialist_teacher_only"
                or validation.get("qualified_classes") != report["classes"]
                or validation.get("qualified_by_source") != report["qualified_by_source"]
                or [T.SEM_ID[name] for name in report["classes"]] != report["class_ids"]):
            raise ValueError("teacher report is not bound to qualified checkpoint validation")
        routes = report["qualified_by_source"]
        if (set(routes) - set(spec["sources"]) or not any(routes.values())
                or any(type(ids) is not list or not set(ids) <= set(report["class_ids"]) for ids in routes.values())):
            raise ValueError("teacher class routes exceed the validated source/class evidence")
        descriptors.append({**report, "checkpoint": Path(report["checkpoint"]),
                            "base_weights": Path(report["base_weights"]), "metadata": report_path,
                            "metadata_sha256": _hash(report_path)})
    return descriptors


def train_student(cfg, records, teacher_pool, *, audit):
    """Distill validated specialists into one nano model with ordinary gates.

    Teacher objects are temporary loss dependencies, never student submodules;
    only the student and its ordinary optimizer/EMA are checkpointed/exported.
    """
    import torch
    from . import experiment as E, workflow as W, train as training
    from .distillation import DistillationLoss
    from .model import UnifiedYOLO26, load_unified

    if not teacher_pool:
        raise ValueError("student distillation needs at least one validated semantic teacher")
    if not audit.get("passed") or not audit.get("hash_images"):
        raise ValueError("student training requires a passing content-hashed split audit")
    if len({item["name"] for item in teacher_pool}) != len(teacher_pool):
        raise ValueError("duplicate semantic teachers would change distillation weighting")
    # Read back immutable qualification and bytes rather than accepting edited
    # in-memory classes, source routes, or paths supplied by a notebook cell.
    verified = load_teacher_pool(cfg, [item["spec"] for item in teacher_pool])
    if any(item.get("metadata_sha256") != fresh["metadata_sha256"]
           or item.get("checkpoint_sha256") != fresh["checkpoint_sha256"]
           for item, fresh in zip(teacher_pool, verified)):
        raise ValueError("teacher descriptors changed after validation")
    prefix = cfg.get("specialist_experiment", "MTD1_seed" + str(cfg.get("seed", 17)))
    name = cfg.get("student_name", prefix + "_student")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("student_name must be a plain run identifier")
    prepared = {**cfg, "name": name, "epochs": cfg.get("student_epochs", 30),
                "freeze": cfg.get("student_freeze", 6), "lr": cfg.get("student_lr", 1e-4),
                "steps_per_epoch": cfg.get("student_steps_per_epoch", cfg.get("steps_per_epoch", 500)),
                "init_checkpoint": cfg.get("student_init_checkpoint"), "diagnostic_validation": True,
                "checkpoint_role": "joint_student_candidate"}
    device = W.training_device(prepared)
    rng = training._rng_state()
    try:
        object_teacher = UnifiedYOLO26(str(prepared["base_weights"])).to(device).eval()
        semantic_teachers = []
        for item in verified:
            model = load_unified(item["checkpoint"], str(item["base_weights"]), device=device)
            for source, classes in item["qualified_by_source"].items():
                if classes:
                    semantic_teachers.append({"model": model, "sources": [source], "classes": classes,
                                              "name": item["name"] + ":" + source})
        loss = DistillationLoss(object_teacher=object_teacher, semantic_teachers=semantic_teachers,
                                object_weight=cfg.get("distillation_object_weight", .1),
                                semantic_weight=cfg.get("distillation_semantic_weight", .25),
                                temperature=cfg.get("distillation_temperature", 2.),
                                confidence=cfg.get("distillation_confidence", .9))
    finally:
        training._restore_rng(rng)
    signature = {"policy": loss.policy(), "object_teacher_base_sha256": _hash(prepared["base_weights"]),
                 "semantic_teachers": [{key: _jsonable(item[key]) for key in
                     ("name", "checkpoint_sha256", "base_weights_sha256", "metadata_sha256",
                      "registration_sha256", "plan_sha256", "qualified_by_source")}
                    for item in verified]}
    prepared["distillation_signature"] = signature
    out = Path(prepared["ckpt"]) / name
    E.register_experiment(out / "registration.json", prepared, audit,
                          stages=[{"name": name, "epochs": prepared["epochs"], "freeze": prepared["freeze"]}])
    _write_json(out / "distillation_plan.json", {"schema_version": 1, "signature": signature,
                "deployment_qualified": False, "student_base_weights_sha256": _hash(prepared["base_weights"]),
                "selection_policy": "unchanged joint-model validation gates; final test stays locked"}, immutable=True)
    # No specialist val_fn_factory is passed: the student's full path/floor/
    # hazard/false-walkable/instance gates remain exactly the ordinary gates.
    return W.train(prepared, records, loss_fn=loss, loss_signature=signature)
