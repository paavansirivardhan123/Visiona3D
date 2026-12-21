"""Shared artifact validation for live and offline navigation."""
from __future__ import annotations
import json
import math
import warnings
from pathlib import Path
import numpy as np
from core.config import Intrinsics

def load_intrinsics_json(path: str | Path) -> Intrinsics:
    """Load calibrated intrinsics from ``calibrate_camera.py`` JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("intrinsics JSON must contain an object")
    required = ("fx", "fy", "cx", "cy")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"missing keys: {missing}")
    if "image_size" in payload:
        size = payload["image_size"]
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError("image_size must be [width, height]")
        width, height = int(size[0]), int(size[1])
    elif "width" in payload and "height" in payload:
        width, height = int(payload["width"]), int(payload["height"])
    else:
        raise ValueError("missing image_size [width, height]")
    values = {key: float(payload[key]) for key in required}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("intrinsics values must be finite")
    if values["fx"] <= 0.0 or values["fy"] <= 0.0:
        raise ValueError("fx and fy must be positive")
    if width <= 0 or height <= 0:
        raise ValueError("image size must be positive")
    if payload.get("provenance") == "synthetic" or payload.get("synthetic") is True:
        warnings.warn(
            "Intrinsics JSON is SYNTHETIC, not a measurement of a physical camera; "
            "metric distances on real frames are not trustworthy.",
            UserWarning,
            stacklevel=2,
        )
    return Intrinsics(
        fx=values["fx"],
        fy=values["fy"],
        cx=values["cx"],
        cy=values["cy"],
        width=width,
        height=height,
    )

def _certified_mask_for_free_space(
    labels: np.ndarray, certified_final: np.ndarray | None
) -> tuple[np.ndarray, bool]:
    """Return the only mask allowed to certify FREE votes, plus availability.

    Labels are never promoted to certification: fused labels may contain
    SAM-refined floor pixels whose probabilities were not certified. Missing or
    shape-mismatched certification fails closed to an all-False mask.
    """
    labels_arr = np.asarray(labels)
    if certified_final is None:
        return np.zeros(labels_arr.shape, dtype=bool), False
    mask = np.asarray(certified_final, dtype=bool)
    if mask.shape != labels_arr.shape:
        return np.zeros(labels_arr.shape, dtype=bool), False
    return mask, True

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPTH_TARGETS = {
    "indoor": "depth-anything-v2-metric-indoor-small",
    "outdoor": "depth-anything-v2-metric-outdoor-small",
}
DEPTH_MODEL_IDS = {
    "indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
}

def _yolo_weights(weights_dir: Path) -> Path:
    """Prefer the managed weights folder, then the repository-root checkpoint."""
    managed = weights_dir / "yolo11n.pt"
    if managed.exists():
        return managed
    return REPO_ROOT / "yolo11n.pt"

def _depth_target(depth_variant: str) -> str:
    if depth_variant not in DEPTH_TARGETS:
        raise ValueError(
            f"depth variant must be one of {sorted(DEPTH_TARGETS)}, got {depth_variant!r}"
        )
    return DEPTH_TARGETS[depth_variant]

def check_weights(
    weights_dir: Path, depth_variant: str = "indoor"
) -> list[dict[str, str]]:
    """Return missing-weight entries for the real backends."""
    depth_target = _depth_target(depth_variant)
    missing = []
    checks = [
        ("nvidia/segformer-b0-finetuned-ade-512-512", weights_dir / "segformer-b0-ade" / "config.json"),
        (DEPTH_MODEL_IDS[depth_variant], weights_dir / depth_target / "config.json"),
        ("yolo11n.pt", _yolo_weights(weights_dir)),
    ]
    for model_id, expected in checks:
        if not expected.exists():
            missing.append({"model": model_id, "expected_path": str(expected)})
    return missing
