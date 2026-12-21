"""Runtime-bound floor/depth calibration, distinct from raw-patch experiments.

A bundle only applies to the exact model bytes, camera calibration, image
profile, pedestrian taxonomy and scale policy recorded when it was fitted.
Depth targets are the *scaled dense output of the live pipeline*, not raw
backend depth or medians over annotation patches. Provenance checks prevent
accidental reuse; they do not establish coverage under route distribution shift.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from calibration.conformal_depth import ConformalDepth
from calibration.conformal_floor import FloorCalibration
from calibration.depth_interval_config import (
    DepthIntervalConfigError, RuntimeDepthInterval, depth_interval_from_dict,
)

SCHEMA_VERSION = 1
DEPTH_STATISTIC = "live_scaled_dense_depth_v1"
TAXONOMY_POLICY = "pedestrian_floor_v2"
SCALE_POLICY = "ground_plane_ema_v1"
PIPELINE_POLICY = "floor_intersection_detector_veto_v1"


class RuntimeBundleError(ValueError):
    """The bundle is missing, malformed, or does not apply to this runtime."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_model_files(paths: Mapping[str, str | Path]) -> dict[str, str]:
    """Hash named files/directories by contents and relative file names.

    Hidden and Python cache files are excluded. Missing or empty model roots
    fail explicitly; directory paths themselves are not part of the identity.
    """
    result: dict[str, str] = {}
    for name, raw_path in paths.items():
        root = Path(raw_path)
        if root.is_file():
            result[str(name)] = sha256_file(root)
            continue
        if not root.is_dir():
            raise RuntimeBundleError(f"model path does not exist: {root}")
        files = sorted(
            (p for p in root.rglob("*") if p.is_file()
             and not any(part.startswith(".") or part == "__pycache__"
                         for part in p.relative_to(root).parts)),
            key=lambda p: p.relative_to(root).as_posix(),
        )
        if not files:
            raise RuntimeBundleError(f"model directory contains no files: {root}")
        digest = hashlib.sha256()
        for file in files:
            digest.update(file.relative_to(root).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(bytes.fromhex(sha256_file(file)))
        result[str(name)] = digest.hexdigest()
    return result


@dataclass(frozen=True)
class RuntimeCalibrationContext:
    model_hashes: dict[str, str]
    processing_size: tuple[int, int]  # width, height
    input_profile: dict[str, Any]
    camera_hash: str
    scale_policy: str = SCALE_POLICY
    depth_statistic: str = DEPTH_STATISTIC
    taxonomy_policy: str = TAXONOMY_POLICY
    pipeline_policy: str = PIPELINE_POLICY

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_hashes": dict(self.model_hashes),
            "processing_size": list(self.processing_size),
            "input_profile": dict(self.input_profile),
            "camera_hash": self.camera_hash,
            "scale_policy": self.scale_policy,
            "depth_statistic": self.depth_statistic,
            "taxonomy_policy": self.taxonomy_policy,
            "pipeline_policy": self.pipeline_policy,
        }


@dataclass(frozen=True)
class RuntimeCalibrationBundle:
    context: RuntimeCalibrationContext
    floor: FloorCalibration
    depth: RuntimeDepthInterval
    calibration_routes: tuple[str, ...]
    source: str
    generated: str

    @property
    def floor_threshold(self) -> float:
        return self.floor.threshold

    def provenance(self) -> dict[str, Any]:
        return {
            "source": self.source, "generated": self.generated,
            "context": self.context.to_dict(),
            "floor_threshold": self.floor_threshold,
            "floor_delta": self.floor.delta,
            "calibration_routes": list(self.calibration_routes),
            "depth": self.depth.provenance(),
        }


def _validated_context(raw: Any) -> RuntimeCalibrationContext:
    if not isinstance(raw, dict):
        raise RuntimeBundleError("bundle context must be an object")
    try:
        context = RuntimeCalibrationContext(**raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeBundleError(f"invalid bundle context: {exc}") from exc
    if not isinstance(context.model_hashes, dict) or not {"seg", "depth", "detector"}.issubset(context.model_hashes):
        raise RuntimeBundleError("context requires seg, depth and detector model hashes")
    hashes = [*context.model_hashes.values(), context.camera_hash]
    if any(not isinstance(value, str) or len(value) != 64 or
           any(c not in "0123456789abcdef" for c in value) for value in hashes):
        raise RuntimeBundleError("context hashes must be lowercase SHA-256 strings")
    size = context.processing_size
    if not isinstance(size, (list, tuple)) or len(size) != 2 or any(
        type(v) is not int or v <= 0 for v in size
    ):
        raise RuntimeBundleError("context processing_size must be positive width,height")
    if not isinstance(context.input_profile, dict) or not context.input_profile:
        raise RuntimeBundleError("context requires an input_profile")
    try:
        json.dumps(context.input_profile, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RuntimeBundleError("input_profile must contain finite JSON values") from exc
    for field, expected in (("scale_policy", SCALE_POLICY),
                            ("depth_statistic", DEPTH_STATISTIC),
                            ("taxonomy_policy", TAXONOMY_POLICY),
                            ("pipeline_policy", PIPELINE_POLICY)):
        if getattr(context, field) != expected:
            raise RuntimeBundleError(f"unsupported {field}; requires {expected}")
    return context


def runtime_bundle_from_dict(
    payload: Any, *, expected: RuntimeCalibrationContext, allow_fake: bool = False,
) -> RuntimeCalibrationBundle:
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeBundleError("unsupported runtime bundle schema_version")
    context = _validated_context(payload.get("context"))
    expected = _validated_context(expected.to_dict())
    for field, value in expected.to_dict().items():
        if context.to_dict()[field] != value:
            raise RuntimeBundleError(f"calibration does not match runtime {field}")
    routes = payload.get("calibration_routes")
    if not isinstance(routes, list) or len(routes) < 2 or any(
        not isinstance(route, str) or not route.strip() for route in routes
    ) or len({route.strip() for route in routes}) != len(routes):
        raise RuntimeBundleError("bundle requires at least two distinct calibration routes")
    source, generated = payload.get("source"), payload.get("generated")
    if not isinstance(source, str) or not source.strip() or not isinstance(generated, str) or not generated.strip():
        raise RuntimeBundleError("bundle requires source and generated provenance")
    try:
        depth = depth_interval_from_dict(payload.get("depth_interval"), allow_fake=allow_fake)
    except DepthIntervalConfigError as exc:
        raise RuntimeBundleError(str(exc)) from exc
    raw_floor = payload.get("floor")
    if not isinstance(raw_floor, dict) or raw_floor.get("schema_version") != 1:
        raise RuntimeBundleError("bundle requires fitted floor calibration")
    try:
        restored_floor = dict(raw_floor)
        for key in ("calibration_false_positive_rate", "calibration_false_walkable_rate",
                    "calibration_floor_recall"):
            if restored_floor.get(key) is None:
                restored_floor[key] = float("nan")
        floor = FloorCalibration.from_dict(restored_floor)
        n = floor.n_images_with_nonfloor
        threshold = floor.threshold
        indices = [i for i, value in enumerate(floor.thresholds) if value == threshold]
        if not (0 < floor.delta < 1 and math.isfinite(threshold) and 0 <= threshold <= 1
                and indices and 0 < n <= floor.n_images and floor.monotonic
                and floor.max_depth_m is None
                and len(floor.risk_bounds) == len(floor.thresholds)
                and len(floor.mean_losses) == len(floor.thresholds)):
            raise ValueError("missing finite certified threshold or whole-image calibration support")
        index = indices[0]
        loss, bound = float(floor.mean_losses[index]), float(floor.risk_bounds[index])
        expected_bound = (n * loss + 1.0) / (n + 1.0)
        if not (0 <= loss <= 1 and math.isfinite(bound) and bound <= floor.delta
                and math.isclose(bound, expected_bound, rel_tol=1e-9, abs_tol=1e-12)):
            raise ValueError("selected floor risk bound is invalid or exceeds delta")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RuntimeBundleError(f"invalid floor calibration: {exc}") from exc
    return RuntimeCalibrationBundle(context, floor, depth, tuple(route.strip() for route in routes), source, generated)


def load_runtime_bundle(
    path: str | Path, *, expected: RuntimeCalibrationContext, allow_fake: bool = False,
) -> RuntimeCalibrationBundle:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeBundleError(f"cannot read runtime calibration bundle: {exc}") from exc
    return runtime_bundle_from_dict(payload, expected=expected, allow_fake=allow_fake)


def save_runtime_bundle(
    path: str | Path, *, context: RuntimeCalibrationContext, floor: FloorCalibration,
    depth: ConformalDepth, source: str, calibration_routes: list[str],
    mode: str = "real", generated: str | None = None,
) -> RuntimeCalibrationBundle:
    generated = generated or datetime.now(timezone.utc).isoformat()
    payload = {
        "schema_version": SCHEMA_VERSION, "context": context.to_dict(),
        "source": source, "generated": generated,
        "calibration_routes": calibration_routes, "floor": floor.to_dict(),
        "depth_interval": RuntimeDepthInterval(depth, mode, source, generated).to_dict(),
    }
    bundle = runtime_bundle_from_dict(payload, expected=context, allow_fake=mode == "fake")
    # Floor reports include NaN summary metrics when their denominator is empty.
    # Store those as null, while leaving numeric certificate fields strict.
    def finite_json(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: finite_json(item) for key, item in value.items()}
        if isinstance(value, list):
            return [finite_json(item) for item in value]
        return value
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(finite_json(payload), indent=2, allow_nan=False), encoding="utf-8")
    return bundle


__all__ = [
    "RuntimeBundleError", "RuntimeCalibrationContext", "RuntimeCalibrationBundle",
    "load_runtime_bundle", "save_runtime_bundle", "runtime_bundle_from_dict",
    "fingerprint_model_files", "sha256_file", "DEPTH_STATISTIC", "TAXONOMY_POLICY",
    "SCALE_POLICY", "PIPELINE_POLICY",
]
