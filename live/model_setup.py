"""Shared local-only runtime model construction for live use and calibration."""
from pathlib import Path
from dataclasses import asdict
from importlib.metadata import version, PackageNotFoundError
from core.config import ScaleConfig, RansacConfig
from perception.detector_veto import DETECTOR_VETO_CONFIDENCE, DETECTOR_VETO_MARGIN_PX
from live.artifacts import _yolo_weights, check_weights
from perception.seg_backend import SegFormerBackend
from perception.depth_backend import DepthAnythingBackend
from perception.detector_backend import YoloDetectorBackend
from perception.seg_fusion import MobileSAMBackend
from perception.fusion_config import load_tuned_fusion_config, wrap_seg_with_fusion, FusionConfigError
from perception.execution import InferenceExecutionConfig, configure_inference

PROFILE_SIZES = {"fast": (256,266), "balanced": (320,364), "quality": (512,518)}

def build_backends(weights, depth_variant, profile, fusion_config_json=None, *, device="cpu", cpu_threads=None,
                   unified_checkpoint=None, unified_base_weights=None):
    weights = Path(weights)
    seg_input, depth_input = PROFILE_SIZES[profile]
    execution = configure_inference(InferenceExecutionConfig(device=device, cpu_threads=cpu_threads))
    resolved_device = execution["resolved_device"]
    if unified_checkpoint:
        if fusion_config_json:
            raise ValueError("unified experiments do not support existing fusion artifacts")
        from perception.unified_backend import UnifiedPerceptionBackend
        depth_dir = weights / f"depth-anything-v2-metric-{depth_variant}-small"
        if not (depth_dir / "config.json").is_file():
            raise RuntimeError(f"local depth model is missing: {depth_dir}")
        joint = UnifiedPerceptionBackend(
            checkpoint=unified_checkpoint,
            base_weights=unified_base_weights or weights / "yolo26n-seg.pt",
            device=resolved_device, input_size=seg_input)
        depth = DepthAnythingBackend(variant=depth_variant, weights_dir=depth_dir,
                                     input_size=depth_input, device=resolved_device)
        for backend in (joint, depth):
            backend.execution_report = dict(execution)
        return joint, depth, None
    missing = check_weights(weights, depth_variant)
    if missing:
        lines = [
            f"  - {item['model']} (expected at {item['expected_path']})"
            for item in missing
        ]
        raise RuntimeError(
            "real model weights are missing:\n"
            + "\n".join(lines)
            + "\nFetch them with: python scripts/fetch_models.py --yes"
        )
    depth_dir = (
        weights
        / f"depth-anything-v2-metric-{depth_variant}-small"
    )
    seg = SegFormerBackend(
        weights_dir=weights / "segformer-b0-ade",
        input_size=seg_input,
        device=resolved_device,
    )
    depth = DepthAnythingBackend(
        variant=depth_variant,
        weights_dir=depth_dir,
        input_size=depth_input,
        device=resolved_device,
    )
    detector = YoloDetectorBackend(weights=_yolo_weights(weights), device=resolved_device)
    if fusion_config_json:
        try:
            fusion = load_tuned_fusion_config(
                fusion_config_json, allow_fake=False
            )
        except FusionConfigError as exc:
            raise ValueError(f"fusion config error: {exc}") from exc
        if fusion.enabled:
            sam = MobileSAMBackend(
                checkpoint=weights / "mobile-sam" / "mobile_sam.pt", device=resolved_device,
            )
            errors = sam.preflight()
            if errors:
                raise RuntimeError(
                    "tuned fusion is enabled but MobileSAM is not ready: "
                    + "; ".join(errors)
                )
            seg = wrap_seg_with_fusion(seg, sam, fusion)
    # Fusion wrappers have no device property of their own; expose the common
    # resolved policy for runner diagnostics without inspecting private models.
    seg.device = resolved_device
    for backend in (seg, depth, detector):
        backend.execution_report = dict(execution)
    return seg, depth, detector

from calibration.runtime_bundle import RuntimeCalibrationContext, fingerprint_model_files, sha256_file

def calibration_context(weights, depth_variant, profile, processing_size, intrinsics_json, mount_height_m, pitch_deg, fusion_config_json=None, *, device="cpu", cpu_threads=None, parallel_inference=False):
    weights = Path(weights)
    seg_input, depth_input = PROFILE_SIZES[profile]
    execution = configure_inference(InferenceExecutionConfig(device=device, cpu_threads=cpu_threads))
    # Bind the resolved behavior, allowing auto and an equivalent explicit
    # device to share a bundle while rejecting hardware/thread policy changes.
    execution.pop("requested_device")
    execution["parallel_inference"] = bool(parallel_inference)
    paths = {"seg": weights / "segformer-b0-ade",
             "depth": weights / ("depth-anything-v2-metric-" + depth_variant + "-small"),
             "detector": _yolo_weights(weights)}
    if fusion_config_json:
        paths["fusion_config"] = Path(fusion_config_json)
        if load_tuned_fusion_config(fusion_config_json, allow_fake=False).enabled:
            paths["sam"] = weights / "mobile-sam" / "mobile_sam.pt"
    runtime_versions = {}
    for package in ("numpy", "opencv-python", "torch", "transformers", "ultralytics", "timm"):
        try:
            runtime_versions[package] = version(package)
        except PackageNotFoundError:
            runtime_versions[package] = "missing"
    return RuntimeCalibrationContext(
        model_hashes=fingerprint_model_files(paths),
        processing_size=(processing_size[0], processing_size[1]),
        input_profile={"seg": seg_input, "depth": depth_input,
                       "execution": execution,
                       "mount_height_m": float(mount_height_m), "pitch_deg": float(pitch_deg),
                       "runtime_versions": runtime_versions,
                       "scale_config": asdict(ScaleConfig()), "ransac_config": asdict(RansacConfig()),
                       "veto_config": {"tau0_m": 0.10, "tau1": 0.02,
                                       "detector_confidence": DETECTOR_VETO_CONFIDENCE,
                                       "detector_margin_px": DETECTOR_VETO_MARGIN_PX}},
        camera_hash=sha256_file(intrinsics_json),
    )
