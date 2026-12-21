"""Fit a runtime-bound calibration bundle from labeled real routes.

No downloads. Uses the same local model construction, resize, rectification,
detector veto and ground-plane scaling as live mode. Hold out whole routes;
never fit on the test routes. Dense depth must be measured camera Z-depth,
not predictions from the model being calibrated. Calibration is marginal,
and this command does not establish route-level or simultaneous coverage.

Each route_manifest.json must attest dense depth acquisition, for example:
"depth_provenance": {"kind": "measured", "method": "rgbd_sensor",
                     "device": "measured sensor model and acquisition ID"}.
Allowed methods are rgbd_sensor, lidar and surveyed. This metadata is an
attestation, not proof that the arrays contain independent physical camera
Z-depth in metres. Synthetic and model-estimated depth cannot certify runtime.
Frames must have camera-size depth/labels and dataset-contained file paths.

Each route resets scale and RANSAC state and processes every manifest frame.
Live capture may drop frames under load, changing the scale EMA history. That
cadence difference remains a distribution limitation requiring field evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from calibration.conformal_depth import ConformalDepth
from calibration.conformal_floor import FloorCalibration, floor_loss
from calibration.runtime_bundle import save_runtime_bundle, sha256_file
from core.config import MountConfig
from dataset.loader import load_frame
from dataset.schema import FrameRecord, validate
from geometry.scale import ScaleEstimator
from live.artifacts import load_intrinsics_json
from live.imaging import FrameRectifier, processing_size, scale_calibration, provenance_is_measured
from live.model_setup import PROFILE_SIZES, build_backends, calibration_context
from perception.pipeline import PerceptionPipeline


def fit_and_validate(samples, calibration_routes, test_routes, *, delta=0.05, alpha=0.10):
    """Fit on calibration routes and report untouched-route pixel evidence.

    One uniformly selected valid depth pixel per frame prevents treating a
    million correlated pixels in one image as a million independent examples.
    Frames within routes remain correlated; report route counts explicitly.
    """
    if len(set(calibration_routes)) < 2 or not test_routes or set(calibration_routes) & set(test_routes):
        raise ValueError("need >=2 distinct calibration routes and disjoint held-out test routes")
    available = {s["route"] for s in samples}
    if not set(calibration_routes + test_routes) <= available:
        raise ValueError("every requested route must contain usable labeled frames")
    train = [s for s in samples if s["route"] in calibration_routes]
    test = [s for s in samples if s["route"] in test_routes]
    floor = FloorCalibration(delta=delta).fit([s["probs"] for s in train], [s["mask"] for s in train])
    if not math.isfinite(floor.threshold):
        raise ValueError("floor risk target cannot be certified; collect more independently labeled frames")
    depth = ConformalDepth(alpha=alpha).fit([s["pred"] for s in train], [s["gt"] for s in train])
    bounds = depth.predict([s["pred"] for s in test])
    gt = np.asarray([s["gt"] for s in test])
    coverage = (gt >= bounds.lower) & (gt <= bounds.upper)
    losses = [floor_loss(s["probs"], s["mask"], floor.threshold) for s in test]
    report = {
        "calibration_routes": calibration_routes, "test_routes": test_routes,
        "calibration_frames": len(train), "test_frames": len(test),
        "floor_threshold": floor.threshold, "depth_pixel_coverage": float(coverage.mean()),
        "floor_nonfloor_false_positive_rate": float(np.nanmean([x["loss"] for x in losses])),
        "per_route": {r: {"frames": sum(s["route"] == r for s in test),
                          "depth_pixel_coverage": float(coverage[[s["route"] == r for s in test]].mean())}
                      for r in test_routes},
        "limitations": "Marginal sampled-pixel evidence only; correlated frames and deployment shift require independent route evaluation. Not simultaneous obstacle coverage.",
    }
    return floor, depth, report


def _dataset_path(root: Path, relative_path: str | Path) -> Path:
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"dataset path escapes dataset root: {relative_path}")
    return path


def _preflight_routes(root: Path, route_ids):
    """Verify measurement attestations and cross-route RGB leakage first."""
    routes = []
    seen_images = {}
    for route in route_ids:
        if not isinstance(route, str) or not route.strip() or Path(route).name != route or route in (".", ".."):
            raise ValueError("route IDs must be dataset directory names")
        manifest = _dataset_path(root, Path(route) / "route_manifest.json")
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"invalid manifest for route {route}")
        provenance = payload.get("depth_provenance")
        if not isinstance(provenance, dict) or provenance.get("kind") != "measured" or provenance.get("method") not in (
            "rgbd_sensor", "lidar", "surveyed",
        ) or not isinstance(provenance.get("device"), str) or not provenance["device"].strip():
            raise ValueError(f"route {route} requires measured depth_provenance with method and device")
        raw_records = payload.get("frames")
        if not isinstance(raw_records, list) or not raw_records:
            raise ValueError(f"route {route} requires labeled frames")
        records = [FrameRecord.from_dict(row) for row in raw_records]
        records.sort(key=lambda row: row.frame_index)
        if len({r.frame_index for r in records}) != len(records):
            raise ValueError(f"duplicate frame indices in {route}")
        for record in records:
            errors = validate(record)
            if errors or record.route_id != route:
                raise ValueError(f"invalid frame {record.frame_id}: {errors}")
            for path in (record.rgb_path, record.mask_path, record.depth_path):
                _dataset_path(root, path)
            rgb_path = _dataset_path(root, record.rgb_path)
            digest = sha256_file(rgb_path)
            previous = seen_images.get(digest)
            if previous is not None and previous != route:
                raise ValueError(f"duplicate RGB content across routes {previous} and {route}; possible calibration/test leakage")
            seen_images[digest] = route
        routes.append((route, records))
    return routes


def _calibration_labels(path: Path) -> np.ndarray:
    """Read original label values before the general loader coerces floats."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            names = list(archive.keys())
            if not names:
                raise ValueError(f"empty semantic mask archive: {path}")
            name = next((key for key in ("mask", "floor_mask", "segmentation", "semantic") if key in names),
                        next((key for key in names if key != "depth"), names[0]))
            return archive[name]
    if suffix == ".png":
        result = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if result is not None:
            return result
    raise ValueError(f"unsupported or unreadable semantic mask: {path}")


def collect_samples(root, route_ids, pipeline, rectifier, source_k, mount, *, seed=0):
    """Collect scaled runtime pixels after preflighting all route inputs."""
    root = Path(root).resolve()
    samples = []
    rng = np.random.default_rng(seed)
    for route, records in _preflight_routes(root, route_ids):
        pipeline.reset()
        for record in records:
            errors = validate(record)
            if errors or record.route_id != route:
                raise ValueError(f"invalid frame {record.frame_id}: {errors}")
            for key in ("fx", "fy", "cx", "cy", "width", "height"):
                if not math.isclose(float(record.intrinsics[key]), float(getattr(source_k, key)), rel_tol=1e-6):
                    raise ValueError(f"frame {record.frame_id} camera differs from calibration")
            if not math.isclose(record.mount.height_m, mount.h_known) or not math.isclose(record.mount.pitch_deg, mount.pitch_deg):
                raise ValueError(f"frame {record.frame_id} mount differs from runtime")
            frame = load_frame(root, record)
            # load_frame supports permissive integer conversion for other
            # workflows; calibration must inspect the original values first.
            frame["mask"] = _calibration_labels(_dataset_path(root, record.mask_path))
            expected_shape = (source_k.height, source_k.width)
            if frame["depth"].shape != expected_shape or frame["mask"].shape != expected_shape:
                raise ValueError(f"dense depth/mask shape differs from source camera on {record.frame_id}")
            raw_mask = np.asarray(frame["mask"])
            if not np.isin(raw_mask, [0, 1, 2, 3, 4, 255]).all():
                raise ValueError(f"illegal semantic mask IDs on {record.frame_id}; use 0,1,2,3,4,255")
            mask_uint8 = raw_mask.astype(np.uint8)
            bgr = cv2.imread(frame["rgb_path"])
            if bgr is None or bgr.shape[:2] != (source_k.height, source_k.width):
                raise ValueError(f"unreadable or mismatched image {record.frame_id}")
            size = (rectifier.K.width, rectifier.K.height)
            rgb = cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            rgb, _ = rectifier.rectify(rgb)
            mask = rectifier.rectify_labels(cv2.resize(mask_uint8, size, interpolation=cv2.INTER_NEAREST))
            truth = rectifier.rectify_depth(cv2.resize(frame["depth"], size, interpolation=cv2.INTER_NEAREST))
            out = pipeline.run(rgb, image_support_mask=rectifier.valid_mask)
            if (out.seg is None or out.lift is None
                    or any(out.statuses.get(stage) != "OK" for stage in ("seg", "depth", "lift", "scale"))):
                raise ValueError(f"geometry unavailable on {record.frame_id}; cannot silently omit difficult frames")
            if out.statuses.get("detector") != "OK":
                raise ValueError(f"detector unavailable on {record.frame_id}")
            pred = out.lift.scaled_depth
            valid = np.isfinite(truth) & (truth > 0) & np.isfinite(pred) & (pred > 0) & rectifier.valid_mask
            positions = np.flatnonzero(valid)
            if not len(positions):
                raise ValueError(f"no measured depth support on {record.frame_id}")
            selected = int(rng.choice(positions))
            samples.append({"route": route, "probs": out.seg.probs[..., 0], "mask": mask,
                            "pred": float(pred.flat[selected]), "gt": float(truth.flat[selected])})
    return samples


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--intrinsics", required=True, type=Path)
    parser.add_argument("--calibration-routes", nargs="+", required=True)
    parser.add_argument("--test-routes", nargs="+", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--profile", choices=PROFILE_SIZES, default="fast")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--parallel-inference", action="store_true")
    parser.add_argument("--depth-variant", choices=("indoor", "outdoor"), default="indoor")
    parser.add_argument("--fusion-config", default=None)
    parser.add_argument("--proc-width", type=int, default=640)
    parser.add_argument("--mount-height", type=float, default=1.4)
    parser.add_argument("--pitch", type=float, default=15.0)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.10)
    args = parser.parse_args(argv)
    payload = json.loads(args.intrinsics.read_text(encoding="utf-8"))
    if not provenance_is_measured(payload.get("provenance")):
        parser.error("a measured physical camera calibration is required")
    routes = args.calibration_routes + args.test_routes
    if len(set(routes)) != len(routes) or any(Path(r).name != r or r in (".", "..") for r in routes):
        parser.error("route IDs must be distinct directory names, with disjoint calibration and test routes")
    source_k = load_intrinsics_json(args.intrinsics)
    spec = processing_size(source_k.width, source_k.height, args.proc_width)
    k = scale_calibration(source_k, spec)
    rectifier = FrameRectifier(k, payload.get("distortion", []))
    mount = MountConfig(h_known=args.mount_height, pitch_deg=args.pitch)
    context = calibration_context(args.weights_dir, args.depth_variant, args.profile, (k.width, k.height),
                                  args.intrinsics, mount.h_known, mount.pitch_deg, args.fusion_config,
                                  device=args.device, cpu_threads=args.cpu_threads, parallel_inference=args.parallel_inference)
    seg, depth_backend, detector = build_backends(args.weights_dir, args.depth_variant, args.profile, args.fusion_config,
                                                device=args.device, cpu_threads=args.cpu_threads)
    pipeline = PerceptionPipeline(seg, depth_backend, detector, k, mount, ScaleEstimator(mount), conformal_depth_is_scaled=True,
                                  parallel_inference=args.parallel_inference)
    try:
        samples = collect_samples(args.dataset, routes, pipeline, rectifier, source_k, mount)
    finally:
        pipeline.close()
    floor, depth, report = fit_and_validate(samples, args.calibration_routes, args.test_routes, delta=args.delta, alpha=args.alpha)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.out.with_suffix(".evaluation.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Refuse to make a deployable bundle when independent pixel-level checks fail.
    if (not math.isfinite(report["floor_nonfloor_false_positive_rate"])
            or report["depth_pixel_coverage"] < 1 - args.alpha
            or report["floor_nonfloor_false_positive_rate"] > args.delta):
        raise ValueError(f"held-out checks failed; inspect {report_path}; no runtime bundle written")
    save_runtime_bundle(args.out, context=context, floor=floor, depth=depth,
                        source="scripts/calibrate_runtime.py", calibration_routes=args.calibration_routes)
    print(f"Saved matched runtime calibration to {args.out}; field validation is still required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
