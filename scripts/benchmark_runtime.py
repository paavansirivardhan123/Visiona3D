"""Reproducible offline full-pipeline benchmark, with separate model warmup.

Example::

    python scripts/benchmark_runtime.py --source clip.mp4 --demo --hfov 45 \
        --frames 30 --profile fast --cpu-threads 2 --out reports/benchmark.json

Run a second invocation with ``--parallel-inference`` and the same input/start
frame/profile/thread budget to compare execution. Results measure host-side
processing with audio and optional outputs disabled, not physical camera or
audible-warning delay. No weights are fetched and no safety rule is relaxed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calibration.runtime_bundle import fingerprint_model_files, sha256_file
from live.artifacts import _yolo_weights
from live.runner import LiveConfig, LiveRunner, PROFILES
from perception.execution import InferenceExecutionConfig
from perception.fusion_config import load_tuned_fusion_config


def _positive(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="local prerecorded video; camera indices are rejected")
    geometry = parser.add_mutually_exclusive_group(required=True)
    geometry.add_argument("--intrinsics")
    geometry.add_argument("--hfov", type=float)
    parser.add_argument("--demo", action="store_true", help="explicit experimental mode without a validated bundle")
    parser.add_argument("--calibration-bundle")
    parser.add_argument("--frames", type=_positive, default=30)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--warmup-frames", type=int, default=2)
    parser.add_argument("--profile", choices=PROFILES, default="fast")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=_positive)
    parser.add_argument("--parallel-inference", action="store_true")
    parser.add_argument("--unified-checkpoint")
    parser.add_argument("--unified-base-weights")
    parser.add_argument("--movement-confirmations", type=int, default=2)
    parser.add_argument("--proc-width", type=int, default=640)
    parser.add_argument("--mount-height", type=float, default=1.4)
    parser.add_argument("--pitch", type=float, default=15.0)
    parser.add_argument("--depth-variant", choices=("indoor", "outdoor"), default="indoor")
    parser.add_argument("--weights-dir", default=str(REPO_ROOT / "weights"))
    parser.add_argument("--fusion-config")
    parser.add_argument("--goal-class")
    parser.add_argument("--max-frame-age", type=float, default=1.0)
    parser.add_argument("--out", required=True, help="JSON result path")
    return parser


def _model_hashes(config: LiveConfig) -> dict:
    weights = Path(config.weights_dir)
    if config.unified_checkpoint:
        return fingerprint_model_files({
            "unified_checkpoint": config.unified_checkpoint,
            "unified_base_weights": config.unified_base_weights or weights / "yolo26n-seg.pt",
            "depth": weights / f"depth-anything-v2-metric-{config.depth_variant}-small",
        })
    paths = {
        "seg": weights / "segformer-b0-ade",
        "depth": weights / f"depth-anything-v2-metric-{config.depth_variant}-small",
        "detector": _yolo_weights(weights),
    }
    if config.fusion_config_json:
        paths["fusion_config"] = Path(config.fusion_config_json)
        if load_tuned_fusion_config(config.fusion_config_json, allow_fake=False).enabled:
            paths["sam"] = weights / "mobile-sam" / "mobile_sam.pt"
    return fingerprint_model_files(paths)


def _environment() -> dict:
    packages = {}
    for package in ("numpy", "opencv-python", "torch", "transformers", "ultralytics"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "missing"
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        source = Path(args.source).resolve()
        if str(args.source).strip().isdigit() or not source.is_file():
            raise ValueError("benchmark source must be an existing local prerecorded video, not a camera index")
        if not args.demo and (not args.intrinsics or not args.calibration_bundle):
            raise ValueError("use --demo for experimental benchmarking or supply measured --intrinsics and --calibration-bundle")
        InferenceExecutionConfig(args.device, args.cpu_threads)
        config = LiveConfig(
            source=str(source), intrinsics_json=args.intrinsics, hfov_deg=args.hfov,
            demo=args.demo, calibration_bundle_json=args.calibration_bundle,
            profile=args.profile, device=args.device, cpu_threads=args.cpu_threads,
            parallel_inference=args.parallel_inference, warmup_frames=args.warmup_frames,
            unified_checkpoint=args.unified_checkpoint, unified_base_weights=args.unified_base_weights,
            movement_confirmations=args.movement_confirmations,
            proc_width=args.proc_width, mount_height_m=args.mount_height, pitch_deg=args.pitch,
            weights_dir=args.weights_dir, depth_variant=args.depth_variant,
            fusion_config_json=args.fusion_config, goal_class=args.goal_class,
            max_frames=args.frames, start_frame=args.start_frame, max_frame_age_s=args.max_frame_age,
            headless=True, realtime=False, enable_db=False, speech=False, speak_objects=False,
            voice=False, voice_agent=False, loop=False,
            summary_json=args.out,
        )
        config.validate()
        # Hash assets before timing starts, recording exactly the input and
        # model set used by this run without inflating measured startup time.
        provenance = {
            "source_sha256": sha256_file(source),
            "source_bytes": source.stat().st_size,
            "model_hashes": _model_hashes(config),
            "intrinsics_sha256": sha256_file(args.intrinsics) if args.intrinsics else None,
            "calibration_bundle_sha256": sha256_file(args.calibration_bundle) if args.calibration_bundle else None,
        }
        runner = LiveRunner(config)
        summary = runner.run()
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"ERROR: benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    problems = []
    if summary.get("processed", 0) != args.frames:
        problems.append(f"insufficient frames: requested {args.frames}, processed {summary.get('processed', 0)}")
    if summary.get("errors"):
        problems.append("runtime errors occurred; inspect summary.errors")
    status_counts = summary.get("perception_status_counts", {})
    for stage in ("seg", "depth", "detector"):
        if status_counts.get(f"{stage}:OK", 0) != args.frames:
            problems.append(f"{stage} did not produce valid output for every measured frame")
    configuration = asdict(config)
    configuration["weights_dir"] = str(configuration["weights_dir"])
    result = {
        "schema_version": 1,
        "complete": not problems,
        "problems": problems,
        "requested_frames": args.frames,
        "configuration": configuration,
        "provenance": provenance,
        "environment": _environment(),
        "measurement_scope": "offline full processing; audio, display, DB, map export and video export disabled; warmup separate",
        "interpretation": "performance evidence only; STOP decisions and latency do not establish navigation accuracy or safety",
        "summary": summary,
    }
    try:
        output = Path(args.out)
        if output.resolve() == source:
            raise ValueError("benchmark output must not overwrite the source video")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, default=str, allow_nan=False), encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"ERROR: cannot save benchmark: {exc}", file=sys.stderr)
        return 2
    print(f"Saved {'complete' if result['complete'] else 'incomplete'} benchmark to {output}")
    for problem in problems:
        print(f"  {problem}")
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
