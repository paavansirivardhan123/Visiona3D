"""Read-only camera calibration quality preflight; no models or live camera.

Checks declared calibration evidence, never manufactures a calibration or
certifies physical-camera authenticity, mounting, or navigation safety.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from live.artifacts import load_intrinsics_json
from live.imaging import FrameRectifier, provenance_is_measured
from live.source import VideoSource


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def check_camera_setup(intrinsics_path, *, source=None, mount_height_m=1.4,
                       pitch_deg=15.0, max_rms_px=1.0):
    """Return pass/fail/incomplete for declared evidence and optional video.

    Missing evidence is incomplete; contradictory or invalid evidence fails.
    This independent preflight adds quality checks, without changing which
    intrinsic files the runtime loader accepts.
    """
    failed, missing = [], []
    path = Path(intrinsics_path)
    report = {
        "schema_version": 1, "status": "incomplete", "pass": False,
        "reasons": [], "warnings": [
            "Calibration provenance and quality are declared metadata; authenticity of physical measurements is not verified.",
            "Mount height and pitch are supplied settings, not measurements verified by this preflight.",
            "A passing quality preflight is not a runtime calibration bundle or navigation safety certificate.",
        ],
        "inputs": {"intrinsics_path": str(path.resolve())},
        "mount": {}, "intrinsics": None, "quality": {}, "source": None,
        "criteria": {"max_rms_px": max_rms_px if _number(max_rms_px) else None,
                     "min_board_views": 10, "max_image_pixels": 16777216},
    }

    def finish():
        report["status"] = "fail" if failed else "incomplete" if missing else "pass"
        report["pass"] = report["status"] == "pass"
        report["reasons"] = failed + ["missing evidence: " + item for item in missing]
        return report

    for name, value, low, high in (("height_m", mount_height_m, .2, 3), ("pitch_deg", pitch_deg, -60, 60)):
        if not _number(value) or not low <= value <= high:
            failed.append(f"mount {name} must be finite and in [{low}, {high}]")
        else:
            report["mount"][name] = float(value)
    if not _number(max_rms_px) or max_rms_px <= 0:
        failed.append("max_rms_px must be finite and positive")
    try:
        raw = path.read_bytes()
        report["inputs"]["intrinsics_sha256"] = hashlib.sha256(raw).hexdigest()
        payload = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_json_object)
        if not isinstance(payload, dict):
            raise ValueError("intrinsics JSON must contain an object")
    except (OSError, ValueError, UnicodeError) as exc:
        failed.append(f"cannot read intrinsics: {type(exc).__name__}: {exc}")
        return finish()

    provenance = payload.get("provenance")
    if payload.get("synthetic") is True or (isinstance(provenance, str) and "synthetic" in provenance.lower()):
        failed.append("synthetic camera calibration is not physical-camera evidence")
    elif provenance is None or provenance == "":
        missing.append("measured calibration provenance")
    elif not isinstance(provenance, str) or not provenance_is_measured(provenance):
        failed.append("calibration provenance must identify a measured physical camera")
    report["inputs"]["declared_provenance"] = provenance if isinstance(provenance, str) else None
    size = payload.get("image_size", [payload.get("width"), payload.get("height")])
    valid_size = (isinstance(size, list) and len(size) == 2
                  and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size))
    if not valid_size or size[0] * size[1] > 16777216:
        failed.append("image size must contain positive integers within the 16777216-pixel preflight limit")
    if not all(_number(payload.get(key)) for key in ("fx", "fy", "cx", "cy")):
        failed.append("fx, fy, cx and cy must be finite numeric values")
    K = None
    if valid_size and size[0] * size[1] <= 16777216 and all(_number(payload.get(key)) for key in ("fx", "fy", "cx", "cy")):
        try:
            K = load_intrinsics_json(path)
            if not 0 <= K.cx < K.width or not 0 <= K.cy < K.height:
                raise ValueError("principal point must lie within the calibrated image")
            report["intrinsics"] = {"fx": K.fx, "fy": K.fy, "cx": K.cx, "cy": K.cy,
                                    "image_size": [K.width, K.height]}
            if "camera_matrix" in payload:
                matrix = np.asarray(payload["camera_matrix"])
                if matrix.shape != (3, 3) or matrix.dtype.kind not in "ifu" or not np.isfinite(matrix).all() or not np.allclose(matrix, K.as_matrix(), atol=1e-6, rtol=1e-6):
                    raise ValueError("camera_matrix must match fx/fy/cx/cy and the supported zero-skew pinhole model")
            if "distortion" not in payload:
                missing.append("distortion coefficients (an explicit empty list declares no distortion)")
            else:
                distortion = payload["distortion"]
                if not isinstance(distortion, list) or any(not _number(value) for value in distortion):
                    raise ValueError("distortion must be a list of finite numbers")
                rectifier = FrameRectifier(K, distortion)
                report["intrinsics"]["distortion_coefficients"] = len(distortion)
                report["intrinsics"]["rectified_support_fraction"] = float(np.mean(rectifier.valid_mask))
                if not np.any(rectifier.valid_mask):
                    failed.append("distortion model leaves no supported image pixels")
        except Exception as exc:
            failed.append(f"invalid camera geometry: {exc}")
    board = payload.get("board")
    views = None
    if board is None:
        missing.append("checkerboard configuration and view count")
    elif not isinstance(board, dict):
        failed.append("board must be an object")
    else:
        for key in ("inner_corners", "square_size_m", "views_used"):
            if key not in board:
                missing.append("board." + key)
        corners = board.get("inner_corners")
        if "inner_corners" in board and (not isinstance(corners, list) or len(corners) != 2 or any(not isinstance(v, int) or isinstance(v, bool) or v < 2 for v in corners)):
            failed.append("board inner_corners must be two integers at least 2")
        square = board.get("square_size_m")
        if "square_size_m" in board and (not _number(square) or square <= 0):
            failed.append("board square_size_m must be finite and positive")
        views = board.get("views_used")
        if "views_used" in board and (isinstance(views, bool) or not isinstance(views, int) or views < 10):
            failed.append("board must report at least 10 usable views")
        elif isinstance(views, int) and not isinstance(views, bool):
            report["quality"]["views_used"] = views
    rms = payload.get("rms_reprojection_error")
    if "rms_reprojection_error" not in payload:
        missing.append("rms_reprojection_error")
    elif not _number(rms) or rms < 0:
        failed.append("RMS reprojection error must be finite and nonnegative")
    else:
        report["quality"]["rms_reprojection_error_px"] = float(rms)
        if _number(max_rms_px) and rms > max_rms_px:
            failed.append("RMS reprojection error exceeds the configured quality threshold")
    errors = payload.get("per_view_errors")
    if errors is None:
        missing.append("per_view_errors")
    elif not isinstance(errors, list) or not errors or any(not _number(value) or value < 0 for value in errors):
        failed.append("per_view_errors must be a nonempty list of finite nonnegative pixel errors")
    else:
        maximum_error = float(max(errors))
        report["quality"]["per_view_error_max_px"] = maximum_error
        report["quality"]["per_view_error_mean_px"] = (
            maximum_error * (math.fsum(value / maximum_error for value in errors) / len(errors))
            if maximum_error else 0.0)
        if isinstance(views, int) and len(errors) != views:
            failed.append("per_view_errors length must match board.views_used")
        mean_error = report["quality"]["per_view_error_mean_px"]
        # calibrate_camera.py uses the same checkerboard point count per view.
        # Its pooled RMS cannot be below the mean of the per-view mean errors;
        # allow small serialization/rounding differences in declared metadata.
        if (_number(rms) and rms >= 0 and rms < mean_error
                and not math.isclose(rms, mean_error, rel_tol=1e-3, abs_tol=1e-6)):
            failed.append("RMS reprojection error contradicts the mean per-view errors")
        if _number(max_rms_px) and max_rms_px > 0 and maximum_error > max_rms_px:
            report["warnings"].append(
                "Some per-view errors exceed the global RMS threshold; inspect those views and consider recapturing them."
            )
    if not payload.get("device") or payload.get("device") == "unknown":
        report["warnings"].append("Camera device identity is unspecified; confirm this calibration belongs to the camera used for recording.")

    if source is not None:
        video_path = Path(str(source))
        if str(source).strip().isdigit() or "://" in str(source) or not video_path.is_file():
            failed.append("source must be an existing local prerecorded file; live camera indices and URLs are not accepted")
        else:
            video = VideoSource(str(video_path.resolve()))
            try:
                report["inputs"]["source_path"] = str(video_path.resolve())
                report["inputs"]["source_sha256"] = _sha256(video_path)
                info = video.open()
                frame = video.read()
                if frame is None:
                    raise ValueError("video has no decodable first frame")
                if (frame.shape[1], frame.shape[0]) != (info.width, info.height):
                    raise ValueError("decoded frame dimensions disagree with video metadata")
                report["source"] = {"image_size": [info.width, info.height], "first_frame_decoded": True}
                if K is not None and (info.width, info.height) != (K.width, K.height):
                    failed.append("video resolution does not match camera calibration")
            except Exception as exc:
                failed.append(f"cannot validate prerecorded source: {type(exc).__name__}: {exc}")
            finally:
                video.release()
    try:
        if _sha256(path) != report["inputs"]["intrinsics_sha256"]:
            failed.append("intrinsics changed during preflight; rerun against a stable file")
    except OSError as exc:
        failed.append(f"intrinsics became unavailable during preflight: {exc}")
    return finish()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intrinsics", required=True)
    parser.add_argument("--source", help="optional local prerecorded video; never opens a live camera")
    parser.add_argument("--mount-height", type=float, default=1.4)
    parser.add_argument("--pitch", type=float, default=15)
    parser.add_argument("--max-rms", type=float, default=1.0, help="declared RMS quality threshold in pixels")
    parser.add_argument("--out", required=True, help="JSON report path")
    args = parser.parse_args(argv)
    destination = Path(args.out)
    protected = [Path(args.intrinsics)] + ([Path(args.source)] if args.source else [])
    if any(destination.resolve() == value.resolve() for value in protected):
        print("ERROR: output must not overwrite the intrinsics or source file", file=sys.stderr)
        return 2
    report = check_camera_setup(args.intrinsics, source=args.source, mount_height_m=args.mount_height,
                                pitch_deg=args.pitch, max_rms_px=args.max_rms)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"ERROR: cannot write report: {exc}", file=sys.stderr)
        return 2
    print(f"Camera setup preflight: {report['status']} — {destination}")
    for reason in report["reasons"]:
        print("  " + reason)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
