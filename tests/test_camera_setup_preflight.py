"""Camera quality preflight reads declared evidence without models or cameras."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_camera_setup as camera


def _payload():
    return dict(provenance="calibrated", fx=100., fy=105., cx=80., cy=60.,
                image_size=[160, 120], distortion=[0., 0., 0., 0., 0.],
                board=dict(inner_corners=[9, 6], square_size_m=.025, views_used=10),
                rms_reprojection_error=.4, per_view_errors=[.3] * 10, device="test camera")


def _write(tmp_path, payload):
    path = tmp_path / "camera.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_measured_quality_report_has_hash_and_explicit_limits(tmp_path):
    path = _write(tmp_path, _payload())
    report = camera.check_camera_setup(path)
    assert report["pass"] and report["status"] == "pass"
    assert report["inputs"]["intrinsics_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["quality"]["views_used"] == 10
    assert report["intrinsics"]["rectified_support_fraction"] == 1
    assert any("not a runtime calibration bundle" in warning for warning in report["warnings"])
    json.dumps(report, allow_nan=False)


def test_missing_quality_is_incomplete_without_changing_runtime_schema(tmp_path):
    payload = _payload()
    for key in ("board", "rms_reprojection_error", "per_view_errors", "distortion"):
        del payload[key]
    report = camera.check_camera_setup(_write(tmp_path, payload))
    assert not report["pass"] and report["status"] == "incomplete"
    assert len(report["reasons"]) == 4


@pytest.mark.parametrize("field,value", [("fx", 0), ("fx", float("nan")), ("fy", "105"),
    ("cx", 160), ("cy", -1), ("image_size", [160.5, 120]), ("image_size", [True, 120]),
    ("distortion", [0, 0, 0]), ("distortion", [0, 0, float("inf"), 0]),
    ("rms_reprojection_error", 1.2), ("rms_reprojection_error", -1),
    ("per_view_errors", [.3]), ("per_view_errors", [float("nan")] * 10),
    ("provenance", "synthetic"), ("provenance", "assumed_hfov"), ("synthetic", True)])
def test_invalid_or_unmeasured_evidence_fails(tmp_path, field, value):
    payload = _payload()
    payload[field] = value
    report = camera.check_camera_setup(_write(tmp_path, payload))
    assert report["status"] == "fail" and not report["pass"]
    assert report["reasons"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("field,value", [("views_used", 9), ("views_used", True),
    ("square_size_m", 0), ("inner_corners", [1, 6])])
def test_invalid_checkerboard_metadata_fails(tmp_path, field, value):
    payload = _payload()
    payload["board"][field] = value
    assert camera.check_camera_setup(_write(tmp_path, payload))["status"] == "fail"


@pytest.mark.parametrize("options", [dict(mount_height_m=.1), dict(pitch_deg=61),
    dict(pitch_deg=float("nan")), dict(max_rms_px=0)])
def test_invalid_mount_or_threshold_fails(tmp_path, options):
    report = camera.check_camera_setup(_write(tmp_path, _payload()), **options)
    assert report["status"] == "fail"
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("payload", [None, [], "invalid"])
def test_nonobject_json_fails(tmp_path, payload):
    report = camera.check_camera_setup(_write(tmp_path, payload))
    assert report["status"] == "fail"


def test_malformed_json_still_produces_failure_report(tmp_path):
    path = tmp_path / "camera.json"
    path.write_text("{ invalid", encoding="utf-8")
    output = tmp_path / "report.json"
    assert camera.main(["--intrinsics", str(path), "--out", str(output)]) == 1
    assert json.loads(output.read_text())["status"] == "fail"


@pytest.mark.parametrize("old,new", [
    ('"rms_reprojection_error": 0.4', '"rms_reprojection_error": 99, "rms_reprojection_error": 0.4'),
    ('"views_used": 10', '"views_used": 1, "views_used": 10'),
])
def test_duplicate_json_keys_cannot_hide_failing_evidence(tmp_path, old, new):
    path = tmp_path / "camera.json"
    path.write_text(json.dumps(_payload()).replace(old, new), encoding="utf-8")
    report = camera.check_camera_setup(path)
    assert report["status"] == "fail" and not report["pass"]
    assert any("duplicate JSON key" in reason for reason in report["reasons"])


def test_global_rms_cannot_contradict_large_per_view_errors(tmp_path):
    payload = _payload()
    payload["per_view_errors"] = [100.] * 10
    report = camera.check_camera_setup(_write(tmp_path, payload))
    assert report["status"] == "fail" and not report["pass"]
    assert any("contradicts" in reason for reason in report["reasons"])


@pytest.mark.parametrize("rms,per_view", [(.4, .4002), (0., .0000005)])
def test_small_quality_metadata_rounding_differences_are_tolerated(tmp_path, rms, per_view):
    payload = _payload()
    payload.update(rms_reprojection_error=rms, per_view_errors=[per_view] * 10)
    assert camera.check_camera_setup(_write(tmp_path, payload))["pass"]


def test_outlier_view_warns_without_replacing_global_rms_criterion(tmp_path):
    payload = _payload()
    # Ten equal-sized views can have this pooled RMS with one larger error.
    payload.update(rms_reprojection_error=.98, per_view_errors=[.1] * 9 + [3.])
    report = camera.check_camera_setup(_write(tmp_path, payload))
    assert report["pass"]
    assert any("per-view errors exceed" in warning for warning in report["warnings"])


@pytest.mark.parametrize("source", ["0", "https://example.invalid/video.mp4"])
def test_live_camera_and_network_sources_never_open(tmp_path, monkeypatch, source):
    monkeypatch.setattr(camera, "VideoSource", lambda *_args: pytest.fail("must not open source"))
    report = camera.check_camera_setup(_write(tmp_path, _payload()), source=source)
    assert report["status"] == "fail"


@pytest.mark.parametrize("dimensions,readable,expected", [((160, 120), True, "pass"),
    ((320, 240), True, "fail"), ((160, 120), False, "fail")])
def test_video_dimensions_and_decoder_cleanup(tmp_path, monkeypatch, dimensions, readable, expected):
    source = tmp_path / "recorded.mp4"
    source.write_bytes(b"recorded fixture")
    released = []
    width, height = dimensions
    fake = SimpleNamespace(open=lambda: SimpleNamespace(width=width, height=height),
        read=lambda: np.zeros((height, width, 3), np.uint8) if readable else None,
        release=lambda: released.append(True))
    monkeypatch.setattr(camera, "VideoSource", lambda path: fake)
    report = camera.check_camera_setup(_write(tmp_path, _payload()), source=source)
    assert report["status"] == expected
    assert report["inputs"]["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert released == [True]


def test_conflicting_camera_matrix_fails(tmp_path):
    payload = _payload()
    payload["camera_matrix"] = [[99, 0, 80], [0, 105, 60], [0, 0, 1]]
    assert camera.check_camera_setup(_write(tmp_path, payload))["status"] == "fail"


def test_output_cannot_overwrite_calibration(tmp_path):
    path = _write(tmp_path, _payload())
    original = path.read_bytes()
    assert camera.main(["--intrinsics", str(path), "--out", str(path)]) == 2
    assert path.read_bytes() == original


def test_cli_writes_pass_report_and_honors_threshold(tmp_path):
    payload = _payload()
    payload["rms_reprojection_error"] = 1.2
    path = _write(tmp_path, payload)
    output = tmp_path / "report.json"
    assert camera.main(["--intrinsics", str(path), "--max-rms", "1.5", "--out", str(output)]) == 0
    assert json.loads(output.read_text())["pass"]
