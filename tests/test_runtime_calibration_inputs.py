"""Calibration-input regressions without models, cameras or training."""
from __future__ import annotations

import json
from types import SimpleNamespace
import numpy as np
import pytest

from core.config import Intrinsics, MountConfig
from dataset.schema import FrameRecord, MountInfo, Tags
from live.imaging import FrameRectifier
from scripts.calibrate_runtime import collect_samples

SOURCE_K = Intrinsics(10.0, 10.0, 4.0, 3.0, 8, 6)
PROC_K = Intrinsics(5.0, 5.0, 2.0, 1.5, 4, 3)
MOUNT = MountConfig(h_known=1.4, pitch_deg=15.0)
PROVENANCE = {"kind": "measured", "method": "rgbd_sensor", "device": "fixture sensor"}


class FixturePipeline:
    def __init__(self, failure=None):
        self.calls = []
        self.resets = 0
        self.failure = failure

    def reset(self):
        self.resets += 1

    def run(self, rgb, *, image_support_mask):
        self.calls.append((rgb.copy(), image_support_mask.copy()))
        statuses = {stage: "OK" for stage in ("seg", "depth", "lift", "scale", "detector")}
        if self.failure:
            statuses[self.failure] = "error:fixture"
        probs = np.zeros((*rgb.shape[:2], 4), dtype=np.float32)
        probs[..., 0] = 0.9
        return SimpleNamespace(seg=SimpleNamespace(probs=probs),
                               lift=SimpleNamespace(scaled_depth=np.full(rgb.shape[:2], 7.0)),
                               statuses=statuses)


def _route(root, route="a", *, shade=10, shape=(6, 8), dtype=np.uint8, provenance=PROVENANCE):
    directory = root / route
    directory.mkdir()
    rgb = np.full((6, 8, 3), shade, dtype=np.uint8)
    (directory / "rgb.ppm").write_bytes(b"P6\n8 6\n255\n" + rgb.tobytes())
    np.save(directory / "depth.npy", np.full(shape, 2.5, dtype=np.float32))
    np.save(directory / "mask.npy", np.ones(shape, dtype=dtype))
    record = FrameRecord(
        frame_id=f"{route}_0", route_id=route, frame_index=0, timestamp_ns=1,
        rgb_path=f"{route}/rgb.ppm", depth_path=f"{route}/depth.npy", mask_path=f"{route}/mask.npy",
        intrinsics={key: getattr(SOURCE_K, key) for key in ("fx", "fy", "cx", "cy", "width", "height")},
        mount=MountInfo(MOUNT.h_known, MOUNT.pitch_deg), tags=Tags("indoor", "day", "none", "none"),
    )
    payload = {"frames": [record.to_dict()]}
    if provenance is not None:
        payload["depth_provenance"] = provenance
    path = directory / "route_manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _collect(root, pipeline, routes=("a",)):
    return collect_samples(root, list(routes), pipeline, FrameRectifier(PROC_K, []), SOURCE_K, MOUNT)


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.int64])
def test_legal_mask_dtypes_use_scaled_runtime_depth_and_shared_geometry(tmp_path, dtype):
    _route(tmp_path, dtype=dtype)
    pipeline = FixturePipeline()
    samples = _collect(tmp_path, pipeline)
    assert pipeline.resets == 1 and len(pipeline.calls) == 1
    assert pipeline.calls[0][0].shape == (3, 4, 3)
    assert pipeline.calls[0][1].all()
    assert samples[0]["mask"].dtype == np.uint8
    assert samples[0]["pred"] == 7.0  # fixture's scaled depth, never raw backend depth
    assert samples[0]["gt"] == 2.5


def test_mismatched_dense_gt_camera_geometry_is_rejected(tmp_path):
    _route(tmp_path, shape=(3, 4))
    pipeline = FixturePipeline()
    with pytest.raises(ValueError, match="shape differs"):
        _collect(tmp_path, pipeline)
    assert not pipeline.calls


def test_illegal_mask_ids_are_rejected_before_uint8_conversion(tmp_path):
    _route(tmp_path, dtype=np.int64)
    mask = np.ones((6, 8), dtype=np.int64)
    mask[0, 0] = 257
    np.save(tmp_path / "a/mask.npy", mask)
    pipeline = FixturePipeline()
    with pytest.raises(ValueError, match="illegal semantic"):
        _collect(tmp_path, pipeline)
    assert not pipeline.calls


def test_fractional_mask_ids_cannot_be_truncated_into_legal_labels(tmp_path):
    _route(tmp_path)
    mask = np.ones((6, 8), dtype=np.float32)
    mask[0, 0] = 1.5
    np.save(tmp_path / "a/mask.npy", mask)
    with pytest.raises(ValueError, match="illegal semantic"):
        _collect(tmp_path, FixturePipeline())


@pytest.mark.parametrize("provenance", [None, {"kind": "synthetic", "method": "rgbd_sensor", "device": "x"},
                                       {"kind": "measured", "method": "model", "device": "x"},
                                       {"kind": "measured", "method": "lidar", "device": " "}])
def test_depth_measurement_attestation_is_required(tmp_path, provenance):
    _route(tmp_path, provenance=provenance)
    pipeline = FixturePipeline()
    with pytest.raises(ValueError, match="depth_provenance"):
        _collect(tmp_path, pipeline)
    assert not pipeline.calls


def test_cross_route_copied_rgb_is_rejected_before_any_inference(tmp_path):
    _route(tmp_path, "a", shade=10)
    _route(tmp_path, "b", shade=10)
    pipeline = FixturePipeline()
    with pytest.raises(ValueError, match="duplicate RGB content"):
        _collect(tmp_path, pipeline, ("a", "b"))
    assert not pipeline.calls and not pipeline.resets


def test_shared_floor_labels_do_not_cause_false_leakage_and_routes_reset(tmp_path):
    _route(tmp_path, "a", shade=10)
    _route(tmp_path, "b", shade=20)
    pipeline = FixturePipeline()
    assert len(_collect(tmp_path, pipeline, ("a", "b"))) == 2
    assert pipeline.resets == 2


def test_paths_cannot_escape_dataset_root(tmp_path):
    path = _route(tmp_path)
    payload = json.loads(path.read_text())
    payload["frames"][0]["depth_path"] = "../outside.npy"
    path.write_text(json.dumps(payload))
    pipeline = FixturePipeline()
    with pytest.raises(ValueError, match="escapes dataset root"):
        _collect(tmp_path, pipeline)
    assert not pipeline.calls


@pytest.mark.parametrize("stage", ["seg", "depth", "lift", "scale", "detector"])
def test_source_stage_failures_cannot_be_silently_filtered_out(tmp_path, stage):
    _route(tmp_path)
    with pytest.raises(ValueError, match="unavailable"):
        _collect(tmp_path, FixturePipeline(failure=stage))


def test_camera_and_mount_mismatch_are_rejected(tmp_path):
    path = _route(tmp_path)
    payload = json.loads(path.read_text())
    payload["frames"][0]["intrinsics"]["fx"] = 20.0
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="camera differs"):
        _collect(tmp_path, FixturePipeline())
    payload["frames"][0]["intrinsics"]["fx"] = SOURCE_K.fx
    payload["frames"][0]["mount"]["height_m"] = 1.8
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="mount differs"):
        _collect(tmp_path, FixturePipeline())
