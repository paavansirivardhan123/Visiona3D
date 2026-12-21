"""Adverse-case regressions for runtime perception and calibration."""
from __future__ import annotations

from dataclasses import replace
import json
import numpy as np
import pytest

from calibration.conformal_depth import ConformalDepth
from calibration.conformal_floor import FloorCalibration
from calibration.depth_interval_config import DepthIntervalConfigError, depth_interval_from_dict, RuntimeDepthInterval
from calibration.runtime_bundle import (
    RuntimeBundleError, RuntimeCalibrationContext, fingerprint_model_files,
    load_runtime_bundle, save_runtime_bundle,
)
from core.config import Config, Intrinsics, MountConfig
from live.anchors import assign_track_ids
from live.imaging import FrameRectifier
from perception.class_map import build_class_map
from perception.detector_veto import detection_veto_mask
from perception.interfaces import Det2D, SegOutput
from perception.tracker import ObjectTracker
from tests.test_pipeline import H, W, IMAGE, SCENE, _pipeline
from perception.fakes import FakeDepthBackend, FakeSegBackend


@pytest.mark.parametrize("q", [1.0, 2.0, float("inf"), -0.1, float("nan")])
@pytest.mark.parametrize("group", [False, True])
def test_runtime_rejects_degenerate_pooled_and_group_quantiles(q, group):
    depth = ConformalDepth(min_group_size=2).fit(np.full(20, 2.0), np.full(20, 1.8))
    artifact = RuntimeDepthInterval(depth, "real", "test", "today").to_dict()
    if group:
        artifact["model"]["group_quantiles"] = {"near": q}
        artifact["model"]["group_counts"] = {"near": 20}
    else:
        artifact["model"]["pooled_quantile"] = q
    with pytest.raises(DepthIntervalConfigError, match="quantile"):
        depth_interval_from_dict(artifact)


def _context():
    return RuntimeCalibrationContext(
        model_hashes={"seg": "a" * 64, "depth": "b" * 64, "detector": "c" * 64},
        processing_size=(320, 240), input_profile={"seg": 256, "depth": 266},
        camera_hash="d" * 64,
    )


def _bundle(tmp_path, mode="real"):
    probabilities = np.array([[0.95, 0.10]], dtype=np.float32)
    labels = np.array([[1, 3]], dtype=np.uint8)
    floor = FloorCalibration(delta=0.10, thresholds=(0.5, 0.9)).fit(
        [probabilities] * 20, [labels] * 20,
    )
    depth = ConformalDepth().fit(np.full(20, 2.0), np.full(20, 1.8))
    path = tmp_path / "runtime_bundle.json"
    save_runtime_bundle(path, context=_context(), floor=floor, depth=depth,
                        source="test live pipeline", calibration_routes=["route_a", "route_b"], mode=mode)
    return path


def test_runtime_bundle_round_trip_and_exact_profile_binding(tmp_path):
    path = _bundle(tmp_path)
    loaded = load_runtime_bundle(path, expected=_context())
    assert loaded.floor_threshold == 0.5
    assert loaded.depth.model.pooled_quantile_ == pytest.approx(0.1)
    assert loaded.provenance()["context"]["depth_statistic"] == "live_scaled_dense_depth_v1"
    changes = [
        {"processing_size": (640, 480)}, {"input_profile": {"seg": 512, "depth": 266}},
        {"camera_hash": "e" * 64},
        {"model_hashes": {**_context().model_hashes, "depth": "f" * 64}},
        {"depth_statistic": "raw_annotation_patch_median"},
    ]
    for change in changes:
        with pytest.raises(RuntimeBundleError):
            load_runtime_bundle(path, expected=replace(_context(), **change))


def test_runtime_bundle_refuses_synthetic_and_tampered_floor_certificate(tmp_path):
    path = _bundle(tmp_path, mode="fake")
    with pytest.raises(RuntimeBundleError, match="synthetic"):
        load_runtime_bundle(path, expected=_context())
    load_runtime_bundle(path, expected=_context(), allow_fake=True)
    payload = json.loads(path.read_text())
    payload["floor"]["risk_bounds"][0] = 0.0
    path.write_text(json.dumps(payload))
    with pytest.raises(RuntimeBundleError, match="risk bound"):
        load_runtime_bundle(path, expected=_context(), allow_fake=True)


def test_runtime_bundle_refuses_gt_depth_restricted_floor_certificate(tmp_path):
    path = _bundle(tmp_path)
    payload = json.loads(path.read_text())
    payload["floor"]["max_depth_m"] = 3.0
    path.write_text(json.dumps(payload))
    with pytest.raises(RuntimeBundleError, match="whole-image"):
        load_runtime_bundle(path, expected=_context())


def test_model_content_fingerprint_changes_when_weights_change(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    file = weights / "model.bin"
    file.write_bytes(b"model one")
    first = fingerprint_model_files({"seg": weights})
    file.write_bytes(b"model two")
    assert fingerprint_model_files({"seg": weights}) != first


class _NoDetector:
    def predict(self, image):
        return []


def test_floor_certificate_intersects_labels_and_never_recertifies_wall():
    class OverconfidentSeg:
        def predict(self, image):
            seg = FakeSegBackend(**SCENE).predict(image)
            probs = np.zeros_like(seg.probs)
            probs[..., 0] = 1.0
            return SegOutput(seg.labels, probs, seg.sky_mask)

    pipe = _pipeline(seg=OverconfidentSeg(), detector=_NoDetector())
    output = pipe.run(IMAGE, floor_threshold=0.9)
    assert output.statuses["conformal"] == "OK"
    assert output.certified_final.any()
    assert not output.certified_final[output.seg.labels != 1].any()


def test_invalid_interval_clears_previously_computed_floor_certificate():
    class BrokenIntervals:
        _fitted = True

        def predict(self, values):
            class Prediction:
                lower = np.zeros(values.shape)
                upper = np.full(values.shape, 10.0)
                quantile = np.full(values.shape, 2.0)
            return Prediction()

    output = _pipeline(detector=_NoDetector()).run(
        IMAGE, floor_threshold=0.9, conformal_depth=BrokenIntervals(),
    )
    assert output.statuses["conformal"].startswith("error:conformal")
    assert not output.certified_final.any()
    assert output.vetoed.all()
    assert output.pessimistic_pointmap_g is None


def test_runtime_intervals_calibrate_scaled_depth_exactly_once():
    model = ConformalDepth().fit(np.full(20, 2.0), np.full(20, 1.8))
    pipe = _pipeline(depth=FakeDepthBackend(**SCENE, k=0.6), detector=_NoDetector())
    pipe.conformal_depth_is_scaled = True
    output = pipe.run(IMAGE, floor_threshold=0.9, conformal_depth=model)
    assert output.statuses["conformal"] == "OK"
    np.testing.assert_allclose(output.pessimistic_pointmap_g[..., 1],
                               0.9 * output.lift.point_map_g[..., 1], rtol=1e-5, atol=1e-5)


def test_detector_veto_precedes_lifting_and_certification():
    det = Det2D("person", np.array([130.0, 165.0, 190.0, 230.0]), 0.9)

    class PersonDetector:
        def predict(self, image):
            return [det]

    output = _pipeline(detector=PersonDetector()).run(IMAGE, floor_threshold=0.9)
    expected = detection_veto_mask([det], (H, W))
    np.testing.assert_array_equal(output.detector_veto, expected)
    assert (output.seg.labels[expected] == 3).all()
    assert not output.certified_final[expected].any()
    assert len(output.lift.points_g["obstacle"]) >= expected.sum()


def test_empty_frames_age_tracks_and_class_changes_never_reuse_identity():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    box = np.array([10.0, 20.0, 40.0, 60.0])
    tracker = ObjectTracker()
    chair = assign_track_ids([Det2D("chair", box, 0.9)], frame, tracker)[0]
    person = assign_track_ids([Det2D("person", box, 0.9)], frame, tracker)[0]
    assert person.track_id != chair.track_id
    for _ in range(Config.TRACK_MAX_AGE + 1):
        assert assign_track_ids([], frame, tracker) == []
    assert not tracker.active_tracks
    new = assign_track_ids([Det2D("person", box, 0.9)], frame, tracker)[0]
    assert new.track_id != person.track_id


def test_tracker_compares_actual_previous_box_size():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    tracker = ObjectTracker()
    first = assign_track_ids([Det2D("chair", np.array([10., 20., 110., 100.]), 0.9)], frame, tracker)[0]
    tiny = assign_track_ids([Det2D("chair", np.array([59., 59., 61., 61.]), 0.9)], frame, tracker)[0]
    assert first.track_id != tiny.track_id


def test_new_tracker_does_not_reset_existing_tracker_identity_counter():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    tracker = ObjectTracker()
    first = assign_track_ids([Det2D("chair", np.array([10., 20., 40., 60.]), 0.9)], frame, tracker)[0]
    ObjectTracker()
    second = assign_track_ids([Det2D("chair", np.array([100., 20., 140., 60.]), 0.9)], frame, tracker)[0]
    assert first.track_id != second.track_id
    assert len(tracker.active_tracks) == 2


def test_terrain_is_not_pedestrian_floor_by_default():
    names = ["road", "grass", "earth", "field", "sand"]
    assert all(value != 1 for value in build_class_map(names).values())


def test_rectifier_identity_and_distorted_border_support():
    K = Intrinsics(80.0, 80.0, 80.0, 60.0, 160, 120)
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[:, 80] = 255
    zero = FrameRectifier(K, [0.0] * 5)
    result, new_K = zero.rectify(image)
    np.testing.assert_array_equal(result, image)
    assert new_K == K and zero.valid_mask.all()
    pytest.importorskip("cv2")
    distorted = FrameRectifier(K, [0.4, 0.1, 0.0, 0.0, 0.0])
    result, new_K = distorted.rectify(image)
    assert result.shape == image.shape and new_K == K
    assert distorted.valid_mask[60, 80]
    assert not distorted.valid_mask[0, 0]
    labels = np.ones((120, 160), dtype=np.uint8)
    depth = np.full((120, 160), 2.5, dtype=np.float32)
    warped_labels = distorted.rectify_labels(labels)
    warped_depth = distorted.rectify_depth(depth)
    assert (warped_labels[~distorted.valid_mask] == 255).all()
    assert np.isnan(warped_depth[~distorted.valid_mask]).all()
    assert (warped_labels[distorted.valid_mask] == 1).all()
    np.testing.assert_allclose(warped_depth[distorted.valid_mask], 2.5)


def test_unsupported_rectified_pixels_never_supply_floor_or_depth():
    support = np.ones((H, W), dtype=bool)
    support[H // 2:] = False
    output = _pipeline(detector=_NoDetector()).run(
        IMAGE, floor_threshold=0.9, image_support_mask=support,
    )
    assert (output.seg.labels[~support] == 4).all()
    assert np.isnan(output.depth.depth_m[~support]).all()
    assert not output.certified_final[~support].any()


def test_pipeline_reset_restores_initial_random_state_for_each_route():
    pipe = _pipeline()
    expected = pipe.rng.random(20)
    pipe.reset()
    np.testing.assert_array_equal(pipe.rng.random(20), expected)
