"""Metric history remains sparse, short-lived, and independent of guidance."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core.config import Intrinsics
from perception.ground_memory import GroundMemory, GroundMemoryConfig, MotionEstimate, MotionFrame, RGBDMotionEstimator

K = Intrinsics(120, 120, 80, 60, 160, 120)
SHAPE = (120, 160)
IMAGE = np.zeros((*SHAPE, 3), np.uint8)


def _identity(*args):
    return MotionEstimate(np.eye(3), np.zeros(3), "OK", 30, 30)


def _memory(config=None, estimate=_identity):
    return GroundMemory(K, config=config, motion_estimator=SimpleNamespace(estimate=estimate))


def _floor(y=90, x=80):
    floor = np.zeros(SHAPE, bool)
    floor[y, x] = True
    return floor


def _depth(value=4):
    return np.full(SHAPE, value, np.float32)


def _assert_partition(result):
    masks = (result.visible_current, result.previously_observed_occluded, result.unknown)
    assert all(mask.shape == SHAPE and mask.dtype == bool for mask in masks)
    assert np.all(sum(mask.astype(np.uint8) for mask in masks) == 1)


def test_initial_observation_seeds_only_measured_certified_floor():
    floor, depth = _floor(), _depth()
    memory = _memory()
    result = memory.update(IMAGE, depth, floor, 0, scale_factor=1)
    _assert_partition(result)
    assert result.motion_status == "initial"
    assert result.counts["stored_points"] == 1
    assert result.visible_current[90, 80]
    assert not result.previously_observed_occluded.any()
    np.testing.assert_allclose(memory._points[0], [0, 1, 4])
    assert result.to_dict()["mode"] == "observation_only"
    assert result.timestamp_s == 0 and result.ttl_s == 1.5
    assert result.unconfirmed_points_c.shape == (0, 3)
    assert result.unconfirmed_observed_at_s.shape == (0,)
    assert result.unconfirmed_points_c.flags.owndata and not result.unconfirmed_points_c.flags.writeable


def test_nearer_depth_marks_occluded_without_claiming_current_free_space():
    memory = _memory()
    memory.update(IMAGE, _depth(), _floor(), 0)
    depth = _depth()
    depth[90, 80] = 2
    result = memory.update(IMAGE, depth, np.zeros(SHAPE, bool), .5)
    _assert_partition(result)
    assert result.previously_observed_occluded[90, 80]
    assert not result.visible_current.any()
    assert memory._observed_at.tolist() == [0]
    np.testing.assert_allclose(result.unconfirmed_points_c, [[0, 1, 4]])
    np.testing.assert_array_equal(result.unconfirmed_observed_at_s, [0.])
    assert not np.shares_memory(result.unconfirmed_points_c, memory._points)


def test_warp_does_not_refresh_original_ttl():
    memory = _memory(GroundMemoryConfig(ttl_s=1.5))
    memory.update(IMAGE, _depth(), _floor(), 0)
    for timestamp in (.5, 1, 1.4):
        result = memory.update(IMAGE, _depth(2), np.zeros(SHAPE, bool), timestamp)
        assert result.previously_observed_occluded[90, 80]
        assert memory._observed_at.tolist() == [0]
    result = memory.update(IMAGE, _depth(2), np.zeros(SHAPE, bool), 1.6)
    assert not result.previously_observed_occluded.any()
    assert not len(memory._points)
    assert result.unknown.all()


def test_history_expires_at_exact_ttl_deadline():
    memory = _memory(GroundMemoryConfig(ttl_s=1.5))
    memory.update(IMAGE, _depth(), _floor(), 0)
    memory.update(IMAGE, _depth(2), np.zeros(SHAPE, bool), .75)
    result = memory.update(IMAGE, _depth(2), np.zeros(SHAPE, bool), 1.5)
    assert not result.previously_observed_occluded.any()
    assert result.counts["stored_points"] == 0


def test_camera_motion_projects_metric_history_using_correct_transform_direction():
    def translated(*args):
        return MotionEstimate(np.eye(3), np.array([.1, 0, 0]), "OK", 30, 30)
    memory = _memory(estimate=translated)
    memory.update(IMAGE, _depth(), _floor(), 0)
    result = memory.update(IMAGE, _depth(2), np.zeros(SHAPE, bool), .1)
    assert result.previously_observed_occluded[90, 83]
    assert not result.previously_observed_occluded[90, 80]
    np.testing.assert_allclose(memory._points[0], [.1, 1, 4])


@pytest.mark.parametrize("value", [4, 6])
def test_unoccluded_nonfloor_or_depth_disagreement_never_retains_free_evidence(value):
    memory = _memory()
    memory.update(IMAGE, _depth(), _floor(), 0)
    result = memory.update(IMAGE, _depth(value), np.zeros(SHAPE, bool), .1)
    assert not result.previously_observed_occluded.any()
    assert not result.visible_current.any()
    assert result.unknown.all()
    if value == 4:
        # Depth consistency without current floor certification is restriction
        # evidence only, retained until the original observation expires.
        assert len(memory._points) == 1
        np.testing.assert_allclose(result.unconfirmed_points_c, [[0, 1, 4]])
        np.testing.assert_array_equal(result.unconfirmed_observed_at_s, [0.])
    else:
        assert not len(memory._points)
        assert not len(result.unconfirmed_points_c)


def test_depth_consistent_uncertified_history_does_not_refresh_ttl():
    memory = _memory()
    memory.update(IMAGE, _depth(), _floor(), 0)
    for timestamp in (.1, .6, 1.2):
        result = memory.update(IMAGE, _depth(), np.zeros(SHAPE, bool), timestamp)
        assert result.previously_observed_visible[90, 80]
        assert not result.visible_current.any()
        np.testing.assert_array_equal(result.unconfirmed_observed_at_s, [0.])
        assert memory._observed_at.tolist() == [0.]
    expired = memory.update(IMAGE, _depth(), np.zeros(SHAPE, bool), 1.5)
    assert not len(expired.unconfirmed_points_c) and not len(memory._points)


def test_recertification_removes_only_the_matching_history_sample():
    memory = _memory()
    floor = _floor()
    floor[90, 83] = True
    memory.update(IMAGE, _depth(), floor, 0)
    result = memory.update(IMAGE, _depth(), _floor(), .1)
    np.testing.assert_allclose(result.unconfirmed_points_c, [[.1, 1, 4]])
    np.testing.assert_array_equal(result.unconfirmed_observed_at_s, [0.])
    assert result.visible_current[90, 80]
    assert result.previously_observed_visible[90, 83]


@pytest.mark.parametrize("contradiction", ["sky_mask", "image_support_mask"])
def test_sky_or_unsupported_pixels_remove_restriction_samples(contradiction):
    memory = _memory()
    memory.update(IMAGE, _depth(), _floor(), 0)
    mask = np.zeros(SHAPE, bool) if contradiction == "sky_mask" else np.ones(SHAPE, bool)
    mask[90, 80] = contradiction == "sky_mask"
    result = memory.update(IMAGE, _depth(2), np.zeros(SHAPE, bool), .1, **{contradiction: mask})
    assert not len(memory._points) and not len(result.unconfirmed_points_c)


def test_invalid_current_depth_has_no_exported_restriction_until_reobserved():
    memory = _memory()
    memory.update(IMAGE, _depth(), _floor(), 0)
    depth = _depth()
    depth[90, 80] = np.nan
    unknown = memory.update(IMAGE, depth, np.zeros(SHAPE, bool), .1)
    assert len(memory._points) == 1
    assert not len(unknown.unconfirmed_points_c)
    observed = memory.update(IMAGE, _depth(2), np.zeros(SHAPE, bool), .2)
    assert len(observed.unconfirmed_points_c) == 1
    np.testing.assert_array_equal(observed.unconfirmed_observed_at_s, [0.])


def test_restriction_snapshot_is_readonly_owned_and_survives_later_updates():
    memory = _memory()
    memory.update(IMAGE, _depth(), _floor(), 0)
    result = memory.update(IMAGE, _depth(2), np.zeros(SHAPE, bool), .1)
    for array in (result.unconfirmed_points_c, result.unconfirmed_observed_at_s):
        assert array.flags.owndata and not array.flags.writeable
        with pytest.raises(ValueError):
            array.flat[0] = 100
    memory.update(IMAGE, _depth(), _floor(), .2)
    np.testing.assert_allclose(result.unconfirmed_points_c, [[0, 1, 4]])
    np.testing.assert_array_equal(result.unconfirmed_observed_at_s, [0.])


def test_fresh_floor_observation_can_refresh_age():
    memory = _memory()
    memory.update(IMAGE, _depth(), _floor(), 0)
    memory.update(IMAGE, _depth(), _floor(), .5)
    assert memory._observed_at.tolist() == [.5]


@pytest.mark.parametrize("timestamp,scale,reason", [(1.1, 1, "timestamp_gap"), (0, 1, "timestamp_gap"),
    (-.1, 1, "timestamp_gap"), (.1, 1.2, "scale_changed")])
def test_time_and_scale_changes_reset_history(timestamp, scale, reason):
    memory = _memory()
    memory.update(IMAGE, _depth(), _floor(), 0, scale_factor=1)
    result = memory.update(IMAGE, _depth(2), np.zeros(SHAPE, bool), timestamp, scale_factor=scale)
    assert result.status == "RESET" and result.motion_status == reason
    assert not result.previously_observed_occluded.any() and not len(memory._points)


@pytest.mark.parametrize("kwargs", [{"geometry_valid": False}, {"scale_factor": float("nan")}, {"scale_factor": 0}])
def test_invalid_geometry_discards_history_and_current_floor(kwargs):
    memory = _memory()
    memory.update(IMAGE, _depth(), _floor(), 0)
    result = memory.update(IMAGE, _depth(), _floor(), .1, **kwargs)
    assert result.motion_status == "invalid_geometry"
    assert result.unknown.all() and not len(memory._points)


def test_scene_cut_resets_even_if_an_injected_estimator_claims_identity():
    memory = _memory()
    memory.update(IMAGE, _depth(), _floor(), 0)
    result = memory.update(np.full_like(IMAGE, 255), _depth(2), np.zeros(SHAPE, bool), .1)
    assert result.motion_status == "scene_cut"
    assert not result.previously_observed_occluded.any()


@pytest.mark.parametrize("motion,reason", [
    (MotionEstimate(status="low_texture"), "low_texture"),
    (MotionEstimate(np.eye(3), np.array([1, 0, 0]), "OK", 30, 30), "excessive_translation"),
    (MotionEstimate(np.eye(3) * 2, np.zeros(3), "OK", 30, 30), "invalid_rotation"),
    (MotionEstimate(np.eye(3), np.zeros(3), "OK", 15, 30), "low_inlier_ratio"),
    (MotionEstimate(np.eye(3), np.array([np.nan, 0, 0]), "OK", 30, 30), "invalid_pose"),
    (None, "invalid_motion_result"),
])
def test_invalid_motion_resets_instead_of_falling_back_to_identity(motion, reason):
    memory = _memory(estimate=lambda *args: motion)
    memory.update(IMAGE, _depth(), _floor(), 0)
    result = memory.update(IMAGE, _depth(2), np.zeros(SHAPE, bool), .1)
    assert result.motion_status == reason
    assert not result.previously_observed_occluded.any() and not len(memory._points)


def test_detector_sky_support_and_depth_masks_exclude_seed_and_motion_features():
    seen = []
    def estimate(previous, current, *args):
        seen.append((previous, current))
        return _identity()
    memory = _memory(estimate=estimate)
    floor = np.ones(SHAPE, bool)
    sky, detector, support, valid = np.zeros(SHAPE, bool), np.zeros(SHAPE, bool), np.ones(SHAPE, bool), np.ones(SHAPE, bool)
    sky[:, :20], detector[:, 20:40], support[:, 40:60], valid[:, 60:80] = True, True, False, False
    kwargs = dict(sky_mask=sky, detector_veto=detector, image_support_mask=support, depth_valid_mask=valid)
    first = memory.update(IMAGE, _depth(), floor, 0, **kwargs)
    memory.update(IMAGE, _depth(), floor, .1, **kwargs)
    assert not first.visible_current[:, :80].any()
    assert first.visible_current[:, 80:].all()
    for frame in seen[0]:
        assert not frame.static_mask[:, :80].any()
        assert frame.static_mask[:, 80:].all()


def test_owned_inputs_snapshots_and_results_do_not_alias():
    image, depth, floor, static = IMAGE.copy(), _depth(), _floor(), np.ones(SHAPE, bool)
    expected = [value.copy() for value in (image, depth, floor, static)]
    for value in (image, depth, floor, static):
        value.setflags(write=False)
    memory = _memory()
    result = memory.update(image, depth, floor, 0, static_mask=static)
    for value, original in zip((image, depth, floor, static), expected):
        np.testing.assert_array_equal(value, original)
    result.visible_current[:] = False
    assert floor[90, 80]
    for value in (image, depth, floor, static):
        value.setflags(write=True)
        value[:] = 0
    assert memory._previous.depth_m[90, 80] == 4
    assert memory._previous.static_mask.all()


def test_point_budget_remains_bounded_across_repeated_occlusion_and_new_observations():
    memory = _memory(GroundMemoryConfig(max_points=50))
    floor = np.ones(SHAPE, bool)
    memory.update(IMAGE, _depth(), floor, 0)
    for frame in range(1, 10):
        floor = np.zeros(SHAPE, bool)
        floor[80:, 80:] = True
        result = memory.update(IMAGE, _depth(2), floor, frame * .1)
        assert len(memory._points) <= 50
        assert result.counts["stored_points"] <= 50
        assert len(result.unconfirmed_points_c) <= 50
        assert np.all(result.unconfirmed_observed_at_s < frame * .1)
        _assert_partition(result)


def _textured_frames(shift=0, current_depth=4):
    rng = np.random.default_rng(41)
    gray = cv2.GaussianBlur(rng.integers(0, 256, SHAPE, np.uint8), (3, 3), 0)
    moved = cv2.warpAffine(gray, np.array([[1., 0, shift], [0, 1., 0]]), (160, 120))
    static = np.ones(SHAPE, bool)
    static[:, :max(2, abs(shift) + 2)] = False
    static[:, -2:] = False
    return MotionFrame(gray, _depth(), static.copy()), MotionFrame(moved, _depth(current_depth), static.copy())


def test_actual_opencv_flow_and_pnp_recover_planar_translation():
    previous, current = _textured_frames(shift=3)
    estimate = RGBDMotionEstimator().estimate(previous, current, K, .1)
    assert estimate.status == "OK", estimate
    np.testing.assert_allclose(estimate.translation, [.1, 0, 0], atol=.025)
    np.testing.assert_allclose(estimate.rotation, np.eye(3), atol=.01)
    assert estimate.diagnostics["depth_consistency"] >= .75


def test_actual_opencv_rejects_inconsistent_current_depth():
    previous, current = _textured_frames(current_depth=8)
    estimate = RGBDMotionEstimator().estimate(previous, current, K, .1)
    assert estimate.status == "depth_inconsistent"


def test_actual_opencv_low_texture_returns_failure_not_identity():
    frame = MotionFrame(np.zeros(SHAPE, np.uint8), _depth(), np.ones(SHAPE, bool))
    estimate = RGBDMotionEstimator().estimate(frame, frame, K, .1)
    assert estimate.status == "low_texture"
    assert estimate.rotation is None


@pytest.mark.parametrize("kwargs", [{"max_points": 5001}, {"max_features": 301}, {"ttl_s": 2.1}, {"ttl_s": float("nan")}, {"min_inliers": 3}])
def test_configuration_bounds_are_enforced(kwargs):
    with pytest.raises(ValueError):
        GroundMemoryConfig(**kwargs)
