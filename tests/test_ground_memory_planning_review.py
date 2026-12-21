"""Independent checks for restrictive ground-memory use in the actual planner.

These tests exercise route availability and clock/coordinate contracts rather
than treating a rendered history mask as evidence of walkable space.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from core.config import Intrinsics
from mapping.ground_memory import apply_ground_memory_veto
from mapping.grid import (
    CELL_FREE, CELL_OCCUPIED, CELL_UNCERTAIN, CELL_UNKNOWN, MapConfig,
    world_to_cell,
)
from perception.ground_memory import GroundMemory, GroundMemoryResult, MotionEstimate
from planning.astar import astar_plan
from planning.costmap import build_costmap


CFG = MapConfig(res=.1, x_min=-1.5, x_max=1.5, y_min=-.5, y_max=3.5)
NORMAL = np.array([0., 1., 0.])


def _history(points=((0., 1.4, 2.),), observed=(0.,), timestamp=.1, **overrides):
    empty = np.zeros((2, 2), bool)
    fields = dict(
        visible_current=empty.copy(), previously_observed_occluded=empty.copy(),
        unknown=~empty, previously_observed_visible=empty.copy(),
        status="OK", motion_status="OK", counts={},
        unconfirmed_points_c=np.asarray(points, dtype=np.float64).reshape(-1, 3),
        unconfirmed_observed_at_s=np.asarray(observed, dtype=np.float64),
        timestamp_s=timestamp, ttl_s=1.5,
    )
    fields.update(overrides)
    return GroundMemoryResult(**fields)


def _apply(grid, history, **overrides):
    options = dict(plane_normal_c=NORMAL, mount_height_m=1.4,
                   cfg=CFG, timestamp_s=history.timestamp_s)
    options.update(overrides)
    return apply_ground_memory_veto(grid, history, **options)


def _corridor():
    grid = np.full(CFG.shape, CELL_UNKNOWN, np.uint8)
    grid[:, 10:21] = CELL_FREE
    return grid


def _path(grid):
    return astar_plan(build_costmap(grid, CFG), world_to_cell(0., 0., CFG),
                      world_to_cell(0., 3., CFG))


def test_remembered_unconfirmed_ground_closes_an_actual_traversable_corridor():
    grid = _corridor()
    assert _path(grid).status == "OK"
    result = _apply(grid, _history())
    assert result.vetoed_cells == 1
    assert _path(result.grid).status == "NO_PATH"
    # Optional history never mutates the caller's current observation map.
    assert _path(grid).status == "OK"


def test_real_memory_uses_warped_floor_xyz_and_recertification_reopens_route():
    k = Intrinsics(100., 100., 80., 40., 160, 120)
    image = np.zeros((120, 160, 3), np.uint8)
    depth = np.full((120, 160), 2., np.float32)
    floor = np.zeros((120, 160), bool)
    floor[110, 80] = True
    moved = [False]

    def estimate(*_args):
        translation = np.zeros(3) if moved[0] else np.array([.2, 0., 0.])
        moved[0] = True
        return MotionEstimate(np.eye(3), translation, "OK", 30, 30)

    memory = GroundMemory(k, motion_estimator=SimpleNamespace(estimate=estimate))
    memory.update(image, depth, floor, 0.)
    obscured = depth.copy()
    obscured[110, 90] = 1.
    hidden = memory.update(image, obscured, np.zeros_like(floor), .1)
    assert hidden.previously_observed_occluded[110, 90]
    assert not hidden.unconfirmed_points_c.flags.writeable
    assert not hidden.unconfirmed_observed_at_s.flags.writeable
    result = _apply(_corridor(), hidden)
    remembered_col, remembered_row = world_to_cell(.2, 2., CFG)
    occluder_col, occluder_row = world_to_cell(.1, 1., CFG)
    assert result.veto_mask[remembered_row, remembered_col]
    assert not result.veto_mask[occluder_row, occluder_col]
    assert _path(result.grid).status == "NO_PATH"

    observed_again = np.zeros_like(floor)
    observed_again[110, 90] = True
    fresh = memory.update(image, depth, observed_again, .2)
    assert not len(fresh.unconfirmed_points_c)
    assert _path(_apply(_corridor(), fresh).grid).status == "OK"


def test_cell_states_are_monotone_under_arbitrary_remembered_points():
    rng = np.random.default_rng(501)
    for _ in range(12):
        grid = rng.integers(0, 4, CFG.shape, dtype=np.uint8)
        before = grid.copy()
        points = np.column_stack((rng.uniform(-2, 2, 200),
                                  np.full(200, 1.4), rng.uniform(.2, 5, 200)))
        history = _history(points, np.zeros(200))
        result = _apply(grid, history)
        changed = result.grid != before
        assert np.all(before[changed] == CELL_FREE)
        assert np.all(result.grid[changed] == CELL_UNCERTAIN)
        assert not np.any((before != CELL_FREE) & (result.grid == CELL_FREE))
        for state in (CELL_OCCUPIED, CELL_UNCERTAIN, CELL_UNKNOWN):
            assert np.all(result.grid[before == state] == state)
        np.testing.assert_array_equal(grid, before)


def test_duplicate_history_points_cannot_multiply_cell_vetoes():
    result = _apply(_corridor(), _history(np.tile([0., 1.4, 2.], (100, 1)), np.zeros(100)))
    assert result.vetoed_cells == 1
    assert result.veto_mask.sum() == 1


def test_tilted_current_plane_uses_horizontal_distance_instead_of_camera_depth():
    pitch = np.deg2rad(15.)
    normal = np.array([0., np.cos(pitch), np.sin(pitch)])
    # Inverse ground transform for ground point (X=0, Y=2, Z=0).
    camera_point = [0., 1.4 * np.cos(pitch) - 2. * np.sin(pitch),
                    1.4 * np.sin(pitch) + 2. * np.cos(pitch)]
    result = _apply(_corridor(), _history([camera_point]), plane_normal_c=normal)
    col, row = world_to_cell(0., 2., CFG)
    _, wrong_row = world_to_cell(0., camera_point[2], CFG)
    assert result.veto_mask[row, col]
    assert not result.veto_mask[wrong_row, col]


def test_expiry_at_exact_original_observation_deadline_reopens_corridor():
    history = _history(timestamp=1.5)
    result = _apply(_corridor(), history)
    assert not result.veto_mask.any()
    assert _path(result.grid).status == "OK"
    assert _apply(_corridor(), replace(history, timestamp_s=1.499)).vetoed_cells == 1


@pytest.mark.parametrize("overrides", [
    {"timestamp_s": .2}, {"timestamp_s": True},
    {"timestamp_s": float("nan")},
    {"plane_normal_c": np.array([0., 2., 0.])},
    {"plane_normal_c": np.array([0., -1., 0.])},
    {"plane_normal_c": np.array([0., np.nan, 0.])},
    {"mount_height_m": 0.}, {"mount_height_m": float("inf")},
])
def test_invalid_current_frame_or_geometry_is_rejected(overrides):
    with pytest.raises(ValueError):
        _apply(_corridor(), _history(), **overrides)


@pytest.mark.parametrize("overrides", [
    {"unconfirmed_observed_at_s": np.array([.1])},
    {"unconfirmed_observed_at_s": np.array([.2])},
    {"unconfirmed_observed_at_s": np.array([np.nan])},
    {"unconfirmed_observed_at_s": np.array([])},
    {"unconfirmed_points_c": np.array([[0., np.nan, 2.]])},
    {"unconfirmed_points_c": np.array([[0., 1.4, 0.]])},
    {"unconfirmed_points_c": np.zeros((1, 2))},
    {"ttl_s": 2.1}, {"ttl_s": 0.},
    {"status": "RESET"}, {"motion_status": "low_texture"},
])
def test_malformed_or_untrusted_remembered_evidence_is_rejected(overrides):
    with pytest.raises(ValueError):
        _apply(_corridor(), _history(**overrides))


@pytest.mark.parametrize("state", [CELL_UNKNOWN, CELL_OCCUPIED, CELL_UNCERTAIN])
def test_history_never_changes_nonfree_cell_even_at_its_own_location(state):
    grid = np.full(CFG.shape, state, np.uint8)
    result = _apply(grid, _history())
    np.testing.assert_array_equal(result.grid, grid)
    assert result.vetoed_cells == 0


def test_empty_reset_is_a_noop_but_still_checks_current_frame_contract():
    history = _history(points=(), observed=(), status="RESET", motion_status="scene_cut")
    result = _apply(_corridor(), history)
    assert _path(result.grid).status == "OK"
    with pytest.raises(ValueError):
        _apply(_corridor(), history, timestamp_s=.2)
