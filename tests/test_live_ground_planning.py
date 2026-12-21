"""Conservative ground history reaches planning without creating free evidence."""
from dataclasses import replace
from types import SimpleNamespace
import time

import numpy as np
import pytest

from geometry.frames import ground_to_camera
from live.runner import LiveConfig, LiveRunner
from live.safety import stop_guidance
from live.source import SourceInfo
from mapping.bev import BevGrid
from mapping.grid import CELL_FREE, CELL_UNKNOWN, world_to_cell
from perception.fakes import FakeDepthBackend, FakeDetector, FakeSegBackend
from perception.ground_memory import GroundMemoryResult


@pytest.fixture
def make_runner(monkeypatch):
    runners = []
    monkeypatch.setattr(LiveRunner, "_open_source", lambda _: SourceInfo("synthetic", False, 160, 120, 30, 3))

    def backends(self):
        scene = dict(K=self.K, H=120, W=160, h=1.4, pitch_deg=15)
        return FakeSegBackend(**scene), FakeDepthBackend(**scene), FakeDetector(**scene)

    monkeypatch.setattr(LiveRunner, "_build_backends", backends)

    def make(planning=True):
        runner = LiveRunner(LiveConfig(source="unused", hfov_deg=75, demo=True,
            proc_width=160, speech=False, voice=False, enable_db=False, realtime=False,
            ground_memory=planning, ground_memory_planning=planning,
            movement_confirmations=1, max_frame_age_s=5))
        runner._started_s = time.monotonic()
        runners.append(runner)
        return runner

    yield make
    for runner in runners:
        runner._close()


def _history(point, timestamp=1 / 30):
    empty = np.zeros((120, 160), bool)
    return GroundMemoryResult(empty.copy(), empty.copy(), ~empty, empty.copy(), "OK", "OK", {},
        unconfirmed_points_c=np.asarray(point, dtype=np.float64).reshape(-1, 3),
        unconfirmed_observed_at_s=np.zeros(1), timestamp_s=timestamp, ttl_s=1.5)


def test_planning_veto_changes_costmap_and_decision_without_replacing_current_evidence(make_runner, monkeypatch):
    constrained, baseline = make_runner(), make_runner(False)
    image = np.zeros((120, 160, 3), np.uint8)
    output = constrained.pipeline.run(image)
    point = ground_to_camera(np.array([[0.05, 2.05, 0]]), output.lift.plane_fit.n, constrained.mount.h_known)
    history = _history(point)
    monkeypatch.setattr(constrained, "_observe_ground", lambda *_: history)
    cfg = constrained.map_cfg
    column, row = world_to_cell(.05, 2.05, cfg)

    def fresh_bev(**kwargs):
        grid = np.full(cfg.shape, CELL_FREE, np.uint8)
        return BevGrid(grid, np.full(cfg.shape, cfg.min_points_per_cell, np.int32),
            np.zeros(cfg.shape, np.int32), np.zeros(cfg.shape, np.int32), cfg,
            np.zeros(kwargs["labels"].shape, bool))

    monkeypatch.setattr("live.runner.build_bev", fresh_bev)

    def guidance(**kwargs):
        result = stop_guidance("remembered ground needs fresh observation")
        if kwargs["costmap"].is_passable(row, column):
            result.decision = "GUIDE"
        return result

    monkeypatch.setattr("live.runner.compute_guidance", guidance)
    for runner in (baseline, constrained):
        runner._process_and_publish(1, time.monotonic(), image.copy())
    assert baseline._result.guidance.decision == "GUIDE"
    assert constrained._result.guidance.decision.startswith("STOP")
    assert constrained._result.bev_grid[row, column] != CELL_FREE
    assert constrained._ground_planning_counts["vetoed_cells"] == 1
    np.testing.assert_array_equal(constrained._result.labels, baseline._result.labels)
    summary = constrained.summary()["ground_memory"]
    assert summary["mode"] == "conservative_planning_veto"
    assert summary["planning_counts"]["constrained_frames"] == 1


def test_malformed_requested_constraint_cannot_silently_release_route(make_runner, monkeypatch):
    runner = make_runner()
    monkeypatch.setattr(runner, "_observe_ground", lambda *_: _history([[np.nan, 0, 1]]))
    permitted = stop_guidance("scripted candidate")
    permitted.decision = "GUIDE"
    monkeypatch.setattr("live.runner.compute_guidance", lambda **_: permitted)
    runner._process_and_publish(1, time.monotonic(), np.zeros((120, 160, 3), np.uint8))
    assert runner._result.guidance.decision == "STOP_UNCLEAR"
    assert np.all(runner._result.bev_grid == CELL_UNKNOWN)
    assert runner._ground_planning_counts["rejected_frames"] == 1
    assert runner._watchdog._deadline is None


def test_stale_host_frame_cannot_use_otherwise_recent_source_history(make_runner):
    runner = make_runner()
    image = np.zeros((120, 160, 3), np.uint8)
    output = runner.pipeline.run(image)
    grid = np.full(runner.map_cfg.shape, CELL_FREE, np.uint8)
    constrained, status = runner._constrain_ground_bev(grid, _history([[0, 1, 3]]), output,
                                                     1, time.monotonic() - 6)
    assert status == "skipped:ground_memory:frame expired"
    assert np.all(constrained == CELL_UNKNOWN)
    assert np.all(grid == CELL_FREE)
    assert runner._ground_planning_counts["expired_frames"] == 1
    assert not runner._errors


def test_planning_requires_observer_and_boolean_setting():
    with pytest.raises(ValueError, match="requires ground_memory"):
        replace(LiveConfig(hfov_deg=75), ground_memory_planning=True).validate()
    with pytest.raises(ValueError, match="must be boolean"):
        replace(LiveConfig(hfov_deg=75), ground_memory_planning=1).validate()


def test_cli_enables_observer_with_explicit_planning_flag(monkeypatch):
    from scripts import live_demo
    configs = []
    monkeypatch.setattr(live_demo, "LiveRunner", lambda config: configs.append(config) or SimpleNamespace(run=lambda: {}))
    assert live_demo.main(["--demo", "--hfov", "75", "--ground-memory-planning"]) == 0
    assert configs[0].ground_memory and configs[0].ground_memory_planning
