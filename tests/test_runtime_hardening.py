"""Adverse runtime cases from the project review, without models or hardware."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from calibration.abstain import AbstainDecision, AbstainFeatures
from live.goals import GoalSpec, GoalTracker
from live.anchors import ObjectAnchor
from live.runner import LiveConfig, LiveRunner
from live.safety import GuidanceWatchdog
from live.telemetry import OptionalOutputWorker
from mapping.grid import MapConfig, CELL_FREE, CELL_UNKNOWN, world_to_cell
from planning.costmap import build_costmap
from planning.astar import astar_plan
from planning.guidance import compute_guidance


def test_start_never_jumps_over_unknown_space():
    cfg = MapConfig()
    grid = np.full(cfg.shape, CELL_FREE, dtype=np.uint8)
    grid[:20] = CELL_UNKNOWN
    runner = LiveRunner.__new__(LiveRunner)
    runner.map_cfg = cfg
    start = runner._start_cell(build_costmap(grid, cfg))
    assert start == world_to_cell(0, 0, cfg)
    assert not build_costmap(grid, cfg).is_passable(start[1], start[0])


def test_missing_cloud_cannot_override_failed_geometry():
    cfg = MapConfig()
    cm = build_costmap(np.full(cfg.shape, CELL_FREE), cfg)
    path = astar_plan(cm, world_to_cell(0, 0, cfg), world_to_cell(0, 2, cfg))
    g = compute_guidance(cm, path_result=path, plane_status="BAD", scale_status="BAD")
    assert g.decision == "STOP_UNCLEAR"


def test_zero_length_path_is_not_a_movement_instruction():
    cfg = MapConfig()
    cm = build_costmap(np.full(cfg.shape, CELL_FREE), cfg)
    start = world_to_cell(0, 0, cfg)
    certificate = AbstainDecision(False, [], AbstainFeatures(1, None, 1, "OK", "OK", 0))
    assert compute_guidance(cm, path_result=astar_plan(cm, start, start), abstain_decision=certificate).decision == "STOP_BLOCKED"


def test_veto_fraction_is_actually_evaluated():
    cfg = MapConfig()
    cm = build_costmap(np.full(cfg.shape, CELL_FREE), cfg)
    pts = np.tile([0, 1, 0], (10, 1))
    g = compute_guidance(cm, points_g=pts, certified_floor_mask=np.ones(10, bool),
                         floor_label_mask=np.ones(10, bool), veto_mask=np.ones(10, bool))
    assert g.decision == "STOP_UNCLEAR"
    assert g.abstain_features["veto_fraction"] == 1


def test_watchdog_expires_without_any_inference_progress():
    stops = []
    watchdog = GuidanceWatchdog(lambda: stops.append("STOP"), 1)
    assert watchdog.renew(10, now=10.2)
    assert not watchdog.check(10.9)
    assert watchdog.check(11)
    assert not watchdog.check(12)
    assert stops == ["STOP"]
    assert not watchdog.renew(10, now=12)


def test_optional_output_failure_does_not_kill_worker():
    errors, completed = [], threading.Event()
    worker = OptionalOutputWorker(errors.append, capacity=2)
    def fail():
        raise OSError("disk full")
    assert worker.submit(fail)
    assert worker.submit(completed.set)
    assert completed.wait(2)
    worker.close()
    assert any("disk full" in s for s in errors)


def test_slow_outputs_are_bounded_and_submission_is_nonblocking():
    active, release = threading.Event(), threading.Event()
    worker = OptionalOutputWorker(lambda e: None, capacity=1)
    def slow():
        active.set()
        release.wait(2)
    assert worker.submit(slow)
    assert active.wait(1)
    assert worker.submit(lambda: None)
    assert not worker.submit(lambda: None)
    assert worker.dropped == 1
    release.set()
    worker.close()


@pytest.mark.parametrize("reachable,valid", [(False, True), (True, False), (False, False)])
def test_arrival_requires_valid_accessible_approach(reachable, valid):
    tracker = GoalTracker(GoalSpec("sit", ("chair",), "sit"), stable_frames=2)
    obs = ObjectAnchor(1, "chair", .9, (0, 0, 10, 10), 1, (0, 1, 0), "OK")
    for _ in range(4):
        assert tracker.update(obs, reachable=reachable, geometry_valid=valid) is None
    assert tracker.active
    assert tracker.update(obs, reachable=True, geometry_valid=True) is None
    assert tracker.update(obs, reachable=True, geometry_valid=True) is not None


@pytest.fixture
def fake_runner(monkeypatch):
    from core.config import Intrinsics
    from perception.fakes import FakeSegBackend, FakeDepthBackend, FakeDetector
    from live.source import SourceInfo
    info = SourceInfo("offline-fixture", False, 160, 120, 30, 2)
    monkeypatch.setattr(LiveRunner, "_open_source", lambda self: info)
    def backends(self):
        kw = dict(K=self.K, H=120, W=160, h=1.4, pitch_deg=15)
        return FakeSegBackend(**kw), FakeDepthBackend(**kw), FakeDetector(**kw)
    monkeypatch.setattr(LiveRunner, "_build_backends", backends)
    r = LiveRunner(LiveConfig(source="not-opened", hfov_deg=75, demo=True,
                              speech=False, voice=False, enable_db=False, max_frame_age_s=5))
    yield r
    r._close()


def test_real_runner_pipeline_rejects_expired_capture(fake_runner):
    r = fake_runner
    r._process_and_publish(1, time.monotonic() - 10, np.zeros((120, 160, 3), np.uint8))
    assert r._result.guidance.decision == "STOP_UNCLEAR"
    assert "expired" in r._result.guidance.reasons[0]


def test_missing_segmentation_publishes_stop_instead_of_none(fake_runner):
    fake_runner.pipeline.seg = None
    fake_runner._process_and_publish(1, time.monotonic(), np.zeros((120, 160, 3), np.uint8))
    assert fake_runner._result.guidance is not None
    assert fake_runner._result.guidance.decision == "STOP_UNCLEAR"


def test_disconnect_racing_publication_cannot_reauthorize_movement(fake_runner, monkeypatch):
    from live.safety import stop_guidance
    allowed = stop_guidance("fixture")
    allowed.decision = "GUIDE"
    monkeypatch.setattr("live.runner.compute_guidance", lambda **kw: allowed)
    def disconnect(*args):
        fake_runner._capture_failed = True
        fake_runner._issue_stop("camera disconnected")
        return ""
    fake_runner._goal_line = disconnect
    fake_runner._process_and_publish(1, time.monotonic(), np.zeros((120, 160, 3), np.uint8))
    assert fake_runner._result.guidance.decision == "STOP_UNCLEAR"
    assert fake_runner._watchdog._deadline is None


def test_startup_export_failure_still_closes_everything(fake_runner, monkeypatch):
    from dataclasses import replace
    fake_runner.config = replace(fake_runner.config, out_video="reports/smoke/never-written.mp4")
    fake_runner._threads.append(threading.Thread(target=lambda: None))  # never started
    monkeypatch.setattr("live.runner.cv2.VideoWriter", lambda *a: SimpleNamespace(isOpened=lambda: False))
    with pytest.raises(RuntimeError, match="output video"):
        fake_runner.run()
    assert fake_runner._closed
    assert fake_runner._stop.is_set()
    assert fake_runner._watchdog._closed.is_set()


def test_runtime_calibration_uses_only_declared_training_routes():
    from scripts.calibrate_runtime import fit_and_validate
    samples = []
    for route in ("cal1", "cal2", "test"):
        for _ in range(30):
            samples.append(dict(route=route, probs=np.array([[.99, .01]]),
                                mask=np.array([[1, 2]], np.uint8), pred=2., gt=2.))
    floor, depth, report = fit_and_validate(samples, ["cal1", "cal2"], ["test"])
    assert depth.n_valid_ == 60
    assert floor.n_images == 60
    assert report["test_frames"] == 30
    assert report["depth_pixel_coverage"] == 1
    with pytest.raises(ValueError, match="disjoint"):
        fit_and_validate(samples, ["cal1", "cal2"], ["cal2"])
