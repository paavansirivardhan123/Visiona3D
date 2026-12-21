"""The optional ground-history observer cannot change navigation evidence."""
from dataclasses import replace
from types import SimpleNamespace
import time

import numpy as np
import pytest

from live.runner import LiveConfig, LiveRunner
from live.source import SourceInfo
from perception.fakes import FakeDepthBackend, FakeDetector, FakeSegBackend
from perception.ground_memory import GroundMemoryResult, MotionEstimate


@pytest.fixture
def make_runner(monkeypatch):
    runners = []
    monkeypatch.setattr(LiveRunner, "_open_source", lambda self: SourceInfo("synthetic", False, 160, 120, 30, 10))

    def backends(self):
        scene = dict(K=self.K, H=120, W=160, h=1.4, pitch_deg=15)
        return FakeSegBackend(**scene), FakeDepthBackend(**scene), FakeDetector(**scene)

    monkeypatch.setattr(LiveRunner, "_build_backends", backends)

    def make(enabled=False):
        runner = LiveRunner(LiveConfig(source="unused", hfov_deg=75, demo=True,
                            proc_width=160, speech=False, voice=False, enable_db=False,
                            max_frame_age_s=5, ground_memory=enabled))
        runner._started_s = time.monotonic()
        runners.append(runner)
        return runner

    yield make
    for runner in runners:
        runner._close()


def _history():
    empty = np.zeros((120, 160), bool)
    return GroundMemoryResult(empty.copy(), ~empty, empty.copy(), empty.copy(), "TEST", "injected", {})


def test_ground_memory_is_disabled_by_default(make_runner):
    runner = make_runner()
    runner._process_and_publish(1, time.monotonic(), np.zeros((120, 160, 3), np.uint8))
    assert runner._ground_memory is None
    assert runner._result.ground_history is None
    assert runner.summary()["ground_memory"] == {
        "enabled": False, "mode": "observation_only", "motion_status_counts": {}}


def test_observer_cannot_mutate_perception_or_substitute_historical_floor(make_runner, monkeypatch):
    baseline, observed = make_runner(), make_runner(True)
    inspected = []
    original = observed.pipeline.run

    def inspect(*args, **kwargs):
        output = original(*args, **kwargs)
        inspected.append((output, output.lift.scaled_depth.copy(), output.certified_final.copy(),
                          output.seg.sky_mask.copy(), output.detector_veto.copy()))
        return output

    class MutatingObserver:
        config = SimpleNamespace(ttl_s=1.5)

        def update(self, image, depth, certified, timestamp, **kwargs):
            image.fill(255)
            depth.fill(np.nan)
            certified.fill(True)
            for name in ("sky_mask", "detector_veto", "image_support_mask"):
                if kwargs[name] is not None:
                    kwargs[name].fill(False)
            return _history()

    observed._ground_memory = MutatingObserver()
    monkeypatch.setattr(observed.pipeline, "run", inspect)
    image = np.zeros((120, 160, 3), np.uint8)
    for runner in (baseline, observed):
        runner._process_and_publish(1, time.monotonic(), image.copy())

    reference, actual = baseline._result, observed._result
    np.testing.assert_array_equal(actual.bev_grid, reference.bev_grid)
    np.testing.assert_array_equal(actual.labels, reference.labels)
    np.testing.assert_array_equal(actual.frame_bgr, reference.frame_bgr)
    assert actual.guidance.decision == reference.guidance.decision
    assert actual.guidance.heading_deg == reference.guidance.heading_deg
    assert actual.path_cells == reference.path_cells
    assert actual.ground_history.previously_observed_occluded.all()
    output, depth, certified, sky, detector = inspected[0]
    np.testing.assert_array_equal(output.lift.scaled_depth, depth)
    np.testing.assert_array_equal(output.certified_final, certified)
    np.testing.assert_array_equal(output.seg.sky_mask, sky)
    np.testing.assert_array_equal(output.detector_veto, detector)
    assert observed._rectifier.valid_mask.all()


def test_observer_and_reset_failure_do_not_break_navigation(make_runner):
    runner = make_runner(True)

    class FailedObserver:
        config = SimpleNamespace(ttl_s=1.5)

        def update(self, *args, **kwargs):
            raise RuntimeError("observer intentionally failed")

        def reset(self, **kwargs):
            raise RuntimeError("reset intentionally failed")

    runner._ground_memory = FailedObserver()
    runner._process_and_publish(1, time.monotonic(), np.zeros((120, 160, 3), np.uint8))
    assert runner._processed == 1 and not runner._stop.is_set()
    assert runner._result.ground_history is None
    assert runner._result.guidance is not None
    assert runner._ground_memory_counts["observer_error"] == 1
    assert any("observer intentionally failed" in error for error in runner._errors)


@pytest.mark.parametrize("invalid", ["stale", "detector", "capture", "shutdown"])
def test_observer_receives_no_geometry_permission_after_failure(make_runner, invalid):
    runner = make_runner(True)
    image = np.zeros((120, 160, 3), np.uint8)
    output = runner.pipeline.run(image)
    received = []
    runner._ground_memory = SimpleNamespace(update=lambda *args, **kwargs: received.append(kwargs) or _history())
    captured = time.monotonic()
    if invalid == "stale":
        captured -= 10
    elif invalid == "detector":
        output.statuses["detector"] = "invalid:test"
    elif invalid == "capture":
        runner._capture_failed = True
    else:
        runner._stop.set()
    runner._observe_ground(image, output, 1, captured)
    assert received and not received[0]["geometry_valid"]


def test_hud_removes_old_history_without_another_inference_update(make_runner, monkeypatch):
    runner = make_runner(True)
    runner._process_and_publish(1, time.monotonic(), np.zeros((120, 160, 3), np.uint8))
    drawn = []
    monkeypatch.setattr("live.runner.hud.draw_ground_history", lambda image, history: drawn.append(history) or image)
    history = _history()
    result = replace(runner._result, ground_history=history,
                     capture_ts=time.monotonic() - runner._ground_memory.config.ttl_s - .1)
    runner._render(result)
    assert drawn == [None]


def test_real_observer_occlusion_expires_and_scene_cut_clears_history(make_runner):
    runner = make_runner(True)
    observer = runner._ground_memory
    observer.motion_estimator = SimpleNamespace(estimate=lambda *args: MotionEstimate(
        np.eye(3), np.zeros(3), "OK", inliers=30, tracks=30))
    image = np.zeros((120, 160, 3), np.uint8)
    floor = np.zeros((120, 160), bool)
    floor[50:90, 50:90] = True
    depth = np.full((120, 160), 3, np.float32)
    first = observer.update(image, depth, floor, 0.0, scale_factor=1.0)
    assert first.visible_current.any()
    hidden_depth = depth.copy()
    hidden_depth[floor] = 1.0
    hidden = observer.update(image, hidden_depth, np.zeros_like(floor), .1, scale_factor=1.0)
    assert hidden.previously_observed_occluded.any()
    observer.update(image, hidden_depth, np.zeros_like(floor), .8, scale_factor=1.0)
    expired = observer.update(image, hidden_depth, np.zeros_like(floor), 1.6, scale_factor=1.0)
    assert not expired.previously_observed_occluded.any()
    assert expired.counts["stored_points"] == 0

    observer.reset()
    observer.update(image, depth, floor, 0.0, scale_factor=1.0)
    cut = observer.update(np.full_like(image, 255), hidden_depth, np.zeros_like(floor), .1, scale_factor=1.0)
    assert cut.motion_status == "scene_cut"
    assert not cut.previously_observed_occluded.any()
    assert cut.counts["stored_points"] == 0


def test_live_cli_routes_ground_memory_option(monkeypatch):
    from scripts import live_demo
    configs = []
    monkeypatch.setattr(live_demo, "LiveRunner", lambda config: configs.append(config) or SimpleNamespace(run=lambda: {}))
    assert live_demo.main(["--demo", "--hfov", "75", "--ground-memory"]) == 0
    assert len(configs) == 1 and configs[0].ground_memory
