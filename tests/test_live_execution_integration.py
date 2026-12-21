"""Execution controls and latency accounting through the live orchestration.

All inputs and perception backends are synthetic; no camera, model download,
microphone, or native speech process is opened.
"""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import time

import numpy as np
import pytest

from live.metrics import RuntimeMetrics
from live.runner import LiveConfig, LiveRunner
from live.source import SourceInfo
from perception.fakes import FakeDepthBackend, FakeDetector, FakeSegBackend


@pytest.fixture
def make_runner(monkeypatch):
    runners = []
    info = SourceInfo("synthetic-execution-route", False, 160, 120, 30, 2)
    monkeypatch.setattr(LiveRunner, "_open_source", lambda self: info)

    def backends(self):
        scene = dict(K=self.K, H=120, W=160, h=1.4, pitch_deg=15)
        return FakeSegBackend(**scene), FakeDepthBackend(**scene), FakeDetector(**scene)

    monkeypatch.setattr(LiveRunner, "_build_backends", backends)

    def make(**overrides):
        options = dict(source="unused", hfov_deg=75, demo=True, proc_width=160,
                       speech=False, voice=False, enable_db=False, headless=True,
                       realtime=False, max_frames=1, max_frame_age_s=5)
        options.update(overrides)
        runner = LiveRunner(LiveConfig(**options))
        runners.append(runner)
        return runner

    yield make
    for runner in runners:
        runner._close()


def test_warmup_does_not_consume_source_or_advance_navigation(make_runner, monkeypatch):
    runner = make_runner(warmup_frames=2, parallel_inference=True)
    image = np.zeros((120, 160, 3), np.uint8)
    source_reads, backend_calls = [], [0, 0, 0]
    initial_rng = deepcopy(runner.pipeline.rng.bit_generator.state)
    initial_scale = deepcopy(vars(runner.pipeline.estimator))
    for index, backend in enumerate((runner.seg_backend, runner.depth_backend, runner.detector_backend)):
        original = backend.predict

        def counted(frame, *, _index=index, _original=original):
            backend_calls[_index] += 1
            return _original(frame)

        monkeypatch.setattr(backend, "predict", counted)

    def read():
        # Model warmup must precede capture and must not use the video source.
        assert backend_calls == [2, 2, 2]
        assert runner._processed == 0
        assert runner.pipeline.rng.bit_generator.state == initial_rng
        assert vars(runner.pipeline.estimator) == initial_scale
        source_reads.append(True)
        return image.copy()

    monkeypatch.setattr(runner.source, "read", read)
    monkeypatch.setattr(runner, "_render", lambda _result: image)
    summary = runner.run()

    assert source_reads == [True]
    assert backend_calls == [3, 3, 3]
    assert summary["processed"] == 1
    assert sum(summary["decisions"].values()) == 1
    assert summary["stage_latency"]["warmup"]["count"] == 1
    assert summary["stage_latency"]["frame_processing"]["count"] == 1
    assert runner._closed


def test_failed_warmup_closes_pipeline_before_capture(make_runner, monkeypatch):
    runner = make_runner(warmup_frames=1, parallel_inference=True)
    reads, closed = [], []
    original_close = runner.pipeline.close

    def close():
        closed.append(True)
        original_close()

    monkeypatch.setattr(runner.pipeline, "close", close)
    monkeypatch.setattr(runner.pipeline, "warmup", lambda *_args, **_kwargs: {
        "total_ms": 1.0, "errors": ["depth: intentionally unavailable"]})
    monkeypatch.setattr(runner.source, "read", lambda: reads.append(True))
    with pytest.raises(RuntimeError, match="model warmup failed"):
        runner.run()

    assert not reads
    assert closed == [True]
    assert runner._closed and runner._stop.is_set()
    assert runner._watchdog._closed.is_set()
    assert runner._processed == 0


@pytest.mark.parametrize("loop_name", ["_capture_camera_loop", "_capture_file_loop", "_process_file_loop"])
def test_capture_age_includes_source_read_and_resize(make_runner, monkeypatch, loop_name):
    runner = make_runner()
    clock = SimpleNamespace(now=10.0)
    frame = np.zeros((120, 160, 3), np.uint8)
    reads = []

    def read():
        clock.now += 0.2
        reads.append(True)
        return frame.copy() if len(reads) == 1 else None

    def resize(image):
        clock.now += 0.3
        return image

    received = []

    def process(index, captured, image):
        received.append((index, captured, clock.now, image))
        runner._processed += 1

    with monkeypatch.context() as clock_patch:
        clock_patch.setattr("live.runner.time.monotonic", lambda: clock.now)
        clock_patch.setattr("live.runner.time.perf_counter", lambda: clock.now)
        clock_patch.setattr(runner.source, "read", read)
        clock_patch.setattr(runner, "_resize", resize)
        clock_patch.setattr(runner, "_process_and_publish", process)
        getattr(runner, loop_name)()

    if loop_name == "_process_file_loop":
        assert len(received) == 1
        _, captured, after_resize, _ = received[0]
        assert after_resize - captured == pytest.approx(0.5)
    else:
        _, captured, _ = runner._frame
    assert captured == 10.0
    metrics = runner.metrics.snapshot()
    assert metrics["source_read"]["p50_ms"] == pytest.approx(200.0)
    assert metrics["resize"]["count"] == 1
    assert metrics["resize"]["p50_ms"] == pytest.approx(300.0)


def test_summary_separates_processing_from_read_to_guidance_latency(make_runner):
    runner = make_runner()
    runner.metrics = RuntimeMetrics()
    runner.metrics.record("frame_processing", 40)
    runner.metrics.record("frame_processing", 60)
    runner.metrics.record("read_start_to_guidance_enqueue", 300)
    runner._latencies_ms.append(300)
    runner._started_s = time.monotonic()
    summary = runner.summary()

    assert summary["avg_process_ms"] == 50
    assert summary["capture_to_guidance_ms"]["p50"] == 300
    assert summary["stage_latency"]["frame_processing"]["count"] == 2
    assert "speech enqueue is not audible onset" in summary["timing_reference"]


@pytest.mark.parametrize("camera,realtime", [(True, False), (False, True), (False, False)])
def test_live_work_receives_deadline_but_offline_benchmark_keeps_full_work(make_runner, monkeypatch, camera, realtime):
    runner = make_runner(realtime=realtime)
    runner.info = replace(runner.info, is_camera=camera)
    captured = time.monotonic()
    options = []
    original = runner.pipeline.run

    def record(image, **kwargs):
        options.append(dict(kwargs))
        return original(image, **kwargs)

    monkeypatch.setattr(runner.pipeline, "run", record)
    runner._process_and_publish(1, captured, np.zeros((120, 160, 3), np.uint8))
    assert len(options) == 1
    if camera or realtime:
        assert options[0]["deadline_s"] == captured + runner.config.max_frame_age_s
    else:
        assert "deadline_s" not in options[0]


@pytest.mark.parametrize("terminal_event", ["disconnect", "shutdown"])
def test_parallel_inference_cannot_reauthorize_after_terminal_stop(make_runner, monkeypatch, terminal_event):
    from live.safety import stop_guidance

    runner = make_runner(parallel_inference=True)
    original_predict = runner.depth_backend.predict

    def interrupted(frame):
        if terminal_event == "disconnect":
            runner._capture_failed = True
        else:
            runner._stop.set()
        runner._issue_stop(terminal_event)
        return original_predict(frame)

    permitted = stop_guidance("synthetic candidate")
    permitted.decision = "GUIDE"
    monkeypatch.setattr(runner.depth_backend, "predict", interrupted)
    monkeypatch.setattr("live.runner.compute_guidance", lambda **_kwargs: permitted)
    runner._process_and_publish(1, time.monotonic(), np.zeros((120, 160, 3), np.uint8))

    assert runner._result.guidance.decision.startswith("STOP")
    assert runner._watchdog._deadline is None
    assert sum(runner._decision_counts.values()) == 1


def test_deadline_is_rechecked_immediately_before_guidance_publication(make_runner, monkeypatch):
    from live.safety import stop_guidance

    runner = make_runner(parallel_inference=True)
    clock = SimpleNamespace(now=10.0)
    permitted = stop_guidance("synthetic candidate")
    permitted.decision = "GUIDE"

    def after_initial_age_check(*_args):
        clock.now = 16.0
        return ""

    monkeypatch.setattr("live.runner.compute_guidance", lambda **_kwargs: permitted)
    monkeypatch.setattr(runner, "_goal_line", after_initial_age_check)
    with monkeypatch.context() as clock_patch:
        clock_patch.setattr("live.runner.time.monotonic", lambda: clock.now)
        runner._process_and_publish(1, 10.0, np.zeros((120, 160, 3), np.uint8))

    assert runner._result.guidance.decision == "STOP_UNCLEAR"
    assert "expired before announcement" in runner._result.guidance.reasons[0]
    assert runner._watchdog._deadline is None


def test_live_cli_routes_execution_controls(monkeypatch):
    from scripts import live_demo

    received = []

    class Runner:
        def __init__(self, config):
            received.append(config)

        def run(self):
            return {"processed": 0}

    monkeypatch.setattr(live_demo, "LiveRunner", Runner)
    status = live_demo.main([
        "--demo", "--hfov", "75", "--device", "auto", "--cpu-threads", "2",
        "--parallel-inference", "--warmup-frames", "3", "--no-speech", "--no-voice",
    ])
    assert status == 0
    assert len(received) == 1
    config = received[0]
    assert (config.device, config.cpu_threads, config.parallel_inference, config.warmup_frames) == (
        "auto", 2, True, 3)


@pytest.mark.parametrize("field,value", [
    ("cpu_threads", 0), ("cpu_threads", -1), ("cpu_threads", True), ("cpu_threads", 1.5),
    ("warmup_frames", -1), ("warmup_frames", 21), ("warmup_frames", True), ("warmup_frames", 1.5),
])
def test_execution_counts_require_valid_integers(field, value):
    config = replace(LiveConfig(hfov_deg=75, demo=True), **{field: value})
    with pytest.raises(ValueError):
        config.validate()
