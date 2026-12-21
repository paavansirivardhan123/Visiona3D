"""Deterministic soak and restart cases for the existing separate-model stack.

The large frame counts exercise scheduling and decision state without loading
models. The restart cases also use the real pipeline, runner and SQLite writer
with synthetic backends; they establish lifecycle behavior, not route accuracy.
"""
from collections import Counter
from copy import deepcopy
import json
import sqlite3
import threading
import time
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from live.diagnostics import FrameDiagnostics
from live.guidance_stability import GuidanceStabilizer
from live.metrics import RuntimeMetrics
from live.runner import LiveConfig, LiveRunner
from live.safety import GuidanceWatchdog, stop_guidance
from live.source import SourceInfo
from live.telemetry import OptionalOutputWorker
from perception.execution import SameFrameExecutor
from perception.fakes import FakeDepthBackend, FakeDetector, FakeSegBackend


def _candidate(decision="GUIDE", heading=0.0):
    item = stop_guidance("scripted current-frame candidate")
    item.decision, item.heading_deg = decision, heading
    return item


def test_fourteen_thousand_decisions_keep_stop_immediate_and_history_bounded():
    stabilizer = GuidanceStabilizer(confirmations=2, max_age_s=1)
    metrics, records = RuntimeMetrics(), FrameDiagnostics()
    expirations = []
    watchdog = GuidanceWatchdog(lambda: expirations.append(True), 1)
    decisions = Counter()
    # Every cycle covers initial confirmation, accepted movement, an expired
    # frame, reconfirmation, immediate blocked STOP and immediate fresh CAUTION.
    expected = ("STOP_UNCLEAR", "GUIDE", "STOP_UNCLEAR", "STOP_UNCLEAR",
                "GUIDE", "STOP_BLOCKED", "CAUTION")
    for cycle in range(2000):
        for phase in range(len(expected)):
            index = cycle * len(expected) + phase + 1
            now = float(cycle * 5 + phase * .1 + 10)
            capture = now - 2 if phase == 2 else now
            decision = "STOP_BLOCKED" if phase == 5 else "CAUTION" if phase == 6 else "GUIDE"
            result = stabilizer.filter(_candidate(decision), capture, now=now)
            assert result.decision == expected[phase]
            if result.decision in ("GUIDE", "CAUTION"):
                assert watchdog.renew(capture, now=now)
                assert not watchdog.check(now + .05)
                if phase == 6:
                    assert watchdog.check(now + 1)
                    assert not watchdog.check(now + 2)
            else:
                watchdog.disarm()
                assert not watchdog.check(now + 2)
            decisions[result.decision] += 1
            metrics.record("frame_processing", index % 100)
            records.record(frame_index=index, source_time_s=index / 30,
                           guidance=result, process_ms=index % 100,
                           capture_age_ms=(now - capture) * 1000,
                           statuses={"seg": "OK", "depth": "OK", "detector": "OK"})

    snapshot = records.snapshot()
    assert decisions == {"GUIDE": 4000, "CAUTION": 2000, "STOP_BLOCKED": 2000,
                         "STOP_UNCLEAR": 6000}
    assert len(expirations) == 2000
    assert snapshot["frame_record_count"] == 14000
    assert snapshot["frame_records_truncated"]
    assert len(snapshot["frame_records"]) == 4096
    assert snapshot["frame_records"][0]["frame_index"] == 14000 - 4096 + 1
    assert snapshot["frame_records"][-1]["frame_index"] == 14000
    assert metrics.snapshot()["frame_processing"]["count"] == 14000
    assert metrics.snapshot()["frame_processing"]["retained"] == 4096
    assert stabilizer._count <= stabilizer.confirmations
    json.dumps(snapshot, allow_nan=False)
    watchdog.close()


def test_closed_watchdog_disarms_and_cannot_reauthorize_or_expire_again():
    expirations = []
    watchdog = GuidanceWatchdog(lambda: expirations.append(True), 1)
    assert watchdog.renew(10, now=10.1)
    watchdog.close()
    watchdog.close()
    assert watchdog._deadline is None
    assert not watchdog.renew(11, now=11.1)
    assert not watchdog.check(100)
    assert not expirations
    watchdog.start()
    assert watchdog._thread is None


def test_watchdog_rejects_nonfinite_renewal_clock():
    watchdog = GuidanceWatchdog(lambda: pytest.fail("invalid time must not arm watchdog"), 1)
    try:
        assert not watchdog.renew(10, now=float("nan"))
        assert watchdog._deadline is None
    finally:
        watchdog.close()


def test_watchdog_start_is_idempotent_and_repeated_shutdown_joins_it():
    watchdog = GuidanceWatchdog(lambda: None, 1)
    try:
        watchdog.start()
        first = watchdog._thread
        watchdog.start()
        assert watchdog._thread is first
        assert first.is_alive()
    finally:
        watchdog.close()
    assert not first.is_alive()
    watchdog.start()
    assert watchdog._thread is first
    assert not first.is_alive()


def test_watchdog_expiry_callback_can_close_its_own_worker():
    completed = threading.Event()
    errors = []

    def expire():
        try:
            watchdog.close()
        except Exception as exc:
            errors.append(exc)
        finally:
            completed.set()

    watchdog = GuidanceWatchdog(expire, .05)
    try:
        assert watchdog.renew(time.monotonic())
        watchdog.start()
        assert completed.wait(1)
    finally:
        watchdog.close()
    assert not errors
    assert watchdog._deadline is None
    assert not watchdog._thread.is_alive()


def test_watchdog_concurrent_start_and_close_does_not_leave_worker_or_permission():
    for _ in range(30):
        watchdog = GuidanceWatchdog(lambda: None, 1)
        barrier = threading.Barrier(3)
        errors = []

        def operate(action):
            barrier.wait(timeout=1)
            try:
                action()
            except Exception as exc:
                errors.append(exc)

        starter = threading.Thread(target=operate, args=(watchdog.start,))
        closer = threading.Thread(target=operate, args=(watchdog.close,))
        starter.start()
        closer.start()
        barrier.wait(timeout=1)
        starter.join(timeout=1)
        closer.join(timeout=1)
        watchdog.close()
        assert not errors
        assert not starter.is_alive() and not closer.is_alive()
        assert watchdog._thread is None or not watchdog._thread.is_alive()
        assert watchdog._deadline is None
        assert not watchdog.renew(1, now=1)


def test_parallel_executor_soak_keeps_one_frame_and_recovers_after_branch_failures():
    executor = SameFrameExecutor(parallel=True)
    calls = Counter()
    calls_lock = threading.Lock()
    snapshots = []

    class Backend:
        def __init__(self, stage):
            self.stage = stage

        def predict(self, image):
            index = int(image[0, 0, 0])
            # Reading another corner detects partial/reused capture snapshots.
            assert int(image[-1, -1, -1]) == index
            assert not image.flags.writeable
            with calls_lock:
                calls[self.stage] += 1
                if self.stage == "seg":
                    snapshots.append(weakref.ref(image))
            if self.stage == "depth" and index % 127 == 0:
                raise OSError(f"injected depth failure at {index}")
            return [index] if self.stage == "detector" else index

    backends = {stage: Backend(stage) for stage in executor.STAGES}
    worker_ids = None
    failures = 0
    try:
        for index in range(1, 1201):
            image = np.full((4, 4, 3), index, dtype=np.uint16)
            outputs = executor.run(backends, image)
            if worker_ids is None:
                worker_ids = tuple(worker.ident for worker in executor._threads)
            assert tuple(worker.ident for worker in executor._threads) == worker_ids
            assert len(executor._threads) == 3
            assert outputs["seg"].value == index and outputs["seg"].error is None
            assert outputs["detector"].value == [index]
            assert outputs["detector"].error is None
            if index % 127 == 0:
                assert isinstance(outputs["depth"].error, OSError)
                assert outputs["depth"].value is None
                failures += 1
            else:
                assert outputs["depth"].error is None
                assert outputs["depth"].value == index
            assert all(inbox.maxsize == 1 and inbox.empty() for inbox in executor._queues.values())
        assert failures == 9
        assert calls == {stage: 1200 for stage in executor.STAGES}
        # Completed branch jobs may temporarily retain their last snapshot,
        # never the entire processed image history.
        assert sum(reference() is not None for reference in snapshots) <= 3
    finally:
        executor.close()
        for worker in executor._threads:
            worker.join(timeout=1)
    assert not any(worker.is_alive() for worker in executor._threads)
    assert all(reference() is None for reference in snapshots)
    with pytest.raises(RuntimeError, match="closed"):
        executor.run(backends, np.zeros((4, 4, 3), np.uint16))


def test_ten_thousand_optional_outputs_stay_bounded_during_storage_stall():
    active, release, finalized, closed = (threading.Event() for _ in range(4))
    errors = []
    completed = []
    worker = OptionalOutputWorker(errors.append, capacity=2)

    def blocked_storage():
        active.set()
        release.wait(5)
        completed.append("active")

    closer = None
    try:
        assert worker.submit(blocked_storage)
        assert active.wait(1)
        accepted = sum(worker.submit(lambda index=index: completed.append(index))
                       for index in range(10000))
        assert accepted == 2
        assert worker.dropped == 9998
        assert worker._queue.qsize() == 2

        def finalize():
            completed.append("finalized")
            finalized.set()

        def close():
            worker.close(finalizer=finalize, timeout_s=.01)
            closed.set()

        closer = threading.Thread(target=close)
        closer.start()
        assert closed.wait(1), "closing navigation must not wait for blocked storage"
        assert worker.dropped == 9998
        assert not worker.submit(lambda: None)
        assert not finalized.is_set()
    finally:
        release.set()
        if closer is not None:
            closer.join(timeout=1)
        worker.close(timeout_s=.01)
        worker._thread.join(timeout=1)
    assert finalized.is_set()
    assert completed == ["active", 0, 1, "finalized"]
    assert not worker._thread.is_alive()
    assert not errors


def test_optional_output_error_callback_cannot_kill_the_output_worker():
    completed, finalized = threading.Event(), threading.Event()
    errors = []

    def failed_reporter(message):
        errors.append(message)
        raise RuntimeError("error reporting also failed")

    def failed_job():
        raise OSError("injected export failure")

    worker = OptionalOutputWorker(failed_reporter, capacity=2)
    try:
        assert worker.submit(failed_job)
        assert worker.submit(completed.set)
        assert completed.wait(1), "a reporting failure must not kill optional output processing"
    finally:
        worker.close(finalizer=finalized.set, timeout_s=.1)
    assert finalized.is_set()
    assert len(errors) == 1 and "injected export failure" in errors[0]
    assert not worker._thread.is_alive()


@pytest.fixture
def session_runner_factory(monkeypatch):
    runners = []
    monkeypatch.setattr(LiveRunner, "_open_source", lambda _: SourceInfo(
        "synthetic-session", False, 80, 60, 30, 6))

    def backends(runner):
        kwargs = dict(K=runner.K, H=60, W=80, h=1.4, pitch_deg=15)
        return FakeSegBackend(**kwargs), FakeDepthBackend(**kwargs), FakeDetector(**kwargs)

    monkeypatch.setattr(LiveRunner, "_build_backends", backends)

    def make(**overrides):
        options = dict(source="synthetic-session", demo=True, hfov_deg=75,
                       proc_width=160, speech=False, voice=False, enable_db=False,
                       headless=True, realtime=False, max_frame_age_s=5,
                       record_frames=True, parallel_inference=True, max_frames=6)
        options.update(overrides)
        runner = LiveRunner(LiveConfig(**options))
        runners.append(runner)
        return runner

    yield make
    for runner in runners:
        runner._close()
        runner._outputs._thread.join(timeout=1)
        for worker in runner.pipeline._execution._threads:
            worker.join(timeout=1)


def test_repeated_sessions_recover_perception_without_reusing_movement_or_sqlite_state(
        session_runner_factory, monkeypatch, tmp_path):
    sessions, writers, released_sources = [], [], []
    db_path = tmp_path / "repeated-sessions.db"

    class Writer:
        def __init__(self):
            self.frames = 0
            self.released = False
            writers.append(self)

        def isOpened(self):
            return True

        def write(self, _image):
            assert not self.released
            self.frames += 1

        def release(self):
            self.released = True

    monkeypatch.setattr("live.runner.cv2.VideoWriter", lambda *_: Writer())
    monkeypatch.setattr("live.runner.compute_guidance", lambda **_: _candidate())
    for session_number in range(6):
        runner = session_runner_factory(enable_db=True, db_path=str(db_path),
                                        out_video=str(tmp_path / f"session-{session_number}.mp4"))
        source_frames = iter(np.full((60, 80, 3), session_number, np.uint8) for _ in range(6))
        monkeypatch.setattr(runner.source, "read", lambda: next(source_frames, None))
        monkeypatch.setattr(runner.source, "release", lambda: released_sources.append(True))
        monkeypatch.setattr(runner, "_render", lambda result: result.frame_bgr)
        original_depth = runner.depth_backend.predict
        depth_calls = []

        def depth(frame):
            depth_calls.append(True)
            if len(depth_calls) == 3:
                raise OSError("recoverable synthetic depth interruption")
            return original_depth(frame)

        monkeypatch.setattr(runner.depth_backend, "predict", depth)
        # Exercise actual asynchronous persistence while draining each frame so
        # a short synthetic session has deterministic, complete SQLite evidence.
        publish = runner._process_and_publish

        def publish_and_drain(*args):
            publish(*args)
            runner._outputs._queue.join()

        monkeypatch.setattr(runner, "_process_and_publish", publish_and_drain)
        summary = runner.run()
        sessions.append(summary["session_id"])
        assert summary["perception_stack"] == "separate_models"
        assert summary["processed"] == 6 and summary["frame_record_count"] == 6
        assert not summary["frame_records_truncated"]
        decisions = [item["decision"] for item in summary["frame_records"]]
        assert decisions[0] == "STOP_UNCLEAR"  # No confirmation from a prior session.
        assert decisions[1] == "GUIDE", summary["frame_records"]
        assert decisions[2] == decisions[3] == "STOP_UNCLEAR"
        assert decisions[-1] == "GUIDE", summary["frame_records"]
        assert "depth" in summary["frame_records"][2]["statuses"]
        assert summary["frame_records"][2]["statuses"]["depth"].startswith("error:")
        assert summary["frame_records"][3]["statuses"]["depth"] == "OK"
        assert not summary["errors"]
        assert runner._closed and runner._stop.is_set()
        assert runner._watchdog._closed.is_set()
        assert runner._watchdog._deadline is None
        assert not runner._watchdog._thread.is_alive()
        assert not runner._outputs._thread.is_alive()
        assert all(not thread.is_alive() for thread in runner._threads)
        for worker in runner.pipeline._execution._threads:
            worker.join(timeout=1)
        assert all(not worker.is_alive() for worker in runner.pipeline._execution._threads)
        runner._close()  # Repeated shutdown must not double-release resources.
        assert len(released_sources) == session_number + 1
        assert writers[-1].released and writers[-1].frames >= 1
        json.dumps(summary, allow_nan=False)
        with sqlite3.connect(db_path) as connection:
            assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == session_number + 1
            assert connection.execute("SELECT COUNT(*) FROM frames WHERE session_id = ?",
                                      (summary["session_id"],)).fetchone()[0] == 6
    assert len(set(sessions)) == 6
    assert len(writers) == len(released_sources) == 6


def test_pending_goal_history_is_bounded_when_perception_stalls(session_runner_factory):
    runner = session_runner_factory()
    for index in range(5000):
        runner._queue_goal_event("goal_changed", f"goal {index}")
    assert len(runner._pending_goal_events) <= 256
    assert runner._pending_goal_events[-1][2] == "goal 4999"


def test_voice_error_cooldown_history_is_bounded_for_changing_failures(
        session_runner_factory, monkeypatch):
    runner = session_runner_factory()
    monkeypatch.setattr(runner, "_speak_text", lambda *_args, **_kwargs: None)
    for index in range(5000):
        runner._on_voice_error(f"recognition service failure {index}")
    assert len(runner._last_voice_error_s) <= 256
    assert "recognition service failure 4999" in runner._last_voice_error_s
    assert len(runner._errors) <= 256


def test_goal_event_text_is_bounded_before_retention(session_runner_factory):
    runner = session_runner_factory()
    runner._queue_goal_event("goal_changed", "x" * 100000)
    assert len(runner._pending_goal_events[-1][2]) <= 2048


def test_voice_error_key_text_is_bounded_before_retention(session_runner_factory, monkeypatch):
    runner = session_runner_factory()
    monkeypatch.setattr(runner, "_speak_text", lambda *_args, **_kwargs: None)
    runner._on_voice_error("x" * 100000)
    assert max(map(len, runner._last_voice_error_s)) <= 2048


@pytest.mark.parametrize("failed_resource", ["pipeline", "writer", "source"])
def test_one_failed_closer_does_not_skip_other_session_cleanup(
        session_runner_factory, monkeypatch, tmp_path, failed_resource):
    runner = session_runner_factory(enable_db=True, db_path=str(tmp_path / "close-failures.db"))
    source_released, writer_released = [], []
    close_pipeline = runner.pipeline.close

    def closer(name):
        def close():
            if name == "pipeline":
                close_pipeline()
            elif name == "source":
                source_released.append(True)
            else:
                writer_released.append(True)
            if name == failed_resource:
                raise OSError(f"injected {name} close failure")
        return close

    monkeypatch.setattr(runner.pipeline, "close", closer("pipeline"))
    monkeypatch.setattr(runner.source, "release", closer("source"))
    runner._writer = SimpleNamespace(release=closer("writer"))
    try:
        runner._close()
        assert runner._closed and runner._stop.is_set()
        assert runner._watchdog._closed.is_set()
        assert source_released == writer_released == [True]
        assert not runner._outputs._thread.is_alive()
        assert runner.db._conn is None
        assert any(f"injected {failed_resource} close failure" in error for error in runner._errors)
        runner._close()
        assert source_released == writer_released == [True]
    finally:
        # Clean the regression's real DB/thread even when old shutdown code
        # exits at the injected exception before reaching optional outputs.
        runner._outputs.close(finalizer=runner.db.close, timeout_s=1)


@pytest.mark.parametrize("loop_name", ["_capture_camera_loop", "_capture_file_loop", "_process_file_loop"])
def test_source_exception_stops_session_and_revokes_previous_movement(
        session_runner_factory, monkeypatch, loop_name):
    runner = session_runner_factory()

    def read():
        raise OSError("injected decoder failure")

    monkeypatch.setattr(runner.source, "read", read)
    captured = time.monotonic()
    assert runner._watchdog.renew(captured)
    runner._guidance_stability.filter(_candidate(), captured, now=captured)
    getattr(runner, loop_name)()
    assert runner._stop.is_set()
    assert runner._watchdog._deadline is None
    assert runner._guidance_stability._count == 0
    assert "injected decoder failure" in runner._safety_reason
    assert any("injected decoder failure" in error for error in runner._errors)
    if loop_name == "_process_file_loop":
        assert runner._finished.is_set()
    else:
        assert runner._capture_done


@pytest.mark.parametrize("loop_name", ["_capture_file_loop", "_process_file_loop"])
def test_empty_looping_source_stops_instead_of_spinning(
        session_runner_factory, monkeypatch, loop_name):
    runner = session_runner_factory(loop=True)
    reads, rewinds = [], []

    def read():
        reads.append(True)
        # Bound the regression itself if the production empty-source guard is
        # absent. Reaching this cap is a failed behavior, never a passing exit.
        if len(reads) >= 5:
            runner._stop.set()
        return None

    monkeypatch.setattr(runner.source, "read", read)
    monkeypatch.setattr(runner.source, "rewind", lambda: rewinds.append(True))
    getattr(runner, loop_name)()
    assert len(reads) <= 3, "an empty looping file must not repeatedly decode/rewind"
    assert runner._stop.is_set()
    assert runner._watchdog._deadline is None
    assert runner._safety_reason
    assert any("empty" in error.lower() or "no frame" in error.lower()
               for error in runner._errors)


@pytest.mark.parametrize("loop_name", ["_capture_file_loop", "_process_file_loop"])
def test_looping_video_keeps_monotonic_session_indices(
        session_runner_factory, monkeypatch, loop_name):
    runner = session_runner_factory(loop=True)
    state = SimpleNamespace(cursor=0, decoded=0, rewinds=0)
    indices = []
    image = np.zeros((60, 80, 3), np.uint8)

    def read():
        if state.decoded == 6:
            runner._stop.set()
            return None
        if state.cursor == 2:
            return None
        state.cursor += 1
        state.decoded += 1
        return image

    def rewind():
        state.rewinds += 1
        state.cursor = 0

    monkeypatch.setattr(runner.source, "read", read)
    monkeypatch.setattr(runner.source, "rewind", rewind)
    if loop_name == "_process_file_loop":
        def publish(index, *_args):
            indices.append(index)
            runner._processed += 1
        monkeypatch.setattr(runner, "_process_and_publish", publish)
    else:
        condition = runner._cond

        class RecordingCondition:
            def __enter__(self):
                condition.__enter__()
                return self

            def __exit__(self, *args):
                return condition.__exit__(*args)

            def notify_all(self):
                if runner._frame is not None and len(indices) < state.decoded:
                    indices.append(runner._frame[0])
                condition.notify_all()

        runner._cond = RecordingCondition()
    getattr(runner, loop_name)()
    assert state.rewinds >= 2
    assert indices == [1, 2, 3, 4, 5, 6]


def test_rewind_revokes_immediately_but_resets_mutable_state_only_in_perception(
        session_runner_factory, monkeypatch):
    runner = session_runner_factory(ground_memory=True)
    initial_rng = deepcopy(runner.pipeline.rng.bit_generator.state)
    runner.pipeline.rng.random(10)
    old_rng = deepcopy(runner.pipeline.rng.bit_generator.state)
    old_estimator, old_tracker = runner.estimator, runner.tracker
    old_estimator.s = 1.9
    resets = []
    reset_pipeline, reset_ground = runner.pipeline.reset, runner._ground_memory.reset

    def reset_model():
        resets.append(("pipeline", threading.get_ident()))
        reset_pipeline()

    def reset_memory(reason):
        resets.append((reason, threading.get_ident()))
        reset_ground(reason)

    monkeypatch.setattr(runner.pipeline, "reset", reset_model)
    monkeypatch.setattr(runner._ground_memory, "reset", reset_memory)
    monkeypatch.setattr(runner.source, "rewind", lambda: None)
    assert runner._watchdog.renew(time.monotonic())
    runner._rewind_video()
    assert runner._source_epoch == 1
    assert runner._watchdog._deadline is None
    assert "video restarted" in runner._safety_reason
    assert runner.estimator is old_estimator and runner.tracker is old_tracker
    assert runner.pipeline.rng.bit_generator.state == old_rng
    assert not resets

    owner = threading.Thread(target=runner._prepare_source_epoch, args=(1,))
    owner.start()
    owner.join(timeout=2)
    assert not owner.is_alive()
    assert runner.estimator is runner.pipeline.estimator
    assert runner.estimator is not old_estimator
    assert runner.estimator.s == runner.estimator.cfg.initial_scale
    assert runner.tracker is not old_tracker
    assert runner.pipeline.rng.bit_generator.state == initial_rng
    assert resets == [("pipeline", owner.ident), ("video_restart", owner.ident)]
    assert runner._processing_epoch == runner._last_processed_epoch == 1
    runner._prepare_source_epoch(1)
    assert len(resets) == 2


def test_rewind_cannot_reauthorize_old_inflight_result_or_reset_running_models(
        session_runner_factory, monkeypatch):
    runner = session_runner_factory()
    active, release, finished = (threading.Event() for _ in range(3))
    errors, resets = [], []
    depth_predict, pipeline_reset = runner.depth_backend.predict, runner.pipeline.reset

    def blocked_depth(image):
        active.set()
        assert release.wait(3)
        return depth_predict(image)

    def reset():
        resets.append(True)
        pipeline_reset()

    def publish():
        try:
            runner._process_and_publish(1, time.monotonic(), np.zeros((60, 80, 3), np.uint8))
        except Exception as exc:
            errors.append(exc)
        finally:
            finished.set()

    monkeypatch.setattr(runner.depth_backend, "predict", blocked_depth)
    monkeypatch.setattr(runner.pipeline, "reset", reset)
    monkeypatch.setattr(runner.source, "rewind", lambda: None)
    monkeypatch.setattr("live.runner.compute_guidance", lambda **_: _candidate())
    worker = threading.Thread(target=publish)
    worker.start()
    try:
        assert active.wait(2)
        runner._rewind_video()
        assert runner._source_epoch == 1
        assert runner._watchdog._deadline is None
        assert not resets, "capture may not reset state while native models are running"
    finally:
        release.set()
        worker.join(timeout=5)
    assert finished.is_set() and not worker.is_alive()
    assert not errors and not runner._errors
    assert runner._result.guidance.decision == "STOP_UNCLEAR"
    assert "video restarted" in runner._result.guidance.reasons[0]
    assert runner.summary()["frame_records"][0]["decision"] == "STOP_UNCLEAR"
    assert runner._watchdog._deadline is None
    runner._prepare_source_epoch(1)
    assert resets == [True]


def test_rewind_between_validation_and_goal_update_cannot_announce_arrival(
        session_runner_factory, monkeypatch):
    runner = session_runner_factory()
    updates, spoken = [], []
    candidate = SimpleNamespace(position_g=(0, 1, 0))

    class Goal:
        active_checks = 0

        @property
        def active(self):
            self.active_checks += 1
            if self.active_checks == 2:
                # This property is checked immediately after the first frame
                # validity gate, immediately before the locked arrival update.
                runner._rewind_video()
            return True

        def select(self, _observations):
            return candidate

        def update(self, _observation, **kwargs):
            updates.append(kwargs)
            if kwargs.get("geometry_valid") and kwargs.get("reachable"):
                return "unsafe stale arrival"
            return None

    runner._goal_tracker = Goal()
    monkeypatch.setattr(runner.source, "rewind", lambda: None)
    monkeypatch.setattr(runner, "_goal_line", lambda *_: "synthetic goal")
    monkeypatch.setattr(runner, "_speak_text", lambda text, **_: spoken.append(text))
    monkeypatch.setattr("live.runner.find_anchor_target", lambda *_: (1, 1))
    monkeypatch.setattr("live.runner.astar_plan", lambda *_: SimpleNamespace(status="OK", path=[(0, 0), (1, 1)]))
    monkeypatch.setattr("live.runner.compute_guidance", lambda **_: _candidate())
    runner._process_and_publish(1, time.monotonic(), np.zeros((60, 80, 3), np.uint8))
    assert runner._source_epoch == 1
    assert len(updates) == 1
    assert updates[0]["reachable"]
    assert not updates[0]["geometry_valid"]
    assert "unsafe stale arrival" not in spoken
    assert runner._result.guidance.decision == "STOP_UNCLEAR"
    # Keep the synthetic goal independent of summary/fixture cleanup details.
    runner._goal_tracker = None
