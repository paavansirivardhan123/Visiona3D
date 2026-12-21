"""Confirmation, speech failure and emergency behavior through the real runner."""
from dataclasses import replace
import time

import numpy as np
import pytest

from live.runner import LiveRunner, LiveConfig
from live.safety import stop_guidance
from live.source import SourceInfo
from perception.fakes import FakeSegBackend, FakeDepthBackend, FakeDetector


@pytest.fixture
def make_runner(monkeypatch):
    runners = []
    monkeypatch.setattr(LiveRunner, "_open_source", lambda _: SourceInfo("stability-fixture", False, 160, 120, 25, 20))
    def backends(runner):
        kw = dict(K=runner.K, H=120, W=160, h=1.4, pitch_deg=15)
        return FakeSegBackend(**kw), FakeDepthBackend(**kw), FakeDetector(**kw)
    monkeypatch.setattr(LiveRunner, "_build_backends", backends)
    def make(confirmations=2):
        runner = LiveRunner(LiveConfig(demo=True, hfov_deg=45, speech=False, voice=False,
                                       enable_db=False, max_frame_age_s=5,
                                       movement_confirmations=confirmations, record_frames=True))
        runners.append(runner)
        return runner
    yield make
    for runner in runners:
        runner._close()


def _candidate(heading=0, decision="GUIDE"):
    guidance = stop_guidance("current-frame candidate")
    guidance.decision, guidance.heading_deg = decision, heading
    return guidance


def _process(runner, index):
    runner._process_and_publish(index, time.monotonic(), np.zeros((120, 160, 3), np.uint8))
    return runner._result.guidance


def test_live_turn_changes_wait_for_confirmation_and_stop_remains_immediate(make_runner, monkeypatch):
    runner = make_runner()
    candidates = iter([_candidate(30), _candidate(31), _candidate(-30), _candidate(-32),
                       _candidate(decision="STOP_BLOCKED"), _candidate(-31)])
    monkeypatch.setattr("live.runner.compute_guidance", lambda **_: next(candidates))
    decisions = [_process(runner, index) for index in range(1, 7)]
    assert [item.decision for item in decisions] == ["STOP_UNCLEAR", "GUIDE", "STOP_UNCLEAR", "GUIDE", "STOP_BLOCKED", "STOP_UNCLEAR"]
    assert decisions[1].heading_deg == 31 and decisions[3].heading_deg == -32
    records = runner.summary()["frame_records"]
    assert [item["decision"] for item in records] == [item.decision for item in decisions]


def test_independent_stop_clears_pending_movement_evidence(make_runner, monkeypatch):
    runner = make_runner()
    monkeypatch.setattr("live.runner.compute_guidance", lambda **_: _candidate())
    assert _process(runner, 1).decision == "STOP_UNCLEAR"
    runner._issue_stop("external interruption")
    assert _process(runner, 2).decision == "STOP_UNCLEAR"
    assert _process(runner, 3).decision == "GUIDE"


def test_caution_is_not_delayed_by_movement_confirmation(make_runner, monkeypatch):
    runner = make_runner()
    monkeypatch.setattr("live.runner.compute_guidance", lambda **_: _candidate(decision="CAUTION"))
    assert _process(runner, 1).decision == "CAUTION"


def test_speech_exception_revokes_same_frame_guidance_and_is_latched(make_runner, monkeypatch):
    runner = make_runner(confirmations=1)
    messages, invalidations = [], []
    class FailedSpeech:
        available = True
        def invalidate_guidance(self):
            invalidations.append(True)
        def speak(self, text, **_):
            messages.append(text)
            raise OSError("audio output intentionally failed")
        def wait_idle(self, **_):
            return True
        def stop(self):
            pass
    runner.config = replace(runner.config, speech=True)
    runner.speech = FailedSpeech()
    runner._speech_enabled = True
    monkeypatch.setattr("live.runner.compute_guidance", lambda **_: _candidate())
    for index in (1, 2):
        result = _process(runner, index)
        assert result.decision == "STOP_UNCLEAR" and "speech output failed" in result.reasons[0]
        assert runner._watchdog._deadline is None
    assert runner._speech_failed and invalidations
    assert runner.summary()["frame_records"][0]["decision"] == "STOP_UNCLEAR"
    assert sum(text.startswith("Clear ahead") for text in messages) == 1


def test_speech_invalidation_failure_is_recorded_without_killing_perception(make_runner, monkeypatch):
    runner = make_runner(confirmations=1)
    class FailedSpeech:
        available = True
        def invalidate_guidance(self):
            raise OSError("cannot cancel previous output")
        def speak(self, *_args, **_kwargs):
            pytest.fail("new movement must not be spoken after invalidation failure")
        def wait_idle(self, **_):
            return True
        def stop(self):
            pass
    runner.config = replace(runner.config, speech=True)
    runner.speech = FailedSpeech()
    runner._speech_enabled = True
    monkeypatch.setattr("live.runner.compute_guidance", lambda **_: _candidate())
    assert _process(runner, 1).decision == "STOP_UNCLEAR"
    assert runner._speech_failed and not runner._stop.is_set()
    assert runner.summary()["frame_records"][0]["decision"] == "STOP_UNCLEAR"
    assert any("speech invalidation" in error for error in runner._errors)
