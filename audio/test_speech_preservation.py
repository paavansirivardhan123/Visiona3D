"""Offline regression tests: no speech driver, speaker or microphone is opened."""

import threading
import time

import pytest

from audio.speech import SpeechEngine


class FakeBackend:
    def __init__(self):
        self.started = []
        self.stopped = []
        self.active = None
        self.auto_finish = True
        self.exit_code = 0
        self.owner = None

    def factory(self):
        self.owner = threading.get_ident()
        return self

    def start(self, text):
        assert threading.get_ident() == self.owner
        self.active = text
        self.started.append((text, time.monotonic()))

    def poll(self):
        assert threading.get_ident() == self.owner
        if self.auto_finish:
            self.active = None
            return self.exit_code
        return None

    def stop(self):
        assert threading.get_ident() == self.owner
        if self.active is not None:
            self.stopped.append(self.active)
            self.active = None


def wait_until(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.002)
    assert predicate(), "speech worker did not reach the expected state"


@pytest.fixture
def output():
    backend = FakeBackend()
    speech = SpeechEngine(_backend_factory=backend.factory)
    assert speech.wait_ready(1.0)
    try:
        yield speech, backend
    finally:
        speech.stop()
        assert not speech._thread.is_alive()


def test_emergency_preempts_active_speech_and_discards_all_old_guidance(output):
    speech, backend = output
    backend.auto_finish = False
    speech.speak("Clear ahead. Continue.")
    wait_until(lambda: len(backend.started) == 1)
    speech.speak("Turn left later.", priority=True, scheduled_time=time.time() + 60)
    speech.speak("Continue later.", scheduled_time=time.time() + 60)

    started = time.monotonic()
    speech.speak("STOP. Path unavailable.", emergency=True)
    wait_until(lambda: len(backend.started) == 2)

    assert backend.stopped == ["Clear ahead. Continue."]
    assert backend.started[1][0] == "STOP. Path unavailable."
    assert backend.started[1][1] - started < 0.5
    assert speech._pq.empty() and speech._nq.empty() and speech._eq.empty()


def test_duck_preserves_pending_fresh_guidance_and_emergency_bypasses_it(output):
    speech, backend = output
    speech.duck()
    assert speech._volume == 0.0 and speech._interrupt_requested
    speech.speak("Turn left.", priority=True)
    time.sleep(0.05)
    assert backend.started == []
    assert speech._pq.qsize() == 1
    speech.unduck()
    wait_until(lambda: len(backend.started) == 1)
    assert speech._volume == 1.0 and not speech._interrupt_requested

    speech.duck()
    speech.speak("Continue.", priority=True)
    speech.speak("STOP.", emergency=True)
    wait_until(lambda: len(backend.started) == 2)
    assert backend.started[1][0] == "STOP."
    assert speech._pq.empty()


def test_duck_cancels_active_guidance_instead_of_resuming_partial_instruction(output):
    speech, backend = output
    backend.auto_finish = False
    speech.speak("Continue straight ahead.")
    wait_until(lambda: backend.active is not None)
    speech.duck()
    wait_until(lambda: len(backend.stopped) == 1)
    speech.unduck()
    time.sleep(0.05)
    assert len(backend.started) == 1


def test_priority_semantic_cooldown_applies_unless_explicitly_bypassed(output):
    speech, _backend = output
    speech.duck()
    assert speech.speak("Goal found 10 meters ahead.", priority=True)
    assert not speech.speak("Goal found 8 meters ahead.", priority=True)
    assert speech._pq.qsize() == 1
    assert speech.speak("Goal found 8 meters ahead.", priority=True, bypass_cooldown=True)
    assert speech._pq.qsize() == 2


def test_queues_and_semantic_history_are_bounded(output):
    speech, _backend = output
    speech.duck()
    for i in range(200):
        speech.speak(f"Priority {chr(1000 + i)}", priority=True, bypass_cooldown=True)
        speech.speak(f"Normal {chr(1000 + i)}", bypass_cooldown=True)
    assert speech._pq.qsize() == speech._pq.maxsize == 8
    assert speech._nq.qsize() == speech._nq.maxsize == 1
    assert speech._eq.maxsize == 1
    assert len(speech._semantic_history) <= 128


def test_interrupt_cancels_active_and_queued_speech(output):
    speech, backend = output
    backend.auto_finish = False
    speech.speak("Continue.")
    wait_until(lambda: backend.active is not None)
    speech.speak("Later.", priority=True)
    speech.interrupt()
    wait_until(lambda: len(backend.stopped) == 1)
    assert speech._pq.empty() and speech._nq.empty() and speech._eq.empty()


def test_invalidation_cancels_guidance_but_preserves_current_stop(output):
    speech, backend = output
    backend.auto_finish = False
    speech.speak("Continue.")
    wait_until(lambda: len(backend.started) == 1)
    speech.invalidate_guidance()
    wait_until(lambda: backend.active is None)
    speech.speak("STOP.", emergency=True)
    wait_until(lambda: len(backend.started) == 2)
    speech.invalidate_guidance()
    time.sleep(0.05)
    assert backend.active == "STOP."
    assert backend.stopped == ["Continue."]


def test_backend_failure_is_unavailable_instead_of_false_printed_success(output):
    speech, backend = output
    backend.exit_code = 1
    speech.speak("Test.")
    wait_until(lambda: speech.error is not None)
    assert not speech.available
    assert not speech.speak("Another test.")


def test_initialization_failure_is_reported_without_touching_audio():
    def fail():
        raise RuntimeError("No output backend")

    speech = SpeechEngine(_backend_factory=fail)
    try:
        assert not speech.wait_ready(1.0)
        assert "No output backend" in speech.error
        assert not speech.available
    finally:
        speech.stop()


def test_terminal_stop_can_drain_before_shutdown(output):
    speech, backend = output
    speech.speak("STOP. Navigation ended.", emergency=True)
    assert speech.wait_idle(timeout_s=1.0)
    assert [text for text, _when in backend.started] == ["STOP. Navigation ended."]
    assert backend.stopped == []


def test_wait_idle_times_out_for_stuck_output_without_blocking_shutdown(output):
    speech, backend = output
    backend.auto_finish = False
    speech.speak("STOP.", emergency=True)
    wait_until(lambda: backend.active == "STOP.")
    started = time.monotonic()
    assert not speech.wait_idle(timeout_s=0.05)
    assert time.monotonic() - started < 0.5
    speech.stop()
    assert backend.stopped == ["STOP."]


def test_wait_idle_does_not_report_pending_scheduled_or_ducked_speech_as_finished(output):
    speech, backend = output
    speech.duck()
    speech.speak("Pending.", priority=True)
    assert not speech.wait_idle(timeout_s=0.05)
    assert backend.started == []
    speech.interrupt()
    assert speech.wait_idle(timeout_s=1.0)


def test_wait_idle_reports_unavailable_backend_without_claiming_delivery():
    def fail():
        raise RuntimeError("No output")

    speech = SpeechEngine(_backend_factory=fail)
    try:
        assert not speech.wait_ready(1.0)
        assert not speech.wait_idle(0.05)
    finally:
        speech.stop()
