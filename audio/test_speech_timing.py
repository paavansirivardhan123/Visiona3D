"""Behavioral scheduling/expiry regressions using a silent fake backend."""

import time

from audio.test_speech_preservation import output, wait_until  # shared offline fixture


def test_scheduled_utterance_waits_until_due_and_does_not_block_immediate_speech(output):
    speech, backend = output
    due = time.monotonic() + 0.2
    speech.speak("Scheduled turn.", priority=True, scheduled_time=time.time() + 0.2)
    speech.speak("Immediate status.", priority=True)
    wait_until(lambda: len(backend.started) == 1)
    assert backend.started[0][0] == "Immediate status."
    wait_until(lambda: len(backend.started) == 2)
    assert backend.started[1][0] == "Scheduled turn."
    assert backend.started[1][1] >= due - 0.01


def test_future_speech_cannot_delay_emergency_or_resume_after_stop(output):
    speech, backend = output
    speech.speak("Continue later.", priority=True, scheduled_time=time.time() + 60)
    speech.speak("STOP.", emergency=True, scheduled_time=time.time() + 3600)
    wait_until(lambda: len(backend.started) == 1)
    assert backend.started[0][0] == "STOP."
    assert speech._pq.empty()


def test_expired_frame_guidance_is_rejected_before_enqueue(output):
    speech, backend = output
    assert not speech.speak("Continue.", expires_at=time.monotonic() - 0.1)
    assert not speech.speak("Continue.", expires_at=float("nan"))
    assert backend.started == []


def test_queued_frame_guidance_expires_while_microphone_is_held(output):
    speech, backend = output
    speech.duck()
    speech.speak("Continue.", priority=True, expires_at=time.monotonic() + 0.05)
    time.sleep(0.1)
    speech.unduck()
    time.sleep(0.05)
    assert backend.started == []


def test_frame_expiry_cancels_active_movement_speech(output):
    speech, backend = output
    backend.auto_finish = False
    speech.speak("Continue ahead.", expires_at=time.monotonic() + 0.12)
    wait_until(lambda: len(backend.started) == 1)
    wait_until(lambda: len(backend.stopped) == 1)
    assert backend.stopped == ["Continue ahead."]


def test_emergency_bypasses_expiry_and_cooldown(output):
    speech, backend = output
    speech.speak("STOP.", emergency=True, expires_at=time.monotonic() - 10)
    wait_until(lambda: len(backend.started) == 1)
    assert backend.started[0][0] == "STOP."
