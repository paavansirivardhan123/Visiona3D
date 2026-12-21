"""Bounded, interruptible speech output.

Only the worker owns playback. Native speech runs in a supervised subprocess,
so a blocked speech driver cannot prevent STOP, expiry or shutdown from
cancelling an utterance. Windows uses System.Speech in a hidden PowerShell
process, Linux needs ``espeak-ng`` or ``espeak``, and macOS uses ``say``.

``scheduled_time`` retains its wall-clock API. ``expires_at`` is an absolute
``time.monotonic()`` deadline, suitable for a camera frame's validity window.
Backend readiness means the native executable/voice is present; it does not
replace an operator's check that the selected audio output is audible.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable

from core.config import Config

_MAX_AGE = 5.0
_POLL_S = 0.02
_MAX_PRIORITY = 8
_MAX_HISTORY = 128
_MAX_TEXT_CHARS = 1000


class _NativeSpeechBackend:
    """A single killable native utterance; never invoke a shell with user text."""

    def __init__(self) -> None:
        self._process = None
        self._creationflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        )
        rate = max(80, min(450, int(Config.SPEECH_RATE)))
        if sys.platform == "win32":
            executable = shutil.which("powershell.exe")
            if executable is None:
                raise RuntimeError("Windows speech requires Windows PowerShell and System.Speech")
            base = [executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command"]
            setup = (
                "$ErrorActionPreference='Stop'; Add-Type -AssemblyName System.Speech; "
                "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            )
            # Probe voice availability without producing an utterance.
            probe = subprocess.run(
                base + [setup + "if ($s.GetInstalledVoices().Count -eq 0) { throw 'No speech voices installed' }; $s.Dispose()"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=self._creationflags,
                timeout=5.0,
                check=False,
            )
            if probe.returncode:
                raise RuntimeError("Windows System.Speech or an installed voice is unavailable")
            native_rate = max(-10, min(10, round((rate - 200) / 20)))
            self._command = base + [
                "[Console]::InputEncoding=New-Object System.Text.UTF8Encoding; "
                + setup
                + f"$s.Rate={native_rate}; $s.Volume=100; "
                + "try { $s.Speak([Console]::In.ReadToEnd()) } finally { $s.Dispose() }"
            ]
        elif sys.platform == "darwin":
            executable = shutil.which("say")
            if executable is None:
                raise RuntimeError("macOS speech requires the say executable")
            self._command = [executable, "-r", str(rate)]
        else:
            executable = shutil.which("espeak-ng") or shutil.which("espeak")
            if executable is None:
                raise RuntimeError("Linux speech requires espeak-ng or espeak and an audio output")
            self._command = [executable, "--stdin", "-s", str(rate), "-a", "100"]

    def start(self, text: str) -> None:
        self._process = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=self._creationflags,
        )
        # Utterances are capped below a pipe buffer; the worker never waits for
        # the process to finish speaking. Text is data on stdin, never code.
        try:
            self._process.stdin.write((text + "\n").encode("utf-8"))
            self._process.stdin.close()
        except Exception:
            self.stop()
            raise

    def poll(self) -> int | None:
        if self._process is None:
            return 0
        return self._process.poll()

    def stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=0.2)
        else:
            process.wait()


@dataclass(frozen=True)
class _Message:
    text: str
    emergency: bool
    scheduled_time: float  # converted to monotonic at enqueue time
    expires_at: float | None
    cancel_serial: int
    guidance_serial: int


class SpeechEngine:
    def __init__(self, *, _backend_factory: Callable | None = None):
        self._eq = queue.Queue(maxsize=1)
        self._pq = queue.Queue(maxsize=_MAX_PRIORITY)
        self._nq = queue.Queue(maxsize=1)
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._ready = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._cancel_serial = 0
        self._guidance_serial = 0
        self._semantic_history: dict[str, float] = {}
        self.last_spoken_time = 0.0
        self.last_spoken_text = ""
        self._running = True
        self._volume = 1.0
        self._interrupt_requested = False
        self.available = False
        self.error: str | None = None
        self.engine = None
        self._backend_factory = _backend_factory or _NativeSpeechBackend
        self._thread = threading.Thread(target=self._worker, name="speech-worker", daemon=True)
        self._thread.start()

    def wait_ready(self, timeout_s: float = 2.0) -> bool:
        """Wait for backend initialization, returning whether speech is available."""
        return bool(self._ready.wait(timeout=max(0.0, timeout_s)) and self.available)

    def wait_idle(self, timeout_s: float = 1.5) -> bool:
        """Wait a bounded time for queued/active speech to finish.

        Useful after a terminal STOP and before ``stop()``. Returns False on
        timeout or unavailable output; backend completion does not prove that
        hardware was audible. This never bypasses expiry or microphone rules.
        """
        if not self._idle.wait(timeout=max(0.0, timeout_s)):
            return False
        with self._lock:
            return bool(self.available and self._running and self._idle.is_set())

    def interrupt(self) -> None:
        """Cancel current speech and every queued utterance."""
        with self._lock:
            self._cancel_serial += 1
            self._flush_all()
        self._wake.set()

    def invalidate_guidance(self) -> None:
        """Revoke normal/priority speech, preserving a current emergency STOP."""
        with self._lock:
            self._guidance_serial += 1
            self._flush_normal()
            self._drain(self._pq)
        self._wake.set()

    def duck(self) -> None:
        """Cancel active nonemergency speech and pause queued guidance for the mic."""
        with self._lock:
            self._interrupt_requested = True
            self._volume = 0.0
        self._wake.set()

    def unduck(self) -> None:
        with self._lock:
            self._interrupt_requested = False
            self._volume = 1.0
        self._wake.set()

    def _cancelled(self, item: _Message, now: float) -> bool:
        return (
            item.cancel_serial != self._cancel_serial
            or (
                not item.emergency
                and (
                    item.guidance_serial != self._guidance_serial
                    or (item.expires_at is not None and now >= item.expires_at)
                )
            )
        )

    def _next_message(self, now: float) -> _Message | None:
        """Select due speech without sleeping behind a future scheduled message."""
        for source in (self._eq, self._pq, self._nq):
            for _ in range(source.qsize()):
                try:
                    item = source.get_nowait()
                except queue.Empty:
                    break
                if self._cancelled(item, now):
                    continue
                if not item.emergency and (
                    self._interrupt_requested or item.scheduled_time > now
                ):
                    source.put_nowait(item)
                    continue
                return item
        return None

    def _worker(self) -> None:
        backend = None
        active = None
        try:
            backend = self._backend_factory()
            self.engine = backend
            self.available = True
            self._ready.set()
            while self._running:
                if active is not None:
                    with self._lock:
                        cancel = self._cancelled(active, time.monotonic()) or (
                            self._interrupt_requested and not active.emergency
                        )
                    if cancel:
                        backend.stop()
                        active = None
                    else:
                        status = backend.poll()
                        if status is not None:
                            if status != 0:
                                raise RuntimeError(f"Native speech exited with status {status}")
                            self.last_spoken_time = time.time()
                            active = None
                if active is None:
                    with self._lock:
                        # scheduled_time is checked here on every wake, so a
                        # future announcement cannot block an emergency.
                        item = self._next_message(time.monotonic())
                        if item is not None:
                            active = item
                    if active is not None:
                        backend.start(active.text)
                        self.last_spoken_text = active.text
                with self._lock:
                    if active is None and all(source.empty() for source in (self._eq, self._pq, self._nq)):
                        self._idle.set()
                    else:
                        self._idle.clear()
                self._wake.wait(_POLL_S)
                self._wake.clear()
        except Exception as exc:  # native driver/process boundary
            self.available = False
            self._running = False
            self.error = f"Speech unavailable ({type(exc).__name__}: {exc})"
            print(f"  [Speech] {self.error}")
        finally:
            self.available = False
            self._running = False
            self._ready.set()
            if backend is not None:
                try:
                    backend.stop()
                except Exception:
                    pass
            self._flush_all()
            self._idle.set()

    @staticmethod
    def _drain(source: queue.Queue) -> None:
        while True:
            try:
                source.get_nowait()
            except queue.Empty:
                return

    def _flush_all(self) -> None:
        with self._lock:
            for source in (self._eq, self._pq, self._nq):
                self._drain(source)

    def _flush_normal(self) -> None:
        with self._lock:
            self._drain(self._nq)

    @staticmethod
    def _put_latest(source: queue.Queue, item: _Message) -> None:
        if source.full():
            source.get_nowait()
        source.put_nowait(item)

    def speak(
        self,
        text: str,
        priority: bool = False,
        bypass_cooldown: bool = False,
        emergency: bool = False,
        scheduled_time: float | None = None,
        expires_at: float | None = None,
    ) -> bool:
        """Queue speech, returning False if empty, expired, cooled down or stopped.

        Emergencies revoke every older utterance and bypass scheduling, expiry,
        cooldown and microphone ducking. Normal/priority queues are bounded.
        """
        text = str(text or "").strip()[:_MAX_TEXT_CHARS]
        if not text:
            return False
        now = time.monotonic()
        due = now
        if not emergency and scheduled_time is not None:
            if not math.isfinite(scheduled_time):
                return False
            due += max(0.0, scheduled_time - time.time())
        if emergency:
            expires_at = None
        elif expires_at is None:
            expires_at = max(now, due) + _MAX_AGE
        elif not math.isfinite(expires_at) or expires_at <= now:
            return False

        semantic = re.sub(r"\d+", "", text.lower())
        is_warning = any(token in semantic for token in ("warning", "very close", "found"))
        cooldown = Config.SPEECH_COOLDOWN if is_warning else getattr(Config, "SEMANTIC_COOLDOWN", 12.0)
        with self._lock:
            if not self._running:
                return False
            previous = self._semantic_history.get(semantic)
            if not (emergency or bypass_cooldown) and previous is not None and now - previous <= cooldown:
                return False
            if emergency:
                self._cancel_serial += 1
                self._flush_all()
                self._semantic_history.clear()
            elif priority and not bypass_cooldown:
                self._flush_normal()
            elif not priority:
                self._flush_normal()
            item = _Message(text, emergency, due, expires_at, self._cancel_serial, self._guidance_serial)
            self._put_latest(self._eq if emergency else self._pq if priority else self._nq, item)
            self._idle.clear()
            self._semantic_history[semantic] = now
            while len(self._semantic_history) > _MAX_HISTORY:
                del self._semantic_history[next(iter(self._semantic_history))]
            self.last_spoken_time = time.time()
        self._wake.set()
        return True

    def speak_all(self, messages: list, first_priority: bool = False) -> None:
        for i, message in enumerate(messages[:Config.MAX_MESSAGES]):
            self.speak(message, priority=(i == 0 and first_priority))

    def stop(self) -> None:
        """Cancel playback, discard pending speech and release the worker."""
        with self._lock:
            self._running = False
            self._cancel_serial += 1
            self._flush_all()
        self._wake.set()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)
