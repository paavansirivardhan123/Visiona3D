"""Native command construction/lifecycle tests with subprocesses fully mocked."""

from types import SimpleNamespace

import pytest

import audio.speech as speech_module


class _Input:
    def __init__(self):
        self.payload = b""
        self.closed = False

    def write(self, payload):
        self.payload += payload

    def close(self):
        self.closed = True


class _Process:
    def __init__(self):
        self.stdin = _Input()
        self.status = None
        self.terminated = False
        self.killed = False
        self.waited = False

    def poll(self):
        return self.status

    def terminate(self):
        self.terminated = True
        self.status = 1

    def kill(self):
        self.killed = True
        self.status = 1

    def wait(self, timeout=None):
        self.waited = True
        return self.status


@pytest.mark.parametrize("platform, executable", [
    ("win32", "C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"),
    ("linux", "/usr/bin/espeak-ng"),
    ("darwin", "/usr/bin/say"),
])
def test_platform_backend_keeps_user_text_out_of_executable_code(monkeypatch, platform, executable):
    monkeypatch.setattr(speech_module, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(speech_module.shutil, "which", lambda _name: executable)
    probes, launched = [], []
    process = _Process()

    def run(command, **kwargs):
        probes.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    def popen(command, **kwargs):
        launched.append((command, kwargs))
        return process

    monkeypatch.setattr(speech_module.subprocess, "run", run)
    monkeypatch.setattr(speech_module.subprocess, "Popen", popen)
    backend = speech_module._NativeSpeechBackend()
    text = 'STOP. $(Get-Content secret) `" ; & arbitrary-command'
    backend.start(text)
    assert launched[0][0][0] == executable
    assert all(text not in argument for argument in launched[0][0])
    assert launched[0][1].get("shell", False) is False
    assert process.stdin.payload == (text + "\n").encode("utf-8")
    assert process.stdin.closed
    if platform == "win32":
        assert probes and "Speak(" not in probes[0][0][-1]
        assert "CREATE_NO_WINDOW" not in launched[0][0]
        assert launched[0][1]["creationflags"] == getattr(speech_module.subprocess, "CREATE_NO_WINDOW", 0)
    else:
        assert probes == []
        assert all("sapi" not in argument.lower() for argument in launched[0][0])
    backend.stop()
    assert process.terminated and process.waited


def test_no_native_executable_fails_explicitly_without_spoken_fallback(monkeypatch):
    monkeypatch.setattr(speech_module, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(speech_module.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="espeak"):
        speech_module._NativeSpeechBackend()


def test_unresponsive_native_process_is_killed_after_bounded_termination(monkeypatch):
    monkeypatch.setattr(speech_module, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(speech_module.shutil, "which", lambda _name: "/usr/bin/espeak-ng")

    class StubbornProcess(_Process):
        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            if not self.killed:
                assert timeout == 0.2
                raise speech_module.subprocess.TimeoutExpired("espeak-ng", timeout)
            return super().wait(timeout)

    process = StubbornProcess()
    monkeypatch.setattr(speech_module.subprocess, "Popen", lambda *_args, **_kwargs: process)
    backend = speech_module._NativeSpeechBackend()
    backend.start("Continue.")
    backend.stop()
    assert process.terminated and process.killed and process.waited
