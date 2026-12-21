"""Notebook setup behavior without installing packages or loading ML models."""
from __future__ import annotations

import ast
import builtins
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def notebook_cells(filename):
    value = json.loads((ROOT / "notebooks" / filename).read_text(encoding="utf-8"))
    return {cell.get("id"): cell for cell in value["cells"] if cell.get("id")}


def setup_prefix():
    source = "".join(notebook_cells("visiona_joint_training.ipynb")["joint-004"]["source"])
    tree = ast.parse(source)
    prefix = []
    for node in tree.body:
        if isinstance(node, ast.Import) and any(alias.name == "torch" for alias in node.names):
            break
        prefix.append(node)
    return compile(ast.Module(body=prefix, type_ignores=[]), "notebook_setup", "exec")


def execute_setup(tmp_path, factory, *, python=(3, 12), run_install=True,
                  resident_numpy=None, installed_numpy="1.26.4"):
    (tmp_path / "requirements-training.txt").write_text("", encoding="utf-8")
    modules = {} if resident_numpy is None else {"numpy": SimpleNamespace(__version__=resident_numpy)}
    fake_sys = SimpleNamespace(version_info=python, version=".".join(map(str, python)),
                               executable=sys.executable, modules=modules)
    fake_subprocess = SimpleNamespace(Popen=factory, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT,
                                     TimeoutExpired=subprocess.TimeoutExpired,
                                     CalledProcessError=subprocess.CalledProcessError)
    imports = {"sys": fake_sys, "subprocess": fake_subprocess,
               "importlib.metadata": SimpleNamespace(version=lambda name: installed_numpy)}

    def local_import(name, *args, **kwargs):
        return imports[name] if name in imports else builtins.__import__(name, *args, **kwargs)

    namespace = {"ROOT": tmp_path, "RUN_INSTALL": run_install,
                 "__builtins__": {**vars(builtins), "__import__": local_import}}
    exec(setup_prefix(), namespace)
    return namespace


def test_python313_is_rejected_before_any_installer_starts(tmp_path, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("unsupported Python must not start pip")

    with pytest.raises(RuntimeError, match=r"2026\.07.*Python 3\.12"):
        execute_setup(tmp_path, forbidden, python=(3, 13))
    assert "Python 3.13" in capsys.readouterr().out


@pytest.mark.parametrize("resident_numpy", [None, "1.26.4"])
def test_absent_or_matching_resident_numpy_does_not_require_restart(tmp_path, resident_numpy):
    def forbidden(*args, **kwargs):
        raise AssertionError("RUN_INSTALL=False must not start pip")

    execute_setup(tmp_path, forbidden, run_install=False, resident_numpy=resident_numpy)


def test_numpy_version_drift_gives_specific_non_destructive_restart_guidance(tmp_path, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("RUN_INSTALL=False must not start pip")

    with pytest.raises(RuntimeError) as error:
        execute_setup(tmp_path, forbidden, run_install=False, resident_numpy="2.0.2")
    message = str(error.value)
    assert "NumPy 2.0.2 loaded" in message
    assert "NumPy 1.26.4 is installed on disk" in message
    assert "Runtime > Restart session" in message
    assert "not Disconnect and delete runtime" in message
    assert "extraction (reuses the completed workspace)" in message
    assert "this setup cell" in message
    assert "Python 3.12" in capsys.readouterr().out


@pytest.mark.parametrize("exit_code", [0, 7])
def test_child_logs_are_streamed_and_nonzero_status_propagates(tmp_path, capsys, exit_code):
    processes, commands = [], []

    def child(command, **kwargs):
        commands.append(command)
        process = subprocess.Popen(
            [sys.executable, "-u", "-c",
             f"import sys; print('installer stdout'); print('installer stderr', file=sys.stderr); sys.exit({exit_code})"],
            **kwargs,
        )
        processes.append(process)
        return process

    if exit_code:
        with pytest.raises(subprocess.CalledProcessError) as error:
            execute_setup(tmp_path, child)
        assert error.value.returncode == exit_code
    else:
        execute_setup(tmp_path, child)
    assert processes[0].poll() == exit_code
    assert processes[0].stdout.closed
    output = capsys.readouterr().out
    assert "installer stdout" in output and "installer stderr" in output
    assert "--prefer-binary" in commands[0]
    assert "--disable-pip-version-check" in commands[0]


def test_keyboard_interrupt_terminates_then_kills_unresponsive_child(tmp_path, capsys):
    class InterruptedStream:
        closed = False

        def __iter__(self):
            yield "installing example\n"
            raise KeyboardInterrupt

        def close(self):
            self.closed = True

    class Process:
        stdout = InterruptedStream()

        def __init__(self):
            self.actions = []

        def poll(self):
            return None

        def terminate(self):
            self.actions.append("terminate")

        def kill(self):
            self.actions.append("kill")

        def wait(self, timeout=None):
            self.actions.append(("wait", timeout))
            if timeout is not None:
                raise subprocess.TimeoutExpired("pip", timeout)
            return -9

    process = Process()
    with pytest.raises(KeyboardInterrupt):
        execute_setup(tmp_path, lambda *args, **kwargs: process)
    assert process.actions == ["terminate", ("wait", 10), "kill", ("wait", None)]
    assert process.stdout.closed
    assert "pip has stopped" in capsys.readouterr().out


def test_launcher_keeps_environment_and_training_policy():
    original = notebook_cells("visiona_joint_training.ipynb")
    launcher = notebook_cells("visiona_colab_training.ipynb")
    environment = "".join(original["joint-004"]["source"])
    assert "".join(launcher["joint-004"]["source"]) == environment
    for cells in (original, launcher):
        settings = ast.parse("".join(cells["joint-002"]["source"]))
        flags = {node.targets[0].id: ast.literal_eval(node.value) for node in settings.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id.startswith("RUN_")}
        assert flags["RUN_SMOKE"] is True
        assert all(not value for name, value in flags.items() if name not in ("RUN_INSTALL", "RUN_SMOKE"))
    assert "RUN_INSTALL = False" in "".join(original["joint-002"]["source"])
    assert "RUN_INSTALL = True" in "".join(launcher["joint-002"]["source"])
