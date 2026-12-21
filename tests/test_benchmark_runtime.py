"""Offline benchmark evidence must be complete and tied to its inputs."""
import json

import pytest

from scripts import benchmark_runtime as benchmark


def _fixture(monkeypatch, tmp_path, *, processed=3, errors=None, counts=None):
    source = tmp_path / "clip.avi"
    source.write_bytes(b"local prerecorded test input")
    output = tmp_path / "result.json"
    seen = []
    class Runner:
        def __init__(self, config):
            seen.append(config)
        def run(self):
            return {"processed": processed, "errors": errors or [],
                    "perception_status_counts": counts if counts is not None else {f"{stage}:OK": 3 for stage in ("seg", "depth", "detector")},
                    "warmup": {"iterations": 2}, "stage_latency": {"perception.total": {"count": processed}}}
    monkeypatch.setattr(benchmark, "LiveRunner", Runner)
    monkeypatch.setattr(benchmark, "_model_hashes", lambda config: {"seg": "weights-digest"})
    monkeypatch.setattr(benchmark, "_environment", lambda: {"test": True})
    args = ["--source", str(source), "--demo", "--hfov", "45", "--frames", "3", "--out", str(output)]
    return args, source, output, seen


def test_benchmark_keeps_warmup_separate_and_disables_optional_outputs(monkeypatch, tmp_path):
    args, source, output, seen = _fixture(monkeypatch, tmp_path)
    assert benchmark.main(args + ["--parallel-inference", "--cpu-threads", "2"]) == 0
    report = json.loads(output.read_text())
    assert report["complete"]
    assert report["provenance"]["source_sha256"] == benchmark.sha256_file(source)
    assert report["provenance"]["model_hashes"] == {"seg": "weights-digest"}
    config = seen[0]
    assert config.parallel_inference and config.cpu_threads == 2 and config.warmup_frames == 2
    assert config.headless and not config.realtime and not config.loop
    assert not any((config.enable_db, config.speech, config.voice, config.voice_agent, config.speak_objects))
    assert config.out_video is None and config.map_png is None
    assert report["summary"]["warmup"]["iterations"] == 2


@pytest.mark.parametrize("kwargs,reason", [
    ({"processed": 2}, "insufficient frames"),
    ({"errors": ["bad model"]}, "runtime errors"),
    ({"counts": {"seg:OK": 3, "depth:OK": 3, "detector:error": 3}}, "detector"),
    ({"counts": {}}, "seg"),
])
def test_incomplete_or_failed_runs_are_not_reported_successful(monkeypatch, tmp_path, kwargs, reason):
    args, _, output, _ = _fixture(monkeypatch, tmp_path, **kwargs)
    assert benchmark.main(args) == 1
    report = json.loads(output.read_text())
    assert not report["complete"]
    assert any(reason in item for item in report["problems"])


def test_camera_indices_rejected_before_runner_construction(monkeypatch, tmp_path):
    args, _, _, seen = _fixture(monkeypatch, tmp_path)
    args[1] = "0"
    assert benchmark.main(args) == 2
    assert not seen


def test_uncalibrated_benchmark_requires_explicit_demo(monkeypatch, tmp_path):
    args, _, _, seen = _fixture(monkeypatch, tmp_path)
    args.remove("--demo")
    assert benchmark.main(args) == 2
    assert not seen


def test_output_cannot_replace_input_video(monkeypatch, tmp_path):
    args, source, _, _ = _fixture(monkeypatch, tmp_path)
    args[-1] = str(source)
    original = source.read_bytes()
    assert benchmark.main(args) == 2
    assert source.read_bytes() == original
