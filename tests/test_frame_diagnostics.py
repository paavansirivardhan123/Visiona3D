"""Decision evidence must be bounded, independent, and tied to the input."""
import json
import hashlib
import time
from types import SimpleNamespace

import numpy as np

from live.diagnostics import FrameDiagnostics


def _record(recorder, index, guidance):
    recorder.record(frame_index=index, source_time_s=index / 25, guidance=guidance,
                    process_ms=100, capture_age_ms=120, statuses={"seg": "OK"})


def test_diagnostics_report_truncation_instead_of_claiming_complete_history():
    recorder = FrameDiagnostics(capacity=2)
    guidance = SimpleNamespace(decision="STOP_UNCLEAR", heading_deg=0,
                               nearest_obstacle={"distance_nominal_m": float("inf")}, reasons=["unknown"])
    for index in (1, 2, 3):
        _record(recorder, index, guidance)
    snapshot = recorder.snapshot()
    assert snapshot["frame_record_count"] == 3 and snapshot["frame_records_truncated"]
    assert [item["frame_index"] for item in snapshot["frame_records"]] == [2, 3]
    assert snapshot["frame_records"][0]["nearest"]["distance_nominal_m"] is None
    json.dumps(snapshot, allow_nan=False)


def test_diagnostics_do_not_alias_mutable_guidance_or_snapshots():
    recorder = FrameDiagnostics()
    guidance = SimpleNamespace(decision="GUIDE", heading_deg=10,
                               nearest_obstacle={"distance_nominal_m": np.float32(2)}, reasons=["clear"])
    _record(recorder, 1, guidance)
    guidance.nearest_obstacle["distance_nominal_m"] = 99
    guidance.reasons.append("changed")
    first = recorder.snapshot()
    first["frame_records"][0]["nearest"]["distance_nominal_m"] = 88
    original = recorder.snapshot()["frame_records"][0]
    assert original["nearest"]["distance_nominal_m"] == 2
    assert original["reasons"] == ["clear"]


def test_live_recording_binds_actual_source_and_preserves_processed_decision(monkeypatch, tmp_path):
    from live.runner import LiveRunner, LiveConfig
    from live.source import SourceInfo
    from perception.fakes import FakeSegBackend, FakeDepthBackend, FakeDetector

    source = tmp_path / "source.avi"
    source.write_bytes(b"synthetic source identity; decoder is replaced")
    monkeypatch.setattr(LiveRunner, "_open_source", lambda _: SourceInfo(str(source), False, 160, 120, 25, 1))
    def backends(runner):
        kw = dict(K=runner.K, H=120, W=160, h=1.4, pitch_deg=15)
        return FakeSegBackend(**kw), FakeDepthBackend(**kw), FakeDetector(**kw)
    monkeypatch.setattr(LiveRunner, "_build_backends", backends)
    runner = LiveRunner(LiveConfig(source=str(source), demo=True, hfov_deg=45, record_frames=True,
                                   speech=False, voice=False, enable_db=False, max_frame_age_s=5))
    try:
        runner._process_and_publish(1, time.monotonic(), np.zeros((120, 160, 3), np.uint8))
        summary = runner.summary()
        assert summary["recorded_source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert summary["frame_record_count"] == summary["processed"] == 1
        record = summary["frame_records"][0]
        assert record["decision"] == runner._result.guidance.decision
        assert record["source_time_s"] == 1 / 25
        assert record["capture_age_ms"] >= 0
        json.dumps(summary, allow_nan=False)
    finally:
        runner._close()
