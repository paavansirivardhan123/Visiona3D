"""P11: fetch_models dry run lists everything, makes no network calls, downloads nothing."""

from __future__ import annotations

import socket
import sys
from types import SimpleNamespace

from scripts import fetch_models


def _forbid_network(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("network access attempted during dry run")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)


def test_p11_dry_run_lists_every_model_without_network(monkeypatch, capsys):
    _forbid_network(monkeypatch)

    def forbid_download(*args, **kwargs):
        raise AssertionError("download attempted without --yes")

    monkeypatch.setattr(fetch_models, "_download_hf", forbid_download)
    monkeypatch.setattr(fetch_models, "_download_ultralytics", forbid_download)

    assert fetch_models.main(["--dry-run"]) == 0
    output = capsys.readouterr().out
    for model in fetch_models.MODELS:
        assert model["id"] in output
    assert "DRY RUN" in output
    assert fetch_models.main([]) == 0
    output = capsys.readouterr().out
    for model in fetch_models.MODELS:
        assert model["id"] in output
    assert "DRY RUN" in output


def test_hf_download_reuses_immutable_revision(monkeypatch, tmp_path):
    calls = []
    def no_resolution():
        raise AssertionError("pinned revision should not resolve latest")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=no_resolution, snapshot_download=lambda **kw: calls.append(kw)))
    monkeypatch.setattr(fetch_models, "REPO_ROOT", tmp_path)
    model = {"id": "test/model", "target": "model", "revision": "a" * 40}
    fetch_models._download_hf(model)
    assert calls[0]["revision"] == "a" * 40


def test_model_manifest_records_content_identity(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr(fetch_models, "REPO_ROOT", tmp_path)
    (tmp_path / "model.pt").write_bytes(b"checkpoint fixture")
    path = tmp_path / "manifest.json"
    fetch_models.write_manifest(path, [{"id": "fixture", "target": "model.pt"}])
    first = json.loads(path.read_text())["models"][0]["sha256"]
    (tmp_path / "model.pt").write_bytes(b"changed checkpoint")
    fetch_models.write_manifest(path, [{"id": "fixture", "target": "model.pt"}])
    assert json.loads(path.read_text())["models"][0]["sha256"] != first
