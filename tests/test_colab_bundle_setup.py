import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from scripts.colab_bundle_setup import prepare_workspace


def bundle(tmp_path, names=("notebooks/example.py",)):
    source = tmp_path / "upload"
    source.mkdir()
    archive = source / "training-part-001.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name in names:
            zf.writestr(name, b"example source")
    # Windows ZipInfo normalizes backslashes when writing. Construct the raw
    # member name explicitly so the test covers a genuinely malformed archive.
    for name in names:
        if "\\" in name:
            archive.write_bytes(archive.read_bytes().replace(name.replace("\\", "/").encode(), name.encode()))
    manifest = {"schema_version": 1, "total_uncompressed_bytes": 14 * len(names),
        "parts": [{"file_name": archive.name, "size_bytes": archive.stat().st_size,
                   "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "member_count": len(names)}]}
    (source / "bundle_manifest.json").write_text(json.dumps(manifest))
    return source


def test_extracts_checked_bytes_and_reuses_only_matching_workspace(tmp_path):
    source = bundle(tmp_path)
    target = tmp_path / "runtime"
    assert prepare_workspace(source, target, reserve_bytes=0) == target
    assert (target / "notebooks/example.py").read_bytes() == b"example source"
    assert prepare_workspace(source, target, reserve_bytes=0) == target
    path = source / "bundle_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["different_bundle"] = True
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="different bundle"):
        prepare_workspace(source, target, reserve_bytes=0)


@pytest.mark.parametrize("name", ["../outside.py", "/outside.py", "C:/outside.py", "a\\outside.py"])
def test_rejects_archive_path_escapes(tmp_path, name):
    source = bundle(tmp_path, (name,))
    with pytest.raises(ValueError, match="Unsafe"):
        prepare_workspace(source, tmp_path / "runtime", reserve_bytes=0)
    assert not (tmp_path / "outside.py").exists()


def test_refuses_partial_upload_or_checksum_change(tmp_path):
    source = bundle(tmp_path)
    archive = source / "training-part-001.zip"
    original = archive.read_bytes()
    archive.write_bytes(original[:-1])
    with pytest.raises(ValueError, match="incomplete upload"):
        prepare_workspace(source, tmp_path / "runtime", reserve_bytes=0)
    archive.write_bytes(b"x" + original[1:])
    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare_workspace(source, tmp_path / "runtime", reserve_bytes=0)


def test_refuses_to_overwrite_unrelated_workspace(tmp_path):
    source = bundle(tmp_path)
    target = tmp_path / "runtime"
    target.mkdir()
    (target / "user.py").write_text("keep")
    with pytest.raises(ValueError, match="not empty"):
        prepare_workspace(source, target, reserve_bytes=0)
    assert (target / "user.py").read_text() == "keep"
