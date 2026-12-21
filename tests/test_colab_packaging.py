"""Checks for the portable upload bundle's boundaries and integrity metadata."""
import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from scripts.package_colab_training import Entry, safe_name, write_bundle


@pytest.mark.parametrize("name", ["../secret", "/tmp/file", "C:/secret", "a/../b", "a//b", "a/./b", ""])
def test_rejects_unsafe_archive_names(name):
    with pytest.raises(ValueError, match="unsafe"):
        safe_name(name)


def test_parts_are_bounded_regular_files_with_hashes(tmp_path):
    entries = [Entry(f"data/{index}.bin", content=bytes([index]) * 2000) for index in range(4)]
    result = write_bundle(entries, tmp_path / "bundle", max_part_bytes=4096, reserve_bytes=0)
    assert len(result["parts"]) == 4
    for part in result["parts"]:
        path = tmp_path / "bundle" / part["name"]
        assert path.stat().st_size <= 4096
        assert part["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert part["member_count"] == 1
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
            info = archive.infolist()[0]
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
    saved = json.loads((tmp_path / "bundle/bundle_manifest.json").read_text())
    assert saved["file_count"] == 4
    assert saved["payload_bytes"] == 8000


def test_deterministic_archives_and_manifest(tmp_path):
    entries = [Entry("b.py", content=b"second"), Entry("a.py", content=b"first")]
    left = write_bundle(entries, tmp_path / "a", reserve_bytes=0)
    right = write_bundle(list(reversed(entries)), tmp_path / "b", reserve_bytes=0)
    assert left == right
    assert (tmp_path / "a/training-part-001.zip").read_bytes() == (tmp_path / "b/training-part-001.zip").read_bytes()


def test_existing_bundle_is_never_overwritten(tmp_path):
    write_bundle([Entry("a", content=b"a")], tmp_path, reserve_bytes=0)
    with pytest.raises(FileExistsError):
        write_bundle([Entry("b", content=b"b")], tmp_path, reserve_bytes=0)


def test_single_file_cannot_exceed_part_limit(tmp_path):
    with pytest.raises(ValueError, match="single input"):
        write_bundle([Entry("big", content=b"x" * 2048)], tmp_path, max_part_bytes=1024, reserve_bytes=0)


def test_duplicate_entries_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        write_bundle([Entry("a", content=b"1"), Entry("a", content=b"2")], tmp_path, reserve_bytes=0)


def test_windows_separators_are_normalized_before_writing(tmp_path):
    result = write_bundle([Entry("a\\b.txt", content=b"hello")], tmp_path, reserve_bytes=0)
    assert result["files"][0]["path"] == "a/b.txt"
    with zipfile.ZipFile(tmp_path / result["parts"][0]["name"]) as archive:
        assert archive.namelist() == ["a/b.txt"]
