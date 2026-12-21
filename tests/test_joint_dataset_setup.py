from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from notebooks.visiona_mtl import dataset_setup as S


def archive_fixture(tmp_path, entries=None):
    if entries is None:
        entries = {"10k/train/a.jpg": b"train", "10k/val/b.jpg": b"validation", "10k/test/c.jpg": b"test"}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    data = stream.getvalue()
    spec = S.ArchiveSpec("fixture.zip", "http://official.invalid/fixture.zip", len(data),
                         sum(len(v) for v in entries.values()), (("10k/train", 1), ("10k/val", 1)))
    path = tmp_path / spec.filename
    path.write_bytes(data)
    return spec, data, path


class Response(io.BytesIO):
    def __init__(self, data, *, status=200, headers=None):
        super().__init__(data)
        self.status = status
        self.headers = headers or {"Content-Length": str(len(data)), "ETag": '"v1"'}


def range_opener(data, requests, *, ignore_range=False, incorrect_range=False, changing_etag=False):
    def open_request(request, timeout):
        requests.append(request)
        headers = {"Content-Length": str(len(data)), "ETag": '"v1"'}
        if request.get_method() == "HEAD":
            return Response(b"", headers=headers)
        value = request.get_header("Range")
        if not value or ignore_range:
            return Response(data, headers=headers)
        start, _, end = value.removeprefix("bytes=").partition("-")
        start = int(start)
        end = int(end) if end else len(data) - 1
        content = data[start:end + 1]
        headers.update({"Content-Length": str(len(content)),
                        "Content-Range": f"bytes {start + int(incorrect_range)}-{end}/{len(data)}"})
        if changing_etag:
            headers["ETag"] = '"v2"'
        return Response(content, status=206, headers=headers)
    return open_request


def test_validate_archive_records_local_hash_and_crc(tmp_path):
    spec, data, path = archive_fixture(tmp_path)
    report = S.validate_archive(path, spec)
    assert report["sha256"] == hashlib.sha256(data).hexdigest()
    assert report["crc_verified"] is True
    assert report["selected_counts"] == {"10k/train": 1, "10k/val": 1}
    assert "not a publisher-authenticated" in report["sha256_provenance"]


def test_extracts_only_labeled_official_splits(tmp_path):
    spec, _, path = archive_fixture(tmp_path)
    destination = tmp_path / "raw"
    S.extract_selected(path, spec, destination)
    assert (destination / "10k/train/a.jpg").read_bytes() == b"train"
    assert (destination / "10k/val/b.jpg").is_file()
    assert not (destination / "10k/test").exists()


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/escape", "x\\escape", "a/../escape",
                                  "a//b", "a/./b", "a/NUL.jpg", "a/end.", "a/end "])
def test_rejects_windows_and_posix_archive_path_escapes(name):
    with pytest.raises(S.DatasetSetupError, match="unsafe"):
        S._safe_member(name)


def test_rejects_archive_layout_and_expansion_changes(tmp_path):
    spec, _, path = archive_fixture(tmp_path)
    with pytest.raises(S.DatasetSetupError, match="expansion"):
        S.validate_archive(path, replace(spec, expanded_bytes=1))
    with pytest.raises(S.DatasetSetupError, match="layout"):
        S.validate_archive(path, replace(spec, selected_counts=(("10k/train", 2),)))


def test_corrupt_compressed_bytes_fail_crc_validation(tmp_path):
    import struct
    spec, data, path = archive_fixture(tmp_path)
    with zipfile.ZipFile(path) as archive:
        member = archive.infolist()[0]
        offset = member.header_offset
        name_len, extra_len = struct.unpack_from("<HH", data, offset + 26)
    damaged = bytearray(data)
    damaged[offset + 30 + name_len + extra_len] ^= 0x7F
    path.write_bytes(damaged)
    with pytest.raises(S.DatasetSetupError, match="invalid ZIP|CRC"):
        S.validate_archive(path, spec)


def test_zip_symlink_is_rejected_before_extraction(tmp_path):
    import stat
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as zf:
        info = zipfile.ZipInfo("10k/train/a.jpg")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, b"outside")
    payload = stream.getvalue()
    spec = S.ArchiveSpec("unsafe.zip", "http://official.invalid/unsafe.zip", len(payload), 7,
                         (("10k/train", 1),))
    path = tmp_path / spec.filename
    path.write_bytes(payload)
    with pytest.raises(S.DatasetSetupError, match="symlink"):
        S.extract_selected(path, spec, tmp_path / "raw")
    assert not (tmp_path / "raw").exists()


def test_reuses_only_a_fully_validated_archive(tmp_path):
    spec, _, _ = archive_fixture(tmp_path)
    def no_network(*args, **kwargs):
        raise AssertionError("validated archive must be reused")
    report = S.download_archive(spec, tmp_path, opener=no_network)
    assert report["reused"] is True
    (tmp_path / spec.filename).write_bytes(b"corrupt")
    with pytest.raises(S.DatasetSetupError, match="size"):
        S.download_archive(spec, tmp_path, opener=no_network)


def seed_partial(root, spec, data, offset=20):
    target = root / spec.filename
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(data[:offset])
    state = partial.with_name(partial.name + ".json")
    state.write_text(json.dumps({"url": spec.url, "size_bytes": spec.size_bytes, "etag": '"v1"'}))
    return partial, state


def test_serial_resume_validates_exact_offset_and_final_crc(tmp_path):
    spec, data, path = archive_fixture(tmp_path)
    path.unlink()
    partial, state = seed_partial(tmp_path, spec, data)
    requests = []
    report = S.download_archive(spec, tmp_path, opener=range_opener(data, requests))
    assert requests[0].get_header("Range") == "bytes=20-"
    assert report["crc_verified"]
    assert path.read_bytes() == data
    assert not partial.exists() and not state.exists()


def test_serial_ignored_range_restarts_from_zero(tmp_path):
    spec, data, path = archive_fixture(tmp_path)
    path.unlink()
    seed_partial(tmp_path, spec, data)
    S.download_archive(spec, tmp_path, opener=range_opener(data, [], ignore_range=True))
    assert path.read_bytes() == data


def test_serial_wrong_range_never_appends(tmp_path):
    spec, data, path = archive_fixture(tmp_path)
    path.unlink()
    partial, _ = seed_partial(tmp_path, spec, data)
    with pytest.raises(S.DatasetSetupError, match="incorrect resume"):
        S.download_archive(spec, tmp_path, opener=range_opener(data, [], incorrect_range=True))
    assert partial.read_bytes() == data[:20]


def test_serial_resume_rejects_changed_content_identity(tmp_path):
    spec, data, path = archive_fixture(tmp_path)
    path.unlink()
    seed_partial(tmp_path, spec, data)
    with pytest.raises(S.DatasetSetupError, match="version changed"):
        S.download_archive(spec, tmp_path, opener=range_opener(data, [], changing_etag=True))


def test_parallel_ranges_preserve_existing_prefix_and_match_whole_archive(tmp_path):
    spec, data, path = archive_fixture(tmp_path)
    path.unlink()
    seed_partial(tmp_path, spec, data)
    requests = []
    report = S.download_archive(spec, tmp_path, opener=range_opener(data, requests), workers=4)
    assert path.read_bytes() == data
    assert report["sha256"] == hashlib.sha256(data).hexdigest()
    assert len([r for r in requests if r.get_method() == "GET"]) == 4
    assert not list(tmp_path.glob("*.part*"))


@pytest.mark.parametrize("options,match", [({"ignore_range": True}, "exact requested"),
                                           ({"incorrect_range": True}, "exact requested"),
                                           ({"changing_etag": True}, "content identity")])
def test_parallel_ranges_reject_incorrect_or_changed_responses(tmp_path, options, match):
    spec, data, path = archive_fixture(tmp_path)
    path.unlink()
    with pytest.raises(S.DatasetSetupError, match=match):
        S.download_archive(spec, tmp_path, opener=range_opener(data, [], **options), workers=4)
    assert not path.exists()


def test_parallel_resumes_chunks_after_interrupted_assembly(tmp_path):
    spec, data, path = archive_fixture(tmp_path)
    path.unlink()
    partial, state_path = seed_partial(tmp_path, spec, data)
    base = 20
    mid = base + (len(data) - base) // 2
    plan = [[base, mid - 1], [mid, len(data) - 1]]
    state_path.write_text(json.dumps({"url": spec.url, "size_bytes": len(data), "etag": '"v1"',
                                      "last_modified": None, "range_plan": plan}))
    for start, end in plan:
        (tmp_path / f"{spec.filename}.range-{start}-{end}.part").write_bytes(data[start:end + 1])
    partial.write_bytes(data[:mid])  # Assembly was interrupted; chunk files are still intact.
    requests = []
    S.download_archive(spec, tmp_path, opener=range_opener(data, requests), workers=4)
    assert path.read_bytes() == data
    assert [r.get_method() for r in requests] == ["HEAD"]


@pytest.mark.parametrize("plan", [[["bad", 12]], [[True, 12]], [[20]], [[20, 30], [32, 99]]])
def test_invalid_saved_parallel_plan_fails_clearly(tmp_path, plan):
    spec, data, path = archive_fixture(tmp_path)
    path.unlink()
    _, state_path = seed_partial(tmp_path, spec, data)
    state_path.write_text(json.dumps({"url": spec.url, "size_bytes": len(data), "etag": '"v1"',
                                      "last_modified": None, "range_plan": plan}))
    with pytest.raises(S.DatasetSetupError, match="range plan"):
        S.download_archive(spec, tmp_path, opener=range_opener(data, []), workers=4)


def test_disk_budget_keeps_six_gib_reserve_and_assembly_copy(tmp_path):
    spec, _, _ = archive_fixture(tmp_path)
    needed = 2 * spec.size_bytes + spec.expanded_bytes + S.MAX_CONVERTED_BYTES + 6 * S.GIB
    usage = lambda path: SimpleNamespace(free=needed - 1)
    with pytest.raises(S.DatasetSetupError, match="insufficient disk"):
        S.check_disk_budget(tmp_path, specs=(spec,), disk_usage=usage)
    report = S.check_disk_budget(tmp_path, specs=(spec,), disk_usage=lambda p: SimpleNamespace(free=needed))
    assert report["required_free_bytes"] == needed


def test_unrelated_files_do_not_reduce_download_budget(tmp_path):
    spec, _, _ = archive_fixture(tmp_path)
    (tmp_path / "unrelated.bin").write_bytes(b"x" * 100)
    report = S.check_disk_budget(tmp_path, specs=(spec,), disk_usage=lambda p: SimpleNamespace(free=20 * S.GIB))
    assert report["existing_bytes"] == 0


def test_bdd_train_ids_do_not_invent_missing_head_supervision():
    from notebooks.visiona_mtl import taxonomy as T
    lut = S.bdd100k_lut()
    assert lut[[0, 1, 3, 10]].tolist() == [T.SEM_ID[x] for x in ["road", "walkable_path", "wall", "sky"]]
    assert lut[255] == 255
    assert all(lut[i] == 254 for i in set(range(255)) - {0, 1, 3, 10})
    assert set(T.SUPERVISED["bdd100k"]) == {T.SEM_ID[x] for x in ["road", "walkable_path", "wall", "sky"]}


def test_bdd_conversion_record_retains_partial_supervision(tmp_path):
    import cv2
    from notebooks.visiona_mtl import convert as C
    from notebooks.visiona_mtl import taxonomy as T
    images, masks, out = (tmp_path / p for p in ("images", "masks", "out"))
    images.mkdir()
    masks.mkdir()
    cv2.imwrite(str(images / "a.jpg"), np.zeros((2, 3, 3), dtype=np.uint8))
    cv2.imwrite(str(masks / "a_train_id.png"), np.array([[0, 1, 3], [10, 13, 255]], dtype=np.uint8))
    records, _ = C.convert_png_masks("bdd100k", images, masks, out, S.bdd100k_lut(), tmp_path,
                                    mask_ext="_train_id.png", objects_labeled=False)
    assert records[0]["objects_labeled"] is False
    assert records[0]["source"] == "bdd100k"
    assert set(records[0]["supervised"]) == set(T.SUPERVISED["bdd100k"])
    assert not (set(records[0]["supervised"]) & {T.SEM_ID[x] for x in ["glass", "staircase", "door", "floor"]})
    result = cv2.imread(str(out / "sem/a.png"), cv2.IMREAD_UNCHANGED)
    if result.ndim == 3 and result.shape[-1] == 1:
        result = result[..., 0]
    assert result.tolist() == [[2, 1, 3], [7, 254, 255]]


def test_license_must_match_reviewed_use(tmp_path):
    opener = lambda request, timeout: Response(b"unexpected HTML login page")
    with pytest.raises(S.DatasetSetupError, match="license"):
        S._download_license(tmp_path / "LICENSE.txt", opener=opener)


def test_readiness_requires_completed_manifest(tmp_path):
    with pytest.raises(S.DatasetSetupError, match="manifest"):
        S.validate_bdd100k_ready(tmp_path)
    path = tmp_path / "bdd100k/dataset_manifest.json"
    path.parent.mkdir()
    archives = [{"filename": s.filename, "size_bytes": s.size_bytes, "crc_verified": True,
                 "sha256": "a" * 64} for s in S.BDD_ARCHIVES]
    path.write_text(json.dumps({"schema_version": 1, "source": "bdd100k", "archives": archives, "conversion": None}))
    with pytest.raises(S.DatasetSetupError, match="conversion is incomplete"):
        S.validate_bdd100k_ready(tmp_path)


def test_module_import_does_not_require_torch():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "-c", "import sys; import notebooks.visiona_mtl.dataset_setup; "
                             "assert 'torch' not in sys.modules; assert 'cv2' not in sys.modules"],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_malformed_official_pair_is_excluded_without_rotating_or_resizing(tmp_path):
    from PIL import Image
    from notebooks.visiona_mtl import convert as C
    raw = tmp_path / "raw"
    images, labels = raw / "10k/train", raw / "labels/train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    good, bad = "12345678-12345678", "abcdefab-abcdefab"
    for stem, shape in ((good, (3, 2)), (bad, (2, 3))):
        Image.new("RGB", shape).save(images / (stem + ".jpg"))
        Image.new("L", (3, 2)).save(labels / (stem + "_train_id.png"))
    entries = S.mismatched_bdd_pairs(raw, "train")
    assert entries == [{"stem": bad, "image_wh": [2, 3], "mask_wh": [3, 2],
                        "reason": "official image/mask dimensions differ"}]
    stems = S._validate_pair_exclusions(raw, "train", entries)
    rows, _ = C.convert_png_masks("bdd100k", images, labels, tmp_path / "out", S.bdd100k_lut(),
                                  tmp_path, mask_ext="_train_id.png", exclude_stems=stems)
    assert len(rows) == 1 and Path(rows[0]["image"]).stem == good
    assert Image.open(images / (bad + ".jpg")).size == (2, 3)
    with pytest.raises(S.DatasetSetupError, match="unique, documented"):
        S._validate_pair_exclusions(raw, "train", entries + entries)
    with pytest.raises(S.DatasetSetupError, match="dimensions changed"):
        S._validate_pair_exclusions(raw, "train", [{**entries[0], "image_wh": [1, 1]}])
