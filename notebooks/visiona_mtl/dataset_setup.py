"""Prepare the official BDD100K semantic subset without changing runtime models.

Network, archive validation, and extraction use the standard library.  OpenCV and
NumPy are imported only when semantic masks are converted.  SHA-256 values in the
manifest describe downloaded bytes; they are not publisher signatures.
"""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import time
from threading import Lock
from typing import Callable
from urllib.request import Request, urlopen
import zipfile
import zlib


GIB = 1024 ** 3
DEFAULT_RESERVE_BYTES = 6 * GIB
MAX_CONVERTED_BYTES = 160 * 1024 ** 2
PROVENANCE_URL = "http://bdd-data.berkeley.edu/download.html"
LICENSE_URL = "http://128.32.162.150/bdd100k/LICENSE.txt"
LABEL_DEFINITIONS_URL = "https://github.com/bdd100k/bdd100k/blob/master/bdd100k/label/label.py"
LICENSE_REFERENCE_URL = "https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst"
PAPER_URL = "https://arxiv.org/abs/1805.04687"
HTTP_NOTICE = (
    "The currently accessible official Berkeley download page links to HTTP archives. "
    "Transport is not authenticated. Recorded SHA-256 hashes identify local downloads "
    "and do not establish publisher authenticity."
)


@dataclass(frozen=True)
class ArchiveSpec:
    filename: str
    url: str
    size_bytes: int
    expanded_bytes: int
    selected_counts: tuple[tuple[str, int], ...]


BDD_ARCHIVES = (
    ArchiveSpec(
        "bdd100k_images_10k.zip",
        "http://128.32.162.150/bdd100k/bdd100k_images_10k.zip",
        1_103_797_977,
        1_124_992_026,
        (("10k/train", 7000), ("10k/val", 1000)),
    ),
    ArchiveSpec(
        "bdd100k_seg_maps.zip",
        "http://128.32.162.150/bdd100k/bdd100k_seg_maps.zip",
        167_867_229,
        182_656_186,
        (("labels/train", 7000), ("labels/val", 1000)),
    ),
)


class DatasetSetupError(ValueError):
    """Dataset bytes, layout, or preparation state did not satisfy the contract."""


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if path.is_symlink() or tmp.is_symlink():
        raise DatasetSetupError(f"refusing a symlink output: {path}")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(value, fh, indent=2, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member(name: str) -> PurePosixPath:
    if not name or "\\" in name or "\x00" in name or ":" in name:
        raise DatasetSetupError(f"unsafe archive member: {name!r}")
    path = PurePosixPath(name)
    parts = name.rstrip("/").split("/")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}
    if path.is_absolute() or any(p in ("", ".", "..") or p.endswith((".", " "))
                                 or p.split(".", 1)[0].upper() in reserved for p in parts):
        raise DatasetSetupError(f"unsafe archive member: {name!r}")
    return path


def _selected(name: str, spec: ArchiveSpec) -> str | None:
    path = PurePosixPath(name)
    if len(path.parts) != 3:
        return None
    parent = "/".join(path.parts[:2])
    if parent not in dict(spec.selected_counts):
        return None
    if parent.startswith("10k/") and path.suffix.lower() == ".jpg":
        return parent
    if parent.startswith("labels/") and path.name.endswith("_train_id.png"):
        return parent
    return None


def validate_archive(path: Path, spec: ArchiveSpec, *, crc: bool = True) -> dict:
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size != spec.size_bytes:
        raise DatasetSetupError(f"archive size differs from the reviewed release: {path}")
    counts = {key: 0 for key, _ in spec.selected_counts}
    expanded = 0
    selected_bytes = 0
    seen: set[str] = set()
    try:
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                _safe_member(member.filename)
                canonical = member.filename.rstrip("/").casefold()
                if canonical in seen:
                    raise DatasetSetupError(f"duplicate archive member: {member.filename}")
                seen.add(canonical)
                mode = member.external_attr >> 16
                if stat.S_ISLNK(mode) or member.flag_bits & 1:
                    raise DatasetSetupError("symlink or encrypted archive entry is not supported")
                if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise DatasetSetupError("unsupported archive compression method")
                expanded += member.file_size
                if expanded > spec.expanded_bytes:
                    raise DatasetSetupError("archive expansion exceeds the reviewed release")
                selected = _selected(member.filename, spec)
                if selected is not None and not member.is_dir():
                    counts[selected] += 1
                    selected_bytes += member.file_size
            if expanded != spec.expanded_bytes or counts != dict(spec.selected_counts):
                raise DatasetSetupError(f"archive layout differs from the reviewed release: {counts}")
            if crc:
                bad = archive.testzip()
                if bad is not None:
                    raise DatasetSetupError(f"archive CRC failed: {bad}")
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, zlib.error) as exc:
        raise DatasetSetupError(f"invalid ZIP archive {path.name}: {exc}") from exc
    return {"filename": spec.filename, "url": spec.url, "size_bytes": spec.size_bytes,
            "expanded_bytes": expanded, "selected_bytes": selected_bytes,
            "selected_counts": counts, "sha256": sha256_file(path), "crc_verified": bool(crc),
            "sha256_provenance": "computed locally; not a publisher-authenticated checksum"}


def _header(response, name: str) -> str | None:
    return response.headers.get(name)


def _download_ranges(spec, target, partial, state_path, state, *, opener, workers, progress, retries, timeout):
    """Bounded independent ranges keep network waiting out of the critical path.

    Chunk files remain resumable. The contiguous prefix is retained unchanged
    until all chunks arrive; interrupted assembly is truncated to that prefix on
    the next run, then rebuilt from the still present validated range files.
    """
    with opener(Request(spec.url, method="HEAD"), timeout=timeout) as response:
        size = _header(response, "Content-Length")
        if size is None or not size.isdigit() or int(size) != spec.size_bytes:
            raise DatasetSetupError("archive HEAD size differs from the reviewed release")
        etag, modified = _header(response, "ETag"), _header(response, "Last-Modified")
    old_plan = state.get("range_plan")
    if old_plan:
        if (state.get("etag") != etag or state.get("last_modified") != modified or
                not isinstance(old_plan, list)):
            raise DatasetSetupError("archive version changed while resuming range chunks")
        if (not 1 <= len(old_plan) <= 4 or
                any(not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                    any(isinstance(n, bool) or not isinstance(n, int) for n in pair) for pair in old_plan)):
            raise DatasetSetupError("invalid saved range plan")
        plan = [tuple(pair) for pair in old_plan]
        base = plan[0][0]
        if (base < 0 or any(a > b for a, b in plan) or plan[-1][1] != spec.size_bytes - 1 or
                any(plan[i][1] + 1 != plan[i + 1][0] for i in range(len(plan) - 1))):
            raise DatasetSetupError("invalid saved range plan")
        if not partial.is_file() or partial.stat().st_size < base:
            raise DatasetSetupError("saved range prefix is missing")
        with partial.open("r+b") as fh:
            fh.truncate(base)
    else:
        base = partial.stat().st_size if partial.exists() else 0
        if base > spec.size_bytes:
            raise DatasetSetupError("partial archive exceeds expected size")
        if base == spec.size_bytes:
            result = validate_archive(partial, spec)
            os.replace(partial, target)
            state_path.unlink(missing_ok=True)
            return {**result, "reused": False}
        if base and ((state.get("etag") and state["etag"] != etag) or
                     (state.get("last_modified") and state["last_modified"] != modified)):
            raise DatasetSetupError("archive version changed while resuming the contiguous prefix")
        width = (spec.size_bytes - base + workers - 1) // workers
        plan = [(start, min(start + width, spec.size_bytes) - 1)
                for start in range(base, spec.size_bytes, width)]
        state = {"url": spec.url, "size_bytes": spec.size_bytes, "etag": etag,
                 "last_modified": modified, "range_plan": plan}
        partial.touch(exist_ok=True)
        _atomic_json(state_path, state)
    paths = [target.with_name(f"{target.name}.range-{start}-{end}.part") for start, end in plan]
    totals = []
    for (start, end), path in zip(plan, paths):
        if path.is_symlink():
            raise DatasetSetupError("refusing a symlink range output")
        existing = path.stat().st_size if path.exists() else 0
        if existing > end - start + 1:
            raise DatasetSetupError("saved range exceeds its expected size")
        totals.append(existing)
    lock = Lock()

    def fetch(index):
        start, end = plan[index]
        path = paths[index]
        expected = end - start + 1
        error = None
        for attempt in range(retries):
            have = path.stat().st_size if path.exists() else 0
            if have == expected:
                return
            headers = {"Range": f"bytes={start + have}-{end}", "Accept-Encoding": "identity",
                       "User-Agent": "Visiona3D-dataset-preparation/1.0"}
            if etag or modified:
                headers["If-Range"] = etag or modified
            try:
                with opener(Request(spec.url, headers=headers), timeout=timeout) as response:
                    status = response.status if hasattr(response, "status") else response.getcode()
                    if status != 206 or _header(response, "Content-Range") != f"bytes {start + have}-{end}/{spec.size_bytes}":
                        raise DatasetSetupError("server did not return the exact requested parallel range")
                    if (_header(response, "Content-Length") != str(expected - have) or
                            _header(response, "ETag") != etag or _header(response, "Last-Modified") != modified):
                        raise DatasetSetupError("parallel range length or content identity changed")
                    with path.open("ab") as output:
                        while have < expected:
                            chunk = response.read(min(1024 * 1024, expected - have))
                            if not chunk:
                                raise OSError("parallel range ended before Content-Length")
                            if len(chunk) > expected - have:
                                raise DatasetSetupError("parallel range exceeded its reviewed size")
                            output.write(chunk)
                            have += len(chunk)
                            with lock:
                                totals[index] = have
                                if progress is not None:
                                    progress(spec.filename, base + sum(totals), spec.size_bytes)
                        if response.read(1):
                            raise DatasetSetupError("parallel range exceeded Content-Length")
                        output.flush()
                        os.fsync(output.fileno())
                return
            except DatasetSetupError:
                raise
            except (OSError, IncompleteRead) as exc:
                error = exc
                if attempt + 1 < retries:
                    time.sleep(min(attempt + 1, 3))
        raise DatasetSetupError(f"range download failed after {retries} attempts: {error}")

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bdd-range") as executor:
        list(executor.map(fetch, range(len(plan))))
    with partial.open("r+b") as output:
        for (start, end), path in zip(plan, paths):
            output.seek(start)
            with path.open("rb") as source:
                shutil.copyfileobj(source, output, length=1024 * 1024)
        output.truncate(spec.size_bytes)
        output.flush()
        os.fsync(output.fileno())
    result = validate_archive(partial, spec)
    os.replace(partial, target)
    for path in paths:
        path.unlink()
    state_path.unlink(missing_ok=True)
    return {**result, "reused": False}


def download_archive(spec: ArchiveSpec, directory: Path, *, opener=urlopen,
                     progress: Callable[[str, int, int], None] | None = None,
                     retries: int = 3, timeout: float = 30.0, workers: int = 1) -> dict:
    """Download with bounded reads, validated resume ranges, and complete ZIP CRCs."""
    directory = Path(directory)
    if directory.is_symlink():
        raise DatasetSetupError("refusing a symlink archive directory")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / spec.filename
    if target.exists():
        return {**validate_archive(target, spec), "reused": True}
    partial = target.with_name(target.name + ".part")
    state_path = partial.with_name(partial.name + ".json")
    if partial.is_symlink() or state_path.is_symlink():
        raise DatasetSetupError("refusing a symlink download output")
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 1:
        raise DatasetSetupError("retries must be a positive integer")
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 4:
        raise DatasetSetupError("download workers must be an integer between 1 and 4")
    binding = {"url": spec.url, "size_bytes": spec.size_bytes}
    state = None
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    if not isinstance(state, dict) or any(state.get(k) != v for k, v in binding.items()):
        if partial.exists():
            partial.unlink()
        state = dict(binding)
    _atomic_json(state_path, state)
    if workers > 1 or state.get("range_plan"):
        return _download_ranges(spec, target, partial, state_path, state, opener=opener,
                                workers=workers, progress=progress, retries=retries, timeout=timeout)
    last_error = None
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > spec.size_bytes:
            partial.unlink()
            offset = 0
        if offset == spec.size_bytes:
            try:
                result = validate_archive(partial, spec)
            except DatasetSetupError:
                partial.unlink()
                offset = 0
            else:
                os.replace(partial, target)
                state_path.unlink(missing_ok=True)
                return {**result, "reused": False}
        headers = {"User-Agent": "Visiona3D-dataset-preparation/1.0", "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            validator = state.get("etag") or state.get("last_modified")
            if validator:
                headers["If-Range"] = validator
        try:
            with opener(Request(spec.url, headers=headers), timeout=timeout) as response:
                status = response.status if hasattr(response, "status") else response.getcode()
                if status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                         _header(response, "Content-Range") or "")
                    if (match is None or tuple(map(int, match.groups())) !=
                            (offset, spec.size_bytes - 1, spec.size_bytes)):
                        raise DatasetSetupError("server returned an incorrect resume byte range")
                elif status == 200:
                    offset = 0  # A server may ignore Range or replace an If-Range version.
                else:
                    raise DatasetSetupError(f"unexpected download status: HTTP {status}")
                expected = spec.size_bytes - offset
                length = _header(response, "Content-Length")
                if length is None or not length.isdigit() or int(length) != expected:
                    raise DatasetSetupError("download Content-Length differs from the reviewed release")
                etag, modified = _header(response, "ETag"), _header(response, "Last-Modified")
                if offset and ((state.get("etag") and etag != state["etag"]) or
                               (not state.get("etag") and state.get("last_modified") and
                                modified != state["last_modified"])):
                    raise DatasetSetupError("archive version changed while resuming")
                state = {**binding, "etag": etag, "last_modified": modified}
                _atomic_json(state_path, state)
                with partial.open("ab" if offset else "wb") as fh:
                    downloaded = offset
                    while downloaded < spec.size_bytes:
                        chunk = response.read(min(1024 * 1024, spec.size_bytes - downloaded))
                        if not chunk:
                            raise OSError("download ended before its declared Content-Length")
                        if len(chunk) > spec.size_bytes - downloaded:
                            raise DatasetSetupError("download exceeded the reviewed archive size")
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if progress is not None:
                            progress(spec.filename, downloaded, spec.size_bytes)
                    if response.read(1):
                        raise DatasetSetupError("download exceeded the reviewed archive size")
                    fh.flush()
                    os.fsync(fh.fileno())
            result = validate_archive(partial, spec)
            os.replace(partial, target)
            state_path.unlink(missing_ok=True)
            return {**result, "reused": False}
        except DatasetSetupError:
            raise
        except (OSError, IncompleteRead) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(attempt + 1, 3))
    raise DatasetSetupError(f"download failed after {retries} attempts: {last_error}")


def check_disk_budget(root: Path, *, reserve_bytes: int = DEFAULT_RESERVE_BYTES,
                      specs=BDD_ARCHIVES, disk_usage=shutil.disk_usage) -> dict:
    """Budget conservatively for archives, their full expansion, converted masks, and reserve."""
    root = Path(root)
    existing = root
    while not existing.exists():
        if existing == existing.parent:
            raise DatasetSetupError("no existing parent for the dataset directory")
        existing = existing.parent
    if isinstance(reserve_bytes, bool) or not isinstance(reserve_bytes, int) or reserve_bytes < 0:
        raise DatasetSetupError("reserve_bytes must be a nonnegative integer")
    # Credit only managed paths, never unrelated files under a chosen root.
    # Existing archives are reusable; raw files are replaced one at a time.
    credit = 0
    for spec in specs:
        for suffix in ("", ".part"):
            path = root / "archives" / (spec.filename + suffix)
            if path.is_file() and not path.is_symlink():
                credit += min(path.stat().st_size, spec.size_bytes)
                break
    raw = root / "raw"
    if raw.is_dir() and not raw.is_symlink():
        for spec in specs:
            for prefix, _ in spec.selected_counts:
                for path in (raw / prefix).glob("*"):
                    if path.is_file() and not path.is_symlink() and _selected(prefix + "/" + path.name, spec):
                        credit += path.stat().st_size
    # During assembly a range download briefly keeps both the chunks and archive.
    total = sum(s.size_bytes + s.expanded_bytes for s in specs) + MAX_CONVERTED_BYTES + max(s.size_bytes for s in specs)
    required = max(0, total - min(credit, total)) + reserve_bytes
    free = disk_usage(existing).free
    if free < required:
        raise DatasetSetupError(f"insufficient disk space: need {required} free bytes, have {free}")
    return {"free_bytes_before": free, "required_free_bytes": required,
            "reserve_bytes": reserve_bytes, "budget_bytes": total, "existing_bytes": credit}


def extract_selected(path: Path, spec: ArchiveSpec, destination: Path) -> dict:
    """Extract only labeled train/validation pairs, refusing links and path escapes."""
    metadata = validate_archive(path, spec)
    destination = Path(destination)
    if destination.is_symlink():
        raise DatasetSetupError("refusing a symlink extraction directory")
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir() or _selected(member.filename, spec) is None:
                continue
            relative = _safe_member(member.filename)
            target = destination.joinpath(*relative.parts)
            if target.is_symlink() or destination not in target.resolve().parents:
                raise DatasetSetupError(f"unsafe extraction destination: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            # Never trust equal file sizes: extract again from the checked CRC.
            tmp = target.with_name(target.name + ".tmp")
            if tmp.is_symlink():
                raise DatasetSetupError(f"unsafe extraction temporary file: {tmp}")
            try:
                with archive.open(member) as source, tmp.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                if tmp.stat().st_size != member.file_size:
                    raise DatasetSetupError(f"incomplete extraction: {member.filename}")
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
            extracted += 1
    return {**metadata, "extracted_files": extracted}


def _download_license(path: Path, *, opener=urlopen) -> dict:
    with opener(Request(LICENSE_URL, headers={"User-Agent": "Visiona3D-dataset-preparation/1.0"}),
                timeout=30) as response:
        content = response.read(32_769)
    if len(content) > 32_768 or b"The Regents of the University of California" not in content:
        raise DatasetSetupError("downloaded BDD100K license is missing or unexpected")
    if b"educational, research, and not-for-profit purposes" not in content:
        raise DatasetSetupError("downloaded BDD100K license terms differ from the reviewed license")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise DatasetSetupError("refusing a symlink license output")
    path.write_bytes(content)
    return {"url": LICENSE_URL, "reference_url": LICENSE_REFERENCE_URL,
            "sha256": hashlib.sha256(content).hexdigest(), "file": path.name,
            "use": "educational, research, and not-for-profit; retain the copyright and license notice"}


def bdd100k_lut():
    """The semantic subset supervises road, sidewalk/path, wall, and sky only."""
    import numpy as np
    from . import taxonomy as T
    lut = np.full(256, T.OTHER_LABELED, dtype=np.uint8)
    for source, name in ((0, "road"), (1, "walkable_path"), (3, "wall"), (10, "sky")):
        lut[source] = T.SEM_ID[name]
    lut[255] = T.IGNORE
    return lut


def mismatched_bdd_pairs(raw_root: Path, split: str) -> list[dict]:
    """Record malformed official pairs without guessing a rotation or resize."""
    from PIL import Image
    rows = []
    for path in sorted((Path(raw_root) / "10k" / split).glob("*.jpg")):
        mask_path = Path(raw_root) / "labels" / split / (path.stem + "_train_id.png")
        with Image.open(path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                rows.append({"stem": path.stem, "image_wh": list(image.size), "mask_wh": list(mask.size),
                             "reason": "official image/mask dimensions differ"})
    return rows


def _validate_pair_exclusions(raw_root: Path, split: str, entries) -> set[str]:
    from PIL import Image
    if not isinstance(entries, list):
        raise DatasetSetupError("BDD100K pair exclusions must be a list")
    stems = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("stem"), str):
            raise DatasetSetupError("BDD100K pair exclusion has no valid image identity")
        stem = entry["stem"]
        dims = (entry.get("image_wh"), entry.get("mask_wh"))
        if (re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{8}", stem) is None or stem in stems or
                entry.get("reason") != "official image/mask dimensions differ" or
                any(not isinstance(d, list) or len(d) != 2 or
                    any(type(n) is not int or n <= 0 for n in d) for d in dims) or dims[0] == dims[1]):
            raise DatasetSetupError("BDD100K pair exclusion lacks a unique, documented shape mismatch")
        try:
            with Image.open(Path(raw_root) / "10k" / split / (stem + ".jpg")) as image:
                image_wh = list(image.size)
            with Image.open(Path(raw_root) / "labels" / split / (stem + "_train_id.png")) as mask:
                mask_wh = list(mask.size)
        except OSError as exc:
            raise DatasetSetupError("BDD100K excluded pair is missing or unreadable") from exc
        if (image_wh, mask_wh) != dims:
            raise DatasetSetupError("BDD100K excluded pair dimensions changed")
        stems.add(stem)
    return stems


def convert_bdd100k(raw_root: Path, output_root: Path, *, base: Path) -> dict:
    from . import convert as C
    from . import taxonomy as T
    raw_root, output_root, base = Path(raw_root), Path(output_root), Path(base)
    if raw_root.is_symlink() or output_root.is_symlink() or output_root.parent.is_symlink():
        raise DatasetSetupError("refusing a symlink conversion directory")
    expected_supervision = sorted(T.SEM_ID[n] for n in ("road", "walkable_path", "wall", "sky"))
    if sorted(T.SUPERVISED.get("bdd100k", [])) != expected_supervision:
        raise DatasetSetupError("BDD100K taxonomy must supervise only road, path, wall, and sky")
    result = {}
    split_stems = []
    for split, expected in (("train", 7000), ("val", 1000)):
        image_dir = raw_root / "10k" / split
        mask_dir = raw_root / "labels" / split
        images = {p.stem for p in image_dir.glob("*.jpg")}
        masks = {p.name.removesuffix("_train_id.png") for p in mask_dir.glob("*_train_id.png")}
        if len(images) != expected or images != masks:
            raise DatasetSetupError(f"BDD100K {split} requires {expected} exactly matched image/mask pairs")
        split_stems.append(images)
    if split_stems[0] & split_stems[1]:
        raise DatasetSetupError("BDD100K train and validation contain overlapping image identifiers")
    for split, expected in (("train", 7000), ("val", 1000)):
        out = output_root / split
        if out.is_symlink() or (out / "sem").is_symlink():
            raise DatasetSetupError("refusing a symlink converted split directory")
        excluded_pairs = mismatched_bdd_pairs(raw_root, split)
        excluded_stems = {row["stem"] for row in excluded_pairs}
        if len(excluded_stems) >= expected:
            raise DatasetSetupError(f"BDD100K {split} has no correctly aligned image/mask pairs")
        records, counts = C.convert_png_masks(
            "bdd100k", raw_root / "10k" / split, raw_root / "labels" / split,
            out, bdd100k_lut(), base, image_ext=(".jpg",), mask_ext="_train_id.png",
            objects_labeled=False, exclude_stems=excluded_stems,
        )
        for record in records:
            record["official_split"] = split
            record["note"] = ("BDD100K semantic train IDs; only road, sidewalk/path, wall, and sky supervised; "
                              "object detection annotations are absent; other heads are unknown")
        coverage = out / "coverage.jsonl"
        temporary_coverage = coverage.with_name(coverage.name + ".tmp")
        if coverage.is_symlink() or temporary_coverage.is_symlink():
            raise DatasetSetupError("refusing a symlink coverage output")
        C.write_coverage(temporary_coverage, records)
        os.replace(temporary_coverage, coverage)
        result[split] = {"records": len(records), "coverage": os.path.relpath(coverage, base).replace("\\", "/"),
                         "coverage_sha256": sha256_file(coverage), "pixel_counts": counts.tolist(),
                         "supervised": expected_supervision, "objects_labeled": False,
                         "official_pairs": expected, "excluded_pairs": excluded_pairs}
    return result


def validate_bdd100k_ready(data_root: Path) -> dict:
    """Verify completed preparation before a workflow consumes BDD coverage.

    This checks coverage hashes, official split counts, partial supervision, and
    the presence and containment of every referenced pair. It deliberately does
    not decode all 8,000 masks or reread the large archive on every training run.
    """
    data_root = Path(data_root).resolve()
    manifest_path = data_root / "bdd100k" / "dataset_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetSetupError("BDD100K preparation manifest is missing or invalid; run prepare_joint_datasets.py") from exc
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or
            manifest.get("schema_version") != 1 or manifest.get("source") != "bdd100k"):
        raise DatasetSetupError("BDD100K preparation manifest has an unsupported schema")
    archives = manifest.get("archives")
    if not isinstance(archives, list) or len(archives) != len(BDD_ARCHIVES):
        raise DatasetSetupError("BDD100K manifest does not record both reviewed archives")
    for info, spec in zip(archives, BDD_ARCHIVES):
        if (not isinstance(info, dict) or info.get("filename") != spec.filename or
                info.get("size_bytes") != spec.size_bytes or info.get("crc_verified") is not True or
                not isinstance(info.get("sha256"), str) or
                re.fullmatch(r"[0-9a-f]{64}", info["sha256"]) is None):
            raise DatasetSetupError("BDD100K manifest is missing complete archive validation")
    from . import taxonomy as T
    supervised = sorted(T.SEM_ID[n] for n in ("road", "walkable_path", "wall", "sky"))

    def matches_supervised(value):
        return isinstance(value, list) and all(type(v) is int for v in value) and sorted(value) == supervised

    conversion = manifest.get("conversion")
    if not isinstance(conversion, dict) or set(conversion) != {"train", "val"}:
        raise DatasetSetupError("BDD100K semantic conversion is incomplete")
    license_info = manifest.get("license")
    license_path = data_root / "bdd100k" / "LICENSE.txt"
    if (not isinstance(license_info, dict) or license_info.get("file") != "LICENSE.txt" or
            not license_path.is_file() or sha256_file(license_path) != license_info.get("sha256")):
        raise DatasetSetupError("BDD100K license notice is missing or changed")
    all_images = set()
    for split, expected_count in (("train", 7000), ("val", 1000)):
        info = conversion[split]
        expected_coverage = f"_converted/bdd100k/{split}/coverage.jsonl"
        if not isinstance(info, dict):
            raise DatasetSetupError(f"BDD100K {split} conversion metadata is invalid")
        raw_root = data_root / "bdd100k" / "raw"
        excluded_stems = _validate_pair_exclusions(raw_root, split, info.get("excluded_pairs", []))
        usable_count = expected_count - len(excluded_stems)
        if (usable_count <= 0 or info.get("records") != usable_count or
                info.get("coverage") != expected_coverage or info.get("objects_labeled") is not False or
                not matches_supervised(info.get("supervised"))):
            raise DatasetSetupError(f"BDD100K {split} metadata differs from the official split contract")
        coverage = data_root / expected_coverage
        expected_hash = info.get("coverage_sha256")
        if (not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None or
                not coverage.is_file() or sha256_file(coverage) != expected_hash):
            raise DatasetSetupError(f"BDD100K {split} coverage is missing, interrupted, or changed")
        count = 0
        image_dir = (data_root / "bdd100k" / "raw" / "10k" / split).resolve()
        mask_dir = (data_root / "_converted" / "bdd100k" / split / "sem").resolve()
        try:
            with coverage.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    count += 1
                    record = json.loads(line)
                    if (not isinstance(record, dict) or record.get("source") != "bdd100k" or
                            record.get("official_split") != split or record.get("objects_labeled") is not False or
                            not matches_supervised(record.get("supervised"))):
                        raise DatasetSetupError(f"BDD100K {split} contains invalid partial-supervision records")
                    image = (data_root / record["image"]).resolve()
                    mask = (data_root / record["sem_mask"]).resolve()
                    if (image.parent != image_dir or mask.parent != mask_dir or image.suffix != ".jpg" or
                            mask.suffix != ".png" or image.stem != mask.stem or
                            not image.is_file() or not mask.is_file() or image in all_images or image.stem in excluded_stems):
                        raise DatasetSetupError(f"BDD100K {split} contains a missing, duplicated, or misplaced image/mask pair")
                    all_images.add(image)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if isinstance(exc, DatasetSetupError):
                raise
            raise DatasetSetupError(f"BDD100K {split} coverage cannot be read: {exc}") from exc
        if count != usable_count:
            raise DatasetSetupError(f"BDD100K {split} coverage is incomplete: {count}/{usable_count}")
    return manifest


def prepare_bdd100k(data_root: Path, *, download: bool = False, convert: bool = True,
                    reserve_bytes: int = DEFAULT_RESERVE_BYTES, progress=None, workers: int = 4) -> dict:
    """Explicit download opt-in; preserve official split identities and raw provenance."""
    data_root = Path(data_root).resolve()
    dataset_root = data_root / "bdd100k"
    if dataset_root.is_symlink():
        raise DatasetSetupError("refusing a symlink dataset directory")
    budget = check_disk_budget(dataset_root, reserve_bytes=reserve_bytes)
    archives_dir = dataset_root / "archives"
    raw_root = dataset_root / "raw"
    archives = []
    for spec in BDD_ARCHIVES:
        archive = archives_dir / spec.filename
        if download:
            info = download_archive(spec, archives_dir, progress=progress, workers=workers)
        else:
            info = {**validate_archive(archive, spec), "reused": True}
        info["extraction"] = extract_selected(archive, spec, raw_root)
        archives.append(info)
    license_path = dataset_root / "LICENSE.txt"
    if download:
        license_info = _download_license(license_path)
    elif not license_path.is_file():
        raise DatasetSetupError("BDD100K LICENSE.txt is required; use --download to obtain it")
    else:
        license_info = {"file": license_path.name, "sha256": sha256_file(license_path), "url": LICENSE_URL}
    conversion = convert_bdd100k(raw_root, data_root / "_converted" / "bdd100k", base=data_root) if convert else None
    manifest = {
        "schema_version": 1, "source": "bdd100k", "provenance_url": PROVENANCE_URL,
        "label_definitions_url": LABEL_DEFINITIONS_URL, "citation_url": PAPER_URL,
        "transport_notice": HTTP_NOTICE, "license": license_info, "disk_budget": budget,
        "archives": archives, "official_split_counts": {"train": 7000, "val": 1000, "test": 2000},
        "extracted_split_counts": {"train": 7000, "val": 1000},
        "excluded": ["unlabeled official test images", "RGB color-label visualizations"],
        "conversion": conversion, "runtime_model_changed": False, "training_performed": False,
    }
    _atomic_json(dataset_root / "dataset_manifest.json", manifest)
    return manifest
