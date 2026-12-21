"""Verify and unpack a prepared training bundle; no installation or training."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import zipfile


def prepare_workspace(source, target, *, reserve_bytes=2 * 1024**3):
    source, target = Path(source).resolve(), Path(target).resolve()
    manifest_bytes = (source / "bundle_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("parts"), list) or not manifest["parts"]:
        raise ValueError("Missing or unsupported bundle manifest")
    bundle_id = hashlib.sha256(manifest_bytes).hexdigest()
    state_path = target / ".visiona_bundle_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("bundle_id") != bundle_id:
            raise ValueError("Workspace contains a different bundle; choose a new workspace folder")
        if state.get("complete"):
            return target
    elif target.exists() and any(target.iterdir()):
        raise ValueError("Workspace is not empty; choose a new workspace folder")

    parts = manifest["parts"]
    names = set()
    for part in parts:
        name = part.get("file_name", "")
        if (not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_-]+\.zip", name) is None
                or name in names or type(part.get("size_bytes")) is not int or part["size_bytes"] <= 0
                or re.fullmatch(r"[a-f0-9]{64}", str(part.get("sha256", ""))) is None):
            raise ValueError("Invalid or duplicate bundle part metadata")
        names.add(name)
        path = source / name
        if not path.is_file() or path.stat().st_size != part["size_bytes"]:
            raise ValueError(f"Missing or incomplete upload: {name}")
    total = manifest.get("total_uncompressed_bytes")
    if type(total) is not int or total <= 0:
        raise ValueError("Invalid bundle expansion budget")
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < total + max(p["size_bytes"] for p in parts) + reserve_bytes:
        raise ValueError("Insufficient runtime disk space for the prepared dataset")
    target.mkdir(exist_ok=True)

    def record(complete):
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"bundle_id": bundle_id, "complete": complete}), encoding="utf-8")
        os.replace(tmp, state_path)

    record(False)
    seen, expanded = set(), 0
    for index, part in enumerate(parts, 1):
        # Copy one bounded part to the runtime. Avoid thousands of random reads
        # from the mounted Drive and never load a whole archive into RAM.
        fd, cache_name = tempfile.mkstemp(prefix="visiona-part-", suffix=".zip", dir=target.parent)
        cache = Path(cache_name)
        try:
            digest = hashlib.sha256()
            with os.fdopen(fd, "wb") as output, (source / part["file_name"]).open("rb") as incoming:
                for chunk in iter(lambda: incoming.read(1024 * 1024), b""):
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != part["sha256"]:
                raise ValueError(f"Bundle checksum mismatch: {part['file_name']}")
            with zipfile.ZipFile(cache) as archive:
                members = archive.infolist()
                if len(members) != part.get("member_count"):
                    raise ValueError("Bundle member count changed")
                for item in members:
                    name = item.filename
                    path = PurePosixPath(name)
                    if (path.is_absolute() or not name or "\\" in item.orig_filename or ":" in name
                            or any(piece in ("", ".", "..") for piece in name.split("/"))
                            or name in seen or item.is_dir() or item.flag_bits & 1
                            or stat.S_ISLNK(item.external_attr >> 16)
                            or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                        raise ValueError(f"Unsafe or repeated archive member: {name}")
                    seen.add(name)
                    expanded += item.file_size
                    if expanded > total:
                        raise ValueError("Archive expansion exceeds the declared bundle size")
                    destination = target.joinpath(*path.parts)
                    if not destination.resolve().is_relative_to(target) or destination.is_symlink():
                        raise ValueError("Archive destination escapes the workspace")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    tmp = destination.with_name(destination.name + ".bundle-tmp")
                    if tmp.is_symlink():
                        raise ValueError("Unsafe extraction temporary file")
                    try:
                        with archive.open(item) as incoming, tmp.open("wb") as output:
                            shutil.copyfileobj(incoming, output, length=1024 * 1024)
                        if tmp.stat().st_size != item.file_size:
                            raise ValueError("Incomplete archive extraction")
                        os.replace(tmp, destination)
                    finally:
                        tmp.unlink(missing_ok=True)
            print(f"Prepared part {index}/{len(parts)}", flush=True)
        finally:
            cache.unlink(missing_ok=True)
    if expanded != total:
        raise ValueError("Bundle expansion size differs from its manifest")
    record(True)
    return target
