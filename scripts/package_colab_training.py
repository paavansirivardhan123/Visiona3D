"""Package the prepared joint-training inputs into bounded, verifiable ZIP parts.

Only explicitly selected source, dataset records and baseline model files are
included. Credentials, runtime outputs, local videos and prior checkpoints are
never traversed. COCO's local image junction is read as ordinary file contents.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile


MIB = 1024 ** 2
GIB = 1024 ** 3
SOURCE_DIRS = ("audio", "calibration", "core", "dataset", "evaluation", "geometry", "live",
               "mapping", "perception", "planning", "scripts", "tests")


def safe_name(value: str) -> str:
    """Reject absolute, Windows-drive and traversal archive names."""
    name = str(value).replace("\\", "/")
    parts = name.split("/")
    if not name or name.startswith("/") or any(p in ("", ".", "..") or ":" in p for p in parts):
        raise ValueError(f"unsafe archive path: {value!r}")
    return PurePosixPath(name).as_posix()


@dataclass(frozen=True)
class Entry:
    name: str
    path: Path | None = None
    content: bytes | None = None

    @property
    def size(self):
        return len(self.content) if self.content is not None else self.path.stat().st_size


def collect_entries(root: Path) -> tuple[list[Entry], dict]:
    """Resolve the current prepared subset without importing ML libraries."""
    root = Path(root).resolve()
    entries: dict[str, Entry] = {}

    def add(path: Path, name=None, *, required=True):
        name = safe_name(name or path.relative_to(root).as_posix())
        if not path.is_file():
            if required:
                raise FileNotFoundError(f"required training input missing: {path}")
            return
        entries.setdefault(name, Entry(name, path=path))

    for folder in SOURCE_DIRS:
        for path in sorted((root / folder).rglob("*.py")):
            if "__pycache__" not in path.parts:
                add(path)
    for path in sorted(root.glob("*.py")):
        add(path)
    for pattern in ("requirements*.txt", "README.md", "pyproject.toml"):
        for path in sorted(root.glob(pattern)):
            add(path)
    for folder, pattern in (("notebooks/visiona_mtl", "*.py"), ("notebooks/analysis", "*")):
        for path in sorted((root / folder).glob(pattern)):
            if path.is_file() and path.suffix in (".py", ".txt", ".json"):
                add(path)
    add(root / "notebooks/visiona_joint_training.ipynb")
    for path in sorted((root / "docs").glob("*.md")):
        add(path)

    data = root / "notebooks/Datasets"
    coverage_counts = {}
    coverage_files = sorted((data / "_converted").rglob("coverage.jsonl"))
    if not coverage_files:
        raise FileNotFoundError("no prepared semantic coverage manifests were found")
    for coverage in coverage_files:
        add(coverage)
        count = 0
        for line in coverage.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            for key in ("image", "sem_mask"):
                rel = safe_name(record[key])
                add(data / rel, f"notebooks/Datasets/{rel}")
            count += 1
        coverage_counts[coverage.parent.relative_to(data / "_converted").as_posix()] = count
    for path in sorted((data / "_converted").rglob("*.json")):
        add(path)

    coco = data / "coco"
    missing_labels = []
    instance_counts = {}
    for filename in ("train_subset.txt", "val_subset1000.txt"):
        listing = coco / filename
        # Lists are regenerated with relative POSIX paths, even if a previous
        # local experiment wrote absolute Windows paths into the file.
        portable = []
        split = "train2017" if filename.startswith("train") else "val2017"
        for line in listing.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            basename = Path(line.strip().replace("\\", "/")).name
            rel = safe_name(f"images/{split}/{basename}")
            add(coco / rel)
            label = coco / "labels" / split / (Path(basename).stem + ".txt")
            if label.is_file():
                add(label)
            else:
                missing_labels.append(label.relative_to(data).as_posix())
            portable.append(f"./{rel}")
        if len(portable) != len(set(portable)):
            raise ValueError(f"duplicate instance image names in {listing}")
        instance_counts[split] = len(portable)
        name = listing.relative_to(root).as_posix()
        entries[name] = Entry(name, content=("\n".join(portable) + "\n").encode())
    yaml_path = coco / "coco_instance.yaml"
    yaml_lines = yaml_path.read_text(encoding="utf-8").splitlines()
    # The notebook rebuilds this using the current runtime path at preparation.
    yaml_lines = ["path: ." if line.startswith("path:") else line for line in yaml_lines]
    entries[yaml_path.relative_to(root).as_posix()] = Entry(
        yaml_path.relative_to(root).as_posix(), content=("\n".join(yaml_lines) + "\n").encode())

    bdd = data / "bdd100k"
    if bdd.exists():
        add(bdd / "dataset_manifest.json")
        add(bdd / "LICENSE.txt")
        # Readiness rechecks the six dimension-mismatched pairs; their raw
        # files remain included even though training coverage excludes them.
        for prefix, extension in (("10k", "*.jpg"), ("labels", "*_train_id.png")):
            for split in ("train", "val"):
                for path in sorted((bdd / "raw" / prefix / split).glob(extension)):
                    add(path)

    selected_sources = {path.parts[0] for path in (PurePosixPath(e.name).relative_to("notebooks/Datasets")
                       for e in entries.values() if e.name.startswith("notebooks/Datasets/"))}
    notices = []
    for source in sorted(selected_sources - {"_converted"}):
        for current, dirs, files in os.walk(data / source, followlinks=False):
            dirs[:] = sorted(name for name in dirs if not name.startswith("."))
            for filename in sorted(files):
                if filename.lower().startswith(("readme", "license", "notice", "copyright")):
                    path = Path(current) / filename
                    add(path)
                    notices.append(path.relative_to(root).as_posix())
    add(root / "weights/yolo26n-seg.pt")
    yolo = root / "weights/yolo11n.pt"
    if not yolo.is_file():
        yolo = root / "yolo11n.pt"
    add(yolo)
    segformer = root / "weights/segformer-b0-ade"
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
        add(segformer / filename)
    for filename in ("README.md", "LICENSE", "LICENSE.txt"):
        add(segformer / filename, required=False)
    return sorted(entries.values(), key=lambda entry: entry.name), {
        "coverage_records": coverage_counts, "instance_images": instance_counts,
        "coco_missing_label_files": missing_labels,
        "coco_missing_label_policy": "Preserves the existing prepared COCO subset; Ultralytics treats absent labels as background.",
        "dataset_notices": notices,
        "excluded_categories": ["credentials and .env", "git history", "virtual environments", "sample videos",
                                "runtime outputs", "previous training checkpoints", "download archives", "unreferenced datasets"],
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(MIB), b""):
            digest.update(block)
    return digest.hexdigest()


def write_bundle(entries: list[Entry], output: Path, *, max_part_bytes=64 * MIB,
                 reserve_bytes=6 * GIB, metadata=None, progress=None) -> dict:
    """Write independent ordinary ZIPs and an external content/part manifest."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not 1024 <= max_part_bytes <= 450 * MIB:
        raise ValueError("part limit must be between 1024 bytes and 450 MiB")
    if reserve_bytes < 0:
        raise ValueError("reserve must not be negative")
    entries = sorted((Entry(safe_name(entry.name), path=entry.path, content=entry.content) for entry in entries),
                     key=lambda entry: entry.name)
    if len({entry.name for entry in entries}) != len(entries):
        raise ValueError("duplicate archive entry")
    sizes = {entry.name: entry.size for entry in entries}
    overhead = sum(256 + 2 * len(entry.name.encode()) for entry in entries)
    if shutil.disk_usage(output).free < reserve_bytes + sum(sizes.values()) + overhead + 32 * MIB:
        raise OSError("insufficient free space for bundle plus required disk reserve")
    if any(output.glob("training-part-*.zip")) or (output / "bundle_manifest.json").exists():
        raise FileExistsError("bundle destination already contains a bundle; choose a new directory")
    manifest = {"schema_version": 1, "format": "independent-zip-parts", "archive_root": "repository",
                "training_performed": False, "max_part_bytes": max_part_bytes,
                "metadata": metadata or {}, "parts": [], "files": []}
    archive = None
    part_path = None
    central_bytes = 0
    member_count = 0

    def close_part():
        if archive is None:
            return
        archive.close()
        size = part_path.stat().st_size
        if size > max_part_bytes:
            raise RuntimeError("internal error: archive exceeded the configured part limit")
        manifest["parts"].append({"name": part_path.name, "filename": part_path.name, "file_name": part_path.name,
                                   "size_bytes": size, "bytes": size, "member_count": member_count,
                                   "sha256": sha256_file(part_path)})
        if progress:
            progress(f"completed {part_path.name}: {size / MIB:.1f} MiB")

    try:
        for index, entry in enumerate(entries):
            size = sizes[entry.name]
            name_bytes = len(entry.name.encode())
            estimate = size + 256 + 2 * name_bytes
            if estimate + 22 > max_part_bytes:
                raise ValueError(f"single input exceeds part limit: {entry.name}")
            if archive is None or archive.fp.tell() + central_bytes + estimate + 22 > max_part_bytes:
                close_part()
                part_path = output / f"training-part-{len(manifest['parts']) + 1:03d}.zip"
                archive = zipfile.ZipFile(part_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True)
                central_bytes = 0
                member_count = 0
            info = zipfile.ZipInfo(entry.name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            digest = hashlib.sha256()
            written = 0
            before = entry.path.stat() if entry.path is not None else None
            with archive.open(info, "w", force_zip64=True) as target:
                if entry.content is not None:
                    target.write(entry.content)
                    digest.update(entry.content)
                    written = len(entry.content)
                else:
                    with entry.path.open("rb") as source:
                        for block in iter(lambda: source.read(MIB), b""):
                            target.write(block)
                            digest.update(block)
                            written += len(block)
            if written != size or (before is not None and
                    (entry.path.stat().st_size, entry.path.stat().st_mtime_ns) != (before.st_size, before.st_mtime_ns)):
                raise RuntimeError(f"input changed while packaging: {entry.name}")
            central_bytes += 128 + name_bytes
            member_count += 1
            manifest["files"].append({"path": entry.name, "size_bytes": written,
                                       "sha256": digest.hexdigest(), "part": part_path.name})
            if progress and (index + 1) % 10000 == 0:
                progress(f"packaged {index + 1}/{len(entries)} files")
        close_part()
        archive = None
        manifest["file_count"] = len(entries)
        manifest["payload_bytes"] = sum(sizes.values())
        manifest["total_uncompressed_bytes"] = manifest["payload_bytes"]
        manifest["archive_bytes"] = sum(part["size_bytes"] for part in manifest["parts"])
        text = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
        (output / "bundle_manifest.json").write_text(text, encoding="utf-8")
        (output / "bundle_manifest.sha256").write_text(sha256_file(output / "bundle_manifest.json") + "  bundle_manifest.json\n")
        return manifest
    finally:
        if archive is not None:
            archive.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-part-mib", type=int, default=64)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args(argv)
    entries, metadata = collect_entries(args.root)
    summary = {"file_count": len(entries), "payload_bytes": sum(entry.size for entry in entries), "metadata": metadata}
    if args.inventory_only:
        print(json.dumps(summary, indent=2))
        return 0
    output = args.output or args.root / "reports/colab-upload"
    result = write_bundle(entries, output, max_part_bytes=args.max_part_mib * MIB,
                          metadata=metadata, progress=lambda message: print(message, flush=True))
    print(json.dumps({key: result[key] for key in ("file_count", "payload_bytes", "archive_bytes", "parts")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
