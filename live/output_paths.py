"""Read-only path checks before runtime opens inputs, models, or outputs."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class _Output:
    label: str
    path: Path


def _path(value: Any, label: str) -> Path:
    try:
        return Path(value).expanduser().resolve()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} has an invalid path: {exc}") from exc


def _same_file(first: Path, second: Path) -> bool:
    if first == second:
        return True
    try:
        return first.exists() and second.exists() and os.path.samefile(first, second)
    except FileNotFoundError:
        return False  # A concurrently removed file cannot currently alias.
    except OSError as exc:
        raise ValueError(f"cannot compare paths {first} and {second}: {exc}") from exc


def _within(path: Path, directory: Path) -> bool:
    return path == directory or directory in path.parents


def validate_runtime_paths(config: Any, *, summary_path: str | Path | None = None) -> None:
    """Reject outputs that can overwrite inputs/models or one another.

    Existing report files may be overwritten. Enabled SQLite databases reserve
    their main, WAL and SHM paths. Symlink targets and existing hardlinks are
    compared without creating files/directories or reading model contents.
    """
    inputs: list[tuple[str, Path]] = []
    source = getattr(config, "source", None)
    if source is not None and not str(source).strip().isdigit():
        # Match parse_source without importing the OpenCV source module.
        inputs.append(("--source", _path(str(source).strip(), "--source")))
    for field, label in (
        ("intrinsics_json", "--intrinsics"),
        ("calibration_bundle_json", "--calibration-bundle"),
        ("fusion_config_json", "--fusion-config"),
        ("conformal_depth_json", "--conformal-depth"),
        ("unified_checkpoint", "--unified-checkpoint"),
        ("unified_base_weights", "--unified-base-weights"),
    ):
        value = getattr(config, field, None)
        if value:
            inputs.append((label, _path(value, label)))
    weights_value = getattr(config, "weights_dir", None)
    if weights_value:
        from live.artifacts import _yolo_weights

        # The normal detector can use a repository-root fallback outside the
        # managed model directory. Protect the same path model setup selects.
        detector = _yolo_weights(_path(weights_value, "--weights-dir"))
        inputs.append(("--weights-dir detector checkpoint", _path(detector, "detector checkpoint")))

    outputs: list[_Output] = []

    def add_output(value: Any, label: str) -> None:
        if value is None or value == "":
            return
        path = _path(value, label)
        if any(output.path == path and output.label == label for output in outputs):
            return
        if path.is_dir():
            raise ValueError(f"{label} must name a file, not an existing directory: {path}")
        for parent in path.parents:
            if parent.exists() and not parent.is_dir():
                raise ValueError(f"{label} has a parent that is not a directory: {parent}")
        outputs.append(_Output(label, path))

    add_output(getattr(config, "map_png", None), "--map-png")
    add_output(getattr(config, "out_video", None), "--out-video")
    add_output(getattr(config, "summary_json", None), "--summary-json")
    add_output(summary_path, "--summary-json")
    database = getattr(config, "db_path", None)
    if getattr(config, "enable_db", False) and database:
        add_output(database, "--db")
        resolved_db = _path(database, "--db")
        # Reserve both spellings: SQLite and filesystem aliases can resolve
        # the database path before selecting its companion files.
        for base in (Path(database).expanduser().absolute(), resolved_db):
            add_output(Path(f"{base}-wal"), "--db SQLite WAL")
            add_output(Path(f"{base}-shm"), "--db SQLite SHM")

    for index, output in enumerate(outputs):
        for other in outputs[index + 1:]:
            if (_same_file(output.path, other.path)
                    or _within(output.path, other.path) or _within(other.path, output.path)):
                raise ValueError(f"{output.label} collides with {other.label}: {output.path}")
        for label, path in inputs:
            if _same_file(output.path, path):
                raise ValueError(f"{output.label} would overwrite protected {label}: {path}")

    if not weights_value or not outputs:
        return
    weights = _path(weights_value, "--weights-dir")
    # Follow directory links with a visited set. A model subdirectory may be
    # linked outside weights_dir; it is still protected model storage.
    pending = [weights]
    visited: set[Path] = set()
    existing_outputs = [output for output in outputs if output.path.exists()]
    while pending:
        directory = pending.pop()
        if directory in visited:
            continue
        visited.add(directory)
        for output in outputs:
            if _within(output.path, directory):
                raise ValueError(f"{output.label} points inside protected --weights-dir: {output.path}")
        if not directory.exists():
            continue
        if not directory.is_dir():
            for output in existing_outputs:
                if _same_file(output.path, directory):
                    raise ValueError(f"{output.label} would overwrite protected --weights-dir: {directory}")
            continue
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=True):
                        pending.append(Path(entry.path).resolve())
                    elif entry.is_file(follow_symlinks=True):
                        for output in existing_outputs:
                            if _same_file(output.path, Path(entry.path)):
                                raise ValueError(f"{output.label} aliases protected --weights-dir file: {entry.path}")
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"cannot inspect protected --weights-dir {directory}: {exc}") from exc


__all__ = ["validate_runtime_paths"]
