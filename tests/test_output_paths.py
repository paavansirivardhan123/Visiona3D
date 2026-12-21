"""Input and model files survive invalid output-path combinations."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from live.output_paths import validate_runtime_paths


def _config(tmp_path, **overrides):
    fields = dict(source=tmp_path / "clip.mp4", weights_dir=tmp_path / "weights",
                  map_png=None, out_video=None, db_path=tmp_path / "runtime.db",
                  enable_db=False, summary_json=None)
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize("output", ["map_png", "out_video", "summary_json", "db_path"])
def test_outputs_cannot_overwrite_local_source_even_if_not_created(tmp_path, output):
    config = _config(tmp_path, **{output: tmp_path / "clip.mp4", "enable_db": output == "db_path"})
    with pytest.raises(ValueError, match="source"):
        validate_runtime_paths(config)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("protected", ["intrinsics_json", "calibration_bundle_json", "fusion_config_json",
                                     "conformal_depth_json", "unified_checkpoint", "unified_base_weights"])
def test_all_runtime_artifacts_are_protected(tmp_path, protected):
    file = tmp_path / "artifact.json"
    config = _config(tmp_path, **{protected: file, "map_png": file})
    with pytest.raises(ValueError, match="protected"):
        validate_runtime_paths(config)


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm"])
def test_enabled_database_and_companions_cannot_collide_with_an_output(tmp_path, suffix):
    database = tmp_path / "runtime.db"
    config = _config(tmp_path, enable_db=True, map_png=Path(f"{database}{suffix}"))
    with pytest.raises(ValueError, match="--db"):
        validate_runtime_paths(config)


def test_database_sidecars_are_also_protected_from_input_overwrite(tmp_path):
    database = tmp_path / "runtime.db"
    config = _config(tmp_path, enable_db=True, source=Path(f"{database}-wal"))
    with pytest.raises(ValueError, match="source"):
        validate_runtime_paths(config)


def test_disabled_database_does_not_reserve_path_or_companions(tmp_path):
    database = tmp_path / "runtime.db"
    validate_runtime_paths(_config(tmp_path, db_path=database, map_png=database,
                                  out_video=Path(f"{database}-wal"), enable_db=False))


def test_output_output_collision_and_parent_conflict_are_rejected(tmp_path):
    file = tmp_path / "result"
    with pytest.raises(ValueError, match="--map-png.*--out-video"):
        validate_runtime_paths(_config(tmp_path, map_png=file, out_video=file))
    with pytest.raises(ValueError, match="collides"):
        validate_runtime_paths(_config(tmp_path, map_png=file, out_video=file / "video.mp4"))


def test_explicit_summary_is_checked_and_same_summary_may_be_passed_twice(tmp_path):
    summary = tmp_path / "summary.json"
    validate_runtime_paths(_config(tmp_path, summary_json=summary), summary_path=summary)
    with pytest.raises(ValueError, match="source"):
        validate_runtime_paths(_config(tmp_path), summary_path=tmp_path / "clip.mp4")
    with pytest.raises(ValueError, match="collides"):
        validate_runtime_paths(_config(tmp_path, summary_json=summary, map_png=tmp_path / "map.png"),
                               summary_path=tmp_path / "map.png")


def test_previous_report_may_be_overwritten_without_mutation_or_directory_creation(tmp_path):
    report = tmp_path / "previous.png"
    report.write_bytes(b"previous report")
    future = tmp_path / "future" / "summary.json"
    validate_runtime_paths(_config(tmp_path, map_png=report), summary_path=future)
    assert report.read_bytes() == b"previous report"
    assert not future.parent.exists()


@pytest.mark.parametrize("field", ["map_png", "out_video", "summary_json", "db_path"])
def test_existing_directory_cannot_be_an_output(tmp_path, field):
    config = _config(tmp_path, **{field: tmp_path, "enable_db": field == "db_path"})
    with pytest.raises(ValueError, match="directory"):
        validate_runtime_paths(config)


def test_existing_file_cannot_be_parent_of_output(tmp_path):
    file = tmp_path / "file"
    file.write_bytes(b"data")
    with pytest.raises(ValueError, match="parent"):
        validate_runtime_paths(_config(tmp_path, map_png=file / "map.png"))


def test_entire_weights_tree_is_protected_even_for_new_outputs(tmp_path):
    weights = tmp_path / "weights"
    with pytest.raises(ValueError, match="weights-dir"):
        validate_runtime_paths(_config(tmp_path, map_png=weights / "nested" / "new.png"))
    assert not weights.exists()


def test_hardlink_to_input_and_between_outputs_is_rejected(tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"source")
    alias = tmp_path / "alias.png"
    os.link(source, alias)
    with pytest.raises(ValueError, match="source"):
        validate_runtime_paths(_config(tmp_path, map_png=alias))
    first = tmp_path / "first.png"
    first.write_bytes(b"report")
    second = tmp_path / "second.mp4"
    os.link(first, second)
    with pytest.raises(ValueError, match="collides"):
        validate_runtime_paths(_config(tmp_path, map_png=first, out_video=second))


def test_external_hardlink_to_any_weights_file_is_rejected(tmp_path):
    weights = tmp_path / "weights" / "model"
    weights.mkdir(parents=True)
    checkpoint = weights / "model.safetensors"
    checkpoint.write_bytes(b"weights")
    alias = tmp_path / "report.png"
    os.link(checkpoint, alias)
    with pytest.raises(ValueError, match="weights-dir"):
        validate_runtime_paths(_config(tmp_path, map_png=alias))


def test_repository_fallback_detector_and_its_hardlinks_are_protected(tmp_path, monkeypatch):
    import live.artifacts as artifacts

    monkeypatch.setattr(artifacts, "REPO_ROOT", tmp_path)
    detector = tmp_path / "yolo11n.pt"
    detector.write_bytes(b"detector weights")
    with pytest.raises(ValueError, match="detector checkpoint"):
        validate_runtime_paths(_config(tmp_path, map_png=detector))
    alias = tmp_path / "alias.png"
    os.link(detector, alias)
    with pytest.raises(ValueError, match="detector checkpoint"):
        validate_runtime_paths(_config(tmp_path, out_video=alias))


def _symlink(link, target, *, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")


def test_output_symlink_and_linked_parent_cannot_overwrite_inputs(tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"source")
    alias = tmp_path / "alias.png"
    _symlink(alias, source)
    with pytest.raises(ValueError, match="source"):
        validate_runtime_paths(_config(tmp_path, map_png=alias))
    alias_directory = tmp_path / "alias"
    _symlink(alias_directory, tmp_path, directory=True)
    with pytest.raises(ValueError, match="source"):
        validate_runtime_paths(_config(tmp_path, map_png=alias_directory / "clip.mp4"))


def test_linked_model_subdirectory_remains_protected_outside_weights_root(tmp_path):
    external = tmp_path / "external_models"
    external.mkdir()
    weights = tmp_path / "weights"
    weights.mkdir()
    _symlink(weights / "linked", external, directory=True)
    with pytest.raises(ValueError, match="weights-dir"):
        validate_runtime_paths(_config(tmp_path, map_png=external / "new.png"))


@pytest.mark.parametrize("source", [0, "0", "12"])
def test_camera_indices_do_not_reserve_numeric_files(tmp_path, source, monkeypatch):
    monkeypatch.chdir(tmp_path)
    validate_runtime_paths(_config(tmp_path, source=source, map_png="0"))


def test_invalid_output_path_type_raises_value_error_with_flag(tmp_path):
    with pytest.raises(ValueError, match="--map-png"):
        validate_runtime_paths(_config(tmp_path, map_png=123))
