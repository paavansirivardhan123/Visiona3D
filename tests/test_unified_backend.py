"""Experimental joint model geometry, conservative mapping, and frame isolation."""
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from core.config import Intrinsics, MountConfig
from geometry.scale import ScaleEstimator
from notebooks.visiona_mtl.taxonomy import COCO80
from perception.fakes import FakeDepthBackend, FakeSegBackend
from perception.interfaces import Det2D
from perception.pipeline import PerceptionPipeline
from perception.unified_backend import (
    UnifiedPerceptionBackend, end2end_rows_to_detections,
    prepare_unified_image, semantic_probabilities_to_seg,
)


@pytest.mark.parametrize("semantic,expected,sky", [(0, 1, False), (1, 1, False), (2, 3, False),
    (3, 2, False), (4, 2, False), (5, 3, False), (6, 3, False), (7, 4, True)])
def test_semantic_taxonomy_mapping(semantic, expected, sky):
    probabilities = np.zeros((3, 4, 8), np.float32)
    probabilities[..., semantic] = 0.95
    output = semantic_probabilities_to_seg(probabilities)
    assert output.validate() == []
    assert np.all(output.labels == expected)
    assert np.all(output.sky_mask == sky)


def test_unknown_residual_and_conflicting_hazards_cannot_inflate_floor():
    weak = semantic_probabilities_to_seg(np.full((2, 2, 8), 0.1, np.float32))
    assert np.all(weak.labels == 4)
    assert np.all(weak.probs[..., 0] <= 0.1)
    probabilities = np.zeros((2, 2, 8), np.float32)
    probabilities[..., 0] = 0.99
    probabilities[..., 4] = 0.6
    conflict = semantic_probabilities_to_seg(probabilities)
    assert np.all(conflict.labels == 2)
    assert np.all(conflict.probs[..., 0] <= 0.4)
    probabilities[..., 7] = 0.8
    sky = semantic_probabilities_to_seg(probabilities)
    assert np.all(sky.labels == 4) and np.all(sky.sky_mask)


def test_random_sigmoids_form_valid_distribution_without_floor_confidence_boost():
    probabilities = np.random.default_rng(11).uniform(0, 1, (30, 40, 8)).astype(np.float32)
    output = semantic_probabilities_to_seg(probabilities)
    assert output.validate() == []
    assert np.all(output.probs[..., 0] <= probabilities[..., :2].max(axis=-1) + 1e-7)
    assert np.all(output.labels[(probabilities[..., [2, 3, 4, 5, 6, 7]] >= .5).any(axis=-1)] != 1)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.1, 1.1])
def test_invalid_semantic_scores_rejected(bad):
    probabilities = np.zeros((2, 2, 8), np.float32)
    probabilities[0, 0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        semantic_probabilities_to_seg(probabilities)


def test_centered_letterbox_unpadding_preserves_original_boxes_and_rgb():
    image = np.zeros((20, 40, 3), np.uint8)
    image[..., 0] = 255
    canvas, resize = prepare_unified_image(image, 128)
    assert resize.pad_y == 32 and resize.pad_x == 0
    np.testing.assert_array_equal(canvas[0, 0], [114, 114, 114])
    np.testing.assert_array_equal(canvas[32, 0], [255, 0, 0])
    rows = np.array([[0, 32, 128, 96, .9, 0], [0, 0, 50, 20, .8, 0], [0, 32, 128, 96, .1, 0]])
    detections = end2end_rows_to_detections(rows, resize, dict(enumerate(COCO80)), .35)
    assert len(detections) == 1
    np.testing.assert_allclose(detections[0].box_xyxy, [0, 0, 40, 20])
    assert detections[0].class_name == "person"


@pytest.mark.parametrize("height,width", [(37, 91), (91, 37), (1, 200), (200, 1)])
def test_rounded_resize_box_roundtrip_including_narrow_images(height, width):
    _, resize = prepare_unified_image(np.zeros((height, width, 3), np.uint8), 128)
    original = np.array([0.1 * width, 0.2 * height, 0.8 * width, 0.9 * height])
    model_box = original.copy()
    model_box[[0, 2]] = model_box[[0, 2]] * resize.resized_width / width + resize.pad_x
    model_box[[1, 3]] = model_box[[1, 3]] * resize.resized_height / height + resize.pad_y
    rows = np.array([[*model_box, .9, 0]])
    detections = end2end_rows_to_detections(rows, resize, dict(enumerate(COCO80)), .35)
    np.testing.assert_allclose(detections[0].box_xyxy, original, rtol=1e-7)


@pytest.mark.parametrize("row", [[0, 0, 1, 1, np.nan, 0], [0, 0, 1, 1, .9, .5],
    [0, 0, 1, 1, 1.5, 0], [0, 0, 1, 1, .9, 80], [1, 0, 0, 1, .9, 0]])
def test_invalid_detection_rows_rejected(row):
    _, resize = prepare_unified_image(np.zeros((20, 40, 3), np.uint8), 128)
    with pytest.raises(ValueError):
        end2end_rows_to_detections(np.array([row]), resize, dict(enumerate(COCO80)), .35)


def test_missing_local_weights_rejected_without_model_import(tmp_path):
    with pytest.raises(ValueError, match="existing local"):
        UnifiedPerceptionBackend(tmp_path / "missing.pt", tmp_path / "base.pt")


@pytest.mark.parametrize("metadata", [
    {"checkpoint_role": "specialist_teacher_only"},
    {"config": {"checkpoint_role": "specialist_teacher_only"}},
    {"validation": {"selection_role": "specialist_teacher_only", "eligible": True}},
    {"validation": {"deployment_qualified": False, "eligible": True}},
])
def test_teacher_only_checkpoint_cannot_enter_runtime(tmp_path, monkeypatch, metadata):
    import torch
    from notebooks.visiona_mtl import model as models

    checkpoint, base = tmp_path / "teacher.pt", tmp_path / "base.pt"
    torch.save(metadata, checkpoint)
    base.write_bytes(b"test architecture")
    calls = []
    monkeypatch.setattr(models, "load_unified", lambda *args, **kwargs: calls.append(args))
    backend = UnifiedPerceptionBackend(checkpoint, base)
    with pytest.raises(ValueError, match="teacher qualification"):
        backend._load()
    assert calls == []
    assert backend._model is None


def test_joint_checkpoint_metadata_keeps_generic_runtime_loading(tmp_path, monkeypatch):
    import torch
    from notebooks.visiona_mtl import model as models

    checkpoint, base = tmp_path / "student.pt", tmp_path / "base.pt"
    torch.save({"validation": {"eligible": True}}, checkpoint)
    base.write_bytes(b"test architecture")
    model = SimpleNamespace(names=dict(enumerate(COCO80)),
                            det=SimpleNamespace(model=[SimpleNamespace(end2end=True)]))
    calls = []

    def load(*args, **kwargs):
        calls.append((args, kwargs))
        return model

    monkeypatch.setattr(models, "load_unified", load)
    backend = UnifiedPerceptionBackend(checkpoint, base)
    backend._load()
    assert backend._model is model
    assert len(calls) == 1


def test_joint_adapter_has_one_forward_for_each_call_even_reused_array(tmp_path):
    import torch
    checkpoint, base = tmp_path / "checkpoint.pt", tmp_path / "base.pt"
    checkpoint.write_bytes(b"test")
    base.write_bytes(b"test")
    class Model:
        names = dict(enumerate(COCO80))
        def __init__(self):
            self.inputs = []
        def __call__(self, tensor):
            self.inputs.append(tensor.clone())
            sem = torch.full((1, 8, 2, 2), -20.0)
            sem[:, 0] = 5.0
            rows = torch.tensor([[[0, 32, 128, 96, .9, 0]]])
            return {"sem": sem, "det": ((rows, torch.zeros(1)), {})}
    model = Model()
    backend = UnifiedPerceptionBackend(checkpoint, base, input_size=128)
    backend._model = model
    image = np.zeros((20, 40, 3), np.uint8)
    first = backend.predict(image)
    image[:] = 255
    second = backend.predict(image)
    assert len(model.inputs) == 2
    assert model.inputs[0][0, :, 40, 10].sum() == 0
    assert model.inputs[1][0, :, 40, 10].sum() == 3
    for seg, dets in (first, second):
        assert seg.validate() == [] and np.all(seg.labels == 1)
        assert len(dets) == 1
        np.testing.assert_allclose(dets[0].box_xyxy, [0, 0, 40, 20])


@pytest.mark.parametrize("parallel", [False, True])
def test_joint_pipeline_calls_once_and_applies_detector_veto(parallel):
    k = Intrinsics.from_fov(160, 120, 75)
    mount = MountConfig(h_known=1.4, pitch_deg=15)
    scene = dict(K=k, H=120, W=160, h=1.4, pitch_deg=15, wall_distance=4, seed=3)
    raw_seg, depth = FakeSegBackend(**scene), FakeDepthBackend(**scene)
    calls = []
    class Joint:
        def predict(self, image):
            calls.append(image)
            return raw_seg.predict(image), [Det2D("person", np.array([50., 90., 80., 115.]), .9)]
    pipeline = PerceptionPipeline(None, depth, None, k, mount, ScaleEstimator(mount),
                                  joint_perception=Joint(), parallel_inference=parallel)
    try:
        output = pipeline.run(np.zeros((120, 160, 3), np.uint8))
        assert len(calls) == 1
        assert all(output.statuses[stage] == "OK" for stage in ("seg", "depth", "detector"))
        assert output.detector_veto[100, 60]
        assert output.seg.labels[100, 60] == 3
        assert "joint" in output.timings
    finally:
        pipeline.close()


@pytest.mark.parametrize("result", [None, (None, []), "ab"])
def test_joint_failure_propagates_to_both_model_statuses(result):
    k, mount = Intrinsics.from_fov(160, 120, 75), MountConfig()
    joint = SimpleNamespace(predict=lambda image: result)
    pipeline = PerceptionPipeline(None, None, None, k, mount, ScaleEstimator(mount), joint_perception=joint)
    try:
        output = pipeline.run(np.zeros((120, 160, 3), np.uint8))
        assert output.seg is None and output.lift is None and not output.detections
        assert output.statuses["seg"].startswith("error:")
        assert output.statuses["detector"].startswith("error:")
    finally:
        pipeline.close()


def test_joint_and_depth_execute_same_frame_in_parallel():
    from perception.interfaces import DepthOutput
    barrier = threading.Barrier(2)
    received = []
    class Joint:
        def predict(self, image):
            received.append(image)
            barrier.wait(timeout=5)
            return semantic_probabilities_to_seg(np.zeros((*image.shape[:2], 8), np.float32)), []
    class Depth:
        def predict(self, image):
            received.append(image)
            barrier.wait(timeout=5)
            return DepthOutput(np.ones(image.shape[:2], np.float32), 10, "test")
    k, mount = Intrinsics.from_fov(160, 120, 75), MountConfig()
    pipeline = PerceptionPipeline(None, Depth(), None, k, mount, ScaleEstimator(mount),
                                  joint_perception=Joint(), parallel_inference=True)
    try:
        output = pipeline.run(np.zeros((120, 160, 3), np.uint8))
        assert output.statuses["seg"] == output.statuses["depth"] == "OK"
        assert len(received) == 2 and received[0] is received[1]
    finally:
        pipeline.close()
