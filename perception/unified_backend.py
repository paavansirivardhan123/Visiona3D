"""Experimental unified YOLO26 detection/semantic adapter for local weights.

One forward produces both outputs for one frame; no result is cached between
calls. This adapter is an integration experiment, not evidence that a research
checkpoint is suitable for navigation. Its sigmoid-to-application mapping is
conservative but is not a calibrated categorical probability distribution.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np

from core.config import MASK_FLOOR, MASK_OBSTACLE, MASK_OTHER, MASK_WALL
from perception.interfaces import Det2D, SegOutput

SEMANTIC_CLASSES = ("floor", "walkable_path", "road", "wall", "glass", "staircase", "door", "sky")


@dataclass(frozen=True)
class UnifiedResize:
    height: int
    width: int
    size: int
    resized_height: int
    resized_width: int
    pad_y: int
    pad_x: int


def prepare_unified_image(image_rgb: np.ndarray, size: int) -> tuple[np.ndarray, UnifiedResize]:
    """Match evaluation's centered 114 RGB letterbox, including its 8px floor."""
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("unified model expects RGB uint8 (H, W, 3)")
    height, width = image.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("unified image dimensions must be positive")
    scale = size / max(height, width)
    resized_height, resized_width = max(round(height * scale), 8), max(round(width * scale), 8)
    pad_y, pad_x = (size - resized_height) // 2, (size - resized_width) // 2
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = resized
    return canvas, UnifiedResize(height, width, size, resized_height, resized_width, pad_y, pad_x)


def semantic_probabilities_to_seg(probabilities: np.ndarray, threshold: float = 0.5) -> SegOutput:
    """Map independent sigmoids without normalizing weak floor up to certainty.

    Hazard strengths consume probability mass first. Floor mass never exceeds
    its original score, and unassigned mass remains other. Confident sky and
    wall/obstacle conflicts veto the floor label even if floor scores are high.
    These derived values require their own calibration before certification.
    """
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 3 or probabilities.shape[2] != 8:
        raise ValueError("unified semantics must have shape (H, W, 8)")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("unified semantic scores must be finite and in [0, 1]")
    if not 0 < threshold <= 1:
        raise ValueError("semantic threshold must be in (0, 1]")
    floor_raw = np.maximum(probabilities[..., 0], probabilities[..., 1])
    wall_raw = np.maximum(probabilities[..., 3], probabilities[..., 4])
    obstacle_raw = np.maximum.reduce(probabilities[..., [2, 5, 6]], axis=-1)
    sky_raw = probabilities[..., 7]
    hazard_total = wall_raw + obstacle_raw + sky_raw
    denominator = np.maximum(hazard_total, 1.0)
    wall, obstacle = wall_raw / denominator, obstacle_raw / denominator
    floor = np.minimum(floor_raw, np.maximum(0.0, 1.0 - hazard_total))
    other = np.maximum(0.0, 1.0 - floor - wall - obstacle)
    merged = np.stack((floor, wall, obstacle, other), axis=-1).astype(np.float32)
    labels = np.full(floor.shape, MASK_OTHER, dtype=np.uint8)
    floor_allowed = ((floor >= threshold) & (wall_raw < threshold)
                     & (obstacle_raw < threshold) & (sky_raw < threshold))
    labels[floor_allowed] = MASK_FLOOR
    wall_selected = (wall_raw >= threshold) & (wall_raw >= obstacle_raw)
    obstacle_selected = (obstacle_raw >= threshold) & ~wall_selected
    labels[wall_selected] = MASK_WALL
    labels[obstacle_selected] = MASK_OBSTACLE
    sky = sky_raw >= threshold
    labels[sky] = MASK_OTHER
    output = SegOutput(labels, np.ascontiguousarray(merged), np.ascontiguousarray(sky))
    errors = output.validate()
    if errors:
        raise ValueError("invalid mapped unified output: " + "; ".join(errors))
    return output


def end2end_rows_to_detections(rows: np.ndarray, resize: UnifiedResize, names: dict[int, str], confidence: float) -> list[Det2D]:
    """Decode YOLO26 end-to-end [xyxy, score, class, mask...] rows only.

    YOLO26 has already selected its end-to-end predictions, so no legacy
    84-channel decoder or second NMS is applied. Boxes are unpadded and mapped
    using the exact rounded resize dimensions, then clipped to the image.
    """
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] < 6:
        raise ValueError("unified detector must return end-to-end (N, 6+mask) rows")
    core = rows[:, :6].astype(np.float64)
    if not np.isfinite(core).all():
        raise ValueError("unified detections contain NaN or infinity")
    if np.any((core[:, 4] < 0) | (core[:, 4] > 1)):
        raise ValueError("unified detection confidence outside [0, 1]")
    if np.any(core[:, 5] != np.floor(core[:, 5])) or np.any((core[:, 5] < 0) | (core[:, 5] >= 80)):
        raise ValueError("unified detection class must be an integer COCO80 id")
    detections = []
    for x1, y1, x2, y2, score, class_id in core:
        if score < confidence:
            continue
        if x2 <= x1 or y2 <= y1:
            raise ValueError("unified detection box has nonpositive extent")
        box = np.array([
            (x1 - resize.pad_x) * resize.width / resize.resized_width,
            (y1 - resize.pad_y) * resize.height / resize.resized_height,
            (x2 - resize.pad_x) * resize.width / resize.resized_width,
            (y2 - resize.pad_y) * resize.height / resize.resized_height,
        ], dtype=np.float64)
        box[[0, 2]] = np.clip(box[[0, 2]], 0, resize.width)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, resize.height)
        if box[2] <= box[0] or box[3] <= box[1]:
            # A box wholly in letterbox padding has no image support.
            continue
        detection = Det2D(names[int(class_id)], box, float(score))
        errors = detection.validate((resize.height, resize.width))
        if errors:
            raise ValueError("invalid unified detection: " + "; ".join(errors))
        detections.append(detection)
    return detections


class UnifiedPerceptionBackend:
    provides_joint_perception = True

    def __init__(self, checkpoint: str | Path, base_weights: str | Path, *,
                 device: str = "cpu", input_size: int = 256, confidence: float = 0.35,
                 semantic_threshold: float = 0.5) -> None:
        self.checkpoint, self.base_weights = Path(checkpoint), Path(base_weights)
        for label, path in (("unified checkpoint", self.checkpoint), ("unified base weights", self.base_weights)):
            if not path.is_file() or path.suffix.lower() != ".pt":
                raise ValueError(f"{label} must be an existing local .pt file: {path}")
        if isinstance(input_size, bool) or not isinstance(input_size, int) or input_size < 128 or input_size > 1024 or input_size % 32:
            raise ValueError("unified input_size must be a multiple of 32 in [128, 1024]")
        if not 0 <= confidence <= 1 or not 0 < semantic_threshold <= 1:
            raise ValueError("invalid unified confidence or semantic threshold")
        self.device, self.input_size = str(device), input_size
        self.confidence, self.semantic_threshold = float(confidence), float(semantic_threshold)
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch

        checkpoint = torch.load(str(self.checkpoint.resolve()), map_location="cpu", weights_only=True)
        validation = checkpoint.get("validation") or {}
        checkpoint_config = checkpoint.get("config") or {}
        if (checkpoint.get("checkpoint_role") == "specialist_teacher_only"
                or checkpoint_config.get("checkpoint_role") == "specialist_teacher_only"
                or validation.get("selection_role") == "specialist_teacher_only"
                or validation.get("deployment_qualified") is False):
            raise ValueError("specialist teacher qualification does not authorize runtime perception")
        # The training checkpoint also contains optimizer/EMA tensors. Release
        # this metadata inspection before the generic loader reads model state.
        del checkpoint
        from notebooks.visiona_mtl.model import load_unified
        from notebooks.visiona_mtl.taxonomy import COCO80
        # load_unified uses weights_only=True, loads state on CPU, and never
        # fuses the one2many head needed by the semantic shared features.
        model = load_unified(str(self.checkpoint.resolve()), str(self.base_weights.resolve()), device=self.device)
        names = dict(model.names)
        if names != dict(enumerate(COCO80)):
            raise ValueError("unified instance head must preserve the expected COCO80 class order")
        if not getattr(model.det.model[-1], "end2end", False):
            raise ValueError("unified runtime currently supports YOLO26 end-to-end heads only")
        self._model = model

    def predict(self, image_rgb: np.ndarray) -> tuple[SegOutput, list[Det2D]]:
        import torch
        canvas, resize = prepare_unified_image(image_rgb, self.input_size)
        # One adapter call owns one model forward. The pipeline prevents any
        # overlapping route state; this lock also protects direct callers.
        with self._lock:
            self._load()
            tensor = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
            with torch.no_grad():
                output = self._model(tensor)
                logits = output["sem"]
                if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != 8:
                    raise ValueError("unified semantic logits must have shape (1, 8, H, W)")
                if not torch.isfinite(logits).all():
                    raise ValueError("unified semantic logits contain NaN or infinity")
                full = torch.nn.functional.interpolate(logits, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
                crop = full[..., resize.pad_y:resize.pad_y + resize.resized_height,
                            resize.pad_x:resize.pad_x + resize.resized_width]
                original = torch.nn.functional.interpolate(crop, size=(resize.height, resize.width), mode="bilinear", align_corners=False)
                probabilities = original[0].sigmoid().permute(1, 2, 0).cpu().numpy()
                # Segment26 eval returns ((end2end_rows, prototypes), rawdict).
                rows = output["det"][0][0]
                if rows.ndim != 3 or rows.shape[0] != 1:
                    raise ValueError("unified instance predictions must have batch size one")
                rows_np = rows[0].detach().cpu().numpy()
            segmentation = semantic_probabilities_to_seg(probabilities, self.semantic_threshold)
            detections = end2end_rows_to_detections(rows_np, resize, self._model.names, self.confidence)
            return segmentation, detections


__all__ = ["UnifiedPerceptionBackend", "prepare_unified_image", "semantic_probabilities_to_seg",
           "end2end_rows_to_detections", "UnifiedResize", "SEMANTIC_CLASSES"]
