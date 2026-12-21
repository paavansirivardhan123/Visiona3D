"""Conservative image-space vetoes from validated detector boxes.

Boxes indicate pixels that must not be called free floor. They are not 3D
object boundaries: the pipeline only lifts measured depth at those pixels.
Missing or bad depth remains unknown rather than inventing object extent.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
import numpy as np

from perception.interfaces import Det2D

DETECTOR_VETO_CONFIDENCE = 0.35
DETECTOR_VETO_MARGIN_PX = 2


def detection_veto_mask(
    detections: Sequence[Det2D], image_hw: tuple[int, int], *,
    min_confidence: float = DETECTOR_VETO_CONFIDENCE,
    margin_px: int = DETECTOR_VETO_MARGIN_PX,
) -> np.ndarray:
    """Return the union of high-confidence boxes, clipped to the image."""
    h, w = image_hw
    if h <= 0 or w <= 0 or not 0 <= min_confidence <= 1 or margin_px < 0:
        raise ValueError("invalid detector veto dimensions or thresholds")
    mask = np.zeros((h, w), dtype=bool)
    for det in detections:
        if det.validate(image_hw):
            raise ValueError("detector veto requires validated detections")
        if det.conf < min_confidence:
            continue
        x1, y1, x2, y2 = np.asarray(det.box_xyxy).tolist()
        left = max(0, math.floor(x1) - margin_px)
        top = max(0, math.floor(y1) - margin_px)
        right = min(w, math.ceil(x2) + margin_px)
        bottom = min(h, math.ceil(y2) + margin_px)
        mask[top:bottom, left:right] = True
    return mask


__all__ = ["detection_veto_mask", "DETECTOR_VETO_CONFIDENCE", "DETECTOR_VETO_MARGIN_PX"]
