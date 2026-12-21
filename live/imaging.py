"""Resolution and intrinsic handling for processing live RGB frames.

The camera calibration describes the capture resolution. Live mode may
process a downscaled copy for speed, so the intrinsics must be scaled by the
same factors. Aspect ratio changes are rejected: a distorted frame would make
every metric depth value and every 3D anchor wrong.

OpenCV is imported lazily only when a distorted frame needs rectification.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from core.config import Intrinsics
from geometry.camera import scale_intrinsics

DEFAULT_PROC_WIDTH = 640  # TO TUNE ON REAL DATA: processing width cap
MIN_PROC_WIDTH = 160
MAX_ASPECT_DEVIATION = 0.02


class FrameRectifier:
    """Rectify calibrated RGB frames before segmentation/depth/detection.

    The output uses the same pinhole matrix and dimensions as ``K`` (no crop),
    so the returned intrinsics have no residual distortion. ``valid_mask``
    excludes border samples without measured source pixels; callers must pass
    it through perception as the image support mask, rather than interpreting
    black fill as floor. Supply intrinsics at the image resolution used here;
    when resizing first, scale the calibration by the same factors.
    """

    def __init__(self, K: Intrinsics, distortion: list[float] | np.ndarray | None):
        self.K = K
        coeffs = np.asarray([] if distortion is None else distortion, dtype=np.float64).reshape(-1)
        if coeffs.size not in (0, 4, 5, 8, 12, 14) or not np.isfinite(coeffs).all():
            raise ValueError("distortion requires 4, 5, 8, 12 or 14 finite coefficients")
        self.distortion = coeffs
        self.valid_mask = np.ones((K.height, K.width), dtype=bool)
        self._maps = None
        if coeffs.size and np.any(coeffs != 0):
            import cv2
            matrix = np.array([[K.fx, 0.0, K.cx], [0.0, K.fy, K.cy],
                               [0.0, 0.0, 1.0]], dtype=np.float64)
            self._maps = cv2.initUndistortRectifyMap(
                matrix, coeffs, None, matrix, (K.width, K.height), cv2.CV_32FC1,
            )
            map_x, map_y = self._maps
            self.valid_mask = (np.isfinite(map_x) & np.isfinite(map_y)
                               & (map_x >= 0) & (map_x <= K.width - 1)
                               & (map_y >= 0) & (map_y <= K.height - 1))

    def rectify(self, image: np.ndarray) -> tuple[np.ndarray, Intrinsics]:
        """Return a rectified RGB image and its pinhole intrinsics."""
        image = np.asarray(image)
        if image.shape != (self.K.height, self.K.width, 3) or image.dtype != np.uint8:
            raise ValueError("rectification requires capture-size RGB uint8 image")
        if self._maps is None:
            return image, self.K
        import cv2
        result = cv2.remap(image, self._maps[0], self._maps[1], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return result, self.K

    def rectify_labels(self, mask: np.ndarray, ignore_value: int = 255) -> np.ndarray:
        """Remap dense uint8 ground-truth labels with nearest sampling."""
        labels = np.asarray(mask)
        if labels.shape != (self.K.height, self.K.width) or labels.dtype != np.uint8:
            raise ValueError("rectification requires image-size uint8 labels")
        if not 0 <= int(ignore_value) <= 255:
            raise ValueError("label ignore_value must fit uint8")
        if self._maps is None:
            return labels.copy()
        import cv2
        result = cv2.remap(labels, self._maps[0], self._maps[1], cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=int(ignore_value))
        result[~self.valid_mask] = int(ignore_value)
        return result

    def rectify_depth(self, depth: np.ndarray) -> np.ndarray:
        """Remap camera Z-depth GT to rectified rays; unsupported pixels are NaN.

        Nearest sampling preserves measured depth values and avoids blending
        foreground/background across an occlusion boundary.
        """
        values = np.asarray(depth, dtype=np.float32)
        if values.shape != (self.K.height, self.K.width):
            raise ValueError("rectification requires image-size depth")
        values = np.where(np.isfinite(values) & (values > 0), values, np.nan).astype(np.float32)
        if self._maps is None:
            return values
        import cv2
        result = cv2.remap(values, self._maps[0], self._maps[1], cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
        result[~self.valid_mask] = np.nan
        return result


@dataclass(frozen=True)
class ProcessingSize:
    """Processing resolution derived from a capture resolution."""

    width: int
    height: int
    source_width: int
    source_height: int

    @property
    def resized(self) -> bool:
        return (self.width, self.height) != (self.source_width, self.source_height)

    @property
    def scale_x(self) -> float:
        return self.width / float(self.source_width)

    @property
    def scale_y(self) -> float:
        return self.height / float(self.source_height)


def processing_size(
    width: int,
    height: int,
    max_width: int = DEFAULT_PROC_WIDTH,
) -> ProcessingSize:
    """Return an even, aspect-preserving processing size capped at ``max_width``."""
    src_w, src_h = int(width), int(height)
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"capture size must be positive, got {width}x{height}")
    cap = int(max_width)
    if cap < MIN_PROC_WIDTH:
        raise ValueError(
            f"max_width must be at least {MIN_PROC_WIDTH}, got {max_width!r}"
        )
    if src_w <= cap:
        return ProcessingSize(src_w, src_h, src_w, src_h)

    scale = cap / float(src_w)
    out_w = cap - (cap % 2)
    out_h = int(round(src_h * scale))
    out_h -= out_h % 2
    if out_h <= 0:
        raise ValueError(f"capture size {width}x{height} cannot be downscaled")
    return ProcessingSize(out_w, out_h, src_w, src_h)


def scale_calibration(
    K: Intrinsics,
    processing: ProcessingSize,
) -> Intrinsics:
    """Scale calibrated intrinsics to the processing resolution."""
    if (K.width, K.height) == (processing.width, processing.height):
        return K
    sx = processing.width / float(K.width)
    sy = processing.height / float(K.height)
    deviation = abs(sx - sy) / max(sx, sy)
    if deviation > MAX_ASPECT_DEVIATION:
        raise ValueError(
            "processing resize would change the aspect ratio "
            f"({deviation:.1%}); calibrate at the capture resolution and keep "
            "the same aspect ratio"
        )
    return scale_intrinsics(K, sx, sy)


def intrinsics_from_hfov(width: int, height: int, hfov_deg: float) -> Intrinsics:
    """Build demo intrinsics from an assumed horizontal field of view.

    This is an explicit, labelled fallback for a camera that has not been
    calibrated. It is never presented as a measurement.
    """
    fov = float(hfov_deg)
    if not 30.0 <= fov <= 150.0:
        raise ValueError(f"hfov_deg must be in [30, 150], got {hfov_deg!r}")
    return Intrinsics.from_fov(width=int(width), height=int(height), hfov_deg=fov)


def provenance_is_measured(provenance: str | None) -> bool:
    """Return True only for intrinsics measured from a physical camera."""
    value = (provenance or "").strip().lower()
    return value in ("calibrated", "measured", "physical", "real")


__all__ = [
    "DEFAULT_PROC_WIDTH",
    "FrameRectifier",
    "ProcessingSize",
    "intrinsics_from_hfov",
    "processing_size",
    "provenance_is_measured",
    "scale_calibration",
]
