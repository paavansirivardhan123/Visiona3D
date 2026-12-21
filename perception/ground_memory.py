"""Short-lived RGB-D ground memory with conservative restriction evidence.

Cached points are in the preceding camera frame, never the display trail's
coordinate system. Accepted motion maps them as ``p_current = R p_previous+t``.
The returned history cannot certify ground or authorize movement. Optional
mapping integration may only restrict cells using remembered metric points.
All thresholds below are experimental, not a validated visual-odometry policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import cv2
import numpy as np

from core.config import Intrinsics


@dataclass(frozen=True)
class GroundMemoryConfig:
    max_points: int = 5000
    max_features: int = 300
    ttl_s: float = 1.5
    max_gap_s: float = 1.0
    min_tracks: int = 20
    min_inliers: int = 15
    min_inlier_ratio: float = 0.65
    fb_error_px: float = 1.0
    reprojection_error_px: float = 2.0
    min_spread_fraction: float = 0.15
    min_hull_fraction: float = 0.04
    max_translation_m: float = 0.5
    max_speed_mps: float = 2.0
    max_rotation_deg: float = 15.0
    max_rotation_speed_deg_s: float = 90.0
    depth_absolute_tolerance_m: float = 0.15
    depth_relative_tolerance: float = 0.15
    min_depth_consistency: float = 0.75
    min_depth_m: float = 0.2
    max_depth_m: float = 10.0
    max_scale_change_fraction: float = 0.10

    def __post_init__(self) -> None:
        for name in ("max_points", "max_features", "min_tracks", "min_inliers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_points > 5000 or self.max_features > 300:
            raise ValueError("ground memory is bounded to 5000 points and 300 features")
        if self.min_inliers < 6 or self.min_tracks < self.min_inliers or self.max_features < self.min_tracks:
            raise ValueError("require max_features >= min_tracks >= min_inliers >= 6")
        for name, value in vars(self).items():
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.ttl_s > 2 or self.max_gap_s > 2:
            raise ValueError("ground memory TTL and maximum gap must not exceed 2 seconds")
        for name in ("min_inlier_ratio", "min_spread_fraction", "min_hull_fraction", "min_depth_consistency", "max_scale_change_fraction"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be at most 1")
        if self.min_depth_m >= self.max_depth_m:
            raise ValueError("min_depth_m must be below max_depth_m")


@dataclass(frozen=True)
class MotionFrame:
    gray: np.ndarray
    depth_m: np.ndarray
    static_mask: np.ndarray


@dataclass
class MotionEstimate:
    rotation: np.ndarray | None = None
    translation: np.ndarray | None = None
    status: str = "unavailable"
    inliers: int = 0
    tracks: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class GroundMemoryResult:
    visible_current: np.ndarray
    previously_observed_occluded: np.ndarray
    unknown: np.ndarray
    previously_observed_visible: np.ndarray
    status: str
    motion_status: str
    counts: dict[str, int]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    unconfirmed_points_c: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.float64))
    unconfirmed_observed_at_s: np.ndarray = field(default_factory=lambda: np.empty(0, np.float64))
    timestamp_s: float | None = None
    ttl_s: float = 1.5

    def __post_init__(self) -> None:
        # Do not expose cache storage, including on empty/reset frames. The
        # mapping boundary validates values again before applying restrictions.
        for name in ("unconfirmed_points_c", "unconfirmed_observed_at_s"):
            owned = np.array(getattr(self, name), copy=True, order="C")
            owned.setflags(write=False)
            setattr(self, name, owned)

    def to_dict(self) -> dict[str, Any]:
        return {"mode": "observation_only", "status": self.status,
                "motion_status": self.motion_status, "counts": dict(self.counts),
                "diagnostics": dict(self.diagnostics), "timestamp_s": self.timestamp_s,
                "ttl_s": self.ttl_s, "unconfirmed_points": len(self.unconfirmed_points_c)}


def _sample(array: np.ndarray, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = array.shape[:2]
    finite = np.isfinite(pixels).all(axis=1)
    bounded = finite & (pixels[:, 0] >= 0) & (pixels[:, 0] <= width - 1) & (pixels[:, 1] >= 0) & (pixels[:, 1] <= height - 1)
    indices = np.rint(np.clip(np.where(np.isfinite(pixels), pixels, 0), [0, 0], [width - 1, height - 1])).astype(np.int64)
    values = array[np.clip(indices[:, 1], 0, height - 1), np.clip(indices[:, 0], 0, width - 1)]
    return values, bounded


def _backproject_pixels(pixels: np.ndarray, depth: np.ndarray, K: Intrinsics) -> np.ndarray:
    return np.column_stack(((pixels[:, 0] - K.cx) * depth / K.fx,
                            (pixels[:, 1] - K.cy) * depth / K.fy, depth))


def _pose_problem(motion: MotionEstimate, cfg: GroundMemoryConfig, dt_s: float) -> str | None:
    if motion.status != "OK":
        return motion.status
    if (isinstance(motion.inliers, bool) or isinstance(motion.tracks, bool)
            or not isinstance(motion.inliers, (int, np.integer)) or not isinstance(motion.tracks, (int, np.integer))):
        return "invalid_inlier_counts"
    if motion.inliers < cfg.min_inliers or motion.tracks < cfg.min_tracks:
        return "insufficient_inliers"
    if motion.inliers > motion.tracks or motion.inliers / motion.tracks < cfg.min_inlier_ratio:
        return "low_inlier_ratio"
    try:
        rotation = np.asarray(motion.rotation, dtype=np.float64)
        translation = np.asarray(motion.translation, dtype=np.float64)
    except (ValueError, TypeError):
        return "invalid_pose"
    if rotation.shape != (3, 3) or translation.size != 3 or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        return "invalid_pose"
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4):
        return "invalid_rotation"
    angle = math.degrees(math.acos(float(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))
    if angle > min(cfg.max_rotation_deg, max(2.0, cfg.max_rotation_speed_deg_s * dt_s)):
        return "excessive_rotation"
    if np.linalg.norm(translation) > min(cfg.max_translation_m, max(0.05, cfg.max_speed_mps * dt_s)):
        return "excessive_translation"
    return None


class RGBDMotionEstimator:
    """Bounded sparse LK + PnP with current-depth and spatial support checks."""

    def __init__(self, config: GroundMemoryConfig | None = None) -> None:
        self.config = config or GroundMemoryConfig()

    def estimate(self, previous: MotionFrame, current: MotionFrame, K: Intrinsics, dt_s: float) -> MotionEstimate:
        cfg = self.config
        try:
            # Avoid fitting feature patches across invalid/depth-discontinuity
            # boundaries. This mask is owned; caller masks are never mutated.
            support = cv2.erode(previous.static_mask.astype(np.uint8), np.ones((3, 3), np.uint8))
            depth_for_filter = np.where(previous.static_mask, previous.depth_m, 0).astype(np.float32)
            spread = cv2.dilate(depth_for_filter, np.ones((3, 3), np.uint8)) - cv2.erode(depth_for_filter, np.ones((3, 3), np.uint8))
            support[spread > cfg.depth_absolute_tolerance_m + cfg.depth_relative_tolerance * previous.depth_m] = 0
            corners = cv2.goodFeaturesToTrack(previous.gray, maxCorners=cfg.max_features,
                                             qualityLevel=0.01, minDistance=7, mask=support, blockSize=5)
            if corners is None or len(corners) < cfg.min_tracks:
                return MotionEstimate(status="low_texture")
            lk = {"winSize": (21, 21), "maxLevel": 3,
                  "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)}
            forward, ok_forward, _ = cv2.calcOpticalFlowPyrLK(previous.gray, current.gray, corners, None, **lk)
            if forward is None or ok_forward is None or not np.isfinite(forward).all():
                return MotionEstimate(status="flow_failed")
            backward, ok_backward, _ = cv2.calcOpticalFlowPyrLK(current.gray, previous.gray, forward, None, **lk)
            if backward is None or ok_backward is None:
                return MotionEstimate(status="flow_failed")
            before, after = corners.reshape(-1, 2), forward.reshape(-1, 2)
            valid = (ok_forward.ravel() != 0) & (ok_backward.ravel() != 0)
            valid &= np.linalg.norm(before - backward.reshape(-1, 2), axis=1) <= cfg.fb_error_px
            current_static, in_image = _sample(current.static_mask, after)
            previous_depth, _ = _sample(previous.depth_m, before)
            current_depth, _ = _sample(current.depth_m, after)
            valid &= in_image & current_static & np.isfinite(previous_depth) & np.isfinite(current_depth)
            before, after = before[valid], after[valid]
            previous_depth, current_depth = previous_depth[valid], current_depth[valid]
            if len(before) < cfg.min_tracks:
                return MotionEstimate(status="insufficient_tracks", tracks=len(before))
            objects = _backproject_pixels(before, previous_depth, K).astype(np.float64)
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                objects, after.astype(np.float64), K.as_matrix(), None,
                iterationsCount=100, reprojectionError=cfg.reprojection_error_px,
                confidence=0.99, flags=cv2.SOLVEPNP_EPNP,
            )
            count = 0 if inliers is None else len(inliers)
            if not success or inliers is None or count < cfg.min_inliers or count / len(before) < cfg.min_inlier_ratio:
                return MotionEstimate(status="pnp_failed", tracks=len(before), inliers=count)
            selected = inliers.ravel()
            image_points = after[selected].astype(np.float64)
            height, width = current.gray.shape
            span = np.ptp(image_points, axis=0) / np.array([width, height])
            hull_fraction = cv2.contourArea(cv2.convexHull(image_points.astype(np.float32))) / (width * height)
            if np.min(span) < cfg.min_spread_fraction or hull_fraction < cfg.min_hull_fraction:
                return MotionEstimate(status="poor_spatial_support", tracks=len(before), inliers=count)
            refined, rvec, tvec = cv2.solvePnP(objects[selected], image_points, K.as_matrix(), None,
                                            rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            if not refined:
                return MotionEstimate(status="pnp_refinement_failed", tracks=len(before), inliers=count)
            projected, _ = cv2.projectPoints(objects[selected], rvec, tvec, K.as_matrix(), None)
            errors = np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)
            if not np.isfinite(errors).all() or np.percentile(errors, 95) > cfg.reprojection_error_px:
                return MotionEstimate(status="reprojection_failed", tracks=len(before), inliers=count)
            rotation, _ = cv2.Rodrigues(rvec)
            translation = np.asarray(tvec).reshape(3)
            transformed = objects[selected] @ rotation.T + translation
            depths = current_depth[selected]
            tolerance = cfg.depth_absolute_tolerance_m + cfg.depth_relative_tolerance * depths
            consistent = (transformed[:, 2] > cfg.min_depth_m) & (np.abs(transformed[:, 2] - depths) <= tolerance)
            consistency = float(np.mean(consistent))
            diagnostics = {"depth_consistency": consistency, "reprojection_p95_px": float(np.percentile(errors, 95)),
                           "hull_fraction": float(hull_fraction)}
            if consistency < cfg.min_depth_consistency:
                return MotionEstimate(status="depth_inconsistent", tracks=len(before), inliers=count, diagnostics=diagnostics)
            motion = MotionEstimate(rotation, translation, "OK", count, len(before), diagnostics)
            problem = _pose_problem(motion, cfg, dt_s)
            if problem:
                motion.status = problem
            return motion
        except (cv2.error, ValueError, TypeError, FloatingPointError) as exc:
            return MotionEstimate(status="motion_error", diagnostics={"error": type(exc).__name__})


class GroundMemory:
    """Sparse history; fresh certification is the only source of new points."""

    def __init__(self, K: Intrinsics, config: GroundMemoryConfig | None = None, motion_estimator: Any | None = None) -> None:
        values = (K.fx, K.fy, K.cx, K.cy)
        if not all(math.isfinite(float(value)) for value in values) or K.fx <= 0 or K.fy <= 0 or K.width < 1 or K.height < 1:
            raise ValueError("ground memory requires finite valid pinhole intrinsics")
        self.K = K
        self.config = config or GroundMemoryConfig()
        self.motion_estimator = motion_estimator or RGBDMotionEstimator(self.config)
        self.reset()

    def reset(self, reason: str = "manual") -> None:
        self._points = np.empty((0, 3), np.float64)
        self._observed_at = np.empty(0, np.float64)
        self._previous: MotionFrame | None = None
        self._timestamp: float | None = None
        self._scale: float | None = None
        self._reset_reason = reason

    @staticmethod
    def _mask(value: np.ndarray | None, shape: tuple[int, int], name: str, default: bool) -> np.ndarray:
        if value is None:
            return np.full(shape, default, bool)
        result = np.asarray(value)
        if result.shape != shape or result.dtype != bool:
            raise ValueError(f"{name} must be an image-size boolean mask")
        return result.copy()

    def _result(self, visible: np.ndarray, occluded: np.ndarray, historical_visible: np.ndarray,
                status: str, motion_status: str, diagnostics: dict | None = None, *,
                timestamp_s: float | None = None, unconfirmed_points_c: np.ndarray | None = None,
                unconfirmed_observed_at_s: np.ndarray | None = None) -> GroundMemoryResult:
        occluded &= ~visible
        unknown = ~(visible | occluded)
        counts = {"visible_current": int(visible.sum()), "previously_observed_occluded": int(occluded.sum()),
                  "unknown": int(unknown.sum()), "previously_observed_visible": int(historical_visible.sum()),
                  "stored_points": len(self._points)}
        return GroundMemoryResult(visible.copy(), occluded.copy(), unknown, historical_visible.copy(),
                                  status, motion_status, counts, diagnostics or {},
                                  np.empty((0, 3), np.float64) if unconfirmed_points_c is None else unconfirmed_points_c,
                                  np.empty(0, np.float64) if unconfirmed_observed_at_s is None else unconfirmed_observed_at_s,
                                  timestamp_s, self.config.ttl_s)

    def update(self, image_rgb: np.ndarray, depth_m: np.ndarray | None, certified_floor: np.ndarray | None,
               timestamp_s: float, *, static_mask: np.ndarray | None = None, geometry_valid: bool = True,
               sky_mask: np.ndarray | None = None, detector_veto: np.ndarray | None = None,
               image_support_mask: np.ndarray | None = None, depth_valid_mask: np.ndarray | None = None,
               scale_factor: float | None = None) -> GroundMemoryResult:
        image = np.asarray(image_rgb)
        shape = (self.K.height, self.K.width)
        if image.shape != (*shape, 3) or image.dtype != np.uint8:
            raise ValueError("ground memory expects intrinsic-size RGB uint8 image")
        empty = np.zeros(shape, bool)
        valid_timestamp = (not isinstance(timestamp_s, (bool, np.bool_))
                           and isinstance(timestamp_s, (int, float, np.integer, np.floating))
                           and math.isfinite(timestamp_s))
        result_timestamp = float(timestamp_s) if valid_timestamp else None
        if not geometry_valid or not valid_timestamp or (scale_factor is not None and (not math.isfinite(scale_factor) or scale_factor <= 0)):
            self.reset("invalid_geometry")
            return self._result(empty, empty.copy(), empty.copy(), "RESET", "invalid_geometry",
                                timestamp_s=result_timestamp)
        depth = np.asarray(depth_m, dtype=np.float32)
        if depth.shape != shape:
            raise ValueError("ground memory depth must match the image")
        depth = depth.copy()
        support = self._mask(image_support_mask, shape, "image_support_mask", True)
        sky = self._mask(sky_mask, shape, "sky_mask", False)
        detector = self._mask(detector_veto, shape, "detector_veto", False)
        depth_valid = self._mask(depth_valid_mask, shape, "depth_valid_mask", True)
        depth_valid &= support & ~sky & np.isfinite(depth) & (depth >= self.config.min_depth_m) & (depth <= self.config.max_depth_m)
        static = self._mask(static_mask, shape, "static_mask", True) & depth_valid & ~detector
        visible = self._mask(certified_floor, shape, "certified_floor", False) & depth_valid & ~detector
        current = MotionFrame(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).copy(), depth, static)
        occluded, historical_visible = empty.copy(), empty.copy()
        unconfirmed_points_c = np.empty((0, 3), np.float64)
        unconfirmed_observed_at_s = np.empty(0, np.float64)
        status, motion_status, diagnostics = "INITIAL", "initial", {}
        if not np.any(depth_valid):
            self.reset("invalid_depth")
            return self._result(empty, occluded, historical_visible, "RESET", "invalid_depth",
                                timestamp_s=result_timestamp)
        if self._previous is not None:
            dt_s = timestamp_s - self._timestamp
            reason = None
            if dt_s <= 0 or dt_s > self.config.max_gap_s:
                reason = "timestamp_gap"
            elif scale_factor is not None and self._scale is not None and abs(scale_factor / self._scale - 1) > self.config.max_scale_change_fraction:
                reason = "scale_changed"
            else:
                difference = float(np.mean(np.abs(current.gray.astype(np.float32) - self._previous.gray))) / 255
                previous_hist = np.histogram(self._previous.gray, bins=32, range=(0, 256))[0] / self._previous.gray.size
                current_hist = np.histogram(current.gray, bins=32, range=(0, 256))[0] / current.gray.size
                histogram_distance = float(np.sum(np.abs(previous_hist - current_hist))) / 2
                if difference > 0.25 and histogram_distance > 0.35:
                    reason = "scene_cut"
            if reason is None:
                try:
                    motion = self.motion_estimator.estimate(self._previous, current, self.K, dt_s)
                    if not isinstance(motion, MotionEstimate):
                        motion = MotionEstimate(status="invalid_motion_result")
                except Exception as exc:
                    motion = MotionEstimate(status="motion_error", diagnostics={"error": type(exc).__name__})
                reason = _pose_problem(motion, self.config, dt_s)
                diagnostics = {"tracks": int(motion.tracks), "inliers": int(motion.inliers), **motion.diagnostics}
            if reason is not None:
                self.reset(reason)
                status, motion_status = "RESET", reason
            else:
                status, motion_status = "OK", "OK"
                points = self._points @ np.asarray(motion.rotation).T + np.asarray(motion.translation).reshape(3)
                ages = timestamp_s - self._observed_at
                keep = (np.isfinite(points).all(axis=1) & (points[:, 2] >= self.config.min_depth_m)
                        & (points[:, 2] <= self.config.max_depth_m) & (ages >= 0) & (ages < self.config.ttl_s))
                points, observed_at = points[keep], self._observed_at[keep]
                with np.errstate(divide="ignore", invalid="ignore"):
                    pixels = np.column_stack((self.K.fx * points[:, 0] / points[:, 2] + self.K.cx,
                                              self.K.fy * points[:, 1] / points[:, 2] + self.K.cy))
                allowed, in_image = _sample(support & ~sky, pixels)
                points, pixels, observed_at = points[in_image & allowed], pixels[in_image & allowed], observed_at[in_image & allowed]
                measured, _ = _sample(depth, pixels)
                measured_valid, _ = _sample(depth_valid, pixels)
                current_floor, _ = _sample(visible, pixels)
                tolerance = self.config.depth_absolute_tolerance_m + self.config.depth_relative_tolerance * measured
                blocked = measured_valid & (points[:, 2] - measured > tolerance) & ~current_floor
                consistent = measured_valid & (np.abs(points[:, 2] - measured) <= tolerance) & ~current_floor
                indices = np.rint(pixels).astype(np.int64)
                occluded[indices[blocked, 1], indices[blocked, 0]] = True
                historical_visible[indices[consistent, 1], indices[consistent, 0]] = True
                unconfirmed = blocked | consistent
                unconfirmed_points_c = points[unconfirmed]
                unconfirmed_observed_at_s = observed_at[unconfirmed]
                # Current floor will be re-observed below. If current depth
                # contradicts old floor without an occluder, discard it. An
                # unknown depth may retain an unrendered point until its TTL.
                # A depth-consistent observation without fresh certification
                # stays unconfirmed until its ORIGINAL TTL. It never becomes
                # current floor and cannot acquire a refreshed timestamp.
                retain = (blocked | consistent | ~measured_valid) & ~current_floor
                self._points, self._observed_at = points[retain], observed_at[retain]
        # Seed only fresh certified floor, never inferred or occluded history.
        ys, xs = np.nonzero(visible)
        candidates = len(xs)
        budget = self.config.max_points
        new_count = min(candidates, max(1, budget // 2) if len(self._points) else budget)
        old_count = min(len(self._points), budget - new_count)
        new_count = min(candidates, budget - old_count)
        if old_count < len(self._points):
            selected = np.linspace(0, len(self._points) - 1, old_count, dtype=int)
            self._points, self._observed_at = self._points[selected], self._observed_at[selected]
        if new_count:
            selected = np.linspace(0, candidates - 1, new_count, dtype=int)
            pixels = np.column_stack((xs[selected], ys[selected]))
            fresh = _backproject_pixels(pixels, depth[ys[selected], xs[selected]], self.K)
            self._points = np.concatenate((self._points, fresh))
            self._observed_at = np.concatenate((self._observed_at, np.full(new_count, timestamp_s)))
        self._previous, self._timestamp, self._scale = current, float(timestamp_s), scale_factor
        return self._result(visible, occluded, historical_visible, status, motion_status, diagnostics,
                            timestamp_s=result_timestamp, unconfirmed_points_c=unconfirmed_points_c,
                            unconfirmed_observed_at_s=unconfirmed_observed_at_s)


__all__ = ["GroundMemory", "GroundMemoryConfig", "GroundMemoryResult", "MotionFrame", "MotionEstimate", "RGBDMotionEstimator"]
