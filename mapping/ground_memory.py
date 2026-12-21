"""Sparse ground-history restrictions, with no historical free-space votes.

Remembered points are already transformed into the current camera frame by
the motion-checked observer. Their own XYZ, rather than current occluder depth,
locates the cells. The only permitted grid transition is FREE -> UNCERTAIN.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from geometry.frames import camera_to_ground
from mapping.grid import CELL_FREE, CELL_UNCERTAIN, MapConfig, world_to_cell
from perception.ground_memory import GroundMemoryResult


@dataclass(frozen=True)
class GroundMemoryVetoResult:
    grid: np.ndarray
    veto_mask: np.ndarray
    eligible_points: int
    vetoed_cells: int


def _finite_number(value: object, name: str) -> float:
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def apply_ground_memory_veto(
    grid: np.ndarray,
    memory: GroundMemoryResult,
    *,
    plane_normal_c: np.ndarray,
    mount_height_m: float,
    cfg: MapConfig,
    timestamp_s: float,
) -> GroundMemoryVetoResult:
    """Return an owned grid with sparse unconfirmed cells made non-traversable.

    Malformed evidence raises ValueError so the caller can stop explicitly.
    Valid initial/reset frames and expired/out-of-map samples are no-ops.
    No mask fill, dilation, obstacle clearing, or free-space promotion occurs.
    """
    if not isinstance(cfg, MapConfig):
        raise ValueError("cfg must be a MapConfig")
    settings = {name: _finite_number(getattr(cfg, name), f"cfg.{name}")
                for name in ("res", "x_min", "x_max", "y_min", "y_max")}
    if (settings["res"] <= 0 or settings["x_min"] >= settings["x_max"]
            or settings["y_min"] >= settings["y_max"]):
        raise ValueError("map bounds and resolution must define a positive grid")
    spans = ((settings["x_max"] - settings["x_min"]) / settings["res"],
             (settings["y_max"] - settings["y_min"]) / settings["res"])
    if not all(math.isfinite(span) for span in spans):
        raise ValueError("map dimensions must be finite")
    if min(cfg.shape) < 1:
        raise ValueError("map configuration must contain cells")
    source = np.asarray(grid)
    if (source.shape != cfg.shape or source.dtype.kind not in "ui"
            or np.any((source < 0) | (source > 3))):
        raise ValueError("grid must match cfg.shape and contain integer cell states 0..3")
    if not isinstance(memory, GroundMemoryResult):
        raise ValueError("memory must be a GroundMemoryResult")
    timestamp = _finite_number(timestamp_s, "timestamp_s")
    evidence_timestamp = _finite_number(memory.timestamp_s, "memory.timestamp_s")
    if timestamp != evidence_timestamp:
        raise ValueError("memory timestamp must match the current frame")
    ttl = _finite_number(memory.ttl_s, "memory.ttl_s")
    if not 0 < ttl <= 2:
        raise ValueError("memory TTL must be in (0, 2] seconds")
    height = _finite_number(mount_height_m, "mount_height_m")
    if height <= 0:
        raise ValueError("mount height must be positive")
    normal = np.asarray(plane_normal_c)
    if (normal.shape != (3,) or normal.dtype.kind not in "fiu"
            or not np.isfinite(normal).all() or normal[1] <= 0
            or not np.isclose(np.linalg.norm(normal), 1.0, rtol=0, atol=1e-4)):
        raise ValueError("plane normal must be a finite downward unit vector")
    points = np.asarray(memory.unconfirmed_points_c)
    observed = np.asarray(memory.unconfirmed_observed_at_s)
    if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) > 5000
            or points.dtype.kind != "f" or not np.isfinite(points).all()
            or np.any(points[:, 2] <= 0)):
        raise ValueError("unconfirmed points must be finite floating (N, 3), N <= 5000, with positive camera depth")
    if (observed.shape != (len(points),) or observed.dtype.kind != "f"
            or not np.isfinite(observed).all() or np.any(observed >= timestamp)):
        raise ValueError("original observation times must be finite floating (N,) and older than the frame")
    if memory.status not in ("OK", "INITIAL", "RESET"):
        raise ValueError("unknown memory status")
    if len(points) and (memory.status != "OK" or memory.motion_status != "OK"):
        raise ValueError("unconfirmed history requires current accepted motion")
    eligible = timestamp - observed < ttl
    points = points[eligible]
    result = np.array(source, copy=True)
    veto_mask = np.zeros(source.shape, dtype=bool)
    if len(points):
        points_g = camera_to_ground(points, normal, height)
        if not np.isfinite(points_g).all():
            raise ValueError("remembered ground coordinates must be finite")
        # Filter before integer conversion: even finite but extreme coordinates
        # must never overflow a cell-index cast or wrap into a valid cell.
        bounded = ((points_g[:, 0] >= cfg.x_min) & (points_g[:, 0] < cfg.x_max)
                   & (points_g[:, 1] >= cfg.y_min) & (points_g[:, 1] < cfg.y_max))
        col, row = world_to_cell(points_g[bounded, 0], points_g[bounded, 1], cfg)
        inside = (col >= 0) & (col < cfg.n_cols) & (row >= 0) & (row < cfg.n_rows)
        col, row = col[inside], row[inside]
        free = source[row, col] == CELL_FREE
        veto_mask[row[free], col[free]] = True
        result[veto_mask] = CELL_UNCERTAIN
    return GroundMemoryVetoResult(result, veto_mask, len(points), int(veto_mask.sum()))


__all__ = ["GroundMemoryVetoResult", "apply_ground_memory_veto"]
