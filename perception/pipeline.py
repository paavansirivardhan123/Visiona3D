"""Synchronous, non-raising perception pipeline.

``PerceptionPipeline.run`` calls segmentation, depth and detection backends,
sanitises depth, then lifts floor/wall/obstacle pixels to metric 3D using the
existing geometry package. Backend failures never propagate: they are reported
as status codes in :class:`FrameOutputs`.
"""

from __future__ import annotations

import time
import threading
import math
from copy import deepcopy
from typing import Any, Optional
import numpy as np

from core.config import Intrinsics, MountConfig, RansacConfig
from geometry.ground_plane import FitStatus
from geometry.lift import LiftResult, lift_frame
from geometry.scale import ScaleEstimator
from perception.interfaces import DepthOutput, Det2D, FrameOutputs, SegOutput
from perception.detector_veto import detection_veto_mask
from perception.execution import BackendResult, SameFrameExecutor
from perception.postprocess import map_back, plain_resize_info, sanitize_depth


def align_depth_to_image(depth_m: np.ndarray, image_hw: tuple[int, int]) -> np.ndarray:
    """Defensively map a model-resolution depth map back to the original image.

    Backends normally return original-resolution depth; this fallback keeps the
    pipeline correct when a backend returns a model-resolution map.
    """
    arr = np.asarray(depth_m, dtype=np.float32)
    h, w = int(image_hw[0]), int(image_hw[1])
    if arr.shape == (h, w):
        return arr
    if arr.ndim != 2:
        raise ValueError(f"depth must be 2D, got {arr.shape}")
    info = plain_resize_info(h, w, arr.shape[0], arr.shape[1])
    return map_back(arr, info, kind="depth")


def _error_code(stage: str, exc: BaseException) -> str:
    return f"error:{stage}:{type(exc).__name__}:{exc}"


class PerceptionPipeline:
    """Synchronous perception pipeline with per-stage timings and status codes."""

    def __init__(
        self,
        seg: Any,
        depth: Any,
        detector: Any,
        K: Intrinsics,
        mount: MountConfig,
        estimator: ScaleEstimator,
        rng: Optional[np.random.Generator] = None,
        ransac_cfg: Optional[RansacConfig] = None,
        conformal_depth: Any | None = None,
        floor_threshold: float | None = None,
        tau0_m: float = 0.10,
        tau1: float = 0.02,
        conformal_depth_is_scaled: bool = False,
        parallel_inference: bool = False,
        joint_perception: Any | None = None,
    ) -> None:
        if joint_perception is not None and (seg is not None or detector is not None):
            raise ValueError("joint_perception replaces both segmentation and detector backends")
        self.seg = seg
        self.depth = depth
        self.detector = detector
        self.joint_perception = joint_perception
        self.K = K
        self.mount = mount
        self.estimator = estimator
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._initial_rng_state = deepcopy(self.rng.bit_generator.state)
        self.ransac_cfg = ransac_cfg
        self.conformal_depth = conformal_depth
        self.floor_threshold = floor_threshold
        self.tau0_m = float(tau0_m)
        self.tau1 = float(tau1)
        self.conformal_depth_is_scaled = bool(conformal_depth_is_scaled)
        self._execution = SameFrameExecutor(parallel=parallel_inference)
        self._run_lock = threading.Lock()

    def run(
        self,
        image_rgb: np.ndarray,
        **kwargs: Any,
    ) -> FrameOutputs:
        """Run one frame; overlapping calls fail closed without sharing state."""
        if not self._run_lock.acquire(blocking=False):
            image = np.asarray(image_rgb)
            hw = image.shape[:2] if image.ndim >= 2 else (0, 0)
            return FrameOutputs(tuple(hw), None, None, [], None,
                                statuses={"execution": "error:execution:busy"})
        try:
            return self._run(image_rgb, **kwargs)
        finally:
            self._run_lock.release()

    def _run(
        self,
        image_rgb: np.ndarray,
        *,
        conformal_depth: Any | None = None,
        floor_threshold: float | None = None,
        tau0_m: float | None = None,
        tau1: float | None = None,
        image_support_mask: np.ndarray | None = None,
        deadline_s: float | None = None,
    ) -> FrameOutputs:
        """Run all stages. Never raises; failures become status codes."""
        timings: dict[str, float] = {}
        statuses: dict[str, str] = {}
        overall_start = time.perf_counter()

        cdepth = conformal_depth if conformal_depth is not None else self.conformal_depth
        fthresh = floor_threshold if floor_threshold is not None else self.floor_threshold
        t0 = tau0_m if tau0_m is not None else self.tau0_m
        t1 = tau1 if tau1 is not None else self.tau1

        seg_output: SegOutput | None = None
        depth_output: DepthOutput | None = None
        detections: list[Det2D] = []
        lift_result: LiftResult | None = None
        certified_final: np.ndarray | None = None
        vetoed: np.ndarray | None = None
        pessimistic_pointmap_g: np.ndarray | None = None
        conformal_upper_pointmap_g: np.ndarray | None = None
        detector_veto: np.ndarray | None = None

        image = np.asarray(image_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            image_hw = image.shape[:2] if image.ndim >= 2 else (0, 0)
            statuses["input"] = (
                "error:input:expected RGB uint8 (H, W, 3), got "
                f"{image.shape} {image.dtype}"
            )
            for stage in ("seg", "depth", "detector", "lift"):
                statuses[stage] = "skipped:invalid input"
            return FrameOutputs(
                image_size=(int(image_hw[0]), int(image_hw[1])),
                seg=None,
                depth=None,
                detections=[],
                lift=None,
                timings={"total": (time.perf_counter() - overall_start) * 1000.0},
                statuses=statuses,
            )

        h, w = int(image.shape[0]), int(image.shape[1])
        if deadline_s is not None and (
            isinstance(deadline_s, (bool, np.bool_))
            or not isinstance(deadline_s, (int, float, np.floating))
            or not math.isfinite(deadline_s)
        ):
            statuses["input"] = "error:input:deadline must be a finite monotonic timestamp"
            return FrameOutputs((h, w), None, None, [], None,
                                timings={"total": (time.perf_counter() - overall_start) * 1000.0},
                                statuses=statuses)
        if deadline_s is not None and time.monotonic() >= deadline_s:
            statuses["freshness"] = "expired:before inference"
            for stage in ("seg", "depth", "detector", "lift"):
                statuses[stage] = "skipped:frame expired"
            return FrameOutputs((h, w), None, None, [], None,
                                timings={"total": (time.perf_counter() - overall_start) * 1000.0},
                                statuses=statuses)
        support = np.ones((h, w), dtype=bool)
        if image_support_mask is not None:
            candidate_support = np.asarray(image_support_mask)
            if candidate_support.shape != (h, w) or candidate_support.dtype != bool:
                statuses["input"] = "error:input:invalid image support mask"
                return FrameOutputs((h, w), None, None, [], None,
                                    timings={"total": (time.perf_counter() - overall_start) * 1000.0},
                                    statuses=statuses)
            support = candidate_support

        # Only independent raw model calls may overlap. Validation, sky-depth
        # sanitation, detector veto, and stateful geometry remain ordered.
        start = time.perf_counter()
        try:
            backend_results = self._execution.run(
                {"seg": self.joint_perception if self.joint_perception is not None else self.seg,
                 "depth": self.depth, "detector": self.detector}, image
            )
        except Exception as exc:
            statuses["execution"] = _error_code("execution", exc)
            for stage in ("seg", "depth", "detector", "lift"):
                statuses[stage] = "skipped:execution unavailable"
            return FrameOutputs((h, w), None, None, [], None,
                                timings={"total": (time.perf_counter() - overall_start) * 1000.0},
                                statuses=statuses)
        timings["inference"] = (time.perf_counter() - start) * 1000.0
        if self.joint_perception is not None:
            joint = backend_results["seg"]
            timings["joint"] = joint.elapsed_ms
            try:
                if joint.error is not None:
                    raise joint.error
                if not isinstance(joint.value, tuple) or len(joint.value) != 2:
                    raise ValueError("joint perception must return (SegOutput, detections)")
                joint_seg, joint_detections = joint.value
                if not isinstance(joint_seg, SegOutput):
                    raise ValueError("joint perception must return a SegOutput")
                joint_detections = list(joint_detections)
                # Shared model time is recorded once as joint; seg/detector
                # retain the cost of their ordered validation/postprocessing.
                backend_results["seg"] = BackendResult(value=joint_seg)
                backend_results["detector"] = BackendResult(value=joint_detections)
            except Exception as exc:
                backend_results["seg"] = BackendResult(error=exc)
                backend_results["detector"] = BackendResult(error=exc)

        # --- Segmentation ---
        start = time.perf_counter()
        try:
            if self.seg is None and self.joint_perception is None:
                statuses["seg"] = "skipped:backend is None"
            else:
                result = backend_results["seg"]
                if result.error is not None:
                    raise result.error
                candidate = result.value
                errors = candidate.validate()
                if errors:
                    statuses["seg"] = "invalid:" + "; ".join(errors)
                elif candidate.labels.shape != (h, w):
                    statuses["seg"] = (
                        f"invalid:label shape {candidate.labels.shape} != image {(h, w)}"
                    )
                else:
                    seg_output = candidate
                    if not np.all(support):
                        labels = candidate.labels.copy()
                        labels[~support] = 4
                        sky = (~support if candidate.sky_mask is None
                               else candidate.sky_mask | ~support)
                        seg_output = SegOutput(labels=labels, probs=candidate.probs, sky_mask=sky)
                    statuses["seg"] = "OK"
        except Exception as exc:  # noqa: BLE001 - pipeline contract is non-raising
            statuses["seg"] = _error_code("seg", exc)
        timings["seg"] = backend_results["seg"].elapsed_ms + (time.perf_counter() - start) * 1000.0

        # --- Depth ---
        start = time.perf_counter()
        try:
            if self.depth is None:
                statuses["depth"] = "skipped:backend is None"
            else:
                result = backend_results["depth"]
                if result.error is not None:
                    raise result.error
                candidate = result.value
                errors = candidate.validate()
                if errors:
                    statuses["depth"] = "invalid:" + "; ".join(errors)
                else:
                    aligned = align_depth_to_image(candidate.depth_m, (h, w))
                    if aligned.shape != (h, w):
                        statuses["depth"] = (
                            f"invalid:depth shape {aligned.shape} != image {(h, w)}"
                        )
                    else:
                        sanitized = sanitize_depth(
                            aligned,
                            candidate.max_range_m,
                            seg_output.sky_mask if seg_output is not None else None,
                        )
                        sanitized[~support] = np.nan
                        depth_output = DepthOutput(
                            depth_m=sanitized,
                            max_range_m=candidate.max_range_m,
                            model_id=candidate.model_id,
                        )
                        statuses["depth"] = "OK"
        except Exception as exc:  # noqa: BLE001
            statuses["depth"] = _error_code("depth", exc)
        timings["depth"] = backend_results["depth"].elapsed_ms + (time.perf_counter() - start) * 1000.0

        # --- Detection ---
        start = time.perf_counter()
        try:
            if self.detector is None and self.joint_perception is None:
                statuses["detector"] = "skipped:backend is None"
            else:
                result = backend_results["detector"]
                if result.error is not None:
                    raise result.error
                candidate_dets = result.value
                det_errors: list[str] = []
                valid_dets: list[Det2D] = []
                for det in candidate_dets:
                    errs = det.validate((h, w))
                    if errs:
                        det_errors.extend(errs)
                    else:
                        valid_dets.append(det)
                detections = valid_dets
                statuses["detector"] = "OK" if not det_errors else "invalid:" + "; ".join(det_errors)
        except Exception as exc:  # noqa: BLE001
            statuses["detector"] = _error_code("detector", exc)
        timings["detector"] = backend_results["detector"].elapsed_ms + (time.perf_counter() - start) * 1000.0

        # Raw native inference cannot be interrupted safely. Once it returns,
        # avoid allocating point clouds or updating scale/RNG state for an
        # observation that can no longer authorize a current decision. Offline
        # full-pipeline benchmarks omit this optional live deadline.
        if deadline_s is not None and time.monotonic() >= deadline_s:
            statuses["freshness"] = "expired:before geometry"
            statuses["lift"] = "skipped:frame expired before geometry"
            timings["lift"] = 0.0
            timings["total"] = (time.perf_counter() - overall_start) * 1000.0
            return FrameOutputs(
                image_size=(h, w), seg=seg_output, depth=depth_output,
                detections=detections, lift=None, timings=timings, statuses=statuses,
            )

        # Exclude detector evidence before floor-plane fitting as well as BEV.
        # Probabilities remain the segmenter's calibrated distribution.
        detector_veto = detection_veto_mask(detections, (h, w))
        if seg_output is not None and np.any(detector_veto):
            labels = seg_output.labels.copy()
            labels[detector_veto] = 3
            seg_output = SegOutput(labels=labels, probs=seg_output.probs,
                                   sky_mask=seg_output.sky_mask)

        # --- Lift ---
        start = time.perf_counter()
        try:
            if seg_output is None or depth_output is None:
                statuses["lift"] = "skipped:seg or depth unavailable"
            else:
                labels = seg_output.labels
                floor_mask = labels == 1
                other_masks = {
                    "wall": labels == 2,
                    "obstacle": labels == 3,
                }
                lift_result = lift_frame(
                    depth_output.depth_m,
                    floor_mask,
                    other_masks,
                    self.K,
                    self.mount,
                    self.estimator,
                    rng=self.rng,
                    ransac_cfg=self.ransac_cfg,
                )
                statuses["lift"] = lift_result.plane_fit.status.value
                statuses["scale"] = lift_result.scale_result.status

                # Optional conformal floor certification, geometric veto, and pessimistic point map
                if fthresh is not None:
                    try:
                        from calibration.conformal_floor import certified_floor
                        from calibration.geometric_veto import veto_floor_mask
                        from geometry.camera import backproject
                        from geometry.frames import camera_to_ground

                        if hasattr(seg_output, "probs") and seg_output.probs is not None:
                            c_floor = certified_floor(seg_output.probs, fthresh) & (labels == 1)
                        else:
                            raise ValueError("floor certification requires probabilities")
                        if seg_output.sky_mask is not None:
                            c_floor &= ~seg_output.sky_mask
                        c_floor &= ~detector_veto

                        if lift_result.point_map_g is not None:
                            certified_final, vetoed = veto_floor_mask(
                                c_floor, lift_result.point_map_g, tau0_m=t0, tau1=t1
                            )
                        else:
                            raise ValueError("floor certification requires a lifted point map")

                        if cdepth is not None:
                            if not getattr(cdepth, "_fitted", False):
                                raise ValueError("depth calibration is not fitted")
                            calibration_depth = (lift_result.scaled_depth if self.conformal_depth_is_scaled
                                                 else depth_output.depth_m)
                            c_pred = cdepth.predict(calibration_depth.reshape(-1))
                            valid_depth = np.isfinite(calibration_depth.reshape(-1)) & (calibration_depth.reshape(-1) > 0)
                            lower = np.asarray(c_pred.lower).reshape(-1)
                            q = np.asarray(c_pred.quantile).reshape(-1)
                            if lower.shape != valid_depth.shape or q.shape != valid_depth.shape:
                                raise ValueError("depth interval shape does not match depth map")
                            if np.any(valid_depth & (~np.isfinite(lower) | (lower <= 0)
                                                     | ~np.isfinite(q) | (q < 0) | (q >= 1))):
                                raise ValueError("depth interval has degenerate obstacle lower bounds")
                            s_scale = 1.0 if self.conformal_depth_is_scaled else lift_result.scale_result.s
                            if lift_result.plane_fit.status == FitStatus.OK:
                                n_norm = lift_result.plane_fit.n
                            else:
                                p_rad = math.radians(self.mount.pitch_deg)
                                n_norm = np.array([0.0, math.cos(p_rad), math.sin(p_rad)], dtype=np.float64)

                            def _ground_bound(bound_depth: np.ndarray) -> np.ndarray:
                                scaled = np.asarray(bound_depth, dtype=np.float64) * s_scale
                                invalid = ~np.isfinite(scaled) | (scaled <= 0.0)
                                safe = np.where(invalid, np.nan, scaled)
                                pts_g = camera_to_ground(
                                    backproject(safe, self.K), n_norm, self.mount.h_known
                                ).astype(np.float32)
                                pts_g[invalid] = np.nan
                                return pts_g

                            pessimistic_pointmap_g = _ground_bound(
                                c_pred.lower.reshape(depth_output.depth_m.shape)
                            )
                            conformal_upper_pointmap_g = _ground_bound(
                                c_pred.upper.reshape(depth_output.depth_m.shape)
                            )
                        statuses["conformal"] = "OK"
                    except Exception as c_exc:  # noqa: BLE001
                        statuses["conformal"] = _error_code("conformal", c_exc)
                        certified_final = np.zeros((h, w), dtype=bool)
                        vetoed = np.ones((h, w), dtype=bool)
                        pessimistic_pointmap_g = None
                        conformal_upper_pointmap_g = None
        except Exception as exc:  # noqa: BLE001
            statuses["lift"] = _error_code("lift", exc)
        timings["lift"] = (time.perf_counter() - start) * 1000.0

        timings["total"] = (time.perf_counter() - overall_start) * 1000.0
        return FrameOutputs(
            image_size=(h, w),
            seg=seg_output,
            depth=depth_output,
            detections=detections,
            lift=lift_result,
            timings=timings,
            statuses=statuses,
            certified_final=certified_final,
            vetoed=vetoed,
            pessimistic_pointmap_g=pessimistic_pointmap_g,
            conformal_upper_pointmap_g=conformal_upper_pointmap_g,
            detector_veto=detector_veto,
        )

    def reset(self) -> None:
        """Restore initial scale and random state for an independent route."""
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("cannot reset while a perception frame or warmup is running")
        try:
            self.estimator = ScaleEstimator(self.mount, self.estimator.cfg)
            self.rng.bit_generator.state = deepcopy(self._initial_rng_state)
        finally:
            self._run_lock.release()

    def warmup(self, image_rgb: np.ndarray, iterations: int = 1) -> dict[str, Any]:
        """Load/warm models separately from route state and steady timings.

        Warm-up invokes the normal validation path and then restores the exact
        scale estimator and RNG state. Geometry on a synthetic image need not
        be valid, but every configured model branch must produce valid output.
        """
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise ValueError("warmup iterations must be a positive integer")
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("cannot warm up while a perception frame is running")
        started = time.perf_counter()
        estimator_state = deepcopy(self.estimator.__dict__)
        rng_state = deepcopy(self.rng.bit_generator.state)
        frames: list[dict[str, Any]] = []
        errors: list[str] = []
        try:
            for index in range(iterations):
                output = self._run(image_rgb)
                frames.append({"timings": dict(output.timings), "statuses": dict(output.statuses)})
                for stage in ("seg", "depth", "detector"):
                    code = output.statuses.get(stage, "missing")
                    if code != "OK":
                        errors.append(f"warmup frame {index + 1} {stage}: {code}")
                if errors:
                    break
        finally:
            self.estimator.__dict__.clear()
            self.estimator.__dict__.update(estimator_state)
            self.rng.bit_generator.state = rng_state
            self._run_lock.release()
        return {"iterations": len(frames), "total_ms": (time.perf_counter() - started) * 1000.0,
                "frames": frames, "errors": errors}

    def close(self) -> None:
        """Stop accepting model work and invalidate an in-flight frame."""
        self._execution.close()


__all__ = ["PerceptionPipeline", "align_depth_to_image", "FitStatus"]
