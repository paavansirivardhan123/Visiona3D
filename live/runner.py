"""Asynchronous live runner connecting capture, perception, mapping and speech.

Synchronisation model
---------------------
* Camera mode: a capture thread keeps only the newest frame. A perception
  thread takes that frame and processes it. If perception is slower than the
  camera, intermediate frames are dropped instead of queued, so the HUD never
  drifts minutes behind the sensor.
* Video-file mode: frames are read sequentially so every processed frame is a
  real video frame, not a repeated one.
* The HUD draws on the exact frame that produced the masks and anchors, and
  shows the frame age. Overlays are never drawn on a newer, different frame.

The metric stack is CPU-bound. The ``fast``/``balanced``/``quality`` profiles
change the model input size; they do not change the safety rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections import Counter, deque
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from core.config import Intrinsics, MountConfig, ScaleConfig
from calibration.depth_interval_config import (
    DepthIntervalConfigError,
    load_depth_interval,
)
from geometry.lift import AnchorStatus
from geometry.scale import ScaleEstimator
from live import overlay as hud
from live.anchors import (
    ObjectAnchor,
    assign_track_ids,
    compute_object_anchors,
)
from live.db import DEFAULT_DB_PATH, LiveDatabase
from live.goal_agent import GeminiGoalInterpreter
from live.goals import (
    DEFAULT_ARRIVAL_STABLE_FRAMES,
    DEFAULT_GOAL_ARRIVAL_M,
    GoalSpec,
    GoalTracker,
    build_goal_tracker,
    is_cancel_goal,
    parse_goal_text,
)
from live.guidance_bridge import GuidanceAnnouncer
from live.map_image import (
    MapMeta,
    MapObject,
    render_session_map,
    save_session_map,
)
from live.trace import FloorPlane, SessionTrace
from live.zones import frame_zone_votes, merge_zone_votes, resolve_zones
from live.imaging import (
    DEFAULT_PROC_WIDTH,
    intrinsics_from_hfov,
    processing_size,
    provenance_is_measured,
    scale_calibration,
    FrameRectifier,
)
from live.source import SourceInfo, VideoSource, cv2_backend_note, parse_source
from mapping.bev import build_bev
from mapping.grid import (
    CELL_FREE,
    CELL_OCCUPIED,
    CELL_UNCERTAIN,
    CELL_UNKNOWN,
    MapConfig,
    world_to_cell,
)
from mapping.obstacles import nearest_obstacle_telemetry
from perception.depth_backend import DepthAnythingBackend
from perception.detector_backend import YoloDetectorBackend
from perception.fusion_config import (
    FusionConfigError,
    load_tuned_fusion_config,
    wrap_seg_with_fusion,
)
from perception.pipeline import PerceptionPipeline
from perception.seg_backend import SegFormerBackend
from perception.seg_fusion import MobileSAMBackend
from perception.tracker import ObjectTracker
from planning.astar import astar_plan, PathResult
from planning.costmap import build_costmap
from planning.guidance import compute_guidance
from planning.targets import find_anchor_target, find_explore_target
from live.artifacts import _certified_mask_for_free_space, load_intrinsics_json, _yolo_weights, check_weights
from live.safety import GuidanceWatchdog, stop_guidance
from live.telemetry import OptionalOutputWorker
from live.metrics import RuntimeMetrics
from live.diagnostics import FrameDiagnostics
from calibration.runtime_bundle import RuntimeCalibrationContext, load_runtime_bundle, fingerprint_model_files, sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = REPO_ROOT / "weights"
DEFAULT_FLOOR_THRESHOLD = 0.90  # TO TUNE ON REAL DATA
MAP_OBJECT_GATE_M = 0.6  # TO TUNE ON REAL DATA: same-class marker search radius at zero age
MAP_OBJECT_SPEED_MPS = 1.6  # TO TUNE ON REAL DATA: plausible target speed that widens the rebinding gate
MAP_OBJECT_MAX_GATE_M = 8.0  # TO TUNE ON REAL DATA: upper bound for the rebinding gate
MAP_OBJECT_TTL_S = 3.0  # TO TUNE ON REAL DATA: person marker disappears after this long unseen
MAP_OBJECT_EXPIRING_CLASSES = frozenset({"person"})
MAX_PENDING_GOAL_EVENTS = 256
MAX_VOICE_ERROR_KEYS = 256
MAX_EVENT_TEXT_CHARS = 2048

from live.model_setup import PROFILE_SIZES

PROFILES = tuple(PROFILE_SIZES)


@dataclass(frozen=True)
class LiveConfig:
    source: Any = 0
    intrinsics_json: str | None = None
    hfov_deg: float | None = None
    mount_height_m: float = 1.4  # TO TUNE ON REAL DATA
    pitch_deg: float = 15.0  # TO TUNE ON REAL DATA
    proc_width: int = DEFAULT_PROC_WIDTH  # TO TUNE ON REAL DATA
    profile: str = "fast"
    device: str = "cpu"
    cpu_threads: int | None = None
    parallel_inference: bool = False
    warmup_frames: int = 0
    unified_checkpoint: str | None = None
    unified_base_weights: str | None = None
    ground_memory: bool = False
    ground_memory_planning: bool = False
    record_frames: bool = False
    movement_confirmations: int = 2
    weights_dir: str | Path = DEFAULT_WEIGHTS
    depth_variant: str = "indoor"
    floor_threshold: float = DEFAULT_FLOOR_THRESHOLD
    fusion_config_json: str | None = None
    conformal_depth_json: str | None = None
    calibration_bundle_json: str | None = None
    demo: bool = False
    max_frame_age_s: float = 1.0  # TO TUNE ON REAL DATA, capture-to-guidance budget
    max_map_cells: int = 50000
    goal_text: str | None = None
    goal_class: str | None = None
    goal_model: str | None = None
    voice_agent: bool = True
    arrival_distance_m: float = DEFAULT_GOAL_ARRIVAL_M  # TO TUNE ON REAL DATA
    arrival_stable_frames: int = DEFAULT_ARRIVAL_STABLE_FRAMES  # TO TUNE ON REAL DATA
    db_path: str | Path | None = DEFAULT_DB_PATH
    enable_db: bool = True
    speech: bool = True
    speak_objects: bool = True
    voice: bool = True
    headless: bool = False
    out_video: str | None = None
    map_png: str | None = None
    summary_json: str | None = None
    video_fps: float = 4.0
    max_frames: int | None = None
    start_frame: int = 0
    loop: bool = False
    realtime: bool = True
    grid_every: int = 1
    camera_width: int | None = None
    camera_height: int | None = None

    def validate(self) -> None:
        from perception.execution import InferenceExecutionConfig
        from live.output_paths import validate_runtime_paths
        InferenceExecutionConfig(self.device, self.cpu_threads)
        for name, minimum in (("proc_width", 160), ("start_frame", 0), ("grid_every", 1),
                              ("arrival_stable_frames", 1), ("max_map_cells", 100)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("max_frames", "camera_width", "camera_height"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        if self.intrinsics_json and self.hfov_deg is not None:
            raise ValueError("pass either intrinsics_json or hfov_deg, not both")
        if self.hfov_deg is not None and (not math.isfinite(self.hfov_deg) or not 0 < self.hfov_deg < 180):
            raise ValueError("hfov_deg must be finite and in (0, 180)")
        if self.depth_variant not in ("indoor", "outdoor"):
            raise ValueError("depth_variant must be indoor or outdoor")
        if not math.isfinite(self.arrival_distance_m) or self.arrival_distance_m <= 0:
            raise ValueError("arrival_distance_m must be finite and positive")
        validate_runtime_paths(self)
        if not isinstance(self.ground_memory_planning, bool):
            raise ValueError("ground_memory_planning must be boolean")
        if self.ground_memory_planning and not self.ground_memory:
            raise ValueError("ground_memory_planning requires ground_memory")
        if isinstance(self.movement_confirmations, bool) or not isinstance(self.movement_confirmations, int) or not 1 <= self.movement_confirmations <= 5:
            raise ValueError("movement_confirmations must be an integer in [1, 5]")
        if self.unified_base_weights and not self.unified_checkpoint:
            raise ValueError("unified_base_weights requires unified_checkpoint")
        if self.unified_checkpoint:
            if not self.demo:
                raise ValueError("unified checkpoints are experimental and require --demo")
            if self.fusion_config_json or self.calibration_bundle_json or self.conformal_depth_json:
                raise ValueError("unified experiments require their own validation; existing fusion/calibration artifacts cannot be reused")
        if self.cpu_threads is not None and (isinstance(self.cpu_threads, bool) or not isinstance(self.cpu_threads, int) or self.cpu_threads < 1):
            raise ValueError("cpu_threads must be positive or None")
        if isinstance(self.warmup_frames, bool) or not isinstance(self.warmup_frames, int) or not 0 <= self.warmup_frames <= 20:
            raise ValueError("warmup_frames must be in [0, 20]")
        if not math.isfinite(self.mount_height_m) or not 0.2 <= self.mount_height_m <= 3.0:
            raise ValueError("mount_height_m must be finite and in [0.2, 3.0]")
        if not math.isfinite(self.pitch_deg) or not -60 <= self.pitch_deg <= 60:
            raise ValueError("pitch_deg must be finite and in [-60, 60]")
        if not math.isfinite(self.video_fps) or self.video_fps <= 0:
            raise ValueError("video_fps must be finite and positive")
        if not math.isfinite(self.max_frame_age_s) or not 0.05 <= self.max_frame_age_s <= 5.0:
            raise ValueError("max_frame_age_s must be finite and in [0.05, 5]")
        if self.max_map_cells < 100:
            raise ValueError("max_map_cells must be at least 100")
        if self.profile not in PROFILE_SIZES:
            raise ValueError(
                f"profile must be one of {PROFILES}, got {self.profile!r}"
            )
        if not 0.0 <= float(self.floor_threshold) <= 1.0:
            raise ValueError("floor_threshold must be in [0, 1]")
        if self.proc_width < 160:
            raise ValueError("proc_width must be at least 160")
        if self.max_frames is not None and int(self.max_frames) <= 0:
            raise ValueError("max_frames must be positive or None")
        if int(self.start_frame) < 0:
            raise ValueError("start_frame must be non-negative")
        if int(self.grid_every) <= 0:
            raise ValueError("grid_every must be positive")
        if self.goal_text and self.goal_class:
            raise ValueError("pass goal_text or goal_class, not both")
        if float(self.arrival_distance_m) <= 0.0:
            raise ValueError("arrival_distance_m must be positive")
        if int(self.arrival_stable_frames) < 1:
            raise ValueError("arrival_stable_frames must be at least 1")
        if not self.intrinsics_json and self.hfov_deg is None:
            raise ValueError(
                "live mode needs calibrated intrinsics (--intrinsics). "
                "For an uncalibrated demo only, pass --hfov 75 explicitly."
            )


@dataclass
class FrameResult:
    seq: int
    frame_index: int
    capture_ts: float
    processed_ts: float
    process_ms: float
    frame_bgr: np.ndarray
    labels: np.ndarray | None
    observations: list[ObjectAnchor] = field(default_factory=list)
    bev_grid: np.ndarray | None = None
    path_cells: list[tuple[int, int]] = field(default_factory=list)
    target_cell: tuple[int, int] | None = None
    guidance: Any = None
    nearest: dict = field(default_factory=dict)
    status_line: str = ""
    db_line: str = ""
    plane_normal: np.ndarray | None = None
    goal_line: str = ""
    goal_candidate: ObjectAnchor | None = None
    goal_complete: bool = False
    ground_history: Any = None


def _grid_counts(grid: np.ndarray) -> dict[str, int]:
    return {
        "free": int(np.count_nonzero(grid == CELL_FREE)),
        "occupied": int(np.count_nonzero(grid == CELL_OCCUPIED)),
        "uncertain": int(np.count_nonzero(grid == CELL_UNCERTAIN)),
        "unknown": int(np.count_nonzero(grid == CELL_UNKNOWN)),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class LiveRunner:
    """Owns sources, workers, DB and HUD for one live session."""

    def __init__(self, config: LiveConfig) -> None:
        try:
            self._initialize(config)
        except Exception:
            # Partial startup must release devices even on invalid artifacts.
            for name in ("pipeline", "speech", "db", "source"):
                obj = getattr(self, name, None)
                closer = getattr(obj, "stop" if name == "speech" else "release" if name == "source" else "close", None)
                if closer is not None:
                    try:
                        closer()
                    except Exception:
                        # Keep the startup error and continue releasing the
                        # remaining resources acquired before initialization.
                        pass
            raise

    def _initialize(self, config: LiveConfig) -> None:
        setup_started = time.perf_counter()
        config.validate()
        self.metrics = RuntimeMetrics()
        self._diagnostics = FrameDiagnostics() if config.record_frames else None
        self._recorded_source_sha256 = None
        self._warmup_report = None
        self._errors = deque(maxlen=256)
        self.config = config
        self.profile = str(config.profile)
        self.seg_input, self.depth_input = PROFILE_SIZES[self.profile]
        self.weights = Path(config.weights_dir)
        self.map_cfg = MapConfig()
        self.mount = MountConfig(
            h_known=float(config.mount_height_m),
            pitch_deg=float(config.pitch_deg),
        )
        self.estimator = ScaleEstimator(self.mount, ScaleConfig())
        self.tracker = ObjectTracker()
        self.trace = SessionTrace() if config.map_png else None
        self._map_objects: dict[int, MapObject] = {}
        self._map_zones: dict[tuple[int, int], list[int]] = {}
        self._map_error_reported = False

        self._goal_lock = threading.Lock()
        self._goal_tracker = build_goal_tracker(
            goal_text=config.goal_text,
            goal_class=config.goal_class,
            arrival_distance_m=config.arrival_distance_m,
            stable_frames=config.arrival_stable_frames,
        )
        self._goal_agent = (
            GeminiGoalInterpreter(model=config.goal_model)
            if config.voice_agent and config.voice
            else None
        )
        self._last_index = int(config.start_frame)
        self._voice = None
        self._voice_ready = False
        self._voice_listening = False
        self._voice_hint_given = False
        self._last_voice_error_s: dict[str, float] = {}
        self._pending_goal_events: list[tuple[float, str, str]] = []

        self.source = VideoSource(
            parse_source(config.source),
            width=config.camera_width,
            height=config.camera_height,
        )
        self.info = self._open_source()
        if config.record_frames and not self.info.is_camera and Path(self.info.label).is_file():
            self._recorded_source_sha256 = sha256_file(self.info.label)
        self.processing = processing_size(
            self.info.width, self.info.height, config.proc_width
        )
        self.proc_w = self.processing.width
        self.proc_h = self.processing.height
        self.K, self.intrinsics_provenance = self._resolve_intrinsics()
        camera_payload = (json.loads(Path(config.intrinsics_json).read_text(encoding="utf-8"))
                          if config.intrinsics_json else {})
        self._rectifier = FrameRectifier(self.K, camera_payload.get("distortion", []))
        self.uncalibrated = not provenance_is_measured(self.intrinsics_provenance)
        self._calibration = None
        if not config.demo:
            if self.uncalibrated or not config.calibration_bundle_json:
                self.source.release()
                raise ValueError("calibrated operation needs measured --intrinsics and --calibration-bundle; use --demo for an unvalidated visual prototype")
            self._calibration = load_runtime_bundle(config.calibration_bundle_json, expected=self.calibration_context())

        self.seg_backend, self.depth_backend, self.detector_backend = (
            self._build_backends()
        )
        self.pipeline = PerceptionPipeline(
            seg=None if getattr(self.seg_backend, "provides_joint_perception", False) else self.seg_backend,
            depth=self.depth_backend,
            detector=self.detector_backend,
            K=self.K,
            mount=self.mount,
            estimator=self.estimator,
            conformal_depth=self._load_depth_interval(),
            floor_threshold=(self._calibration.floor_threshold if self._calibration else float(config.floor_threshold)),
            conformal_depth_is_scaled=self._calibration is not None,
            parallel_inference=config.parallel_inference,
            **({"joint_perception": self.seg_backend} if getattr(self.seg_backend, "provides_joint_perception", False) else {}),
        )
        self._ground_memory = None
        self._ground_memory_counts = Counter()
        self._ground_planning_counts = Counter()
        if config.ground_memory:
            from perception.ground_memory import GroundMemory
            self._ground_memory = GroundMemory(self.K)

        try:
            self.db = LiveDatabase(
                config.db_path,
                enabled=bool(config.enable_db and config.db_path),
            )
            self.session_id = self.db.start_session(
                source=self.info.label,
                width=self.info.width,
                height=self.info.height,
                proc_width=self.proc_w,
                proc_height=self.proc_h,
                intrinsics={
                    "fx": float(self.K.fx),
                    "fy": float(self.K.fy),
                    "cx": float(self.K.cx),
                    "cy": float(self.K.cy),
                    "width": int(self.K.width),
                    "height": int(self.K.height),
                },
                intrinsics_provenance=self.intrinsics_provenance,
                mount={
                    "height_m": float(self.mount.h_known),
                    "pitch_deg": float(self.mount.pitch_deg),
                },
                depth_variant=str(config.depth_variant),
                profile=self.profile,
                config=_json_safe(
                    {
                        "proc_width": config.proc_width,
                        "floor_threshold": config.floor_threshold,
                        "goal_text": config.goal_text,
                        "goal_class": config.goal_class,
                        "goal_interpreter": (
                            f"gemini:{self._goal_agent.model}"
                            if self._goal_agent is not None and self._goal_agent.available
                            else "local"
                        ),
                        "goal_candidates": (
                            list(self._goal_tracker.spec.candidates)
                            if self._goal_tracker is not None
                            else None
                        ),
                        "arrival_distance_m": config.arrival_distance_m,
                        "arrival_stable_frames": config.arrival_stable_frames,
                        "seg_input": self.seg_input,
                        "depth_input": self.depth_input,
                    }
                ),
            )
        except Exception as exc:  # optional storage must not disable navigation
            old_db = getattr(self, "db", None)
            if old_db is not None:
                try:
                    old_db.close()
                except Exception:
                    pass
            self.db = LiveDatabase(enabled=False)
            self.session_id = None
            self._errors.append(f"database unavailable: {type(exc).__name__}: {exc}")
        self.db_line = (
            f"db {Path(str(config.db_path)).name}"
            if self.session_id
            else "db off"
        )
        if self.session_id:
            self.db_line += f"#{self.session_id[:8]}"

        self.speech = None
        self._speech_failed = False
        self._speech_enabled = bool(config.speech)
        if config.speech:
            from audio.speech import SpeechEngine

            self.speech = SpeechEngine()
        self.announcer = GuidanceAnnouncer(enabled=True)
        from live.guidance_stability import GuidanceStabilizer
        self._guidance_stability = GuidanceStabilizer(confirmations=config.movement_confirmations,
                                                     max_age_s=config.max_frame_age_s)

        self._cond = threading.Condition()
        self._frame: tuple[int, float, np.ndarray] | None = None
        self._capture_done = False
        self._stop = threading.Event()
        self._finished = threading.Event()
        self._result_lock = threading.Lock()
        self._result: FrameResult | None = None
        self._result_seq = 0
        self._processed = 0
        self._capture_index = int(config.start_frame)
        self._source_epoch = 0
        self._frame_epoch = 0
        self._processing_epoch = 0
        self._last_processed_epoch = 0
        self._trace_epoch = 0
        self._started_s = 0.0
        self._capture_started_s = 0.0
        self._threads: list[threading.Thread] = []
        self._writer: cv2.VideoWriter | None = None
        self._last_written_seq = -1
        self._decision_counts = Counter()
        self._perception_status_counts = Counter()
        self._latencies_ms = deque(maxlen=10000)
        self.metrics.record("setup", (time.perf_counter() - setup_started) * 1000)
        self._observation_count = 0
        self._safety_lock = threading.RLock()
        self._run_started = False
        self._safety_reason: str | None = None
        self._watchdog = GuidanceWatchdog(self._expire_guidance, config.max_frame_age_s)
        self._outputs = OptionalOutputWorker(self._errors.append)

    def calibration_context(self) -> RuntimeCalibrationContext:
        from live.model_setup import calibration_context
        return calibration_context(self.weights, self.config.depth_variant, self.profile, (self.proc_w, self.proc_h), self.config.intrinsics_json, self.mount.h_known, self.mount.pitch_deg, self.config.fusion_config_json,
                                   device=self.config.device, cpu_threads=self.config.cpu_threads,
                                   parallel_inference=self.config.parallel_inference)

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _open_source(self) -> SourceInfo:
        info = self.source.open()
        if int(self.config.start_frame) > 0 and not info.is_camera:
            self.source.cap.set(cv2.CAP_PROP_POS_FRAMES, float(self.config.start_frame))
        return info

    def _resolve_intrinsics(self) -> tuple[Intrinsics, str]:
        if self.config.intrinsics_json:
            try:
                K = load_intrinsics_json(self.config.intrinsics_json)
            except (OSError, ValueError) as exc:
                raise ValueError(
                    f"failed to load intrinsics {self.config.intrinsics_json}: {exc}"
                ) from exc
            payload = json.loads(
                Path(self.config.intrinsics_json).read_text(encoding="utf-8")
            )
            provenance = str(payload.get("provenance", "unspecified"))
            if (K.width, K.height) != (self.info.width, self.info.height):
                raise ValueError(
                    f"intrinsics describe {K.width}x{K.height} but the source is "
                    f"{self.info.width}x{self.info.height}. Calibrate at the "
                    "capture resolution; live mode does not guess a field of view."
                )
            return scale_calibration(K, self.processing), provenance
        fov = float(self.config.hfov_deg)
        return (
            intrinsics_from_hfov(self.proc_w, self.proc_h, fov),
            "assumed_hfov_demo",
        )

    def _build_backends(self):
        from live.model_setup import build_backends
        return build_backends(self.weights, self.config.depth_variant, self.profile, self.config.fusion_config_json,
                              device=self.config.device, cpu_threads=self.config.cpu_threads,
                              unified_checkpoint=self.config.unified_checkpoint,
                              unified_base_weights=self.config.unified_base_weights)

    def _load_depth_interval(self):
        if self._calibration is not None:
            return self._calibration.depth.model
        if not self.config.conformal_depth_json:
            return None
        try:
            return load_depth_interval(
                self.config.conformal_depth_json, allow_fake=False
            ).model
        except DepthIntervalConfigError as exc:
            raise ValueError(f"depth interval config error: {exc}") from exc

    # ------------------------------------------------------------------
    # Workers
    # ------------------------------------------------------------------

    def _capture_camera_loop(self) -> None:
        try:
            while not self._stop.is_set():
                capture_ts = time.monotonic()
                frame = self.source.read()
                self.metrics.record("source_read", (time.monotonic() - capture_ts) * 1000)
                if frame is None:
                    self._errors.append("camera returned no frame")
                    self._capture_failed = True
                    self._issue_stop("camera disconnected or returned no frame")
                    break
                resize_started = time.perf_counter()
                frame = self._resize(frame)
                self.metrics.record("resize", (time.perf_counter() - resize_started) * 1000)
                with self._cond:
                    self._frame = (self._capture_index + 1, capture_ts, frame)
                    self._capture_index += 1
                    self._cond.notify()
        except Exception as exc:
            self._capture_failed = True
            self._report_worker_failure("capture", exc)
        finally:
            with self._cond:
                self._capture_done = True
                self._cond.notify_all()

    def _capture_file_loop(self) -> None:
        """Read a video in real time, keeping only the newest frame.

        Perception is slower than the video, so this reader stays on the wall
        clock and overwrites the pending frame instead of playing the file in
        slow motion. The analysis therefore refers to the current video time.
        """
        index = int(self.config.start_frame)
        frame_period = 1.0 / max(self.info.fps, 1e-3)
        next_ts = time.monotonic()
        empty_after_rewind = False
        try:
            while not self._stop.is_set():
                capture_ts = time.monotonic()
                frame = self.source.read()
                self.metrics.record("source_read", (time.monotonic() - capture_ts) * 1000)
                if frame is None:
                    if self._stop.is_set():
                        break
                    if self.config.loop:
                        if empty_after_rewind:
                            raise RuntimeError("looping source is empty or returned no frame after rewind")
                        self._rewind_video()
                        empty_after_rewind = True
                        next_ts = time.monotonic()
                        continue
                    break
                empty_after_rewind = False
                index += 1
                resize_started = time.perf_counter()
                frame = self._resize(frame)
                self.metrics.record("resize", (time.perf_counter() - resize_started) * 1000)
                with self._cond:
                    self._frame = (index, capture_ts, frame)
                    self._frame_epoch = self._source_epoch
                    self._capture_index = index
                    self._cond.notify_all()
                next_ts += frame_period
                delay = next_ts - time.monotonic()
                if delay > 0.0:
                    self._stop.wait(delay)
                else:
                    next_ts = time.monotonic()
        except Exception as exc:
            self._capture_failed = True
            self._report_worker_failure("file capture", exc)
        finally:
            with self._cond:
                self._capture_done = True
                self._cond.notify_all()

    def _perception_loop(self) -> None:
        try:
            while not self._stop.is_set():
                with self._cond:
                    while self._frame is None and not self._capture_done and not self._stop.is_set():
                        self._cond.wait(0.1)
                    item = self._frame
                    epoch = self._frame_epoch
                    self._frame = None
                    if item is None:
                        break
                if epoch != self._source_epoch:
                    continue
                if time.monotonic() - item[1] >= self.config.max_frame_age_s:
                    self._issue_stop("pending camera frame expired before inference")
                    self.metrics.record("discarded_pending_frame_age", (time.monotonic() - item[1]) * 1000)
                    continue
                self._prepare_source_epoch(epoch)
                self._process_and_publish(item[0], item[1], item[2])
                if self._max_reached():
                    self._stop.set()
                    break
        except Exception as exc:  # report instead of dying silently
            self._report_worker_failure("perception", exc)
        finally:
            self._finished.set()

    def _report_worker_failure(self, name: str, exc: BaseException) -> None:
        """Record a fatal worker error and stop the session loudly."""
        import traceback

        message = f"{name} thread crashed: {type(exc).__name__}: {exc}"
        self._errors.append(message)
        print(f"[ERROR] {message}", flush=True)
        traceback.print_exc()
        self._stop.set()
        self._issue_stop(message)

    def _process_file_loop(self) -> None:
        index = int(self.config.start_frame)
        frame_period = 1.0 / max(self.info.fps, 1e-3)
        empty_after_rewind = False
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                frame = self.source.read()
                self.metrics.record("source_read", (time.monotonic() - started) * 1000)
                if frame is None:
                    if self._stop.is_set():
                        break
                    if self.config.loop:
                        if empty_after_rewind:
                            raise RuntimeError("looping source is empty or returned no frame after rewind")
                        self._rewind_video()
                        empty_after_rewind = True
                        continue
                    break
                empty_after_rewind = False
                index += 1
                resize_started = time.perf_counter()
                resized = self._resize(frame)
                self.metrics.record("resize", (time.perf_counter() - resize_started) * 1000)
                self._prepare_source_epoch(self._source_epoch)
                self._process_and_publish(index, started, resized)
                if self._max_reached():
                    break
                if self.config.realtime:
                    elapsed = time.monotonic() - started
                    if elapsed < frame_period:
                        self._stop.wait(frame_period - elapsed)
        except Exception as exc:  # report instead of dying silently
            self._report_worker_failure("perception", exc)
        finally:
            self._finished.set()

    def _rewind_video(self) -> None:
        # Revocation happens in capture; mutable model/motion state is reset
        # later by its owning perception thread, after any old call returns.
        with self._safety_lock:
            self._source_epoch += 1
            self._issue_stop("video restarted; waiting for fresh observations")
        self.source.rewind()

    def _prepare_source_epoch(self, epoch: int) -> None:
        if epoch != self._last_processed_epoch:
            self.pipeline.reset()
            self.estimator = self.pipeline.estimator
            self.tracker = ObjectTracker()
            if self._ground_memory is not None:
                self._ground_memory.reset("video_restart")
            with self._goal_lock:
                if self._goal_tracker is not None:
                    self._goal_tracker.update(None)
            self._last_processed_epoch = epoch
        self._processing_epoch = epoch

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        if (frame.shape[1], frame.shape[0]) == (self.proc_w, self.proc_h):
            return frame
        return cv2.resize(
            frame, (self.proc_w, self.proc_h), interpolation=cv2.INTER_AREA
        )

    def _max_reached(self) -> bool:
        limit = self.config.max_frames
        return limit is not None and self._processed >= int(limit)

    # ------------------------------------------------------------------
    # One processed frame
    # ------------------------------------------------------------------

    def _process_and_publish(self, index: int, capture_ts: float, frame_bgr: np.ndarray) -> None:
        if getattr(self, "_closed", False) or self._stop.is_set():
            return
        started = time.perf_counter()
        source_epoch = self._processing_epoch
        self.metrics.record("read_start_to_processing", max(0.0, time.monotonic() - capture_ts) * 1000)
        rectify_started = time.perf_counter()
        frame_bgr, _ = self._rectifier.rectify(frame_bgr)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.metrics.record("rectify_rgb", (time.perf_counter() - rectify_started) * 1000)
        # Live capture must not spend another geometry/planning pass on model
        # results that already missed their deadline. Offline, every-frame
        # playback deliberately retains full work for reproducible benchmarks.
        pipeline_options = {"image_support_mask": self._rectifier.valid_mask}
        if self.info.is_camera or self.config.realtime:
            pipeline_options["deadline_s"] = capture_ts + self.config.max_frame_age_s
        outputs = self.pipeline.run(rgb, **pipeline_options)
        for stage, ms in outputs.timings.items():
            self.metrics.record("perception_" + stage, ms)
        for stage, status in outputs.statuses.items():
            # Exception messages may contain per-frame data: aggregate codes,
            # never retain unbounded strings as counter keys.
            code = ":".join(str(status).split(":")[:2])
            key = f"{stage}:{code}"
            if key not in self._perception_status_counts and len(self._perception_status_counts) >= 128:
                key = "other_status"
            self._perception_status_counts[key] += 1
        ground_history = self._observe_ground(rgb, outputs, index, capture_ts)
        navigation_started = time.perf_counter()
        labels = None
        observations: list[ObjectAnchor] = []
        bev_grid = None
        path_cells: list[tuple[int, int]] = []
        target_cell = None
        guidance = stop_guidance("segmentation or metric geometry unavailable")
        nearest: dict = {}
        plane_normal = None
        statuses = dict(outputs.statuses)
        with self._goal_lock:
            self._last_index = index
            goal_tracker = self._goal_tracker
            pending_events = self._pending_goal_events
            self._pending_goal_events = []
        for event_ts, event_kind, event_text in pending_events:
            self._log_event(self.session_id, index, event_ts, event_kind, event_text)
        goal_candidate: ObjectAnchor | None = None
        arrival_text: str | None = None

        if outputs.seg is not None and outputs.lift is not None:
            labels = np.asarray(outputs.seg.labels)
            certified, available = _certified_mask_for_free_space(
                labels, outputs.certified_final
            )
            statuses["certification"] = "OK" if available else "unavailable"
            vetoed = (
                None if outputs.vetoed is None else np.asarray(outputs.vetoed, dtype=bool)
            )
            bev = build_bev(
                pointmap_g=outputs.lift.point_map_g,
                labels=labels,
                certified_final=certified,
                vetoed=vetoed,
                pessimistic_pointmap=outputs.pessimistic_pointmap_g,
                cfg=self.map_cfg,
            )
            if self.config.ground_memory_planning:
                bev.grid, statuses["ground_memory"] = self._constrain_ground_bev(
                    bev.grid, ground_history, outputs, index, capture_ts
                )
            bev_grid = bev.grid
            nearest = nearest_obstacle_telemetry(
                outputs.lift.point_map_g,
                bev.obstacle_mask,
                lower_pointmap_g=outputs.pessimistic_pointmap_g,
                upper_pointmap_g=outputs.conformal_upper_pointmap_g,
            )

            tracked = assign_track_ids(
                list(outputs.detections), frame_bgr, self.tracker
            )
            observations = compute_object_anchors(
                tracked,
                outputs.lift.scaled_depth,
                self.K,
                self.mount,
                plane=outputs.lift.plane_fit,
            )

            costmap = build_costmap(bev.grid, cfg=self.map_cfg)
            start_c, start_r = self._start_cell(costmap)
            goal_unreachable = False
            if goal_tracker is not None and goal_tracker.active:
                goal_candidate = goal_tracker.select(observations)
                if goal_candidate is not None:
                    target_cell = find_anchor_target(
                        costmap, goal_candidate.position_g, (start_c, start_r)
                    )
                    goal_unreachable = target_cell is None
            if target_cell is None and not goal_unreachable:
                target_cell = find_explore_target(costmap, (start_c, start_r))
            path_res = (
                PathResult("NO_TARGET", [], [], math.inf, 0.0, [], 0.0)
                if target_cell is None else astar_plan(costmap, (start_c, start_r), target_cell)
            )
            path_cells = list(path_res.path)
            guidance = compute_guidance(
                costmap=costmap,
                path_result=path_res,
                points_g=outputs.lift.point_map_g,
                certified_floor_mask=certified,
                floor_label_mask=labels == 1,
                veto_mask=vetoed,
                plane_inlier_ratio=outputs.lift.plane_fit.inlier_ratio,
                plane_status=outputs.lift.plane_fit.status.value,
                scale_status=outputs.lift.scale_result.status,
                nearest_obstacle=nearest,
                require_obstacle_interval=not self.config.demo,
            )
            if goal_unreachable:
                guidance.reasons.append("goal object is not reachable in this frame")
            plane_normal = self._plane_normal(outputs)
        else:
            statuses["frame"] = "no lift or segmentation; map unavailable"
            assign_track_ids([], frame_bgr, self.tracker)

        self.metrics.record("mapping_tracking_planning", (time.perf_counter() - navigation_started) * 1000)
        age = time.monotonic() - capture_ts
        if not math.isfinite(age) or age < 0.0 or age >= self.config.max_frame_age_s:
            guidance = stop_guidance(f"frame expired: capture age {age:.2f} s exceeds {self.config.max_frame_age_s:.2f} s")
        elif getattr(self, "_capture_failed", False):
            guidance = stop_guidance("camera capture failed")
        elif source_epoch != self._source_epoch:
            guidance = stop_guidance("video restarted during perception")
        elif self.config.speech and (self._speech_failed or self.speech is not None and not self.speech.available):
            guidance = stop_guidance("speech output unavailable")
        elif any(str(statuses.get(stage, "")).startswith(("error", "invalid", "skipped"))
                 for stage in ("seg", "depth", "detector", "lift", "conformal")):
            guidance = stop_guidance("required perception or uncertainty stage failed")
        elif self.config.ground_memory_planning and statuses.get("ground_memory") != "OK":
            guidance = stop_guidance("ground memory constraint unavailable")

        if goal_tracker is not None and goal_tracker.active:
            with self._safety_lock, self._goal_lock:
                if self._goal_tracker is goal_tracker:
                    arrival_text = goal_tracker.update(
                        goal_candidate,
                        reachable=target_cell is not None and path_res.status == "OK" and not goal_unreachable,
                        geometry_valid=(guidance.decision in ("GUIDE", "CAUTION")
                                        and time.monotonic() - capture_ts < self.config.max_frame_age_s
                                        and source_epoch == self._source_epoch
                                        and not self._stop.is_set() and not getattr(self, "_closed", False)
                                        and not getattr(self, "_capture_failed", False)),
                    )
                if arrival_text is not None:
                    self._log_event(self.session_id, index, time.time(), "goal_arrival", arrival_text)
                    print(f"  [Goal] {arrival_text}")
                    self._speak_text(arrival_text, priority=True, bypass_cooldown=True,
                                     expires_at=capture_ts + self.config.max_frame_age_s)
        goal_line = self._goal_line(goal_tracker, goal_candidate)

        process_ms = (time.perf_counter() - started) * 1000.0
        self.metrics.record("frame_processing", process_ms)
        processed_ts = time.time()
        decision = "NO_PERCEPTION" if guidance is None else guidance.decision
        heading = 0.0 if guidance is None else float(guidance.heading_deg)
        grid_counts = (
            _grid_counts(bev_grid)
            if bev_grid is not None
            else {"free": 0, "occupied": 0, "uncertain": 0, "unknown": 0}
        )
        reasons = [] if guidance is None else list(guidance.reasons)

        with self._safety_lock:
            if getattr(self, "_closed", False):
                return
            if self._stop.is_set() or getattr(self, "_capture_failed", False):
                guidance = stop_guidance("capture or navigation session stopped")
            if source_epoch != self._source_epoch:
                guidance = stop_guidance("video restarted during perception")
            if self.config.speech and self._speech_failed:
                guidance = stop_guidance("speech output failed; restart after checking audio")
            if guidance.decision in ("GUIDE", "CAUTION"):
                if self._watchdog.renew(capture_ts):
                    self._safety_reason = None
                else:
                    guidance = stop_guidance("frame expired before announcement")
            guidance = self._guidance_stability.filter(guidance, capture_ts, now=time.monotonic())
            if guidance.decision.startswith("STOP"):
                self._watchdog.disarm()
                self._safety_reason = guidance.reasons[0]
            self._announce(guidance, observations, index, capture_ts=capture_ts)
            if self.config.speech and self._speech_failed:
                guidance = stop_guidance("speech output failed; restart after checking audio")
                self._safety_reason = guidance.reasons[0]
                self._watchdog.disarm()
                self._guidance_stability.reset()
                try:
                    self.speech.invalidate_guidance()
                except Exception:
                    pass
        self._decision_counts[guidance.decision] += 1
        self._observation_count += len(observations)
        self._latencies_ms.append((time.monotonic() - capture_ts) * 1000.0)
        self.metrics.record("read_start_to_guidance_enqueue", self._latencies_ms[-1])
        if self._diagnostics is not None:
            self._diagnostics.record(frame_index=index, source_time_s=self._trace_time(index, capture_ts),
                                     guidance=guidance, process_ms=process_ms,
                                     capture_age_ms=self._latencies_ms[-1], statuses=statuses)
        decision, heading, reasons = guidance.decision, float(guidance.heading_deg), list(guidance.reasons)
        def persist_and_export() -> None:
            if source_epoch != self._trace_epoch:
                if self.trace is not None:
                    self.trace.reset_reference()
                self._map_objects.clear()
                self._map_zones.clear()
                self._trace_epoch = source_epoch
            self._update_trace(frame_bgr, outputs, ts=self._trace_time(index, capture_ts))
            if bev_grid is not None and labels is not None and outputs.lift is not None:
                self._record_map_zones(bev_grid, labels, outputs.lift.point_map_g, observations)
            frame_id = self.db.log_frame(
                self.session_id,
                frame_index=index,
                capture_ts=time.time() - (time.monotonic() - float(capture_ts)),
                processed_ts=processed_ts,
                process_ms=process_ms,
                decision=decision,
                heading_deg=heading,
                nearest_nominal_m=nearest.get("distance_nominal_m"),
                nearest_lower_m=nearest.get("distance_lower_m"),
                nearest_bearing_deg=nearest.get("bearing_deg"),
                grid_counts=grid_counts,
                statuses=statuses,
                timings=outputs.timings,
                reasons=reasons,
            )
            self.db.log_objects(self.session_id, frame_id, index, observations)
            if bev_grid is not None and index % int(self.config.grid_every) == 0:
                self.db.save_bev(
                    self.session_id,
                    frame_id,
                    index,
                    processed_ts,
                    self.map_cfg,
                    bev_grid,
                )

            self._write_map_image(
                index,
                bev_grid,
                decision,
                heading,
                nearest,
                observations,
                ts=self._trace_time(index, capture_ts),
            )

        self._outputs.submit(persist_and_export)

        status_line = self._status_line(statuses, outputs)
        with self._result_lock:
            self._result_seq += 1
            self._result = FrameResult(
                seq=self._result_seq,
                frame_index=index,
                capture_ts=capture_ts,
                processed_ts=processed_ts,
                process_ms=process_ms,
                frame_bgr=frame_bgr,
                labels=labels,
                observations=observations,
                bev_grid=bev_grid,
                path_cells=path_cells,
                target_cell=target_cell,
                guidance=guidance,
                nearest=nearest,
                status_line=status_line,
                db_line=self.db_line,
                plane_normal=plane_normal,
                goal_line=goal_line,
                goal_candidate=goal_candidate,
                goal_complete=bool(
                    goal_tracker is not None and not goal_tracker.active
                ),
                ground_history=ground_history,
            )
            self._processed += 1

    def _start_cell(self, costmap) -> tuple[int, int]:
        # Never teleport across unknown or blocked near-field space.
        return world_to_cell(0.0, 0.0, self.map_cfg)

    def _observe_ground(self, rgb, outputs, index, capture_ts):
        """Observe owned copies; only the explicit conservative veto uses history."""
        observer = self._ground_memory
        if observer is None:
            return None
        started = time.perf_counter()
        def copy_or_none(value):
            return None if value is None else np.array(value, copy=True)
        try:
            if outputs.lift is None or outputs.certified_final is None or outputs.seg is None:
                observer.reset(reason="perception unavailable")
                self._ground_memory_counts["perception_unavailable"] += 1
                return None
            result = observer.update(
                rgb.copy(), np.array(outputs.lift.scaled_depth, copy=True),
                np.array(outputs.certified_final, dtype=bool, copy=True),
                self._trace_time(index, capture_ts),
                sky_mask=copy_or_none(outputs.seg.sky_mask),
                detector_veto=copy_or_none(outputs.detector_veto),
                image_support_mask=copy_or_none(self._rectifier.valid_mask),
                geometry_valid=(all(outputs.statuses.get(stage) == "OK" for stage in ("seg", "depth", "detector", "lift", "scale", "conformal"))
                                and 0 <= time.monotonic() - capture_ts < self.config.max_frame_age_s
                                and self._processing_epoch == self._source_epoch
                                and not self._stop.is_set() and not getattr(self, "_capture_failed", False)),
                scale_factor=float(outputs.lift.scale_result.s))
            code = str(result.motion_status)[:64]
            if code not in self._ground_memory_counts and len(self._ground_memory_counts) >= 64:
                code = "other_status"
            self._ground_memory_counts[code] += 1
            return result
        except Exception as exc:
            try:
                observer.reset(reason="observer error")
            except Exception:
                pass
            self._ground_memory_counts["observer_error"] += 1
            self._errors.append(f"ground observer: {type(exc).__name__}: {exc}")
            return None
        finally:
            self.metrics.record("ground_memory_observer", (time.perf_counter() - started) * 1000)

    def _constrain_ground_bev(self, grid, history, outputs, index, capture_ts):
        """History can only remove traversability, before costmap inflation."""
        started = time.perf_counter()
        try:
            from mapping.ground_memory import apply_ground_memory_veto
            age = time.monotonic() - capture_ts
            if math.isfinite(age) and age >= self.config.max_frame_age_s:
                # Expiry is an expected STOP condition on a slow device,
                # recorded separately from malformed evidence or model errors.
                self._ground_planning_counts["expired_frames"] += 1
                return np.full_like(grid, CELL_UNKNOWN), "skipped:ground_memory:frame expired"
            if not math.isfinite(age) or age < 0:
                raise ValueError("invalid host age before ground memory planning")
            if history is None:
                raise ValueError("ground observation unavailable")
            result = apply_ground_memory_veto(
                grid, history, plane_normal_c=outputs.lift.plane_fit.n,
                mount_height_m=self.mount.h_known, cfg=self.map_cfg,
                timestamp_s=self._trace_time(index, capture_ts),
            )
            self._ground_planning_counts["evaluated_frames"] += 1
            self._ground_planning_counts["vetoed_cells"] += result.vetoed_cells
            self._ground_planning_counts["eligible_points"] += result.eligible_points
            if result.vetoed_cells:
                self._ground_planning_counts["constrained_frames"] += 1
            return result.grid, "OK"
        except Exception as exc:
            # A requested constraint must never disappear silently and release
            # a route. Malformed history invalidates this frame's planning.
            self._ground_planning_counts["rejected_frames"] += 1
            self._errors.append(f"ground memory planning: {type(exc).__name__}: {exc}")
            return np.full_like(grid, CELL_UNKNOWN), "error:ground_memory:unavailable"
        finally:
            self.metrics.record("ground_memory_planning", (time.perf_counter() - started) * 1000)

    def _plane_normal(self, outputs) -> np.ndarray | None:
        plane = outputs.lift.plane_fit
        normal = np.asarray(getattr(plane, "n", ()), dtype=np.float64)
        if normal.shape == (3,) and np.isfinite(normal).all():
            length = float(np.linalg.norm(normal))
            if length > 1e-9:
                return normal / length
        pitch = math.radians(float(self.mount.pitch_deg))
        return np.array([0.0, math.cos(pitch), math.sin(pitch)], dtype=np.float64)

    def _trace_time(self, index: int, capture_ts: float) -> float:
        """Elapsed-time base for the trail.

        For a video file the analysis should advance with video time, not with
        how fast the CPU happens to process frames; otherwise a non-realtime
        run looks like a series of impossible jumps and the route freezes. A
        camera has no recorded timeline, so wall-clock capture time is used.
        """
        info = getattr(self, "info", None)
        if info is not None and not bool(getattr(info, "is_camera", True)):
            fps = float(getattr(info, "fps", 0.0) or 0.0)
            if math.isfinite(fps) and fps > 0.0:
                return float(index) / fps
        return float(capture_ts)

    def _update_trace(
        self,
        frame_bgr: np.ndarray,
        outputs,
        *,
        ts: float | None = None,
    ) -> None:
        if self.trace is None:
            return
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        plane, floor_mask = self._trace_plane(outputs)
        self.trace.update_frame(
            gray,
            plane,
            floor_mask,
            self.K,
            ts=time.monotonic() if ts is None else float(ts),
        )

    def _trace_plane(self, outputs) -> tuple[FloorPlane | None, np.ndarray | None]:
        lift = getattr(outputs, "lift", None)
        seg = getattr(outputs, "seg", None)
        if lift is None or seg is None:
            return None, None
        fit = getattr(lift, "plane_fit", None)
        scale = getattr(lift, "scale_result", None)
        if fit is None or scale is None or fit.status.value != "OK":
            return None, None
        height_m = float(fit.h_hat) * float(scale.s)
        normal = np.asarray(fit.n, dtype=np.float64)
        if not math.isfinite(height_m) or height_m <= 0.0:
            return None, None
        if normal.shape != (3,) or not np.isfinite(normal).all():
            return None, None
        length = float(np.linalg.norm(normal))
        if length <= 1e-9:
            return None, None
        floor_mask = np.asarray(seg.labels) == 1
        return FloorPlane(normal=normal / length, height_m=height_m), floor_mask

    def _record_map_zones(
        self,
        bev_grid: np.ndarray,
        labels: np.ndarray,
        pointmap_g: np.ndarray,
        observations: list[ObjectAnchor] | None,
    ) -> None:
        """Accumulate this frame's walkable / wall / danger cells in the world.

        Display only: the estimate drifts exactly like the trail. A cell near a
        detected object is not voted as danger so a person standing in front of
        the camera cannot paint a permanent red zone.
        """
        store = getattr(self, "_map_zones", None)
        if self.trace is None or store is None:
            return
        ok_anchors = [
            obs
            for obs in (observations or ())
            if getattr(obs.status, "value", obs.status) == AnchorStatus.OK.value
        ]
        votes = frame_zone_votes(
            bev_grid,
            labels,
            pointmap_g,
            self.map_cfg,
            pose=(self.trace.x, self.trace.y, self.trace.heading_deg),
            objects=ok_anchors,
        )
        merge_zone_votes(store, votes)
        limit = getattr(self.config, "max_map_cells", 50000)
        while len(store) > limit:
            del store[next(iter(store))]

    def _expire_map_objects(self, now: float) -> None:
        """Forget person markers that have not been re-detected for a while.

        A person can walk out of view or be missed for several frames; keeping
        the last marker forever would leave a ghost on the map. Static classes
        (chairs, doors) are kept for the whole session.
        """
        store = getattr(self, "_map_objects", None)
        if not store:
            return
        stale = [
            key
            for key, obj in store.items()
            if obj.class_name in MAP_OBJECT_EXPIRING_CLASSES
            and now - float(obj.last_seen) > float(MAP_OBJECT_TTL_S)
        ]
        for key in stale:
            del store[key]
        while len(store) > 5000:
            del store[min(store, key=lambda key: store[key].last_seen)]

    @staticmethod
    def _free_marker_key(
        store: dict[int, MapObject], used: set[int], track_id: int
    ) -> int:
        if track_id not in store and track_id not in used:
            return int(track_id)
        return max(list(store) + list(used) + [0]) + 1

    def _record_map_objects(
        self,
        observations: list[ObjectAnchor] | None,
        *,
        now: float | None = None,
    ) -> None:
        """Place current-frame anchors in world coordinates for the map.

        Positions are expressed in the camera ground frame at observation time,
        so they are rotated by the pose the trail had when the frame was
        processed. There is one marker per object, not one per tracker ID: an
        anchor first claims the marker with its track ID, otherwise the nearest
        same-class marker within a gate that grows with the marker's age (a
        person walking between processed frames is still the same person). The
        nearest claim wins when two detections want one marker; the other
        detection becomes a new marker. Person markers expire after
        ``MAP_OBJECT_TTL_S`` without a detection, so a person who leaves does
        not stay on the map for the rest of the session.
        """
        if self.trace is None:
            return
        store = getattr(self, "_map_objects", None)
        if store is None:
            return
        moment = time.monotonic() if now is None else float(now)
        self._expire_map_objects(moment)
        if not observations:
            return

        heading = math.radians(float(self.trace.heading_deg))
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        entries: list[tuple[int, str, float, float]] = []
        for obs in observations:
            if getattr(obs.status, "value", obs.status) != AnchorStatus.OK.value:
                continue
            lateral, forward = float(obs.position_g[0]), float(obs.position_g[1])
            if not (math.isfinite(lateral) and math.isfinite(forward)):
                continue
            x = self.trace.x + cos_h * lateral + sin_h * forward
            y = self.trace.y - sin_h * lateral + cos_h * forward
            entries.append((int(obs.track_id), str(obs.class_name), x, y))
        if not entries:
            return

        candidates: list[tuple[int, float, int, int]] = []
        for index, (track_id, class_name, x, y) in enumerate(entries):
            if track_id in store and store[track_id].class_name == class_name:
                candidates.append((0, 0.0, index, track_id))
                continue
            for key, marker in store.items():
                if marker.class_name != class_name:
                    continue
                distance = math.hypot(marker.x - x, marker.y - y)
                age = max(0.0, moment - float(marker.last_seen))
                gate = min(
                    float(MAP_OBJECT_MAX_GATE_M),
                    float(MAP_OBJECT_GATE_M) + float(MAP_OBJECT_SPEED_MPS) * age,
                )
                if distance <= gate:
                    candidates.append((1, distance, index, key))

        # Greedy by priority then distance: a track-ID match wins, then the
        # closest pair. Ties keep observation order, so the result is stable.
        candidates.sort(key=lambda item: (item[0], item[1]))
        assigned: dict[int, int] = {}
        used: set[int] = set()
        for _, _, index, key in candidates:
            if index in assigned or key in used:
                continue
            assigned[index] = key
            used.add(key)

        for index, (track_id, class_name, x, y) in enumerate(entries):
            key = assigned.get(index)
            if key is None:
                key = self._free_marker_key(store, used, track_id)
                used.add(key)
            store[key] = MapObject(
                class_name=class_name,
                x=x,
                y=y,
                track_id=track_id,
                last_seen=moment,
            )

    def _write_map_image(
        self,
        index: int,
        grid: np.ndarray | None,
        decision: str,
        heading_deg: float,
        nearest: dict,
        observations: list[ObjectAnchor] | None = None,
        *,
        ts: float | None = None,
    ) -> None:
        if self.trace is None:
            return
        self._record_map_objects(observations, now=ts)
        nearest_m = nearest.get("distance_nominal_m")
        meta = MapMeta(
            session_id=self.session_id,
            frame_index=index,
            decision=decision,
            heading_deg=self.trace.heading_deg,
            nearest_m=(
                float(nearest_m)
                if nearest_m is not None and math.isfinite(float(nearest_m))
                else None
            ),
            uncalibrated=bool(self.uncalibrated),
            distance_m=self.trace.distance_m,
            steps=self.trace.steps,
            misses=self.trace.misses,
            gaps=self.trace.gaps,
        )
        try:
            store = getattr(self, "_map_zones", None)
            image = render_session_map(
                self.trace.points,
                grid,
                self.map_cfg,
                heading_deg=self.trace.heading_deg,
                meta=meta,
                objects=tuple(self._map_objects.values()),
                zones=resolve_zones(store) if store else (),
            )
            save_session_map(self.config.map_png, image)
        except OSError as exc:
            if not self._map_error_reported:
                self._map_error_reported = True
                print(f"  [Map] image not written: {exc}")

    def _status_line(self, statuses: dict, outputs) -> str:
        parts = [
            f"seg {statuses.get('seg', '?')}",
            f"depth {statuses.get('depth', '?')}",
            f"det {statuses.get('detector', '?')}",
        ]
        if outputs.lift is not None:
            parts.append(f"plane {outputs.lift.plane_fit.status.value}")
            scale_status = getattr(
                outputs.lift.scale_result.status, "value", outputs.lift.scale_result.status
            )
            parts.append(f"scale {scale_status}")
        if statuses.get("certification") == "unavailable":
            parts.append("certification unavailable")
        parts.append(f"{self.proc_w}x{self.proc_h} {self.profile}")
        return "  |  ".join(parts)

    def _log_event(self, *args) -> None:
        worker = getattr(self, "_outputs", None)
        if worker is not None:
            worker.submit(lambda: self.db.log_event(*args))

    def _expire_guidance(self) -> None:
        self._issue_stop("guidance expired while waiting for fresh perception")

    def _issue_stop(self, reason: str) -> None:
        """Independent of inference, telemetry and GUI; can run on watchdog."""
        with self._safety_lock:
            self._safety_reason = reason
            self._watchdog.disarm()
            self._guidance_stability.reset()
            self._speak_text("Stop. " + reason + ".", emergency=True)

    def _announce(self, guidance, observations: list[ObjectAnchor], index: int, *, capture_ts: float | None = None) -> None:
        now = time.monotonic()
        if guidance is None:
            guidance = stop_guidance("perception unavailable")
        announcement = self.announcer.update(guidance, now)
        if (
            announcement is None
            and self.config.speak_objects
            and (guidance is None or guidance.decision not in ("STOP_UNCLEAR", "STOP_BLOCKED"))
        ):
            announcement = self.announcer.object_alert(observations, now)
        if announcement is None:
            return
        if announcement.kind in ("guide", "caution") and self.speech is not None:
            try:
                self.speech.invalidate_guidance()
            except Exception as exc:
                self._speech_failed = True
                self._errors.append(f"speech invalidation: {type(exc).__name__}: {exc}")
                return
        self._log_event(
            self.session_id, index, time.time(), announcement.kind, announcement.text
        )
        self._speak(announcement, expires_at=(
            capture_ts + self.config.max_frame_age_s
            if capture_ts is not None and not announcement.emergency else None
        ))

    def _speak(self, announcement, *, expires_at: float | None = None) -> None:
        if self.speech is None or not self._speech_enabled:
            return
        try:
            self.speech.speak(
                announcement.text,
                priority=bool(announcement.priority),
                # GuidanceAnnouncer already applies change/repeat gates; the
                # legacy number-stripping cooldown must not hide a new turn.
                bypass_cooldown=bool(announcement.emergency or announcement.kind in ("guide", "caution")),
                emergency=bool(announcement.emergency),
                expires_at=expires_at,
            )
        except Exception as exc:  # noqa: BLE001 - TTS must never kill perception
            self._speech_failed = True
            self._errors.append(f"speech: {type(exc).__name__}: {exc}")

    def _speak_text(
        self,
        text: str,
        *,
        priority: bool = True,
        bypass_cooldown: bool = True,
        emergency: bool = False,
        expires_at: float | None = None,
    ) -> None:
        if not text or self.speech is None or not self._speech_enabled:
            return
        try:
            self.speech.speak(
                text,
                priority=bool(priority),
                bypass_cooldown=bool(bypass_cooldown),
                emergency=bool(emergency),
                expires_at=expires_at,
            )
        except Exception as exc:  # noqa: BLE001 - TTS must never kill perception
            self._speech_failed = True
            self._errors.append(f"speech: {type(exc).__name__}: {exc}")

    def _goal_line(
        self,
        tracker: GoalTracker | None,
        candidate: ObjectAnchor | None,
    ) -> str:
        if tracker is None:
            return ""
        if not tracker.active:
            return f"goal {tracker.spec.intent}: reached"
        if candidate is not None:
            return (
                f"goal {tracker.spec.intent}: "
                f"{candidate.class_name} {candidate.distance_m:.1f} m"
            )
        return f"goal {tracker.spec.intent}: searching {tracker.spec.candidates_text}"

    def _start_voice(self) -> None:
        if not self.config.voice or self.config.headless:
            return
        try:
            from live.voice import PushToTalkVoice
        except Exception as exc:  # noqa: BLE001
            print(f"  [Voice] Unavailable: {type(exc).__name__}: {exc}")
            return
        self._voice = PushToTalkVoice(
            on_transcript=self._on_voice_transcript,
            on_listening=self._on_voice_listening,
            on_error=self._on_voice_error,
        )
        self._voice_ready = bool(self._voice.start())
        if self._voice_ready:
            self._speak_text(
                "Voice ready. Hold S, say your goal, then release.",
                priority=True,
                bypass_cooldown=True,
            )
        else:
            print('  [Voice] You can still set a goal with --goal "I want to sit".')
        if self._goal_agent is not None and self._goal_agent.available:
            print(
                f"  [Goal] Voice understanding: Gemini ({self._goal_agent.model}), "
                "local parser fallback."
            )
        else:
            print(
                "  [Goal] Voice understanding: local parser "
                "(set GEMINI_API_KEY to use Gemini Flash)."
            )

    def _on_voice_transcript(self, text: str) -> None:
        if getattr(self, "_closed", False):
            return
        transcript = " ".join(str(text or "").split()).strip()
        if not transcript:
            return
        if is_cancel_goal(transcript):
            self._cancel_goal(transcript)
            return
        spec, source = self._interpret_goal(transcript)
        if spec is None:
            self._speak_text(
                "I did not catch a goal. Hold S and try again.",
                priority=True,
                bypass_cooldown=True,
            )
            return
        if spec.intent == "cancel":
            self._cancel_goal(transcript)
            return
        tracker = GoalTracker(
            spec,
            arrival_distance_m=self.config.arrival_distance_m,
            stable_frames=self.config.arrival_stable_frames,
        )
        with self._goal_lock:
            if getattr(self, "_closed", False):
                return
            self._goal_tracker = tracker
        self._queue_goal_event(
            "goal_set", f"{transcript} -> {spec.candidates_text} [{source}]"
        )
        print(f"  [Goal] Active ({source}): {spec.intent} -> {spec.candidates_text}")
        self._speak_text(
            f"Goal set. Looking for {spec.candidates_text}.",
            priority=True,
            bypass_cooldown=True,
        )

    def _interpret_goal(self, transcript: str) -> tuple[GoalSpec | None, str]:
        agent = self._goal_agent
        if agent is not None and agent.available:
            spec = agent.interpret(transcript)
            if spec is not None:
                return spec, "gemini"
            reason = agent.last_error or "no response"
            self._errors.append(f"goal agent: {reason}")
            print(f"  [Goal] Gemini unavailable ({reason}); using local parser.")
        try:
            return parse_goal_text(transcript), "local"
        except ValueError:
            return None, "none"

    def _cancel_goal(self, transcript: str) -> None:
        with self._goal_lock:
            self._goal_tracker = None
        self._queue_goal_event("goal_cancelled", transcript)
        print("  [Goal] Cancelled.")
        self._speak_text(
            "Goal cancelled. Continue exploring.",
            priority=True,
            bypass_cooldown=True,
        )

    def _queue_goal_event(self, kind: str, text: str) -> None:
        with self._goal_lock:
            if getattr(self, "_closed", False):
                return
            self._pending_goal_events.append((time.time(), str(kind)[:64], str(text)[:MAX_EVENT_TEXT_CHARS]))
            del self._pending_goal_events[:-MAX_PENDING_GOAL_EVENTS]

    def _on_voice_listening(self, active: bool) -> None:
        self._voice_listening = bool(active)
        if self.speech is None or not self._speech_enabled:
            return
        try:
            if active:
                self.speech.duck()
            else:
                self.speech.unduck()
        except Exception as exc:  # noqa: BLE001
            self._errors.append(f"speech duck: {type(exc).__name__}: {exc}")

    def _on_voice_error(self, message: str) -> None:
        message = str(message)[:MAX_EVENT_TEXT_CHARS]
        now = time.monotonic()
        with self._goal_lock:
            if getattr(self, "_closed", False):
                return
            last = self._last_voice_error_s.get(message)
            if last is not None and now - last < 10.0:  # TO TUNE ON REAL DATA
                return
            self._last_voice_error_s.pop(message, None)
            if len(self._last_voice_error_s) >= MAX_VOICE_ERROR_KEYS:
                self._last_voice_error_s.pop(next(iter(self._last_voice_error_s)))
            self._last_voice_error_s[message] = now
        self._errors.append(f"voice: {message}")
        self._speak_text(message, priority=True, bypass_cooldown=True)

    def _voice_unavailable_hint(self) -> None:
        if self._voice_hint_given:
            return
        self._voice_hint_given = True
        if self._voice is None:
            print(
                "  [Voice] Voice is disabled for this run. "
                'Start with --goal "I want to sit" to set one.'
            )
            self._speak_text(
                "Voice input is off. You can set a goal with the goal option.",
                priority=True,
                bypass_cooldown=True,
            )
            return
        detail = self._voice.error or "voice is unavailable"
        print(
            f"  [Voice] {detail}. Install pyaudio, SpeechRecognition and pynput, "
            'or start with --goal "I want to sit".'
        )
        self._speak_text(
            "Voice input is unavailable. You can set a goal with the goal option.",
            priority=True,
            bypass_cooldown=True,
        )

    def _announce_initial_goal(self) -> None:
        with self._goal_lock:
            tracker = self._goal_tracker
        if tracker is None:
            return
        self._log_event(
            self.session_id,
            self._last_index,
            time.time(),
            "goal_set",
            f"{tracker.spec.text} -> {tracker.spec.candidates_text}",
        )
        self._speak_text(
            f"Goal set. Looking for {tracker.spec.candidates_text}.",
            priority=True,
            bypass_cooldown=True,
        )

    # ------------------------------------------------------------------
    # Public run loop
    # ------------------------------------------------------------------

    def run(self) -> dict:
        with self._safety_lock:
            if getattr(self, "_closed", False) or self._run_started:
                raise RuntimeError("LiveRunner is a single session; create a new runner to restart")
            self._run_started = True
        try:
            self._run_session()
        finally:
            self._stop.set()
            self._issue_stop("navigation session ended")
            self._close()
        return self.summary()

    def _run_session(self) -> None:
        self._started_s = time.monotonic()
        if self.speech is not None and not self.speech.wait_ready(timeout_s=6.0):
            if not self.config.demo:
                self._close()
                raise RuntimeError("spoken navigation unavailable: " + str(self.speech.error))
            self._errors.append("demo audio unavailable: " + str(self.speech.error))
        self._speak_text("Navigation starting. Remain stationary until fresh guidance is available.", priority=True)
        self._watchdog.start()
        if self.config.warmup_frames:
            print(f"  warming models ({self.config.warmup_frames} frames); remain stationary", flush=True)
            self._warmup_report = self.pipeline.warmup(
                np.zeros((self.proc_h, self.proc_w, 3), np.uint8), iterations=self.config.warmup_frames)
            self.metrics.record("warmup", self._warmup_report["total_ms"])
            if self._warmup_report["errors"]:
                raise RuntimeError("model warmup failed: " + "; ".join(self._warmup_report["errors"]))
        self._capture_index = int(self.config.start_frame)
        if self.config.out_video:
            out_path = Path(self.config.out_video)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(out_path),
                fourcc,
                float(max(self.config.video_fps, 1.0)),
                (self.proc_w + 320, self.proc_h),
            )
            if not writer.isOpened():
                raise RuntimeError(f"could not open output video: {out_path}")
            self._writer = writer
        self._print_header()
        self._start_voice()
        self._announce_initial_goal()

        if self.info.is_camera:
            self._threads.append(
                threading.Thread(target=self._capture_camera_loop, daemon=True)
            )
            self._threads.append(
                threading.Thread(target=self._perception_loop, daemon=True)
            )
        elif self.config.realtime:
            self._threads.append(
                threading.Thread(target=self._capture_file_loop, daemon=True)
            )
            self._threads.append(
                threading.Thread(target=self._perception_loop, daemon=True)
            )
        else:
            self._threads.append(
                threading.Thread(target=self._process_file_loop, daemon=True)
            )
        self._capture_started_s = time.monotonic()
        for thread in self._threads:
            thread.start()
        if self.config.headless:
            self._headless_loop()
        else:
            self._display_loop()

    def _print_header(self) -> None:
        print("Visiona3D live - RGB only")
        print("  mode:        " + ("DEMO — unvalidated guidance" if self.config.demo else "runtime calibration matched; field validation still required"))
        print(f"  frame expiry: {self.config.max_frame_age_s:.2f} s (TO TUNE ON REAL DATA)")
        print(f"  movement confirmation: {self.config.movement_confirmations} fresh consistent frames; STOP/CAUTION immediate")
        print(f"  source:      {self.info.label} ({self.info.width}x{self.info.height} @ {self.info.fps:.1f} fps)")
        print(f"  processing:  {self.proc_w}x{self.proc_h} ({self.profile}, seg {self.seg_input}, depth {self.depth_input})")
        print(f"  execution:   device {getattr(self.seg_backend, 'device', self.config.device)}, "
              f"{'parallel' if self.config.parallel_inference else 'sequential'} model branches")
        if self.config.unified_checkpoint:
            print(f"  EXPERIMENT:  unified checkpoint {self.config.unified_checkpoint}; navigation quality is not established")
        if self.config.ground_memory:
            print("  ground history: " + ("conservative planning veto; never creates free space"
                  if self.config.ground_memory_planning else "observation only; never used to authorize movement"))
        print(f"  intrinsics:  {self.intrinsics_provenance}")
        print(f"  mount:       height {self.mount.h_known:.2f} m, pitch {self.mount.pitch_deg:.1f} deg (TO TUNE ON REAL DATA)")
        print(f"  capture:     {cv2_backend_note()}")
        if self.info.is_camera:
            playback = "newest frame only; analysis is as fresh as the CPU allows"
        elif self.config.realtime:
            playback = "real time; frames the CPU cannot process are skipped"
        else:
            playback = "every frame, no pacing (runs slower than real time)"
        print(f"  playback:    {playback}")
        print(f"  database:    {self.db.path if self.db.enabled else 'off'}")
        if self.config.map_png:
            print(
                f"  map image:   {self.config.map_png} "
                "(estimated trail; display only)"
            )
        if self.session_id:
            print(f"  session:     {self.session_id}")
        if self.uncalibrated:
            print("  WARNING:     intrinsics are not a physical-camera measurement; metric distances are estimates.")
        with self._goal_lock:
            tracker = self._goal_tracker
        if tracker is not None:
            print(
                f"  goal:        {tracker.spec.intent} -> "
                f"{tracker.spec.candidates_text} "
                f"(arrival {tracker.arrival_distance_m:.1f} m, TO TUNE ON REAL DATA)"
            )
        keys = "  [q] quit"
        if self.config.voice and not self.config.headless:
            keys += "   [s] hold to speak, release to set a goal"
        keys += "   [m] mute speech"
        print(keys + "\n")

    def _headless_loop(self) -> None:
        while not self._finished.is_set() or self._has_new_result():
            result = self._latest_new_result()
            if result is None:
                if self._stop.is_set():
                    break
                time.sleep(0.05)
                continue
            canvas = self._render(result)
            if self._writer is not None:
                self._writer.write(canvas)
            if self._processed % 5 == 0:
                decision = "NO_PERCEPTION" if result.guidance is None else result.guidance.decision
                print(
                    f"  frame {result.frame_index}: {result.process_ms:.0f} ms, "
                    f"{decision}, {len(result.observations)} objects"
                )
            if self._max_reached():
                break
        deadline = time.monotonic() + 5.0
        while self._finished.is_set() is False and time.monotonic() < deadline:
            time.sleep(0.05)

    def _display_loop(self) -> None:
        window = "Visiona3D Live (RGB)"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        while True:
            result = self._latest_result()
            if result is None:
                canvas = hud.loading_frame(
                    self.proc_w + 320,
                    self.proc_h,
                    "Loading models / waiting for first frame...",
                )
            else:
                canvas = self._render(result)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(15) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("m"):
                self._toggle_speech()
            elif key == ord("s") and not self._voice_ready:
                self._voice_unavailable_hint()
            if result is not None:
                self._last_written_seq = result.seq
            if self._finished.is_set():
                if result is None or not self._has_new_result():
                    break
        cv2.destroyWindow(window)

    def _render(self, result: FrameResult) -> np.ndarray:
        reason = getattr(self, "_safety_reason", None)
        if reason:
            result = replace(result, guidance=stop_guidance(reason), path_cells=[])
        view = hud.blend_segmentation(result.frame_bgr, result.labels)
        history = result.ground_history
        if history is not None and time.monotonic() - result.capture_ts >= self._ground_memory.config.ttl_s:
            history = None
        view = hud.draw_ground_history(view, history)
        view = hud.draw_objects(
            view,
            result.observations,
            K=self.K,
            plane_normal=result.plane_normal,
            mount_height_m=self.mount.h_known,
        )
        panel = hud.render_bev_panel(
            result.bev_grid,
            path_cells=result.path_cells,
            target_cell=result.target_cell,
            cfg=self.map_cfg,
            size=(320, self.proc_h),
        )
        return hud.compose_hud(
            view,
            guidance=result.guidance,
            observations=result.observations,
            nearest=result.nearest,
            bev_panel=panel,
            status_line=result.status_line,
            goal_line=result.goal_line,
            frame_age_s=time.monotonic() - result.capture_ts,
            process_ms=result.process_ms,
            fps=self._fps(),
            db_line=result.db_line,
            uncalibrated=self.uncalibrated,
            profile=self.profile,
            history_line=("GROUND HISTORY: " + ("planning veto" if self.config.ground_memory_planning else "observation only") + " | " + str(history.motion_status)
                          + " | hidden observations " + str(int(np.count_nonzero(history.previously_observed_occluded))))
                         if history is not None else ("GROUND HISTORY: no fresh history" if self.config.ground_memory else ""),
        )

    def _fps(self) -> float:
        elapsed = time.monotonic() - (self._capture_started_s or self._started_s)
        return 0.0 if elapsed <= 0 else self._processed / elapsed

    def _latest_result(self) -> FrameResult | None:
        with self._result_lock:
            return self._result

    def _latest_new_result(self) -> FrameResult | None:
        with self._result_lock:
            result = self._result
            if result is None or result.seq == self._last_written_seq:
                return None
            self._last_written_seq = result.seq
            return result

    def _has_new_result(self) -> bool:
        with self._result_lock:
            return self._result is not None and self._result.seq != self._last_written_seq

    def _toggle_speech(self) -> None:
        self._speech_enabled = not self._speech_enabled
        if self.speech is not None:
            try:
                if self._speech_enabled:
                    if not self._voice_listening:
                        self.speech.unduck()
                else:
                    self.speech.duck()
            except Exception:  # noqa: BLE001
                pass
        print(f"  speech: {'on' if self._speech_enabled else 'off'}")

    def _close(self) -> None:
        with self._safety_lock:
            if getattr(self, "_closed", False):
                return
            self._closed = True
            self._stop.set()
            self._guidance_stability.reset()

        def release(label, callback):
            try:
                callback()
            except Exception as exc:
                self._errors.append(f"{label} close: {type(exc).__name__}: {exc}")

        release("watchdog", self._watchdog.close)
        with self._cond:
            self._cond.notify_all()
        voice = self._voice
        self._voice = None
        self._voice_ready = False
        self._voice_listening = False
        if voice is not None:
            release("voice", voice.stop)
        close_pipeline = getattr(self.pipeline, "close", None)
        if close_pipeline is not None:
            release("pipeline", close_pipeline)
        for thread in self._threads:
            if thread.ident is not None and thread is not threading.current_thread():
                release("worker", lambda thread=thread: thread.join(timeout=1.0))
        if self._writer is not None:
            release("video writer", self._writer.release)
            self._writer = None
        if self.speech is not None:
            release("speech wait", lambda: self.speech.wait_idle(timeout_s=1.5))
            release("speech", self.speech.stop)
        with self._goal_lock:
            pending_events = self._pending_goal_events
            self._pending_goal_events = []
            last_index = self._last_index
        for event_ts, event_kind, event_text in pending_events:
            self._log_event(
                self.session_id, last_index, event_ts, event_kind, event_text
            )
        release("source", self.source.release)
        release("optional outputs", lambda: self._outputs.close(finalizer=self.db.close))

    def summary(self) -> dict:
        timing_summary = self.metrics.snapshot()
        db_summary = {"decisions": dict(self._decision_counts), "objects": self._observation_count,
                      "avg_process_ms": timing_summary.get("frame_processing", {}).get("mean_ms", 0.0)}
        with self._goal_lock:
            tracker = self._goal_tracker
        goal = (
            None
            if tracker is None
            else {
                "intent": tracker.spec.intent,
                "candidates": list(tracker.spec.candidates),
                "text": tracker.spec.text,
                "complete": not tracker.active,
                "arrival_distance_m": tracker.arrival_distance_m,
                "arrival_stable_frames": tracker.stable_frames,
            }
        )
        result = {
            "session_id": self.session_id,
            "database": str(self.db.path) if self.db.path else None,
            "source": self.info.label,
            "capture_size": [self.info.width, self.info.height],
            "processing_size": [self.proc_w, self.proc_h],
            "profile": self.profile,
            "perception_stack": "experimental_unified" if self.config.unified_checkpoint else "separate_models",
            "unified_checkpoint": self.config.unified_checkpoint,
            "model_validation": "unified checkpoint navigation quality not established" if self.config.unified_checkpoint else "requires independent route validation",
            "movement_confirmations": self.config.movement_confirmations,
            "execution": {"requested_device": self.config.device,
                          "resolved_device": str(getattr(self.seg_backend, "device", self.config.device)),
                          "cpu_threads": getattr(self.seg_backend, "execution_report", {}).get("cpu_threads", self.config.cpu_threads),
                          "parallel_inference": self.config.parallel_inference},
            "timing_reference": "host source-read start; excludes unknown camera-driver/exposure buffering; speech enqueue is not audible onset",
            "stage_latency": timing_summary,
            "warmup": self._warmup_report,
            "goal": goal,
            "goal_interpreter": (
                f"gemini:{self._goal_agent.model}"
                if self._goal_agent is not None and self._goal_agent.available
                else "local"
            ),
            "intrinsics_provenance": self.intrinsics_provenance,
            "uncalibrated": self.uncalibrated,
            "processed": self._processed,
            "wall_seconds": round(time.monotonic() - self._started_s, 2),
            "decisions": db_summary.get("decisions", {}),
            "objects": db_summary.get("objects", 0),
            "avg_process_ms": round(db_summary.get("avg_process_ms", 0.0), 1),
            "errors": list(self._errors),
            "demo": self.config.demo,
            "calibration": self._calibration.provenance() if self._calibration else None,
            "optional_output_jobs_dropped": self._outputs.dropped,
            "optional_output_jobs_failed": getattr(self._outputs, "failed", 0),
            "optional_output_reporter_failures": getattr(self._outputs, "reporter_failures", 0),
            "optional_output_worker_running": bool(getattr(getattr(self._outputs, "_thread", None), "is_alive", lambda: False)()),
            "perception_status_counts": dict(self._perception_status_counts),
            "ground_memory": {"enabled": self.config.ground_memory, "mode": "observation_only",
                              "motion_status_counts": dict(self._ground_memory_counts)},
            "video_restarts": getattr(self, "_source_epoch", 0),
            "frame_index_reference": "monotonic session frame index; video time is session index/fps across replays",
            "capture_to_guidance_ms": {
                "p50": float(np.percentile(self._latencies_ms, 50)) if self._latencies_ms else None,
                "p95": float(np.percentile(self._latencies_ms, 95)) if self._latencies_ms else None,
                "max": max(self._latencies_ms) if self._latencies_ms else None,
            },
        }
        if self.trace is not None:
            result["trail"] = {
                "steps": self.trace.steps,
                "gaps": self.trace.gaps,
                "route_m": round(self.trace.distance_m, 2),
                "x_m": round(self.trace.x, 2),
                "y_m": round(self.trace.y, 2),
                "heading_deg": round(self.trace.heading_deg, 1),
            }
        if self._diagnostics is not None:
            result.update(self._diagnostics.snapshot())
            result["recorded_source_sha256"] = self._recorded_source_sha256
            result["frame_record_scope"] = "processed-frame guidance enqueue; excludes later watchdog/audio events; no images or audio recorded"
        if self.config.ground_memory_planning:
            result["ground_memory"]["mode"] = "conservative_planning_veto"
            result["ground_memory"]["planning_counts"] = dict(self._ground_planning_counts)
        return result


__all__ = ["FrameResult", "LiveConfig", "LiveRunner", "PROFILE_SIZES", "PROFILES"]
