# Measured runtime experiments

The default stack and the navigation safety checks remain in place. These
commands use local model files. They do not train or download models.

## Current separate-model prototype

Current development uses the existing SegFormer, metric depth and YOLO detector
as separate models. Unified-model work and training are deferred. For a file
demo with the previously measured two-thread parallel configuration:

```powershell
.\.venv\Scripts\python.exe starter.py --demo --source "sample-vid/FRONT/VID2.mp4" --hfov 45 --profile fast --cpu-threads 2 --parallel-inference --warmup-frames 1 --ground-memory-planning --record-frames --max-frames 90 --map-png reports/separate-map.png --summary-json reports/separate-run.json
```

`--demo` labels assumed camera geometry. `--profile fast` changes model input
resolution relative to `quality`; this affects accuracy as well as speed.
Choose the depth variant that matches the intended scene. This command uses
the existing indoor default; an outdoor checkpoint must be locally available
before selecting `--depth-variant outdoor`.

Live/realtime processing now passes a host deadline into perception. Expired
inputs skip inference; results that expire during inference skip geometry.
Native model calls cannot be interrupted, and final guidance still checks the
deadline. Every-frame `--no-realtime` playback retains full processing, allowing
benchmarks to compare the same workload. Inference mode removes autograd
overhead without changing weights, input resolution or numerical precision.

See [separate-stack validation](separate_stack_validation.md) for current
verification results and the limits of the available performance evidence.

## Compare execution settings

Run from the project root, with other heavy jobs stopped:

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_runtime.py --source "sample-vid/FRONT/VID2.mp4" --demo --hfov 45 --profile fast --cpu-threads 2 --frames 30 --out reports/benchmark-sequential.json
.\.venv\Scripts\python.exe scripts/benchmark_runtime.py --source "sample-vid/FRONT/VID2.mp4" --demo --hfov 45 --profile fast --cpu-threads 2 --parallel-inference --frames 30 --out reports/benchmark-parallel.json
```

Compare the same source, start frame, profile and thread count. Repeat runs
before selecting a setting. More threads and parallel execution are not always
faster. `--device auto` can select an available accelerator; an explicitly
requested unavailable CUDA/MPS device fails clearly. CPU is still the default.

The report hashes the video and model files, records environment/configuration,
and requires all requested frames and all three valid model outputs. It reports
setup, warmup and per-stage timings separately. Geometry failures and STOP are
reported; a complete **performance** report is not a successful navigation test.

Timing starts immediately before the host source read. Unknown camera driver
buffering and exposure time are outside this measurement. Guidance enqueue is
not audible speech onset. Audio, display, database and map/video exports are
disabled by this benchmark. Run the complete hardware loop separately.

Parallel inference joins raw predictions for the same frame before dependent
postprocessing. Only one perception frame is in flight. Closing invalidates
results; it cannot forcibly cancel an active native model operation. The
independent guidance watchdog remains responsible for expiry during a stall.

## Experimental unified perception

This is an earlier opt-in experiment. It is deferred from the current
separate-model hardening work and is never selected by the command above.

```powershell
.\.venv\Scripts\python.exe starter.py --demo --source "sample-vid/FRONT/VID2.mp4" --hfov 45 --profile fast --cpu-threads 2 --warmup-frames 1 --unified-checkpoint "notebooks/work/checkpoints/E1_frozen_backbone/best_resume.pt" --no-voice --max-frames 30
```

The checkpoint produces object predictions and semantic scores in one shared
forward pass. Depth remains a separate model. No result is cached across frames.
The adapter reverses centered letterboxing for both outputs and conservatively
maps the eight independent semantic scores into the runtime contract.

This is explicitly DEMO ONLY. Existing floor/depth calibration and fusion
artifacts cannot be reused. The historical E1 model has weak stored accuracy
results and is not adopted by default. An execution smoke test does not validate
the new mapping, resolution, distance accuracy or navigation behavior. Compare
labeled independent routes and fit matching artifacts before any promotion.

The 10 FPS objective remains unmet. An always-STOP run can be useful integration
evidence while providing no useful route guidance.

## Observe temporary ground occlusion

Add `--ground-memory` to a normal live/video command. The HUD marks sparse
previously observed ground behind nearer surfaces in purple and labels the
history as observation only. Movement continues to use current certified
evidence. Memory cannot bridge an unknown gap at the user's origin.

Use `--ground-memory-planning` to enable the observer plus its conservative
planning veto. It projects remembered camera XYZ through the current ground
plane, using original observation times. Sparse cells containing still
unconfirmed remembered points can change only from FREE to UNCERTAIN, before
costmap inflation. Current foreground depth does not locate remembered floor.
No history creates FREE cells, fills a polygon or clears an obstacle. A fresh
certified observation at the remembered pixel supersedes that history; a
different floor sample in the same cell does not erase partial occlusion.
Depth-consistent but uncertified samples retain their original expiry.

This restriction may produce additional STOPs. Valid motion resets/expiry
discard history; malformed or unavailable requested evidence makes that
frame's planning STOP. The feature has synthetic planning tests, not a claim
that hidden ground can support continued walking.

The observer uses scaled camera Z-depth, forward/backward optical flow, PnP,
spatial support, reprojection and current-depth consistency checks. It stores
at most 5,000 points and tracks at most 300 features. Original observations
expire after 1.5 seconds; warping or occlusion does not refresh their age.
Camera cuts, unreliable motion, scale jumps, invalid geometry and excessive
time gaps reset history. These thresholds still require real-route validation.
Dominant moving objects, monocular depth errors, blur and repeated textures can
undermine motion estimation.

Video history uses the monotonic session playback timeline; camera history uses host time.
The source frame must also pass host freshness and model/geometry checks before
it can seed history. The HUD suppresses history when its displayed frame grows
stale, including while inference is stalled. On slow hardware history may stay
unavailable. Increasing `--max-frame-age` changes an experimental deadline; it
does not improve processing speed or establish safe guidance.

## Record processed decisions

Add `--record-frames --summary-json reports/recorded-run.json` to save decision
records in a run summary. Use `--no-realtime` with prerecorded evaluation clips
to process every frame. The first decoded frame is numbered **1**; after
`--start-frame N`, the first processed index is N+1.
Indices continue increasing across `--loop` replays. At each replay boundary,
movement is revoked and model/motion/tracker references reset before the next
epoch is processed. Video source time is session index divided by FPS; it is
not the original file timestamp after replay. Use a single pass for labels
that refer to one occurrence of a file frame.

Records include decisions, headings, source time, host age, distances and stage
status. They contain no images or audio. The source video is hashed. Recording
keeps at most 4,096 records and explicitly reports truncation. These are
processed-frame guidance-enqueue snapshots; later watchdog events and actual
audible speech are outside their scope.

## Check camera calibration quality

Capture varied checkerboard views using `scripts/capture_calibration.py`, then
fit intrinsics with `scripts/calibrate_camera.py`. Use their `--help` for board
dimensions and square size. Board dimensions describe inner corners and square
size is in metres. Use the actual camera resolution and final mounting position.

```powershell
.\.venv\Scripts\python.exe scripts/check_camera_setup.py --intrinsics reports/camera_intrinsics.json --source "sample-vid/FRONT/VID2.mp4" --mount-height 1.4 --pitch 15 --out reports/camera-preflight.json
```

Supply measured mounting values. The optional source is a prerecorded video
from the calibrated camera; its resolution must match. Preflight checks declared
geometry, distortion, board-view count and reprojection quality. Missing quality
evidence is incomplete; synthetic or inconsistent evidence fails. A passing
preflight does not authenticate measurements or replace the separate runtime
floor/depth calibration bundle.

## Compare with independent scenario annotations

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_scenarios.py --summary reports/recorded-run.json --labels data/route-labels.json --out reports/scenario-checks.json
```

The CLI `--help` contains the version-1 label structure. Set `source_sha256` to
the exact video hash and independently annotate the recorded frame indices.
Each named scenario lists frames with allowed decisions. Optional fields specify
heading ranges, measured nearest-obstacle horizontal ground range, distance
error tolerance and host-age limit. Camera Z-depth is a different quantity from
the ground range used by obstacle telemetry. Do not copy predictions into labels.

Include both movement-required and STOP-required observations. An always-STOP
model then fails the movement cases. Reports separate missing frames, failed
model evidence, missed required STOP, unnecessary STOP, heading errors, distance
errors and excessive host age. Interval coverage is descriptive; it is not a
simultaneous collision or route certificate. Without explicit tolerances,
distance annotations provide descriptive errors rather than an accuracy gate.

Exit codes: 0 means the supplied balanced expectations passed, 1 means failed
or incomplete evidence, and 2 means invalid inputs. Every report states
`navigation_validated: false`. Actual route outcomes, camera buffering, warning
audibility and user reaction still require physical controlled tests.

## Movement confirmation

GUIDE requires two fresh, distinct observations supporting a consistent
direction by default. Abrupt direction changes restart confirmation. During
confirmation the output is STOP_UNCLEAR; it never repeats the old movement
direction or averages steering into an unvalidated path. Accepted output uses
the current frame's heading. STOP is immediate, and fresh CAUTION is immediate.
Expired or reordered observations cannot count toward confirmation.

`--movement-confirmations` selects 1–5 observations for an explicitly configured
experiment. More confirmations can increase unnecessary stopping on slow
hardware. The ordinary frame deadline and independent watchdog still apply.
Speech enqueue exceptions revoke that frame's movement and latch an audio
failure until the session is restarted after checking the output device.
