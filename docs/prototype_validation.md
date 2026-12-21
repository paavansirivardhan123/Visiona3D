# Prototype operation and remaining validation

The next implementation phase is documented in
[next-phase verification](next_phase_validation.md) and
[runtime experiment commands](runtime_experiments.md). It adds explicit compute
controls, experimental unified perception, observation-only ground history,
decision recording, scenario checks and fresh movement confirmation.

The December hardening changes address the reproduced implementation failures.
They do not establish that an RGB camera can safely guide a pedestrian in the
field. Use a controlled environment with a sighted supervisor for experiments.

## Run the visual prototype

```powershell
python starter.py
# Or explicit, reproducible options:
python starter.py --demo --source 0 --hfov 75
python starter.py --demo --source route.mp4 --hfov 75 --headless --no-speech --no-voice --no-db --max-frames 20 --summary-json reports/run.json
```

Interactive startup labels itself DEMO. Direct commands require `--demo` for
unvalidated operation. A measured intrinsic file alone does not calibrate the
neural depth or floor confidence. `--demo` permits experimental confidence
thresholds; it does not bypass unknown space, geometry failures or frame expiry.

The default capture-to-guidance budget is one second, a starting value requiring
validation. Expired results generate STOP. `--max-frame-age` permits an explicit
0.05–5 second experimental budget; increasing it does not make delayed guidance
safe. A separate watchdog revokes a previous movement instruction when its
capture deadline passes, even if inference is blocked.

The planner now starts at the actual user position. A forward-facing camera
often cannot see the floor under the user. That area remains UNKNOWN and the
correct current response is STOP, even if a clear region is visible farther
ahead. The app no longer jumps its start into that region. Useful locomotion
needs validated near-field visibility or a separately validated localization
and occupancy-continuity source; neither is supplied by the display-only trail.

Speech uses interruptible native processes: installed Windows System.Speech
voices through hidden PowerShell, `espeak-ng`/`espeak` on Linux, or `say` on macOS.
STOP discards pending movement speech. Movement and object announcements expire
with their input frame, including during playback. Startup checks backend
availability; actual speaker audibility and warning latency need a hardware
check. `--no-speech` supports visual evaluation. Push-to-talk is focus-scoped on
Windows, capped at ten seconds and bounded by recognition timeouts. Other
platforms require an application focus callback; global recording is not used
as an implicit fallback. Recognition sends audio to Google; enabling Gemini
sends transcripts there too. Local goal parsing does not make recognition
offline.

## Calibrated operation

`scripts/calibrate_runtime.py --help` describes the offline fitting command.
It uses the same profile, rectification, detector veto and scale estimation as
the live model path. It requires measured dense camera Z-depth, semantic labels
in the original `0,1,2,3,4,255` convention, measured camera intrinsics, at least
two calibration routes and separate test routes. Route manifests must declare
measured-depth provenance; that declaration is an attestation, not proof that
measurements are correct. Input geometry, copied frames across routes, label
values and paths are checked before fitting. Failed model/geometry frames are
reported as failures rather than silently excluded.

```powershell
python scripts/calibrate_runtime.py data/real_routes --intrinsics reports/camera_intrinsics.json --calibration-routes route_01 route_02 --test-routes route_03 --profile fast --out reports/runtime-calibration.json
python starter.py --source 0 --intrinsics reports/camera_intrinsics.json --calibration-bundle reports/runtime-calibration.json --profile fast
```

The calibration command samples one valid depth pixel per frame, reports held-out
pixel coverage and floor false-positive risk by route, and refuses to write a
bundle if its held-out checks fail. It is not a route-completion or simultaneous
nearest-obstacle certificate. Correlated frames, selected valid pixels, outdoor
conditions, transparency and offline all-frame versus live dropped-frame scale
history can still change coverage. An independently labeled real-route study
is required. Existing raw-patch `depth_interval.json` experiments cannot be
treated as a matching runtime bundle.

Bundles bind model contents, library versions, camera JSON, mount height/pitch,
profile/resolution, scale/RANSAC settings, veto settings and policy versions.
Changing these requires recalibration. Model fetching records immutable HF
revisions and file hashes in `weights/model-manifest.json`; subsequent downloads
reuse and verify those identities. Keep that manifest with the experiment.
Offline inference never fetches missing model files.

## What changed after the review

- Navigation fails closed on missing cloud/certification, invalid intervals,
  camera/perception failure, expired frames and paths without progress. Veto
  fractions reach abstention, and detectors veto free space before geometry.
- Road and unsuitable terrain no longer default to pedestrian floor. Camera
  distortion and unsupported image borders are handled consistently.
- Arrival needs a stable target, reachable approach, valid fresh geometry,
  ground-plane proximity and a forward bearing. Class-aware tracking ages on
  empty frames and uses actual previous boxes.
- Optional SQLite/export work uses a bounded worker; slow storage drops
  telemetry rather than delaying STOP. Recording has a soft 512 MiB database
  budget, including WAL, and disables further writes without deleting history.
  Map cells, object markers, trail history and error/latency buffers are bounded.
- Research checkpoints restore optimizer/EMA/scaler/random state and deterministic
  streams. Invalid legacy partial resumes are refused. Augmentation advances,
  malformed labels fail explicitly, archive paths are constrained, and interval
  reporting includes zero lower bounds and one-sided intervals.
- Checkpoint selection keeps test splits out of selection and imposes object
  retention and hazard/false-walkable conditions. Experiment manifests bind
  data and environment. Historical E1 checkpoints remain research evidence,
  not approved replacements for the original models.

## Verification and unresolved capabilities

Run the complete suite with the project virtual environment. If Windows temp
folder permissions interfere, pass a fresh workspace-local `--basetemp`:

```powershell
.\.venv\Scripts\python.exe -m pytest --basetemp reports/pytest-check
```

The tests cover adverse cases without opening devices. Small synthetic training
fixtures check interrupted versus continuous state; they do not train a new
navigation model. A local real-model two-frame smoke run can verify integration
with networking, microphone and speech disabled. Its startup timing must not be
reported as steady-state FPS.

Remaining work needs evidence, not another confidence cutoff: independent real
routes with hazard labels, near-field visibility, camera mounting stability,
glass/drop-off/ramp/curb behavior, dynamic obstacle motion, audibility, clean
hardware latency and long-session reliability. There is still no validated
SLAM, global destination routing, IMU fusion, rear coverage, dynamic collision
forecast or certified user-speed/stopping-distance model. The 10 FPS target has
not been met. Reducing STOP frequency by weakening checks is not validation.

Optional conversion/export packages are declared in `requirements-research.txt`;
install them only for that workflow and retain its resolved environment manifest.
