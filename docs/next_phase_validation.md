# Next-phase implementation and verification — 16 December 2026

This records the preceding implementation phase. The subsequent
[separate-model hardening](separate_stack_validation.md) adds an explicit
conservative ground-memory planning veto and session reliability changes;
unified-model development is deferred.

## Implemented

1. Explicit inference device/thread selection, bounded same-frame parallel
   execution, isolated warmup, stage timings and a reproducible video benchmark.
2. An explicit DEMO-only unified-model adapter sharing object and semantic
   computation, with conservative label conversion and independent depth.
3. Bounded observation-only ground history with motion/depth checks, expiry,
   scene-cut resets and a labeled HUD overlay. History never certifies free
   space or enters the planner.
4. Hashed, bounded decision recording; camera-quality preflight; independent
   scenario checks for decisions, direction, distance and host latency. Missing
   evidence and always-STOP behavior cannot masquerade as balanced validation.
5. Fresh movement confirmation, immediate STOP/fresh CAUTION, and an audio-error
   latch that revokes movement when speech enqueue or cancellation fails.

The default perception models remain selected. The historical E1 checkpoint is
available only through an explicit experimental option and cannot reuse the
original calibration/fusion artifacts. No new model was trained or promoted.

## Verification

- Full suite: **878 tests passed**, zero failures/errors/skips, in 241.22 seconds.
  Machine-readable report: `reports/validation/next-phase-pytest.xml`.
- Subsequent display-only corrections passed the targeted playback, map, live
  execution, memory-isolation and guidance-stability regression checks. Footer
  text was visually inspected; HUD FPS now excludes startup/warmup.
- All 190 project Python files parsed; `git diff --check` passed.
- Original-model benchmark runs processed 30 consecutive frames per setting
  from `sample-vid/FRONT/VID2.mp4`, with separate warmup and valid model outputs.
  Single trials varied substantially: two-thread sequential host-age median
  2687.5 ms, two-thread parallel 1445.5 ms, four-thread sequential 1757.5 ms.
  These trials are sensitive to machine load and are not a controlled speedup
  guarantee. All produced STOP; the 10 FPS objective remains unmet.
- The unified-model integration check processed three frames without runtime
  errors. The original-stack ground-history integration processed four frames;
  history correctly reset because host freshness was invalid.
- A combined six-frame run exercised unified perception, ground-history
  diagnostics, movement confirmation, decision recording, database, map and
  annotated-video export. It recorded six decisions without truncation, runtime
  errors or dropped optional jobs. SQLite integrity was `ok`; all six DB frame
  rows were present; the PNG and all six video frames decoded.
  Artifacts: `reports/next-phase/combined-summary.json`, `smoke.db`, `map.png`,
  and `hud.mp4`. This run used assumed camera geometry and muted audio.
- Combined-run median host-read-to-guidance age was 2094 ms. Every frame
  correctly returned STOP_UNCLEAR under the one-second deadline. This is
  integration evidence, not a successful walking demonstration.

Reports and generated media are local ignored outputs rather than model or
training assets. See [runtime experiments](runtime_experiments.md) for commands.

## Evidence still needed

- Measured camera intrinsics/mounting and independent routes with measured
  depth and hazard annotations; no runtime calibration was fabricated.
- Sustained performance on the intended device, including physical camera
  buffering, motion blur, warning audibility and user reaction time.
- Independent accuracy comparisons before adopting a unified checkpoint.
- Real-route ground-memory pose accuracy and occlusion tests before allowing
  remembered evidence to affect navigation. Unknown near-field space still
  causes STOP.
- Glass, drop-offs, curbs/ramps, dynamic collision prediction, localization and
  global routing remain unvalidated or undeveloped capabilities.

Automated tests cannot establish independent walking safety. The completed
software phase supplies controlled experiments and measurable failure reports.
