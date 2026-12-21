# Separate-model prototype hardening — 17 December 2026

## Scope

The existing SegFormer segmentation, metric-depth and YOLO detection models
remain separate. No unified-model work, new training, model replacement or
precision reduction was performed in this phase. Physical validation is outside
this software verification phase.

## Changes

- Segmentation and depth use inference mode. Live/realtime frames carry a
  monotonic deadline into perception: expired inputs skip inference and
  expired results skip geometry. Offline full-work benchmarks omit this
  cancellation. Existing final-decision expiry and the independent STOP
  watchdog remain active. Model sizes and default precision are unchanged.
- `--ground-memory-planning` enables a conservative temporal veto before
  costmap construction. Motion-checked remembered camera XYZ and original
  observation times can change only FREE cells to UNCERTAIN. Foreground depth
  does not locate remembered floor. Fresh pixel-specific re-certification,
  expiry and motion resets remove old restrictions. History creates no free
  space; malformed requested evidence causes STOP for that frame.
- Video loops retain monotonic session frame indices. Capture immediately
  revokes movement at replay, while the perception owner resets scale, RNG,
  ground memory and tracking before processing the next epoch. An older
  in-flight result cannot reauthorize movement or announce goal arrival.
- Empty looping files and decoder exceptions produce explicit session errors.
  Playback pacing is interruptible. Decoder metadata failures release the
  source; unexpected frame dimensions fail rather than reuse old intrinsics.
- Pending voice events and error-debounce keys are bounded to 256 entries;
  retained text is bounded to 2,048 characters. A closed watchdog cannot renew
  permission, restart itself or keep an old deadline. Runner instances own one
  session and must be replaced for a restart.
- Optional storage drains its bounded accepted work before its finalizer.
  Shutdown still uses a bounded wait if native storage stalls. Error-reporter
  failure cannot kill the storage owner. Independent resource-close failures
  do not skip remaining cleanup or mask the original startup error.
- Path checks run before opening sources/models. Output collisions cannot
  overwrite video/calibration inputs, weights, the root YOLO fallback or
  SQLite companions. Existing report files may be overwritten deliberately.
  Summary-save/runtime errors produce a nonzero CLI result.

## Verification

- Dedicated long-session/lifecycle suite: **27 passed**, no failures, errors or
  skips, in 18.756 seconds. Report: `reports/validation/long-session-pytest.xml`.
- Its scripted component soaks cover 14,000 decisions, 1,200 parallel
  executions with nine recoverable depth failures, and 10,000 optional-output
  submissions while storage is blocked. These are synthetic workloads, not
  14,000 model-inferred camera frames.
- Six independent actual runner/pipeline sessions use synthetic backends and
  36 total frames, checking recovery, confirmation resets, SQLite integrity,
  export ownership and worker shutdown. Additional tests inject replay races,
  closing failures, source failures, oversized voice messages and empty clips.
- Independent ground-memory tests exercise actual A* corridor blocking and
  reopening, pose direction, tilted-camera coordinates, original expiry and
  randomized grid monotonicity. Observer input isolation remains covered.
- Full regression suite: **1,014 passed, 2 skipped, zero failures/errors** in
  218.013 seconds. The skipped symlink cases require Windows privileges this
  account lacks; hardlink protection tests ran. Two expected warnings came
  from tests deliberately supplying synthetic camera calibration.
  Report: `reports/validation/separate-stack-pytest.xml`.
- Final expiry/session checks: **32 passed**, no failures/errors/skips.
  Expected host expiry now records a skipped constraint and STOP rather than
  a malformed-evidence error; genuine evidence failures still fail closed.
  Report: `reports/validation/final-expiry-session-pytest.xml`.
- A final separate-model combined run processed six actual video frames with
  ground-memory planning, frame recording, SQLite, map PNG and annotated MP4.
  All six model/geometry outputs were valid. Runtime errors, dropped optional
  jobs and failed optional jobs were zero; the storage worker finished closing.
  SQLite integrity was `ok` with six stored frame rows; the map decoded at
  900x920 and all six video frames decoded at 960x360. Recorded indices 1..6
  and the source SHA-256 matched the input. Reports/media:
  `reports/separate-stack/combined-summary.json`, `combined-artifact-check.json`,
  `combined-smoke.db`, `combined-map.png`, `combined-hud.mp4`.
  Audio was disabled and camera geometry was explicitly assumed DEMO geometry.

## Performance evidence and remaining limits

A first fresh full-model comparison did not finish during severe host memory
pressure: approximately 100 MiB of physical RAM was available at the failed
warmup attempt. A later three-frame full-work smoke completed with separate
models, one warmup frame, CPU two-thread parallel inference, valid segmentation,
depth, detection and geometry on all three frames, and no runtime errors.
Median host-read-to-guidance age was **4,704 ms**, maximum **5,046 ms**; all three
decisions were STOP_UNCLEAR. Model warmup took about 67 seconds under host load.
Report: `reports/separate-stack/current-smoke-benchmark.json`.

This short run verifies execution and does not establish sustained performance
or a speedup. Earlier successful separate-model trials remain in `reports/phase1`; their
two-thread-parallel median host age was 1,445.5 ms and all decisions were STOP.
They are historical, load-sensitive measurements, not a measurement of this
new revision or proof of smooth realtime operation.

The six-frame combined run had median host-read-to-guidance age **2,718.5 ms**,
maximum **5,047 ms**. All six observations expired against the unchanged
one-second deadline: guidance stopped and ground-memory planning was skipped.
Thus this real-model run verifies the conservative failure path and export
integration; the useful route-veto behavior is established by the separate
fresh synthetic corridor tests. Host load differs between these short trials,
so their timing difference is not a controlled speedup measurement.

The depth model remains the main measured CPU bottleneck. More threads are
not necessarily faster. Native inference/storage calls cannot be forcibly
interrupted safely; deadlines revoke guidance and discard obsolete work.
The 10 FPS objective is not established. Ground memory may add unnecessary
STOPs and cannot bridge an unseen near-field gap or make occluded ground
walkable. These software tests do not establish distance accuracy or route
safety, even when physical validation is excluded from project scope.

See [runtime experiments](runtime_experiments.md) for the separate-model run
command and reproducible performance comparisons.
