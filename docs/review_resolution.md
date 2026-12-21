# Review resolution — 16 December 2026

The baseline review identified 31 findings. This file distinguishes implemented
repairs from capabilities that still require data, hardware or new research.
See [operation and validation](prototype_validation.md) for commands and limits.

## Verification of this change

- Full project suite: **598 passed in 106.60 seconds** using the project virtual
  environment; report: `reports/validation/pytest.xml` (local, ignored by Git).
- Offline real-model integration: two frames from an existing local camera
  image encoded as a short clip, original SegFormer/depth/YOLO stack, no network,
  microphone, camera acquisition, audible speech or database. Both frames
  produced STOP_UNCLEAR under the one-second freshness rule; no errors were
  reported. Summary: `reports/smoke/real-model-summary.json`.
- That smoke run took 105.72 seconds including cold model loading; its slower
  frame took about 103.92 seconds. These are integration timings under the
  current machine load, not a clean steady-state benchmark or proof of 10 FPS.
- Additional storage-budget check confirmed that recording disables further
  writes without deleting existing history. Python source parsing and
  `git diff --check` passed.
- Hardware audio, live microphone, Linux/macOS output, CUDA inference and
  independently labeled pedestrian routes were not tested. The CUDA tensor
  allocation repair is covered structurally; actual GPU execution remains
  unverified. No real navigation model was retrained or adopted.

## Finding dispositions

1. **Unchecked start gap:** removed forward start relocation. Unknown actual
   origin produces STOP. Near-field observability remains a physical limitation.
2. **Stale guidance:** capture deadlines gate publication and queued/active
   speech; independent watchdog revokes an expired movement instruction.
3. **Silent perception loss:** missing perception and camera/worker failure
   produce explicit STOP; terminal-state checks prevent late results reviving it.
4. **Obsolete speech after STOP:** emergency playback cancels old active,
   normal, priority and scheduled output. Queues and histories are bounded.
5. **Uncalibrated floor certificate:** calibrated operation requires a validated
   runtime bundle. Heuristic cutoffs require explicit DEMO mode.
6. **Disconnected veto check:** original floor/veto masks now reach abstention.
7. **Zero-length movement path:** no target is explicit, and guidance rejects
   paths without progress. No-cloud callers also fail closed.
8. **Discarded degenerate depth bounds:** runtime artifacts reject unusable
   pooled/group quantiles; uncertainty-stage failures stop the runtime.
9. **Road/terrain as floor:** removed unsuitable terrain from floor defaults.
   Terrain policy still requires deployment-specific evaluation.
10. **Disconnected detections:** validated detector boxes veto floor before
    lifting and BEV. They do not invent 3D object extents or fix absent depth.
11. **Unreachable arrival:** reachable approach, fresh valid geometry, stable
    identity, ground proximity and forward bearing now gate arrival.
12. **Track identity errors:** empty frames age tracks, associations are class
    aware, previous boxes are retained, and constructing another tracker cannot
    reset existing IDs. This remains a simple IoU tracker, not full ByteTrack.
13. **Ignored distortion:** resized RGB, labels, depth and image support share
    consistent distortion rectification and intrinsics.
14. **Calibration/runtime mismatch:** added a runtime calibration command and
    exact context checks. Offline/live temporal cadence, correlated samples and
    deployment shift remain validation limits; raw-patch artifacts are separate.
15. **CUDA mask mismatch:** sky mask is allocated on the model's tensor device.
16. **Incomplete training resume:** checkpoint state includes optimizer, EMA,
    scaler, schedule, random state and loader state; epoch streams reset private
    augmentation state. Legacy partial resumes are refused. Tiny CPU fixtures
    verify uninterrupted versus resumed model/EMA/optimizer equality.
17. **Test-set selection leakage:** glass test split is excluded from selection;
    stable validation holdouts and split manifests are used. Scene grouping
    requires real scene/route metadata; image-only splits are labeled as such.
18. **Semantic-only best selection:** candidates must satisfy instance-retention,
    hazard-miss and false-walkable limits; final export requires eligible state.
    These research limits do not establish real-route safety.
19. **Repeated augmentation:** advancing seeded generators replace per-item
    constant seeds; finite epoch streams support reproducible restart.
20. **Malformed-label negatives:** converters reject malformed/missing annotation
    ambiguity and check mask encoding/writes. Conversion failures are explicit.
21. **Interval reporting:** zero lower bounds and one-sided intervals are handled;
    invalid counts and interval support are reported instead of filtered away.
22. **Windows-only TTS:** interruptible native backends support platform-specific
    engines. Availability is checked; physical audibility remains unverified.
23. **Low application speed:** stale results stop; capture-to-guidance latency
    percentiles are reported. **The 10 FPS target remains unmet.** No weaker
    safety threshold or model-only FPS is presented as a speed fix.
24. **No persistent validated map or forecast:** **still a local-navigation
    prototype.** Display trace/zones are isolated and bounded. No SLAM, global
    route following or dynamic collision prediction is claimed or added.
25. **Flat ground/fixed mounting and hazard assumptions:** mount values are
    validated and bound to calibration. **Glass, drop-offs, ramps, small curbs
    and changed mounting remain unvalidated capabilities**, requiring real data
    and potentially additional sensing; code-only tests cannot resolve them.
26. **Synchronous optional outputs:** bounded asynchronous worker isolates exports
    and recording. Shutdown submission is serialized; database, map, history,
    error and timing budgets limit growth. Slow jobs may drop telemetry.
27. **Unbounded global voice:** focus scope, recording cap, recognition deadline
    and bounded outstanding requests added. Cloud audio/transcript transmission
    is documented. Unsupported focus platforms do not silently record globally.
28. **Archive escape:** member paths, duplicate destinations, symlinks,
    compression, sizes and CRCs are validated before extraction.
29. **Reproducibility:** immutable HF revision/hash manifests, runtime version
    binding, optional research dependencies and content-based experiment/split
    manifests added. Instance training labels, membership/order and augmentation
    configuration are bound as well. This is not a CVE or license audit.
30. **Insufficient independent validation:** adverse-case tests and a local
    real-model smoke check added. Calibration input attestation/geometry/leakage
    checks added. **Independent real-route evidence is still required.**
31. **Scattered policy:** shared artifact/model setup, safety primitives,
    calibration bundles and output worker extracted; runtime no longer imports
    private script implementations. Legacy configuration and large modules still
    merit incremental cleanup; wholesale architecture replacement was avoided.

No runtime certificate was manufactured from the existing unlabeled own-camera
frames. The experimental E1 model remains outside live navigation. Improvements
to actual model quality, locomotion coverage and sensor performance require a
separate measured development cycle.
