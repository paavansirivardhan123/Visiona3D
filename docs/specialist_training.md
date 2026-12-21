# Specialist teachers and one compact student

Use [visiona_specialist_training.ipynb](../notebooks/visiona_specialist_training.ipynb)
for the approved next experiment. It reuses the existing private Drive dataset
bundle and preserves the earlier joint-model runs. Every training flag starts
`False`; importing the modules does not train or download anything.

## Setup and execution

1. Use a compatible Python 3.11/3.12 CUDA runtime. For the existing Colab setup,
   choose runtime version **2026.07 (Python 3.12)** and a **T4 GPU** or better.
   Keep the current environment unchanged when resuming an experiment.
2. Mount the same Google Drive account. Reuse `/content/Visiona3D` when present;
   otherwise enable `RUN_PREPARE_WORKSPACE` to verify and extract the **existing**
   106 archive parts. Do not upload the 7 GB dataset bundle again. The general
   transfer and dataset instructions remain in [joint_training.md](joint_training.md).
3. The original bundle predates the specialist code. Enable
   `RUN_APPLY_SOURCE_OVERLAY` to install the current source revision from
   `specialist_source_manifest.json` in the same Drive folder. The installer
   checks every listed SHA-256 and compiles all five modules before replacing
   any source file; previous source is backed up outside the Python package.
   Use the newest reviewed manifest supplied with its matching files. No hashes
   are guessed or hard-coded in the notebook. Restart the kernel before applying
   an overlay if project modules have already been imported.
4. Install dependencies only if needed (`RUN_INSTALL`), then restart the kernel
   if prompted. Re-run mount, paths/settings and environment setup. A kernel
   restart preserves the extracted files; deleting the runtime does not.
5. The notebook restores the verified official `weights/yolo26s-seg.pt` from
   `pretrained/yolo26s-seg.pt` already saved in the same private Drive folder. Keep
   `weights/yolo26n-seg.pt` and the preserved reference checkpoint
   `runs/checkpoints/J2_seed17_S2_partial/last_resume.pt` available. The notebook
   checks local files and never silently substitutes or downloads weights.
6. Enable `RUN_PREPARE` and run the content-hashed split audit. Inspect the plan;
   enable `RUN_GPU_PREFLIGHT` for the synthetic CUDA optimizer checks. These
   checks do not establish real-data accuracy and save no trained checkpoint.
7. Enable `RUN_TRAIN_SPECIALISTS` and run that cell. Outdoor, indoor, and hazard
   teachers train **sequentially**, with separate run folders. If any specialist
   has no useful validation-qualified classes, the cell stops with reports.
   Inspect the reported reasons; do not force a weak checkpoint into the pool.
8. Only after all teacher reports qualify, enable `RUN_TRAIN_STUDENT`. It builds
   one nano student using the frozen object teacher, qualified semantic teacher
   routes, and the original ground-truth losses. Run student validation next.
   Final tests remain disabled and require passing validation plus the exact
   candidate name and checkpoint SHA-256. No automatic prototype replacement occurs.

## Fixed initial experiment

- `MTD1_seed17`, image size 416, batch 4, workers 0, seed/split seed 17,
  deterministic operations, AMP, 500 steps per epoch, patience 8, validation
  limit 100 per source and 100 instance selection images.
- Each specialist: YOLO26s-seg architecture, 20 epochs, backbone frozen at 11
  layers, learning rate 0.0002. Outdoor uses COCO-Stuff/BDD/sidewalk; indoor
  uses ADE20K; hazards uses GDD/stairs/ADE20K. The existing partial labels and
  source-balanced sampling remain in force.
- The prior nano checkpoint supplies the comparison reference and initial
  student weights. Student: 30 epochs, freeze 6, learning rate 0.0001. A new
  experiment owns its optimizer and schedule; this is not a resume of J2.
- The nine-hour time budget applies to each training invocation. Time limits
  and Colab disconnections can require another invocation with identical
  settings. Checkpoints save at epoch boundaries, so unfinished epoch work can
  be lost. Run names/configuration/teacher hashes bind a faithful resume.

The 500-step budget is a sampled epoch, not a full sweep of every dataset image.
Longer training alone is not evidence of improved accuracy. Changed settings,
data, source revisions or teacher identities require a new experiment name.

## What qualifies, and what remains unproven

A specialist may teach only source/class combinations with sufficient validation
support (100 positive pixels and three positive images), IoU at least 0.30,
precision and recall at least 0.50, and IoU improvement of 0.02 over the trained
reference. Specialist object metrics are recorded as diagnostics; specialists
are not deployment candidates. The student retains the ordinary instance
retention, path, floor, hazard and false-walkable gates.

Semantic distillation uses only declared, explicitly supervised, non-void pixels
where a confident teacher agrees with ground truth. It does not create negative
labels for classes absent from a dataset. Teachers exist during training only;
the exported student remains a single compact joint model. Depth stays separate.

Check `runs/checkpoints/MTD1_seed17_*` for `last_resume.pt`, eligible
`best_resume.pt`, validation diagnostics and teacher reports. The student also
records `distillation_plan.json` with teacher and loss-policy identities.
Failed gates remain failed; there is no promised accuracy or paper acceptance.
For research claims, compare against matched ordinary joint training and the
separate-model prototype, and measure latency/memory on the target hardware.

## Launch status on December 20, 2026

The source overlay and official teacher initialization were uploaded and verified
in Colab. The next GPU launch was refused with: "You cannot currently connect to
a GPU due to usage limits in Colab." No MTD1 specialist or student training has
started. The old runtime was replaced by a CPU session; the Drive files and J2
checkpoints remain preserved. Reconnect to an available CUDA runtime, restore the
workspace and overlay, then run audit, preflight and training in order. The
notebook refuses full training on CPU. No paid compute purchase was made.
