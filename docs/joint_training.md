# Joint-model training on Colab or Kaggle

The current navigation prototype remains the reference. The new notebook is
[visiona_joint_training.ipynb](../notebooks/visiona_joint_training.ipynb).
It prepares a controlled experiment using the pretrained YOLO26n-seg shared
backbone/neck, its 80-class object/instance head, and an eight-class semantic head.
Depth stays separate. This is a multitask adaptation of an existing architecture;
it is not a new YOLO generation or a merge of pretrained weight files.

## What is prepared

- The existing COCO instance stream and converted COCO-Stuff, ADE20K, glass,
  sidewalk and stairs sources are reused.
- BDD100K supplies 7,000 official training and 1,000 validation pairs. Six have
  mismatched image/mask dimensions and are excluded with recorded identities:
  usable conversion is 6,996 training and 998 validation pairs.
  Road, sidewalk/path, wall and sky are supervised; missing glass/floor/stairs/door
  annotations never become negative labels for those classes.
- The sidewalk source's supervision metadata is corrected for the same reason.
- Augmented stairs training copies whose original filename occurs in validation
  are excluded in memory: 81 training records from the current snapshot. Original
  files are preserved.
- Nine byte-identical ADE20K training/validation pairs were found by content
  audit. Their training copies are excluded using
  `notebooks/analysis/known_duplicate_exclusions.json`, only while both image
  hashes match. Validation and raw files are preserved.
- The separate `Sidewalk_1.v1i.yolo26` export is excluded: training labels are
  absent, its test labels are boxes rather than semantic polygons, and originals
  overlap across splits. The 194 own-camera frames remain unannotated.
- Image/content overlap is checked across both tasks' train, selection and final
  roles. COCO instance and semantic tasks share exactly the same selection images.
- The trainer supports explicit GPU selection, seeded loaders, staged weight
  transfer, strict resume, AMP overflow handling and deterministic semantic resize.

The local COCO subset contains 22,408 training and 1,000 validation images, not
the full COCO image dataset. The existing converted sources contain 51,512 masks
before the new 7,994 usable BDD pairs and virtual exclusions/holdout partitions.
No full new training run or improved accuracy is claimed by this preparation.
After the current exclusions and training-derived holdouts, the semantic training
stream contains 53,894 examples across six sources.

BDD is captured from vehicle viewpoints. It adds road/path examples but does not
establish performance from a pedestrian camera, on Indian routes, or indoors.
Curbs, potholes, tactile paving and step-downs are not new classes in this
eight-class head. Own-camera annotation and independent route-level testing
remain necessary for those claims.

## BDD download and conversion

From the repository in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_joint_datasets.py --download
```

To validate/reuse the downloaded archives and regenerate conversion without
network access, omit `--download`. The command keeps a 6 GiB disk reserve,
validates exact archive sizes/layout and ZIP CRC, records SHA-256, preserves
official split identities, and writes coverage/manifest files atomically.
Only annotated train/validation pairs are extracted. Downloads total
1,271,665,206 bytes. The official portal currently links HTTP archives; recorded
local SHA-256 values identify the bytes and are not publisher signatures.

The completion record is
`notebooks/Datasets/bdd100k/dataset_manifest.json`. The workflow verifies this
record, coverage hashes, all usable referenced pairs and partial supervision
before loading the nested BDD directories. An interrupted conversion cannot
silently become a training source. Official provenance:
[Berkeley download portal](http://bdd-data.berkeley.edu/download.html),
[label definitions](https://github.com/bdd100k/bdd100k/blob/master/bdd100k/label/label.py),
[dataset paper](https://arxiv.org/abs/1805.04687).

## Transfer to a private GPU workspace

1. In Colab, select **Runtime → Change runtime type → Runtime version: 2026.07
   (Python 3.12)** and **T4 GPU** (or another CUDA GPU). The pinned NumPy 1.26 /
   OpenCV 4.9 stack requires Python 3.11 or 3.12; Python 3.13+ is unsupported.
   For Kaggle, choose a compatible Python 3.11/3.12 CUDA environment.
   Transfer the repository code,
   `requirements-training.txt`, the complete `notebooks/analysis` directory, and
   `weights/yolo26n-seg.pt`.
2. Transfer `notebooks/Datasets` with its relative directory structure intact.
   Preserve raw images referenced by coverage, converted masks, COCO polygon
   labels, `train_subset.txt`, `val_subset1000.txt`, and dataset notices/manifests.
   Archives may stay locally once all referenced pairs and the manifest exist.
   Keep BDD raw label masks and the six excluded pairs too: readiness checks
   verify their recorded dimensions, so do not package only coverage-listed RGB.
   Do not include `.venv`, credentials, `.env`, or Hugging Face `.cache` metadata.
3. Transfer the current YOLO detector weights and the complete local
   `weights/segformer-b0-ade` folder for the baseline comparison cells.
4. Open the notebook and set `VISIONA_REPO`, `VISIONA_DATA`, `VISIONA_OUTPUT` and
   `VISIONA_BASE_WEIGHTS`, or edit its path cell. Use persistent writable storage
   for output. Kaggle inputs are read-only: copy the prepared data snapshot into
   `/kaggle/working` before preparation, since COCO YAML/split metadata is rebuilt.
5. Enable `RUN_INSTALL` once if needed, install the training-only dependencies,
   then restart the kernel. Preserve the runtime's compatible CUDA PyTorch build.
   The setup cell prints the Python version and streams pip output. If setup is
   interrupted, its pip child is stopped; rerun setup after checking the error.
   Dataset/weight folders are gitignored and do not arrive through `git clone`.

The local COCO training directory is a link to
`C:\visiona_data\coco_train_images`. When transferring, copy the actual images
into `Datasets/coco/images/train2017`; a Windows directory link alone will not
transfer its target. The notebook explicitly records the canonical COCO image
roots in its audit configuration so the existing local link is accepted. Masks
must remain under the dataset root; other external image roots require explicit
configuration.

Keep snapshots private and retain the source terms. These sources do not all
share one redistribution license:

- [COCO-Stuff licensing](https://github.com/nightrome/cocostuff#licensing): images
  retain Flickr terms; COCO/Stuff annotations have their stated CC BY terms.
  The local COCO converter's software license is not an image license.
- [ADE20K terms](https://ade20k.csail.mit.edu/terms/): images are supplied for
  noncommercial research/education; retain the original terms and notices.
- [Sidewalk semantic](https://huggingface.co/datasets/segments/sidewalk-semantic):
  gated access and CC BY-NC 4.0. Preserve attribution and accepted access terms.
- [KAIST stairs source](https://universe.roboflow.com/kaist-9sscg/stairs-segmentation):
  local export declares CC BY 4.0; retain export/version attribution.
- [GDD project](https://mhaiyang.github.io/CVPR2020_GDNet/index): original dataset
  application terms are not captured locally. The code's BSD license does not
  establish image redistribution rights. Resolve that provenance before a public
  mixed-data release or commercial use.
- BDD's downloaded `LICENSE.txt` records research, education and not-for-profit
  use; retain it and follow the
  [official license reference](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst).

Publish code, mapping/split manifests and download instructions where image
redistribution is uncertain. Converted masks retain their source restrictions.

## Notebook execution order

Default Run All executes one tiny synthetic CPU optimizer step. It checks finite
joint loss and nonzero gradients in both heads; it writes no trained checkpoint.
All downloads, data preparation, baseline measurements, full training, test
evaluation and export are disabled by default.

On the GPU, enable `RUN_PREPARE` first. Inspect the audit and resolve any overlap
or missing files. A passing full content-hash audit is required to register the
immutable experiment plan. Then enable `RUN_BASELINES` and review its results.
Newly reserved final subsets stay out of selection. Historical GDD test was
examined by earlier experiments and is excluded from fresh final-test claims.
Image identity and byte hashes cannot prove route independence or find every
re-encoded/cropped duplicate.

Enable stages separately after reviewing the preceding stage:

Before a full stage starts, the notebook runs one small CUDA forward/backward
step with the selected mixed precision and deterministic policy. This catches
unsupported GPU kernels before committing to a long run; it is not accuracy
evaluation. Deterministic interpolation is used for semantic loss where native
CUDA bilinear backward would otherwise reject strict mode.

1. Frozen backbone: 5 epochs, learning rate 0.0002.
2. Partial fine tuning: 20 epochs, learning rate 0.0001.
3. Optional full unfreeze: 10 epochs, learning rate 0.00005.

These are initial experimental budgets, not a guarantee of accuracy. Every stage
has its own optimizer/schedule. Use one notebook kernel per experiment output
folder; do not launch the same stage concurrently. Same-stage resume restores optimizer, EMA, scaler,
loaders and random state at epoch boundaries. If no checkpoint qualifies as best,
only an explicit research-only override permits initializing the next stage from
last. It never authorizes deployment. Changed data/config/package versions need
a new experiment name. Use zero workers for the initial reproducible run.

Early stopping now tracks finite validation-score improvement independently of
checkpoint qualification. A score improvement resets patience even when path,
hazard or retention gates fail; only a checkpoint passing every gate can become
`best`. The checkpoint stores the stopping-policy version and progress state.
Older checkpoints remain usable for research weights initialization in a new
experiment, but cannot silently resume with different stopping semantics.

For recovery experiments, enable `diagnostic_validation=True` to measure object
retention and save per-source/per-class metrics at every validation call, including
calls that fail semantic gates. Keep the original checkpoints and immutable plans.
The J2 partial-unfreeze run stopped after eight epochs with mean validation IoU
0.4355, but still failed semantic and detection-retention gates. The approved
next phase is [domain specialists followed by one compact student](specialist_training.md).
It preserves the J2 checkpoint as a comparison reference and student initializer;
each new run owns its optimizer and schedule. No protection-continuation run was
launched. More epochs alone do not establish that the gates will pass.

Run validation on all selection images for the candidate. Lock its name and exact
validated checkpoint SHA-256 before enabling the final-test cell. Do not tune on
the final result. Both evaluated branches are reconstructed from one resume file,
so interrupted auxiliary exports cannot mix checkpoints.

The declared experimental gates require at least 95% of baseline box/mask mAP,
false walkable rate at most 5%, hazard miss rate at most 20%, path recall at least
60%, path IoU at least 30%, and floor recall at least 60%. Missing required support
fails qualification. These are research targets, not a safety certification.

## What makes a defensible result

A shared detection/segmentation network is established prior work, including
[YOLOP](https://arxiv.org/abs/2108.11250). A paper needs evidence of a useful
contribution: matched-data comparisons against the current separate stack,
object-retention results, per-class semantic accuracy/support, boundary quality,
false walkable/hazard errors, task/source-weight and freeze-stage ablations,
multiple seeds, failure examples, memory and latency on matched hardware.

Compare SegFormer and the joint model only on their common walkable/barrier/sky
taxonomy, while separately reporting all eight candidate classes. A three-class
mIoU must not be presented as an eight-class comparison. Forward-only timing is
not application FPS; depth, preprocessing and navigation still consume time.

Before replacing runtime models, require evidence of benefit, compatibility
checks and new calibration for the changed perception/preprocessing. The notebook
does not replace the current stack or automatically export a final model. GPU
kernel behavior and meaningful accuracy remain to be validated in the selected
GPU environment; CPU checks cannot establish either.

## Local verification on December 17, 2026

- Full regression suite: 1,177 passed, 3 skipped, no failures/errors. Results:
  `reports/validation/joint-complete-pytest.xml`.
- Focused research checks: 195 passed, 1 CUDA-only check skipped. Results:
  `reports/validation/joint-research-final-pytest.xml`.
- Default notebook Run All: all 11 code cells executed. One synthetic CPU
  optimizer step produced finite loss and nonzero gradients in both heads.
  Results: `reports/joint-training/notebook-default-run.json`.
- Real-data smoke: two COCO object-labeled images plus two BDD semantic images,
  64-pixel inputs, one CPU optimizer step; finite loss and both heads' gradients
  passed. Results: `reports/joint-training/real_data_smoke.json`.
- Full content-hash split audit: 58,480 unique image paths checked across both
  tasks; no remaining cross-role path or exact-byte overlap. Training contains
  53,894 semantic examples, selection 2,700, and final reporting 1,886. Historical
  GDD test is excluded. Results: `reports/joint-training/data_audit.json` and
  `reports/joint-training/holdout_partition.json`.
- Combined handoff record: `reports/joint-training/preparation_summary.json`.

No trained replacement checkpoint was saved by either smoke check. These results
verify software execution and data compatibility, not model accuracy or CUDA
performance. Full training is intentionally reserved for the selected GPU.
