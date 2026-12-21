# Kaggle specialist training

Use [visiona_kaggle_specialist_training.ipynb](../notebooks/visiona_kaggle_specialist_training.ipynb).
The architecture, datasets, teacher qualification and student accuracy gates are
the same as [the approved specialist protocol](specialist_training.md). Kaggle
uses a separate `MTD1K_seed17` experiment; preserved J2 weights initialize it.
Every action flag starts `False`. No Google Drive mount or login is required.

## Two private inputs

**Dataset bundle input**, with these files at one common root:

- `bundle_manifest.json` and `bundle_manifest.sha256` from
  `reports/colab-upload`.
- All 106 original `training-part-001.zip` through `training-part-106.zip`.
  Their total size is **7,080,907,725 bytes**. Do not recreate these archives.
  If an uploader automatically unpacks ZIPs, preserve the unchanged bytes under
  names such as `training-part-001.zip.bin`; the notebook accepts either naming
  form and still checks the original hashes and archive contents.

**Specialist assets input**, with these files at one common root:

- `specialist_source_manifest.json` plus its five matching `MTD1_*.py` files
  from `reports/colab-upload/specialist_payload`.
- `pretrained/yolo26s-seg.pt`, the already verified official teacher
  initialization: **23,467,933 bytes**, SHA-256
  `3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4`.
- `reference/J2_seed17_S2_partial/last_resume.pt`, copied unchanged from the
  preserved private training output. It is reference/student initialization,
  not a deployment-qualified model or a cross-platform optimizer resume.
- `specialist_assets_manifest.json`, containing the verified **source** receipt:

```json
{
  "schema_version": 1,
  "reference_checkpoint": {
    "relative_path": "reference/J2_seed17_S2_partial/last_resume.pt",
    "sha256": "76262047322431ef36f7f29653602bbc813fbe5e4b6148dedf2dd309a5df09e2",
    "size_bytes": 51973751
  }
}
```

These values were verified against the preserved Drive checkpoint before local
packaging. The notebook rejects mismatched or missing receipts.
Neither the checkpoint nor larger teacher weights are included in the original
106-part dataset bundle. The original nano weights are included there.

The prepared local upload folder is `reports/kaggle-upload/input-files`. It uses
106 unchanged `.zip.bin` aliases, the original bundle manifests and
`specialist-assets.zip`. Extract the small assets ZIP into the input root while
preserving the binary archive parts. This creates one combined private input;
both manifest discovery paths can point to that same input directory.

Inputs are discovered by their unique manifest filenames. To resolve multiple
attached versions, set `VISIONA_BUNDLE_INPUT` and `VISIONA_ASSET_INPUT` to their
exact `/kaggle/input/...` roots. Keep datasets, checkpoint inputs, notebook and
saved outputs private; original dataset license terms continue to apply.

## First run

1. Import the notebook and attach both inputs. Select an available **GPU** in
   Settings. Enable Internet for dependency installation. The pinned environment
   requires Python **3.11 or 3.12**; Python 3.13+ is rejected before installation.
2. Enable `RUN_PREPARE_WORKSPACE`, `RUN_RESTORE_ASSETS`, and
   `RUN_APPLY_SOURCE_OVERLAY`; run cells in order. Data extracts to
   `/kaggle/working/Visiona3D`, reference weights restore to
   `/kaggle/working/references`, and output goes to `/kaggle/working/runs`.
   The frozen overlay is verified and applied before project imports.
3. Enable `RUN_INSTALL` if dependencies are missing. If prompted after a NumPy
   change, restart the kernel while preserving runtime files. Rerun settings,
   input discovery, paths, asset checks, overlay and environment with installation
   disabled. Do not import stale in-memory modules after replacing their source.
4. Enable `RUN_PREPARE` for the content-hashed split audit and preregistration;
   then enable `RUN_GPU_PREFLIGHT`. Full training refuses CPU execution.
5. Set `SPECIALIST_DOMAIN='outdoor'` and enable `RUN_TRAIN_SPECIALISTS`.
   Run only one domain per bounded session. Save outputs, then similarly train
   `indoor` and `hazards`, restoring the earlier output each time.
6. After all three teachers complete and qualify, enable `RUN_TRAIN_STUDENT`.
   The student remains 30 sampled epochs with the unchanged validation gates.
   Validate it separately. Final testing remains locked until validation passes
   and the exact candidate name/SHA-256 is deliberately supplied.

Each teacher retains 20 sampled epochs, 500 steps/epoch, batch 4, image size 416,
workers 0 and deterministic seed 17. A nine-hour invocation budget checkpoints
at an epoch boundary; resume identical settings if it stops before completion.
Do not lower gates or substitute CPU training to accommodate GPU availability.

## Save output and resume

Checkpoints written after each completed epoch are local to the active Kaggle
session. **Save a notebook version including output files** before ending that
session. A runtime interruption can lose work not captured in a saved output;
this notebook does not claim continuous external checkpoint backup.

Attach the prior saved notebook output to the next session. Set
`VISIONA_RESUME_INPUT` to the attached output root containing `runs/`, enable
`RUN_RESTORE_RUNS`, and restore before the environment/registration cells. Existing
different files are never overwritten. Restore the same reviewed code and exact
package environment: saved runtime identities and ordinary experiment manifests
reject incompatible resumes. Keep the same input versions and experiment name.

Kaggle's **Save & Run All** starts a clean session and runs top to bottom.
Configure fresh-session extraction/restoration/overlay/install/audit/preflight
flags before using it. Keep final-test flags off. For an already finished
interactive run, choose the save option that includes its existing outputs
instead of accidentally launching a second training run.

The writable working directory includes the approximately **7.05 GB** extracted
workspace as well as checkpoints. Check available space before saving versions.
Official Kaggle documentation describes `/kaggle/working` as saved output, and
currently documents a 20 GB saved-output budget and bounded execution sessions;
inspect the current notebook's actual allocation rather than assuming a quota.
See [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) and
[efficient GPU use](https://www.kaggle.com/docs/efficient-gpu-usage).

No speed, accuracy or paper acceptance is guaranteed by completing training.
Teacher qualification is limited to measured source/class improvements. Student
validation, untouched final reporting and target-laptop benchmarks remain required.

## Current access requirement

The Kaggle account signed in successfully, but its notebook session currently
requires phone verification before GPU and internet access can be enabled. The
verification dialog is open for the owner to complete. The prepared inputs have
not been uploaded to Kaggle and training has not started.
