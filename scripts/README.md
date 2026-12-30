# VisionLab scripts

[Project overview](../README.md) · [Phases and evaluation protocol](../docs/project-phases.md)

Run these scripts from the repository root. Phases 02 and 03 prepare the data. Phase 04 runs prompted inference. The current scripts do not train a model.

![Dependencies between archive checks, dataset validation, analysis and SAM inference](scripts-relation.png)

## Before you start

Use the project Python 3.12 environment. The commands below use PowerShell and the current dataset location. Change `$data` for another machine.

```powershell
$python = ".\.venv\Scripts\python.exe"
$data = "D:\Other\Vision\Dataset"
& $python -m pip install numpy opencv-python-headless matplotlib ipykernel
& $python -m unittest discover -s tests -v
```

All output paths below are relative to the project root. Later scripts expect the default locations unless you pass matching overrides. Keep generated files under `artifacts/` out of Git.

| Order | Script | When to run |
| --- | --- | --- |
| 1 | [audit_archives.py](audit_archives.py) | Before extraction or after replacing a ZIP |
| 2 | [validate_dataset.py](validate_dataset.py) | After extraction, moving the dataset or changing a pair |
| 3 | [analyze_dataset.py](analyze_dataset.py) | After generating a new manifest |
| 4 | [check_duplicates.py](check_duplicates.py) | After changing an image or the manifest |
| 5 | [setup_sam.py](setup_sam.py) | First CPU installation and inference |
| 6 | [sam_sanity.py](sam_sanity.py) | Sample preparation or repeat inference |

Steps 3 and 4 can run independently after step 2. Step 5 calls step 6 with `--infer` automatically.

## 1. Audit the six archives

```powershell
& $python scripts/audit_archives.py --archive-dir $data
```

[audit_archives.py](audit_archives.py) locates the image and mask ZIPs for train, validation and test. It checks ZIP integrity, pairs IDs, finds repeated IDs and records local SHA-256 fingerprints. Inspect `artifacts/data/archive_audit.json` for errors. Use `--output` to change the report path. Extract the six ZIPs manually after a successful check.

## 2. Validate extracted image and mask pairs

```powershell
& $python scripts/validate_dataset.py --dataset-dir $data
```

[validate_dataset.py](validate_dataset.py) decodes images and masks, checks matching dimensions and formats, and flags missing, corrupt, nonbinary or empty masks. It checks split counts and overlapping IDs. Inspect failed rows before proceeding.

- `artifacts/data/manifest.csv` contains one row per ID and split with relative paths, dimensions, lesion fraction, status and errors.
- `artifacts/data/validation_report.json` records the absolute dataset root, split counts and overall status. Require `PASS` before EXP-000.

Use `--output-dir` to change the destination. After moving the dataset, rerun this step and ensure the notebook's `DATASET` points to the new root.

## 3. Analyze development data

```powershell
& $python scripts/analyze_dataset.py
```

[analyze_dataset.py](analyze_dataset.py) reads the manifest and summarizes valid training and validation rows. It measures resolution, aspect ratio, lesion area and the proportion of foreground pixels. It writes `artifacts/eda/summary.json` and `artifacts/eda/distributions.png`. Use `--manifest` and `--output-dir` for custom locations.

## 4. Screen for duplicate images

```powershell
& $python scripts/check_duplicates.py --dataset-dir $data
```

[check_duplicates.py](check_duplicates.py) compares SHA-256 and perceptual hashes across all image splits without opening test masks. It writes `artifacts/eda/fingerprints.csv` and `artifacts/eda/duplicates.json`. The latter includes the manifest digest checked by EXP-000. Use `--manifest` and `--output-dir` for custom paths. Review candidates before drawing conclusions. A similar hash does not establish a shared patient.

## 5. Install SAM and run the first CPU experiment

```powershell
& $python scripts/setup_sam.py
```

[setup_sam.py](setup_sam.py) requires this project's virtual environment and network access. It installs the pinned CPU builds of PyTorch and torchvision and the SAM source revision. It downloads missing ViT-B weights to `artifacts/models/sam_vit_b_01ec64.pth`, checks the download and launches the inference command below. Running it changes packages in the virtual environment.

## 6. Prepare samples or repeat EXP-000

```powershell
# Prepare reference boxes and validation groups without running SAM
& $python scripts/sam_sanity.py

# Run inference with the installed model and local checkpoint
& $python scripts/sam_sanity.py --infer
```

[sam_sanity.py](sam_sanity.py) reads the default manifest, validation report and duplicate report. It checks their consistency, selects four training samples per coverage bin and derives XYXY boxes from the reference masks. Inference checks the checkpoint hash, predicts one mask per sample and scores it at original resolution.

| Mode | Files under `artifacts/exp-000/` |
| --- | --- |
| Both | `validation_groups.json` with 100 official, 94 selection and 6 flagged IDs |
| Preparation | `prepared.json` with 12 training IDs, dimensions, boxes and coverage |
| Inference | `results.json` with timing, Dice and IoU, plus one PNG per prediction |

Use [notebook](../VisionLab.ipynb) sections 10–12 to inspect the results. Repeated runs reuse the same filenames. Save any results you need to compare before rerunning inference. The reference-derived box makes these scores specific to the prompted sanity check.
