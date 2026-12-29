# VisionLab

Research platform for automatic binary skin lesion segmentation using ISIC 2018 Task 1 and pretrained SAM 1 ViT-B. Not a clinical diagnostic tool.

## Setup and data

Python 3.12. Install NumPy and OpenCV for dataset validation. Keep the six original ZIP archives and manually extracted folders outside the repository (for example, `D:\Vision\Dataset`). Never commit datasets, weights, generated artifacts, secrets or virtual environments. Dataset paths are supplied through CLI arguments.

From the repository root in PowerShell:

```powershell
python -m pip install numpy opencv-python-headless matplotlib ipykernel
python -m unittest discover -s tests -v
python scripts/audit_archives.py --archive-dir "D:\Vision\Dataset"
python scripts/validate_dataset.py --dataset-dir "D:\Vision\Dataset"
```

The read-only audit checks archive CRCs, SHA-256 fingerprints, counts, duplicate IDs and image/mask pairing. Local fingerprints are not publisher-verified checksums. Output: `artifacts/data/archive_audit.json` (ignored by Git).

Open `VisionLab.ipynb` from the repository root using the project kernel. The plans in `docs/` describe the initial scope; use this README for current status.

## Status

- Repository initialized; six archives passed the audit on the development desktop: 2,594 training, 100 validation and 1,000 test image/mask pairs.
- Manual extraction completed. Validation passed for all 3,694 pairs with no cross-split ID overlap. The validation script generates `artifacts/data/manifest.csv` and `validation_report.json`. Paths in the manifest are relative to the external dataset root. Empty masks are flagged for review; no samples are silently removed. See [development EDA and duplicate screening](docs/eda.md).
- No model performance results yet.

## Reproduce Phase 03

After validation, run from the repository root:

```powershell
python scripts/analyze_dataset.py
python scripts/check_duplicates.py --dataset-dir "D:\Vision\Dataset"
```

Run all cells of `VisionLab.ipynb` to view the reports, reference overlays, boundaries, boxes and candidate pairs. Keep notebook outputs local and clear them before committing. Regenerate fingerprints after any image changes. Generated reports live in `artifacts/eda/`.

## Architecture and research

Modular monolith: planned React + TypeScript frontend and FastAPI backend. Training runs independently of HTTP. Model adapters will return masks in original image coordinates with optional prompt capabilities. SQLite is proposed. Develop on CPU; verify CUDA before laptop training.

- EXP-000: prompted sanity check on development images, separate from automatic evaluation.
- EXP-001: image-only automatic baseline; tune selection on validation.
- EXP-002: train decoder with frozen encoders and no spatial prompts; start with 5-image smoke and 10-image overfit tests.
- EXP-003/004: conditional LoRA and learnable prompts. Full fine-tuning is outside initial scope.

Preserve official splits. Never use test masks for tuning, prompt generation or candidate selection. Report Dice, IoU, pixel precision/recall, latency, memory and training time with reproducible settings. Package versions and training settings remain open until tested on the target environment.

## References

- https://challenge.isic-archive.com/data/
- https://github.com/facebookresearch/segment-anything
