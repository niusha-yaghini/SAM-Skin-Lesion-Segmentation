# VisionLab

Research platform for automatic binary skin lesion segmentation using ISIC 2018 Task 1 and pretrained SAM 1 ViT-B. Not a clinical diagnostic tool.

## Setup and data

Python 3.12. No third-party dependencies are required yet. Keep the six original ZIP archives and manually extracted folders outside the repository (for example, `D:\Vision\Dataset`). Never commit datasets, weights, generated artifacts, secrets or virtual environments. The `.env.example` documents planned configurable paths; the current audit uses its explicit CLI argument.

From the repository root in PowerShell:

```powershell
python -m unittest discover -s tests -v
python scripts/audit_archives.py --archive-dir "D:\Vision\Dataset"
```

The read-only audit checks archive CRCs, SHA-256 fingerprints, counts, duplicate IDs and image/mask pairing. Local fingerprints are not publisher-verified checksums. Output: `artifacts/data/archive_audit.json` (ignored by Git).

## Status

- Repository initialized; six archives passed the audit on the development desktop: 2,594 training, 100 validation and 1,000 test image/mask pairs.
- Next: manual extraction, verify decoded images and binary masks, build manifest and EDA, check duplicates and potential split leakage where metadata permits.
- No model performance results yet.

## Architecture and research

Modular monolith: planned React + TypeScript frontend and FastAPI backend. Training runs independently of HTTP. Model adapters will return masks in original image coordinates with optional prompt capabilities. SQLite is proposed. Develop on CPU; verify CUDA before laptop training.

- EXP-000: prompted sanity check on development images, separate from automatic evaluation.
- EXP-001: image-only automatic baseline; tune selection on validation.
- EXP-002: train decoder with frozen encoders and no spatial prompts; start with 5-image smoke and 10-image overfit tests.
- EXP-003/004: conditional LoRA and learnable prompts. Full fine-tuning is outside initial scope.

Preserve official splits. Never use test masks for tuning, prompt generation or candidate selection. Report Dice, IoU, pixel precision/recall, latency, memory and training time with reproducible settings. Package versions and training settings remain open until tested.

## References

- https://challenge.isic-archive.com/data/
- https://github.com/facebookresearch/segment-anything
