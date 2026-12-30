# VisionLab

Research platform for automatic binary skin lesion segmentation using ISIC 2018 Task 1 and pretrained SAM 1 ViT-B. Not a clinical diagnostic tool.

## Project phases

The first three phases prepare the data. Model experiments begin in Phase 04. Phase 07 contains two optional experiments.

| Project phase | Scope | Experiment | Status |
| --- | --- | --- | --- |
| [Phase 01](docs/project-phases.md#phase-01-project-setup) | Project setup | — | Complete |
| [Phase 02](docs/project-phases.md#phase-02-dataset-validation) | Dataset validation | — | Complete |
| [Phase 03](docs/project-phases.md#phase-03-exploratory-data-analysis) | Exploratory data analysis | — | Complete |
| [Phase 04](docs/project-phases.md#phase-04-sam-sanity-check) | SAM sanity check | [EXP-000](docs/EXP-000/README.md) | Complete |
| [Phase 05](docs/project-phases.md#phase-05-automatic-baseline) | Automatic baseline | [EXP-001](docs/EXP-001/README.md) | Next |
| [Phase 06](docs/project-phases.md#phase-06-decoder-training) | Decoder training | [EXP-002](docs/EXP-002/README.md) | Planned |
| [Phase 07](docs/project-phases.md#phase-07-advanced-fine-tuning) | Advanced fine-tuning | [EXP-003](docs/EXP-003/README.md) / [EXP-004](docs/EXP-004/README.md) | Conditional |

[Detailed phase guide](docs/project-phases.md) · [Script reference](scripts/README.md) · [Research notebook](VisionLab.ipynb)

## Setup and data

Python 3.12. Install NumPy and OpenCV for dataset validation. Keep the six original ZIP archives and manually extracted folders outside the repository (for example, `D:\Other\Vision\Dataset`). Never commit datasets, weights, generated artifacts, secrets or virtual environments. Dataset paths are supplied through CLI arguments.

From the repository root in PowerShell:

```powershell
python -m pip install numpy opencv-python-headless matplotlib ipykernel
python -m unittest discover -s tests -v
python scripts/audit_archives.py --archive-dir "D:\Other\Vision\Dataset"
python scripts/validate_dataset.py --dataset-dir "D:\Other\Vision\Dataset"
```

The read-only audit checks archive CRCs, SHA-256 fingerprints, counts, duplicate IDs and image/mask pairing. Local fingerprints are not publisher-verified checksums. Output: `artifacts/data/archive_audit.json` (ignored by Git).

Open `VisionLab.ipynb` from the repository root using the project kernel. The plans in `docs/` describe the initial scope; use this README for current status.

## Status

- Repository initialized; six archives passed the audit on the development desktop: 2,594 training, 100 validation and 1,000 test image/mask pairs.
- Manual extraction completed. Validation passed for all 3,694 pairs with no cross-split ID overlap. The validation script generates `artifacts/data/manifest.csv` and `validation_report.json`. Paths in the manifest are relative to the external dataset root. Empty masks are flagged for review; no samples are silently removed. See [development EDA and duplicate screening](docs/project-phases.md#phase-03-exploratory-data-analysis).
- EXP-000 completed on 12 prompted training images. Automatic evaluation is pending.

## Reproduce Phase 03

After validation, run from the repository root:

```powershell
python scripts/analyze_dataset.py
python scripts/check_duplicates.py --dataset-dir "D:\Other\Vision\Dataset"
```

Run all cells of `VisionLab.ipynb` to view the reports, reference overlays, boundaries, boxes and candidate pairs. Keep notebook outputs local and clear them before committing. Regenerate fingerprints after any image changes. Generated reports live in `artifacts/eda/`.

## Architecture and research

Modular monolith: planned React + TypeScript frontend and FastAPI backend. Training runs independently of HTTP. Model adapters will return masks in original image coordinates with optional prompt capabilities. SQLite is proposed. Develop on CPU; verify CUDA before laptop training.

## Experiment roadmap

Project phases track the engineering workflow. Experiment IDs identify model comparisons. Phase 03 covers dataset analysis. Phase 04 contains EXP-000.

| Experiment | Input | Trainable weights | Status |
| --- | --- | --- | --- |
| [EXP-000 · Oracle-box sanity check](docs/EXP-000/README.md) | Image + reference box | None | Completed |
| [EXP-001 · Automatic SAM baseline](docs/EXP-001/README.md) | Image | None | Next |
| [EXP-002 · Decoder-only training](docs/EXP-002/README.md) | Image | Mask decoder | Planned |
| [EXP-003 · LoRA in image attention](docs/EXP-003/README.md) | Image | LoRA adapters and decoder | Conditional |
| [EXP-004 · Learned prompt tokens](docs/EXP-004/README.md) | Image | Prompt tokens and decoder | Conditional |

Preserve official splits. Never use test masks for tuning, prompt generation or candidate selection. Report Dice, IoU, pixel precision/recall, latency, memory and training time with reproducible settings. Package versions and training settings remain open until tested on the target environment.

## Training strategies

Each model takes an image at inference. The difference is which parameters receive gradients during training. EXP-004 starts without LoRA so its comparison with EXP-002 isolates the effect of learned tokens.

| Property | EXP-002 | EXP-003 | EXP-004 |
| --- | :---: | :---: | :---: |
| Train mask decoder | Yes | Yes | Yes |
| Train LoRA adapters | No | Yes | No |
| Train prompt tokens | No | No | Yes |
| Manual point or box required | No | No | No |
| Reuse cached image embeddings with fixed preprocessing | Yes | No | Yes |

Caching requires identical encoder weights and input pixels. Changing augmentation invalidates a cached embedding. In EXP-003, adapter updates change the image features at every training step.

## References

- https://challenge.isic-archive.com/data/
- https://github.com/facebookresearch/segment-anything

## Phase 04 | EXP-000

Run `.\.venv\Scripts\python.exe scripts/sam_sanity.py` to generate validation groups and prepare 12 training examples from the local Phase 03 reports. Each coverage bin contributes four images spanning the aspect ratio range. Boxes are inclusive XYXY in original coordinates. Run sections 10–12 of the notebook for visual review.

For first CPU inference run `.\.venv\Scripts\python.exe scripts/setup_sam.py` from the repository root. This installs torch 2.8.0 and torchvision 0.23.0 CPU builds plus Meta SAM revision 6fdee8f in the project environment, downloads official ViT-B weights into artifacts/models, verifies the SHA-256 against the [published mirror fingerprint](https://huggingface.co/ybelkada/segment-anything/blob/main/checkpoints/sam_vit_b_01ec64.pth) and executes the experiment. Network access is required. The first local CPU run completed on these versions. Repeat offline using `.\.venv\Scripts\python.exe scripts/sam_sanity.py --infer`.

Predictions and results.json belong in artifacts/exp-000. Oracle-box Dice and IoU diagnose alignment only. Timing covers image encoding and prediction, including first-call overhead. Keep generated images and notebook outputs out of commits.
