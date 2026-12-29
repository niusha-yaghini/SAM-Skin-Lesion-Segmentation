# VisionLab

Research-oriented platform for automatic binary skin lesion segmentation using ISIC 2018 Task 1 and SAM 1 ViT-B. Not a clinical diagnostic tool.

## Status
Phase 01: repository scaffold. No models, datasets or dependencies have been validated yet.

## Development
Python 3.12; CPU-first development. React + TypeScript and FastAPI are planned. Package versions will be selected after compatibility tests.

Run the scaffold test from the repository root:

```powershell
python -m unittest discover -s tests -v
```

## Research roadmap
- EXP-000: prompted sanity check on development images, not an automatic benchmark.
- EXP-001: image-only automatic baseline, selection tuned on validation.
- EXP-002: decoder adaptation with frozen encoders and no spatial prompts.
- EXP-003/004: conditional LoRA and learnable prompts.

Preserve official splits; never use test masks for prompt generation or tuning. Keep datasets and weights outside Git. See `docs/decisions/`.

## References
- https://challenge.isic-archive.com/data/
- https://github.com/facebookresearch/segment-anything
