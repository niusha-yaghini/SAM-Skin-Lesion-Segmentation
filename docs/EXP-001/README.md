# EXP-001 | Automatic SAM baseline

**Next** · SAM 1 ViT-B

How well does pretrained SAM work when the user supplies only an image?

SAM's automatic mask generator samples a grid of points internally and produces candidate masks. Select one lesion mask using the image and model outputs alone. Specify a fallback for zero candidates and record its frequency. No weights change.

![Automatic SAM baseline](architecture.png)

## Evaluation plan

Choose selection rules on the 94-image validation subset. Never use per-image reference overlap to pick a candidate. Freeze the rules and report both validation cohorts, including empty predictions. Save candidate counts, selected masks, latency and failure examples. This is the automatic comparison for EXP-002.

[Experiment index](../../README.md#experiment-roadmap) · [Data and evaluation protocol](../project-phases.md#phase-03-exploratory-data-analysis)
