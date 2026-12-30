# EXP-000 | Oracle-box sanity check

**Completed** · SAM 1 ViT-B

Can pretrained SAM recover a lesion boundary when given its location?

The script draws a tight XYXY box from each training reference mask. SAM sees the RGB image and four coordinates. The reference supplies the box and later scores the prediction. All weights stay fixed.

![Oracle-box sanity check](architecture.png)

## Observed run

On 12 training images, four per coverage bin, mean Dice was 0.8264 and mean IoU was 0.7149. CPU inference averaged 3.51 seconds per image. These numbers measure prompted alignment on selected examples. They cannot establish automatic performance or generalization.

## Reproduce

From the repository root, run `python scripts/sam_sanity.py --infer` after setup. Inspect notebook sections 10–12 and `artifacts/exp-000/results.json`. Check alignment at the original image size.

[Experiment index](../../README.md#experiment-roadmap) · [Data and evaluation protocol](../project-phases.md#phase-03-exploratory-data-analysis)
