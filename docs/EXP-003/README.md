# EXP-003 | LoRA in image attention

**Conditional** · SAM 1 ViT-B

Would adapting the image representation improve on decoder-only training?

Insert low-rank adapters inside selected image-encoder attention projections. For a selected projection, the frozen path computes Wx and the adapter adds a scaled BAx. Train A, B and the mask decoder. Keep the original encoder weights and the prompt encoder frozen. No spatial prompts are required.

![LoRA in image attention](architecture-00.png)

![LoRA in image attention, second view](architecture-01.png)

## Decision and comparison

Run only if EXP-002 leaves meaningful errors and memory permits. Recompute image embeddings during training because adapter weights change. Record the chosen projections, rank, scaling, trainable parameter count and peak memory. Compare with EXP-002 on the same samples and preprocessing. The diagram shows one proposed configuration.

[Experiment index](../../README.md#experiment-roadmap) · [Data and evaluation protocol](../project-phases.md#phase-03-exploratory-data-analysis)
