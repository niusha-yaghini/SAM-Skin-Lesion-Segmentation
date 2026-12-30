# EXP-002 | Decoder-only training

**Planned** · SAM 1 ViT-B

Can the mask decoder specialize to lesions without point or box prompts?

Freeze both encoders. Feed the image embedding, empty sparse prompts and default dense prompt embedding into a trainable mask decoder. Supervise logits with training masks. Compare BCE and Dice loss combinations. The image is the only user input at inference.

![Decoder-only training](architecture.png)

## Training checks

Start with five images to check gradients, then try to overfit ten. Increase training to 100, 500 and up to 2,594 samples as resources permit. Cache image embeddings only for fixed preprocessing and a frozen image encoder. Compare against EXP-001 under the same evaluation protocol.

[Experiment index](../../README.md#experiment-roadmap) · [Data and evaluation protocol](../project-phases.md#phase-03-exploratory-data-analysis)
