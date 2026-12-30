# EXP-004 | Learned prompt tokens

**Conditional** · SAM 1 ViT-B

Can a shared learned prompt help the decoder identify lesions without a user click?

In this proposed variant, freeze both encoders. Supply a small set of trainable sparse tokens directly to the decoder alongside SAM's default dense no-mask embedding. The tokens are shared across images and stored with the checkpoint. They are independent of any reference box. Train the tokens and decoder using the segmentation loss.

![Learned prompt tokens](architecture-00.png)

![Learned prompt tokens, second view](architecture-01.png)

## Decision and comparison

Start from the EXP-002 design without LoRA to isolate the effect of learned tokens. Keep the image input, splits and evaluation fixed. Record token count, initialization and the change in quality and latency. Consider combining with LoRA only as a separate follow-up.

[Experiment index](../../README.md#experiment-roadmap) · [Data and evaluation protocol](../project-phases.md#phase-03-exploratory-data-analysis)
