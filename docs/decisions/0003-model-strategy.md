# ADR 0003: SAM adaptation strategy
Status: Accepted in project plan

Start with SAM 1 ViT-B pretrained weights. Develop on CPU; verify laptop CUDA before training. Run prompted sanity check separately from automatic baseline. Freeze image and prompt encoders for decoder-only adaptation; start with 5-image smoke and 10-image overfit tests. LoRA and learnable prompts are conditional. Full fine-tuning is excluded initially. Dependency versions, losses, thresholds and caching remain open.
