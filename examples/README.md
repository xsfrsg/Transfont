# Flame inference example

The example contains the material reference, a glyph mask, the tested prompt and one raw RGBA result at 1024 × 1024. The saved result uses the native Diffusers path with the historical Flame LoRA, 20 steps, guidance 3.5 and seed 42.

Run `sh scripts/demo.sh` from the repository root with FLUX.2-klein-base-4B and the matching Flame LoRA available locally. The default LoRA location is `weights/transfont/flame/pytorch_lora_weights.safetensors`. Use `CHECKPOINT_DIR` to supply an existing file or directory.

One 1024 x 1024, 20-step run on an NVIDIA RTX PRO 6000 Blackwell Server Edition with BF16 took 53.26 seconds including model loading and PNG writes.

The assets are from the project's Flame validation run. Confirm redistribution rights for the reference material and glyph assets before publishing this bundle.

## Standalone Python example

[minimal_transfont.py](minimal_transfont.py) shows joint RGB/alpha inference without importing the TransFont package. Supply the base model and a joint-canvas LoRA. The default reference, mask, prompt and settings reproduce the bundled Flame example.

```bash
python examples/minimal_transfont.py \
  --model /absolute/path/to/FLUX.2-klein-base-4B \
  --lora /absolute/path/to/flame/pytorch_lora_weights.safetensors \
  --output outputs/minimal_flame.png
```
