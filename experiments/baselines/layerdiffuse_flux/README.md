# LayerDiffuse-Flux glyph adaptation

Use Xiaohongshu's [FireRedTeam/LayerDiffuse-Flux checkout](https://github.com/FireRedTeam/LayerDiffuse-Flux) and the corresponding FLUX.1-dev, TransparentVAE and transparency LoRA weights. In a separate environment, install PyTorch first and then `requirements/layerdiffuse.txt`. Upstream code and weights have their own terms.

From the TransFont repository root:

```bash
git clone https://github.com/FireRedTeam/LayerDiffuse-Flux.git third_party/LayerDiffuse-Flux
```

For an existing checkout, set `LAYERDIFFUSE_CODE_DIR` in `configs/paths.env`. The upstream README directs users to the [RedAIGC weight repository](https://huggingface.co/RedAIGC/Flux-version-LayerDiffuse/tree/main) for `TransparentVAE.pth` and `layerlora.safetensors`.

The glyph adapter keeps the mask latent fixed across denoising. It concatenates packed mask and target latents along the channel dimension, so their spatial coordinates are shared. The widened input projection and task LoRA are trained per material.

```bash
sh scripts/layerdiffuse.sh train --material glass \
  --latents /absolute/path/to/latents_768.npz --out /absolute/path/to/run \
  --steps 4000 --val_masks /absolute/path/to/masks

sh scripts/layerdiffuse.sh infer --material glass \
  --out /absolute/path/to/renders \
  --init_from /absolute/path/to/run/step_4000 --start_step 4000 \
  --all_masks --val_masks /absolute/path/to/masks
```

See [the weight catalogue](../../../docs/MODELS.md) for the default model directories and [the configuration](../../../configs/paths.env) for custom locations. To encode aligned 768×768 PNGs, run `sh scripts/layerdiffuse.sh encode --data /absolute/path/to/dataset` with matching filenames under `rgba/` and `mask/`. The encoder writes `latents_768.npz`. Use a separate inference output directory for each run. You may pass either the checkpoint directory or its `trainable.pt` file. The glyph LoRA rank is inferred from the checkpoint. Text encoders are moved back to CPU after the fixed material prompt has been embedded.

## Code layout

`run.py` defines the CLI, material prompts and defaults. `glyph.py` shares model loading, training and rendering across all materials. `encode.py` creates the training cache and `checkpoint.py` handles old task weights. Run `infer` with the mask directory and checkpoint. Existing commands may still pass `--infer_only` and `--latents`.
