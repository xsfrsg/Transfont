# FLUX ablations

Set `FLUX_VARIANT` and use the same `scripts/train.sh` and `scripts/infer.sh` entry points. All variants share training and inference entry points and the RGB VAE. Joint-canvas variants use native Diffusers Klein. The separate RGB/alpha variant selects the extended backend. The variant selects the target representation or changes one data or reference condition.

| Variant | Training and inference |
| --- | --- |
| `transfont` (default) | Joint RGB/alpha canvas and the full material reference guide. |
| `separate_rgb_alpha` | Uses the shared model's existing alpha denoising branch and a square RGB target. Inference loads the LoRA and both alpha head files. |
| `no_data_engine` | Keeps joint generation. Uses pre-existing unaugmented RGBA/mask pairs, one patch per sample, and no per-patch geometric transform. |
| `no_green_reference` | Keeps joint generation and replaces the green composite tile in the four-panel guide with a blank tile. Use the same setting for training and inference. |

Set `NO_DATA_ENGINE_DIR` in [the path configuration](../../configs/paths.env) to your unaugmented dataset. Use the same sample layout described in [Dataset Format](../../docs/DATASET.md). The variant uses these supplied images, so pre-augmented data would invalidate the ablation. Keep the reference and glyph test set fixed across variants.

```bash
FLUX_VARIANT=separate_rgb_alpha MATERIAL_TYPE=ice sh scripts/train.sh
FLUX_VARIANT=separate_rgb_alpha MATERIAL_TYPE=ice \
  CHECKPOINT_DIR=/absolute/path/to/dual_checkpoint sh scripts/infer.sh
FLUX_VARIANT=no_data_engine MATERIAL_TYPE=flame sh scripts/train.sh
```

By default the ablation inference scripts look under `weights/ablations/<variant>/<material>/`. Copy the selected trained checkpoint there, set `FLUX_ABLATION_LORA_ROOT` to another weights directory, or pass `CHECKPOINT_DIR` for an individual run. Training and inference outputs go under `outputs/ablations/<variant>/`.

The historical Ice checkpoint is compatible with the shared dual-branch variant when its original prompt, reference, masks and seed are used. Set `REF_QUAD_VIEW=0` for its original single-image material guide. Its saved reference-alpha adapter was disabled in the historical inference configuration. Keep both alpha-head files beside the LoRA. Inference maps the historical PEFT `default` alpha-head keys to the active adapter name. LayerDiffuse uses its own FLUX.1-based pipeline. See [the baseline instructions](../baselines/layerdiffuse_flux/README.md).
