# Running the paper method

Run commands from the repository root in the intended Python environment. Use absolute paths for model, data and output locations. The original server environment used PyTorch 2.11.0+cu128, Diffusers 0.39.0, Transformers 5.14.1, PEFT 0.20.0 and Accelerate 1.14.0. Pin your exact local environment when archiving an experiment.

```bash
SRC_DIR=/absolute/path/to/rgba_refs OUT_DIR=/absolute/path/to/primitives \
COUNT=128 SIZE=1024 sh scripts/prepare_data.sh

PRETRAINED_MODEL_NAME_OR_PATH=/absolute/path/to/FLUX.2-klein-base-4B \
INSTANCE_DATA_DIR=/absolute/path/to/primitives OUTPUT_ROOT=/absolute/path/to/runs \
MATERIAL_TYPE=glass sh scripts/train.sh
```

See [the root README](../README.md) for RGBA inference. The data loader composes multiple primitives into pseudo-glyphs. The launcher exposes `COMPOSE_NUM_PATCHES_MIN` and `COMPOSE_NUM_PATCHES_MAX`; set them from the run configuration you intend to reproduce.

TransFont, no Data Engine, no green reference and BSG use native Diffusers Klein with PEFT. The separate RGB/alpha ablation uses the extensions in `transfont/core/extensions/`. Choose a mode using `FLUX_VARIANT`. See [the ablation instructions](../experiments/ablations/README.md).

## Boundary stylization

Choose BSG using `FLUX_VARIANT=bsg` with the shared training and inference launchers. The dedicated BSG scripts remain available for existing commands. Prepare paired masks using the scripts in `transfont/bsg/`.

```bash
BASE_MODEL_PATH=/absolute/path/to/FLUX.2-klein-base-4B \
MASK_CFG_DATASET=/absolute/path/to/bsg_pairs \
OUTPUT_ROOT=/absolute/path/to/bsg_runs MATERIAL_TYPE=flame FLUX_VARIANT=bsg sh scripts/train.sh

BASE_MODEL_PATH=/absolute/path/to/FLUX.2-klein-base-4B \
CHECKPOINT_DIR=/absolute/path/to/bsg_lora MASK_DIR=/absolute/path/to/masks \
REF_PATH=/absolute/path/to/stylized_mask_reference.png \
OUTPUT_DIR=/absolute/path/to/stylized_masks MATERIAL_TYPE=flame \
FLUX_VARIANT=bsg sh scripts/infer.sh
```

Launch Gradio with `python scripts/demo.py` in the installed environment. Presets use `data/references/<material>.png` and `weights/transfont/<material>/`, plus `data/bsg_references/<material>.png` and `weights/bsg/<material>/`. Flame uses the bundled example reference.

Select a mask from `noedit_to_edit_mix/` or `empty_to_edit_cfg/`. Pass it as `MASK_PATH` to `scripts/infer.sh` with `FLUX_VARIANT=transfont` and the appearance LoRA. Use this pipeline for materials with adjustable boundary stylization. [Flame mask sweep](../assets/bsg.jpg). For Fig. 3 use the original masks and bypass this stage.

## Run configurations

`TRANSFONT_RUN_CONFIG` loads a shell profile before paths and launcher arguments are resolved. For a one-update training check, set `TRANSFONT_RUN_CONFIG=configs/training/smoke.env` and use `sh scripts/train.sh --skip_final_inference` with a valid dataset. The Flame inference profile is used by `sh scripts/demo.sh`.

`scripts/prepare_data.sh` uses the swirl generator by default. Set `DATA_ENGINE=tape` to build random overlapping tape compositions with geometric warping disabled.
