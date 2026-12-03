#!/bin/sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
. "$root/scripts/lib/load_paths.sh"

case "${1:-}" in
  transfont)
    require_path "FLUX.2-klein-base-4B" "$BASE_MODEL_PATH/model_index.json"
    python -c 'import torch, diffusers, transformers, accelerate, peft; print(f"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")'
    ;;
  layerdiffuse)
    require_path "FLUX.1-dev" "$LAYERDIFFUSE_MODEL_DIR/model_index.json"
    require_path "TransparentVAE" "$LAYERDIFFUSE_TRANSPARENT_VAE"
    require_path "LayerDiffuse LoRA" "$LAYERDIFFUSE_TRANSPARENCY_LORA"
    require_path "LayerDiffuse source" "$LAYERDIFFUSE_REPO/lib_layerdiffuse/vae.py"
    PYTHONPATH="$LAYERDIFFUSE_REPO${PYTHONPATH:+:$PYTHONPATH}" python -c 'import torch; from lib_layerdiffuse.vae import TransparentVAE; print(f"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")'
    ;;
  evaluation)
    require_path "OpenCLIP weights" "$CLIP_WEIGHT_PATH"
    python -c 'import open_clip; print("OpenCLIP import OK")'
    ;;
  paths)
    printf '%s\n' \
      "Configuration: $paths_config" "FLUX.2: $BASE_MODEL_PATH" \
      "TransFont LoRA: $TRANSFONT_LORA" "BSG LoRA: $TRANSFONT_BSG_LORA" \
      "OpenCLIP: $CLIP_WEIGHT_PATH" "FLUX.1: $LAYERDIFFUSE_MODEL_DIR" \
      "LayerDiffuse code: $LAYERDIFFUSE_REPO" "TransparentVAE: $LAYERDIFFUSE_TRANSPARENT_VAE" \
      "LayerDiffuse LoRA: $LAYERDIFFUSE_TRANSPARENCY_LORA" "LayerDiffuse run root: $LAYERDIFFUSE_DATA_ROOT" \
      "Training inputs: $INSTANCE_DATA_DIR" "BSG training inputs: $MASK_CFG_DATASET" \
      "Glyph masks: $MASK_DIR" "Material reference: $TRANSFONT_REFERENCE" \
      "BSG reference: $TRANSFONT_BSG_REFERENCE" "Evaluation inputs: $RESULT_ROOT" \
      "Evaluation references: $TRANSFONT_EVAL_REF_DIR" "Evaluation masks: $TRANSFONT_EVAL_MASK_DIR" "Output root: $output"
    ;;
  *)
    printf 'Usage: sh scripts/check_setup.sh {paths|transfont|layerdiffuse|evaluation}\n'
    [ "${1:-}" = "--help" ]
    ;;
esac
