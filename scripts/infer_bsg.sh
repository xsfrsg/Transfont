#!/bin/sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
. "$root/scripts/lib/load_paths.sh"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-$TRANSFONT_BSG_LORA}"
export REF_PATH="${REF_PATH:-$TRANSFONT_BSG_REFERENCE}"
require_path "FLUX.2-klein-base-4B" "$BASE_MODEL_PATH/model_index.json"
check_lora_checkpoint "$CHECKPOINT_DIR" "${LORA_WEIGHT_NAME:-pytorch_lora_weights.safetensors}"
require_path "BSG reference" "$REF_PATH"
require_path "glyph masks" "${MASK_PATH:-$MASK_DIR}"
export OUTPUT_DIR="${OUTPUT_DIR:-$output/bsg_inference}"
unset FLUX_VARIANT
exec sh "$root/scripts/lib/infer_bsg_flux.sh" "$@"
