#!/bin/sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
if [ "${FLUX_VARIANT:-transfont}" = bsg ]; then
  exec sh "$root/scripts/infer_bsg.sh" "$@"
fi
. "$root/scripts/lib/load_paths.sh"
flux_stage=infer
. "$root/scripts/lib/flux_variant.sh"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-$TRANSFONT_LORA}"
export REF_PATH="${REF_PATH:-$TRANSFONT_REFERENCE}"
require_path "FLUX.2-klein-base-4B" "$BASE_MODEL_PATH/model_index.json"
check_lora_checkpoint "$CHECKPOINT_DIR" "${LORA_WEIGHT_NAME:-pytorch_lora_weights.safetensors}"
require_path "material reference" "$REF_PATH"
require_path "glyph masks" "${MASK_PATH:-$MASK_DIR}"
if [ "$variant" = separate_rgb_alpha ]; then
  require_path "alpha output projection" "$lora_sidecars/alpha_proj_out.bin"
  require_path "alpha fusion head" "$lora_sidecars/alpha_fusion_head.bin"
fi
if [ "$variant" = transfont ]; then
  export OUTPUT_DIR="${OUTPUT_DIR:-$output/inference}"
else
  export OUTPUT_DIR="${OUTPUT_DIR:-$output/ablations/$variant/inference/${MATERIAL_TYPE:-generic}}"
fi
exec sh "$root/scripts/lib/infer_flux.sh" "$@"
