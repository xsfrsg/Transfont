# Sourced by the entry points after setting root to the repository directory.
paths_config=${TRANSFONT_CONFIG:-"$root/configs/paths.env"}
case "$paths_config" in
  /*) ;;
  *) paths_config="$root/$paths_config" ;;
esac
if [ ! -r "$paths_config" ]; then
  echo "Cannot read paths configuration: $paths_config" >&2
  exit 2
fi
. "$paths_config"

repository_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$root" "$1" ;;
  esac
}

if [ -n "${TRANSFONT_RUN_CONFIG:-}" ]; then
  run_config=$(repository_path "$TRANSFONT_RUN_CONFIG")
  if [ ! -r "$run_config" ]; then
    printf 'Cannot read run configuration: %s\n' "$run_config" >&2
    exit 2
  fi
  case $- in
    *a*) . "$run_config" ;;
    *) set -a; . "$run_config"; set +a ;;
  esac
fi

weights=$(repository_path "${WEIGHTS_DIR:-weights}")
data=$(repository_path "${TRAIN_DATA_DIR:-data/material_primitives}")
output=$(repository_path "${RUN_OUTPUT_DIR:-outputs}")
export BASE_MODEL_PATH="${BASE_MODEL_PATH:-$(repository_path "${FLUX2_MODEL_DIR:-$weights/FLUX.2-klein-base-4B}")}"
export PRETRAINED_MODEL_NAME_OR_PATH="${PRETRAINED_MODEL_NAME_OR_PATH:-$BASE_MODEL_PATH}"
export INSTANCE_DATA_DIR="${INSTANCE_DATA_DIR:-$data}"
export TRANSFONT_NO_ENGINE_DATA="$(repository_path "${NO_DATA_ENGINE_DIR:-data/no_augmentation}")"
export MASK_CFG_DATASET="${MASK_CFG_DATASET:-$(repository_path "${BSG_DATA_DIR:-data/bsg_pairs}")}"
export MASK_DIR="${MASK_DIR:-$(repository_path "${GLYPH_MASK_DIR:-data/masks}")}"
export TRANSFONT_LORA="$(repository_path "${TRANSFONT_LORA_DIR:-$weights/transfont/${MATERIAL_TYPE:-generic}}")"
export TRANSFONT_BSG_LORA="$(repository_path "${BSG_LORA_DIR:-$weights/bsg/${MATERIAL_TYPE:-generic}}")"
export TRANSFONT_REFERENCE="$(repository_path "${MATERIAL_REFERENCE_FILE:-data/references/${MATERIAL_TYPE:-generic}.png}")"
export TRANSFONT_BSG_REFERENCE="$(repository_path "${BSG_REFERENCE_FILE:-data/bsg_references/${MATERIAL_TYPE:-generic}.png}")"
export RESULT_ROOT="${RESULT_ROOT:-$(repository_path "${EVAL_RESULTS_DIR:-outputs/evaluation_inputs}")}"
export TRANSFONT_VALIDATION_ROOT="${TRANSFONT_VALIDATION_ROOT:-$(repository_path "${VALIDATION_DATA_DIR:-data/validation}")}"
export TRANSFONT_EVAL_REF_DIR="$(repository_path "${EVAL_REFERENCE_DIR:-data/references}")"
export TRANSFONT_EVAL_MASK_DIR="$(repository_path "${EVAL_MASK_DIR:-${GLYPH_MASK_DIR:-data/masks}}")"
export CLIP_WEIGHT_PATH="${CLIP_WEIGHT_PATH:-$(repository_path "${OPENCLIP_WEIGHT_FILE:-$weights/openclip/open_clip_model.safetensors}")}"

export LAYERDIFFUSE_REPO="${LAYERDIFFUSE_REPO:-$(repository_path "${LAYERDIFFUSE_CODE_DIR:-third_party/LayerDiffuse-Flux}")}"
export LAYERDIFFUSE_DATA_ROOT="${LAYERDIFFUSE_DATA_ROOT:-$(repository_path "${LAYERDIFFUSE_RUN_DIR:-$output/layerdiffuse}")}"
export LAYERDIFFUSE_MODEL_DIR="${LAYERDIFFUSE_MODEL_DIR:-$(repository_path "${FLUX1_MODEL_DIR:-$weights/FLUX.1-dev}")}"
export LAYERDIFFUSE_TRANSPARENT_VAE="${LAYERDIFFUSE_TRANSPARENT_VAE:-$(repository_path "${LAYERDIFFUSE_VAE_FILE:-$weights/layerdiffuse/TransparentVAE.pth}")}"
export LAYERDIFFUSE_TRANSPARENCY_LORA="${LAYERDIFFUSE_TRANSPARENCY_LORA:-$(repository_path "${LAYERDIFFUSE_LORA_FILE:-$weights/layerdiffuse/layerlora.safetensors}")}"

require_path() {
  if [ ! -e "$2" ]; then
    printf 'Missing %s: %s\nSet its location in %s.\n' "$1" "$2" "$paths_config" >&2
    exit 2
  fi
}

check_lora_checkpoint() {
  if [ -f "$1" ]; then
    lora_sidecars="$(dirname -- "$1")"
  else
    require_path "LoRA weights" "$1/$2"
    lora_sidecars="$1"
  fi
}
