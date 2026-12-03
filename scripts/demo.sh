#!/bin/sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
if [ "${1:-}" = "--help" ]; then
  printf '%s\n' 'Usage: sh scripts/demo.sh' 'Set BASE_MODEL_PATH or CHECKPOINT_DIR to override the local model and Flame LoRA paths.'
  exit 0
fi
. "$root/configs/inference/flame.env"
example="$root/examples"
export FLUX_VARIANT=transfont MATERIAL_TYPE="$DEMO_MATERIAL"
. "$root/scripts/lib/load_paths.sh"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-$TRANSFONT_LORA}"
export REF_PATH="$example/references/flame.png" MASK_PATH="$example/masks/000001.png"
export OUTPUT_DIR="${OUTPUT_DIR:-$output/demo_flame}"
export LIMIT=1 REF_GUIDE_MODE=full REF_QUAD_VIEW=1
export PROMPT="$(cat "$example/prompts/flame.txt")"
export RESOLUTION="${RESOLUTION:-$DEMO_RESOLUTION}" STEPS="${STEPS:-$DEMO_STEPS}"
export GUIDANCE_SCALE="${GUIDANCE_SCALE:-$DEMO_GUIDANCE}" SEED="${SEED:-$DEMO_SEED}"
exec sh "$root/scripts/infer.sh" "$@"
