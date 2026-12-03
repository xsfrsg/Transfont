#!/bin/sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
. "$root/scripts/lib/load_paths.sh"
require_path "FLUX.2-klein-base-4B" "$PRETRAINED_MODEL_NAME_OR_PATH/model_index.json"
require_path "BSG training data" "$MASK_CFG_DATASET"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$output/bsg_train}"
export INSTANCE_DATA_DIR="$MASK_CFG_DATASET"
unset FLUX_VARIANT
exec sh "$root/scripts/lib/train_bsg_flux.sh" "$@"
