#!/bin/sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
requested_train_data=${INSTANCE_DATA_DIR:-}
if [ "${FLUX_VARIANT:-transfont}" = bsg ]; then
  exec sh "$root/scripts/train_bsg.sh" "$@"
fi
. "$root/scripts/lib/load_paths.sh"
flux_stage=train
. "$root/scripts/lib/flux_variant.sh"
require_path "FLUX.2-klein-base-4B" "$PRETRAINED_MODEL_NAME_OR_PATH/model_index.json"
require_path "material primitives" "$INSTANCE_DATA_DIR"
if [ "$variant" = transfont ]; then
  export OUTPUT_ROOT="${OUTPUT_ROOT:-$output/train}"
else
  export OUTPUT_ROOT="${OUTPUT_ROOT:-$output/ablations/$variant/train}"
fi
exec sh "$root/scripts/lib/train_flux.sh" "$@"
