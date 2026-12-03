# Sourced by both FLUX entry points after the paths have been loaded.
variant=${FLUX_VARIANT:-transfont}
variant_exports=$(cd "$root/transfont/core" && "${TRANSFONT_PYTHON:-python}" -c '
import sys
from variants import shell_exports

print(shell_exports(*sys.argv[1:]))
' "$variant" "$flux_stage" "${requested_train_data:-}")
# Python emits fixed variable names and shell-quoted values.
eval "$variant_exports"
export TRANSFONT_VARIANT_CONFIGURED=1

if [ "$variant" != transfont ]; then
  variant_checkpoint=$(repository_path "${FLUX_ABLATION_LORA_ROOT:-$weights/ablations}")
  export TRANSFONT_LORA="$variant_checkpoint/$variant/${MATERIAL_TYPE:-generic}"
fi
