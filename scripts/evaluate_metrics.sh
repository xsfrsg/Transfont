#!/bin/sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
if [ "${1:-}" = "--help" ]; then
  exec python "$root/experiments/evaluation/evaluate.py" "$@"
fi
. "$root/scripts/lib/load_paths.sh"
# Explicit CLI values take precedence, including the feature-only diagnostics.
case " $* " in
  *" --clip_weight_path "*|*" --clip_weight_path="*|*" --consistency_backend feature "*|*" --consistency_backend=feature "*) ;;
  *) require_path "OpenCLIP weights" "$CLIP_WEIGHT_PATH" ;;
esac
exec python "$root/experiments/evaluation/evaluate.py" \
  --root "$RESULT_ROOT" --ref_dir "$TRANSFONT_EVAL_REF_DIR" --mask_dir "$TRANSFONT_EVAL_MASK_DIR" \
  --clip_weight_path "$CLIP_WEIGHT_PATH" --clip_device "${CLIP_DEVICE:-cuda}" "$@"
