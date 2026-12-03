#!/bin/sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
case "${1:-}:${2:-}" in
  train:--help|train:-h|infer:--help|infer:-h)
    exec python "$root/experiments/baselines/layerdiffuse_flux/run.py" "$@"
    ;;
esac

. "$root/scripts/lib/load_paths.sh"

case "${1:-}" in
  encode)
    shift
    require_path "LayerDiffuse source" "$LAYERDIFFUSE_REPO/lib_layerdiffuse/vae.py"
    require_path "FLUX.1-dev VAE" "$LAYERDIFFUSE_MODEL_DIR/vae"
    require_path "TransparentVAE" "$LAYERDIFFUSE_TRANSPARENT_VAE"
    exec python "$root/experiments/baselines/layerdiffuse_flux/encode.py" "$@"
    ;;
  train|infer)
    require_path "LayerDiffuse source" "$LAYERDIFFUSE_REPO/lib_layerdiffuse/vae.py"
    require_path "FLUX.1-dev" "$LAYERDIFFUSE_MODEL_DIR/model_index.json"
    require_path "TransparentVAE" "$LAYERDIFFUSE_TRANSPARENT_VAE"
    require_path "LayerDiffuse transparency LoRA" "$LAYERDIFFUSE_TRANSPARENCY_LORA"
    mode=$1
    shift
    exec python "$root/experiments/baselines/layerdiffuse_flux/run.py" "$mode" --val_masks "$MASK_DIR" "$@"
    ;;
  *)
    printf 'Usage: sh scripts/layerdiffuse.sh {encode|train|infer} [options]\n'
    [ "${1:-}" = "--help" ]
    ;;
esac
