#!/bin/sh
set -eu

script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
project_root="$(CDPATH= cd -- "${script_dir}/../../transfont" && pwd -P)"

# Build single-reference material primitives.
# Example:
#   SRC_DIR=/path/to/rgba_refs OUT_DIR=/path/to/dataset/flame_000001 COUNT=128 sh scripts/prepare_data.sh

SRC_DIR="${SRC_DIR:?SRC_DIR is required}"
OUT_DIR="${OUT_DIR:?OUT_DIR is required}"
SIZE="${SIZE:-1024}"
SEED="${SEED:-42}"
ALPHA_MODE="${ALPHA_MODE:-existing}"

case "${DATA_ENGINE:-swirl}" in
  swirl)
    exec "${TRANSFONT_PYTHON:-python}" "${project_root}/data_engine/build_dataset.py" swirl \
      --src-dir "$SRC_DIR" --out "$OUT_DIR" --count-per-source "${COUNT:-128}" \
      --fixed-output-size "$SIZE" --alpha-mode "$ALPHA_MODE" --seed "$SEED" "$@"
    ;;
  tape)
    exec "${TRANSFONT_PYTHON:-python}" "${project_root}/data_engine/build_dataset.py" tape \
      --src "$SRC_DIR" --out "$OUT_DIR" --count "${COUNT:-512}" \
      --size "$SIZE" --seed "$SEED" --flow-amp 0 "$@"
    ;;
  *)
    printf 'Unknown DATA_ENGINE: %s. Choose swirl or tape.\n' "$DATA_ENGINE" >&2
    exit 2
    ;;
esac
