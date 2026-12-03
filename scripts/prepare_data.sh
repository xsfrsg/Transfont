#!/bin/sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
: "${SRC_DIR:?Set SRC_DIR}"
: "${OUT_DIR:?Set OUT_DIR}"
exec sh "$root/scripts/lib/prepare_materials.sh" "$@"
