#!/bin/sh
set -eu

script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
project_root="$(CDPATH= cd -- "${script_dir}/../../transfont" && pwd -P)"

# Compare CFG-style inference paths for mask preprocessing LoRA.
# Default mode is a composite sweep:
#   scales < 1: noedit/edit prompt-embedding mix
#   scales >= 1: empty/edit pipeline CFG
#
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${project_root}/../weights/FLUX.2-klein-base-4B}"
DATASET_ROOT="${DATASET_ROOT:-${project_root}/../data}"
DATASET_NAME_INPUT="${DATASET_NAME:-}"
DATASET_NAME="${DATASET_NAME_INPUT}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
LORA_WEIGHT_NAME="${LORA_WEIGHT_NAME:-pytorch_lora_weights.safetensors}"
LORA_SCALE="${LORA_SCALE:-1.0}"
EXTRA_LORA_DIR="${EXTRA_LORA_DIR:-}"
EXTRA_LORA_WEIGHT_NAME="${EXTRA_LORA_WEIGHT_NAME:-pytorch_lora_weights.safetensors}"
EXTRA_LORA_SCALE="${EXTRA_LORA_SCALE:-0.0}"

MASK_DIR="${MASK_DIR:-${project_root}/../data/masks}"
MASK_PATH="${MASK_PATH:-}"
MASK_KEYS="${MASK_KEYS:-}"
REF_PATH="${REF_PATH:-}"
MATERIAL_TYPE="${MATERIAL_TYPE:-auto}"

RESOLUTION="${RESOLUTION:-1024}"
STEPS="${STEPS:-28}"
REF_GUIDE_MODE="${REF_GUIDE_MODE:-full}"
CFG_SCALES="${CFG_SCALES:-0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,2,4,6,8,10}"
SEED="${SEED:--1}"
SEED_STRIDE="${SEED_STRIDE:-1009}"
LIMIT="${LIMIT:-4}"
DTYPE="${DTYPE:-bf16}"
DEVICE="${DEVICE:-auto}"
RUN_EMPTY_TO_EDIT="${RUN_EMPTY_TO_EDIT:-0}"
RUN_COMPOSITE_CFG="${RUN_COMPOSITE_CFG:-1}"
COMPOSITE_SWITCH_SCALE="${COMPOSITE_SWITCH_SCALE:-1}"

if [ -z "${CHECKPOINT_DIR}" ]; then
  echo "CHECKPOINT_DIR is required. Point it to a lora_step_xxx checkpoint directory." >&2
  exit 1
fi

case "${DATASET_NAME}" in
  "")
    dataset_dir=""
    ;;
  /*)
    dataset_dir="${DATASET_NAME}"
    ;;
  *)
    dataset_dir="${DATASET_ROOT}/${DATASET_NAME}"
    ;;
esac

dataset_tag="custom_dataset"
if [ -n "${dataset_dir}" ]; then
  dataset_tag="$(basename "${dataset_dir}")"
fi
material_key="${MATERIAL_TYPE}"
if [ "${material_key}" = "auto" ]; then
  dataset_tag_lc="$(printf "%s" "${dataset_tag}" | tr '[:upper:]' '[:lower:]')"
  checkpoint_lc="$(printf "%s" "${CHECKPOINT_DIR}" | tr '[:upper:]' '[:lower:]')"
  case "${dataset_tag_lc}_${checkpoint_lc}" in
    *water*) material_key="water" ;;
    *smoke*) material_key="smoke" ;;
    *flame*|*fire*) material_key="flame" ;;
    *) material_key="generic" ;;
  esac
fi

case "${material_key}" in
  water)
    default_noedit_prompt="Output a clean black-and-white glyph core mask. Preserve the exact clean core shape from reference image 2. Do not add water splashes, droplets, or deformation."
    default_edit_prompt="Output a detailed water-splash black-and-white mask. Start from the clean core mask in reference image 2 and expand it into the water material silhouette with small droplets, spray, holes, torn edges, and fine alpha details."
    ;;
  smoke)
    default_noedit_prompt="Output a clean black-and-white glyph core mask. Preserve the exact clean core shape from reference image 2. Do not add smoke, wisps, holes, or deformation."
    default_edit_prompt="Output a detailed smoke-silhouette black-and-white mask. Start from the clean core mask in reference image 2 and expand it into the smoke material silhouette with soft wisps, feathered torn edges, holes, translucent gaps, and fine alpha details."
    ;;
  flame|fire)
    default_noedit_prompt="Output a clean black-and-white glyph core mask. Preserve the exact clean core shape from reference image 2. Do not add flame tongues, glow, holes, wisps, deformation, or stylization."
    default_edit_prompt="Output a flame-stylized black-and-white glyph mask. Preserve readability while adding irregular flame tongues, torn edges, holes, and upward deformation."
    ;;
  generic)
    default_noedit_prompt="Output a clean black-and-white glyph core mask. Preserve the exact clean core shape from reference image 2. Do not add material effects, holes, deformation, or stylization."
    default_edit_prompt="Output a detailed stylized black-and-white mask. Start from the clean core mask in reference image 2 and expand it into the target material silhouette with fine edge details, holes, torn edges, and natural deformation."
    ;;
  *)
    echo "Unsupported MATERIAL_TYPE='${material_key}'. Use one of: auto, generic, water, smoke, flame." >&2
    exit 1
    ;;
esac

if [ -z "${DATASET_NAME_INPUT}" ] && [ -z "${REF_PATH}" ]; then
  case "${material_key}" in
    water)
      DATASET_NAME="${DATASET_ROOT}/mask_preprocess/water_000001_cfg_edit"
      ;;
    smoke)
      DATASET_NAME="${DATASET_ROOT}/mask_preprocess/smoke_000001_cfg_edit"
      ;;
    flame|fire)
      DATASET_NAME="${DATASET_ROOT}/mask_preprocess/flame_cfg_edit"
      ;;
    *)
      DATASET_NAME="${DATASET_ROOT}/mask_preprocess/flame_cfg_edit"
      ;;
  esac
fi

case "${DATASET_NAME}" in
  "")
    dataset_dir=""
    ;;
  /*)
    dataset_dir="${DATASET_NAME}"
    ;;
  *)
    dataset_dir="${DATASET_ROOT}/${DATASET_NAME}"
    ;;
esac

dataset_tag="custom_dataset"
if [ -n "${dataset_dir}" ]; then
  dataset_tag="$(basename "${dataset_dir}")"
fi

NOEDIT_PROMPT="${NOEDIT_PROMPT:-${default_noedit_prompt}}"
EDIT_PROMPT="${EDIT_PROMPT:-${default_edit_prompt}}"

checkpoint_name="$(basename "${CHECKPOINT_DIR}")"
formatted_datetime="$(date +"%Y-%m-%d-%H-%M-%S")"
safe_material_key="$(printf "%s" "${material_key}" | sed 's/[^A-Za-z0-9_.-]/_/g')"
OUTPUT_DIR="${OUTPUT_DIR:-${project_root}/../outputs/inference/${formatted_datetime}_${safe_material_key}_mask_cfg_compare_${dataset_tag}_${checkpoint_name}}"

if [ -n "${MASK_PATH}" ]; then
  set -- "$@" --mask_path "${MASK_PATH}"
else
  set -- "$@" --mask_dir "${MASK_DIR}"
fi
if [ -n "${MASK_KEYS}" ]; then
  set -- "$@" --mask_keys "${MASK_KEYS}"
fi
if [ -n "${LIMIT}" ]; then
  set -- "$@" --limit "${LIMIT}"
fi
if [ -n "${REF_PATH}" ]; then
  set -- "$@" --ref_path "${REF_PATH}"
fi
if [ -n "${DATASET_NAME}" ]; then
  set -- "$@" --dataset_name "${DATASET_NAME}" --dataset_root "${DATASET_ROOT}"
fi
if [ -n "${EXTRA_LORA_DIR}" ]; then
  set -- "$@" --extra_lora_dir "${EXTRA_LORA_DIR}" --extra_lora_weight_name "${EXTRA_LORA_WEIGHT_NAME}"     --extra_lora_adapter_name "extra_${safe_material_key}_mask_cfg_lora" --extra_lora_scale "${EXTRA_LORA_SCALE}"
fi

export PYTHONPATH="${project_root}/core:${project_root}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "Checkpoint: ${CHECKPOINT_DIR}"
echo "Dataset: ${DATASET_NAME}"
echo "Material: ${material_key}"
echo "Output: ${OUTPUT_DIR}"
echo "Scales: ${CFG_SCALES}"
echo "Run empty->edit CFG: ${RUN_EMPTY_TO_EDIT}"
echo "Run composite CFG: ${RUN_COMPOSITE_CFG}, switch scale: ${COMPOSITE_SWITCH_SCALE}"
echo "Ref guide mode: ${REF_GUIDE_MODE}"
echo "Noedit prompt: ${NOEDIT_PROMPT}"
echo "Edit prompt: ${EDIT_PROMPT}"

"${TRANSFONT_PYTHON:-python}" "${project_root}/bsg/inference.py" \
  --pretrained_model_name_or_path "${BASE_MODEL_PATH}" \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --lora_weight_name "${LORA_WEIGHT_NAME}" \
  --lora_adapter_name "${safe_material_key}_mask_cfg_lora" \
  --lora_scale "${LORA_SCALE}" \
  --output_dir "${OUTPUT_DIR}" \
  --resolution "${RESOLUTION}" \
  --num_inference_steps "${STEPS}" \
  --scales "${CFG_SCALES}" \
  --seed "${SEED}" \
  --seed_stride "${SEED_STRIDE}" \
  --dtype "${DTYPE}" \
  --device "${DEVICE}" \
  --noedit_prompt "${NOEDIT_PROMPT}" \
  --edit_prompt "${EDIT_PROMPT}" \
  --joint_rgb_alpha_canvas 0 \
  --joint_single_mask_ref 1 \
  --ref_quad_view 0 \
  --ref_guide_mode "${REF_GUIDE_MODE}" \
  --use_font_mask_adapter 0 \
  --run_empty_to_edit "${RUN_EMPTY_TO_EDIT}" \
  --run_composite_cfg "${RUN_COMPOSITE_CFG}" \
  --composite_switch_scale "${COMPOSITE_SWITCH_SCALE}" \
  "$@"
