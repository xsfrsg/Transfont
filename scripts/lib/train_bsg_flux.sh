#!/bin/sh
set -eu

script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
project_root="$(CDPATH= cd -- "${script_dir}/../../transfont" && pwd -P)"

# CFG edit-control experiment for mask preprocessing:
#   no-edit prompt + clean target
#   edit prompt    + stylized target
#
# Expected uploaded dataset layout:
#   noedit/rgb/          clean target mask image
#   noedit/mask/         clean target mask for placement
#   noedit/smooth_mask/  clean input glyph mask
#   edit/rgb/            stylized target mask image
#   edit/mask/           stylized target mask for placement
#   edit/smooth_mask/    clean input glyph mask
#   ref/          global_ref.png style reference
# Optional:
#   captions.json or metadata.jsonl with per-sample prompts

DATASET_ROOT="${DATASET_ROOT:-${project_root}/../data}"
MASK_CFG_DATASET="${MASK_CFG_DATASET:-${DATASET_ROOT}/mask_preprocess/flame_cfg_edit}"

if [ ! -d "${MASK_CFG_DATASET}" ]; then
  echo "Uploaded CFG edit dataset not found: ${MASK_CFG_DATASET}" >&2
  echo "Set MASK_CFG_DATASET to your uploaded dataset path." >&2
  exit 1
fi

cfg_fallback_prompt="Mask editing CFG experiment. Reference image 1 is a target material mask style guide. Reference image 2 is a clean hard glyph mask. Follow the per-sample instruction to either preserve the clean mask or transform it into the target material stylized mask."
dataset_tag="$(basename "${MASK_CFG_DATASET}")"
dataset_tag_lc="$(printf "%s" "${dataset_tag}" | tr '[:upper:]' '[:lower:]')"
case "${dataset_tag_lc}" in
  *water*)
    cfg_noedit_prompt="Output a clean black-and-white glyph core mask. Preserve the exact clean core shape from reference image 2. Do not add water splashes, droplets, or deformation."
    cfg_edit_prompt="Output a detailed water-splash black-and-white mask. Start from the clean core mask in reference image 2 and expand it into the water material silhouette with small droplets, spray, holes, torn edges, and fine alpha details."
    cfg_validation_prompt="Output a detailed water-splash black-and-white mask. Start from the clean core mask in reference image 2 and expand it into the water material silhouette with small droplets, spray, holes, torn edges, and fine alpha details."
    ;;
  *smoke*)
    cfg_noedit_prompt="Output a clean black-and-white glyph core mask. Preserve the exact clean core shape from reference image 2. Do not add smoke, wisps, holes, or deformation."
    cfg_edit_prompt="Output a detailed smoke-silhouette black-and-white mask. Start from the clean core mask in reference image 2 and expand it into the smoke material silhouette with soft wisps, feathered torn edges, holes, translucent gaps, and fine alpha details."
    cfg_validation_prompt="Output a detailed smoke-silhouette black-and-white mask. Start from the clean core mask in reference image 2 and expand it into the smoke material silhouette with soft wisps, feathered torn edges, holes, translucent gaps, and fine alpha details."
    ;;
  *flame*|*fire*)
    cfg_noedit_prompt="Output a clean black-and-white glyph core mask. Preserve the exact clean core shape from reference image 2. Do not add flame tongues, glow, holes, wisps, deformation, or stylization."
    cfg_edit_prompt="Output a flame-stylized black-and-white glyph mask. Preserve readability while adding irregular flame tongues, torn edges, holes, and upward deformation."
    cfg_validation_prompt="Output a flame-stylized black-and-white glyph mask. Preserve readability while adding irregular flame tongues, torn edges, holes, and upward deformation."
    ;;
  *)
    cfg_noedit_prompt="Output a clean black-and-white glyph core mask. Preserve the exact clean core shape from reference image 2. Do not add material effects, holes, deformation, or stylization."
    cfg_edit_prompt="Output a detailed stylized black-and-white mask. Start from the clean core mask in reference image 2 and expand it into the target material silhouette with fine edge details, holes, torn edges, and natural deformation."
    cfg_validation_prompt="Output a detailed stylized black-and-white mask. Start from the clean core mask in reference image 2 and expand it into the target material silhouette with fine edge details, holes, torn edges, and natural deformation."
    ;;
esac
formatted_datetime="$(date +"%Y-%m-%d-%H-%M-%S")"
safe_dataset_tag="$(printf "%s" "${dataset_tag}" | sed 's/[^A-Za-z0-9_.-]/_/g')"

DATASET_NAME="${MASK_CFG_DATASET}" \
MATERIAL_TYPE="${MATERIAL_TYPE:-generic}" \
TRAIN_PROMPT="${TRAIN_PROMPT:-${cfg_fallback_prompt}}" \
VALIDATION_PROMPT="${VALIDATION_PROMPT:-${cfg_validation_prompt}}" \
VALIDATION_NOEDIT_PROMPT="${VALIDATION_NOEDIT_PROMPT:-}" \
VALIDATION_EDIT_PROMPT="${VALIDATION_EDIT_PROMPT:-${cfg_edit_prompt}}" \
VALIDATION_PROMPT_CFG_MIX="${VALIDATION_PROMPT_CFG_MIX:-1}" \
VALIDATION_PROMPT_PAIR="${VALIDATION_PROMPT_PAIR:-1}" \
VALIDATION_PROMPT_PAIR_CFG_SCALE="${VALIDATION_PROMPT_PAIR_CFG_SCALE:-3.5}" \
RUN_NAME="${RUN_NAME:-${formatted_datetime}_mask_cfg_edit_${safe_dataset_tag}}" \
JOINT_RGB_ALPHA_CANVAS=0 \
JOINT_SINGLE_MASK_REF=1 \
REF_QUAD_VIEW=0 \
FONT_MASK_ADAPTER=0 \
TRAIN_ALPHA_BRANCH=0 \
STROKE_ALPHA_EDGE_LOSS_WEIGHT=0 \
STROKE_RGB_HF_LOSS_WEIGHT=0 \
RGB_GAUSSIAN_PADDING=0 \
ALPHA_EDGE_BLUR=0 \
RGB_EDGE_BLUR=0 \
CONDITION_MASK_DILATE=1 \
CONDITION_MASK_CLOSE=1 \
CONDITION_MASK_FEATHER=0 \
COMPOSE_NUM_PATCHES_MIN="${COMPOSE_NUM_PATCHES_MIN:-2}" \
COMPOSE_NUM_PATCHES_MAX="${COMPOSE_NUM_PATCHES_MAX:-5}" \
COMPOSE_WITHIN_SAMPLE_GROUP=1 \
USE_SAMPLE_CAPTIONS=1 \
EMPTY_NOEDIT_SAMPLE_PROMPT="${EMPTY_NOEDIT_SAMPLE_PROMPT:-1}" \
VALIDATION_CFG_SCALES="${VALIDATION_CFG_SCALES:-0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,2,4}" \
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}" \
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}" \
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-1000}" \
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-200}" \
VALIDATION_EPOCHS="${VALIDATION_EPOCHS:-200}" \
VALIDATION_MAX_CASES="${VALIDATION_MAX_CASES:-4}" \
LEARNING_RATE="${LEARNING_RATE:-1e-4}" \
LORA_RANK="${LORA_RANK:-16}" \
LORA_ALPHA="${LORA_ALPHA:-32}" \
LORA_DROPOUT="${LORA_DROPOUT:-0.05}" \
exec sh "${script_dir}/train_flux.sh" "$@"

