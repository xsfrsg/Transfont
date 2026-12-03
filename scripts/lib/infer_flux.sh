#!/bin/sh
set -eu

script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
project_root="$(CDPATH= cd -- "${script_dir}/../../transfont" && pwd -P)"

# Current RGBA joint-canvas inference entry.
#
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${project_root}/../weights/FLUX.2-klein-base-4B}"
DATASET_ROOT="${DATASET_ROOT:-${project_root}/../data}"
DATASET_NAME="${DATASET_NAME:-}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
LORA_WEIGHT_NAME="${LORA_WEIGHT_NAME:-pytorch_lora_weights.safetensors}"
EXTRA_LORA_DIR="${EXTRA_LORA_DIR:-}"
EXTRA_LORA_WEIGHT_NAME="${EXTRA_LORA_WEIGHT_NAME:-pytorch_lora_weights.safetensors}"
EXTRA_LORA_SCALE="${EXTRA_LORA_SCALE:-0.0}"

MASK_DIR="${MASK_DIR:-${project_root}/../data/masks}"
MASK_PATH="${MASK_PATH:-}"
MASK_KEYS="${MASK_KEYS:-}"
REF_DIR="${REF_DIR:-}"
REF_KEY="${REF_KEY:-}"
material_type="${MATERIAL_TYPE:-generic}"
REF_GUIDE_MODE="${REF_GUIDE_MODE:-full}"
case "${REF_GUIDE_MODE}" in
  full|no_green)
    ;;
  *)
    echo "Unsupported REF_GUIDE_MODE='${REF_GUIDE_MODE}'. Use one of: full, no_green." >&2
    exit 1
    ;;
esac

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

if [ -z "${REF_PATH:-}" ]; then
  if [ -n "${REF_DIR}" ]; then
    ref_search_key="${REF_KEY:-}"
    if [ -z "${ref_search_key}" ] && [ "${material_type:-generic}" != "generic" ]; then
      ref_search_key="${material_type}"
    fi
    if [ -n "${ref_search_key}" ]; then
      REF_PATH="$(find "${REF_DIR}" -maxdepth 1 -type f \( -iname "*.png" -o -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.webp" \) | grep -i "${ref_search_key}" | sort | head -n 1 || true)"
    fi
    if [ -z "${REF_PATH}" ]; then
      REF_PATH="$(find "${REF_DIR}" -maxdepth 1 -type f \( -iname "*.png" -o -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.webp" \) | sort | head -n 1 || true)"
    fi
    if [ -z "${REF_PATH}" ]; then
      echo "No reference image found in REF_DIR='${REF_DIR}'." >&2
      exit 1
    fi
  elif [ -n "${dataset_dir}" ] && [ -f "${dataset_dir}/ref/global_ref_rgba.png" ]; then
    REF_PATH="${dataset_dir}/ref/global_ref_rgba.png"
  elif [ -n "${dataset_dir}" ] && [ -f "${dataset_dir}/ref/global_ref.png" ]; then
    REF_PATH="${dataset_dir}/ref/global_ref.png"
  else
    REF_PATH="${project_root}/../data/references/${material_type}.png"
  fi
fi

if [ "${REF_GUIDE_MODE}" = "no_green" ]; then
  ref_guide_desc="a 2 by 2 material guide containing black-background premultiplied RGB, a blank ablation quadrant, straight RGB, and alpha opacity"
else
  ref_guide_desc="a 2 by 2 material guide containing black-background premultiplied RGB, green-background premultiplied RGB, straight RGB, and alpha opacity"
fi
common_prompt_prefix="Input reference image 1 is ${ref_guide_desc}. Input reference image 2 is the glyph mask that defines the readable core stroke skeleton of the Chinese character; it is a structural guide, not a hard clipping matte."
common_prompt_suffix="Output a 2048 by 1024 side-by-side two panel transparent Chinese typography image: the left 1024 by 1024 panel is the RGB glyph on black background, using the visual material appearance from reference image 1 and the readable core shape from reference image 2; the right 1024 by 1024 panel is the matching grayscale alpha opacity map of the same glyph structure. Both output panels must stay spatially aligned, preserve a readable glyph structure, and allow soft material falloff, feathering, and natural wisps to extend slightly beyond the core mask when implied by the material reference."
common_prompt_suffix="${FLUX_OUTPUT_PROMPT:-$common_prompt_suffix}"

case "${material_type}" in
  generic)
    material_prompt="The material category is transparent stylized material; detailed texture, color, and opacity should come from reference image 1."
    ;;
  water)
    material_prompt="The material category is transparent flowing water; detailed texture, color, highlights, and opacity should come from reference image 1."
    ;;
  smoke)
    material_prompt="The material category is semi-transparent smoke; detailed texture, color, density, and opacity should come from reference image 1."
    ;;
  flame)
    material_prompt="The material category is semi-transparent flame; flame tongues, glow, and transparent edges may drift outside the glyph core, while the main readable stroke mass remains anchored to reference image 2."
    ;;
  blue_flame)
    material_prompt="The material category is semi-transparent blue flame; detailed cyan-blue flame tongues, cold glow, luminous cores, smoky transparent edges, and opacity should come from reference image 1. The flame may drift slightly outside the glyph core, while the main readable stroke mass remains anchored to reference image 2."
    ;;
  green_flame)
    material_prompt="The material category is semi-transparent green flame; detailed emerald-green flame tongues, eerie glow, luminous cores, smoky transparent edges, and opacity should come from reference image 1. The flame may drift slightly outside the glyph core, while the main readable stroke mass remains anchored to reference image 2."
    ;;
  purple_flame)
    material_prompt="The material category is semi-transparent purple flame; detailed violet-purple flame tongues, magical glow, luminous cores, smoky transparent edges, and opacity should come from reference image 1. The flame may drift slightly outside the glyph core, while the main readable stroke mass remains anchored to reference image 2."
    ;;
  bubble)
    material_prompt="The material category is transparent soap bubble film; detailed texture, color, highlights, refraction, and opacity should come from reference image 1."
    ;;
  glass)
    material_prompt="The material category is transparent glass; detailed texture, color tint, specular highlights, refraction, crisp edges, and opacity should come from reference image 1."
    ;;
  acid_glass)
    material_prompt="The material category is transparent acid glass; detailed neon color tint, iridescent refraction, glossy specular highlights, chromatic edges, liquid-glass distortion, and opacity should come from reference image 1."
    ;;
  plastic)
    material_prompt="The material category is transparent crinkled plastic film; detailed texture, color tint, glossy highlights, folds, wrinkles, refraction, and opacity should come from reference image 1."
    ;;
  ribbon)
    material_prompt="The material category is semi-transparent glossy ribbon fabric; detailed color, woven texture, folds, highlights, and opacity should come from reference image 1."
    ;;
  tape)
    material_prompt="The material category is semi-transparent adhesive tape; detailed color, glossy highlights, layered overlaps, wrinkles, torn edges, and opacity should come from reference image 1."
    ;;
  ice)
    material_prompt="The material category is realistic transparent ice block; detailed clear ice body, natural cracks, frozen bubbles, hard edges, cold highlights, refraction, and opacity should come from reference image 1."
    ;;
  *)
    echo "Unsupported MATERIAL_TYPE='${material_type}'. Use one of: generic, water, smoke, flame, blue_flame, green_flame, purple_flame, bubble, glass, acid_glass, plastic, ribbon, tape, ice." >&2
    exit 1
    ;;
esac

USE_GLYPH_CONTOUR_REF="${USE_GLYPH_CONTOUR_REF:-0}"
GLYPH_CONTOUR_REF_KERNEL="${GLYPH_CONTOUR_REF_KERNEL:-9}"
GLYPH_CONTOUR_REF_BLUR="${GLYPH_CONTOUR_REF_BLUR:-0.8}"
if [ "${USE_GLYPH_CONTOUR_REF}" = "1" ]; then
  common_prompt_prefix="${common_prompt_prefix} Input reference image 3 is a thin glyph contour map that emphasizes stroke boundaries and should be used as an additional structural cue."
fi
DEFAULT_PROMPT="${common_prompt_prefix} ${material_prompt} ${common_prompt_suffix}"
PROMPT="${PROMPT:-${DEFAULT_PROMPT}}"

RESOLUTION="${RESOLUTION:-1024}"
STEPS="${STEPS:-28}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-3.5}"
GUIDANCE_SCALES="${GUIDANCE_SCALES:-}"
LORA_SCALE="${LORA_SCALE:-1.0}"
RUN_BASELINE="${RUN_BASELINE:-0}"
SEED="${SEED:--1}"
SEED_STRIDE="${SEED_STRIDE:-1009}"
LIMIT="${LIMIT:-}"
DTYPE="${DTYPE:-bf16}"
DEVICE="${DEVICE:-auto}"

JOINT_RGB_ALPHA_CANVAS="${JOINT_RGB_ALPHA_CANVAS:-1}"
JOINT_SINGLE_MASK_REF="${JOINT_SINGLE_MASK_REF:-1}"
REF_QUAD_VIEW="${REF_QUAD_VIEW:-1}"
USE_FONT_MASK_ADAPTER="${USE_FONT_MASK_ADAPTER:-0}"
RETURN_ALPHA="${RETURN_ALPHA:-0}"
COMPARE_TILE_SIZE="${COMPARE_TILE_SIZE:-256}"

if [ -z "${CHECKPOINT_DIR}" ]; then
  echo "CHECKPOINT_DIR is required. Point it to a lora_step_xxx/checkpoint directory." >&2
  exit 1
fi

checkpoint_name="$(basename "${CHECKPOINT_DIR}")"
dataset_tag="custom_dataset"
if [ -n "${dataset_dir}" ]; then
  dataset_tag="$(basename "${dataset_dir}")"
fi
formatted_datetime="$(date +"%Y-%m-%d-%H-%M-%S")"
OUTPUT_DIR="${OUTPUT_DIR:-${project_root}/../outputs/inference/${formatted_datetime}_${material_type}_${dataset_tag}_${checkpoint_name}}"
if [ "${RUN_BASELINE}" = "1" ] && [ "${SEED}" = "-1" ]; then
  SEED="$(date +"%s")"
fi
LORA_OUTPUT_DIR="${OUTPUT_DIR}"
if [ "${RUN_BASELINE}" = "1" ]; then
  LORA_OUTPUT_DIR="${OUTPUT_DIR}/lora"
fi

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

export PYTHONPATH="${project_root}/core:${project_root}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "Material: ${material_type}"
echo "Checkpoint: ${CHECKPOINT_DIR}"
echo "Main LoRA scale: ${LORA_SCALE}"
if [ -n "${EXTRA_LORA_DIR}" ]; then
  echo "Extra LoRA: ${EXTRA_LORA_DIR}"
  echo "Extra LoRA scale: ${EXTRA_LORA_SCALE}"
fi
echo "Reference: ${REF_PATH}"
echo "Output: ${OUTPUT_DIR}"
echo "Mask adapter: USE_FONT_MASK_ADAPTER=${USE_FONT_MASK_ADAPTER}"
echo "Glyph contour ref: USE_GLYPH_CONTOUR_REF=${USE_GLYPH_CONTOUR_REF}, kernel=${GLYPH_CONTOUR_REF_KERNEL}, blur=${GLYPH_CONTOUR_REF_BLUR}"
echo "Run baseline no LoRA: ${RUN_BASELINE}"
echo "Prompt: ${PROMPT}"
if [ -n "${GUIDANCE_SCALES}" ]; then
  echo "Guidance sweep: ${GUIDANCE_SCALES}"
else
  echo "Guidance scale: ${GUIDANCE_SCALE}"
fi

guidance_sweep_args=""
if [ -n "${GUIDANCE_SCALES}" ]; then
  guidance_sweep_args="--guidance_scales ${GUIDANCE_SCALES}"
fi

if [ "${RUN_BASELINE}" = "1" ]; then
  echo "Running baseline without LoRA..."
  "${TRANSFONT_PYTHON:-python}" "${project_root}/core/inference.py" \
    --pretrained_model_name_or_path "${BASE_MODEL_PATH}" \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --lora_weight_name "${LORA_WEIGHT_NAME}" \
    --lora_adapter_name "${material_type}_lora" \
    --lora_scale 0 \
    --skip_lora 1 \
    --ref_path "${REF_PATH}" \
    --prompt "${PROMPT}" \
    --output_dir "${OUTPUT_DIR}/baseline_no_lora" \
    --resolution "${RESOLUTION}" \
    --num_inference_steps "${STEPS}" \
    --guidance_scale "${GUIDANCE_SCALE}" \
    ${guidance_sweep_args} \
    --seed "${SEED}" \
    --seed_stride "${SEED_STRIDE}" \
    --dtype "${DTYPE}" \
    --device "${DEVICE}" \
    --return_alpha "${RETURN_ALPHA}" \
    --joint_rgb_alpha_canvas "${JOINT_RGB_ALPHA_CANVAS}" \
    --joint_single_mask_ref "${JOINT_SINGLE_MASK_REF}" \
    --ref_quad_view "${REF_QUAD_VIEW}" \
    --ref_guide_mode "${REF_GUIDE_MODE}" \
    --use_font_mask_adapter 0 \
    --use_glyph_contour_ref_condition "${USE_GLYPH_CONTOUR_REF}" \
    --glyph_contour_ref_kernel "${GLYPH_CONTOUR_REF_KERNEL}" \
    --glyph_contour_ref_blur "${GLYPH_CONTOUR_REF_BLUR}" \
    --compare_tile_size "${COMPARE_TILE_SIZE}" \
    --save_inputs 1 \
    "$@"
fi

if [ -n "${EXTRA_LORA_DIR}" ]; then
  set -- "$@" --extra_lora_dir "${EXTRA_LORA_DIR}" --extra_lora_weight_name "${EXTRA_LORA_WEIGHT_NAME}"     --extra_lora_adapter_name "extra_${material_type}_lora" --extra_lora_scale "${EXTRA_LORA_SCALE}"
fi


"${TRANSFONT_PYTHON:-python}" "${project_root}/core/inference.py" \
  --pretrained_model_name_or_path "${BASE_MODEL_PATH}" \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --lora_weight_name "${LORA_WEIGHT_NAME}" \
  --lora_adapter_name "${material_type}_lora" \
  --lora_scale "${LORA_SCALE}" \
  --ref_path "${REF_PATH}" \
  --prompt "${PROMPT}" \
  --output_dir "${LORA_OUTPUT_DIR}" \
  --resolution "${RESOLUTION}" \
  --num_inference_steps "${STEPS}" \
  --guidance_scale "${GUIDANCE_SCALE}" \
  ${guidance_sweep_args} \
  --seed "${SEED}" \
  --seed_stride "${SEED_STRIDE}" \
  --dtype "${DTYPE}" \
  --device "${DEVICE}" \
  --return_alpha "${RETURN_ALPHA}" \
  --joint_rgb_alpha_canvas "${JOINT_RGB_ALPHA_CANVAS}" \
  --joint_single_mask_ref "${JOINT_SINGLE_MASK_REF}" \
  --ref_quad_view "${REF_QUAD_VIEW}" \
  --ref_guide_mode "${REF_GUIDE_MODE}" \
  --use_font_mask_adapter "${USE_FONT_MASK_ADAPTER}" \
  --use_glyph_contour_ref_condition "${USE_GLYPH_CONTOUR_REF}" \
  --glyph_contour_ref_kernel "${GLYPH_CONTOUR_REF_KERNEL}" \
  --glyph_contour_ref_blur "${GLYPH_CONTOUR_REF_BLUR}" \
  --compare_tile_size "${COMPARE_TILE_SIZE}" \
  --save_inputs 1 \
  "$@"
