#!/bin/sh
set -eu

script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
project_root="$(CDPATH= cd -- "${script_dir}/../../transfont" && pwd -P)"

pretrained_model_name_or_path="${PRETRAINED_MODEL_NAME_OR_PATH:-${project_root}/../weights/FLUX.2-klein-base-4B}"
dataset_root="${DATASET_ROOT:-${project_root}/../data}"
dataset_name="${DATASET_NAME:-smoke_smoke_000001_swirl_1024}"
case "${dataset_name}" in
  /*)
    default_instance_data_dir="${dataset_name}"
    ;;
  *)
    default_instance_data_dir="${dataset_root}/${dataset_name}"
    ;;
esac
instance_data_dir="${INSTANCE_DATA_DIR:-${default_instance_data_dir}}"

# ===== Material / prompt settings =====
material_type="${MATERIAL_TYPE:-generic}"
mask_condition_mode="${MASK_CONDITION_MODE:-ref}"
ref_guide_mode="${REF_GUIDE_MODE:-full}"
case "${ref_guide_mode}" in
  full|no_green)
    ;;
  *)
    echo "Unsupported REF_GUIDE_MODE='${ref_guide_mode}'. Use one of: full, no_green." >&2
    exit 1
    ;;
esac
if [ "${ref_guide_mode}" = "no_green" ]; then
  ref_guide_desc="a 2 by 2 material guide containing black-background premultiplied RGB, a blank ablation quadrant, straight RGB, and alpha opacity"
else
  ref_guide_desc="a 2 by 2 material guide containing black-background premultiplied RGB, green-background premultiplied RGB, straight RGB, and alpha opacity"
fi
case "${mask_condition_mode}" in
  ref)
    default_font_mask_adapter=0
    default_use_mask_ref_image_condition=1
    common_prompt_prefix="Input reference image 1 is ${ref_guide_desc}. Input reference image 2 is the glyph mask that defines the readable core stroke skeleton of the Chinese character; it is a structural guide, not a hard clipping matte."
    ;;
  adapter)
    default_font_mask_adapter=1
    default_use_mask_ref_image_condition=0
    common_prompt_prefix="Input reference image 1 is ${ref_guide_desc}. The glyph mask is provided through a structural mask adapter that defines the readable core stroke skeleton of the Chinese character; it is a structural guide, not a hard clipping matte."
    ;;
  both)
    default_font_mask_adapter=1
    default_use_mask_ref_image_condition=1
    common_prompt_prefix="Input reference image 1 is ${ref_guide_desc}. Input reference image 2 is the glyph mask, and the same glyph mask is also provided through a structural mask adapter; together they define the readable core stroke skeleton of the Chinese character."
    ;;
  none)
    default_font_mask_adapter=0
    default_use_mask_ref_image_condition=0
    common_prompt_prefix="Input reference image 1 is ${ref_guide_desc}. The glyph structure should remain readable according to the training target distribution."
    ;;
  *)
    echo "Unsupported MASK_CONDITION_MODE='${mask_condition_mode}'. Use one of: ref, adapter, both, none." >&2
    exit 1
    ;;
esac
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
use_glyph_contour_ref="${USE_GLYPH_CONTOUR_REF:-0}"
glyph_contour_ref_kernel="${GLYPH_CONTOUR_REF_KERNEL:-9}"
glyph_contour_ref_blur="${GLYPH_CONTOUR_REF_BLUR:-0.8}"
if [ "${use_glyph_contour_ref}" = "1" ]; then
  common_prompt_prefix="${common_prompt_prefix} Input reference image 3 is a thin glyph contour map that emphasizes stroke boundaries and should be used as an additional structural cue."
fi
default_train_prompt="${common_prompt_prefix} ${material_prompt} ${common_prompt_suffix}"
train_prompt="${TRAIN_PROMPT:-${default_train_prompt}}"
validation_prompt="${VALIDATION_PROMPT:-${train_prompt}}"
ref_quad_view="${REF_QUAD_VIEW:-1}"

train_batch_size="${TRAIN_BATCH_SIZE:-1}"
gradient_accumulation_steps="${GRADIENT_ACCUMULATION_STEPS:-4}"
resolution="${RESOLUTION:-1024}"

checkpointing_steps="${CHECKPOINTING_STEPS:-200}"
checkpoints_total_limit="${CHECKPOINTS_TOTAL_LIMIT:-3}"

max_train_steps="${MAX_TRAIN_STEPS:-4000}"
validation_epochs="${VALIDATION_EPOCHS:-100}"
validation_cfg_scales="${VALIDATION_CFG_SCALES:-}"
validation_max_cases="${VALIDATION_MAX_CASES:-6}"
validation_prompt_pair="${VALIDATION_PROMPT_PAIR:-0}"
validation_prompt_cfg_mix="${VALIDATION_PROMPT_CFG_MIX:-0}"
validation_noedit_prompt="${VALIDATION_NOEDIT_PROMPT:-}"
validation_edit_prompt="${VALIDATION_EDIT_PROMPT:-}"
validation_prompt_pair_cfg_scale="${VALIDATION_PROMPT_PAIR_CFG_SCALE:-3.5}"

learning_rate="${LEARNING_RATE:-1e-4}"
rank="${LORA_RANK:-16}"
lora_alpha="${LORA_ALPHA:-32}"
lora_dropout="${LORA_DROPOUT:-0.05}"
seed="${SEED:-42}"
joint_rgb_alpha_canvas="${JOINT_RGB_ALPHA_CANVAS:-1}"
joint_single_mask_ref="${JOINT_SINGLE_MASK_REF:-1}"
train_alpha_branch="${TRAIN_ALPHA_BRANCH:-0}"
alpha_loss_weight="${ALPHA_LOSS_WEIGHT:-0.1}"
alpha_fusion_loss_weight="${ALPHA_FUSION_LOSS_WEIGHT:-0.05}"
alpha_composite_loss_weight="${ALPHA_COMPOSITE_LOSS_WEIGHT:-0.02}"
stroke_alpha_edge_loss_weight="${STROKE_ALPHA_EDGE_LOSS_WEIGHT:-0}"
stroke_rgb_hf_loss_weight="${STROKE_RGB_HF_LOSS_WEIGHT:-0}"
stroke_edge_band_kernel="${STROKE_EDGE_BAND_KERNEL:-17}"
font_mask_adapter="${FONT_MASK_ADAPTER:-0}"
rgb_gaussian_padding="${RGB_GAUSSIAN_PADDING:-1}"
rgb_padding_blur="${RGB_PADDING_BLUR:-21}"
rgb_padding_dilate="${RGB_PADDING_DILATE:-11}"
rgb_padding_inner="${RGB_PADDING_INNER:-5}"
rgb_padding_softness="${RGB_PADDING_SOFTNESS:-0.05}"
rgb_padding_max_weight="${RGB_PADDING_MAX_WEIGHT:-0.18}"
compose_min_dist="${COMPOSE_MIN_DIST:-48}"
compose_layout_gap="${COMPOSE_LAYOUT_GAP:-48}"
compose_final_margin="${COMPOSE_FINAL_MARGIN:-24}"
compose_compact_strength="${COMPOSE_COMPACT_STRENGTH:-0.45}"
compose_num_patches_min="${COMPOSE_NUM_PATCHES_MIN:-2}"
compose_num_patches_max="${COMPOSE_NUM_PATCHES_MAX:-5}"
compose_within_sample_group="${COMPOSE_WITHIN_SAMPLE_GROUP:-0}"
disable_patch_transform="${DISABLE_PATCH_TRANSFORM:-0}"
use_sample_captions="${USE_SAMPLE_CAPTIONS:-0}"
empty_noedit_sample_prompt="${EMPTY_NOEDIT_SAMPLE_PROMPT:-0}"
run_initial_validation="${RUN_INITIAL_VALIDATION:-0}"
debug_first_batch_timing="${DEBUG_FIRST_BATCH_TIMING:-0}"
condition_mask_threshold="${CONDITION_MASK_THRESHOLD:-8}"
condition_mask_close="${CONDITION_MASK_CLOSE:-11}"
condition_mask_dilate="${CONDITION_MASK_DILATE:-17}"
condition_mask_erode="${CONDITION_MASK_ERODE:-0}"
condition_mask_min_area="${CONDITION_MASK_MIN_AREA:-0}"
condition_mask_keep_largest="${CONDITION_MASK_KEEP_LARGEST:-0}"
condition_mask_feather="${CONDITION_MASK_FEATHER:-1.2}"
alpha_edge_blur="${ALPHA_EDGE_BLUR:-1}"
alpha_edge_blur_kernel="${ALPHA_EDGE_BLUR_KERNEL:-5}"
alpha_edge_blur_sigma="${ALPHA_EDGE_BLUR_SIGMA:-1.2}"
alpha_edge_band="${ALPHA_EDGE_BAND:-9}"
rgb_edge_blur="${RGB_EDGE_BLUR:-0}"
rgb_edge_blur_kernel="${RGB_EDGE_BLUR_KERNEL:-5}"
rgb_edge_band="${RGB_EDGE_BAND:-9}"
rgb_edge_blur_strength="${RGB_EDGE_BLUR_STRENGTH:-0.5}"
alpha_args=""
if [ "${train_alpha_branch}" = "1" ]; then
  alpha_args="--train_alpha_branch --alpha_loss_weight ${alpha_loss_weight} --alpha_fusion_loss_weight ${alpha_fusion_loss_weight} --alpha_composite_loss_weight ${alpha_composite_loss_weight}"
fi
stroke_detail_args="--stroke_alpha_edge_loss_weight ${stroke_alpha_edge_loss_weight} --stroke_rgb_hf_loss_weight ${stroke_rgb_hf_loss_weight} --stroke_edge_band_kernel ${stroke_edge_band_kernel}"
joint_canvas_args=""
if [ "${joint_rgb_alpha_canvas}" = "1" ]; then
  joint_canvas_args="--joint_rgb_alpha_canvas"
fi
single_mask_ref_args=""
if [ "${joint_single_mask_ref}" = "1" ]; then
  single_mask_ref_args="--joint_single_mask_ref"
fi
ref_view_args=""
if [ "${ref_quad_view}" = "1" ]; then
  ref_view_args="--ref_quad_view --ref_guide_mode ${ref_guide_mode}"
fi
font_mask_adapter_args=""
if [ "${font_mask_adapter}" = "1" ]; then
  font_mask_adapter_args="--use_font_mask_adapter"
fi
glyph_contour_ref_args=""
if [ "${use_glyph_contour_ref}" = "1" ]; then
  glyph_contour_ref_args="--use_glyph_contour_ref_condition --glyph_contour_ref_kernel ${glyph_contour_ref_kernel} --glyph_contour_ref_blur ${glyph_contour_ref_blur}"
fi
sample_caption_args=""
if [ "${use_sample_captions}" = "1" ]; then
  sample_caption_args="--use_sample_captions"
fi
empty_noedit_prompt_args=""
if [ "${empty_noedit_sample_prompt}" = "1" ]; then
  empty_noedit_prompt_args="--empty_noedit_sample_prompt"
fi
initial_validation_args=""
if [ "${run_initial_validation}" = "1" ]; then
  initial_validation_args="--run_initial_validation"
fi
validation_prompt_pair_args=""
if [ "${validation_prompt_pair}" = "1" ]; then
  validation_prompt_pair_args="--validation_prompt_pair"
fi
validation_prompt_cfg_mix_args=""
if [ "${validation_prompt_cfg_mix}" = "1" ]; then
  validation_prompt_cfg_mix_args="--validation_prompt_cfg_mix"
fi
compose_group_args=""
if [ "${compose_within_sample_group}" = "1" ]; then
  compose_group_args="--compose_within_sample_group"
fi
disable_patch_transform_args=""
if [ "${disable_patch_transform}" = "1" ]; then
  disable_patch_transform_args="--disable_patch_transform"
fi
debug_timing_args=""
if [ "${debug_first_batch_timing}" = "1" ]; then
  debug_timing_args="--debug_first_batch_timing"
fi
rgb_padding_args="--rgb_padding_blur ${rgb_padding_blur} --rgb_padding_dilate ${rgb_padding_dilate} --rgb_padding_inner ${rgb_padding_inner} --rgb_padding_softness ${rgb_padding_softness} --rgb_padding_max_weight ${rgb_padding_max_weight} --compose_min_dist ${compose_min_dist} --compose_layout_gap ${compose_layout_gap} --compose_final_margin ${compose_final_margin} --compose_compact_strength ${compose_compact_strength} --compose_num_patches_min ${compose_num_patches_min} --compose_num_patches_max ${compose_num_patches_max} --condition_mask_threshold ${condition_mask_threshold} --condition_mask_close ${condition_mask_close} --condition_mask_dilate ${condition_mask_dilate} --condition_mask_erode ${condition_mask_erode} --condition_mask_min_area ${condition_mask_min_area} --condition_mask_keep_largest ${condition_mask_keep_largest} --condition_mask_feather ${condition_mask_feather}"
if [ "${rgb_gaussian_padding}" = "0" ]; then
  rgb_padding_args="${rgb_padding_args} --no_rgb_gaussian_padding"
else
  rgb_padding_args="${rgb_padding_args} --rgb_gaussian_padding"
fi
edge_blur_args="--alpha_edge_blur_kernel ${alpha_edge_blur_kernel} --alpha_edge_blur_sigma ${alpha_edge_blur_sigma} --alpha_edge_band ${alpha_edge_band} --rgb_edge_blur_kernel ${rgb_edge_blur_kernel} --rgb_edge_band ${rgb_edge_band} --rgb_edge_blur_strength ${rgb_edge_blur_strength}"
if [ "${alpha_edge_blur}" = "0" ]; then
  edge_blur_args="${edge_blur_args} --no_alpha_edge_blur"
else
  edge_blur_args="${edge_blur_args} --alpha_edge_blur"
fi
if [ "${rgb_edge_blur}" = "0" ]; then
  edge_blur_args="${edge_blur_args} --no_rgb_edge_blur"
else
  edge_blur_args="${edge_blur_args} --rgb_edge_blur"
fi
formatted_datetime="$(date +"%Y-%m-%d-%H-%M-%S")"
safe_material_name="$(printf "%s" "${material_type}" | sed 's/[^A-Za-z0-9_.-]/_/g')"
safe_dataset_name="$(printf "%s" "${dataset_name}" | sed 's/[^A-Za-z0-9_.-]/_/g')"
run_name="${RUN_NAME:-${formatted_datetime}_${safe_material_name}_${safe_dataset_name}}"
if [ "${ref_guide_mode}" = "no_green" ] && [ -z "${RUN_NAME:-}" ]; then
  run_name="${run_name}_noGreenRef"
fi
echo "Formatted date and time: ${formatted_datetime}"
echo "Material type: ${material_type}"
echo "Dataset name: ${dataset_name}"
echo "Instance data dir: ${instance_data_dir}"
echo "Reference guide mode: ${ref_guide_mode}"
echo "Run name: ${run_name}"
echo "Compose: min_dist=${compose_min_dist}, layout_gap=${compose_layout_gap}, final_margin=${compose_final_margin}, compact_strength=${compose_compact_strength}, num_patches=${compose_num_patches_min}-${compose_num_patches_max}, within_group=${compose_within_sample_group}, disable_patch_transform=${disable_patch_transform}"
echo "Condition mask: threshold=${condition_mask_threshold}, close=${condition_mask_close}, dilate=${condition_mask_dilate}, erode=${condition_mask_erode}, min_area=${condition_mask_min_area}, keep_largest=${condition_mask_keep_largest}, feather=${condition_mask_feather}"
echo "Glyph contour control: FONT_MASK_ADAPTER=${font_mask_adapter}, USE_GLYPH_CONTOUR_REF=${use_glyph_contour_ref}, GLYPH_CONTOUR_REF_KERNEL=${glyph_contour_ref_kernel}, GLYPH_CONTOUR_REF_BLUR=${glyph_contour_ref_blur}, STROKE_ALPHA_EDGE_LOSS_WEIGHT=${stroke_alpha_edge_loss_weight}, STROKE_EDGE_BAND_KERNEL=${stroke_edge_band_kernel}"
echo "Debug first batch timing: ${debug_first_batch_timing}"
echo "Validation: every ${validation_epochs} steps, max_cases=${validation_max_cases}, cfg_scales=${validation_cfg_scales}, prompt_cfg_mix=${validation_prompt_cfg_mix}, prompt_pair=${validation_prompt_pair}, prompt_pair_cfg=${validation_prompt_pair_cfg_scale}"
echo "Initial validation: ${run_initial_validation}"
echo "Train prompt: ${train_prompt}"
echo "Validation prompt: ${validation_prompt}"
if [ "${validation_prompt_pair}" = "1" ]; then
  echo "Validation noedit prompt: ${validation_noedit_prompt}"
  echo "Validation edit prompt: ${validation_edit_prompt}"
fi
export PYTHONPATH="${project_root}/core:${project_root}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

output_root="${OUTPUT_ROOT:-${project_root}/../outputs/train}"
output_dir="${output_root}/${run_name}"
mkdir -p "${output_dir}"
cp -r "${project_root}" "${output_dir}/code_backup"

accelerate launch "${project_root}/core/train.py" \
  --pretrained_model_name_or_path "${pretrained_model_name_or_path}" \
  --instance_data_dir "${instance_data_dir}" \
  --image_column "image" \
  --caption_column "text" \
  --instance_prompt "${train_prompt}" \
  --use_caption_instead_of_instance_prompt \
  --caption_prefix "" \
  --caption_suffix "" \
  --validation_prompt "${validation_prompt}" \
  --final_validation_prompt "${validation_prompt}" \
  --validation_cfg_scales "${validation_cfg_scales}" \
  --validation_noedit_prompt "${validation_noedit_prompt}" \
  --validation_edit_prompt "${validation_edit_prompt}" \
  --validation_prompt_pair_cfg_scale "${validation_prompt_pair_cfg_scale}" \
  --validation_max_cases "${validation_max_cases}" \
  ${ref_view_args} \
  ${validation_prompt_pair_args} \
  ${validation_prompt_cfg_mix_args} \
  --output_dir "${output_dir}" \
  --resolution "${resolution}" \
  --train_batch_size "${train_batch_size}" \
  --gradient_accumulation_steps "${gradient_accumulation_steps}" \
  --learning_rate "${learning_rate}" \
  --lr_scheduler "constant" \
  --lr_warmup_steps 0 \
  --max_train_steps "${max_train_steps}" \
  --checkpointing_steps "${checkpointing_steps}" \
  --checkpoints_total_limit "${checkpoints_total_limit}" \
  --rank "${rank}" \
  --lora_alpha "${lora_alpha}" \
  --lora_dropout "${lora_dropout}" \
  --mixed_precision "bf16" \
  --allow_tf32 \
  --gradient_checkpointing \
  --seed "${seed}" \
  --validation_epochs "${validation_epochs}" \
  ${rgb_padding_args} \
  ${edge_blur_args} \
  ${joint_canvas_args} \
  ${single_mask_ref_args} \
  ${font_mask_adapter_args} \
  ${glyph_contour_ref_args} \
  ${sample_caption_args} \
  ${empty_noedit_prompt_args} \
  ${initial_validation_args} \
  ${compose_group_args} \
  ${disable_patch_transform_args} \
  ${debug_timing_args} \
  ${stroke_detail_args} \
  ${alpha_args}

