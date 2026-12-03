import os
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image, ImageChops, ImageFilter
from torchvision import transforms
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.training_utils import free_memory
import logging
logger = logging.getLogger(__name__)
# 【注意这里的跨文件引用】
from flux_backend import condition_kwargs
from joint_canvas import unpack_joint_canvas

from reference_guide import make_ref_quad_view


def patchify_latents(latents):
    B, C, H, W = latents.shape
    latents = latents.view(B, C, H // 2, 2, W // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(B, (H // 2) * (W // 2), C * 4)
    return latents

def build_packed_font_condition(mask, scale_factor=1/8, contour_kernel=3, threshold=0.5):
    font_mask = F.interpolate(mask, scale_factor=scale_factor, mode="area").clamp(0, 1)
    binary_mask = (mask > threshold).to(mask.dtype)
    kernel = max(3, int(contour_kernel))
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    dilated = F.max_pool2d(binary_mask, kernel_size=kernel, stride=1, padding=pad)
    eroded = 1.0 - F.max_pool2d(1.0 - binary_mask, kernel_size=kernel, stride=1, padding=pad)
    contour = F.interpolate((dilated - eroded).clamp(0, 1), scale_factor=scale_factor, mode="area")
    font_condition = torch.cat([font_mask, contour], dim=1)
    return patchify_latents(font_condition)

def make_glyph_contour_ref_image(mask_image, kernel=9, blur=0.8):
    mask = mask_image.convert("L")
    binary = mask.point(lambda p: 255 if p > 127 else 0)
    kernel = max(3, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    dilated = binary.filter(ImageFilter.MaxFilter(kernel))
    eroded = binary.filter(ImageFilter.MinFilter(kernel))
    contour = ImageChops.subtract(dilated, eroded)
    blur = float(blur)
    if blur > 0:
        contour = contour.filter(ImageFilter.GaussianBlur(blur))
    return Image.merge("RGB", (contour, contour, contour))

def _pil_resample(name):
    if hasattr(Image, "Resampling"):
        return getattr(Image.Resampling, name)
    return getattr(Image, name)

def _resize_for_sheet(image, tile_size=256, nearest=False):
    resample = _pil_resample("NEAREST" if nearest else "LANCZOS")
    return image.resize((tile_size, tile_size), resample)

def _resolve_validation_ref_path(args, val_root, ref_name):
    candidates = []
    instance_data_dir = getattr(args, "instance_data_dir", None)
    if instance_data_dir:
        ref_dir = os.path.join(instance_data_dir, "ref")
        candidates.extend(
            [
                os.path.join(ref_dir, "global_ref_rgba.png"),
                os.path.join(ref_dir, "global_ref.png"),
            ]
        )

    if ref_name:
        if os.path.isabs(ref_name):
            candidates.append(ref_name)
        else:
            candidates.append(os.path.join(val_root, "generalization", "ref", ref_name))

    for path in candidates:
        if path and os.path.exists(path):
            return path
    return candidates[0] if candidates else ""

def _parse_cfg_scales(value):
    if not value:
        return [3.5]
    scales = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        scales.append(float(item))
    return scales or [3.5]

def _checkerboard(size, block=16):
    w, h = size
    board = Image.new("RGB", size, (210, 210, 210))
    light = Image.new("RGB", (block, block), (245, 245, 245))
    dark = Image.new("RGB", (block, block), (190, 190, 190))
    for y in range(0, h, block):
        for x in range(0, w, block):
            board.paste(light if ((x // block + y // block) % 2 == 0) else dark, (x, y))
    return board

def _rgba_on_checkerboard(rgba_image):
    rgba_image = rgba_image.convert("RGBA")
    bg = _checkerboard(rgba_image.size).convert("RGBA")
    return Image.alpha_composite(bg, rgba_image).convert("RGB")

def _rgba_over_mask(rgba_image, mask_image):
    rgba_image = rgba_image.convert("RGBA")
    mask_l = mask_image.convert("L").resize(rgba_image.size, _pil_resample("NEAREST"))
    base = Image.new("RGBA", rgba_image.size, (16, 16, 16, 255))
    mask_tint = Image.new("RGBA", rgba_image.size, (255, 48, 48, 150))
    base = Image.composite(mask_tint, base, mask_l)
    return Image.alpha_composite(base, rgba_image).convert("RGB")

def _make_validation_compare_row(rgb_image, alpha_image, rgba_image, mask_image, tile_size=256):
    rgb_tile = _resize_for_sheet(rgb_image.convert("RGB"), tile_size)
    alpha_tile = _resize_for_sheet(alpha_image.convert("L"), tile_size).convert("RGB")
    rgba_tile = _resize_for_sheet(_rgba_on_checkerboard(rgba_image), tile_size)
    mask_tile = _resize_for_sheet(mask_image.convert("L"), tile_size, nearest=True).convert("RGB")
    overlay_tile = _resize_for_sheet(_rgba_over_mask(rgba_image, mask_image), tile_size)
    row = Image.new("RGB", (tile_size * 5, tile_size), (0, 0, 0))
    for idx, tile in enumerate((rgb_tile, alpha_tile, rgba_tile, mask_tile, overlay_tile)):
        row.paste(tile, (idx * tile_size, 0))
    return row

def _save_validation_compare_sheet(rows, save_path, max_pixels=25_000_000):
    if not rows:
        return False
    w = max(row.width for row in rows)
    h = sum(row.height for row in rows)
    if w * h > max_pixels:
        return False
    sheet = Image.new("RGB", (w, h), (0, 0, 0))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    sheet.save(save_path)
    return True

def unpatchify_latents(latents, H, W):
    B, L, C4 = latents.shape
    C = C4 // 4
    latents = latents.reshape(B, H // 2, W // 2, C, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)
    latents = latents.reshape(B, C, H, W)
    return latents

def prepare_latent_ids(batch_size, h, w, device, time_idx=0):
    t = torch.tensor([time_idx], device=device)
    h_idx = torch.arange(h, device=device)
    w_idx = torch.arange(w, device=device)
    l = torch.arange(1, device=device)
    latent_ids = torch.cartesian_prod(t, h_idx, w_idx, l)
    return latent_ids.unsqueeze(0).expand(batch_size, -1, -1)

def save_model_card(
    repo_id: str,
    images=None,
    base_model: str = None,
    instance_prompt=None,
    validation_prompt=None,
    repo_folder=None,
    quant_training=None,
):
    """Write a local README without touching the Hugging Face Hub.

    The original diffusers helper may issue network HEAD requests even when
    push_to_hub is disabled. For server-side training and smoke tests, a local
    model card is enough and avoids long network timeouts.
    """
    if repo_folder is None:
        return
    os.makedirs(repo_folder, exist_ok=True)
    image_lines = []
    if images is not None:
        for i, image in enumerate(images):
            image_name = f"image_{i}.png"
            image.save(os.path.join(repo_folder, image_name))
            image_lines.append(f"![validation {i}]({image_name})")

    lines = [
        f"# TransFont LoRA - {repo_id}",
        "",
        "This model card was generated locally during training.",
        "",
        f"- Base model: `{base_model}`",
        f"- Instance prompt: `{instance_prompt}`",
        f"- Validation prompt: `{validation_prompt}`",
        f"- Quantized training: `{quant_training or 'none'}`",
        "",
    ]
    if image_lines:
        lines.extend(["## Validation Images", "", *image_lines, ""])
    Path(repo_folder, "README.md").write_text("\n".join(lines), encoding="utf-8")

def log_validation(
    pipeline,
    args,
    accelerator,
    epoch,
    torch_dtype,
    epoch_save_dir,
    is_final_validation=False,
):
    logger.info(f"Running systematic validation for epoch {epoch}...")
    pipeline = pipeline.to(accelerator.device, dtype=torch_dtype)
    pipeline.set_progress_bar_config(disable=True)

    # 必须与训练分辨率一致，否则训练学到的是 (res/16)^2 token RoPE 分布、推理却给另一个 token 数，
    # LoRA 输出会失配。
    res = int(args.resolution)
    joint_canvas = bool(getattr(args, "joint_rgb_alpha_canvas", False))
    gen_width = res * 2 if joint_canvas else res

    VAL_ROOT = os.environ.get("TRANSFONT_VALIDATION_ROOT") or str(Path(__file__).resolve().parents[2] / "data/validation")
    style_prompt = args.validation_prompt or args.final_validation_prompt or args.instance_prompt or ""
    validation_cfg_scales = _parse_cfg_scales(getattr(args, "validation_cfg_scales", ""))
    validation_prompt_cfg_mix = bool(getattr(args, "validation_prompt_cfg_mix", False))
    validation_prompt_pair = bool(getattr(args, "validation_prompt_pair", False))
    validation_noedit_prompt = getattr(args, "validation_noedit_prompt", None) or ""
    validation_edit_prompt = getattr(args, "validation_edit_prompt", None) or style_prompt
    validation_prompt_pair_cfg_scale = float(getattr(args, "validation_prompt_pair_cfg_scale", 3.5))
    ref_name = getattr(args, "validation_ref_name", "bubble_rgba.png")
    validation_ref_path = _resolve_validation_ref_path(args, VAL_ROOT, ref_name)
    logger.info(f"Validation reference image: {validation_ref_path}")
    if validation_prompt_cfg_mix:
        logger.info(
            "Validation prompt CFG mix enabled: "
            "main cfg_sweep uses noedit + scale * (edit - noedit) prompt embeddings."
        )
    if validation_prompt_pair:
        logger.info(
            "Validation prompt pair enabled: "
            f"cfg={validation_prompt_pair_cfg_scale}, "
            f"noedit='{validation_noedit_prompt[:120]}', "
            f"edit='{validation_edit_prompt[:120]}'"
        )
    
    test_suite = [
        # ------ 1. 拟合测试 (考原题，看画质) ------
        # {
        #     "category": "1_拟合测试_Memorization",
        #     "name": "train_sample_A",
        #     "prompt": style_prompt,
        #     "ref_path": f"{VAL_ROOT}/memorization/ref/{ref_name}",
        #     "mask_path": f"{VAL_ROOT}/memorization/mask/sample_0000.png"
        # },
        # {
        #     "category": "1_拟合测试_Memorization",
        #     "name": "train_sample_B",
        #     "prompt": style_prompt,
        #     "ref_path": f"{VAL_ROOT}/memorization/ref/{ref_name}",
        #     "mask_path": f"{VAL_ROOT}/memorization/mask/sample_0001.png"
        # },
        # {
        #     "category": "1_拟合测试_Memorization",
        #     "name": "train_sample_C",
        #     "prompt": style_prompt,
        #     "ref_path": f"{VAL_ROOT}/memorization/ref/{ref_name}",
        #     "mask_path": f"{VAL_ROOT}/memorization/mask/sample_0002.png"
        # },

        # ------ 2. 泛化测试 (考知识迁移，看控制力) ------
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_cross",
            "prompt": f"a Chinese character with left and right components, asymmetrical typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000025.png"    
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_1",
            "prompt": f"a Chinese character with left and right components, asymmetrical typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000014.png"    
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_2",
            "prompt": f"a semi-enclosed Chinese character, curved typographic structure with internal space, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000015.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_3",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000016.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_4",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000017.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_5",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000018.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_6",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000019.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_7",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000020.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_8",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000021.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_9",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000022.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_10",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000023.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_11",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000024.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_12",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000026.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_13",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000027.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_14",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000028.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_15",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000029.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_16",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000030.png"     
        },
        {
            "category": "2_泛化测试_Generalization",
            "name": "generalize_17",
            "prompt": f"a complex Chinese character, dense typographic structure, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": f"{VAL_ROOT}/generalization/mask/000031.png"     
        },

        
    ]
    validation_max_cases = int(getattr(args, "validation_max_cases", 0) or 0)
    if validation_max_cases > 0:
        original_count = len(test_suite)
        test_suite = test_suite[:validation_max_cases]
        logger.info(f"Validation case limit: using {len(test_suite)}/{original_count} cases.")

    generator = torch.Generator(device=accelerator.device).manual_seed(args.seed) if args.seed is not None else None
    autocast_ctx = torch.autocast(accelerator.device.type) if not is_final_validation else nullcontext()
    rgba_output_dir = os.path.join(epoch_save_dir, "rgba_png")
    compare_output_dir = os.path.join(epoch_save_dir, "comparison_grid")
    joint_canvas_output_dir = os.path.join(epoch_save_dir, "joint_canvas_png")
    validation_input_dir = os.path.join(epoch_save_dir, "validation_inputs")
    prompt_pair_output_dir = os.path.join(epoch_save_dir, "prompt_pair_png")
    os.makedirs(rgba_output_dir, exist_ok=True)
    os.makedirs(compare_output_dir, exist_ok=True)
    os.makedirs(validation_input_dir, exist_ok=True)
    if validation_prompt_pair:
        os.makedirs(prompt_pair_output_dir, exist_ok=True)
    if joint_canvas:
        os.makedirs(joint_canvas_output_dir, exist_ok=True)
    compare_rows = []
    compare_tile_size = min(256, res)
    
    for test in test_suite:
        if not os.path.exists(test["ref_path"]) or not os.path.exists(test["mask_path"]):
            logger.warning(f"验证跳过：找不到文件 {test['ref_path']} 或 {test['mask_path']}")
            continue

        with torch.no_grad():
            val_ref_pil = Image.open(test["ref_path"])
            if val_ref_pil.mode in ("P", "PA"):
                val_ref_pil = val_ref_pil.convert("RGBA")
            if val_ref_pil.mode == "RGBA":
                ref_rgba = val_ref_pil.resize((res, res))
                ref_rgb_bg = Image.new("RGBA", ref_rgba.size, (0, 0, 0, 255))
                val_ref_img = Image.alpha_composite(ref_rgb_bg, ref_rgba).convert("RGB")
                if getattr(args, "ref_quad_view", False):
                    val_ref_img = make_ref_quad_view(
                        ref_rgba,
                        res,
                        getattr(args, "ref_guide_mode", "full"),
                    )
            else:
                val_ref_img = val_ref_pil.convert("RGB").resize((res, res))

            # 2. 处理 Font Mask 并 Patchify
            val_mask_pil = Image.open(test["mask_path"])
            if val_mask_pil.mode in ("P", "PA"):
                val_mask_pil = val_mask_pil.convert("RGBA")
            val_mask_img = val_mask_pil.convert("L").resize((res, res))
            use_single_mask_ref = bool(getattr(args, "joint_single_mask_ref", False))
            if joint_canvas:
                val_condition_mask_img = Image.new("L", (gen_width, res), 0)
                val_condition_mask_img.paste(val_mask_img, (0, 0))
                val_condition_mask_img.paste(val_mask_img, (res, 0))
            else:
                val_condition_mask_img = val_mask_img
            val_mask_ref_source = val_mask_img if (joint_canvas and use_single_mask_ref) else val_condition_mask_img
            mask_tensor = transforms.ToTensor()(val_mask_ref_source).unsqueeze(0).to(accelerator.device, dtype=torch_dtype)
            packed_font_mask = (
                build_packed_font_condition(mask_tensor)
                if getattr(args, "use_font_mask_adapter", False)
                else None
            )
            val_mask_ref_img = Image.merge(
                "RGB",
                (val_mask_ref_source, val_mask_ref_source, val_mask_ref_source),
            )
            val_glyph_contour_ref_img = None
            if getattr(args, "use_glyph_contour_ref_condition", False):
                val_glyph_contour_ref_img = make_glyph_contour_ref_image(
                    val_mask_ref_source,
                    kernel=getattr(args, "glyph_contour_ref_kernel", 9),
                    blur=getattr(args, "glyph_contour_ref_blur", 0.8),
                )
            val_ref_condition_img = val_ref_img
            input_stem = f"{test['category']}_{test['name']}"
            val_ref_condition_img.save(os.path.join(validation_input_dir, f"{input_stem}_ref_condition.png"))
            val_mask_ref_img.save(os.path.join(validation_input_dir, f"{input_stem}_mask_ref_condition.png"))
            if val_glyph_contour_ref_img is not None:
                val_glyph_contour_ref_img.save(os.path.join(validation_input_dir, f"{input_stem}_glyph_contour_ref_condition.png"))
            if not (joint_canvas and use_single_mask_ref):
                val_condition_mask_img.save(os.path.join(validation_input_dir, f"{input_stem}_mask_condition_l.png"))

            file_stem = f"{test['category']}_{test['name']}"

            def make_prompt_variant(style_text):
                if style_prompt and style_prompt in test["prompt"]:
                    return test["prompt"].replace(style_prompt, style_text, 1)
                if style_text:
                    return f"{test['prompt']}, {style_text}"
                return test["prompt"]

            mix_prompt_embeds = None
            if validation_prompt_cfg_mix and validation_edit_prompt:
                noedit_prompt = make_prompt_variant(validation_noedit_prompt)
                edit_prompt = make_prompt_variant(validation_edit_prompt)
                noedit_embeds, _ = pipeline.encode_prompt(
                    prompt=noedit_prompt,
                    device=accelerator.device,
                    max_sequence_length=512,
                )
                edit_embeds, _ = pipeline.encode_prompt(
                    prompt=edit_prompt,
                    device=accelerator.device,
                    max_sequence_length=512,
                )
                mix_prompt_embeds = (noedit_embeds, edit_embeds)

            def run_validation_generation(prompt_text, cfg_scale, prompt_embeds=None, guidance_override=None):
                scale_generator = (
                    torch.Generator(device=accelerator.device).manual_seed(args.seed)
                    if args.seed is not None
                    else generator
                )
                call_kwargs = {"prompt": prompt_text}
                if prompt_embeds is not None:
                    call_kwargs = {"prompt": None, "prompt_embeds": prompt_embeds}
                condition_images = [val_ref_condition_img]
                if getattr(args, "use_mask_ref_image_condition", True):
                    condition_images.append(val_mask_ref_img)
                if val_glyph_contour_ref_img is not None:
                    condition_images.append(val_glyph_contour_ref_img)
                with autocast_ctx:
                    result = pipeline(
                        **call_kwargs,
                        image=condition_images,
                        height=res,
                        width=gen_width,
                        max_sequence_length=512,
                        num_inference_steps=28,
                        guidance_scale=cfg_scale if guidance_override is None else guidance_override,
                        generator=scale_generator,
                        **condition_kwargs(
                            font_mask=packed_font_mask,
                            return_alpha=getattr(args, "train_alpha_branch", False) and not joint_canvas,
                        ),
                    )
                    output_image = result.images[0]

                joint_image = None
                if joint_canvas:
                    joint_image = output_image.convert("RGB")
                    rgb_image, alpha_image, rgba_image = unpack_joint_canvas(joint_image, res)
                    output_image = rgb_image
                elif getattr(args, "train_alpha_branch", False) and getattr(result, "rgba_images", None):
                    alpha_image = result.alpha_images[0].convert("L")
                    rgba_image = result.rgba_images[0].convert("RGBA")
                else:
                    alpha_image = Image.new("L", output_image.size, 255)
                    rgba_image = output_image.convert("RGBA")
                return output_image, alpha_image, rgba_image, joint_image

            cfg_tiles = []
            for cfg_scale in validation_cfg_scales:
                cfg_tag = str(cfg_scale).replace(".", "p").replace("-", "m")
                cfg_prompt_embeds = None
                cfg_guidance_override = None
                if mix_prompt_embeds is not None:
                    noedit_embeds, edit_embeds = mix_prompt_embeds
                    cfg_prompt_embeds = noedit_embeds + float(cfg_scale) * (edit_embeds - noedit_embeds)
                    cfg_guidance_override = 1.0
                image, alpha_image, rgba_image, joint_image = run_validation_generation(
                    test["prompt"],
                    cfg_scale,
                    prompt_embeds=cfg_prompt_embeds,
                    guidance_override=cfg_guidance_override,
                )
                if joint_canvas and joint_image is not None:
                    joint_image.save(os.path.join(joint_canvas_output_dir, f"{file_stem}_cfg{cfg_tag}_joint_canvas.png"))

                rgba_save_path = os.path.join(rgba_output_dir, f"{file_stem}_cfg{cfg_tag}_rgba.png")
                rgba_image.save(rgba_save_path)
                compare_row = _make_validation_compare_row(
                    rgb_image=image,
                    alpha_image=alpha_image,
                    rgba_image=rgba_image,
                    mask_image=val_mask_img,
                    tile_size=compare_tile_size,
                )
                compare_rows.append(compare_row)
                compare_row_path = os.path.join(compare_output_dir, f"{len(compare_rows):03d}_{file_stem}_cfg{cfg_tag}_compare.png")
                compare_row.save(compare_row_path)
                cfg_tiles.append(image.convert("RGB").resize((compare_tile_size, compare_tile_size), Image.Resampling.LANCZOS))

            if len(cfg_tiles) > 1:
                cfg_sheet = Image.new("RGB", (compare_tile_size * len(cfg_tiles), compare_tile_size), (0, 0, 0))
                for idx, tile in enumerate(cfg_tiles):
                    cfg_sheet.paste(tile, (idx * compare_tile_size, 0))
                cfg_sheet.save(os.path.join(compare_output_dir, f"{file_stem}_cfg_sweep.png"))

            if validation_prompt_pair and validation_edit_prompt:
                prompt_pair_cfg_tag = str(validation_prompt_pair_cfg_scale).replace(".", "p").replace("-", "m")
                pair_tiles = []
                pair_rows = []
                for prompt_label, style_text in (
                    ("noedit", validation_noedit_prompt),
                    ("edit", validation_edit_prompt),
                ):
                    pair_prompt = make_prompt_variant(style_text)
                    image, alpha_image, rgba_image, joint_image = run_validation_generation(
                        pair_prompt,
                        validation_prompt_pair_cfg_scale,
                    )
                    if joint_canvas and joint_image is not None:
                        joint_image.save(
                            os.path.join(
                                prompt_pair_output_dir,
                                f"{file_stem}_{prompt_label}_cfg{prompt_pair_cfg_tag}_joint_canvas.png",
                            )
                        )
                    rgba_image.save(
                        os.path.join(
                            prompt_pair_output_dir,
                            f"{file_stem}_{prompt_label}_cfg{prompt_pair_cfg_tag}_rgba.png",
                        )
                    )
                    pair_row = _make_validation_compare_row(
                        rgb_image=image,
                        alpha_image=alpha_image,
                        rgba_image=rgba_image,
                        mask_image=val_mask_img,
                        tile_size=compare_tile_size,
                    )
                    pair_row.save(
                        os.path.join(
                            prompt_pair_output_dir,
                            f"{file_stem}_{prompt_label}_cfg{prompt_pair_cfg_tag}_compare.png",
                        )
                    )
                    pair_tiles.append(image.convert("RGB").resize((compare_tile_size, compare_tile_size), Image.Resampling.LANCZOS))
                    pair_rows.append(pair_row)

                if pair_tiles:
                    pair_sheet = Image.new("RGB", (compare_tile_size * len(pair_tiles), compare_tile_size), (0, 0, 0))
                    for idx, tile in enumerate(pair_tiles):
                        pair_sheet.paste(tile, (idx * compare_tile_size, 0))
                    pair_sheet.save(os.path.join(prompt_pair_output_dir, f"{file_stem}_prompt_pair_cfg{prompt_pair_cfg_tag}.png"))
                if pair_rows:
                    _save_validation_compare_sheet(
                        pair_rows,
                        os.path.join(prompt_pair_output_dir, f"{file_stem}_prompt_pair_compare_cfg{prompt_pair_cfg_tag}.png"),
                    )

    compare_sheet_path = os.path.join(compare_output_dir, f"validation_compare_step_{epoch}.png")
    if not _save_validation_compare_sheet(compare_rows, compare_sheet_path):
        logger.info("Validation comparison sheet skipped because rows are already saved separately or sheet is too large.")

    del pipeline
    free_memory()
    return []

def module_filter_fn(mod: torch.nn.Module, fqn: str):
    # don't convert the output module
    if fqn == "proj_out":
        return False
    # don't convert linear modules with weight dimensions not divisible by 16
    if isinstance(mod, torch.nn.Linear):
        if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
            return False
    return True
