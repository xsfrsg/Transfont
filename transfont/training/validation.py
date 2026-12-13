"""Training validation and preview sheets."""

import logging
import os
from contextlib import nullcontext
from pathlib import Path

import torch
from diffusers.training_utils import free_memory
from PIL import Image

from ..canvas import make_ref_quad_view, unpack_joint_canvas

logger = logging.getLogger(__name__)


def resize_for_sheet(image: Image.Image, tile_size: int, nearest: bool = False) -> Image.Image:
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    return image.resize((tile_size, tile_size), resample)


def checkerboard(size: tuple[int, int], block: int = 16) -> Image.Image:
    width, height = size
    board = Image.new("RGB", size, (210, 210, 210))
    light = Image.new("RGB", (block, block), (245, 245, 245))
    dark = Image.new("RGB", (block, block), (190, 190, 190))
    for y in range(0, height, block):
        for x in range(0, width, block):
            board.paste(light if ((x // block + y // block) % 2 == 0) else dark, (x, y))
    return board


def rgba_on_checkerboard(rgba_image: Image.Image) -> Image.Image:
    rgba = rgba_image.convert("RGBA")
    bg = checkerboard(rgba.size).convert("RGBA")
    return Image.alpha_composite(bg, rgba).convert("RGB")


def rgba_over_mask(rgba_image: Image.Image, mask_image: Image.Image) -> Image.Image:
    rgba = rgba_image.convert("RGBA")
    mask_l = mask_image.convert("L").resize(rgba.size, Image.Resampling.NEAREST)
    base = Image.new("RGBA", rgba.size, (16, 16, 16, 255))
    mask_tint = Image.new("RGBA", rgba.size, (255, 48, 48, 150))
    base = Image.composite(mask_tint, base, mask_l)
    return Image.alpha_composite(base, rgba).convert("RGB")


def make_preview_row(
    rgb_image: Image.Image,
    alpha_image: Image.Image,
    rgba_image: Image.Image,
    mask_image: Image.Image,
    tile_size: int = 256,
) -> Image.Image:
    tiles = (
        resize_for_sheet(rgb_image.convert("RGB"), tile_size),
        resize_for_sheet(alpha_image.convert("L"), tile_size).convert("RGB"),
        resize_for_sheet(rgba_on_checkerboard(rgba_image), tile_size),
        resize_for_sheet(mask_image.convert("L"), tile_size, nearest=True).convert("RGB"),
        resize_for_sheet(rgba_over_mask(rgba_image, mask_image), tile_size),
    )
    row = Image.new("RGB", (tile_size * len(tiles), tile_size), (0, 0, 0))
    for idx, tile in enumerate(tiles):
        row.paste(tile, (idx * tile_size, 0))
    return row


def save_contact_sheet(rows: list[Image.Image], path: Path, max_pixels: int = 25_000_000) -> bool:
    if not rows:
        return False
    width = max(row.width for row in rows)
    height = sum(row.height for row in rows)
    if width * height > max_pixels:
        return False
    sheet = Image.new("RGB", (width, height), (0, 0, 0))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    sheet.save(path)
    return True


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
    ref_name = getattr(args, "validation_ref_name", "bubble_rgba.png")
    validation_ref_path = _resolve_validation_ref_path(args, VAL_ROOT, ref_name)
    logger.info(f"Validation reference image: {validation_ref_path}")
    mask_ids = [25, *range(14, 25), *range(26, 32)]
    test_suite = []
    for index, mask_id in enumerate(mask_ids):
        if index < 2:
            shape = "a Chinese character with left and right components, asymmetrical typographic structure"
        elif index == 2:
            shape = "a semi-enclosed Chinese character, curved typographic structure with internal space"
        else:
            shape = "a complex Chinese character, dense typographic structure"
        test_suite.append({
            "category": "2_泛化测试_Generalization",
            "name": f"generalize_{index}" if index else "generalize_cross",
            "prompt": f"{shape}, {style_prompt}",
            "ref_path": validation_ref_path,
            "mask_path": os.path.join(VAL_ROOT, "generalization", "mask", f"{mask_id:06d}.png"),
        })
    validation_max_cases = int(getattr(args, "validation_max_cases", 0) or 0)
    if validation_max_cases > 0:
        original_count = len(test_suite)
        test_suite = test_suite[:validation_max_cases]
        logger.info(f"Validation case limit: using {len(test_suite)}/{original_count} cases.")

    generator = torch.Generator(device=accelerator.device).manual_seed(args.seed) if args.seed is not None else None
    autocast_ctx = torch.autocast(accelerator.device.type) if not is_final_validation else nullcontext()
    rgba_output_dir = os.path.join(epoch_save_dir, "rgba_png")
    preview_output_dir = os.path.join(epoch_save_dir, "previews")
    joint_canvas_output_dir = os.path.join(epoch_save_dir, "joint_canvas_png")
    validation_input_dir = os.path.join(epoch_save_dir, "validation_inputs")
    os.makedirs(rgba_output_dir, exist_ok=True)
    os.makedirs(preview_output_dir, exist_ok=True)
    os.makedirs(validation_input_dir, exist_ok=True)
    if joint_canvas:
        os.makedirs(joint_canvas_output_dir, exist_ok=True)
    preview_rows = []
    preview_tile_size = min(256, res)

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
                    val_ref_img = make_ref_quad_view(ref_rgba, res)
            else:
                val_ref_img = val_ref_pil.convert("RGB").resize((res, res))

            # 2. 处理 Font Mask 并 Patchify
            val_mask_pil = Image.open(test["mask_path"])
            if val_mask_pil.mode in ("P", "PA"):
                val_mask_pil = val_mask_pil.convert("RGBA")
            val_mask_img = val_mask_pil.convert("L").resize((res, res))
            val_mask_ref_img = val_mask_img.convert("RGB")
            file_stem = f"{test['category']}_{test['name']}"
            val_ref_img.save(os.path.join(validation_input_dir, f"{file_stem}_ref_condition.png"))
            val_mask_ref_img.save(os.path.join(validation_input_dir, f"{file_stem}_mask_ref_condition.png"))
            if generator is not None:
                generator.manual_seed(args.seed)
            with autocast_ctx:
                result = pipeline(
                    prompt=test["prompt"],
                    image=[val_ref_img, val_mask_ref_img],
                    height=res,
                    width=gen_width,
                    max_sequence_length=512,
                    num_inference_steps=28,
                    guidance_scale=3.5,
                    generator=generator,
                )
            image = result.images[0].convert("RGB")
            if joint_canvas:
                image.save(os.path.join(joint_canvas_output_dir, f"{file_stem}_cfg3p5_joint_canvas.png"))
                image, alpha_image, rgba_image = unpack_joint_canvas(image, res)
            else:
                alpha_image = Image.new("L", image.size, 255)
                rgba_image = image.convert("RGBA")
            rgba_image.save(os.path.join(rgba_output_dir, f"{file_stem}_cfg3p5_rgba.png"))
            preview_rows.append(make_preview_row(image, alpha_image, rgba_image, val_mask_img, preview_tile_size))

    preview_sheet_path = os.path.join(preview_output_dir, f"validation_preview_step_{epoch}.png")
    if not save_contact_sheet(preview_rows, preview_sheet_path):
        logger.info("Validation preview skipped (empty or too large).")

    del pipeline
    free_memory()
    return []
