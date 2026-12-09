"""Batch RGBA inference with the official Diffusers pipeline.

Run: python -m training_inference.rgba.infer --help
"""

import argparse
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import torch
from PIL import Image

from ..shared.run_paths import lora_path, model_path
from ..shared.flux_backend import load_pipeline
from ..shared.joint_canvas import unpack_joint_canvas
from ..shared.inference_utils import (
    choose_device,
    choose_dtype,
    list_masks,
    load_lora_adapter,
    load_prompt,
    make_compare_row,
    make_glyph_contour_ref_image,
    parse_float_list,
    prepare_glyph_mask,
    prepare_ref_image,
    resolve_path,
    safe_name,
    save_contact_sheet,
    save_scale_sheet,
    scale_tag,
    set_lora_adapters,
)

from .prompts import DEFAULT_PROMPT


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch inference for the current joint RGB-alpha LoRA experiment.")
    parser.add_argument("--config", type=Path, help="Weight settings INI file. Defaults to weights.ini.")
    parser.add_argument("--pretrained_model_name_or_path")
    parser.add_argument("--checkpoint_dir", type=Path)
    parser.add_argument("--lora_weight_name", default="pytorch_lora_weights.safetensors")
    parser.add_argument("--lora_adapter_name", default="bubble_lora")
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument("--skip_lora", type=int, default=0, help="If 1, run the base model without loading LoRA weights.")
    parser.add_argument("--extra_lora_dir", default=None, help="Optional second LoRA directory or weight file to blend.")
    parser.add_argument("--extra_lora_weight_name", default="pytorch_lora_weights.safetensors")
    parser.add_argument("--extra_lora_adapter_name", default="extra_lora")
    parser.add_argument("--extra_lora_scale", type=float, default=0.0)
    parser.add_argument("--mask_dir", default=str(Path(__file__).resolve().parents[2] / "data/masks"))
    parser.add_argument("--mask_path", default=None)
    parser.add_argument("--mask_keys", default=None, help="Comma-separated filename fragments, e.g. 000014,000018.")
    parser.add_argument("--ref_path", default=str(Path(__file__).resolve().parents[2] / "data/references/bubble.png"))
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompt_file", default=None)
    parser.add_argument("--output_dir", default="infer_outputs/checkpoint-3000")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--guidance_scales", default=None, help="Optional comma-separated CFG sweep, e.g. 0,0.5,1,2,4.")
    parser.add_argument("--seed", type=int, default=-1, help="-1 draws a fresh random base seed for this batch.")
    parser.add_argument("--seed_stride", type=int, default=1009, help="Add this value per mask index. 0 keeps the same seed.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--joint_rgb_alpha_canvas", type=int, default=1)
    parser.add_argument("--joint_single_mask_ref", type=int, default=1)
    parser.add_argument("--ref_quad_view", type=int, default=1)
    parser.add_argument("--ref_guide_mode", type=str, default="full", choices=["full"])
    parser.add_argument("--use_glyph_contour_ref_condition", type=int, default=0)
    parser.add_argument("--glyph_contour_ref_kernel", type=int, default=9)
    parser.add_argument("--glyph_contour_ref_blur", type=float, default=0.8)
    parser.add_argument("--save_inputs", type=int, default=1)
    parser.add_argument("--compare_tile_size", type=int, default=256)
    parser.add_argument("--max_sheet_pixels", type=int, default=25_000_000)
    args = parser.parse_args(argv)
    args.pretrained_model_name_or_path = model_path(parser, args.pretrained_model_name_or_path, args.config)
    if not args.skip_lora:
        args.checkpoint_dir = lora_path(parser, args.checkpoint_dir, "rgba", args.config, args.lora_weight_name)
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    base_dir = Path.cwd()
    checkpoint_dir = args.checkpoint_dir
    extra_lora_dir = resolve_path(args.extra_lora_dir, base_dir)
    mask_dir = resolve_path(args.mask_dir, base_dir)
    mask_path = resolve_path(args.mask_path, base_dir)
    ref_path = resolve_path(args.ref_path, base_dir)
    output_dir = resolve_path(args.output_dir, base_dir)
    if ref_path is None or output_dir is None:
        raise ValueError("ref_path and output_dir are required.")

    mask_keys = [part.strip() for part in args.mask_keys.split(",") if part.strip()] if args.mask_keys else None
    masks = list_masks(mask_dir, mask_path, mask_keys, args.limit)
    prompt = load_prompt(args, base_dir)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)

    print(f"[info] Device: {device}, dtype: {dtype}")
    print(f"[info] Checkpoint: {checkpoint_dir}")
    print(f"[info] Reference: {ref_path}")
    print(f"[info] Selected masks: {len(masks)}")
    base_seed = args.seed if args.seed >= 0 else random.SystemRandom().randint(0, 2**31 - 1)
    print(f"[info] Prompt: {prompt}")
    print(f"[info] Base seed: {base_seed}, seed stride: {args.seed_stride}")
    guidance_scales = parse_float_list(args.guidance_scales) or [args.guidance_scale]
    print(f"[info] Guidance scales: {guidance_scales}")

    pipe = load_pipeline(args.pretrained_model_name_or_path, dtype)

    if args.skip_lora:
        print("[info] LoRA loading skipped; running base model only.")
    else:
        adapter_names = [args.lora_adapter_name]
        adapter_scales = [args.lora_scale]
        load_lora_adapter(pipe, checkpoint_dir, args.lora_weight_name, args.lora_adapter_name)
        if extra_lora_dir is not None and args.extra_lora_scale != 0:
            load_lora_adapter(pipe, extra_lora_dir, args.extra_lora_weight_name, args.extra_lora_adapter_name)
            adapter_names.append(args.extra_lora_adapter_name)
            adapter_scales.append(args.extra_lora_scale)
        elif extra_lora_dir is not None:
            print(f"[info] extra_lora_dir was provided but extra_lora_scale is 0; skipped: {extra_lora_dir}")
        set_lora_adapters(pipe, adapter_names, adapter_scales)
    pipe = pipe.to(device=device, dtype=dtype)
    pipe.set_progress_bar_config(disable=False)

    ref_img, ref_rgba = prepare_ref_image(
        ref_path=ref_path,
        resolution=args.resolution,
        device=device,
        dtype=dtype,
        joint_rgb_alpha_canvas=bool(args.joint_rgb_alpha_canvas),
        ref_quad_view=bool(args.ref_quad_view),
        ref_guide_mode=args.ref_guide_mode,
    )

    rgba_dir = output_dir / "rgba_png"
    rgb_dir = output_dir / "rgb_png"
    alpha_dir = output_dir / "alpha_png"
    joint_canvas_dir = output_dir / "joint_canvas_png"
    compare_dir = output_dir / "comparison_grid"
    input_dir = output_dir / "inputs"
    for path in (rgba_dir, rgb_dir, alpha_dir, joint_canvas_dir, compare_dir):
        path.mkdir(parents=True, exist_ok=True)
    if args.save_inputs:
        input_dir.mkdir(parents=True, exist_ok=True)
        ref_img.save(input_dir / "ref_black_composite.png")
        if ref_rgba is not None:
            ref_rgba.save(input_dir / "ref_rgba_source.png")

    rows = []
    use_autocast = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    autocast_ctx = torch.autocast(device_type=device.type, dtype=dtype) if use_autocast else nullcontext()

    for idx, mask in enumerate(masks):
        sample_seed = base_seed + idx * args.seed_stride
        mask_preview, mask_ref_img = prepare_glyph_mask(
            mask, args.resolution, args.joint_rgb_alpha_canvas, args.joint_single_mask_ref,
        )
        glyph_contour_ref_img = None
        if args.use_glyph_contour_ref_condition:
            glyph_contour_ref_img = make_glyph_contour_ref_image(
                mask_ref_img.convert("L"),
                kernel=args.glyph_contour_ref_kernel,
                blur=args.glyph_contour_ref_blur,
            )
        stem = f"{idx + 1:03d}_{safe_name(mask.stem)}_seed{sample_seed}"
        sweep_tiles = []
        condition_images = [ref_img, mask_ref_img]
        if glyph_contour_ref_img is not None:
            condition_images.append(glyph_contour_ref_img)
        if args.save_inputs:
            mask_preview.save(input_dir / f"{stem}_mask_source.png")
            mask_ref_img.save(input_dir / f"{stem}_mask_ref_condition.png")
            if glyph_contour_ref_img is not None:
                glyph_contour_ref_img.save(input_dir / f"{stem}_glyph_contour_ref_condition.png")

        for guidance_scale in guidance_scales:
            tag = scale_tag(guidance_scale)
            name_stem = stem if len(guidance_scales) == 1 else f"{stem}_cfg{tag}"
            generator = torch.Generator(device=device).manual_seed(sample_seed)
            with torch.inference_mode(), autocast_ctx:
                result = pipe(
                    prompt=prompt,
                    image=condition_images,
                    height=args.resolution,
                    width=args.resolution * 2 if args.joint_rgb_alpha_canvas else args.resolution,
                    max_sequence_length=args.max_sequence_length,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                )

            if args.joint_rgb_alpha_canvas:
                joint_image = result.images[0].convert("RGB")
                rgb_image, alpha_image, rgba_image = unpack_joint_canvas(joint_image, args.resolution)
                joint_image.save(joint_canvas_dir / f"{name_stem}_joint_canvas.png")
                rgb_image.save(rgb_dir / f"{name_stem}_rgb.png")
                alpha_image.save(alpha_dir / f"{name_stem}_alpha.png")
                rgba_image.save(rgba_dir / f"{name_stem}_rgba.png")
            else:
                rgb_image = result.images[0].convert("RGB")
                rgb_image.save(rgb_dir / f"{name_stem}_rgb.png")
                alpha_image = Image.new("L", rgb_image.size, 255)
                rgba_image = rgb_image.convert("RGBA")
                rgba_image.save(rgba_dir / f"{name_stem}_rgba.png")

            row = make_compare_row(rgb_image, alpha_image, rgba_image, mask_preview, min(args.compare_tile_size, args.resolution))
            row.save(compare_dir / f"{name_stem}_compare.png")
            rows.append(row)
            sweep_tiles.append((f"cfg {guidance_scale:g}", rgb_image))

        if len(sweep_tiles) > 1:
            save_scale_sheet(
                sweep_tiles,
                compare_dir / f"{stem}_cfg_sweep.png",
                min(args.compare_tile_size, args.resolution),
            )
        if args.save_inputs:
            mask_preview.save(input_dir / f"{stem}_mask.png")
        print(f"[done] {idx + 1}/{len(masks)} saved: {stem}")

    save_contact_sheet(rows, compare_dir / "validation_compare_batch.png", args.max_sheet_pixels)
    metadata = {
        "pretrained_model_name_or_path": args.pretrained_model_name_or_path,
        "checkpoint_dir": str(checkpoint_dir),
        "lora_weight_name": args.lora_weight_name,
        "lora_adapter_name": args.lora_adapter_name,
        "lora_scale": args.lora_scale,
        "skip_lora": bool(args.skip_lora),
        "extra_lora_dir": str(extra_lora_dir) if extra_lora_dir else None,
        "extra_lora_weight_name": args.extra_lora_weight_name,
        "extra_lora_adapter_name": args.extra_lora_adapter_name,
        "extra_lora_scale": args.extra_lora_scale,
        "mask_dir": str(mask_dir) if mask_dir else None,
        "mask_path": str(mask_path) if mask_path else None,
        "mask_keys": mask_keys,
        "ref_path": str(ref_path),
        "prompt": prompt,
        "resolution": args.resolution,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "guidance_scales": guidance_scales,
        "seed_arg": args.seed,
        "base_seed": base_seed,
        "seed_stride": args.seed_stride,
        "joint_rgb_alpha_canvas": bool(args.joint_rgb_alpha_canvas),
        "joint_single_mask_ref": bool(args.joint_single_mask_ref),
        "ref_quad_view": bool(args.ref_quad_view),
        "ref_guide_mode": args.ref_guide_mode,
        "use_glyph_contour_ref_condition": bool(args.use_glyph_contour_ref_condition),
        "glyph_contour_ref_kernel": args.glyph_contour_ref_kernel,
        "glyph_contour_ref_blur": args.glyph_contour_ref_blur,
        "count": len(masks),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "infer_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Batch inference outputs: {output_dir}")


if __name__ == "__main__":
    main()
