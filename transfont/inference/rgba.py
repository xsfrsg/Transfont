"""Batch RGBA inference with the official Diffusers pipeline.

Run: python -m transfont.inference.rgba --help
"""

import argparse
import json
from pathlib import Path

import torch

from ..canvas import unpack_joint_canvas
from .pipeline import (
    add_inference_arguments,
    select_masks,
    setup_pipeline,
    load_prompt,
    prepare_glyph_mask,
    prepare_reference,
    resolve_path,
    safe_name,
    resolve_inference_weights,
)

from ..prompts import DEFAULT_PROMPT


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate transparent glyphs from a reference and masks.")
    advanced = add_inference_arguments(parser, argv)
    advanced("--lora_adapter_name", default="bubble_lora")
    parser.add_argument("--ref_path", default=str(Path(__file__).resolve().parents[2] / "data/references/bubble.png"))
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    advanced("--prompt_file", default=None)
    parser.add_argument("--output_dir", default="outputs/rgba_infer")
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    advanced("--save_inputs", type=int, default=1)
    return resolve_inference_weights(parser, parser.parse_args(argv), "rgba")


def main(argv=None) -> None:
    args = parse_args(argv)
    base_dir = Path.cwd()
    checkpoint_dir = args.checkpoint_dir
    ref_path = resolve_path(args.ref_path, base_dir)
    output_dir = resolve_path(args.output_dir, base_dir)
    if ref_path is None or output_dir is None:
        raise ValueError("ref_path and output_dir are required.")

    masks, source, mask_keys = select_masks(args, base_dir)
    prompt = load_prompt(args, base_dir)

    print(f"[info] Checkpoint: {checkpoint_dir}")
    print(f"[info] Reference: {ref_path}")
    print(f"[info] Selected masks: {len(masks)}")
    print(f"[info] Prompt: {prompt}")
    pipe, device, base_seed, autocast_ctx = setup_pipeline(args)
    print(f"[info] Base seed: {base_seed}, seed stride: {args.seed_stride}")
    ref_img, ref_rgba = prepare_reference(ref_path, args.resolution, quad_view=True)

    rgba_dir = output_dir / "rgba_png"
    rgb_dir = output_dir / "rgb_png"
    alpha_dir = output_dir / "alpha_png"
    joint_canvas_dir = output_dir / "joint_canvas_png"
    input_dir = output_dir / "inputs"
    for path in (rgba_dir, rgb_dir, alpha_dir, joint_canvas_dir):
        path.mkdir(parents=True, exist_ok=True)
    if args.save_inputs:
        input_dir.mkdir(parents=True, exist_ok=True)
        ref_img.save(input_dir / "ref_black_composite.png")
        if ref_rgba is not None:
            ref_rgba.save(input_dir / "ref_rgba_source.png")

    for idx, mask in enumerate(masks):
        sample_seed = base_seed + idx * args.seed_stride
        mask_preview, mask_ref_img = prepare_glyph_mask(mask, args.resolution)
        stem = f"{idx + 1:03d}_{safe_name(mask.stem)}_seed{sample_seed}"
        if args.save_inputs:
            mask_preview.save(input_dir / f"{stem}_mask.png")
        with torch.inference_mode(), autocast_ctx:
            result = pipe(
                prompt=prompt,
                image=[ref_img, mask_ref_img],
                height=args.resolution,
                width=2 * args.resolution,
                max_sequence_length=args.max_sequence_length,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                generator=torch.Generator(device=device).manual_seed(sample_seed),
            )
        joint_image = result.images[0].convert("RGB")
        rgb_image, alpha_image, rgba_image = unpack_joint_canvas(joint_image, args.resolution)
        joint_image.save(joint_canvas_dir / f"{stem}_joint_canvas.png")
        rgb_image.save(rgb_dir / f"{stem}_rgb.png")
        alpha_image.save(alpha_dir / f"{stem}_alpha.png")
        rgba_image.save(rgba_dir / f"{stem}_rgba.png")

    metadata = {
        "pretrained_model_name_or_path": args.pretrained_model_name_or_path,
        "checkpoint_dir": str(checkpoint_dir),
        "lora_weight_name": args.lora_weight_name,
        "lora_adapter_name": args.lora_adapter_name,
        "lora_scale": args.lora_scale,
        **source,
        "mask_keys": mask_keys,
        "ref_path": str(ref_path),
        "prompt": prompt,
        "resolution": args.resolution,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "seed_arg": args.seed,
        "base_seed": base_seed,
        "seed_stride": args.seed_stride,
        "count": len(masks),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "infer_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Batch inference outputs: {output_dir}")


if __name__ == "__main__":
    main()
