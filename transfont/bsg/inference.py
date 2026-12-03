import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from flux_backend import Flux2KleinPipeline, condition_kwargs, load_pipeline
from joint_canvas import unpack_joint_canvas
from core.inference import (
    choose_device,
    choose_dtype,
    list_masks,
    load_lora_adapter,
    load_module_state,
    make_compare_row,
    make_mask_tensor,
    prepare_ref_image,
    resize_for_sheet,
    resolve_path,
    safe_name,
    save_contact_sheet,
    set_lora_adapters,
)


FLAME_NOEDIT_PROMPT = (
    "Output a clean black-and-white glyph core mask. Preserve the exact clean core shape "
    "from reference image 2. Do not add flame tongues, glow, holes, wisps, deformation, or stylization."
)

FLAME_EDIT_PROMPT = (
    "Output a flame-stylized black-and-white glyph mask. Preserve readability while adding "
    "irregular flame tongues, torn edges, holes, and upward deformation."
)


def parse_scales(value: str) -> list[float]:
    scales = []
    for item in value.split(","):
        item = item.strip()
        if item:
            scales.append(float(item))
    return scales or [0.0, 1.0, 2.0, 3.5, 5.0, 7.5]


def tag_scale(scale: float) -> str:
    return f"{scale:.3f}".replace("-", "m").replace(".", "p")


def add_label(tile: Image.Image, text: str) -> Image.Image:
    tile = tile.convert("RGB")
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, tile.width, 24), fill=(0, 0, 0))
    draw.text((6, 5), text, fill=(255, 255, 255))
    return tile


def save_scale_sheet(images: list[tuple[str, Image.Image]], path: Path, tile_size: int) -> None:
    if not images:
        return
    sheet = Image.new("RGB", (tile_size * len(images), tile_size), (0, 0, 0))
    for idx, (label, image) in enumerate(images):
        tile = resize_for_sheet(image.convert("RGB"), tile_size)
        sheet.paste(add_label(tile, label), (idx * tile_size, 0))
    sheet.save(path)


def encode_prompt(pipe: Flux2KleinPipeline, prompt: str, device: torch.device, max_sequence_length: int):
    embeds, _ = pipe.encode_prompt(
        prompt=prompt,
        device=device,
        max_sequence_length=max_sequence_length,
    )
    return embeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare mask CFG inference modes on the same masks and seeds.")
    parser.add_argument("--pretrained_model_name_or_path", default=str(Path(__file__).resolve().parents[2] / "weights/FLUX.2-klein-base-4B"))
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--lora_weight_name", default="pytorch_lora_weights.safetensors")
    parser.add_argument("--lora_adapter_name", default="flame_mask_cfg_lora")
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument("--extra_lora_dir", default=None)
    parser.add_argument("--extra_lora_weight_name", default="pytorch_lora_weights.safetensors")
    parser.add_argument("--extra_lora_adapter_name", default="extra_lora")
    parser.add_argument("--extra_lora_scale", type=float, default=0.0)
    parser.add_argument("--mask_dir", default=str(Path(__file__).resolve().parents[2] / "data/masks"))
    parser.add_argument("--mask_path", default=None)
    parser.add_argument("--mask_keys", default=None)
    parser.add_argument("--ref_path", default=None)
    parser.add_argument("--dataset_name", default="")
    parser.add_argument("--dataset_root", default=str(Path(__file__).resolve().parents[2] / "data"))
    parser.add_argument("--output_dir", default="infer_outputs/mask_cfg_compare")
    parser.add_argument("--noedit_prompt", default=FLAME_NOEDIT_PROMPT)
    parser.add_argument("--edit_prompt", default=FLAME_EDIT_PROMPT)
    parser.add_argument("--scales", default="0,1,2,3.5,5,7.5,10,16,32")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--seed_stride", type=int, default=1009)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--joint_rgb_alpha_canvas", type=int, default=0)
    parser.add_argument("--joint_single_mask_ref", type=int, default=1)
    parser.add_argument("--ref_quad_view", type=int, default=0)
    parser.add_argument("--ref_guide_mode", choices=["full", "no_green"], default="full")
    parser.add_argument("--use_font_mask_adapter", type=int, default=0)
    parser.add_argument("--run_empty_to_edit", type=int, default=0)
    parser.add_argument(
        "--run_composite_cfg",
        type=int,
        default=1,
        help="If 1, run a single segmented CFG sweep: scales below switch use noedit/edit embedding mix; scales at or above switch use empty/edit CFG.",
    )
    parser.add_argument("--composite_switch_scale", type=float, default=1.0)
    parser.add_argument("--compare_tile_size", type=int, default=192)
    parser.add_argument("--max_sheet_pixels", type=int, default=40_000_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    checkpoint_dir = resolve_path(args.checkpoint_dir, base_dir)
    extra_lora_dir = resolve_path(args.extra_lora_dir, base_dir)
    mask_dir = resolve_path(args.mask_dir, base_dir)
    mask_path = resolve_path(args.mask_path, base_dir)
    output_dir = resolve_path(args.output_dir, base_dir)
    if checkpoint_dir is None or output_dir is None:
        raise ValueError("checkpoint_dir and output_dir are required.")

    dataset_dir = None
    if args.dataset_name:
        dataset_candidate = Path(args.dataset_name)
        dataset_dir = dataset_candidate if dataset_candidate.is_absolute() else Path(args.dataset_root) / args.dataset_name

    ref_path = resolve_path(args.ref_path, base_dir)
    if ref_path is None and dataset_dir is not None:
        for name in ("global_ref_rgba.png", "global_ref.png"):
            candidate = dataset_dir / "ref" / name
            if candidate.exists():
                ref_path = candidate
                break
    if ref_path is None:
        raise ValueError("Set --ref_path or --dataset_name with ref/global_ref(.png).")

    mask_keys = [part.strip() for part in args.mask_keys.split(",") if part.strip()] if args.mask_keys else None
    masks = list_masks(mask_dir, mask_path, mask_keys, args.limit)
    scales = parse_scales(args.scales)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    base_seed = args.seed if args.seed >= 0 else random.SystemRandom().randint(0, 2**31 - 1)

    print(f"[info] Device: {device}, dtype: {dtype}")
    print(f"[info] Checkpoint: {checkpoint_dir}")
    print(f"[info] Reference: {ref_path}")
    print(f"[info] Selected masks: {len(masks)}")
    print(f"[info] Scales: {scales}")
    print(f"[info] Run empty->edit CFG: {bool(args.run_empty_to_edit)}")
    print(
        f"[info] Run composite CFG: {bool(args.run_composite_cfg)} "
        f"(noedit/edit mix for scale < {args.composite_switch_scale:g}; empty/edit CFG for scale >= {args.composite_switch_scale:g})"
    )
    print(f"[info] Base seed: {base_seed}, seed stride: {args.seed_stride}")
    print(f"[info] No-edit prompt: {args.noedit_prompt}")
    print(f"[info] Edit prompt: {args.edit_prompt}")

    pipe = load_pipeline(args.pretrained_model_name_or_path, dtype, extended=bool(args.use_font_mask_adapter))

    adapter_names = [args.lora_adapter_name]
    adapter_scales = [args.lora_scale]
    load_lora_adapter(pipe, checkpoint_dir, args.lora_weight_name, args.lora_adapter_name)
    if extra_lora_dir is not None and args.extra_lora_scale != 0:
        load_lora_adapter(pipe, extra_lora_dir, args.extra_lora_weight_name, args.extra_lora_adapter_name)
        adapter_names.append(args.extra_lora_adapter_name)
        adapter_scales.append(args.extra_lora_scale)
    set_lora_adapters(pipe, adapter_names, adapter_scales)
    sidecar_dir = checkpoint_dir.parent if checkpoint_dir.is_file() else checkpoint_dir
    if args.use_font_mask_adapter:
        load_module_state(pipe.transformer.font_gate_fc, sidecar_dir / "font_gate_fc.bin", "font_gate_fc")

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

    output_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("composite_cfg", "empty_to_edit_cfg", "noedit_to_edit_mix", "comparison_grid", "inputs"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    ref_img.save(output_dir / "inputs" / "ref_condition.png")
    if ref_rgba is not None:
        ref_rgba.save(output_dir / "inputs" / "ref_source_rgba.png")

    use_autocast = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    autocast_ctx = torch.autocast(device_type=device.type, dtype=dtype) if use_autocast else nullcontext()

    noedit_embeds = encode_prompt(pipe, args.noedit_prompt, device, args.max_sequence_length)
    edit_embeds = encode_prompt(pipe, args.edit_prompt, device, args.max_sequence_length)

    all_compare_rows = []
    gen_width = args.resolution * 2 if args.joint_rgb_alpha_canvas else args.resolution
    tile_size = min(args.compare_tile_size, args.resolution)

    def unpack_result(result):
        if args.joint_rgb_alpha_canvas:
            joint_image = result.images[0].convert("RGB")
            rgb_image, alpha_image, rgba_image = unpack_joint_canvas(joint_image, args.resolution)
            return rgb_image, alpha_image, rgba_image, joint_image
        rgb_image = result.images[0].convert("RGB")
        alpha_image = Image.new("L", rgb_image.size, 255)
        rgba_image = rgb_image.convert("RGBA")
        return rgb_image, alpha_image, rgba_image, None

    for idx, mask in enumerate(masks):
        sample_seed = base_seed + idx * args.seed_stride
        packed_font_mask, _, mask_preview, mask_ref_img = make_mask_tensor(
            mask,
            args.resolution,
            device,
            dtype,
            joint_rgb_alpha_canvas=bool(args.joint_rgb_alpha_canvas),
            joint_single_mask_ref=bool(args.joint_single_mask_ref),
            use_font_mask_adapter=bool(args.use_font_mask_adapter),
        )
        stem = f"{idx + 1:03d}_{safe_name(mask.stem)}_seed{sample_seed}"
        mask_preview.save(output_dir / "inputs" / f"{stem}_mask.png")

        empty_tiles = []
        noedit_tiles = []
        composite_tiles = []
        for scale in scales:
            scale_tag = tag_scale(scale)
            mix_rgb = None
            legacy_rgb = None

            need_mix = (not args.run_composite_cfg) or scale < args.composite_switch_scale
            need_empty = bool(args.run_empty_to_edit) or (bool(args.run_composite_cfg) and scale >= args.composite_switch_scale)

            if need_mix:
                mixed_embeds = noedit_embeds + float(scale) * (edit_embeds - noedit_embeds)
                mix_generator = torch.Generator(device=device).manual_seed(sample_seed)
                with torch.inference_mode(), autocast_ctx:
                    mix_result = pipe(
                        prompt=None,
                        prompt_embeds=mixed_embeds,
                        image=[ref_img, mask_ref_img],
                        height=args.resolution,
                        width=gen_width,
                        max_sequence_length=args.max_sequence_length,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=1.0,
                        generator=mix_generator,
                        **condition_kwargs(font_mask=packed_font_mask),
                    )
                mix_rgb, mix_alpha, mix_rgba, mix_joint = unpack_result(mix_result)
                mix_rgb.save(output_dir / "noedit_to_edit_mix" / f"{stem}_mix{scale_tag}.png")
                if mix_joint is not None:
                    mix_joint.save(output_dir / "noedit_to_edit_mix" / f"{stem}_mix{scale_tag}_joint.png")
                noedit_tiles.append((f"noedit mix {scale}", mix_rgb))

            if need_empty:
                legacy_generator = torch.Generator(device=device).manual_seed(sample_seed)
                with torch.inference_mode(), autocast_ctx:
                    legacy_result = pipe(
                        prompt=args.edit_prompt,
                        image=[ref_img, mask_ref_img],
                        height=args.resolution,
                        width=gen_width,
                        max_sequence_length=args.max_sequence_length,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=scale,
                        generator=legacy_generator,
                        **condition_kwargs(font_mask=packed_font_mask),
                    )
                legacy_rgb, legacy_alpha, legacy_rgba, legacy_joint = unpack_result(legacy_result)
                legacy_rgb.save(output_dir / "empty_to_edit_cfg" / f"{stem}_cfg{scale_tag}.png")
                if legacy_joint is not None:
                    legacy_joint.save(output_dir / "empty_to_edit_cfg" / f"{stem}_cfg{scale_tag}_joint.png")
                empty_tiles.append((f"empty cfg {scale}", legacy_rgb))

                if mix_rgb is not None:
                    pair_sheet = Image.new("RGB", (tile_size * 2, tile_size), (0, 0, 0))
                    pair_sheet.paste(add_label(resize_for_sheet(legacy_rgb, tile_size), f"empty cfg {scale}"), (0, 0))
                    pair_sheet.paste(add_label(resize_for_sheet(mix_rgb, tile_size), f"noedit mix {scale}"), (tile_size, 0))
                    pair_sheet.save(output_dir / "comparison_grid" / f"{stem}_scale{scale_tag}_pair.png")

            if args.run_composite_cfg:
                if scale < args.composite_switch_scale:
                    composite_rgb = mix_rgb
                    composite_mode = "noedit-edit"
                else:
                    composite_rgb = legacy_rgb
                    composite_mode = "empty-edit"
                if composite_rgb is None:
                    raise RuntimeError(f"Composite CFG did not generate an image for scale={scale}.")
                composite_rgb.save(output_dir / "composite_cfg" / f"{stem}_cfg{scale_tag}_{composite_mode}.png")
                composite_tiles.append((f"{scale:g} {composite_mode}", composite_rgb))

        if args.run_empty_to_edit:
            save_scale_sheet(empty_tiles, output_dir / "comparison_grid" / f"{stem}_empty_to_edit_cfg_sweep.png", tile_size)
        if noedit_tiles:
            save_scale_sheet(noedit_tiles, output_dir / "comparison_grid" / f"{stem}_noedit_to_edit_mix_sweep.png", tile_size)
        if composite_tiles:
            save_scale_sheet(composite_tiles, output_dir / "comparison_grid" / f"{stem}_composite_cfg_sweep.png", tile_size)

        quick_source_tiles = composite_tiles or noedit_tiles or empty_tiles
        endpoint_row = make_compare_row(
            rgb_image=quick_source_tiles[min(1, len(quick_source_tiles) - 1)][1],
            alpha_image=Image.new("L", (args.resolution, args.resolution), 255),
            rgba_image=quick_source_tiles[min(1, len(quick_source_tiles) - 1)][1].convert("RGBA"),
            mask_image=mask_preview,
            tile_size=tile_size,
        )
        endpoint_row.save(output_dir / "comparison_grid" / f"{stem}_quick_compare.png")
        all_compare_rows.append(endpoint_row)
        print(f"[done] {idx + 1}/{len(masks)} saved: {stem}")

    save_contact_sheet(all_compare_rows, output_dir / "comparison_grid" / "quick_compare_batch.png", args.max_sheet_pixels)
    metadata = {
        "pretrained_model_name_or_path": args.pretrained_model_name_or_path,
        "checkpoint_dir": str(checkpoint_dir),
        "ref_path": str(ref_path),
        "mask_dir": str(mask_dir) if mask_dir else None,
        "mask_path": str(mask_path) if mask_path else None,
        "scales": scales,
        "seed_arg": args.seed,
        "base_seed": base_seed,
        "seed_stride": args.seed_stride,
        "run_empty_to_edit": bool(args.run_empty_to_edit),
        "run_composite_cfg": bool(args.run_composite_cfg),
        "composite_switch_scale": args.composite_switch_scale,
        "noedit_prompt": args.noedit_prompt,
        "edit_prompt": args.edit_prompt,
        "modes": {
            "empty_to_edit_cfg": "Pipeline CFG: positive prompt is edit_prompt; negative prompt is the pipeline default empty prompt when guidance_scale > 1.",
            "noedit_to_edit_mix": "Prompt embedding mix: noedit + scale * (edit - noedit), generated with guidance_scale=1.",
            "composite_cfg": "Segmented sweep: scale < composite_switch_scale uses noedit/edit embedding mix; scale >= composite_switch_scale uses empty/edit pipeline CFG.",
        },
    }
    (output_dir / "infer_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Compare outputs: {output_dir}")


if __name__ == "__main__":
    main()
