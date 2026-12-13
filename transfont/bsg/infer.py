"""Generate stylized glyph masks with the official pipeline.

Run: python -m transfont.bsg.infer --help"""

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import torch

from ..shared.inference_utils import (
    add_inference_arguments,
    choose_device,
    choose_dtype,
    list_masks,
    load_inference_pipeline,
    prepare_glyph_mask,
    prepare_reference,
    parse_float_list,
    scale_tag as tag_scale,
    resolve_path,
    safe_name,
    resolve_inference_weights,
)


from .prompts import FLAME_EDIT_PROMPT, FLAME_NOEDIT_PROMPT


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stylize glyph masks with Boundary Stylization Guidance.")
    advanced = add_inference_arguments(parser, argv)
    advanced("--lora_adapter_name", default="flame_mask_cfg_lora")
    parser.add_argument("--ref_path", default=None)
    advanced("--dataset_name", default="")
    advanced("--dataset_root", default=str(Path(__file__).resolve().parents[2] / "data"))
    parser.add_argument("--output_dir", default="outputs/bsg_infer")
    advanced("--noedit_prompt", default=FLAME_NOEDIT_PROMPT)
    advanced("--edit_prompt", default=FLAME_EDIT_PROMPT)
    parser.add_argument("--scales", default="0,0.25,0.5,0.75,1,2,4")
    return resolve_inference_weights(parser, parser.parse_args(argv), "bsg")


def main(argv=None) -> None:
    args = parse_args(argv)
    base_dir = Path.cwd()
    checkpoint_dir = args.checkpoint_dir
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
    scales = parse_float_list(args.scales) or [0.0, 1.0, 2.0, 3.5, 5.0, 7.5]
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    base_seed = args.seed if args.seed >= 0 else random.SystemRandom().randint(0, 2**31 - 1)

    print(f"[info] Device: {device}, dtype: {dtype}")
    print(f"[info] Checkpoint: {checkpoint_dir}")
    print(f"[info] Reference: {ref_path}")
    print(f"[info] Selected masks: {len(masks)}")
    print(f"[info] Scales: {scales}")
    pipe = load_inference_pipeline(args, device, dtype)
    ref_img, ref_rgba = prepare_reference(ref_path, args.resolution, quad_view=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("composite_cfg", "inputs"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    ref_img.save(output_dir / "inputs" / "ref_condition.png")
    if ref_rgba is not None:
        ref_rgba.save(output_dir / "inputs" / "ref_source_rgba.png")

    use_autocast = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    autocast_ctx = torch.autocast(device_type=device.type, dtype=dtype) if use_autocast else nullcontext()

    if any(scale < 1 for scale in scales):
        # Klein disables CFG at scales <= 1. Interpolate text embeddings once per run.
        with torch.inference_mode():
            options = dict(device=device, max_sequence_length=args.max_sequence_length)
            noedit_embeds, _ = pipe.encode_prompt(prompt=args.noedit_prompt, **options)
            edit_embeds, _ = pipe.encode_prompt(prompt=args.edit_prompt, **options)

    for idx, mask in enumerate(masks):
        sample_seed = base_seed + idx * args.seed_stride
        mask_preview, mask_ref_img = prepare_glyph_mask(mask, args.resolution)
        stem = f"{idx + 1:03d}_{safe_name(mask.stem)}_seed{sample_seed}"
        mask_preview.save(output_dir / "inputs" / f"{stem}_mask.png")
        for scale in scales:
            if scale < 1:
                mode = "noedit-edit"
                mixed = noedit_embeds + scale * (edit_embeds - noedit_embeds)
                guidance = dict(prompt=None, prompt_embeds=mixed, guidance_scale=1.0)
            else:
                mode = "empty-edit"
                guidance = dict(prompt=args.edit_prompt, guidance_scale=scale)
            with torch.inference_mode(), autocast_ctx:
                result = pipe(
                    image=[ref_img, mask_ref_img],
                    height=args.resolution,
                    width=args.resolution,
                    max_sequence_length=args.max_sequence_length,
                    num_inference_steps=args.num_inference_steps,
                    generator=torch.Generator(device=device).manual_seed(sample_seed),
                    **guidance,
                )
            name = f"{stem}_cfg{tag_scale(scale)}_{mode}.png"
            result.images[0].convert("RGB").save(output_dir / "composite_cfg" / name)

    metadata = {
        "pretrained_model_name_or_path": args.pretrained_model_name_or_path,
        "checkpoint_dir": str(checkpoint_dir),
        "ref_path": str(ref_path),
        "mask_dir": str(mask_dir) if mask_dir else None,
        "mask_path": str(mask_path) if mask_path else None,
        "scales": scales,
        "base_seed": base_seed,
        "seed_stride": args.seed_stride,
        "noedit_prompt": args.noedit_prompt,
        "edit_prompt": args.edit_prompt,
        "count": len(masks),
    }
    (output_dir / "infer_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] BSG outputs: {output_dir}")


if __name__ == "__main__":
    main()
