"""Run BSG, RGBA generation, or both stages on a glyph mask or folder."""

import argparse
import math
import sys
from pathlib import Path

# Allow direct execution from a source checkout.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transfont.prompts import BSG_PROMPTS
from transfont.config import advanced_options, DATA, OUTPUTS, check_empty_output, lora_path, model_path, size_arg


def reference_path(parser, value, task):
    path = value or DATA / task / "ref" / "global_ref_rgba.png"
    if not path.is_file():
        option = "--bsg-reference" if task == "bsg" else "--reference"
        parser.error(f"Missing reference image: {path}; set {option} or prepare the dataset.")
    return path.resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    advanced = advanced_options(parser, argv)
    parser.add_argument("task", choices=("rgba", "bsg", "full"))
    parser.add_argument("--config", type=Path, help="Weight settings INI file. Defaults to weights.ini.")
    parser.add_argument("--model", help="Diffusers model directory or Hugging Face ID.")
    masks = parser.add_mutually_exclusive_group(required=True)
    masks.add_argument("--mask", type=Path, help="Single glyph mask.")
    masks.add_argument("--mask-dir", type=Path, help="Directory of glyph masks.")
    parser.add_argument("--reference", type=Path, help="RGBA material reference.")
    parser.add_argument("--bsg-reference", type=Path, help="BSG style mask reference.")
    parser.add_argument("--lora", type=Path, help="RGBA LoRA file or checkpoint directory.")
    parser.add_argument("--bsg-lora", type=Path, help="BSG LoRA file or checkpoint directory.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resolution", type=size_arg, default=1024)
    parser.add_argument("--steps", type=int, default=28, help="Denoising steps per stage.")
    parser.add_argument("--bsg-material", choices=BSG_PROMPTS, help="Prompt preset only. Supply the matching BSG LoRA.")
    parser.add_argument("--bsg-strength", type=float, default=0.65)
    advanced("--guidance", type=float, default=3.5, help="RGBA guidance scale.")
    advanced("--prompt", help="Override the RGBA text prompt.")
    advanced("--bsg-noedit-prompt")
    advanced("--bsg-edit-prompt")
    parser.add_argument("--seed", type=int, default=42)
    advanced("--device", default="auto")
    advanced("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    args = parser.parse_args(argv)
    if args.task == "rgba" and args.bsg_material:
        parser.error("--bsg-material requires bsg or full.")
    if args.mask and not args.mask.is_file():
        parser.error(f"Mask file not found: {args.mask}")
    if args.mask_dir and not args.mask_dir.is_dir():
        parser.error(f"Mask directory not found: {args.mask_dir}")
    if args.steps < 1 or not math.isfinite(args.bsg_strength) or args.bsg_strength < 0:
        parser.error("Use positive --steps and nonnegative --bsg-strength.")
    model = model_path(parser, args.model, args.config)
    out = (args.output or OUTPUTS / f"{args.task}_infer").resolve()
    check_empty_output(parser, out)
    use_bsg = args.task in ("bsg", "full")
    use_rgba = args.task in ("rgba", "full")
    if use_bsg:
        bsg_ref = reference_path(parser, args.bsg_reference, "bsg")
        bsg_lora = lora_path(parser, args.bsg_lora, "bsg", args.config)
    if use_rgba:
        rgba_ref = reference_path(parser, args.reference, "rgba")
        rgba_lora = lora_path(parser, args.lora, "rgba", args.config)
    common = ["--pretrained_model_name_or_path", model, "--resolution", str(args.resolution),
              "--num_inference_steps", str(args.steps), "--seed", str(args.seed),
              "--device", args.device, "--dtype", args.dtype]
    mask_flags = ["--mask_path", str(args.mask.resolve())] if args.mask else ["--mask_dir", str(args.mask_dir.resolve())]
    if use_bsg:
        from transfont.inference.bsg import main as run_bsg
        bsg_out = out / "bsg" if args.task == "full" else out
        noedit, edit = BSG_PROMPTS[args.bsg_material or "flame"]
        prompts = [
            "--noedit_prompt", noedit if args.bsg_noedit_prompt is None else args.bsg_noedit_prompt,
            "--edit_prompt", edit if args.bsg_edit_prompt is None else args.bsg_edit_prompt,
        ]
        run_bsg(common + mask_flags + prompts + ["--ref_path", str(bsg_ref),
                "--checkpoint_dir", str(bsg_lora), "--output_dir", str(bsg_out),
                "--scales", str(args.bsg_strength)])
        mask_flags = ["--mask_dir", str(bsg_out / "composite_cfg")]
        print(f"BSG masks: {bsg_out / 'composite_cfg'}")
        if use_rgba:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if use_rgba:
        from transfont.inference.rgba import main as run_rgba
        rgba_out = out / "rgba_stage" if args.task == "full" else out
        prompt = ["--prompt", args.prompt] if args.prompt is not None else []
        run_rgba(common + mask_flags + prompt + ["--ref_path", str(rgba_ref),
                 "--checkpoint_dir", str(rgba_lora), "--output_dir", str(rgba_out),
                 "--guidance_scale", str(args.guidance)])
        print(f"RGBA PNGs: {rgba_out / 'rgba_png'}")


if __name__ == "__main__":
    main()
