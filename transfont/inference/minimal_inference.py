"""One-file TransFont inference with the official Diffusers Klein pipeline."""

import argparse
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image


def material_guide(reference, size):
    """Pack black composite, green composite, straight RGB and opacity."""
    rgba = reference.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    composite = [
        Image.alpha_composite(Image.new("RGBA", rgba.size, background), rgba).convert("RGB")
        for background in ("black", "#00ff00")
    ]
    views = [*composite, rgba.convert("RGB"), rgba.getchannel("A").convert("RGB")]
    tile = size // 2
    guide = Image.new("RGB", (size, size))
    for index, view in enumerate(views):
        guide.paste(view.resize((tile, tile), Image.Resampling.LANCZOS),
                    ((index % 2) * tile, (index // 2) * tile))
    return guide


def generate(model, lora, reference, mask, prompt, size, steps, seed, guidance):
    pipe = Flux2KleinPipeline.from_pretrained(model, torch_dtype=torch.bfloat16).to("cuda")
    weights = lora / "pytorch_lora_weights.safetensors" if lora.is_dir() else lora
    pipe.load_lora_weights(str(weights.parent), weight_name=weights.name)

    with Image.open(reference) as image:
        guide = material_guide(image, size)
    with Image.open(mask) as image:
        glyph = image.convert("L").resize((size, size), Image.Resampling.NEAREST).convert("RGB")

    # Klein conditions on both images and denoises the wide RGB/alpha target.
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        canvas = pipe(
            prompt=prompt, image=[guide, glyph], height=size, width=2 * size,
            num_inference_steps=steps, guidance_scale=guidance,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        ).images[0]

    rgba = canvas.crop((0, 0, size, size)).convert("RGBA")
    rgba.putalpha(canvas.crop((size, 0, 2 * size, size)).convert("L"))
    return rgba


def main():
    root = Path(__file__).resolve().parents[2]
    examples = root / "examples"
    parser = argparse.ArgumentParser(description=__doc__)
    weight = root / "weight"
    parser.add_argument("--model", default=str(weight / "FLUX.2-klein-base-4B"))
    parser.add_argument("--lora", type=Path, default=weight / "rgba_lora.safetensors",
                        help="LoRA file or checkpoint directory")
    parser.add_argument("--reference", type=Path, default=examples / "references/flame.png")
    parser.add_argument("--mask", type=Path, default=examples / "masks/000001.png")
    parser.add_argument("--prompt-file", type=Path, default=examples / "prompts/flame.txt")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--output", type=Path, default=examples.parent / "outputs/minimal_transfont.png")
    args = parser.parse_args()
    if args.size < 16 or args.size % 16:
        parser.error("--size must be a positive multiple of 16")
    if args.steps < 1:
        parser.error("--steps must be positive")

    rgba = generate(args.model, args.lora, args.reference, args.mask,
                    args.prompt_file.read_text(encoding="utf-8").strip(),
                    args.size, args.steps, args.seed, args.guidance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
