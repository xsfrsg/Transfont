"""LayerDiffuse-Flux command line for glyph training and inference."""

import argparse
import os
from pathlib import Path

MATERIAL_PROMPTS = {
    'bubble': 'translucent pale blue soap bubble film, glossy, soft white specular highlights, semi-transparent, high quality',
    'flame': 'realistic translucent orange flame with flowing tongues and a glowing yellow core, warm orange-red edges, vivid fire texture, semi-transparent, high quality',
    'water': 'translucent flowing blue water, liquid texture, semi-transparent, high quality',
    'smoke': 'soft translucent smoke, wispy flowing vapor, semi-transparent, high quality',
    'ribbon': 'translucent flowing ribbon, soft folded fabric, semi-transparent, high quality',
    'glass': 'translucent clear glass, reflective transparent material, high quality',
    'ice': 'translucent ice, crystalline frozen material, high quality',
    'tape': 'translucent adhesive tape, glossy flexible material, high quality',
}

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "infer"))
    parser.add_argument("--material", required=True, choices=sorted(MATERIAL_PROMPTS))
    parser.add_argument("--latents", help="Training latent cache. Accepted for legacy inference commands.")
    parser.add_argument("--out", help="Output directory for the run")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--smoke", type=int, default=0, help="Override training iterations for a smoke test")
    parser.add_argument("--init_from", default="", help="Checkpoint directory or trainable.pt file")
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--val_masks", help="Directory of validation or inference masks")
    parser.add_argument("--val_keys", default="000000,000005,000011", help="Comma-separated mask name prefixes")
    parser.add_argument("--val_steps", type=int, default=20)
    parser.add_argument("--val_seed", type=int, default=42)
    parser.add_argument("--val_guidance", type=float, default=3.5)
    parser.add_argument("--no_val", action="store_true")
    parser.add_argument("--infer_only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--all_masks", action="store_true", help="Use every PNG in --val_masks")
    args = parser.parse_args(argv)
    args.infer_only = args.mode == "infer" or args.infer_only
    if args.infer_only and (not args.init_from or args.no_val):
        parser.error("inference requires --init_from and a mask directory")
    root = Path(os.environ.get("LAYERDIFFUSE_DATA_ROOT", "."))
    dataset_name, run_name = (
        ("bubble_000000_pseudo_1536", "bubble000000_corrected_1536") if args.material == "bubble"
        else ("flame_000001_pseudo_1536", "flame_000001_corrected_1536")
    )
    dataset = root / "datasets" / dataset_name
    args.latents = args.latents or str(dataset / "latents_768.npz")
    args.val_masks = args.val_masks or str(dataset / "val_masks")
    args.out = args.out or str(root / "runs" / run_name)
    return args


def main():
    args = parse_args()
    # Keep help and argument validation available without model dependencies.
    from glyph import run

    run(args, MATERIAL_PROMPTS[args.material])


if __name__ == "__main__":
    main()
