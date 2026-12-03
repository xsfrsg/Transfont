import argparse
import json
import random
import sys
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "data_engine"))
from build_swirl_dataset import black_composite, make_variant, mask_to_rgba  # noqa: E402


def load_luma(path: Path, size: tuple[int, int] | None = None) -> Image.Image:
    image = Image.open(path).convert("L")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.NEAREST)
    return image


def make_preview(core: Image.Image, target: Image.Image, out: Path) -> None:
    tile = 320
    core_rgb = core.convert("RGB").resize((tile, tile), Image.Resampling.NEAREST)
    target_rgb = target.convert("RGB").resize((tile, tile), Image.Resampling.NEAREST)
    sheet = Image.new("RGB", (tile * 3, tile), (0, 0, 0))
    sheet.paste(core_rgb, (0, 0))
    sheet.paste(target_rgb, (tile, 0))
    diff = Image.fromarray(
        np.maximum(
            np.array(target.convert("L"), dtype=np.uint8),
            np.array(core.convert("L"), dtype=np.uint8) // 3,
        ),
        "L",
    ).convert("RGB").resize((tile, tile), Image.Resampling.NEAREST)
    sheet.paste(diff, (tile * 2, 0))
    sheet.save(out)


def mask_to_white_rgba(mask: Image.Image) -> np.ndarray:
    alpha = np.array(mask.convert("L"), dtype=np.uint8)
    rgba = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = alpha
    return rgba


def save_pair(out: Path, name: str, target_mask: Image.Image, core_mask: Image.Image) -> None:
    target_l = target_mask.convert("L")
    core_l = core_mask.convert("L").resize(target_l.size, Image.Resampling.NEAREST)
    target_l.convert("RGB").save(out / "rgb" / name)
    target_l.save(out / "mask" / name)
    core_l.save(out / "smooth_mask" / name)


def save_augmented_pair(
    out: Path,
    name: str,
    target_rgba: np.ndarray,
    core_mask_arr: np.ndarray,
    rng: random.Random,
    args: argparse.Namespace,
    variant: int,
) -> dict:
    rgba_arr, params, smooth_mask_arr = make_variant(
        target_rgba,
        rng,
        args,
        variant,
        base_mask=core_mask_arr,
    )
    rgba = Image.fromarray(rgba_arr, "RGBA")
    alpha = rgba.getchannel("A")
    black_composite(rgba).save(out / "rgb" / name)
    alpha.save(out / "mask" / name)
    if smooth_mask_arr is None:
        raise RuntimeError("Expected synchronized smooth_mask output from make_variant.")
    Image.fromarray(smooth_mask_arr.astype(np.uint8), "L").save(out / "smooth_mask" / name)
    return params


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a SemiTransFontDataset-compatible mask stylizer LoRA dataset.")
    parser.add_argument("--states-dir", type=Path, default=Path("mask_preprocess/strength_states"))
    parser.add_argument("--core", type=Path, default=Path("mask_preprocess/mask_core.png"))
    parser.add_argument("--strength", default="0.75", help="Target strength string, e.g. 0.50, 0.75, 1.00.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=128)
    parser.add_argument("--augment", action="store_true", help="Apply synchronized bend/swirl augmentation to input and target masks.")
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--canvas-size", type=int, default=860)
    parser.add_argument("--pre-normalize-size", type=int, default=760)
    parser.add_argument("--fixed-output-size", type=int, default=720)
    parser.add_argument("--bend-min", type=float, default=45.0)
    parser.add_argument("--bend-max", type=float, default=120.0)
    parser.add_argument("--twist-min", type=float, default=0.6)
    parser.add_argument("--twist-max", type=float, default=1.8)
    parser.add_argument("--rotation-min", type=float, default=-55.0)
    parser.add_argument("--rotation-max", type=float, default=55.0)
    parser.add_argument("--scale-min", type=float, default=0.9)
    parser.add_argument("--scale-max", type=float, default=1.12)
    parser.add_argument("--scale-x-min", type=float, default=0.9)
    parser.add_argument("--scale-x-max", type=float, default=1.18)
    parser.add_argument("--scale-y-min", type=float, default=0.82)
    parser.add_argument("--scale-y-max", type=float, default=1.10)
    parser.add_argument("--flip-prob", type=float, default=0.35)
    parser.add_argument("--shift", type=int, default=28)
    parser.add_argument("--crop-pad", type=int, default=12)
    parser.add_argument("--margin", type=int, default=28)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    strength = f"{float(args.strength):.2f}"
    target_path = args.states_dir / f"strength_{strength}.png"
    if not target_path.exists():
        raise FileNotFoundError(f"Target strength mask not found: {target_path}")
    if not args.core.exists():
        raise FileNotFoundError(f"Core mask not found: {args.core}")

    if args.out.exists() and args.overwrite:
        for sub in ("rgb", "mask", "smooth_mask", "ref"):
            subdir = args.out / sub
            if subdir.exists():
                for file in subdir.glob("*"):
                    if file.is_file():
                        file.unlink()
    args.out.mkdir(parents=True, exist_ok=True)
    for sub in ("rgb", "mask", "smooth_mask", "ref"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    target = load_luma(target_path)
    core = load_luma(args.core, size=target.size)
    target_rgba = mask_to_white_rgba(target)
    core_arr = np.array(core.convert("L"), dtype=np.uint8)

    manifest = []
    rng = random.Random(args.seed)
    for idx in range(args.repeat):
        name = f"{idx:06d}.png"
        if args.augment:
            local_rng = random.Random(rng.randint(0, 2**31 - 1) + idx)
            variant_args = SimpleNamespace(
                size=args.size,
                warp_mode="bend",
                keep_first_identity=False,
                pre_normalize_size=args.pre_normalize_size,
                fixed_output_size=args.fixed_output_size,
                canvas_size=args.canvas_size,
                bend_min=args.bend_min,
                bend_max=args.bend_max,
                twist_min=args.twist_min,
                twist_max=args.twist_max,
                rotation_min=args.rotation_min,
                rotation_max=args.rotation_max,
                base_scale_x=1.0,
                base_scale_y=1.0,
                scale_min=args.scale_min,
                scale_max=args.scale_max,
                scale_x_min=args.scale_x_min,
                scale_x_max=args.scale_x_max,
                scale_y_min=args.scale_y_min,
                scale_y_max=args.scale_y_max,
                rotate_min=args.rotation_min,
                rotate_max=args.rotation_max,
                swirl_min=0.35,
                swirl_max=1.25,
                swirl_radius_min=0.45,
                swirl_radius_max=0.85,
                flip_prob=args.flip_prob,
                shift=args.shift,
                crop_pad=args.crop_pad,
                margin=args.margin,
            )
            params = save_augmented_pair(args.out, name, target_rgba, core_arr, local_rng, variant_args, idx)
        else:
            save_pair(args.out, name, target, core)
            params = {"variant": idx, "identity": True}
        manifest.append({"file": name, "params": params})

    target.convert("RGB").save(args.out / "ref" / "global_ref.png")
    make_preview(core, target, args.out / "preview_mask_preprocess_pair.png")

    metadata = {
        "layout": "SemiTransFontDataset",
        "task": "mask_preprocess_lora",
        "strength": strength,
        "repeat": args.repeat,
        "augment": bool(args.augment),
        "core": str(args.core),
        "target": str(target_path),
        "rgb_premultiplied": True,
        "rgb": "target stylized black-white mask image",
        "mask": "target stylized mask, used only for placement and target alpha bookkeeping",
        "smooth_mask": "clean core mask used as the mask reference condition",
        "ref": "target stylized mask as a global style reference",
        "recommended_training": {
            "joint_rgb_alpha_canvas": False,
            "joint_single_mask_ref": True,
            "ref_quad_view": False,
            "font_mask_adapter": False,
            "stroke_alpha_edge_loss_weight": 0.0,
        },
    }
    (args.out / "dataset_format.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out / "manifest_mask_preprocess.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved mask preprocess dataset: {args.out}")
    print(f"Preview: {args.out / 'preview_mask_preprocess_pair.png'}")


if __name__ == "__main__":
    main()
