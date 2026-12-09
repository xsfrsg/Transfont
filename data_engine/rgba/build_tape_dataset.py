from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .build_swirl_dataset import (
    IMAGE_EXTS,
    alpha_bbox,
    crop_alpha,
    flow_warp,
    load_rgba,
    over_rgba,
    paste_center_at,
    rotate_bound_rgba,
)


def image_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_EXTS else []
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def resize_max_side(rgba: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return rgba
    h, w = rgba.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w))
    if scale >= 0.999:
        return rgba
    return cv2.resize(rgba, (max(2, round(w * scale)), max(2, round(h * scale))), interpolation=cv2.INTER_AREA)


def fit_patch(rgba: np.ndarray, max_side: int) -> np.ndarray:
    h, w = rgba.shape[:2]
    scale = float(max_side) / max(h, w)
    if scale < 0.999:
        rgba = cv2.resize(rgba, (max(2, round(w * scale)), max(2, round(h * scale))), interpolation=cv2.INTER_LINEAR)
    return rgba


def build_smooth_mask(alpha: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    mask = (alpha > args.smooth_mask_threshold).astype(np.uint8) * 255
    if args.smooth_mask_close > 0:
        k = max(1, int(args.smooth_mask_close))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if args.smooth_mask_fill_holes:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        if contours:
            cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        mask = filled
    if args.smooth_mask_erode > 0:
        k = max(1, int(args.smooth_mask_erode))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        mask = cv2.erode(mask, kernel, iterations=1)
    if args.smooth_mask_dilate > 0:
        k = max(1, int(args.smooth_mask_dilate))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        mask = cv2.dilate(mask, kernel, iterations=1)
    if args.smooth_mask_blur > 0:
        sigma = float(args.smooth_mask_blur)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(mask, 0, 255).astype(np.uint8)


def place_random_overlap(
    canvas: np.ndarray,
    patches: list[np.ndarray],
    rng: random.Random,
    args: argparse.Namespace,
) -> list[dict]:
    count = rng.randint(args.min_overlap, args.max_overlap)
    selected = [rng.choice(patches) for _ in range(count)]
    placed = []
    center_x = args.size / 2 + rng.uniform(-args.cluster_shift, args.cluster_shift)
    center_y = args.size / 2 + rng.uniform(-args.cluster_shift, args.cluster_shift)
    base_angle = rng.uniform(args.base_rotation_min, args.base_rotation_max)

    for i, source in enumerate(selected):
        patch = crop_alpha(source, pad=args.crop_pad)
        patch = fit_patch(patch, rng.randint(args.patch_max_side_min, args.patch_max_side_max))
        scale_x = rng.uniform(args.scale_x_min, args.scale_x_max)
        scale_y = rng.uniform(args.scale_y_min, args.scale_y_max)
        if abs(scale_x - 1.0) > 1e-3 or abs(scale_y - 1.0) > 1e-3:
            h, w = patch.shape[:2]
            patch = cv2.resize(
                patch,
                (max(2, round(w * scale_x)), max(2, round(h * scale_y))),
                interpolation=cv2.INTER_LINEAR,
            )
        if args.flow_amp > 0:
            patch = flow_warp(patch, seed=rng.randint(0, 2**31 - 1), amp=rng.uniform(0, args.flow_amp))
        angle = base_angle + rng.uniform(args.local_rotation_min, args.local_rotation_max)
        patch = rotate_bound_rgba(patch, angle)
        patch = crop_alpha(patch, pad=2)
        dx = rng.uniform(-args.overlap_radius, args.overlap_radius)
        dy = rng.uniform(-args.overlap_radius, args.overlap_radius)
        paste_center_at(canvas, patch, center_x + dx, center_y + dy)
        placed.append(
            {
                "layer": i,
                "angle": angle,
                "dx": dx,
                "dy": dy,
                "scale_x": scale_x,
                "scale_y": scale_y,
            }
        )
    return placed


def make_black_composite(rgba: Image.Image) -> Image.Image:
    bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
    return Image.alpha_composite(bg, rgba.convert("RGBA")).convert("RGB")


def save_reference(sources: list[np.ndarray], out_dir: Path, size: int, ref_count: int) -> None:
    ref_dir = out_dir / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    chosen = sources[: min(len(sources), max(1, ref_count))]
    cols = max(1, math.ceil(math.sqrt(len(chosen))))
    rows = max(1, math.ceil(len(chosen) / cols))
    tile_w = size // cols
    tile_h = size // rows
    for idx, rgba in enumerate(chosen):
        patch = Image.fromarray(crop_alpha(rgba, pad=4), mode="RGBA")
        scale = min((tile_w - 16) / patch.width, (tile_h - 16) / patch.height)
        new_size = (max(2, round(patch.width * scale)), max(2, round(patch.height * scale)))
        patch = patch.resize(new_size, Image.Resampling.LANCZOS)
        x = (idx % cols) * tile_w + (tile_w - patch.width) // 2
        y = (idx // cols) * tile_h + (tile_h - patch.height) // 2
        canvas.alpha_composite(patch, (x, y))
    draw.rectangle((0, 0, size - 1, size - 1), outline=(255, 255, 255, 12), width=1)
    canvas.save(ref_dir / "global_ref_rgba.png")
    make_black_composite(canvas).save(ref_dir / "global_ref.png")


def build_dataset(args: argparse.Namespace) -> None:
    src_files = []
    for src in args.src:
        src_files.extend(image_files(Path(src)))
    src_files = sorted(dict.fromkeys(src_files))
    if not src_files:
        raise ValueError("No source images found.")

    out_dir = Path(args.out)
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {out_dir}")
        shutil.rmtree(out_dir)
    rgba_dir = out_dir / "rgba"
    rgba_dir.mkdir(parents=True, exist_ok=True)
    smooth_mask_dir = out_dir / "smooth_mask"
    if args.write_smooth_mask:
        smooth_mask_dir.mkdir(parents=True, exist_ok=True)

    patches = [resize_max_side(load_rgba(p, "existing", 8, 2.0), args.source_max_side) for p in src_files]
    rng = random.Random(args.seed)
    manifest = []
    for idx in range(args.count):
        canvas = np.zeros((args.size, args.size, 4), dtype=np.uint8)
        placed = place_random_overlap(canvas, patches, rng, args)
        if idx == 0:
            canvas = np.zeros((args.size, args.size, 4), dtype=np.uint8)
            first = fit_patch(crop_alpha(patches[0], pad=args.crop_pad), args.patch_max_side_max)
            paste_center_at(canvas, first, args.size / 2, args.size / 2)
            placed = [{"identity": True}]
        Image.fromarray(canvas, mode="RGBA").save(rgba_dir / f"{idx:06d}.png")
        if args.write_smooth_mask:
            smooth_mask = build_smooth_mask(canvas[..., 3], args)
            Image.fromarray(smooth_mask, mode="L").save(smooth_mask_dir / f"{idx:06d}.png")
        x0, y0, x1, y1 = alpha_bbox(canvas, pad=0)
        manifest.append(
            {
                "file": f"{idx:06d}.png",
                "layers": placed,
                "alpha_bbox": [x0, y0, x1, y1],
            }
        )

    save_reference(patches, out_dir, args.size, args.ref_count)
    dataset_format = {
        "layout": "SemiTransFontDataset",
        "samples": args.count,
        "sources": [str(p) for p in src_files],
        "target_size": [args.size, args.size],
        "rgb_premultiplied": True,
        "minimal_layout": False,
        "rgba_ref_layout": True,
        "mask": "derived on the fly from RGBA alpha when mask/ is absent",
        "smooth_mask": "generated on the fly from condition mask when smooth_mask/ is absent",
        "ref": f"contact-sheet global_ref_rgba.png containing {args.material_name} source variants",
        "generation": f"random overlapping transparent {args.material_name} layers with light rotation, scale, and optional small flow warp",
        "min_overlap": args.min_overlap,
        "max_overlap": args.max_overlap,
        "flow_amp": args.flow_amp,
        "ref_count": args.ref_count,
        "write_smooth_mask": args.write_smooth_mask,
        "smooth_mask_threshold": args.smooth_mask_threshold,
        "smooth_mask_close": args.smooth_mask_close,
        "smooth_mask_erode": args.smooth_mask_erode,
        "smooth_mask_dilate": args.smooth_mask_dilate,
        "smooth_mask_blur": args.smooth_mask_blur,
        "smooth_mask_fill_holes": args.smooth_mask_fill_holes,
    }
    (out_dir / "dataset_format.json").write_text(json.dumps(dataset_format, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"manifest_{args.material_name}_overlap.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved dataset: {out_dir}")
    print(f"Sources: {len(src_files)}, samples: {args.count}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build one RGBA dataset from lightly overlapped transparent material sources.")
    parser.add_argument("--src", action="append", required=True, help="Source image or folder. Can be repeated.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--material-name", default="tape")
    parser.add_argument("--ref-count", type=int, default=25)
    parser.add_argument("--write-smooth-mask", action="store_true")
    parser.add_argument("--smooth-mask-threshold", type=int, default=24)
    parser.add_argument("--smooth-mask-close", type=int, default=3)
    parser.add_argument("--smooth-mask-erode", type=int, default=0)
    parser.add_argument("--smooth-mask-dilate", type=int, default=0)
    parser.add_argument("--smooth-mask-blur", type=float, default=0.0)
    parser.add_argument("--smooth-mask-fill-holes", action="store_true")
    parser.add_argument("--source-max-side", type=int, default=1280)
    parser.add_argument("--crop-pad", type=int, default=8)
    parser.add_argument("--min-overlap", type=int, default=2)
    parser.add_argument("--max-overlap", type=int, default=4)
    parser.add_argument("--patch-max-side-min", type=int, default=520)
    parser.add_argument("--patch-max-side-max", type=int, default=820)
    parser.add_argument("--cluster-shift", type=float, default=80.0)
    parser.add_argument("--overlap-radius", type=float, default=170.0)
    parser.add_argument("--base-rotation-min", type=float, default=-35.0)
    parser.add_argument("--base-rotation-max", type=float, default=35.0)
    parser.add_argument("--local-rotation-min", type=float, default=-18.0)
    parser.add_argument("--local-rotation-max", type=float, default=18.0)
    parser.add_argument("--scale-x-min", type=float, default=0.92)
    parser.add_argument("--scale-x-max", type=float, default=1.08)
    parser.add_argument("--scale-y-min", type=float, default=0.92)
    parser.add_argument("--scale-y-max", type=float, default=1.08)
    parser.add_argument("--flow-amp", type=float, default=0.0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    build_dataset(parse_args())
