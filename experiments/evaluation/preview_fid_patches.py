import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from patch_metrics import (
    alpha_image,
    black_premultiply_rgb,
    erode_mask,
    extract_key,
    find_mask,
    find_ref,
    image_files,
    read_rgba,
    resize_l,
    safe_name,
    sample_patches,
    valid_centers,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize patch sampling used by style FID.")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2] / "outputs/evaluation_inputs"))
    parser.add_argument("--method", default="OURs")
    parser.add_argument("--materials", default="bubble,flame,glass,ice,ribbon,tape")
    parser.add_argument("--mask_dir", default=None)
    parser.add_argument("--output_dir", default="metric_fid_patch_previews")
    parser.add_argument("--samples_per_material", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--patches_per_image", type=int, default=12)
    parser.add_argument("--patches_per_ref", type=int, default=24)
    parser.add_argument("--erode_kernel", type=int, default=17)
    parser.add_argument("--min_patch_coverage", type=float, default=0.6)
    parser.add_argument("--mask_threshold", type=float, default=0.5)
    parser.add_argument("--alpha_threshold", type=float, default=0.005)
    parser.add_argument("--tile_size", type=int, default=192)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def resize_rgb(image: Image.Image, size: int, nearest: bool = False) -> Image.Image:
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    return image.convert("RGB").resize((size, size), resample)


def label(tile: Image.Image, text: str) -> Image.Image:
    tile = tile.convert("RGB")
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, tile.width, 22), fill=(0, 0, 0))
    draw.text((5, 5), text, fill=(255, 255, 255))
    return tile


def mask_to_rgb(mask: Image.Image) -> Image.Image:
    arr = np.asarray(mask.convert("L"), dtype=np.uint8)
    return Image.fromarray(np.dstack([arr, arr, arr]), "RGB")


def draw_sampling_boxes(
    base: Image.Image,
    valid_mask: Image.Image,
    patch_size: int,
    count: int,
    rng: random.Random,
    threshold: float,
    min_patch_coverage: float,
) -> tuple[Image.Image, list[tuple[int, int]]]:
    centers = valid_centers(valid_mask, patch_size, threshold, min_patch_coverage)
    out = base.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    chosen = []
    if centers.shape[0] < count:
        draw.rectangle((0, 0, out.width, 34), fill=(120, 0, 0))
        draw.text((8, 9), f"skipped: only {centers.shape[0]} valid centers", fill=(255, 255, 255))
        return out, chosen
    half = patch_size // 2
    for idx in rng.sample(range(centers.shape[0]), count):
        x, y = centers[idx]
        x, y = int(x), int(y)
        chosen.append((x, y))
        draw.rectangle((x - half, y - half, x + half, y + half), outline=(255, 50, 50), width=3)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 255, 0))
    return out, chosen


def make_patch_strip(patches: list[Image.Image], patch_size: int, max_count: int = 12) -> Image.Image:
    patches = patches[:max_count]
    if not patches:
        return Image.new("RGB", (patch_size * max_count, patch_size), (24, 24, 24))
    strip = Image.new("RGB", (patch_size * len(patches), patch_size), (24, 24, 24))
    for idx, patch in enumerate(patches):
        strip.paste(patch.convert("RGB").resize((patch_size, patch_size), Image.Resampling.BILINEAR), (idx * patch_size, 0))
    return strip


def make_sample_row(
    material: str,
    ref_rgb: Image.Image,
    ref_valid: Image.Image,
    rgba_path: Path,
    mask_path: Path,
    args: argparse.Namespace,
    rng: random.Random,
) -> tuple[Image.Image, dict]:
    rgba = read_rgba(rgba_path)
    gen_rgb = black_premultiply_rgb(rgba)
    input_mask = Image.open(mask_path).convert("L")
    gen_valid = erode_mask(resize_l(input_mask, gen_rgb.size, nearest=True), args.erode_kernel)

    ref_boxed, ref_centers = draw_sampling_boxes(
        ref_rgb,
        ref_valid,
        args.patch_size,
        args.patches_per_ref,
        rng,
        max(args.alpha_threshold, 0.01),
        args.min_patch_coverage,
    )
    gen_boxed, gen_centers = draw_sampling_boxes(
        gen_rgb,
        gen_valid,
        args.patch_size,
        args.patches_per_image,
        rng,
        args.mask_threshold,
        args.min_patch_coverage,
    )
    ref_patches = sample_patches(
        ref_rgb,
        ref_valid,
        args.patch_size,
        args.patches_per_ref,
        rng,
        max(args.alpha_threshold, 0.01),
        args.min_patch_coverage,
    )
    gen_patches = sample_patches(
        gen_rgb,
        gen_valid,
        args.patch_size,
        args.patches_per_image,
        rng,
        args.mask_threshold,
        args.min_patch_coverage,
    )

    tile = args.tile_size
    row_tiles = [
        label(resize_rgb(ref_rgb, tile), "ref black-premul RGB"),
        label(resize_rgb(mask_to_rgb(ref_valid), tile, nearest=True), "ref eroded alpha region"),
        label(resize_rgb(ref_boxed, tile), "ref sampled patches"),
        label(resize_rgb(gen_rgb, tile), f"{material} result RGB"),
        label(resize_rgb(mask_to_rgb(gen_valid), tile, nearest=True), "eroded glyph mask"),
        label(resize_rgb(gen_boxed, tile), "result sampled patches"),
    ]
    row = Image.new("RGB", (tile * len(row_tiles), tile), (18, 18, 18))
    x = 0
    for tile_img in row_tiles:
        row.paste(tile_img, (x, 0))
        x += tile

    ref_strip = make_patch_strip(ref_patches, args.patch_size, max_count=args.patches_per_image)
    gen_strip = make_patch_strip(gen_patches, args.patch_size, max_count=args.patches_per_image)
    strip_w = max(ref_strip.width, gen_strip.width, row.width)
    strips = Image.new("RGB", (strip_w, args.patch_size * 2 + 44), (18, 18, 18))
    strips.paste(label(ref_strip, "reference patch samples"), (0, 0))
    strips.paste(label(gen_strip, "generated patch samples"), (0, args.patch_size + 22))

    combined = Image.new("RGB", (row.width, row.height + strips.height), (18, 18, 18))
    combined.paste(row, (0, 0))
    combined.paste(strips, (0, row.height))

    meta = {
        "material": material,
        "file": rgba_path.name,
        "mask": mask_path.name,
        "ref_centers": len(ref_centers),
        "gen_centers": len(gen_centers),
        "patch_size": args.patch_size,
        "erode_kernel": args.erode_kernel,
    }
    return combined, meta


def save_vertical(rows: list[Image.Image], path: Path) -> None:
    if not rows:
        return
    width = max(row.width for row in rows)
    height = sum(row.height for row in rows)
    sheet = Image.new("RGB", (width, height), (18, 18, 18))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    sheet.save(path)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    method_root = root / args.method
    mask_dir = Path(args.mask_dir) if args.mask_dir else root / "WordsMask"
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    materials = [m.strip() for m in args.materials.split(",") if m.strip()]
    metas = []
    for material in materials:
        material_dir = method_root / material
        rgba_dir = material_dir / "rgba_png"
        ref_path = find_ref(material_dir)
        if ref_path is None or not rgba_dir.exists():
            print(f"[warn] Skip {material}: missing ref or rgba dir")
            continue
        ref_rgba = read_rgba(ref_path)
        ref_rgb = black_premultiply_rgb(ref_rgba)
        ref_valid = erode_mask(alpha_image(ref_rgba), args.erode_kernel)
        if np.asarray(ref_valid).max() == 0:
            ref_valid = Image.new("L", ref_rgb.size, 255)

        rows = []
        for rgba_path in image_files(rgba_dir)[: args.samples_per_material]:
            key = extract_key(rgba_path)
            mask_path = find_mask(mask_dir, key)
            if mask_path is None:
                print(f"[warn] Missing mask for {rgba_path.name}, key={key}")
                continue
            row, meta = make_sample_row(material, ref_rgb, ref_valid, rgba_path, mask_path, args, rng)
            rows.append(row)
            metas.append(meta)
        out_path = output_dir / f"{safe_name(material)}_fid_patch_sampling.png"
        save_vertical(rows, out_path)
        print(f"[info] {material}: {out_path}")

    csv_path = output_dir / "fid_patch_sampling_preview.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["material", "file", "mask", "ref_centers", "gen_centers", "patch_size", "erode_kernel"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(metas)
    print(f"[done] {csv_path}")


if __name__ == "__main__":
    main()
