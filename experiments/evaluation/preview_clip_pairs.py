import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from style_metrics import collect_paths, display_rgb, key_from_name
from patch_metrics import (
    clip_patch_features,
    cosine_similarity_matrix_mean,
    erode_mask,
    image_files,
    resize_l,
    sample_patches,
    valid_centers,
    try_clip_backend,
)


MATERIALS = ["bubble", "flame", "glass", "ice", "tape"]


def find_mask(mask_dir: Path, key: str) -> Path | None:
    direct = mask_dir / f"{key}.png"
    if direct.exists():
        return direct
    matches = [p for p in image_files(mask_dir) if key in p.stem]
    return matches[0] if matches else None


def path_for_key(paths: list[Path], key: str) -> Path | None:
    for path in paths:
        if key_from_name(path) == key:
            return path
    return None


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\timesbd.ttf" if bold else r"C:\Windows\Fonts\times.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def label(tile: Image.Image, text: str) -> Image.Image:
    tile = tile.convert("RGB")
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, tile.width, 26), fill=(0, 0, 0))
    draw.text((7, 7), text, fill=(255, 255, 255), font=load_font(14))
    return tile


def resize_rgb(image: Image.Image, size: int, nearest: bool = False) -> Image.Image:
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    return image.convert("RGB").resize((size, size), resample)


def mask_to_rgb(mask: Image.Image) -> Image.Image:
    arr = np.asarray(mask.convert("L"), dtype=np.uint8)
    return Image.fromarray(np.dstack([arr, arr, arr]), "RGB")


def draw_boxes(
    base: Image.Image,
    valid_mask: Image.Image,
    patch_size: int,
    count: int,
    rng: random.Random,
    threshold: float,
    min_patch_coverage: float,
) -> Image.Image:
    centers = valid_centers(valid_mask, patch_size, threshold, min_patch_coverage)
    out = base.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    if centers.shape[0] < count:
        draw.rectangle((0, 0, out.width, 36), fill=(120, 0, 0))
        draw.text((8, 10), f"skipped: {centers.shape[0]} valid centers", fill=(255, 255, 255), font=load_font(15))
        return out
    half = patch_size // 2
    for idx in rng.sample(range(centers.shape[0]), count):
        x, y = centers[idx]
        x, y = int(x), int(y)
        draw.rectangle((x - half, y - half, x + half, y + half), outline=(255, 54, 54), width=3)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 230, 0))
    return out


def patch_strip(patches: list[Image.Image], patch_size: int, max_count: int) -> Image.Image:
    patches = patches[:max_count]
    width = patch_size * max(1, len(patches))
    strip = Image.new("RGB", (width, patch_size), (24, 24, 24))
    for idx, patch in enumerate(patches):
        strip.paste(patch.convert("RGB").resize((patch_size, patch_size), Image.Resampling.BILINEAR), (idx * patch_size, 0))
    return strip


def make_pair_row(material: str, method: str, path_a: Path, path_b: Path, mask_a: Path, mask_b: Path, args, clip_backend) -> tuple[Image.Image, dict]:
    rng_a = random.Random(args.seed + sum(ord(c) for c in material) + 11)
    rng_b = random.Random(args.seed + sum(ord(c) for c in material) + 29)
    rgb_a = display_rgb(path_a)
    rgb_b = display_rgb(path_b)
    valid_a = erode_mask(resize_l(Image.open(mask_a).convert("L"), rgb_a.size, nearest=True), args.erode_kernel)
    valid_b = erode_mask(resize_l(Image.open(mask_b).convert("L"), rgb_b.size, nearest=True), args.erode_kernel)

    boxed_a = draw_boxes(rgb_a, valid_a, args.patch_size, args.patches_per_image, rng_a, args.mask_threshold, args.min_patch_coverage)
    boxed_b = draw_boxes(rgb_b, valid_b, args.patch_size, args.patches_per_image, rng_b, args.mask_threshold, args.min_patch_coverage)
    patches_a = sample_patches(rgb_a, valid_a, args.patch_size, args.patches_per_image, rng_a, args.mask_threshold, args.min_patch_coverage)
    patches_b = sample_patches(rgb_b, valid_b, args.patch_size, args.patches_per_image, rng_b, args.mask_threshold, args.min_patch_coverage)
    if clip_backend is not None and patches_a and patches_b:
        feats_a = clip_patch_features(patches_a, clip_backend)
        feats_b = clip_patch_features(patches_b, clip_backend)
        score = cosine_similarity_matrix_mean(feats_a, feats_b)
    else:
        score = float("nan")

    tile = args.tile_size
    tiles = [
        label(resize_rgb(rgb_a, tile), f"{material} glyph {args.key_a}"),
        label(resize_rgb(mask_to_rgb(valid_a), tile, nearest=True), "eroded mask A"),
        label(resize_rgb(boxed_a, tile), "sampled patches A"),
        label(resize_rgb(rgb_b, tile), f"{material} glyph {args.key_b}"),
        label(resize_rgb(mask_to_rgb(valid_b), tile, nearest=True), "eroded mask B"),
        label(resize_rgb(boxed_b, tile), "sampled patches B"),
    ]
    top = Image.new("RGB", (tile * len(tiles), tile), (18, 18, 18))
    x = 0
    for item in tiles:
        top.paste(item, (x, 0))
        x += tile

    strip_a = label(patch_strip(patches_a, args.patch_size, args.patches_per_image), f"patches from {args.key_a}")
    strip_b = label(patch_strip(patches_b, args.patch_size, args.patches_per_image), f"patches from {args.key_b}")
    strip_w = max(top.width, strip_a.width, strip_b.width)
    bottom = Image.new("RGB", (strip_w, args.patch_size * 2 + 52), (18, 18, 18))
    bottom.paste(strip_a, (0, 0))
    bottom.paste(strip_b, (0, args.patch_size + 26))

    row = Image.new("RGB", (top.width, top.height + bottom.height + 48), (18, 18, 18))
    row.paste(top, (0, 0))
    row.paste(bottom, (0, top.height))
    draw = ImageDraw.Draw(row)
    score_text = "N/A" if not np.isfinite(score) else f"{score:.4f}"
    draw.rectangle((0, row.height - 48, row.width, row.height), fill=(245, 245, 245))
    draw.text(
        (18, row.height - 34),
        f"{method} / {material}: Intra-group Patch-CLIP({args.key_a}, {args.key_b}) = {score_text}",
        fill=(30, 30, 30),
        font=load_font(23, True),
    )
    return row, {
        "method": method,
        "material": material,
        "key_a": args.key_a,
        "key_b": args.key_b,
        "clip_patch_sim": score,
        "patches_a": len(patches_a),
        "patches_b": len(patches_b),
        "path_a": str(path_a),
        "path_b": str(path_b),
    }


def save_vertical(rows: list[Image.Image], path: Path) -> None:
    width = max(row.width for row in rows)
    height = sum(row.height for row in rows)
    sheet = Image.new("RGB", (width, height), (18, 18, 18))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2] / "outputs/evaluation_inputs"))
    parser.add_argument("--method", default="ours")
    parser.add_argument("--materials", default=",".join(MATERIALS))
    parser.add_argument("--mask_dir", default=None)
    parser.add_argument("--key_a", default="000002")
    parser.add_argument("--key_b", default="000003")
    parser.add_argument("--output_dir", default="metric_sampling_process_intragroup_clip_pair")
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--patches_per_image", type=int, default=12)
    parser.add_argument("--erode_kernel", type=int, default=17)
    parser.add_argument("--min_patch_coverage", type=float, default=0.6)
    parser.add_argument("--mask_threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--tile_size", type=int, default=176)
    parser.add_argument("--consistency_backend", choices=["clip"], default="clip")
    parser.add_argument("--clip_model", default="ViT-B-32")
    parser.add_argument("--clip_pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--clip_device", default="cuda")
    parser.add_argument(
        "--clip_weight_path",
        default=str(Path(__file__).resolve().parents[2] / "weights/openclip/open_clip_model.safetensors"),
    )
    args = parser.parse_args()

    root = Path(args.root)
    mask_dir = Path(args.mask_dir) if args.mask_dir else root / "WordsMask"
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_backend = try_clip_backend(args)
    if clip_backend is None:
        raise RuntimeError("CLIP backend is required.")

    rows = []
    metas = []
    for material in [x.strip() for x in args.materials.split(",") if x.strip()]:
        paths = collect_paths(root, args.method, material)
        path_a = path_for_key(paths, args.key_a)
        path_b = path_for_key(paths, args.key_b)
        mask_a = find_mask(mask_dir, args.key_a)
        mask_b = find_mask(mask_dir, args.key_b)
        if path_a is None or path_b is None or mask_a is None or mask_b is None:
            print(f"[warn] skip {material}: missing pair or mask")
            continue
        row, meta = make_pair_row(material, args.method, path_a, path_b, mask_a, mask_b, args, clip_backend)
        rows.append(row)
        metas.append(meta)
        print(f"[info] {material}: CLIP={meta['clip_patch_sim']:.4f}")

    if rows:
        save_vertical(rows, out_dir / f"{args.method}_{args.key_a}_{args.key_b}_intragroup_sampling.png")
    csv_path = out_dir / f"{args.method}_{args.key_a}_{args.key_b}_intragroup_sampling.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(metas[0].keys()))
        writer.writeheader()
        writer.writerows(metas)
    print(f"[done] {csv_path}")


if __name__ == "__main__":
    main()
