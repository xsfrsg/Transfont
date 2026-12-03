import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from style_metrics import collect_paths, display_rgb, key_from_name
from patch_metrics import erode_mask, image_files, resize_l, sample_patches


DEFAULT_MATERIALS = ["bubble", "flame", "glass", "ice", "tape"]
DEFAULT_KEYS = ["000001", "000002", "000007", "000010"]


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


def label_tile(tile: Image.Image, text: str, font: ImageFont.ImageFont) -> Image.Image:
    out = tile.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, out.width, 24), fill=(0, 0, 0))
    draw.text((6, 6), text, fill=(255, 255, 255), font=font)
    return out


def patch_strip(patches: list[Image.Image], patch_size: int, count: int, label: str) -> Image.Image:
    font = load_font(13)
    width = patch_size * count
    strip = Image.new("RGB", (width, patch_size + 24), (24, 24, 24))
    for idx in range(count):
        if idx < len(patches):
            patch = patches[idx].convert("RGB").resize((patch_size, patch_size), Image.Resampling.BILINEAR)
        else:
            patch = Image.new("RGB", (patch_size, patch_size), (45, 45, 45))
        strip.paste(patch, (idx * patch_size, 24))
    draw = ImageDraw.Draw(strip)
    draw.rectangle((0, 0, width, 24), fill=(0, 0, 0))
    draw.text((6, 6), label, fill=(255, 255, 255), font=font)
    return strip


def resize_preview(image: Image.Image, size: int) -> Image.Image:
    return image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)


def sample_for_key(root: Path, method: str, material: str, key: str, mask_dir: Path, args) -> tuple[Image.Image | None, list[Image.Image]]:
    paths = collect_paths(root, method, material)
    image_path = path_for_key(paths, key)
    mask_path = find_mask(mask_dir, key)
    if image_path is None or mask_path is None:
        return None, []
    rgb = display_rgb(image_path)
    mask = Image.open(mask_path).convert("L")
    valid = erode_mask(resize_l(mask, rgb.size, nearest=True), args.erode_kernel)
    rng = random.Random(args.seed + sum(ord(c) for c in f"{method}-{material}-{key}"))
    patches = sample_patches(
        rgb,
        valid,
        args.metric_patch_size,
        args.patches_per_glyph,
        rng,
        args.mask_threshold,
        args.min_patch_coverage,
    )
    return rgb, patches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2] / "outputs/evaluation_inputs"))
    parser.add_argument("--method", default="ours")
    parser.add_argument("--materials", default=",".join(DEFAULT_MATERIALS))
    parser.add_argument("--keys", default=",".join(DEFAULT_KEYS))
    parser.add_argument("--mask_dir", default=None)
    parser.add_argument("--output_dir", default="metric_sampling_process_intragroup_clip_patches")
    parser.add_argument("--metric_patch_size", type=int, default=64)
    parser.add_argument("--display_patch_size", type=int, default=56)
    parser.add_argument("--patches_per_glyph", type=int, default=8)
    parser.add_argument("--preview_size", type=int, default=96)
    parser.add_argument("--erode_kernel", type=int, default=17)
    parser.add_argument("--min_patch_coverage", type=float, default=0.6)
    parser.add_argument("--mask_threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    root = Path(args.root)
    mask_dir = Path(args.mask_dir) if args.mask_dir else root / "WordsMask"
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    materials = [m.strip() for m in args.materials.split(",") if m.strip()]
    keys = []
    for part in args.keys.split(","):
        part = part.strip()
        if not part:
            continue
        keys.append(f"{int(part):06d}" if part.isdigit() else part)

    title_font = load_font(30, True)
    head_font = load_font(18, True)
    note_font = load_font(15)
    strip_w = args.display_patch_size * args.patches_per_glyph
    cell_w = args.preview_size + 14 + strip_w
    row_h = args.preview_size + 42
    left_w = 130
    top_h = 116
    W = left_w + cell_w * len(keys) + 42
    H = top_h + row_h * len(materials) + 58
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((32, 26), "Intra-group CLIP Patch Samples", fill=(24, 24, 24), font=title_font)
    draw.text(
        (34, 72),
        f"Method: {args.method} | patches are sampled inside eroded glyph masks; these local patches are encoded by CLIP.",
        fill=(80, 80, 80),
        font=note_font,
    )

    for col, key in enumerate(keys):
        x = left_w + col * cell_w
        draw.text((x + 4, top_h - 32), key, fill=(36, 36, 36), font=head_font)

    records = []
    for row_idx, material in enumerate(materials):
        y = top_h + row_idx * row_h
        draw.text((32, y + 40), material.capitalize(), fill=(36, 36, 36), font=head_font)
        for col, key in enumerate(keys):
            x = left_w + col * cell_w
            rgb, patches = sample_for_key(root, args.method, material, key, mask_dir, args)
            if rgb is None:
                preview = Image.new("RGB", (args.preview_size, args.preview_size), (235, 235, 235))
                strip = patch_strip([], args.display_patch_size, args.patches_per_glyph, "missing")
            else:
                preview = label_tile(resize_preview(rgb, args.preview_size), "glyph", note_font)
                strip = patch_strip(patches, args.display_patch_size, args.patches_per_glyph, "foreground patches")
            sheet.paste(preview, (x, y + 16))
            sheet.paste(strip, (x + args.preview_size + 14, y + 16))
            records.append(
                {
                    "method": args.method,
                    "material": material,
                    "key": key,
                    "patch_count": len(patches),
                }
            )

    out_png = out_dir / f"{args.method}_intragroup_clip_patch_grid.png"
    sheet.save(out_png)
    out_csv = out_dir / f"{args.method}_intragroup_clip_patch_grid.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "material", "key", "patch_count"])
        writer.writeheader()
        writer.writerows(records)
    print(f"[done] {out_png}")
    print(f"[done] {out_csv}")


if __name__ == "__main__":
    main()
