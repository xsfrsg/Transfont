import argparse
import csv
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
METHODS = ["Ours", "FontCrafter", "FontStudio", "ShapeMatchingGAN"]
METHOD_DIRS = {
    "Ours": "OURs",
    "FontCrafter": "fontCrafter",
    "FontStudio": "fontstudio",
    "ShapeMatchingGAN": "shapemastching gan",
}
MATERIAL_DIR_ALIASES = {
    "flame": {"FontCrafter": "fire", "FontStudio": "fire", "ShapeMatchingGAN": "flame", "Ours": "flame"},
}


def image_files(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def load_font(size: int, bold: bool = False):
    candidates = []
    if bold:
        candidates += [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\timesbd.ttf"]
    candidates += [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\times.ttf", r"C:\Windows\Fonts\calibri.ttf"]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def key_from_name(path: Path) -> str | None:
    hits = re.findall(r"(?<!\d)(\d{6})(?!\d)", path.stem)
    if hits:
        return hits[0]
    hits = re.findall(r"(?<!\d)(\d{3})(?!\d)", path.stem)
    if hits:
        return f"{int(hits[0]):06d}"
    return None


def find_by_key(folder: Path, key: str) -> Path | None:
    files = image_files(folder)
    exact = [p for p in files if key_from_name(p) == key]
    if exact:
        return exact[0]
    short = f"{int(key):06d}"
    fuzzy = [p for p in files if short in p.stem]
    return fuzzy[0] if fuzzy else None


def material_folder(root: Path, method: str, material: str) -> Path:
    method_root = root / METHOD_DIRS[method]
    folder_name = MATERIAL_DIR_ALIASES.get(material, {}).get(method, material)
    return method_root / folder_name


def result_path(root: Path, method: str, material: str, key: str) -> Path | None:
    folder = material_folder(root, method, material)
    if method == "Ours":
        rgba_dir = folder / "rgba_png"
        if not rgba_dir.exists():
            rgba_dir = folder / "rgba"
        return find_by_key(rgba_dir, key)
    return find_by_key(folder, key)


def checkerboard(size: tuple[int, int], block: int = 18) -> Image.Image:
    w, h = size
    out = Image.new("RGB", size, (210, 210, 210))
    draw = ImageDraw.Draw(out)
    for y in range(0, h, block):
        for x in range(0, w, block):
            c = (245, 245, 245) if (x // block + y // block) % 2 == 0 else (178, 178, 178)
            draw.rectangle((x, y, x + block - 1, y + block - 1), fill=c)
    return out


def composite_for_display(path: Path, method: str) -> Image.Image:
    img = Image.open(path)
    if method == "Ours" and img.mode == "RGBA":
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        return Image.alpha_composite(bg, img.convert("RGBA")).convert("RGB")
    if img.mode == "RGBA":
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        return Image.alpha_composite(bg, img.convert("RGBA")).convert("RGB")
    return img.convert("RGB")


def fit_tile(img: Image.Image, size: int, fill=(250, 250, 250)) -> Image.Image:
    img = img.convert("RGB")
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (size, size), fill)
    tile.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return tile


def draw_label(tile: Image.Image, label: str, font) -> Image.Image:
    out = Image.new("RGB", (tile.width, tile.height + 34), (255, 255, 255))
    out.paste(tile, (0, 34))
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, tile.width, 33), fill=(20, 20, 20))
    bbox = draw.textbbox((0, 0), label, font=font)
    draw.text(((tile.width - (bbox[2] - bbox[0])) // 2, 7), label, font=font, fill=(255, 255, 255))
    return out


def read_ref(root: Path, material: str) -> Image.Image:
    ref_dir = root / "OURs" / "OURS reference"
    candidates = [ref_dir / f"{material}.png", root / "else material" / f"{material}.png"]
    if material == "bubble":
        candidates.append(root / "else material" / "Bubble.png")
    for p in candidates:
        if p.exists():
            return composite_for_display(p, "Ours")
    return Image.new("RGB", (512, 512), (0, 0, 0))


def make_trial(root: Path, material: str, key: str, out_path: Path, rng: random.Random, tile: int) -> list[dict]:
    label_font = load_font(18, True)
    title_font = load_font(24, True)
    small_font = load_font(16)
    mask_path = root / "WordsMask" / f"{key}.png"
    ref_tile = draw_label(fit_tile(read_ref(root, material), tile), "Reference", label_font)
    mask_tile = draw_label(fit_tile(Image.open(mask_path).convert("L").convert("RGB"), tile), "Input Mask", label_font)

    method_items = []
    for method in METHODS:
        path = result_path(root, method, material, key)
        if path is None:
            continue
        method_items.append((method, path))
    rng.shuffle(method_items)

    option_labels = [chr(ord("A") + i) for i in range(len(method_items))]
    option_tiles = []
    key_rows = []
    for option, (method, path) in zip(option_labels, method_items):
        img = composite_for_display(path, method)
        option_tiles.append(draw_label(fit_tile(img, tile), f"Result {option}", label_font))
        key_rows.append({"material": material, "mask_key": key, "option": option, "method": method, "path": str(path)})

    gap = 18
    top_h = max(ref_tile.height, mask_tile.height)
    row1 = Image.new("RGB", (tile * 2 + gap, top_h), "white")
    row1.paste(ref_tile, (0, 0))
    row1.paste(mask_tile, (tile + gap, 0))

    row2_w = len(option_tiles) * tile + max(0, len(option_tiles) - 1) * gap
    row2_h = option_tiles[0].height if option_tiles else top_h
    row2 = Image.new("RGB", (row2_w, row2_h), "white")
    x = 0
    for option_tile in option_tiles:
        row2.paste(option_tile, (x, 0))
        x += tile + gap

    width = max(row1.width, row2.width) + 60
    height = 58 + row1.height + 22 + row2.height + 70
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    title = f"Trial: {material.capitalize()} / mask {key}"
    draw.text((30, 18), title, font=title_font, fill=(0, 0, 0))
    y = 58
    sheet.paste(row1, (30, y))
    y += row1.height + 22
    sheet.paste(row2, (30, y))
    y += row2.height + 14
    draw.text((30, y), "Rate each result from 1 to 5: material fidelity, shape readability, compositing quality, and overall preference.", font=small_font, fill=(70, 70, 70))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return key_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build blinded user-study trial sheets from existing metric outputs.")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2] / "outputs/evaluation_inputs"))
    parser.add_argument("--materials", default="bubble,flame,ice")
    parser.add_argument("--mask_keys", default="000012,000020")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "outputs/user_study_preview"))
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--tile", type=int, default=256)
    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    rng = random.Random(args.seed)
    materials = [x.strip() for x in args.materials.split(",") if x.strip()]
    mask_keys = [x.strip().zfill(6) for x in args.mask_keys.split(",") if x.strip()]

    key_rows = []
    score_rows = []
    choice_rows = []
    trial_idx = 1
    for material in materials:
        for key in mask_keys:
            trial_name = f"trial_{trial_idx:03d}_{material}_{key}.png"
            rows = make_trial(root, material, key, out / "trials" / trial_name, rng, args.tile)
            for row in rows:
                row["trial"] = f"trial_{trial_idx:03d}"
                row["trial_image"] = trial_name
                key_rows.append(row)
                score_rows.append(
                    {
                        "participant_id": "",
                        "trial": f"trial_{trial_idx:03d}",
                        "material": material,
                        "mask_key": key,
                        "option": row["option"],
                        "material_fidelity_1_5": "",
                        "shape_readability_1_5": "",
                        "compositing_quality_1_5": "",
                        "overall_preference_0_1": "",
                    }
                )
            choice_rows.append(
                {
                    "participant_id": "",
                    "trial": f"trial_{trial_idx:03d}",
                    "trial_image": trial_name,
                    "material": material,
                    "mask_key": key,
                    "best_material_fidelity_A_B_C_D": "",
                    "best_shape_readability_A_B_C_D": "",
                    "best_compositing_quality_A_B_C_D": "",
                    "overall_best_A_B_C_D": "",
                }
            )
            trial_idx += 1

    with (out / "answer_key.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["trial", "trial_image", "material", "mask_key", "option", "method", "path"])
        writer.writeheader()
        writer.writerows(key_rows)
    with (out / "score_template.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "participant_id",
                "trial",
                "material",
                "mask_key",
                "option",
                "material_fidelity_1_5",
                "shape_readability_1_5",
                "compositing_quality_1_5",
                "overall_preference_0_1",
            ],
        )
        writer.writeheader()
        writer.writerows(score_rows)
    with (out / "choice_template.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "participant_id",
                "trial",
                "trial_image",
                "material",
                "mask_key",
                "best_material_fidelity_A_B_C_D",
                "best_shape_readability_A_B_C_D",
                "best_compositing_quality_A_B_C_D",
                "overall_best_A_B_C_D",
            ],
        )
        writer.writeheader()
        writer.writerows(choice_rows)
    print(f"[done] trials: {out / 'trials'}")
    print(f"[done] key: {out / 'answer_key.csv'}")
    print(f"[done] score template: {out / 'score_template.csv'}")
    print(f"[done] choice template: {out / 'choice_template.csv'}")


if __name__ == "__main__":
    main()
