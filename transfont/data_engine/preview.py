from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "core"))
sys.path.insert(0, str(PROJECT_ROOT))
from dataset import SemiTransFontDataset


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset" / "bubble_000000_single500_cross250_cycle128_swirl_dataset_878_pipeline"
OUT_DIR = ROOT / "dataset" / "debug" / "debug_mixed_bubble_cycle_dataloader_preview"


def tensor_to_rgb(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().cpu().float()
    arr = ((tensor + 1.0) / 2.0).clamp(0, 1)
    arr = (arr.permute(1, 2, 0).numpy() * 255.0).astype("uint8")
    return Image.fromarray(arr, mode="RGB")


def tensor_to_l(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().cpu().float().squeeze(0).clamp(0, 1)
    arr = (tensor.numpy() * 255.0).astype("uint8")
    return Image.fromarray(arr, mode="L")


def checkerboard(size: tuple[int, int], block: int = 16) -> Image.Image:
    w, h = size
    out = Image.new("RGB", size, (210, 210, 210))
    light = Image.new("RGB", (block, block), (245, 245, 245))
    dark = Image.new("RGB", (block, block), (180, 180, 180))
    for y in range(0, h, block):
        for x in range(0, w, block):
            out.paste(light if ((x // block + y // block) % 2 == 0) else dark, (x, y))
    return out


def rgba_on_checkerboard(rgb: Image.Image, alpha: Image.Image) -> Image.Image:
    rgba = rgb.convert("RGBA")
    rgba.putalpha(alpha)
    bg = checkerboard(rgba.size).convert("RGBA")
    return Image.alpha_composite(bg, rgba).convert("RGB")


def resize_tile(image: Image.Image, tile: int = 256, nearest: bool = False) -> Image.Image:
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    return image.resize((tile, tile), resample)


def make_row(ref_img: Image.Image, target_img: Image.Image, alpha: Image.Image, mask: Image.Image, tile: int = 256) -> Image.Image:
    rgba_preview = rgba_on_checkerboard(target_img, alpha)
    tiles = [
        resize_tile(ref_img, tile),
        resize_tile(target_img, tile),
        resize_tile(alpha.convert("RGB"), tile, nearest=True),
        resize_tile(mask.convert("RGB"), tile, nearest=True),
        resize_tile(rgba_preview, tile),
    ]
    row = Image.new("RGB", (tile * len(tiles), tile), (0, 0, 0))
    for i, img in enumerate(tiles):
        row.paste(img, (i * tile, 0))
    return row


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(
        rgb_gaussian_padding=True,
        rgb_padding_blur=21,
        rgb_padding_dilate=11,
        rgb_padding_inner=5,
        rgb_padding_softness=0.05,
        rgb_padding_max_weight=0.18,
        rgb_padding_alpha_threshold=1.0 / 255.0,
        alpha_edge_blur=True,
        alpha_edge_blur_kernel=5,
        alpha_edge_blur_sigma=1.2,
        alpha_edge_band=9,
        rgb_edge_blur=False,
        rgb_edge_blur_kernel=5,
        rgb_edge_band=9,
        rgb_edge_blur_strength=0.5,
        compose_compact_strength=0.45,
    )
    dataset = SemiTransFontDataset(
        dataset_dir=str(DATASET_DIR),
        target_resolution=1024,
        min_dist=20,
        final_margin=10,
        args=args,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0)
    rows = []
    for idx, batch in enumerate(loader):
        if idx >= 8:
            break
        ref_img = tensor_to_rgb(batch["ref_img"][0])
        target_img = tensor_to_rgb(batch["target_img"][0])
        alpha = tensor_to_l(batch["target_alpha"][0])
        mask = tensor_to_l(batch["smooth_mask"][0])
        row = make_row(ref_img, target_img, alpha, mask)
        row.save(OUT_DIR / f"sample_{idx:02d}_row.png")
        rows.append(row)

    sheet = Image.new("RGB", (rows[0].width, sum(row.height for row in rows)), (0, 0, 0))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    sheet.save(OUT_DIR / "dataloader_preview_sheet.png")
    print(f"dataset length: {len(dataset)}")
    print(f"saved preview: {OUT_DIR / 'dataloader_preview_sheet.png'}")


if __name__ == "__main__":
    main()

