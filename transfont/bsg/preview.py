import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "core"))
sys.path.insert(0, str(REPO_ROOT))

from dataset import SemiTransFontDataset  # noqa: E402


def to_rgb_image(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().cpu().float()
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        arr = (tensor[0].clamp(0, 1).numpy() * 255).astype("uint8")
        return Image.fromarray(arr, "L").convert("RGB")
    if tensor.ndim == 3 and tensor.shape[0] == 3:
        arr = ((tensor.clamp(-1, 1) + 1.0) * 127.5).byte().permute(1, 2, 0).numpy()
        return Image.fromarray(arr, "RGB")
    raise ValueError(f"Unsupported tensor shape: {tuple(tensor.shape)}")


def tile(image: Image.Image, label: str, size: int) -> Image.Image:
    image = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size + 28), (20, 20, 20))
    canvas.paste(image, (0, 28))
    ImageDraw.Draw(canvas).text((8, 8), label, fill=(255, 255, 255))
    return canvas


def make_row(sample: dict, size: int, group: str) -> Image.Image:
    ref = tile(to_rgb_image(sample["ref_img"]), "ref", size)
    mask_ref = tile(to_rgb_image(sample["mask_ref_img"]), "input mask ref", size)
    target = tile(to_rgb_image(sample["target_img"]), "target rgb", size)
    text = str(sample.get("text", "fixed prompt"))
    text_tile = Image.new("RGB", (size, size + 28), (20, 20, 20))
    draw = ImageDraw.Draw(text_tile)
    draw.text((8, 8), f"{group} prompt", fill=(255, 255, 255))
    wrapped = []
    line = ""
    for word in text.split():
        if len(line) + len(word) > 34:
            wrapped.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        wrapped.append(line)
    draw.multiline_text((8, 36), "\n".join(wrapped[:9]), fill=(235, 235, 235), spacing=4)

    row = Image.new("RGB", (size * 4, size + 28), (0, 0, 0))
    for idx, part in enumerate([ref, mask_ref, target, text_tile]):
        row.paste(part, (idx * size, 0))
    return row


def choose_preview_indices(dataset: SemiTransFontDataset, rows: int) -> list[int]:
    groups = {}
    for idx, quad in enumerate(dataset.patch_quads):
        groups.setdefault(dataset._group_for_quad(quad), []).append(idx)
    preferred = [name for name in ("edit", "noedit") if name in groups]
    preferred.extend(name for name in sorted(groups) if name not in preferred)
    if not preferred:
        return list(range(min(rows, len(dataset))))

    counters = {name: 0 for name in preferred}
    indices = []
    while len(indices) < rows:
        progressed = False
        for name in preferred:
            pool = groups[name]
            if not pool:
                continue
            indices.append(pool[counters[name] % len(pool)])
            counters[name] += 1
            progressed = True
            if len(indices) >= rows:
                break
        if not progressed:
            break
    return indices


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview the CFG edit dataloader output.")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "mask_preprocess" / "flame_cfg_edit")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--tile", type=int, default=180)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--min-patches", type=int, default=1)
    parser.add_argument("--max-patches", type=int, default=1)
    args = parser.parse_args()

    if args.out is None:
        args.out = args.dataset / "dataloader_preview.png"

    torch.manual_seed(args.seed)
    ds_args = SimpleNamespace(
        compose_num_patches_min=args.min_patches,
        compose_num_patches_max=args.max_patches,
        compose_within_sample_group=True,
        joint_rgb_alpha_canvas=False,
        joint_single_mask_ref=True,
        ref_quad_view=False,
        rgb_gaussian_padding=False,
        alpha_edge_blur=False,
        rgb_edge_blur=False,
        condition_mask_dilate=1,
        condition_mask_close=1,
        condition_mask_feather=0,
        compose_min_dist=32,
        compose_layout_gap=32,
        compose_final_margin=32,
    )
    dataset = SemiTransFontDataset(str(args.dataset), target_resolution=1024, args=ds_args)
    preview_indices = choose_preview_indices(dataset, args.rows)
    rows = [
        make_row(dataset[idx], args.tile, dataset._group_for_quad(dataset.patch_quads[idx]))
        for idx in preview_indices
    ]
    sheet = Image.new("RGB", (args.tile * 4, (args.tile + 28) * len(rows)), (0, 0, 0))
    for idx, row in enumerate(rows):
        sheet.paste(row, (0, idx * (args.tile + 28)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"saved preview: {args.out}")


if __name__ == "__main__":
    main()

