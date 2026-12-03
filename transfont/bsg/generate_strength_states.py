import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def read_mask(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if size is not None and (mask.shape[1], mask.shape[0]) != size:
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8)


def signed_distance(mask: np.ndarray) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    return inside - outside


def keep_large_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0:
        return mask
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = np.zeros_like(mask, dtype=np.uint8)
    for idx in range(1, num):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            out[labels == idx] = 1
    return out


def morph_close(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size <= 1:
        return mask
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)


def make_state(
    core_sdf: np.ndarray,
    target_sdf: np.ndarray,
    target_mask: np.ndarray,
    strength: float,
    detail_start: float,
    min_area: int,
    close_kernel: int,
) -> np.ndarray:
    sdf = (1.0 - strength) * core_sdf + strength * target_sdf
    base = (sdf >= 0).astype(np.uint8)

    # Add high-frequency target flame chips only after the main contour has
    # started moving, so low strengths remain close to the clean glyph body.
    if strength > detail_start:
        detail_weight = (strength - detail_start) / max(1e-6, 1.0 - detail_start)
        target_detail = target_mask & (base == 0)
        if detail_weight > 0.35:
            base = np.maximum(base, target_detail.astype(np.uint8))

    base = morph_close(base, close_kernel)
    base = keep_large_components(base, min_area)
    return (base * 255).astype(np.uint8)


def make_sheet(images: list[tuple[str, Image.Image]], out_path: Path, tile: int = 220) -> None:
    rows = []
    resample = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST
    for label, img in images:
        canvas = Image.new("RGB", (tile, tile + 28), (20, 20, 20))
        canvas.paste(img.convert("RGB").resize((tile, tile), resample), (0, 28))
        ImageDraw.Draw(canvas).text((8, 8), label, fill=(255, 255, 255))
        rows.append(canvas)
    cols = min(4, len(rows))
    sheet = Image.new(
        "RGB",
        (cols * tile, ((len(rows) + cols - 1) // cols) * (tile + 28)),
        (10, 10, 10),
    )
    for idx, tile_img in enumerate(rows):
        x = (idx % cols) * tile
        y = (idx // cols) * (tile + 28)
        sheet.paste(tile_img, (x, y))
    sheet.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate controllable intermediate states between clean and stylized masks.")
    parser.add_argument("--core", type=Path, default=Path("mask_core.png"))
    parser.add_argument("--target", type=Path, default=Path("tar_mask.png"))
    parser.add_argument("--out", type=Path, default=Path("strength_states"))
    parser.add_argument("--steps", type=int, default=9)
    parser.add_argument("--detail-start", type=float, default=0.55)
    parser.add_argument("--min-area", type=int, default=20)
    parser.add_argument("--close-kernel", type=int, default=1)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    core = read_mask(args.core)
    target = read_mask(args.target, size=(core.shape[1], core.shape[0]))
    core_sdf = signed_distance(core)
    target_sdf = signed_distance(target)

    preview = []
    for idx in range(args.steps):
        strength = idx / max(1, args.steps - 1)
        state = make_state(
            core_sdf,
            target_sdf,
            target,
            strength=strength,
            detail_start=args.detail_start,
            min_area=args.min_area,
            close_kernel=args.close_kernel,
        )
        name = f"strength_{strength:.2f}.png"
        Image.fromarray(state, "L").save(args.out / name)
        preview.append((f"s={strength:.2f}", Image.fromarray(state, "L")))

    make_sheet(preview, args.out / "preview_strength_states.png")
    print(args.out / "preview_strength_states.png")


if __name__ == "__main__":
    main()
