"""同步增强干净与风格化轮廓，输出 noedit/edit 配对数据。

运行：python -m transfont.data_engine.bsg.build_dataset --core clean.png --target styled.png --out bsg_data"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def read_luma(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L"))
    if mask.shape[:2] != (size, size):
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_LINEAR)
    return mask


def bbox(mask: np.ndarray, pad: int) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 8)
    if len(xs) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    return (
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(mask.shape[1], int(xs.max()) + pad + 1),
        min(mask.shape[0], int(ys.max()) + pad + 1),
    )


def fit_target_to_core(core: np.ndarray, target: np.ndarray, pad: int = 64) -> np.ndarray:
    cx1, cy1, cx2, cy2 = bbox(core, pad)
    tx1, ty1, tx2, ty2 = bbox(target, pad)
    core_crop = core[cy1:cy2, cx1:cx2]
    target_crop = target[ty1:ty2, tx1:tx2]
    if core_crop.size == 0 or target_crop.size == 0:
        return target

    ch, cw = core_crop.shape[:2]
    th, tw = target_crop.shape[:2]
    scale = min(cw / max(1, tw), ch / max(1, th)) * 1.12
    nw = max(8, int(round(tw * scale)))
    nh = max(8, int(round(th * scale)))
    resized = cv2.resize(target_crop, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros_like(core)
    ox = (cx1 + cx2) // 2 - nw // 2
    oy = (cy1 + cy2) // 2 - nh // 2
    x1, y1 = max(0, ox), max(0, oy)
    x2, y2 = min(core.shape[1], ox + nw), min(core.shape[0], oy + nh)
    if x2 > x1 and y2 > y1:
        canvas[y1:y2, x1:x2] = resized[y1 - oy:y2 - oy, x1 - ox:x2 - ox]
    return canvas


def transform_pair(core: np.ndarray, target: np.ndarray, rng: random.Random, size: int) -> tuple[np.ndarray, np.ndarray]:
    angle = rng.uniform(-18, 18)
    scale = rng.uniform(0.86, 1.24)
    sx = rng.uniform(0.92, 1.14)
    sy = rng.uniform(0.86, 1.08)
    tx = rng.randint(-70, 70)
    ty = rng.randint(-90, 80)

    def warp(mask: np.ndarray) -> np.ndarray:
        center = (size / 2.0, size / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, scale)
        stretch = np.array([[sx, 0, (1 - sx) * center[0]], [0, sy, (1 - sy) * center[1]], [0, 0, 1]], dtype=np.float32)
        affine = np.vstack([matrix, [0, 0, 1]]).astype(np.float32)
        matrix = (affine @ stretch)[:2]
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        out = cv2.warpAffine(mask, matrix, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
        _, out = cv2.threshold(out, 32, 255, cv2.THRESH_BINARY)
        return out.astype(np.uint8)

    return warp(core), warp(target)


def bend_swirl_pair(core: np.ndarray, target: np.ndarray, rng: random.Random, size: int) -> tuple[np.ndarray, np.ndarray]:
    bend = rng.uniform(65.0, 150.0)
    twist = rng.uniform(0.55, 1.45)
    phase = rng.uniform(0.0, np.pi * 2.0)
    cx = size * rng.uniform(0.43, 0.57)
    cy = size * rng.uniform(0.43, 0.58)
    radius = size * rng.uniform(0.36, 0.56)
    direction = rng.choice([-1.0, 1.0])

    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    x_norm = (xx - size * 0.5) / max(1.0, size * 0.5)
    curve = np.sin((x_norm + 0.15) * np.pi + phase) * bend
    curve += np.sin((x_norm * 2.0 - 0.2) * np.pi + phase * 0.5) * bend * 0.22

    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy)
    influence = np.clip(1.0 - dist / max(1.0, radius), 0.0, 1.0) ** 2
    angle = direction * twist * influence
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    src_x = cx + cos_a * dx + sin_a * dy
    src_y = cy - sin_a * dx + cos_a * dy - curve

    def warp(mask: np.ndarray) -> np.ndarray:
        warped = cv2.remap(
            mask,
            src_x.astype(np.float32),
            src_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        _, warped = cv2.threshold(warped, 32, 255, cv2.THRESH_BINARY)
        return warped.astype(np.uint8)

    return warp(core), warp(target)


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, "L").save(path)


def save_training_rgba(mask: np.ndarray, path: Path, *, reference=False) -> None:
    """Store target silhouette in alpha, or the reference as opaque grayscale."""
    path.parent.mkdir(parents=True, exist_ok=True)
    luma = Image.fromarray(mask, "L")
    if reference:
        rgba = luma.convert("RGBA")
    else:
        rgba = Image.new("RGBA", luma.size, "white")
        rgba.putalpha(luma)
    rgba.save(path)


def make_preview(out: Path, names: list[str], preview_name: str, tile: int = 160) -> None:
    rows = []
    for name in names:
        noedit = Image.open(out / "noedit" / "rgb" / name).convert("RGB").resize((tile, tile))
        smooth = Image.open(out / "edit" / "smooth_mask" / name).convert("RGB").resize((tile, tile))
        edit = Image.open(out / "edit" / "rgb" / name).convert("RGB").resize((tile, tile))
        row = Image.new("RGB", (tile * 3, tile + 24), (18, 18, 18))
        draw = ImageDraw.Draw(row)
        for idx, (label, img) in enumerate((("noedit target", noedit), ("input clean", smooth), ("edit target", edit))):
            row.paste(img, (idx * tile, 24))
            draw.text((idx * tile + 8, 5), label, fill=(255, 255, 255))
        rows.append(row)
    sheet = Image.new("RGB", (tile * 3, len(rows) * (tile + 24)), (0, 0, 0))
    for idx, row in enumerate(rows):
        sheet.paste(row, (0, idx * (tile + 24)))
    sheet.save(out / preview_name)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Build CFG edit pairs from a clean core mask and a target style mask.")
    parser.add_argument("--core", type=Path, default=Path("mask_preprocess/mask_core_2.png"))
    parser.add_argument("--target", type=Path, default=Path("mask_preprocess/tar_mask.png"))
    parser.add_argument("--out", type=Path, default=Path("mask_preprocess/flame_cfg_edit"))
    parser.add_argument("--start", type=int, default=1000)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260712)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    core = read_luma(args.core, args.size)
    target = read_luma(args.target, args.size)
    target = fit_target_to_core(core, target)

    names = []
    for idx in range(args.count):
        name = f"core2_{args.start + idx:06d}.png"
        clean, edit = transform_pair(core, target, rng, args.size)
        clean, edit = bend_swirl_pair(clean, edit, rng, args.size)
        for sub in ("rgb", "mask", "smooth_mask"):
            save_mask(clean, args.out / "noedit" / sub / name)
        save_mask(edit, args.out / "edit" / "rgb" / name)
        save_mask(edit, args.out / "edit" / "mask" / name)
        save_mask(clean, args.out / "edit" / "smooth_mask" / name)
        save_training_rgba(clean, args.out / "noedit" / "rgba" / name)
        save_training_rgba(edit, args.out / "edit" / "rgba" / name)
        names.append(name)

    save_mask(target, args.out / "ref" / "global_ref.png")
    save_training_rgba(target, args.out / "ref" / "global_ref_rgba.png", reference=True)
    make_preview(args.out, names[: min(12, len(names))], "core2_tar_mask_pair_preview.png")
    print(f"saved {len(names)} paired core2 -> target mask samples to {args.out}")
    print(args.out / "core2_tar_mask_pair_preview.png")


if __name__ == "__main__":
    main()
