"""RGBA input, geometry and compositing shared by both material builders."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def image_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_EXTS else []
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def black_to_alpha(path: Path, threshold: int = 8, feather: float = 2.0) -> np.ndarray:
    rgb = np.array(Image.open(path).convert("RGB"))
    brightness = rgb.max(axis=2).astype(np.float32)
    alpha = np.clip((brightness - threshold) / max(1.0, 45.0 - threshold), 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=feather, sigmaY=feather)
    rgba = np.dstack([rgb, np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    rgba[rgba[..., 3] < 3] = 0
    return rgba


def load_rgba(path: Path, alpha_mode: str, threshold: int, feather: float) -> np.ndarray:
    if alpha_mode == "black":
        return black_to_alpha(path, threshold=threshold, feather=feather)

    image = Image.open(path)
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    rgba = np.array(image.convert("RGBA"))
    rgba[rgba[..., 3] < 3] = 0
    if alpha_mode == "existing":
        return rgba
    if has_alpha and int(rgba[..., 3].max()) > 0:
        return rgba
    return black_to_alpha(path, threshold=threshold, feather=feather)


def alpha_bbox(rgba: np.ndarray, pad: int = 8) -> tuple[int, int, int, int]:
    alpha = rgba[..., 3]
    ys, xs = np.where(alpha > 3)
    if len(xs) == 0:
        return 0, 0, rgba.shape[1], rgba.shape[0]
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(rgba.shape[1], int(xs.max()) + 1 + pad)
    y1 = min(rgba.shape[0], int(ys.max()) + 1 + pad)
    return x0, y0, x1, y1


def crop_alpha(rgba: np.ndarray, pad: int = 8) -> np.ndarray:
    x0, y0, x1, y1 = alpha_bbox(rgba, pad=pad)
    return rgba[y0:y1, x0:x1].copy()


def over_rgba(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    sa = src[..., 3:4].astype(np.float32) / 255.0
    da = dst[..., 3:4].astype(np.float32) / 255.0
    out_a = sa + da * (1.0 - sa)
    out_rgb = (src[..., :3].astype(np.float32) * sa + dst[..., :3].astype(np.float32) * da * (1.0 - sa))
    out_rgb = out_rgb / np.maximum(out_a, 1e-6)
    out = np.zeros_like(dst)
    out[..., :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(out_a[..., 0] * 255, 0, 255).astype(np.uint8)
    out[out[..., 3] < 3] = 0
    return out


def paste_center_at(canvas: np.ndarray, src: np.ndarray, cx: float, cy: float) -> None:
    h, w = src.shape[:2]
    x0 = int(round(cx - w / 2))
    y0 = int(round(cy - h / 2))
    x1, y1 = x0 + w, y0 + h
    xa0, ya0 = max(0, x0), max(0, y0)
    xa1, ya1 = min(canvas.shape[1], x1), min(canvas.shape[0], y1)
    if xa1 <= xa0 or ya1 <= ya0:
        return
    sx0, sy0 = xa0 - x0, ya0 - y0
    sx1, sy1 = sx0 + xa1 - xa0, sy0 + ya1 - ya0
    canvas[ya0:ya1, xa0:xa1] = over_rgba(canvas[ya0:ya1, xa0:xa1], src[sy0:sy1, sx0:sx1])


def rotate_bound_rgba(rgba: np.ndarray, angle: float) -> np.ndarray:
    h, w = rgba.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos_v = abs(matrix[0, 0])
    sin_v = abs(matrix[0, 1])
    new_w = int(h * sin_v + w * cos_v)
    new_h = int(h * cos_v + w * sin_v)
    matrix[0, 2] += new_w / 2.0 - center[0]
    matrix[1, 2] += new_h / 2.0 - center[1]
    return cv2.warpAffine(
        rgba,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def flow_warp(rgba: np.ndarray, seed: int, amp: float = 10.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = rgba.shape[:2]
    dx = cv2.resize(rng.normal(0, 1, (7, 7)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(rng.normal(0, 1, (7, 7)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dx = cv2.GaussianBlur(dx, (0, 0), sigmaX=max(10.0, w / 34), sigmaY=max(10.0, h / 34))
    dy = cv2.GaussianBlur(dy, (0, 0), sigmaX=max(10.0, w / 34), sigmaY=max(10.0, h / 34))
    norm = max(float(np.abs(dx).max()), float(np.abs(dy).max()), 1e-6)
    dx = dx / norm * amp
    dy = dy / norm * amp
    yy, xx = np.indices((h, w), dtype=np.float32)
    return cv2.remap(
        rgba,
        xx + dx,
        yy + dy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def black_composite(rgba: Image.Image) -> Image.Image:
    bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
    return Image.alpha_composite(bg, rgba.convert("RGBA")).convert("RGB")
