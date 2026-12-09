from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
SUBDIRS = ("rgba", "black", "rgb", "mask", "smooth_mask", "ref")
MINIMAL_SUBDIRS = ("rgba", "mask", "ref")
RGBA_REF_SUBDIRS = ("rgba", "ref")


def image_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_EXTS else []
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def ensure_dirs(root: Path, minimal_layout: bool = False, rgba_ref_layout: bool = False, include_smooth_mask: bool = False) -> None:
    subdirs = RGBA_REF_SUBDIRS if rgba_ref_layout else (MINIMAL_SUBDIRS if minimal_layout else SUBDIRS)
    for name in subdirs:
        (root / name).mkdir(parents=True, exist_ok=True)
    if include_smooth_mask:
        (root / "smooth_mask").mkdir(parents=True, exist_ok=True)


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


def crop_bbox(arr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    return arr[y0:y1, x0:x1].copy()


def mask_bbox(mask: np.ndarray, pad: int = 8) -> tuple[int, int, int, int]:
    if mask.ndim == 3:
        mask_arr = mask[..., 3] if mask.shape[2] >= 4 else mask.max(axis=2)
    else:
        mask_arr = mask
    ys, xs = np.where(mask_arr > 3)
    if len(xs) == 0:
        return 0, 0, mask_arr.shape[1], mask_arr.shape[0]
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(mask_arr.shape[1], int(xs.max()) + 1 + pad)
    y1 = min(mask_arr.shape[0], int(ys.max()) + 1 + pad)
    return x0, y0, x1, y1


def union_bbox(*bboxes: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x0 = max(0, min(b[0] for b in bboxes))
    y0 = max(0, min(b[1] for b in bboxes))
    x1 = min(width, max(b[2] for b in bboxes))
    y1 = min(height, max(b[3] for b in bboxes))
    return x0, y0, x1, y1


def paired_bbox(rgba: np.ndarray, mask: np.ndarray | None, pad: int = 8) -> tuple[int, int, int, int]:
    rgba_box = alpha_bbox(rgba, pad=pad)
    if mask is None:
        return rgba_box
    return union_bbox(rgba_box, mask_bbox(mask, pad=pad), width=rgba.shape[1], height=rgba.shape[0])


def resize_keep_nonempty(rgba: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width = max(2, int(size[0]))
    height = max(2, int(size[1]))
    return cv2.resize(rgba, (width, height), interpolation=cv2.INTER_LINEAR)


def scale_rgba_xy(rgba: np.ndarray, sx: float = 1.0, sy: float = 1.0) -> np.ndarray:
    sx = float(sx)
    sy = float(sy)
    if abs(sx - 1.0) < 1e-6 and abs(sy - 1.0) < 1e-6:
        return rgba
    h, w = rgba.shape[:2]
    nw = max(2, int(round(w * sx)))
    nh = max(2, int(round(h * sy)))
    return cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_LINEAR)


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


def paste_center(canvas: np.ndarray, patch: np.ndarray, shift: tuple[int, int]) -> None:
    h, w = patch.shape[:2]
    x0 = canvas.shape[1] // 2 - w // 2 + int(shift[0])
    y0 = canvas.shape[0] // 2 - h // 2 + int(shift[1])
    x1, y1 = x0 + w, y0 + h
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(canvas.shape[1], x1), min(canvas.shape[0], y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    px0, py0 = cx0 - x0, cy0 - y0
    px1, py1 = px0 + cx1 - cx0, py0 + cy1 - cy0
    src = patch[py0:py1, px0:px1].astype(np.float32)
    dst = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    sa = src[..., 3:4] / 255.0
    da = dst[..., 3:4] / 255.0
    out_a = sa + da * (1.0 - sa)
    out_rgb = (src[..., :3] * sa + dst[..., :3] * da * (1.0 - sa)) / np.maximum(out_a, 1e-6)
    out = np.zeros_like(dst)
    out[..., :3] = np.clip(out_rgb, 0, 255)
    out[..., 3:4] = np.clip(out_a * 255.0, 0, 255)
    canvas[cy0:cy1, cx0:cx1] = out.astype(np.uint8)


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


def swirl_bend_warp(
    rgba: np.ndarray,
    seed: int,
    canvas_size: int = 1120,
    bend_min: float = 145.0,
    bend_max: float = 235.0,
    twist_min: float = 2.0,
    twist_max: float = 3.3,
    rotation_min: float = -112.0,
    rotation_max: float = -62.0,
    crop_input: bool = True,
    crop_result: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = crop_alpha(rgba, pad=4) if crop_input else rgba
    canvas = np.zeros((canvas_size, canvas_size, 4), np.uint8)
    paste_center_at(canvas, base, canvas_size / 2, canvas_size / 2)

    height, width = canvas.shape[:2]
    yy, xx = np.indices((height, width), dtype=np.float32)
    cx = width * float(rng.uniform(0.45, 0.56))
    cy = height * float(rng.uniform(0.47, 0.57))
    x = xx - cx
    y = yy - cy

    phase = float(rng.uniform(0.0, math.tau))
    bend_amp = float(rng.uniform(bend_min, bend_max))
    y_bent = y - bend_amp * np.sin((x / max(width, 1)) * math.pi * 1.45 + phase)

    r = np.sqrt(x * x + y_bent * y_bent)
    theta = np.arctan2(y_bent, x)
    radius = float(rng.uniform(390.0, 520.0))
    twist = float(rng.uniform(twist_min, twist_max)) * (-1.0 if rng.random() < 0.5 else 1.0)
    theta_src = theta - twist * np.exp(-(r / radius) ** 2)

    pinch = 1.0 + float(rng.uniform(-0.12, 0.10)) * np.exp(-(r / (radius * 0.82)) ** 2)
    sx = cx + np.cos(theta_src) * r * pinch
    sy = cy + np.sin(theta_src) * r * pinch

    warped = cv2.remap(
        canvas,
        sx.astype(np.float32),
        sy.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    warped = flow_warp(warped, seed + 17, amp=float(rng.uniform(6.0, 14.0)))
    warped = rotate_bound_rgba(warped, float(rng.uniform(rotation_min, rotation_max)))
    return crop_alpha(warped, pad=22) if crop_result else warped


def simple_swirl(rgba: np.ndarray, strength: float, radius_ratio: float, center_jitter: tuple[float, float]) -> np.ndarray:
    h, w = rgba.shape[:2]
    # Swirling a tightly alpha-cropped patch in-place clips pixels whenever the
    # angular displacement sends them beyond the original patch bounds. Pad by
    # the largest source-point radius around the swirl center so every rotated
    # point remains inside the remap canvas.
    cx0 = w * float(center_jitter[0])
    cy0 = h * float(center_jitter[1])
    max_radius = max(
        math.hypot(px - cx0, py - cy0)
        for px, py in ((0.0, 0.0), (float(w), 0.0), (0.0, float(h)), (float(w), float(h)))
    )
    pad = int(math.ceil(max_radius)) + 2
    padded = np.zeros((h + 2 * pad, w + 2 * pad, rgba.shape[2]), dtype=rgba.dtype)
    padded[pad:pad + h, pad:pad + w] = rgba

    out_h, out_w = padded.shape[:2]
    yy, xx = np.indices((out_h, out_w), dtype=np.float32)
    cx = pad + cx0
    cy = pad + cy0
    x = xx - cx
    y = yy - cy
    r = np.sqrt(x * x + y * y)
    theta = np.arctan2(y, x)
    # Keep the deformation scale tied to the unpadded source dimensions.
    radius = max(w, h) * max(0.05, radius_ratio)
    theta_src = theta - strength * np.exp(-((r / radius) ** 2))
    map_x = cx + np.cos(theta_src) * r
    map_y = cy + np.sin(theta_src) * r
    return cv2.remap(
        padded,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def rotate_rgba(rgba: np.ndarray, angle: float) -> np.ndarray:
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


def fit_to_canvas(patch: np.ndarray, canvas_size: int, margin: int) -> np.ndarray:
    h, w = patch.shape[:2]
    max_side = max(2, canvas_size - 2 * margin)
    scale = min(1.0, max_side / max(h, w, 1))
    if scale >= 0.999:
        return patch
    return resize_keep_nonempty(patch, (round(w * scale), round(h * scale)))


def fixed_output_rgba(patch: np.ndarray, size: int) -> np.ndarray:
    if size <= 0:
        return patch
    patch = crop_alpha(patch, pad=8)
    h, w = patch.shape[:2]
    max_side = max(2, size - 2 * max(8, size // 32))
    scale = max_side / max(h, w, 1)
    patch = resize_keep_nonempty(patch, (round(w * scale), round(h * scale)))
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    paste_center(canvas, patch, (0, 0))
    canvas[canvas[..., 3] < 3] = 0
    return canvas


def normalize_patch_max_side(patch: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return patch
    patch = crop_alpha(patch, pad=8)
    h, w = patch.shape[:2]
    scale = max(2, int(max_side)) / max(h, w, 1)
    return resize_keep_nonempty(patch, (round(w * scale), round(h * scale)))


def mask_to_rgba(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(np.uint8)
    return np.dstack([mask, mask, mask, mask])


def fixed_output_pair(rgba_patch: np.ndarray, mask_patch: np.ndarray | None, size: int) -> tuple[np.ndarray, np.ndarray | None]:
    if size <= 0:
        return rgba_patch, mask_patch
    bbox = paired_bbox(rgba_patch, mask_patch, pad=8)
    rgba_patch = crop_bbox(rgba_patch, bbox)
    if mask_patch is not None:
        mask_patch = crop_bbox(mask_patch, bbox)
    h, w = rgba_patch.shape[:2]
    max_side = max(2, size - 2 * max(8, size // 32))
    scale = max_side / max(h, w, 1)
    new_size = (round(w * scale), round(h * scale))
    rgba_patch = resize_keep_nonempty(rgba_patch, new_size)
    if mask_patch is not None:
        mask_patch = resize_keep_nonempty(mask_patch, new_size)
    rgba_canvas = np.zeros((size, size, 4), dtype=np.uint8)
    paste_center(rgba_canvas, rgba_patch, (0, 0))
    rgba_canvas[rgba_canvas[..., 3] < 3] = 0
    if mask_patch is None:
        return rgba_canvas, None
    mask_canvas = np.zeros((size, size, 4), dtype=np.uint8)
    paste_center(mask_canvas, mask_patch, (0, 0))
    mask_canvas[mask_canvas[..., 3] < 3] = 0
    return rgba_canvas, mask_canvas


def make_variant(base_rgba: np.ndarray, rng: random.Random, args: argparse.Namespace, variant: int, base_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict, np.ndarray | None]:
    source_bbox = paired_bbox(base_rgba, base_mask, pad=args.crop_pad)
    patch = crop_bbox(base_rgba, source_bbox)
    mask_patch = None
    if base_mask is not None:
        mask_patch = mask_to_rgba(crop_bbox(base_mask, source_bbox))
    if args.pre_normalize_size > 0:
        h, w = patch.shape[:2]
        scale = max(2, int(args.pre_normalize_size)) / max(h, w, 1)
        new_size = (round(w * scale), round(h * scale))
        patch = resize_keep_nonempty(patch, new_size)
        if mask_patch is not None:
            mask_patch = resize_keep_nonempty(mask_patch, new_size)
    if variant == 0 and args.keep_first_identity:
        params = {
            "variant": variant,
            "identity": True,
            "pre_normalize_size": args.pre_normalize_size,
            "scale": 1.0,
            "scale_x": args.base_scale_x,
            "scale_y": args.base_scale_y,
            "rotation": 0.0,
            "swirl_strength": 0.0,
            "warp_mode": args.warp_mode,
            "shift": [0, 0],
        }
    else:
        params = {
            "variant": variant,
            "identity": False,
            "pre_normalize_size": args.pre_normalize_size,
            "scale": rng.uniform(args.scale_min, args.scale_max),
            "scale_x": args.base_scale_x * rng.uniform(args.scale_x_min, args.scale_x_max),
            "scale_y": args.base_scale_y * rng.uniform(args.scale_y_min, args.scale_y_max),
            "rotation": rng.uniform(args.rotate_min, args.rotate_max),
            "swirl_strength": rng.uniform(args.swirl_min, args.swirl_max) * (-1.0 if rng.random() < 0.5 else 1.0),
            "swirl_radius_ratio": rng.uniform(args.swirl_radius_min, args.swirl_radius_max),
            "swirl_center": [rng.uniform(0.42, 0.58), rng.uniform(0.42, 0.58)],
            "bend": rng.uniform(args.bend_min, args.bend_max),
            "twist": rng.uniform(args.twist_min, args.twist_max),
            "warp_mode": args.warp_mode,
            "shift": [rng.randint(-args.shift, args.shift), rng.randint(-args.shift, args.shift)],
            "flip_lr": rng.random() < args.flip_prob,
        }

    patch = scale_rgba_xy(patch, sx=params["scale"], sy=params["scale"])
    if mask_patch is not None:
        mask_patch = scale_rgba_xy(mask_patch, sx=params["scale"], sy=params["scale"])
    patch = scale_rgba_xy(patch, sx=params["scale_x"], sy=params["scale_y"])
    if mask_patch is not None:
        mask_patch = scale_rgba_xy(mask_patch, sx=params["scale_x"], sy=params["scale_y"])
    if params.get("flip_lr", False):
        patch = np.ascontiguousarray(patch[:, ::-1])
        if mask_patch is not None:
            mask_patch = np.ascontiguousarray(mask_patch[:, ::-1])
    if args.warp_mode == "bend" and not params.get("identity", False):
        bend_seed = int(rng.randint(0, 2**31 - 1))
        params["bend_seed"] = bend_seed
        patch = swirl_bend_warp(
            patch,
            seed=bend_seed,
            canvas_size=args.canvas_size,
            bend_min=args.bend_min,
            bend_max=args.bend_max,
            twist_min=args.twist_min,
            twist_max=args.twist_max,
            rotation_min=args.rotation_min,
            rotation_max=args.rotation_max,
            crop_input=mask_patch is None,
            crop_result=mask_patch is None,
        )
        if mask_patch is not None:
            mask_patch = swirl_bend_warp(
                mask_patch,
                seed=bend_seed,
                canvas_size=args.canvas_size,
                bend_min=args.bend_min,
                bend_max=args.bend_max,
                twist_min=args.twist_min,
                twist_max=args.twist_max,
                rotation_min=args.rotation_min,
                rotation_max=args.rotation_max,
                crop_input=False,
                crop_result=False,
            )
            bbox = paired_bbox(patch, mask_patch, pad=22)
            patch = crop_bbox(patch, bbox)
            mask_patch = crop_bbox(mask_patch, bbox)
    elif abs(params["swirl_strength"]) > 1e-6:
        patch = simple_swirl(
            patch,
            strength=params["swirl_strength"],
            radius_ratio=params["swirl_radius_ratio"],
            center_jitter=tuple(params["swirl_center"]),
        )
        if mask_patch is not None:
            mask_patch = simple_swirl(
                mask_patch,
                strength=params["swirl_strength"],
                radius_ratio=params["swirl_radius_ratio"],
                center_jitter=tuple(params["swirl_center"]),
            )
    if args.warp_mode != "bend" and abs(params["rotation"]) > 1e-6:
        patch = rotate_rgba(patch, params["rotation"])
        if mask_patch is not None:
            mask_patch = rotate_rgba(mask_patch, params["rotation"])
    if mask_patch is None:
        patch = fixed_output_rgba(patch, args.fixed_output_size)
    else:
        patch, mask_patch = fixed_output_pair(patch, mask_patch, args.fixed_output_size)
    bbox = paired_bbox(patch, mask_patch, pad=args.crop_pad)
    patch = crop_bbox(patch, bbox)
    if mask_patch is not None:
        mask_patch = crop_bbox(mask_patch, bbox)
    h, w = patch.shape[:2]
    max_side = max(2, args.size - 2 * args.margin)
    scale = min(1.0, max_side / max(h, w, 1))
    if scale < 0.999:
        new_size = (round(w * scale), round(h * scale))
        patch = resize_keep_nonempty(patch, new_size)
        if mask_patch is not None:
            mask_patch = resize_keep_nonempty(mask_patch, new_size)

    canvas = np.zeros((args.size, args.size, 4), dtype=np.uint8)
    paste_center(canvas, patch, tuple(params["shift"]))
    canvas[canvas[..., 3] < 3] = 0
    if mask_patch is None:
        return canvas, params, None
    mask_canvas = np.zeros((args.size, args.size, 4), dtype=np.uint8)
    paste_center(mask_canvas, mask_patch, tuple(params["shift"]))
    mask_canvas[mask_canvas[..., 3] < 3] = 0
    return canvas, params, mask_canvas[..., 3]


def black_composite(rgba: Image.Image) -> Image.Image:
    bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
    return Image.alpha_composite(bg, rgba.convert("RGBA")).convert("RGB")


def make_smooth_mask(mask: Image.Image, threshold: int = 8) -> Image.Image:
    mask = mask.convert("L")
    hard = mask.point(lambda p: 255 if p > threshold else 0, mode="L")
    soft = hard.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(3.0))
    base = mask.point(lambda p: int(p * 0.55), mode="L")
    return Image.composite(soft, base, soft).convert("L")


def save_sample(out: Path, name: str, rgba_arr: np.ndarray, minimal_layout: bool = False, rgba_ref_layout: bool = False, smooth_mask_arr: np.ndarray | None = None) -> None:
    rgba = Image.fromarray(rgba_arr)
    alpha = rgba.getchannel("A")
    black = black_composite(rgba)
    rgba.save(out / "rgba" / name)
    if smooth_mask_arr is not None:
        Image.fromarray(smooth_mask_arr.astype(np.uint8), mode="L").save(out / "smooth_mask" / name)
    if not rgba_ref_layout:
        alpha.save(out / "mask" / name)
    if not minimal_layout and not rgba_ref_layout:
        black.save(out / "black" / name)
        black.save(out / "rgb" / name)
        if smooth_mask_arr is None:
            make_smooth_mask(alpha).save(out / "smooth_mask" / name)


def make_preview(out: Path, names: list[str], path: Path, cols: int = 8, tile: int = 160) -> None:
    rows = max(1, math.ceil(len(names) / cols))
    sheet = Image.new("RGB", (cols * tile, rows * tile), (24, 24, 24))
    for i, name in enumerate(names):
        black_path = out / "black" / name
        if black_path.exists():
            img = Image.open(black_path).convert("RGB")
        else:
            img = black_composite(Image.open(out / "rgba" / name).convert("RGBA"))
        img.thumbnail((tile - 10, tile - 10), Image.Resampling.LANCZOS)
        x = (i % cols) * tile + (tile - img.width) // 2
        y = (i // cols) * tile + (tile - img.height) // 2
        sheet.paste(img, (x, y))
    sheet.save(path, quality=92)


def collect_sources(srcs: list[Path], src_dir: Path | None) -> list[Path]:
    files: list[Path] = []
    for src in srcs:
        files.extend(image_files(src))
    if src_dir is not None:
        files.extend(image_files(src_dir))
    seen = set()
    unique = []
    for path in files:
        key = str(path.resolve()).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def load_mask_source(path: Path, size: tuple[int, int]) -> np.ndarray:
    mask = np.array(Image.open(path).convert("L"))
    if (mask.shape[1], mask.shape[0]) != size:
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR)
    return mask.astype(np.uint8)


def build_dataset(args: argparse.Namespace) -> None:
    sources = collect_sources(args.src, args.src_dir)
    if not sources:
        raise FileNotFoundError("No source images found. Pass --src image.png or --src-dir folder.")

    if args.out.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.out} already exists. Pass --overwrite to rebuild it.")
        shutil.rmtree(args.out)
    ensure_dirs(
        args.out,
        minimal_layout=args.minimal_layout,
        rgba_ref_layout=args.rgba_ref_layout,
        include_smooth_mask=args.mask_src is not None,
    )

    rng = random.Random(args.seed)
    manifest = []
    out_index = 0
    first_rgba = None
    for source_index, source_path in enumerate(sources):
        base_rgba = load_rgba(source_path, args.alpha_mode, args.black_threshold, args.black_feather)
        base_mask = load_mask_source(args.mask_src, (base_rgba.shape[1], base_rgba.shape[0])) if args.mask_src is not None else None
        if first_rgba is None:
            first_rgba = base_rgba.copy()
        for variant in range(args.count_per_source):
            local_rng = random.Random(rng.randint(0, 2**31 - 1) + source_index * 1009 + variant)
            rgba_arr, params, smooth_mask_arr = make_variant(base_rgba, local_rng, args, variant, base_mask=base_mask)
            name = f"{out_index:06d}.png"
            save_sample(
                args.out,
                name,
                rgba_arr,
                minimal_layout=args.minimal_layout,
                rgba_ref_layout=args.rgba_ref_layout,
                smooth_mask_arr=smooth_mask_arr,
            )
            manifest.append(
                {
                    "file": name,
                    "source": str(source_path),
                    "source_index": source_index,
                    "params": params,
                }
            )
            out_index += 1

    # Keep the material reference as the untouched source image. The reference
    # should describe appearance only; shape is supplied by the glyph mask.
    ref_rgba = Image.fromarray(first_rgba)
    ref_rgba.save(args.out / "ref" / "global_ref_rgba.png")
    black_composite(ref_rgba).save(args.out / "ref" / "global_ref.png")

    dataset_format = {
        "layout": "SemiTransFontDataset",
        "samples": out_index,
        "sources": [str(p) for p in sources],
        "count_per_source": args.count_per_source,
        "target_size": [args.size, args.size],
        "pre_normalize_size": int(args.pre_normalize_size),
        "rgb_premultiplied": True,
        "minimal_layout": bool(args.minimal_layout),
        "rgba_ref_layout": bool(args.rgba_ref_layout),
        "external_smooth_mask_source": str(args.mask_src) if args.mask_src is not None else None,
        "rgb": "black composite from RGBA, kept aligned with current training convention",
        "black": "RGBA composited on black",
        "mask": "derived on the fly from RGBA alpha when mask/ is absent",
        "smooth_mask": "synchronized external mask transform when --mask-src is provided; otherwise generated on the fly from condition mask when smooth_mask/ is absent",
        "ref": "global_ref_rgba.png plus black-composited global_ref.png from the untouched first source",
        "generation": f"{args.warp_mode} alpha-aware warp plus scale, shift, and optional horizontal flip",
    }
    (args.out / "dataset_format.json").write_text(json.dumps(dataset_format, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "manifest_simple_swirl.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    preview_names = [m["file"] for m in manifest[:: max(1, len(manifest) // 48)]][:48]
    make_preview(args.out, preview_names, args.out / "preview_simple_swirl.jpg")
    print(f"Saved dataset: {args.out}")
    print(f"Sources: {len(sources)}, samples: {out_index}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a simple swirl augmented RGBA material dataset.")
    parser.add_argument("--src", type=Path, action="append", default=[], help="Source image or folder. Can be repeated.")
    parser.add_argument("--src-dir", type=Path, default=None, help="Optional source image folder.")
    parser.add_argument("--mask-src", type=Path, default=None, help="Optional hand-drawn grayscale mask aligned to the source image; transformed synchronously and saved to smooth_mask/.")
    parser.add_argument("--out", type=Path, required=True, help="Output dataset folder.")
    parser.add_argument("--count-per-source", type=int, default=80)
    parser.add_argument("--size", type=int, default=720)
    parser.add_argument("--seed", type=int, default=20260707)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--alpha-mode", choices=("auto", "existing", "black"), default="auto")
    parser.add_argument("--black-threshold", type=int, default=8)
    parser.add_argument("--black-feather", type=float, default=2.0)
    parser.add_argument("--keep-first-identity", action="store_true")
    parser.add_argument("--minimal-layout", action="store_true", help="Only write rgba/, mask/, and ref/; dataloader derives rgb/black/smooth_mask on the fly.")
    parser.add_argument("--rgba-ref-layout", action="store_true", help="Only write rgba/ and ref/; dataloader derives condition mask from RGBA alpha.")
    parser.add_argument("--warp-mode", choices=("simple", "bend"), default="simple")
    parser.add_argument("--canvas-size", type=int, default=1120)
    parser.add_argument("--pre-normalize-size", type=int, default=0, help="Normalize the cropped source alpha bbox to this max side before scale/warp. 0 disables it.")
    parser.add_argument("--fixed-output-size", type=int, default=0)
    parser.add_argument("--bend-min", type=float, default=145.0)
    parser.add_argument("--bend-max", type=float, default=235.0)
    parser.add_argument("--twist-min", type=float, default=2.0)
    parser.add_argument("--twist-max", type=float, default=3.3)
    parser.add_argument("--rotation-min", type=float, default=-112.0)
    parser.add_argument("--rotation-max", type=float, default=-62.0)
    parser.add_argument("--base-scale-x", type=float, default=1.0)
    parser.add_argument("--base-scale-y", type=float, default=1.0)
    parser.add_argument("--scale-min", type=float, default=0.82)
    parser.add_argument("--scale-max", type=float, default=1.18)
    parser.add_argument("--scale-x-min", type=float, default=0.90)
    parser.add_argument("--scale-x-max", type=float, default=1.12)
    parser.add_argument("--scale-y-min", type=float, default=0.90)
    parser.add_argument("--scale-y-max", type=float, default=1.12)
    parser.add_argument("--rotate-min", type=float, default=-70.0)
    parser.add_argument("--rotate-max", type=float, default=70.0)
    parser.add_argument("--swirl-min", type=float, default=0.35)
    parser.add_argument("--swirl-max", type=float, default=1.25)
    parser.add_argument("--swirl-radius-min", type=float, default=0.45)
    parser.add_argument("--swirl-radius-max", type=float, default=0.85)
    parser.add_argument("--flip-prob", type=float, default=0.35)
    parser.add_argument("--shift", type=int, default=28)
    parser.add_argument("--crop-pad", type=int, default=12)
    parser.add_argument("--margin", type=int, default=28)
    return parser.parse_args(argv)


def main() -> None:
    build_dataset(parse_args())


if __name__ == "__main__":
    main()
