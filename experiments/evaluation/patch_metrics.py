import argparse
import csv
import hashlib
import json
import math
import re
import random
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate transparent glyph results with eroded-mask patch sampling: "
            "reference style FID, alpha-mask IoU, and intra-method style consistency."
        )
    )
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2] / "outputs/evaluation_inputs"))
    parser.add_argument("--method", default="OURs")
    parser.add_argument("--materials", default="glass,ice,tape,flame")
    parser.add_argument("--mask_dir", default=None)
    parser.add_argument(
        "--ref_dir",
        default=None,
        help="Optional material-reference directory. If set, uses <material>.png/jpg/etc from this folder before method inputs.",
    )
    parser.add_argument("--output_dir", default="metric_outputs")
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--patches_per_image", type=int, default=64)
    parser.add_argument("--patches_per_ref", type=int, default=512)
    parser.add_argument("--erode_kernel", type=int, default=17)
    parser.add_argument(
        "--min_patch_coverage",
        type=float,
        default=0.6,
        help="Minimum valid-mask ratio inside each sampled patch; filters thin strokes whose patches would touch boundaries/background.",
    )
    parser.add_argument(
        "--min_patches_required",
        type=int,
        default=32,
        help="Skip an image for patch metrics when fewer patches survive coverage filtering.",
    )
    parser.add_argument("--alpha_threshold", type=float, default=0.08)
    parser.add_argument("--mask_threshold", type=float, default=0.5)
    parser.add_argument(
        "--fill_alpha_holes",
        type=int,
        default=1,
        help="Fill internal holes in predicted alpha before alpha-mask IoU, so transparent material holes are not penalized as shape breaks.",
    )
    parser.add_argument(
        "--alpha_fill_mode",
        choices=["none", "holes", "mask_inner_close"],
        default="holes",
        help=(
            "How to postprocess predicted alpha for IoU. "
            "'holes' fills enclosed alpha holes globally. "
            "'mask_inner_close' closes/fills alpha only inside the input mask, reducing penalty for material holes while keeping outside overflow penalized."
        ),
    )
    parser.add_argument("--alpha_inner_close_kernel", type=int, default=31)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--consistency_backend", choices=["feature", "clip", "auto"], default="auto")
    parser.add_argument("--clip_model", default="ViT-B-32")
    parser.add_argument("--clip_pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--clip_device", default="cpu", help="Device for CLIP image encoder. CPU is safer on local unsupported CUDA GPUs.")
    parser.add_argument(
        "--clip_weight_path",
        default=str(Path(__file__).resolve().parents[2] / "weights/openclip/open_clip_model.safetensors"),
        help="Optional local open_clip weight file. If it exists, it is used before clip_pretrained and avoids HuggingFace download.",
    )
    return parser.parse_args()


def image_files(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def safe_name(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", text.strip()).strip("_") or "sample"


def read_rgba(path: Path) -> Image.Image:
    img = Image.open(path)
    if img.mode in ("P", "PA"):
        img = img.convert("RGBA")
    if img.mode != "RGBA":
        img = img.convert("RGB").convert("RGBA")
    return img


def black_premultiply_rgb(rgba: Image.Image) -> Image.Image:
    arr = np.asarray(rgba.convert("RGBA"), dtype=np.float32)
    alpha = arr[..., 3:4] / 255.0
    rgb = arr[..., :3] * alpha
    return Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8), "RGB")


def alpha_image(rgba: Image.Image) -> Image.Image:
    return rgba.convert("RGBA").getchannel("A")


def resize_l(image: Image.Image, size: tuple[int, int], nearest: bool = False) -> Image.Image:
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    return image.convert("L").resize(size, resample)


def erode_mask(mask: Image.Image, kernel: int) -> Image.Image:
    kernel = max(1, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    return mask.convert("L").filter(ImageFilter.MinFilter(kernel))


def binarize(mask: Image.Image, threshold: float) -> np.ndarray:
    arr = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
    return arr >= float(threshold)


def fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    if h == 0 or w == 0:
        return mask
    try:
        from scipy import ndimage

        return ndimage.binary_fill_holes(mask)
    except Exception:
        pass
    try:
        import cv2

        flood = (~mask).astype(np.uint8) * 255
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        for x in range(w):
            if flood[0, x] == 255:
                cv2.floodFill(flood, flood_mask, (x, 0), 128)
            if flood[h - 1, x] == 255:
                cv2.floodFill(flood, flood_mask, (x, h - 1), 128)
        for y in range(h):
            if flood[y, 0] == 255:
                cv2.floodFill(flood, flood_mask, (0, y), 128)
            if flood[y, w - 1] == 255:
                cv2.floodFill(flood, flood_mask, (w - 1, y), 128)
        outside = flood == 128
        return mask | (~outside)
    except Exception:
        pass
    outside = np.zeros((h, w), dtype=bool)
    queue = []
    for x in range(w):
        if not mask[0, x]:
            outside[0, x] = True
            queue.append((0, x))
        if not mask[h - 1, x]:
            outside[h - 1, x] = True
            queue.append((h - 1, x))
    for y in range(h):
        if not mask[y, 0]:
            outside[y, 0] = True
            queue.append((y, 0))
        if not mask[y, w - 1]:
            outside[y, w - 1] = True
            queue.append((y, w - 1))
    head = 0
    while head < len(queue):
        y, x = queue[head]
        head += 1
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and (not mask[ny, nx]) and (not outside[ny, nx]):
                outside[ny, nx] = True
                queue.append((ny, nx))
    return mask | (~outside)


def close_binary(mask: np.ndarray, kernel: int) -> np.ndarray:
    kernel = max(1, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    if kernel <= 1:
        return np.asarray(mask, dtype=bool)
    try:
        import cv2

        src = np.asarray(mask, dtype=np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
        closed = cv2.morphologyEx(src, cv2.MORPH_CLOSE, k)
        return closed > 0
    except Exception:
        pil = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255, "L")
        closed = pil.filter(ImageFilter.MaxFilter(kernel)).filter(ImageFilter.MinFilter(kernel))
        return np.asarray(closed, dtype=np.uint8) > 0


def alpha_support_mask(
    alpha: Image.Image,
    mask: Image.Image,
    alpha_threshold: float,
    mask_threshold: float,
    fill_alpha_holes: bool,
    alpha_fill_mode: str = "holes",
    alpha_inner_close_kernel: int = 31,
) -> tuple[np.ndarray, np.ndarray]:
    mask = resize_l(mask, alpha.size, nearest=True)
    pred = binarize(alpha, alpha_threshold)
    target = binarize(mask, mask_threshold)
    mode = alpha_fill_mode
    if mode == "none" or not fill_alpha_holes:
        return pred, target
    if mode == "holes":
        return fill_binary_holes(pred), target
    if mode == "mask_inner_close":
        # Only repair transparent holes/gaps inside the requested glyph shape.
        # Outside-mask alpha remains unchanged, so excessive material spill is still penalized by IoU.
        inner = pred & target
        inner = close_binary(inner, alpha_inner_close_kernel)
        inner = fill_binary_holes(inner) & target
        return pred | inner, target
    raise ValueError(f"Unsupported alpha_fill_mode: {alpha_fill_mode}")


def extract_key(path: Path) -> str:
    # Handles names like 001_000000_seed123_rgba.png.
    hits = re.findall(r"(?<!\d)(\d{6})(?!\d)", path.stem)
    if hits:
        return hits[-1] if path.stem.startswith("0") and len(hits) > 1 else hits[0]
    return path.stem


def find_mask(mask_dir: Path, key: str) -> Optional[Path]:
    direct = mask_dir / f"{key}.png"
    if direct.exists():
        return direct
    matches = [p for p in image_files(mask_dir) if key in p.stem]
    return matches[0] if matches else None


def find_ref(material_dir: Path, material: str = "", ref_dir: Optional[Path] = None) -> Optional[Path]:
    if ref_dir is not None and ref_dir.exists():
        aliases = [material, material.replace("_", " "), material.replace("_", "")]
        for path in image_files(ref_dir):
            stem = path.stem.lower()
            if any(stem == alias.lower() for alias in aliases if alias):
                return path
        for path in image_files(ref_dir):
            stem = path.stem.lower()
            if any(alias.lower() in stem for alias in aliases if alias):
                return path
    input_dir = material_dir / "inputs"
    for name in ("ref_rgba_source.png", "ref_source_rgba.png", "global_ref_rgba.png", "ref_black_composite.png"):
        candidate = input_dir / name
        if candidate.exists():
            return candidate
    refs = image_files(input_dir)
    return refs[0] if refs else None


def valid_centers(
    mask: Image.Image,
    patch_size: int,
    threshold: float,
    min_patch_coverage: float = 0.0,
) -> np.ndarray:
    arr = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
    h, w = arr.shape
    half = patch_size // 2
    valid = arr >= threshold
    valid[:half, :] = False
    valid[h - half :, :] = False
    valid[:, :half] = False
    valid[:, w - half :] = False
    if min_patch_coverage > 0:
        try:
            import cv2

            binary = (arr >= threshold).astype(np.float32)
            integral = cv2.integral(binary)
            ys, xs = np.where(valid)
            keep = []
            area = float(patch_size * patch_size)
            for y, x in zip(ys, xs):
                y0, y1 = y - half, y + half
                x0, x1 = x - half, x + half
                patch_sum = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
                if patch_sum / area >= min_patch_coverage:
                    keep.append((x, y))
            return np.asarray(keep, dtype=np.int64) if keep else np.empty((0, 2), dtype=np.int64)
        except Exception:
            pass
    ys, xs = np.where(valid)
    return np.stack([xs, ys], axis=1) if len(xs) else np.empty((0, 2), dtype=np.int64)


def sample_patches(
    rgb: Image.Image,
    valid_mask: Image.Image,
    patch_size: int,
    count: int,
    rng: random.Random,
    threshold: float,
    min_patch_coverage: float = 0.0,
) -> list[Image.Image]:
    centers = valid_centers(valid_mask, patch_size, threshold, min_patch_coverage)
    if centers.shape[0] < count:
        return []
    chosen_indices = rng.sample(range(centers.shape[0]), count)
    chosen = [centers[i] for i in chosen_indices]
    half = patch_size // 2
    rgb = rgb.convert("RGB")
    patches = []
    for x, y in chosen:
        patches.append(rgb.crop((int(x) - half, int(y) - half, int(x) + half, int(y) + half)))
    return patches


def patch_feature(patch: Image.Image) -> np.ndarray:
    arr = np.asarray(patch.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    blocks = arr.reshape(4, 8, 4, 8, 3).mean(axis=(1, 3)).reshape(-1)
    mean = arr.mean(axis=(0, 1))
    std = arr.std(axis=(0, 1))
    gx = np.abs(np.diff(arr, axis=1)).mean(axis=(0, 1))
    gy = np.abs(np.diff(arr, axis=0)).mean(axis=(0, 1))
    return np.concatenate([blocks, mean, std, gx, gy]).astype(np.float64)


def features_from_patches(patches: list[Image.Image]) -> np.ndarray:
    if not patches:
        return np.empty((0, 60), dtype=np.float64)
    return np.stack([patch_feature(p) for p in patches], axis=0)


def frechet_distance(x: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> float:
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    mu_x = x.mean(axis=0)
    mu_y = y.mean(axis=0)
    cov_x = np.cov(x, rowvar=False) + np.eye(x.shape[1]) * eps
    cov_y = np.cov(y, rowvar=False) + np.eye(y.shape[1]) * eps
    vals_x, vecs_x = np.linalg.eigh(cov_x)
    sqrt_x = (vecs_x * np.sqrt(np.maximum(vals_x, 0.0))) @ vecs_x.T
    middle = sqrt_x @ cov_y @ sqrt_x
    vals_m, vecs_m = np.linalg.eigh((middle + middle.T) * 0.5)
    sqrt_middle = (vecs_m * np.sqrt(np.maximum(vals_m, 0.0))) @ vecs_m.T
    diff = mu_x - mu_y
    fid = diff.dot(diff) + np.trace(cov_x + cov_y - 2.0 * sqrt_middle)
    return float(np.real(fid))


def cosine_similarity_matrix_mean(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    y = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-8)
    return float((x @ y.T).mean())


def alpha_iou(
    alpha: Image.Image,
    mask: Image.Image,
    alpha_threshold: float,
    mask_threshold: float,
    fill_alpha_holes: bool,
    alpha_fill_mode: str = "holes",
    alpha_inner_close_kernel: int = 31,
) -> float:
    pred, target = alpha_support_mask(
        alpha,
        mask,
        alpha_threshold,
        mask_threshold,
        fill_alpha_holes,
        alpha_fill_mode,
        alpha_inner_close_kernel,
    )
    union = np.logical_or(pred, target).sum()
    if union == 0:
        return float("nan")
    return float(np.logical_and(pred, target).sum() / union)


def try_clip_backend(args: argparse.Namespace):
    if args.consistency_backend == "feature":
        return None
    try:
        import torch
        import open_clip

        device = getattr(args, "clip_device", "cpu") or "cpu"
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        clip_weight_path = getattr(args, "clip_weight_path", "") or ""
        pretrained = args.clip_pretrained
        if clip_weight_path and Path(clip_weight_path).exists():
            pretrained = str(Path(clip_weight_path))
            print(f"[info] Loading CLIP weights from local file: {pretrained}")
        else:
            print(f"[info] Loading CLIP pretrained='{pretrained}'")
        model, _, preprocess = open_clip.create_model_and_transforms(args.clip_model, pretrained=pretrained, device=device)
        model.eval()
        return model, preprocess, device, torch
    except Exception as exc:
        if args.consistency_backend == "clip":
            raise RuntimeError(f"CLIP backend requested but unavailable: {exc}") from exc
        print(f"[warn] CLIP backend unavailable, falling back to lightweight patch features: {exc}")
        return None


def clip_patch_features(patches: list[Image.Image], backend, batch_size: int = 64) -> np.ndarray:
    if backend is None:
        return features_from_patches(patches)
    model, preprocess, device, torch = backend
    feats = []
    with torch.no_grad():
        for start in range(0, len(patches), batch_size):
            batch = patches[start : start + batch_size]
            tensor = torch.stack([preprocess(p.convert("RGB")) for p in batch]).to(device)
            feat = model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            feats.append(feat.detach().cpu().numpy())
    return np.concatenate(feats, axis=0) if feats else np.empty((0, 512), dtype=np.float32)


def evaluate_material(material: str, material_dir: Path, mask_dir: Path, args: argparse.Namespace, clip_backend) -> dict:
    rgba_dir = material_dir / "rgba_png"
    if not rgba_dir.exists():
        rgba_dir = material_dir / "rgba"
    rgba_paths = image_files(rgba_dir)
    if args.limit > 0:
        rgba_paths = rgba_paths[: args.limit]
    if not rgba_paths:
        raise FileNotFoundError(f"No RGBA images found for material '{material}' in {rgba_dir}")

    root = Path(args.root)
    ref_dir = Path(args.ref_dir) if args.ref_dir else None
    if ref_dir is not None and not ref_dir.is_absolute():
        ref_dir = root / ref_dir
    ref_path = find_ref(material_dir, material, ref_dir)
    if ref_path is None:
        raise FileNotFoundError(f"No reference image found in {material_dir / 'inputs'}")
    ref_rgba = read_rgba(ref_path)
    ref_rgb = black_premultiply_rgb(ref_rgba)
    ref_valid = erode_mask(alpha_image(ref_rgba), args.erode_kernel)
    if np.asarray(ref_valid).max() == 0:
        ref_valid = Image.new("L", ref_rgb.size, 255)

    material_seed = int(hashlib.md5(material.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(args.seed + material_seed % 100000)
    ref_patches = sample_patches(
        ref_rgb,
        ref_valid,
        args.patch_size,
        args.patches_per_ref,
        rng,
        max(args.alpha_threshold, 0.01),
        args.min_patch_coverage,
    )
    ref_features = features_from_patches(ref_patches)

    rows = []
    all_gen_features = []
    per_image_patch_sets = []
    for path in rgba_paths:
        key = extract_key(path)
        mask_path = find_mask(mask_dir, key)
        if mask_path is None:
            print(f"[warn] Skip {path.name}: cannot find mask key={key}")
            continue
        rgba = read_rgba(path)
        rgb_black = black_premultiply_rgb(rgba)
        alpha = alpha_image(rgba)
        mask = Image.open(mask_path).convert("L")
        eroded = erode_mask(resize_l(mask, rgb_black.size, nearest=True), args.erode_kernel)
        patches = sample_patches(
            rgb_black,
            eroded,
            args.patch_size,
            args.patches_per_image,
            rng,
            args.mask_threshold,
            args.min_patch_coverage,
        )
        feats = features_from_patches(patches)
        patch_status = "used" if len(feats) >= args.min_patches_required else "skipped_too_thin"
        if len(feats) >= args.min_patches_required:
            all_gen_features.append(feats)
            per_image_patch_sets.append((path.name, patches, feats))
        rows.append(
            {
                "material": material,
                "file": path.name,
                "mask": mask_path.name,
                "alpha_iou": alpha_iou(
                    alpha,
                    mask,
                    args.alpha_threshold,
                    args.mask_threshold,
                    bool(args.fill_alpha_holes),
                    args.alpha_fill_mode,
                    args.alpha_inner_close_kernel,
                ),
                "patches": len(patches),
                "patch_status": patch_status,
            }
        )

    gen_features = np.concatenate(all_gen_features, axis=0) if all_gen_features else np.empty((0, ref_features.shape[1]))
    patch_fid = frechet_distance(ref_features, gen_features)

    # Pair images sequentially: 100 test images -> 50 pairs. The score is the mean
    # patch-level similarity between each generated pair.
    pair_scores = []
    for i in range(0, len(per_image_patch_sets) - 1, 2):
        _, patches_a, feats_a = per_image_patch_sets[i]
        _, patches_b, feats_b = per_image_patch_sets[i + 1]
        if clip_backend is not None:
            feats_a = clip_patch_features(patches_a, clip_backend)
            feats_b = clip_patch_features(patches_b, clip_backend)
        pair_scores.append(cosine_similarity_matrix_mean(feats_a, feats_b))

    return {
        "material": material,
        "ref_path": str(ref_path),
        "num_images": len(rows),
        "style_patch_fid": patch_fid,
        "alpha_iou_mean": float(np.nanmean([r["alpha_iou"] for r in rows])) if rows else float("nan"),
        "alpha_iou_std": float(np.nanstd([r["alpha_iou"] for r in rows])) if rows else float("nan"),
        "intra_style_similarity_mean": float(np.nanmean(pair_scores)) if pair_scores else float("nan"),
        "intra_style_similarity_std": float(np.nanstd(pair_scores)) if pair_scores else float("nan"),
        "pair_count": len(pair_scores),
        "per_image": rows,
    }


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    method_root = root / args.method
    mask_dir = Path(args.mask_dir) if args.mask_dir else root / "WordsMask"
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    materials = [m.strip() for m in args.materials.split(",") if m.strip()]
    clip_backend = try_clip_backend(args)
    backend_name = "clip" if clip_backend is not None else "feature"
    print(f"[info] Root: {root}")
    print(f"[info] Method: {method_root}")
    print(f"[info] Mask dir: {mask_dir}")
    print(f"[info] Materials: {materials}")
    print(f"[info] Consistency backend: {backend_name}")

    summary = []
    details = {}
    for material in materials:
        material_dir = method_root / material
        if not material_dir.exists():
            print(f"[warn] Skip missing material dir: {material_dir}")
            continue
        result = evaluate_material(material, material_dir, mask_dir, args, clip_backend)
        details[material] = result
        summary.append({k: v for k, v in result.items() if k != "per_image"})
        print(
            f"[info] {material}: FID={result['style_patch_fid']:.4f}, "
            f"IoU={result['alpha_iou_mean']:.4f}, "
            f"intra={result['intra_style_similarity_mean']:.4f}"
        )

    summary_path = output_dir / f"{safe_name(args.method)}_summary.csv"
    detail_path = output_dir / f"{safe_name(args.method)}_per_image.csv"
    json_path = output_dir / f"{safe_name(args.method)}_metrics.json"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()) if summary else ["material"])
        writer.writeheader()
        writer.writerows(summary)
    with detail_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["material", "file", "mask", "alpha_iou", "patches", "patch_status"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for result in details.values():
            writer.writerows(result["per_image"])
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"backend": backend_name, "summary": summary, "details": details}, f, indent=2, ensure_ascii=False)
    print(f"[done] Summary: {summary_path}")
    print(f"[done] Per-image: {detail_path}")
    print(f"[done] JSON: {json_path}")


if __name__ == "__main__":
    main()
