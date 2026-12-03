import argparse
import csv
import hashlib
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

from patch_metrics import (
    black_premultiply_rgb,
    clip_patch_features,
    cosine_similarity_matrix_mean,
    erode_mask,
    features_from_patches,
    frechet_distance,
    image_files,
    read_rgba,
    resize_l,
    sample_patches,
    try_clip_backend,
)


METHOD_LABELS = {
    "ours": "Ours",
    "fontCrafter": "FontCrafter",
    "fontstudio": "FontStudio",
    "shapemastching gan": "ShapeMatchingGAN",
    "qwen": "Qwen-Edit",
    "klein": "Klein Base",
}
METHOD_ORDER = ["ours", "fontCrafter", "fontstudio", "shapemastching gan", "qwen", "klein"]
MATERIALS = ["bubble", "flame", "glass", "ice", "tape"]


def parse_key_spec(spec: str | None) -> set[str] | None:
    if not spec:
        return None
    keys = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            keys.extend(f"{i:06d}" for i in range(int(lo), int(hi) + 1))
        else:
            keys.append(f"{int(part):06d}")
    return set(keys)


def key_from_name(path: Path) -> str | None:
    hits = re.findall(r"(?<!\d)(\d{6})(?!\d)", path.stem)
    if hits:
        return hits[0]
    return None


def find_mask(mask_dir: Path, key: str) -> Path | None:
    p = mask_dir / f"{key}.png"
    if p.exists():
        return p
    for item in image_files(mask_dir):
        if key in item.stem:
            return item
    return None


def find_ref(ref_dir: Path, material: str) -> Path:
    names = [material, material.capitalize()]
    if material == "bubble":
        names += ["Bubble", "bubble2"]
    for name in names:
        for suffix in [".png", ".jpg", ".jpeg", ".webp"]:
            p = ref_dir / f"{name}{suffix}"
            if p.exists():
                return p
    raise FileNotFoundError(f"No reference image for {material} in {ref_dir}")


def collect_standard(root: Path, method: str, material: str) -> list[Path]:
    if method == "ours":
        mat_dir = root / "OURs" / material
        for sub in ["rgba_png", "rgba", "rgb_png", "rgb"]:
            files = image_files(mat_dir / sub)
            if files:
                return files
        return []

    folder_material = material
    if material == "flame" and method in {"fontCrafter", "fontstudio"}:
        folder_material = "fire"
    return image_files(root / method / folder_material)


def collect_qwen(root: Path, material: str) -> list[Path]:
    base = root / "qwen" / "qwen_edit_2511_batch"
    qwen_material = "Bubble" if material == "bubble" else material
    files = []
    for mask_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        material_dir = mask_dir / qwen_material
        imgs = image_files(material_dir)
        if imgs:
            files.append(imgs[0])
    return files


def collect_klein(root: Path, material: str) -> list[Path]:
    folder = "bubble2" if material == "bubble" else material
    base = root / "klein" / folder
    for sub in ["rgb_png", "rgba_from_joint_png", "rgba_png", "rgb"]:
        files = image_files(base / sub)
        if files:
            return files
    return []


def collect_paths(root: Path, method: str, material: str) -> list[Path]:
    if method == "qwen":
        return collect_qwen(root, material)
    if method == "klein":
        return collect_klein(root, material)
    return collect_standard(root, method, material)


def display_rgb(path: Path) -> Image.Image:
    img = Image.open(path)
    if img.mode == "RGBA":
        return black_premultiply_rgb(img.convert("RGBA"))
    return img.convert("RGB")


def evaluate_one(method: str, material: str, paths: list[Path], ref_dir: Path, mask_dir: Path, args, clip_backend) -> dict:
    ref_path = find_ref(ref_dir, material)
    ref_rgba = read_rgba(ref_path)
    ref_rgb = black_premultiply_rgb(ref_rgba)
    ref_alpha = ref_rgba.getchannel("A")
    if np.asarray(ref_alpha).max() == 255 and np.asarray(ref_alpha).min() == 255:
        ref_valid = Image.new("L", ref_rgb.size, 255)
    else:
        ref_valid = erode_mask(ref_alpha, args.erode_kernel)

    seed_int = int(hashlib.md5(f"{method}-{material}".encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(args.seed + seed_int % 100000)
    ref_patches = sample_patches(
        ref_rgb,
        ref_valid,
        args.patch_size,
        args.patches_per_ref,
        rng,
        max(args.ref_alpha_threshold, 0.01),
        args.min_patch_coverage,
    )
    ref_features = features_from_patches(ref_patches)

    all_features = []
    patch_sets = []
    skipped_missing_mask = 0
    skipped_too_thin = 0
    used = 0
    for path in paths:
        key = key_from_name(path)
        if not key:
            skipped_missing_mask += 1
            continue
        mask_path = find_mask(mask_dir, key)
        if mask_path is None:
            skipped_missing_mask += 1
            continue
        rgb = display_rgb(path)
        mask = Image.open(mask_path).convert("L")
        eroded = erode_mask(resize_l(mask, rgb.size, nearest=True), args.erode_kernel)
        patches = sample_patches(
            rgb,
            eroded,
            args.patch_size,
            args.patches_per_image,
            rng,
            args.mask_threshold,
            args.min_patch_coverage,
        )
        feats = features_from_patches(patches)
        if len(feats) < args.min_patches_required:
            skipped_too_thin += 1
            continue
        all_features.append(feats)
        patch_sets.append((patches, feats))
        used += 1

    gen_features = np.concatenate(all_features, axis=0) if all_features else np.empty((0, ref_features.shape[1]))
    fid = frechet_distance(ref_features, gen_features)

    pair_scores = []
    for i in range(0, len(patch_sets) - 1, 2):
        patches_a, feats_a = patch_sets[i]
        patches_b, feats_b = patch_sets[i + 1]
        if clip_backend is not None:
            feats_a = clip_patch_features(patches_a, clip_backend)
            feats_b = clip_patch_features(patches_b, clip_backend)
        pair_scores.append(cosine_similarity_matrix_mean(feats_a, feats_b))

    return {
        "method": METHOD_LABELS.get(method, method),
        "method_key": method,
        "material": material,
        "patch_fid": fid,
        "clip_patch_sim": float(np.nanmean(pair_scores)) if pair_scores else float("nan"),
        "clip_patch_sim_std": float(np.nanstd(pair_scores)) if pair_scores else float("nan"),
        "num_images": len(paths),
        "used_images": used,
        "skipped_too_thin": skipped_too_thin,
        "skipped_missing_mask": skipped_missing_mask,
        "pair_count": len(pair_scores),
        "ref_path": str(ref_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2] / "outputs/evaluation_inputs"))
    parser.add_argument("--materials", default=",".join(MATERIALS))
    parser.add_argument("--methods", default=",".join(METHOD_ORDER))
    parser.add_argument("--keys", default=None, help="Optional mask key subset, e.g. 1,2,7,10,11-34.")
    parser.add_argument("--ref_dir", default=None)
    parser.add_argument("--mask_dir", default=None)
    parser.add_argument("--output_dir", default="metric_results_all_methods_no_iou")
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--patches_per_image", type=int, default=64)
    parser.add_argument("--patches_per_ref", type=int, default=512)
    parser.add_argument("--erode_kernel", type=int, default=17)
    parser.add_argument("--min_patch_coverage", type=float, default=0.6)
    parser.add_argument("--min_patches_required", type=int, default=32)
    parser.add_argument("--mask_threshold", type=float, default=0.5)
    parser.add_argument("--ref_alpha_threshold", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--consistency_backend", choices=["feature", "clip", "auto"], default="clip")
    parser.add_argument("--clip_model", default="ViT-B-32")
    parser.add_argument("--clip_pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--clip_device", default="cuda")
    parser.add_argument(
        "--clip_weight_path",
        default=str(Path(__file__).resolve().parents[2] / "weights/openclip/open_clip_model.safetensors"),
    )
    args = parser.parse_args()

    root = Path(args.root)
    ref_dir = Path(args.ref_dir) if args.ref_dir else root / "else material"
    mask_dir = Path(args.mask_dir) if args.mask_dir else root / "WordsMask"
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    materials = [x.strip() for x in args.materials.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    key_subset = parse_key_spec(args.keys)
    clip_backend = try_clip_backend(args)

    rows = []
    for method in methods:
        for material in materials:
            paths = collect_paths(root, method, material)
            if key_subset is not None:
                paths = [p for p in paths if key_from_name(p) in key_subset]
            if not paths:
                print(f"[warn] skip {method}/{material}: no images")
                continue
            result = evaluate_one(method, material, paths, ref_dir, mask_dir, args, clip_backend)
            rows.append(result)
            print(
                f"[info] {result['method']}/{material}: "
                f"FID={result['patch_fid']:.4f}, CLIP={result['clip_patch_sim']:.4f}, "
                f"used={result['used_images']}/{result['num_images']}"
            )

    summary_path = out_dir / "all_methods_no_iou_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        fields = [
            "method",
            "method_key",
            "material",
            "patch_fid",
            "clip_patch_sim",
            "clip_patch_sim_std",
            "num_images",
            "used_images",
            "skipped_too_thin",
            "skipped_missing_mask",
            "pair_count",
            "ref_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] {summary_path}")


if __name__ == "__main__":
    main()
