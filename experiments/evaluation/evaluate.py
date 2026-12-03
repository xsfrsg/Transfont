import argparse
import csv
import hashlib
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

from style_metrics import (
    MATERIALS,
    METHOD_LABELS,
    METHOD_ORDER,
    collect_paths,
    display_rgb,
    find_ref,
    key_from_name,
    parse_key_spec,
)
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


def find_mask(mask_dir: Path, key: str) -> Path | None:
    direct = mask_dir / f"{key}.png"
    if direct.exists():
        return direct
    for item in image_files(mask_dir):
        if key in item.stem:
            return item
    return None


def find_ours_ref(root: Path, material: str) -> Path | None:
    input_dir = root / "OURs" / material / "inputs"
    for name in ("ref_rgba_source.png", "ref_source_rgba.png", "global_ref_rgba.png"):
        path = input_dir / name
        if path.exists():
            return path
    refs = image_files(input_dir)
    return refs[0] if refs else None


def resolve_ref(root: Path, method: str, material: str, default_ref_dir: Path) -> Path:
    if method == "ours":
        ref = find_ours_ref(root, material)
        if ref is not None:
            return ref
    return find_ref(default_ref_dir, material)


def evaluate_one(method: str, material: str, paths: list[Path], root: Path, ref_dir: Path, mask_dir: Path, args, clip_backend) -> dict:
    ref_path = resolve_ref(root, method, material, ref_dir)
    ref_rgba = read_rgba(ref_path)
    ref_rgb = black_premultiply_rgb(ref_rgba)
    ref_alpha = ref_rgba.getchannel("A")
    if np.asarray(ref_alpha).max() == 255 and np.asarray(ref_alpha).min() == 255:
        ref_valid = Image.new("L", ref_rgb.size, 255)
    else:
        ref_valid = erode_mask(ref_alpha, args.erode_kernel)

    seed_int = int(hashlib.md5(f"{method}-{material}-refclip".encode("utf-8")).hexdigest()[:8], 16)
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
    ref_fid_features = features_from_patches(ref_patches)
    ref_clip_features = clip_patch_features(ref_patches, clip_backend) if clip_backend is not None else ref_fid_features

    all_fid_features = []
    all_clip_features = []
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
        if len(patches) < args.min_patches_required:
            skipped_too_thin += 1
            continue
        all_fid_features.append(features_from_patches(patches))
        all_clip_features.append(clip_patch_features(patches, clip_backend) if clip_backend is not None else features_from_patches(patches))
        used += 1

    gen_fid_features = np.concatenate(all_fid_features, axis=0) if all_fid_features else np.empty((0, ref_fid_features.shape[1]))
    gen_clip_features = np.concatenate(all_clip_features, axis=0) if all_clip_features else np.empty((0, ref_clip_features.shape[1]))
    fid = frechet_distance(ref_fid_features, gen_fid_features)
    ref_clip = cosine_similarity_matrix_mean(ref_clip_features, gen_clip_features)

    return {
        "method": METHOD_LABELS.get(method, method),
        "method_key": method,
        "material": material,
        "patch_fid": fid,
        "clip_patch_sim": ref_clip,
        "clip_patch_sim_std": float("nan"),
        "num_images": len(paths),
        "used_images": used,
        "skipped_too_thin": skipped_too_thin,
        "skipped_missing_mask": skipped_missing_mask,
        "pair_count": used,
        "ref_path": str(ref_path),
        "clip_protocol": "reference_patch_to_generated_patch",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2] / "outputs/evaluation_inputs"))
    parser.add_argument("--materials", default=",".join(MATERIALS))
    parser.add_argument("--methods", default=",".join(METHOD_ORDER))
    parser.add_argument("--keys", default=None, help="Optional mask key subset, e.g. 1,2,7,10,11-34.")
    parser.add_argument("--ref_dir", default=None)
    parser.add_argument("--mask_dir", default=None)
    parser.add_argument("--output_dir", default="metric_results_ref_patch_clip")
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
            result = evaluate_one(method, material, paths, root, ref_dir, mask_dir, args, clip_backend)
            rows.append(result)
            print(
                f"[info] {result['method']}/{material}: "
                f"FID={result['patch_fid']:.4f}, Ref-CLIP={result['clip_patch_sim']:.4f}, "
                f"used={result['used_images']}/{result['num_images']}, ref={Path(result['ref_path']).name}"
            )

    summary_path = out_dir / "all_methods_ref_patch_clip_summary.csv"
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
            "clip_protocol",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] {summary_path}")


if __name__ == "__main__":
    main()
