import os
import random
import json
import numpy as np
import torch
from torch.utils.data import Dataset

from .joint_canvas import pack_joint_canvas
import cv2
from PIL import Image

def read_image(path, flags):
    # OpenCV's Windows path handling can fail for non-ASCII filenames.
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except FileNotFoundError:
        return None
    return cv2.imdecode(data, flags) if data.size else None


class SemiTransFontDataset(Dataset):
    def __init__(self, dataset_dir='D:/work/handleit/dataset_make/flame1_test', target_resolution=1024,
                 min_dist=48, final_margin=24, args=None):
        self.dataset_dir = dataset_dir
        self.target_resolution = target_resolution
        self.min_dist = int(getattr(args, "compose_min_dist", min_dist)) if args is not None else int(min_dist)
        self.final_margin = int(getattr(args, "compose_final_margin", final_margin)) if args is not None else int(final_margin)
        self.layout_gap = int(getattr(args, "compose_layout_gap", max(24, self.min_dist))) if args is not None else max(24, self.min_dist)
        self.compact_strength = float(getattr(args, "compose_compact_strength", 0.45)) if args is not None else 0.45
        self.num_patches_min = int(getattr(args, "compose_num_patches_min", 2)) if args is not None else 2
        self.num_patches_max = int(getattr(args, "compose_num_patches_max", 5)) if args is not None else 5
        self.num_patches_min = max(1, self.num_patches_min)
        self.num_patches_max = max(self.num_patches_min, self.num_patches_max)
        self.compose_within_sample_group = bool(getattr(args, "compose_within_sample_group", False)) if args is not None else False
        self.empty_noedit_sample_prompt = bool(getattr(args, "empty_noedit_sample_prompt", False)) if args is not None else False
        self.disable_patch_transform = bool(getattr(args, "disable_patch_transform", False)) if args is not None else False
        self.patch_quads = []
        self.sample_captions = {}
        self.sample_groups = {}
        self.quads_by_group = {}

        self.rgb_dir = os.path.join(self.dataset_dir, 'rgb')
        self.rgba_dir = os.path.join(self.dataset_dir, 'rgba')
        self.mask_dir = os.path.join(self.dataset_dir, 'mask')
        self.smooth_mask_dir = os.path.join(self.dataset_dir, 'smooth_mask')
        self.ref_dir = os.path.join(self.dataset_dir, 'ref') 
        self.rgb_gaussian_padding = bool(getattr(args, "rgb_gaussian_padding", True)) if args is not None else True
        self.rgb_padding_blur = int(getattr(args, "rgb_padding_blur", 21)) if args is not None else 21
        self.rgb_padding_dilate = int(getattr(args, "rgb_padding_dilate", 11)) if args is not None else 11
        self.rgb_padding_inner = int(getattr(args, "rgb_padding_inner", 5)) if args is not None else 5
        self.rgb_padding_softness = float(getattr(args, "rgb_padding_softness", 0.05)) if args is not None else 0.05
        self.rgb_padding_max_weight = float(getattr(args, "rgb_padding_max_weight", 0.18)) if args is not None else 0.18
        self.rgb_padding_alpha_threshold = float(getattr(args, "rgb_padding_alpha_threshold", 1.0 / 255.0)) if args is not None else 1.0 / 255.0
        self.alpha_edge_blur = bool(getattr(args, "alpha_edge_blur", True)) if args is not None else True
        self.alpha_edge_blur_kernel = int(getattr(args, "alpha_edge_blur_kernel", 5)) if args is not None else 5
        self.alpha_edge_blur_sigma = float(getattr(args, "alpha_edge_blur_sigma", 1.2)) if args is not None else 1.2
        self.alpha_edge_band = int(getattr(args, "alpha_edge_band", 9)) if args is not None else 9
        self.rgb_edge_blur = bool(getattr(args, "rgb_edge_blur", False)) if args is not None else False
        self.rgb_edge_blur_kernel = int(getattr(args, "rgb_edge_blur_kernel", 5)) if args is not None else 5
        self.rgb_edge_band = int(getattr(args, "rgb_edge_band", 9)) if args is not None else 9
        self.rgb_edge_blur_strength = float(getattr(args, "rgb_edge_blur_strength", 0.5)) if args is not None else 0.5
        self.joint_rgb_alpha_canvas = bool(getattr(args, "joint_rgb_alpha_canvas", False)) if args is not None else False
        self.joint_single_mask_ref = bool(getattr(args, "joint_single_mask_ref", False)) if args is not None else False
        self.ref_quad_view = bool(getattr(args, "ref_quad_view", False)) if args is not None else False
        self.ref_guide_mode = str(getattr(args, "ref_guide_mode", "full") or "full")
        self.use_glyph_contour_ref_condition = bool(getattr(args, "use_glyph_contour_ref_condition", False)) if args is not None else False
        self.glyph_contour_ref_kernel = int(getattr(args, "glyph_contour_ref_kernel", 9)) if args is not None else 9
        self.glyph_contour_ref_blur = float(getattr(args, "glyph_contour_ref_blur", 0.8)) if args is not None else 0.8
        self.fill_condition_mask = bool(getattr(args, "fill_condition_mask", True)) if args is not None else True
        self.condition_mask_threshold = int(getattr(args, "condition_mask_threshold", 8)) if args is not None else 8
        self.condition_mask_close = int(getattr(args, "condition_mask_close", 7)) if args is not None else 7
        self.condition_mask_dilate = int(getattr(args, "condition_mask_dilate", 11)) if args is not None else 11
        self.condition_mask_erode = int(getattr(args, "condition_mask_erode", 0)) if args is not None else 0
        self.condition_mask_min_area = int(getattr(args, "condition_mask_min_area", 0)) if args is not None else 0
        self.condition_mask_keep_largest = int(getattr(args, "condition_mask_keep_largest", 0)) if args is not None else 0
        self.condition_mask_feather = float(getattr(args, "condition_mask_feather", 1.2)) if args is not None else 1.2
        self.sample_captions, self.sample_groups = self._load_sample_metadata()

        # =======================================================
        # 🌟 智能逻辑：自动获取 ref 目录下的唯一参考图
        # =======================================================
        ref_files = [f for f in os.listdir(self.ref_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        if not ref_files:
            raise ValueError(f"❌ 错误：在 {self.ref_dir} 找不到任何参考图！请至少放入 1 张原始图像。")
        
        # 默认取 ref 目录下的第一张图作为全局参考图
        ref_files = sorted(
            ref_files,
            key=lambda name: (
                0 if self._ref_has_alpha(os.path.join(self.ref_dir, name)) else 1,
                0 if "rgba" in name.lower() else 1,
                name,
            ),
        )
        global_ref_path = os.path.join(self.ref_dir, ref_files[0])
        print(f">>> 已自动绑定全局参考图: {ref_files[0]}")
        if not self._ref_has_alpha(global_ref_path):
            print(">>> Warning: bound reference has no alpha channel; ref_alpha adapter will receive zeros.")

        def add_quads_from_dirs(rgb_dir, rgba_dir, mask_dir, smooth_mask_dir, group_name=None):
            if not os.path.isdir(rgba_dir):
                return 0
            count = 0
            for file in os.listdir(rgba_dir):
                if file.endswith(('.png', '.jpg', '.jpeg')):
                    rgb_path = os.path.join(rgb_dir, file)
                    rgba_path = os.path.join(rgba_dir, file)
                    mask_path = os.path.join(mask_dir, file)
                    smooth_mask_path = os.path.join(smooth_mask_dir, file)

                    if not os.path.exists(rgba_path):
                        continue
                    if not os.path.exists(mask_path):
                        mask_path = None
                    if not os.path.exists(smooth_mask_path):
                        smooth_mask_path = None
                    if group_name:
                        self.sample_groups.setdefault(file, group_name)
                    self.patch_quads.append(
                        (
                            None,
                            rgba_path,
                            mask_path,
                            smooth_mask_path,
                            global_ref_path,
                        )
                    )
                    count += 1
            return count

        flat_count = add_quads_from_dirs(
            self.rgb_dir,
            self.rgba_dir,
            self.mask_dir,
            self.smooth_mask_dir,
        )
        if flat_count == 0:
            for group_name in sorted(os.listdir(self.dataset_dir)):
                group_dir = os.path.join(self.dataset_dir, group_name)
                if not os.path.isdir(group_dir) or group_name == "ref":
                    continue
                add_quads_from_dirs(
                    os.path.join(group_dir, "rgb"),
                    os.path.join(group_dir, "rgba"),
                    os.path.join(group_dir, "mask"),
                    os.path.join(group_dir, "smooth_mask"),
                    group_name=group_name,
                )
        if not self.patch_quads:
            raise ValueError(
                f"Dataset must contain flat rgba/, or grouped subfolders like noedit/rgba and edit/rgba: {self.dataset_dir}"
            )
                    
        print(f"Total stroke patch quads found: {len(self.patch_quads)}")
        if self.sample_captions:
            print(f">>> Loaded per-sample captions: {len(self.sample_captions)}")
        self.quads_by_group = self._build_group_index()
        if self.compose_within_sample_group:
            group_sizes = {key: len(value) for key, value in self.quads_by_group.items()}
            print(f">>> Compose within sample group enabled: {group_sizes}")

    def _load_sample_metadata(self):
        captions = {}
        groups = {}
        json_path = os.path.join(self.dataset_dir, "captions.json")
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for key, value in data.items():
                    name = os.path.basename(key)
                    if isinstance(value, str):
                        captions[name] = value
                    elif isinstance(value, dict):
                        text = value.get("text") or value.get("caption") or value.get("prompt")
                        if text:
                            captions[name] = str(text)
                        group = value.get("group") or value.get("pool") or value.get("edit_type")
                        if group:
                            groups[name] = str(group)
            elif isinstance(data, list):
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("file_name") or item.get("file") or item.get("image") or item.get("filename")
                    text = item.get("text") or item.get("caption") or item.get("prompt")
                    if name and text:
                        base = os.path.basename(str(name))
                        captions[base] = str(text)
                        group = item.get("group") or item.get("pool") or item.get("edit_type")
                        if group:
                            groups[base] = str(group)

        jsonl_path = os.path.join(self.dataset_dir, "metadata.jsonl")
        if os.path.exists(jsonl_path):
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    name = item.get("file_name") or item.get("file") or item.get("image") or item.get("filename")
                    text = item.get("text") or item.get("caption") or item.get("prompt")
                    if name and text:
                        base = os.path.basename(str(name))
                        captions[base] = str(text)
                        group = item.get("group") or item.get("pool") or item.get("edit_type")
                        if group:
                            groups[base] = str(group)
        return captions, groups

    def _caption_for_quad(self, quad):
        group = self._group_for_quad(quad)
        if self.empty_noedit_sample_prompt and group in ("noedit", "no_edit", "clean"):
            return ""
        for path in quad[:4]:
            if path:
                text = self.sample_captions.get(os.path.basename(path))
                if text is not None:
                    return text
        if group in ("noedit", "no_edit", "clean"):
            return (
                "Output a clean black-and-white glyph mask. Preserve the exact clean shape "
                "from reference image 2. Do not add flame edges, holes, wisps, deformation, or stylization."
            )
        if group in ("edit", "styled", "stylized"):
            return (
                "Output a flame-stylized black-and-white glyph mask. Preserve readability while adding "
                "irregular flame tongues, torn edges, holes, and upward deformation."
            )
        return None

    def _group_for_name(self, name):
        if name in self.sample_groups:
            return self.sample_groups[name]
        stem = os.path.splitext(name)[0].lower()
        if "noedit" in stem or "no_edit" in stem or "clean" in stem:
            return "noedit"
        if "edit" in stem or "styled" in stem or "stylized" in stem:
            return "edit"
        return "default"

    def _group_for_quad(self, quad):
        for path in quad[:4]:
            if path:
                rel_parts = os.path.normpath(os.path.relpath(path, self.dataset_dir)).split(os.sep)
                if len(rel_parts) >= 3 and rel_parts[1] in ("rgb", "rgba", "mask", "smooth_mask"):
                    return rel_parts[0]
                return self._group_for_name(os.path.basename(path))
        return "default"

    def _build_group_index(self):
        groups = {}
        for quad in self.patch_quads:
            group = self._group_for_quad(quad)
            groups.setdefault(group, []).append(quad)
        return groups

    def _sample_quads(self, index, n):
        anchor = self.patch_quads[index]
        selected = [anchor]
        if n <= 1:
            return selected
        pool = self.patch_quads
        if self.compose_within_sample_group:
            group = self._group_for_quad(anchor)
            pool = self.quads_by_group.get(group) or self.patch_quads
        selected += random.choices(pool, k=n - 1)
        return selected

    @staticmethod
    def _ref_has_alpha(path):
        img = read_image(path, cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim != 3 or img.shape[2] < 4:
            return False
        return bool(np.max(img[:, :, 3]) > 0)

    @staticmethod
    def _unpremultiply_rgb(premul_rgb, alpha):
        alpha_f = alpha.astype(np.float32) / 255.0
        rgb = premul_rgb.astype(np.float32) / np.maximum(alpha_f[..., None], 1.0 / 255.0)
        rgb = np.where(alpha_f[..., None] > 1.0 / 255.0, rgb, 0.0)
        return np.clip(rgb, 0, 255).astype(np.uint8)

    @classmethod
    def _resize_straight_rgba(cls, rgb, alpha, size, rgb_interpolation=cv2.INTER_AREA):
        alpha_f = alpha.astype(np.float32) / 255.0
        premul_rgb = rgb.astype(np.float32) * alpha_f[..., None]
        resized_alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR)
        resized_premul = cv2.resize(premul_rgb, size, interpolation=rgb_interpolation)
        return cls._unpremultiply_rgb(resized_premul, resized_alpha), resized_alpha

    @classmethod
    def _warp_straight_rgba(cls, rgb, alpha, matrix, size):
        alpha_f = alpha.astype(np.float32) / 255.0
        premul_rgb = rgb.astype(np.float32) * alpha_f[..., None]
        warped_alpha = cv2.warpAffine(alpha, matrix, size, flags=cv2.INTER_LINEAR, borderValue=0)
        warped_premul = cv2.warpAffine(
            premul_rgb, matrix, size, flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
        )
        return cls._unpremultiply_rgb(warped_premul, warped_alpha), warped_alpha

    @staticmethod
    def _odd_kernel(value):
        value = max(1, int(value))
        return value if value % 2 == 1 else value + 1

    @staticmethod
    def _make_smooth_mask_from_mask(mask, threshold=8):
        hard = (mask > threshold).astype(np.uint8) * 255
        soft = cv2.dilate(hard, np.ones((9, 9), dtype=np.uint8), iterations=1)
        soft = cv2.GaussianBlur(soft, (0, 0), 3.0)
        base = (mask.astype(np.float32) * 0.55).astype(np.uint8)
        weight = soft.astype(np.float32) / 255.0
        out = soft.astype(np.float32) * weight + base.astype(np.float32) * (1.0 - weight)
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def _make_contour_ref_from_mask(mask, kernel=9, blur=0.8):
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        binary = (mask > 127).astype(np.uint8) * 255
        kernel = max(3, int(kernel))
        if kernel % 2 == 0:
            kernel += 1
        k = np.ones((kernel, kernel), np.uint8)
        dilated = cv2.dilate(binary, k, iterations=1)
        eroded = cv2.erode(binary, k, iterations=1)
        contour = cv2.subtract(dilated, eroded)
        blur = float(blur)
        if blur > 0:
            contour = cv2.GaussianBlur(contour, (0, 0), blur)
        return np.clip(contour, 0, 255).astype(np.uint8)

    @staticmethod
    def _filter_condition_components(binary, min_area=0, keep_largest=0):
        min_area = max(0, int(min_area))
        keep_largest = max(0, int(keep_largest))
        if min_area <= 0 and keep_largest <= 0:
            return binary

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((binary > 0).astype(np.uint8), 8)
        if num_labels <= 1:
            return binary

        component_ids = list(range(1, num_labels))
        component_ids.sort(key=lambda idx: int(stats[idx, cv2.CC_STAT_AREA]), reverse=True)
        if keep_largest > 0:
            keep = set(component_ids[:keep_largest])
        else:
            keep = {idx for idx in component_ids if int(stats[idx, cv2.CC_STAT_AREA]) >= min_area}

        filtered = np.zeros_like(binary)
        for idx in keep:
            filtered[labels == idx] = 255
        return filtered

    @staticmethod
    def _fill_outer_contour_mask(mask, threshold=8, close_kernel=7, dilate_kernel=11, erode_kernel=0, min_area=0, keep_largest=0, feather=0.0):
        binary = (mask > threshold).astype(np.uint8) * 255
        binary = SemiTransFontDataset._filter_condition_components(
            binary,
            min_area=min_area,
            keep_largest=keep_largest,
        )
        close_kernel = max(1, int(close_kernel))
        dilate_kernel = max(1, int(dilate_kernel))
        if close_kernel > 1:
            close_kernel = close_kernel if close_kernel % 2 == 1 else close_kernel + 1
            binary = cv2.morphologyEx(
                binary,
                cv2.MORPH_CLOSE,
                np.ones((close_kernel, close_kernel), dtype=np.uint8),
                iterations=1,
            )
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(binary)
        if contours:
            cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        if dilate_kernel > 1:
            dilate_kernel = dilate_kernel if dilate_kernel % 2 == 1 else dilate_kernel + 1
            filled = cv2.dilate(filled, np.ones((dilate_kernel, dilate_kernel), dtype=np.uint8), iterations=1)
        erode_kernel = max(0, int(erode_kernel))
        if erode_kernel > 1:
            erode_kernel = erode_kernel if erode_kernel % 2 == 1 else erode_kernel + 1
            filled = cv2.erode(filled, np.ones((erode_kernel, erode_kernel), dtype=np.uint8), iterations=1)
        if feather > 0:
            filled = cv2.GaussianBlur(filled, (0, 0), float(feather))
        return filled

    @staticmethod
    def _green_composite_rgb(straight_rgb, alpha):
        alpha_f = alpha.astype(np.float32)[..., None] / 255.0
        green = np.zeros_like(straight_rgb, dtype=np.float32)
        green[..., 1] = 255.0
        rgb = straight_rgb.astype(np.float32) * alpha_f + green * (1.0 - alpha_f)
        return np.clip(rgb, 0, 255).astype(np.uint8)

    def _letterbox_ref_pair(self, rgb, alpha, size):
        h, w = rgb.shape[:2]
        scale = min(size / h, size / w)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized_rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        resized_alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_AREA)
        rgb_canvas = np.zeros((size, size, 3), dtype=np.uint8)
        alpha_canvas = np.zeros((size, size), dtype=np.uint8)
        x_off = (size - new_w) // 2
        y_off = (size - new_h) // 2
        rgb_canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized_rgb
        alpha_canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized_alpha
        return rgb_canvas, alpha_canvas

    def _build_ref_canvas(self, straight_rgb, alpha):
        if not self.ref_quad_view:
            return self._letterbox_ref_pair(straight_rgb, alpha, self.target_resolution)

        tile = self.target_resolution // 2
        alpha_f = alpha.astype(np.float32)[..., None] / 255.0
        black_rgb = np.clip(straight_rgb.astype(np.float32) * alpha_f, 0, 255).astype(np.uint8)
        green_rgb = self._green_composite_rgb(straight_rgb, alpha)
        alpha_rgb = np.repeat(alpha[..., None], 3, axis=2)
        blank_rgb = np.zeros_like(straight_rgb, dtype=np.uint8)
        blank_alpha = np.zeros_like(alpha, dtype=np.uint8)
        if self.ref_guide_mode == "no_green":
            second_view = (blank_rgb, blank_alpha)
        else:
            second_view = (green_rgb, alpha)
        views = (
            (black_rgb, alpha),
            second_view,
            (straight_rgb, alpha),
            (alpha_rgb, alpha),
        )
        ref_canvas = np.zeros((self.target_resolution, self.target_resolution, 3), dtype=np.uint8)
        alpha_canvas = np.zeros((self.target_resolution, self.target_resolution), dtype=np.uint8)
        positions = ((0, 0), (tile, 0), (0, tile), (tile, tile))
        for (view_rgb, view_alpha), (x_off, y_off) in zip(views, positions):
            tile_rgb, tile_alpha = self._letterbox_ref_pair(view_rgb, view_alpha, tile)
            ref_canvas[y_off:y_off + tile, x_off:x_off + tile] = tile_rgb
            alpha_canvas[y_off:y_off + tile, x_off:x_off + tile] = tile_alpha
        return ref_canvas, alpha_canvas

    def apply_rgb_gaussian_padding(self, rgb, alpha):
        if not self.rgb_gaussian_padding:
            return rgb

        blur_kernel = self._odd_kernel(self.rgb_padding_blur)
        dilate_kernel = self._odd_kernel(self.rgb_padding_dilate)
        alpha_f = alpha.astype(np.float32) / 255.0
        premul_rgb = rgb.astype(np.float32) * alpha_f[..., None]

        blurred_alpha = cv2.GaussianBlur(alpha_f, (blur_kernel, blur_kernel), 0)
        blurred_premul = cv2.GaussianBlur(premul_rgb, (blur_kernel, blur_kernel), 0)
        padded_rgb = blurred_premul / np.maximum(blurred_alpha[..., None], 1e-4)

        core_mask = alpha_f > self.rgb_padding_alpha_threshold
        core_u8 = core_mask.astype(np.uint8)
        outside_dist = cv2.distanceTransform(1 - core_u8, cv2.DIST_L2, 3)
        inside_dist = cv2.distanceTransform(core_u8, cv2.DIST_L2, 3)

        outer_radius = max(1.0, float(dilate_kernel // 2))
        inner_radius = max(1.0, float(self._odd_kernel(self.rgb_padding_inner) // 2))
        outside_weight = np.clip(1.0 - outside_dist / outer_radius, 0.0, 1.0)
        inside_weight = np.clip(1.0 - inside_dist / inner_radius, 0.0, 1.0) * 0.5
        distance_weight = np.where(core_mask, inside_weight, outside_weight)
        alpha_weight = np.clip(blurred_alpha / max(self.rgb_padding_softness, 1e-6), 0.0, 1.0)
        padding_weight = np.clip(
            distance_weight * alpha_weight,
            0.0,
            self.rgb_padding_max_weight,
        )
        padding_mask = (padding_weight > 1e-4) & (blurred_alpha > 1e-5)

        out = rgb.astype(np.float32).copy()
        out[padding_mask] = (
            padded_rgb[padding_mask] * padding_weight[padding_mask, None]
            + out[padding_mask] * (1.0 - padding_weight[padding_mask, None])
        )
        return np.clip(out, 0, 255).astype(np.uint8)

    def apply_alpha_edge_blur(self, alpha):
        if not self.alpha_edge_blur or self.alpha_edge_blur_kernel <= 1 or self.alpha_edge_band <= 1:
            return alpha

        blur_kernel = self._odd_kernel(self.alpha_edge_blur_kernel)
        band_kernel = self._odd_kernel(self.alpha_edge_band)
        alpha_f = alpha.astype(np.float32) / 255.0
        blurred = cv2.GaussianBlur(alpha_f, (blur_kernel, blur_kernel), self.alpha_edge_blur_sigma)

        alpha_u8 = (alpha_f > self.rgb_padding_alpha_threshold).astype(np.uint8)
        kernel = np.ones((band_kernel, band_kernel), dtype=np.uint8)
        dilated = cv2.dilate(alpha_u8, kernel, iterations=1).astype(np.float32)
        eroded = cv2.erode(alpha_u8, kernel, iterations=1).astype(np.float32)
        edge_band = np.clip(dilated - eroded, 0.0, 1.0)
        edge_weight = cv2.GaussianBlur(edge_band, (band_kernel, band_kernel), 0)
        edge_weight = np.clip(edge_weight, 0.0, 1.0)

        out = alpha_f * (1.0 - edge_weight) + blurred * edge_weight
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)

    def apply_rgb_edge_blur(self, rgb, alpha):
        if not self.rgb_edge_blur or self.rgb_edge_blur_kernel <= 1 or self.rgb_edge_band <= 1:
            return rgb

        blur_kernel = self._odd_kernel(self.rgb_edge_blur_kernel)
        band_kernel = self._odd_kernel(self.rgb_edge_band)
        alpha_f = alpha.astype(np.float32) / 255.0
        alpha_u8 = (alpha_f > self.rgb_padding_alpha_threshold).astype(np.uint8)
        kernel = np.ones((band_kernel, band_kernel), dtype=np.uint8)
        dilated = cv2.dilate(alpha_u8, kernel, iterations=1).astype(np.float32)
        eroded = cv2.erode(alpha_u8, kernel, iterations=1).astype(np.float32)
        edge_band = np.clip(dilated - eroded, 0.0, 1.0)
        edge_weight = cv2.GaussianBlur(edge_band, (band_kernel, band_kernel), 0)
        edge_weight = np.clip(edge_weight * self.rgb_edge_blur_strength, 0.0, 1.0)

        rgb_f = rgb.astype(np.float32)
        blurred_rgb = cv2.GaussianBlur(rgb_f, (blur_kernel, blur_kernel), 0)
        out = rgb_f * (1.0 - edge_weight[..., None]) + blurred_rgb * edge_weight[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)

    def read_quad(self, rgb_path, rgba_path, mask_path, smooth_mask_path, ref_path):
        """同时读取并净化图像、mask、真实 alpha 和参考图"""
        if rgba_path is not None:
            rgba = read_image(rgba_path, cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
                raise ValueError(f"RGBA image does not have an alpha channel: {rgba_path}")
            rgb = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_BGR2RGB)
            target_alpha = rgba[:, :, 3]
        else:
            raise ValueError(f"Dataset sample must be standard RGBA: {rgba_path}")

        raw_mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE) if mask_path is not None else None
        if raw_mask is None:
            raw_mask = target_alpha.copy()
        if self.fill_condition_mask:
            raw_mask = self._fill_outer_contour_mask(
                raw_mask,
                threshold=self.condition_mask_threshold,
                close_kernel=self.condition_mask_close,
                dilate_kernel=self.condition_mask_dilate,
                erode_kernel=self.condition_mask_erode,
                min_area=self.condition_mask_min_area,
                keep_largest=self.condition_mask_keep_largest,
                feather=self.condition_mask_feather,
            )
        smooth_mask = read_image(smooth_mask_path, cv2.IMREAD_GRAYSCALE) if smooth_mask_path is not None else None
        if smooth_mask is None:
            smooth_mask = self._make_smooth_mask_from_mask(raw_mask)

        # 🌟 读取最原始的参考图 ref_img
        ref_raw = read_image(ref_path, cv2.IMREAD_UNCHANGED)
        if ref_raw is None:
            raise ValueError(f"Cannot read reference image: {ref_path}")
        if ref_raw.ndim == 3 and ref_raw.shape[2] >= 4:
            ref_rgb = cv2.cvtColor(ref_raw[:, :, :3], cv2.COLOR_BGR2RGB)
            ref_alpha = ref_raw[:, :, 3]
        else:
            raise ValueError(f"Reference image must be standard RGBA: {ref_path}")

        return rgb, raw_mask, smooth_mask, target_alpha, ref_rgb, ref_alpha

    def transform_patch(self, rgb, raw_mask, smooth_mask, target_alpha, max_size):
        """数学预判防越界仿射变换"""
        h, w = rgb.shape[:2]

        if self.disable_patch_transform:
            scale = min(1.0, max_size / max(1, w), max_size / max(1, h))
            if scale < 1.0:
                new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
                rgb, target_alpha = self._resize_straight_rgba(
                    rgb, target_alpha, (new_w, new_h), rgb_interpolation=cv2.INTER_AREA
                )
                raw_mask = cv2.resize(raw_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                smooth_mask = cv2.resize(smooth_mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                h, w = rgb.shape[:2]

            coords = cv2.findNonZero((raw_mask > 5).astype(np.uint8))
            if coords is not None:
                x, y, bw, bh = cv2.boundingRect(coords)
                pad_x, pad_y = int(bw * 0.02), int(bh * 0.02)
                x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
                x2, y2 = min(w, x + bw + pad_x), min(h, y + bh + pad_y)
                return (
                    rgb[y1:y2, x1:x2],
                    raw_mask[y1:y2, x1:x2],
                    smooth_mask[y1:y2, x1:x2],
                    target_alpha[y1:y2, x1:x2],
                )
            return rgb.copy(), raw_mask.copy(), smooth_mask.copy(), target_alpha.copy()

        if random.random() < 0.5:
            flip_code = random.choice([0, 1, -1]) 
            rgb = cv2.flip(rgb, flip_code)
            raw_mask = cv2.flip(raw_mask, flip_code)
            smooth_mask = cv2.flip(smooth_mask, flip_code)
            target_alpha = cv2.flip(target_alpha, flip_code)

        angle = random.uniform(0, 360)
        rad = np.radians(angle)
        cos, sin = np.abs(np.cos(rad)), np.abs(np.sin(rad))
        
        pred_w = h * sin + w * cos
        pred_h = h * cos + w * sin
        
        scale = min(1.0, max_size / pred_w, max_size / pred_h)
        
        if scale < 1.0:
            new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
            rgb, target_alpha = self._resize_straight_rgba(
                rgb, target_alpha, (new_w, new_h), rgb_interpolation=cv2.INTER_AREA
            )
            raw_mask = cv2.resize(raw_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            smooth_mask = cv2.resize(smooth_mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            new_w, new_h = w, h

        center = (new_w // 2, new_h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        rotated_w = int((new_h * sin + new_w * cos))
        rotated_h = int((new_h * cos + new_w * sin))
        
        M[0, 2] += (rotated_w - new_w) / 2
        M[1, 2] += (rotated_h - new_h) / 2

        transformed_rgb, transformed_target_alpha = self._warp_straight_rgba(rgb, target_alpha, M, (rotated_w, rotated_h))
        transformed_raw_mask = cv2.warpAffine(raw_mask, M, (rotated_w, rotated_h), flags=cv2.INTER_NEAREST, borderValue=0)
        transformed_smooth_mask = cv2.warpAffine(smooth_mask, M, (rotated_w, rotated_h), flags=cv2.INTER_LINEAR, borderValue=0)

        coords = cv2.findNonZero((transformed_raw_mask > 5).astype(np.uint8))
        if coords is not None:
            x, y, bw, bh = cv2.boundingRect(coords)
            pad_x, pad_y = int(bw * 0.02), int(bh * 0.02)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(rotated_w, x + bw + pad_x), min(rotated_h, y + bh + pad_y)
            
            transformed_rgb = transformed_rgb[y1:y2, x1:x2]
            transformed_raw_mask = transformed_raw_mask[y1:y2, x1:x2]
            transformed_smooth_mask = transformed_smooth_mask[y1:y2, x1:x2]
            transformed_target_alpha = transformed_target_alpha[y1:y2, x1:x2]

        return transformed_rgb, transformed_raw_mask, transformed_smooth_mask, transformed_target_alpha

    def build_target_canvas(self, patches):
        """灵活紧凑排布：靠拢后绘制到裁剪画布，再整体resize放大"""
        margin = max(8, self.final_margin)
        gap = max(8, self.layout_gap)
        canvas_w = self.target_resolution
        canvas_h = self.target_resolution

        # 第一步：变换所有patch
        patch_infos = []
        for rgb, raw_mask, smooth_mask, target_alpha, _, _ in patches:
            t_rgb, t_raw_mask, t_smooth_mask, t_target_alpha = self.transform_patch(
                rgb, raw_mask, smooth_mask, target_alpha, max_size=self.target_resolution
            )
            ph, pw = t_rgb.shape[:2]
            patch_infos.append((t_rgb, t_raw_mask, t_smooth_mask, t_target_alpha, ph, pw))

        n = len(patch_infos)

        # 第二步：生成基准布局
        placements = self._generate_layout(n, canvas_w, canvas_h, margin, gap)

        # 第三步：紧凑排列（只靠拢+居中，不放大）
        final_positions = self._compact_placement(patch_infos, placements, canvas_w, canvas_h, margin)

        # 第四步：计算内容边界框，绘制到裁剪后的临时画布
        min_x = min([x for x, y, w, h in final_positions])
        min_y = min([y for x, y, w, h in final_positions])
        max_x = max([x + w for x, y, w, h in final_positions])
        max_y = max([y + h for x, y, w, h in final_positions])
        bbox_w = max_x - min_x
        bbox_h = max_y - min_y

        temp_rgb = np.zeros((bbox_h, bbox_w, 3), dtype=np.uint8)
        temp_mask = np.zeros((bbox_h, bbox_w), dtype=np.uint8)
        temp_alpha = np.zeros((bbox_h, bbox_w), dtype=np.uint8)

        # 逐个patch绘制，同时检测raw_mask之间是否重叠
        accumulated_raw_mask = np.zeros((bbox_h, bbox_w), dtype=np.uint8)
        for idx, ((t_rgb, t_raw_mask, t_smooth_mask, t_target_alpha, ph, pw), (fx, fy, fw, fh)) in enumerate(zip(patch_infos, final_positions)):
            if ph != fh or pw != fw:
                t_rgb, t_target_alpha = self._resize_straight_rgba(
                    t_rgb, t_target_alpha, (fw, fh), rgb_interpolation=cv2.INTER_AREA
                )
                t_raw_mask = cv2.resize(t_raw_mask, (fw, fh), interpolation=cv2.INTER_NEAREST)
                t_smooth_mask = cv2.resize(t_smooth_mask, (fw, fh), interpolation=cv2.INTER_LINEAR)

            local_x = fx - min_x
            local_y = fy - min_y

            # 检测当前patch的raw_mask是否和已绘制的raw_mask重叠
            current_mask_binary = (t_raw_mask > 5).astype(np.uint8)
            roi_accumulated = accumulated_raw_mask[local_y:local_y+fh, local_x:local_x+fw]
            if idx > 0:
                draw_dist = self._min_mask_distance(
                    local_x, local_y, fw, fh, current_mask_binary, accumulated_raw_mask
                )
                if draw_dist < self.min_dist:
                    return None
            if np.any(current_mask_binary & roi_accumulated):
                return None  # 有重叠，废弃这张

            # 更新累积mask
            accumulated_raw_mask[local_y:local_y+fh, local_x:local_x+fw] = np.maximum(
                roi_accumulated, current_mask_binary)

            roi_rgb = temp_rgb[local_y:local_y+fh, local_x:local_x+fw].astype(np.float32)
            src_rgb = t_rgb.astype(np.float32)
            rgb_write_mask = np.expand_dims(t_target_alpha > 1, axis=-1)
            temp_rgb[local_y:local_y+fh, local_x:local_x+fw] = np.where(
                rgb_write_mask, src_rgb, roi_rgb
            ).astype(np.uint8)

            temp_mask[local_y:local_y+fh, local_x:local_x+fw] = np.maximum(
                temp_mask[local_y:local_y+fh, local_x:local_x+fw], t_smooth_mask)
            temp_alpha[local_y:local_y+fh, local_x:local_x+fw] = np.maximum(
                temp_alpha[local_y:local_y+fh, local_x:local_x+fw], t_target_alpha)

        # 第五步：整体resize放大到目标画布
        final_margin = self.final_margin
        target_w = canvas_w - 2 * final_margin
        target_h = canvas_h - 2 * final_margin
        scale = min(target_w / max(1, bbox_w), target_h / max(1, bbox_h))
        new_w = max(1, int(bbox_w * scale))
        new_h = max(1, int(bbox_h * scale))

        scaled_rgb, scaled_alpha = self._resize_straight_rgba(
            temp_rgb, temp_alpha, (new_w, new_h), rgb_interpolation=cv2.INTER_AREA
        )
        scaled_mask = cv2.resize(temp_mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 居中放入最终画布
        target_rgb = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        cond_structure_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        target_alpha = np.zeros((canvas_h, canvas_w), dtype=np.uint8)

        offset_x = (canvas_w - new_w) // 2
        offset_y = (canvas_h - new_h) // 2
        target_rgb[offset_y:offset_y+new_h, offset_x:offset_x+new_w] = scaled_rgb
        cond_structure_mask[offset_y:offset_y+new_h, offset_x:offset_x+new_w] = scaled_mask
        target_alpha[offset_y:offset_y+new_h, offset_x:offset_x+new_w] = scaled_alpha

        return target_rgb, cond_structure_mask, target_alpha

    def _generate_layout(self, n, W, H, margin, gap):
        """生成基准布局（cell位置），参考汉字结构"""
        cells = []
        W_use = W - 2 * margin
        H_use = H - 2 * margin

        if n == 1:
            cells.append((margin, margin, W_use, H_use))

        elif n == 2:
            # 左右或上下，各占约一半，但允许重叠调整
            w2 = (W_use - gap) // 2
            h2 = (H_use - gap) // 2
            if random.random() < 0.5:
                # 左右
                cells.append((margin, margin, w2, H_use))
                cells.append((margin + w2 + gap, margin, w2, H_use))
            else:
                # 上下
                cells.append((margin, margin, W_use, h2))
                cells.append((margin, margin + h2 + gap, W_use, h2))

        elif n == 3:
            # 品字、左中右、上中下
            w2 = (W_use - gap) // 2
            h2 = (H_use - gap) // 2
            w3 = (W_use - 2 * gap) // 3
            h3 = (H_use - 2 * gap) // 3

            layout = random.choice(['品字', '左中右', '上中下'])
            if layout == '品字':
                # 上1下2
                cells.append((margin + w2//2, margin, w2, h2))  # 上
                cells.append((margin, margin + h2 + gap, w2, h2))  # 左下
                cells.append((margin + w2 + gap, margin + h2 + gap, w2, h2))  # 右下
            elif layout == '左中右':
                cells.append((margin, margin, w3, H_use))
                cells.append((margin + w3 + gap, margin, w3, H_use))
                cells.append((margin + 2*w3 + 2*gap, margin, w3, H_use))
            else:  # 上中下
                cells.append((margin, margin, W_use, h3))
                cells.append((margin, margin + h3 + gap, W_use, h3))
                cells.append((margin, margin + 2*h3 + 2*gap, W_use, h3))

        elif n == 4:
            # 田字，但四格可以靠近
            w2 = (W_use - gap) // 2
            h2 = (H_use - gap) // 2
            # 左上、右上、左下、右下，间距用gap/2让四格更紧凑
            tight_gap = gap
            cells.append((margin, margin, w2, h2))  # 左上
            cells.append((margin + w2 + tight_gap, margin, w2, h2))  # 右上
            cells.append((margin, margin + h2 + tight_gap, w2, h2))  # 左下
            cells.append((margin + w2 + tight_gap, margin + h2 + tight_gap, w2, h2))  # 右下

        elif n == 5:
            # 上2下3 或 上3下2
            w2 = (W_use - gap) // 2
            h2 = (H_use - gap) // 2
            w3 = (W_use - 2 * gap) // 3
            if random.random() < 0.5:
                # 上2下3
                cells.append((margin, margin, w2, h2))
                cells.append((margin + w2 + gap, margin, w2, h2))
                cells.append((margin, margin + h2 + gap, w3, h2))
                cells.append((margin + w3 + gap, margin + h2 + gap, w3, h2))
                cells.append((margin + 2*w3 + 2*gap, margin + h2 + gap, w3, h2))
            else:
                # 上3下2
                cells.append((margin, margin, w3, h2))
                cells.append((margin + w3 + gap, margin, w3, h2))
                cells.append((margin + 2*w3 + 2*gap, margin, w3, h2))
                cells.append((margin, margin + h2 + gap, w2, h2))
                cells.append((margin + w2 + gap, margin + h2 + gap, w2, h2))

        elif n == 6:
            # 2×3 或 3×2
            w2 = (W_use - gap) // 2
            h2 = (H_use - gap) // 2
            w3 = (W_use - 2 * gap) // 3
            h3 = (H_use - 2 * gap) // 3
            if random.random() < 0.5:
                # 2行3列
                for row in range(2):
                    for col in range(3):
                        cx = margin + col * (w3 + gap)
                        cy = margin + row * (h2 + gap)
                        cells.append((cx, cy, w3, h2))
            else:
                # 3行2列
                for row in range(3):
                    for col in range(2):
                        cx = margin + col * (w2 + gap)
                        cy = margin + row * (h3 + gap)
                        cells.append((cx, cy, w2, h3))

        elif n == 7:
            # 上3下4 或 上4下3
            w2 = (W_use - gap) // 2
            h2 = (H_use - gap) // 2
            w3 = (W_use - 2 * gap) // 3
            w4 = (W_use - 3 * gap) // 4
            if random.random() < 0.5:
                # 上3下4
                for col in range(3):
                    cells.append((margin + col * (w3 + gap), margin, w3, h2))
                for col in range(4):
                    cells.append((margin + col * (w4 + gap), margin + h2 + gap, w4, h2))
            else:
                # 上4下3
                for col in range(4):
                    cells.append((margin + col * (w4 + gap), margin, w4, h2))
                for col in range(3):
                    cells.append((margin + col * (w3 + gap), margin + h2 + gap, w3, h2))

        elif n == 8:
            # 2×4 或 4×2
            w2 = (W_use - gap) // 2
            h2 = (H_use - gap) // 2
            w4 = (W_use - 3 * gap) // 4
            h4 = (H_use - 3 * gap) // 4
            if random.random() < 0.5:
                # 2行4列
                for row in range(2):
                    for col in range(4):
                        cx = margin + col * (w4 + gap)
                        cy = margin + row * (h2 + gap)
                        cells.append((cx, cy, w4, h2))
            else:
                # 4行2列
                for row in range(4):
                    for col in range(2):
                        cx = margin + col * (w2 + gap)
                        cy = margin + row * (h4 + gap)
                        cells.append((cx, cy, w2, h4))

        elif n == 9:
            # 3×3，紧凑排列
            w3 = (W_use - 2 * gap) // 3
            h3 = (H_use - 2 * gap) // 3
            tight_gap = gap
            for row in range(3):
                for col in range(3):
                    cx = margin + col * (w3 + tight_gap)
                    cy = margin + row * (h3 + tight_gap)
                    cells.append((cx, cy, w3, h3))

        return cells

    def _compact_placement(self, patch_infos, placements, canvas_w, canvas_h, margin):
        """贪心顺序：逐个 patch 向中心聚拢，确保不重叠"""
        min_dist = self.min_dist

        virtual_size = canvas_w * 2
        virtual_offset = canvas_w // 2

        # 第一步：计算每个 patch 的初始位置
        patch_data = []
        for idx, ((t_rgb, t_raw_mask, t_smooth_mask, t_target_alpha, ph, pw), (cx, cy, cw, ch)) in enumerate(zip(patch_infos, placements)):
            scale = min(cw / pw, ch / ph) * 0.95
            new_w = max(1, int(pw * scale))
            new_h = max(1, int(ph * scale))
            scaled_mask = cv2.resize(t_raw_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            mask_binary = (scaled_mask > 5).astype(np.uint8)
            fx = cx + virtual_offset + (cw - new_w) // 2
            fy = cy + virtual_offset + (ch - new_h) // 2
            patch_data.append([fx, fy, new_w, new_h, mask_binary, idx])

        # 第二步：逐个 patch 向中心聚拢
        occupied_mask = np.zeros((virtual_size, virtual_size), dtype=np.uint8)
        center_x = virtual_size / 2.0
        center_y = virtual_size / 2.0

        for i in range(len(patch_data)):
            fx, fy, new_w, new_h, mask_binary, idx = patch_data[i]
            orig_cx, orig_cy, cw, ch = placements[idx]

            # 初始位置是否重叠，有则推开
            init_dist = self._min_mask_distance(fx, fy, new_w, new_h, mask_binary, occupied_mask)
            if init_dist < min_dist:
                fx, fy = self._push_away(
                    fx, fy, new_w, new_h, mask_binary, occupied_mask, virtual_size, virtual_size, min_dist
                )

            # 向中心移动
            pcx = fx + new_w / 2.0
            pcy = fy + new_h / 2.0
            dx = center_x - pcx
            dy = center_y - pcy
            length = max(1.0, (dx*dx + dy*dy) ** 0.5)
            dir_x = dx / length
            dir_y = dy / length

            best_fx, best_fy = None, None
            step = 0
            max_steps = int(length * max(0.0, min(1.0, self.compact_strength)))

            while step < max_steps:
                nx = int(fx + dir_x * step)
                ny = int(fy + dir_y * step)
                if nx < 0 or ny < 0 or nx + new_w > virtual_size or ny + new_h > virtual_size:
                    break
                dist = self._min_mask_distance(nx, ny, new_w, new_h, mask_binary, occupied_mask)
                if dist < min_dist:
                    break
                best_fx, best_fy = nx, ny
                step += 1

            # fallback 位置也要 push_away
            if best_fx is None:
                best_fx = orig_cx + virtual_offset + (cw - new_w) // 2
                best_fy = orig_cy + virtual_offset + (ch - new_h) // 2
                fallback_dist = self._min_mask_distance(best_fx, best_fy, new_w, new_h, mask_binary, occupied_mask)
                if fallback_dist < min_dist:
                    best_fx, best_fy = self._push_away(
                        best_fx, best_fy, new_w, new_h, mask_binary, occupied_mask, virtual_size, virtual_size, min_dist
                    )

            # 写入 occupied_mask
            patch_data[i][0] = best_fx
            patch_data[i][1] = best_fy
            x1, y1 = max(0, int(best_fx)), max(0, int(best_fy))
            x2, y2 = min(virtual_size, int(best_fx + new_w)), min(virtual_size, int(best_fy + new_h))
            if x2 > x1 and y2 > y1:
                occupied_mask[y1:y2, x1:x2] = np.maximum(
                    occupied_mask[y1:y2, x1:x2],
                    mask_binary[y1-int(best_fy):y2-int(best_fy), x1-int(best_fx):x2-int(best_fx)]
                )

        final_positions = [(d[0] - virtual_offset, d[1] - virtual_offset, d[2], d[3]) for d in patch_data]
        return final_positions

    def _min_mask_distance(self, fx, fy, new_w, new_h, mask_binary, occupied_mask):
        """计算patch mask边缘到已占据区域的最近距离，用距离变换实现"""
        x1, y1 = max(0, fx), max(0, fy)
        x2, y2 = min(occupied_mask.shape[1], fx + new_w), min(occupied_mask.shape[0], fy + new_h)

        if x2 <= x1 or y2 <= y1:
            return 0

        local_mask = mask_binary[y1-fy:y2-fy, x1-fx:x2-fx]
        local_occupied = occupied_mask[y1:y2, x1:x2]

        # 先检查是否有直接重叠
        if np.any(local_mask & local_occupied):
            return 0

        # 用距离变换：计算local_mask边缘每个像素到local_occupied的最小距离
        # 对occupied做距离变换
        dist_map = cv2.distanceTransform((1 - local_occupied).astype(np.uint8), cv2.DIST_L2, 3)

        # 只取mask边缘像素处的距离
        mask_pixels = np.where(local_mask > 0)
        if len(mask_pixels[0]) == 0:
            return 999

        min_d = dist_map[mask_pixels].min()
        return min_d

    def _push_away(self, fx, fy, new_w, new_h, mask_binary, occupied_mask, canvas_w, canvas_h, min_dist=None):
        """初始位置重叠时，沿重叠反方向推开"""
        required_dist = self.min_dist if min_dist is None else min_dist
        fx = int(fx)
        fy = int(fy)
        for attempt in range(160):
            current_dist = self._min_mask_distance(fx, fy, new_w, new_h, mask_binary, occupied_mask)
            if current_dist >= required_dist:
                break
            x1, y1 = max(0, fx), max(0, fy)
            x2, y2 = min(canvas_w, fx + new_w), min(canvas_h, fy + new_h)
            if x2 <= x1 or y2 <= y1:
                break

            local_mask = mask_binary[y1-fy:y2-fy, x1-fx:x2-fx]
            local_occupied = occupied_mask[y1:y2, x1:x2]

            mask_ys, mask_xs = np.where(local_mask > 0)
            occ_ys, occ_xs = np.where(local_occupied > 0)
            if len(mask_xs) == 0 or len(occ_xs) == 0:
                break

            # 重叠重心
            ocx = occ_xs.mean()
            ocy = occ_ys.mean()

            # patch中心
            pcx = mask_xs.mean()
            pcy = mask_ys.mean()

            # 推开方向：从重叠重心指向patch中心
            dx = pcx - ocx
            dy = pcy - ocy
            length = max(1.0, (dx*dx + dy*dy) ** 0.5)
            dx /= length
            dy /= length

            remaining = max(1.0, required_dist - float(current_dist))
            step = max(2, int(np.ceil(remaining * 0.5)))
            next_fx = max(0, min(int(round(fx + dx * step)), canvas_w - new_w))
            next_fy = max(0, min(int(round(fy + dy * step)), canvas_h - new_h))
            if next_fx == fx and next_fy == fy:
                break
            fx, fy = next_fx, next_fy

        return fx, fy

    def __getitem__(self, index):
        ### n=1~9
        ### 【修改】唯一修改的点，讲n_max = 9 -> n_max = 2
        n = random.randint(self.num_patches_min, self.num_patches_max)
        selected_quads = self._sample_quads(index, n)

        # 1. 提取四元组
        patches = [self.read_quad(*q) for q in selected_quads]
        
        # ========================================================
        # 🌟 构建独立的 ref_img (无损等比例居中 Letterbox)
        # ========================================================
        raw_ref_rgb = patches[0][4]  # 提取第一个笔画的纯天然参考图
        raw_ref_alpha = patches[0][5]
        ref_img_canvas, ref_alpha_canvas = self._build_ref_canvas(raw_ref_rgb, raw_ref_alpha)
        ref_img_tensor = torch.tensor(ref_img_canvas.transpose(2, 0, 1)).float()
        ref_img_tensor = 2 * ref_img_tensor / 255.0 - 1.0
        ref_alpha_tensor = torch.tensor(ref_alpha_canvas).unsqueeze(0).float() / 255.0
        
        # ========================================================
        # 构建大画布并获取平滑骨架和纯净去噪目标
        # 重试机制：如果检测到 mask 重叠则废弃，重新采样
        # ========================================================
        max_retries = 10
        result = None
        for retry in range(max_retries):
            result = self.build_target_canvas(patches)
            if result is not None:
                break
            # 重叠废弃，重新采样
            n = random.randint(self.num_patches_min, self.num_patches_max)
            selected_quads = self._sample_quads(index, n)
            patches = [self.read_quad(*q) for q in selected_quads]
            # ref_img 也需要用新的第一个 patch 重建
            raw_ref_rgb = patches[0][4]
            raw_ref_alpha = patches[0][5]
            ref_img_canvas, ref_alpha_canvas = self._build_ref_canvas(raw_ref_rgb, raw_ref_alpha)
            ref_img_tensor = torch.tensor(ref_img_canvas.transpose(2, 0, 1)).float()
            ref_img_tensor = 2 * ref_img_tensor / 255.0 - 1.0
            ref_alpha_tensor = torch.tensor(ref_alpha_canvas).unsqueeze(0).float() / 255.0

        if result is None:
            raise RuntimeError(f"build_target_canvas 连续 {max_retries} 次返回 None（mask 重叠），请检查参数或减少 patch 数量")

        target_rgb, cond_structure_mask, target_alpha = result
        color_source_alpha = target_alpha.copy()
        target_rgb = self.apply_rgb_edge_blur(target_rgb, color_source_alpha)
        target_rgb = self.apply_rgb_gaussian_padding(target_rgb, color_source_alpha)
        target_alpha = self.apply_alpha_edge_blur(target_alpha)

        smooth_mask_tensor = torch.tensor(cond_structure_mask).unsqueeze(0).float()
        smooth_mask_tensor = smooth_mask_tensor / 255.0
        single_mask_tensor = smooth_mask_tensor
        target_alpha_tensor = torch.tensor(target_alpha).unsqueeze(0).float()
        target_alpha_tensor = target_alpha_tensor / 255.0

        target_img_tensor = torch.tensor(target_rgb.transpose(2, 0, 1)).float()
        target_img_tensor = 2 * target_img_tensor / 255.0 - 1.0
        if self.joint_rgb_alpha_canvas:
            target_img_tensor = pack_joint_canvas(target_img_tensor, target_alpha_tensor)
            smooth_mask_tensor = torch.cat([smooth_mask_tensor, smooth_mask_tensor], dim=2)

        mask_ref_source_tensor = single_mask_tensor if self.joint_single_mask_ref else smooth_mask_tensor
        mask_ref_img_tensor = mask_ref_source_tensor.repeat(3, 1, 1)
        mask_ref_img_tensor = 2 * mask_ref_img_tensor - 1.0

        item = {
            'ref_img': ref_img_tensor,           
            'ref_alpha': ref_alpha_tensor,
            'mask_ref_img': mask_ref_img_tensor,
            'smooth_mask': smooth_mask_tensor,   
            'target_img': target_img_tensor,
            'target_alpha': target_alpha_tensor,
        }
        if self.use_glyph_contour_ref_condition:
            contour_source = (mask_ref_source_tensor.squeeze(0).numpy() * 255.0).astype(np.uint8)
            contour_ref = self._make_contour_ref_from_mask(
                contour_source,
                kernel=self.glyph_contour_ref_kernel,
                blur=self.glyph_contour_ref_blur,
            )
            contour_ref_tensor = torch.tensor(contour_ref).unsqueeze(0).float() / 255.0
            item['glyph_contour_ref_img'] = contour_ref_tensor.repeat(3, 1, 1) * 2.0 - 1.0
        caption = self._caption_for_quad(selected_quads[0])
        if caption is not None:
            item['text'] = caption
        return item
        
    def __len__(self):
        return len(self.patch_quads)
        
if __name__ == "__main__":
    # 设置测试保存路径
    save_dir = '../dataset_shijian_test_output'
    os.makedirs(save_dir, exist_ok=True)
    
    print(">>> 正在初始化 Dataset...")
    try:
        # 请确保 dataset_dir 内部有 rgb、mask、smooth_mask、ref 四个平级文件夹
        dataset = SemiTransFontDataset(
            dataset_dir='../dataset_shijian',
            target_resolution=1024,
            min_dist=48,
            final_margin=24
        )
        print(f">>> 初始化成功！共加载 {len(dataset)} 组有效素材对。")
        
        if len(dataset) == 0:
            print(">>> 警告: 数据集为空，请检查路径。")
            exit()
            
        print(">>> 正在抽取第 0 个样本进行测试...")
        sample = dataset[0]
        
        # 🌟 修复点：测试块的 key 完全匹配 __getitem__ 返回的全新极简字典
        ref_img_tensor = sample['ref_img']
        smooth_mask_tensor = sample['smooth_mask']
        target_img_tensor = sample['target_img']
                
        print(f"ref_img shape:     {ref_img_tensor.shape} | range: [{ref_img_tensor.min():.2f}, {ref_img_tensor.max():.2f}]")
        print(f"smooth_mask shape: {smooth_mask_tensor.shape} | range: [{smooth_mask_tensor.min():.2f}, {smooth_mask_tensor.max():.2f}]")
        print(f"target_img shape:  {target_img_tensor.shape} | range: [{target_img_tensor.min():.2f}, {target_img_tensor.max():.2f}]")
        
        # 定义一个帮助函数，将 Tensor 转回 PIL 图像
        def tensor_to_pil(tensor, is_mask=False):
            arr = tensor.cpu().numpy().transpose(1, 2, 0)
            if is_mask:
                arr = arr * 255.0
            else:
                arr = (arr + 1.0) / 2.0 * 255.0
            arr = arr.astype(np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr.squeeze(-1)
            return Image.fromarray(arr)
        
        # 保存图像
        tensor_to_pil(ref_img_tensor).save(os.path.join(save_dir, "01_ref_img.png"))
        tensor_to_pil(smooth_mask_tensor, is_mask=True).save(os.path.join(save_dir, "02_smooth_mask.png"))
        tensor_to_pil(target_img_tensor).save(os.path.join(save_dir, "03_target_img.png"))
        
        print(f">>> 测试成功！请前往 '{save_dir}' 文件夹查看生成的 3 张图像。")
        print("    观察重点: ")
        print("    1. 01_ref_img: 应该是未形变的材质原图，并且居中显示 (Letterbox)。")
        print("    2. 02_smooth_mask: 应该是多笔画拼合的平滑字形骨架。")
        print("    3. 03_target_img: 应该是只有 512x512 的纯净拼合半透明火焰/烟雾图 (无白条)。")
        
    except Exception as e:
        print(f">>> 运行测试时发生错误: {e}")
        import traceback
        traceback.print_exc()
