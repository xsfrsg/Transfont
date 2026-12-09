"""Shared image conditioning, LoRA loading and previews."""

import argparse
import re
from pathlib import Path

import torch
from PIL import Image, ImageChops, ImageFilter

from .flux_backend import Flux2KleinPipeline
from .reference_guide import make_ref_quad_view


def make_glyph_contour_ref_image(mask_image: Image.Image, kernel: int = 9, blur: float = 0.8) -> Image.Image:
    mask = mask_image.convert("L")
    binary = mask.point(lambda p: 255 if p > 127 else 0)
    kernel = max(3, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    dilated = binary.filter(ImageFilter.MaxFilter(kernel))
    eroded = binary.filter(ImageFilter.MinFilter(kernel))
    contour = ImageChops.subtract(dilated, eroded)
    blur = float(blur)
    if blur > 0:
        contour = contour.filter(ImageFilter.GaussianBlur(blur))
    return Image.merge("RGB", (contour, contour, contour))


def resolve_path(path: str | None, base_dir: Path) -> Path | None:
    if not path:
        return None
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate


def safe_name(text: str) -> str:
    text = re.sub(r"[^0-9A-Za-z_.-]+", "_", text.strip())
    return text[:96].strip("_") or "sample"


def choose_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def choose_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "fp32":
        return torch.float32
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def list_masks(mask_dir: Path | None, mask_path: Path | None, mask_keys: list[str] | None, limit: int | None) -> list[Path]:
    if mask_path is not None:
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask file does not exist: {mask_path}")
        return [mask_path]
    if mask_dir is None or not mask_dir.is_dir():
        raise FileNotFoundError(f"Mask directory does not exist: {mask_dir}")

    suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    files = sorted(p for p in mask_dir.iterdir() if p.is_file() and p.suffix.lower() in suffixes)
    if mask_keys:
        lowered_keys = [key.lower() for key in mask_keys]
        files = [p for p in files if any(key in p.stem.lower() or key in p.name.lower() for key in lowered_keys)]
    if limit is not None:
        files = files[:limit]
    if not files:
        raise FileNotFoundError(f"No masks selected from: {mask_dir}")
    return files


def load_prompt(args: argparse.Namespace, base_dir: Path) -> str:
    if not args.prompt_file:
        return args.prompt
    prompt_file = resolve_path(args.prompt_file, base_dir)
    if prompt_file is None or not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file does not exist: {prompt_file}")
    return prompt_file.read_text(encoding="utf-8").strip()


def prepare_glyph_mask(mask_path, resolution, joint_canvas, single_mask_ref):
    with Image.open(mask_path) as image:
        if image.mode in ("P", "PA"):
            image = image.convert("RGBA")
        mask = image.convert("L").resize((resolution, resolution), Image.Resampling.NEAREST)
    condition = mask
    if joint_canvas and not single_mask_ref:
        condition = Image.new("L", (2 * resolution, resolution))
        condition.paste(mask, (0, 0))
        condition.paste(mask, (resolution, 0))
    return mask, condition.convert("RGB")


def prepare_ref_image(
    ref_path: Path,
    resolution: int,
    device: torch.device,
    dtype: torch.dtype,
    joint_rgb_alpha_canvas: bool,
    ref_quad_view: bool,
    ref_guide_mode: str,
) -> tuple[Image.Image, Image.Image | None]:
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference image does not exist: {ref_path}")
    ref_img = Image.open(ref_path)
    if ref_img.mode in ("P", "PA"):
        ref_img = ref_img.convert("RGBA")
    if ref_img.mode == "RGBA":
        ref_rgba = ref_img.resize((resolution, resolution), Image.Resampling.LANCZOS)
        black = Image.new("RGBA", ref_rgba.size, (0, 0, 0, 255))
        ref_rgb = Image.alpha_composite(black, ref_rgba).convert("RGB")
        if ref_quad_view:
            ref_rgb = make_ref_quad_view(ref_rgba, resolution, ref_guide_mode)
        return ref_rgb, ref_rgba
    ref_rgb = ref_img.convert("RGB").resize((resolution, resolution), Image.Resampling.LANCZOS)
    return ref_rgb, None


def load_lora_adapter(pipe: Flux2KleinPipeline, checkpoint_dir: Path, lora_weight_name: str, adapter_name: str) -> None:
    if checkpoint_dir.is_file():
        pipe.load_lora_weights(str(checkpoint_dir.parent), weight_name=checkpoint_dir.name, adapter_name=adapter_name)
        print(f"[info] Loaded LoRA file: {checkpoint_dir}")
    else:
        weight_path = checkpoint_dir / lora_weight_name
        if not weight_path.exists():
            raise FileNotFoundError(f"LoRA weight not found: {weight_path}")
        pipe.load_lora_weights(str(checkpoint_dir), weight_name=lora_weight_name, adapter_name=adapter_name)
        print(f"[info] Loaded LoRA directory: {checkpoint_dir}")


def set_lora_adapters(pipe: Flux2KleinPipeline, adapter_names: list[str], adapter_scales: list[float]) -> None:
    if hasattr(pipe, "set_adapters"):
        try:
            pipe.set_adapters(adapter_names, adapter_weights=adapter_scales)
        except TypeError:
            if len(adapter_names) != 1:
                raise
            pipe.set_adapters(adapter_names[0], adapter_weights=adapter_scales[0])
    print(f"[info] Active LoRA adapters: {list(zip(adapter_names, adapter_scales))}")


def resize_for_sheet(image: Image.Image, tile_size: int, nearest: bool = False) -> Image.Image:
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    return image.resize((tile_size, tile_size), resample)


def checkerboard(size: tuple[int, int], block: int = 16) -> Image.Image:
    width, height = size
    board = Image.new("RGB", size, (210, 210, 210))
    light = Image.new("RGB", (block, block), (245, 245, 245))
    dark = Image.new("RGB", (block, block), (190, 190, 190))
    for y in range(0, height, block):
        for x in range(0, width, block):
            board.paste(light if ((x // block + y // block) % 2 == 0) else dark, (x, y))
    return board


def rgba_on_checkerboard(rgba_image: Image.Image) -> Image.Image:
    rgba = rgba_image.convert("RGBA")
    bg = checkerboard(rgba.size).convert("RGBA")
    return Image.alpha_composite(bg, rgba).convert("RGB")


def rgba_over_mask(rgba_image: Image.Image, mask_image: Image.Image) -> Image.Image:
    rgba = rgba_image.convert("RGBA")
    mask_l = mask_image.convert("L").resize(rgba.size, Image.Resampling.NEAREST)
    base = Image.new("RGBA", rgba.size, (16, 16, 16, 255))
    mask_tint = Image.new("RGBA", rgba.size, (255, 48, 48, 150))
    base = Image.composite(mask_tint, base, mask_l)
    return Image.alpha_composite(base, rgba).convert("RGB")


def make_compare_row(
    rgb_image: Image.Image,
    alpha_image: Image.Image,
    rgba_image: Image.Image,
    mask_image: Image.Image,
    tile_size: int,
) -> Image.Image:
    tiles = (
        resize_for_sheet(rgb_image.convert("RGB"), tile_size),
        resize_for_sheet(alpha_image.convert("L"), tile_size).convert("RGB"),
        resize_for_sheet(rgba_on_checkerboard(rgba_image), tile_size),
        resize_for_sheet(mask_image.convert("L"), tile_size, nearest=True).convert("RGB"),
        resize_for_sheet(rgba_over_mask(rgba_image, mask_image), tile_size),
    )
    row = Image.new("RGB", (tile_size * len(tiles), tile_size), (0, 0, 0))
    for idx, tile in enumerate(tiles):
        row.paste(tile, (idx * tile_size, 0))
    return row


def save_contact_sheet(rows: list[Image.Image], path: Path, max_pixels: int) -> bool:
    if not rows:
        return False
    width = max(row.width for row in rows)
    height = sum(row.height for row in rows)
    if width * height > max_pixels:
        return False
    sheet = Image.new("RGB", (width, height), (0, 0, 0))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    sheet.save(path)
    return True


def parse_float_list(value: str | None) -> list[float]:
    if not value:
        return []
    scales = []
    for item in value.split(","):
        item = item.strip()
        if item:
            scales.append(float(item))
    return scales


def scale_tag(scale: float) -> str:
    return f"{scale:.3f}".replace("-", "m").replace(".", "p")


def save_scale_sheet(images: list[tuple[str, Image.Image]], path: Path, tile_size: int) -> None:
    if not images:
        return
    sheet = Image.new("RGB", (tile_size * len(images), tile_size), (0, 0, 0))
    for idx, (label, image) in enumerate(images):
        tile = resize_for_sheet(image.convert("RGB"), tile_size)
        sheet.paste(tile, (idx * tile_size, 0))
    sheet.save(path)


