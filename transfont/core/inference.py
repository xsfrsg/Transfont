import argparse
import json
import os
import random
import re
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageChops, ImageFilter

from flux_backend import Flux2KleinPipeline, condition_kwargs, load_pipeline
from joint_canvas import unpack_joint_canvas
from reference_guide import make_ref_quad_view
from variants import configure_parser


DEFAULT_PROMPT = (
    "Input reference image 1 is a 2 by 2 material guide containing black-background premultiplied RGB, "
    "green-background premultiplied RGB, straight RGB, and alpha opacity. "
    "Input reference image 2 is the glyph mask that defines the readable core stroke skeleton of the Chinese character; "
    "it is a structural guide, not a hard clipping matte. "
    "The detailed texture, color, and opacity should come from reference image 1. "
    "Output a 2048 by 1024 side-by-side two panel transparent Chinese typography image: "
    "the left 1024 by 1024 panel is the RGB glyph on black background, "
    "using the visual material appearance from reference image 1 and the readable core shape from reference image 2; "
    "the right 1024 by 1024 panel is the matching grayscale alpha opacity map of the same glyph structure. "
    "Both output panels must stay spatially aligned, preserve a readable glyph structure, "
    "and allow soft material falloff, feathering, and natural wisps to extend slightly beyond the core mask when implied by the material reference."
)


def patchify_latents(latents: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = latents.shape
    if height % 2 != 0 or width % 2 != 0:
        raise ValueError(f"Patchify expects even spatial size, got {height}x{width}.")
    latents = latents.view(batch, channels, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    return latents.reshape(batch, (height // 2) * (width // 2), channels * 4)


def build_packed_font_condition(
    mask: torch.Tensor,
    scale_factor: float = 1 / 8,
    contour_kernel: int = 3,
    threshold: float = 0.5,
) -> torch.Tensor:
    font_mask = F.interpolate(mask, scale_factor=scale_factor, mode="area").clamp(0, 1)
    binary_mask = (mask > threshold).to(mask.dtype)
    kernel = max(3, int(contour_kernel))
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    dilated = F.max_pool2d(binary_mask, kernel_size=kernel, stride=1, padding=pad)
    eroded = 1.0 - F.max_pool2d(1.0 - binary_mask, kernel_size=kernel, stride=1, padding=pad)
    contour = F.interpolate((dilated - eroded).clamp(0, 1), scale_factor=scale_factor, mode="area")
    return patchify_latents(torch.cat([font_mask, contour], dim=1))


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


def make_mask_tensor(
    mask_path: Path,
    resolution: int,
    device: torch.device,
    dtype: torch.dtype,
    joint_rgb_alpha_canvas: bool,
    joint_single_mask_ref: bool,
    use_font_mask_adapter: bool,
) -> tuple[torch.Tensor | None, torch.Tensor, Image.Image, Image.Image]:
    mask_img = Image.open(mask_path)
    if mask_img.mode in ("P", "PA"):
        mask_img = mask_img.convert("RGBA")
    mask_img = mask_img.convert("L").resize((resolution, resolution), Image.Resampling.NEAREST)
    if joint_rgb_alpha_canvas and not joint_single_mask_ref:
        condition_mask_img = Image.new("L", (resolution * 2, resolution), 0)
        condition_mask_img.paste(mask_img, (0, 0))
        condition_mask_img.paste(mask_img, (resolution, 0))
    else:
        condition_mask_img = mask_img
    mask_array = np.array(condition_mask_img, dtype=np.float32) / 255.0
    mask_tensor = torch.from_numpy(mask_array).unsqueeze(0).unsqueeze(0).to(device=device, dtype=dtype)
    packed_font_mask = build_packed_font_condition(mask_tensor) if use_font_mask_adapter else None
    mask_ref_img = Image.merge("RGB", (condition_mask_img, condition_mask_img, condition_mask_img))
    return packed_font_mask, mask_tensor, mask_img, mask_ref_img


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


def load_module_state(module: torch.nn.Module | None, path: Path, label: str, strict: bool = True) -> None:
    if module is None:
        print(f"[warn] Transformer has no {label}; skipped {path.name}.")
        return
    if not path.exists():
        print(f"[warn] {path.name} not found: {path}")
        return
    state = torch.load(path, map_location="cpu", weights_only=True)
    module.load_state_dict(state, strict=strict)
    print(f"[info] Loaded {label}: {path}")


def load_alpha_projection(module: torch.nn.Module, path: Path, adapter_name: str) -> None:
    """Load a plain or PEFT-wrapped alpha head from the selected checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    target = module.state_dict()
    base_key = "base_layer.weight" if "base_layer.weight" in target else "weight"
    source_key = "base_layer.weight" if "base_layer.weight" in state else "weight"
    if source_key not in state:
        raise ValueError(f"Missing projection weights in {path}")
    mapped = {base_key: state[source_key]}
    for kind in ("lora_A", "lora_B"):
        active = f"{kind}.{adapter_name}.weight"
        historical = f"{kind}.default.weight"
        if active in target:
            if active in state:
                mapped[active] = state[active]
            elif historical in state:
                mapped[active] = state[historical]
        elif active in state or historical in state:
            raise ValueError(f"{path} contains {kind} but the selected LoRA has no alpha projection adapter")
    module.load_state_dict(mapped, strict=False)
    print(f"[info] Loaded alpha_proj_out: {path} ({', '.join(mapped)})")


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


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch inference for the current joint RGB-alpha LoRA experiment.")
    parser.add_argument("--pretrained_model_name_or_path", default=str(Path(__file__).resolve().parents[2] / "weights/FLUX.2-klein-base-4B"))
    parser.add_argument("--checkpoint_dir", default="checkpoint-3000")
    parser.add_argument("--lora_weight_name", default="pytorch_lora_weights.safetensors")
    parser.add_argument("--lora_adapter_name", default="bubble_lora")
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument("--skip_lora", type=int, default=0, help="If 1, run the base model without loading LoRA weights.")
    parser.add_argument("--extra_lora_dir", default=None, help="Optional second LoRA directory or weight file to blend.")
    parser.add_argument("--extra_lora_weight_name", default="pytorch_lora_weights.safetensors")
    parser.add_argument("--extra_lora_adapter_name", default="extra_lora")
    parser.add_argument("--extra_lora_scale", type=float, default=0.0)
    parser.add_argument("--mask_dir", default=str(Path(__file__).resolve().parents[2] / "data/masks"))
    parser.add_argument("--mask_path", default=None)
    parser.add_argument("--mask_keys", default=None, help="Comma-separated filename fragments, e.g. 000014,000018.")
    parser.add_argument("--ref_path", default=str(Path(__file__).resolve().parents[2] / "data/references/bubble.png"))
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompt_file", default=None)
    parser.add_argument("--output_dir", default="infer_outputs/checkpoint-3000")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--guidance_scales", default=None, help="Optional comma-separated CFG sweep, e.g. 0,0.5,1,2,4.")
    parser.add_argument("--seed", type=int, default=-1, help="-1 draws a fresh random base seed for this batch.")
    parser.add_argument("--seed_stride", type=int, default=1009, help="Add this value per mask index. 0 keeps the same seed.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--return_alpha", type=int, default=0)
    parser.add_argument("--joint_rgb_alpha_canvas", type=int, default=1)
    parser.add_argument("--joint_single_mask_ref", type=int, default=1)
    parser.add_argument("--ref_quad_view", type=int, default=1)
    parser.add_argument("--ref_guide_mode", type=str, default="full", choices=["full", "no_green"])
    parser.add_argument("--use_font_mask_adapter", type=int, default=0)
    parser.add_argument("--use_glyph_contour_ref_condition", type=int, default=0)
    parser.add_argument("--glyph_contour_ref_kernel", type=int, default=9)
    parser.add_argument("--glyph_contour_ref_blur", type=float, default=0.8)
    parser.add_argument("--save_inputs", type=int, default=1)
    parser.add_argument("--compare_tile_size", type=int, default=256)
    parser.add_argument("--max_sheet_pixels", type=int, default=25_000_000)
    configure_parser(parser, "infer", argv, default_prompt=DEFAULT_PROMPT)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    checkpoint_dir = resolve_path(args.checkpoint_dir, base_dir)
    extra_lora_dir = resolve_path(args.extra_lora_dir, base_dir)
    mask_dir = resolve_path(args.mask_dir, base_dir)
    mask_path = resolve_path(args.mask_path, base_dir)
    ref_path = resolve_path(args.ref_path, base_dir)
    output_dir = resolve_path(args.output_dir, base_dir)
    if checkpoint_dir is None or ref_path is None or output_dir is None:
        raise ValueError("checkpoint_dir, ref_path, and output_dir are required.")

    mask_keys = [part.strip() for part in args.mask_keys.split(",") if part.strip()] if args.mask_keys else None
    masks = list_masks(mask_dir, mask_path, mask_keys, args.limit)
    prompt = load_prompt(args, base_dir)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)

    print(f"[info] Device: {device}, dtype: {dtype}")
    print(f"[info] Checkpoint: {checkpoint_dir}")
    print(f"[info] Reference: {ref_path}")
    print(f"[info] Selected masks: {len(masks)}")
    base_seed = args.seed if args.seed >= 0 else random.SystemRandom().randint(0, 2**31 - 1)
    print(f"[info] Prompt: {prompt}")
    print(f"[info] Base seed: {base_seed}, seed stride: {args.seed_stride}")
    guidance_scales = parse_float_list(args.guidance_scales) or [args.guidance_scale]
    print(f"[info] Guidance scales: {guidance_scales}")

    use_alpha_branch = bool(args.return_alpha and not args.joint_rgb_alpha_canvas)
    pipe = load_pipeline(
        args.pretrained_model_name_or_path, dtype,
        extended=bool(args.use_font_mask_adapter or use_alpha_branch),
    )

    sidecar_dir = checkpoint_dir.parent if checkpoint_dir.is_file() else checkpoint_dir
    if args.skip_lora:
        print("[info] LoRA loading skipped; running base model only.")
    else:
        adapter_names = [args.lora_adapter_name]
        adapter_scales = [args.lora_scale]
        load_lora_adapter(pipe, checkpoint_dir, args.lora_weight_name, args.lora_adapter_name)
        if extra_lora_dir is not None and args.extra_lora_scale != 0:
            load_lora_adapter(pipe, extra_lora_dir, args.extra_lora_weight_name, args.extra_lora_adapter_name)
            adapter_names.append(args.extra_lora_adapter_name)
            adapter_scales.append(args.extra_lora_scale)
        elif extra_lora_dir is not None:
            print(f"[info] extra_lora_dir was provided but extra_lora_scale is 0; skipped: {extra_lora_dir}")
        set_lora_adapters(pipe, adapter_names, adapter_scales)
        if args.use_font_mask_adapter:
            load_module_state(pipe.transformer.font_gate_fc, sidecar_dir / "font_gate_fc.bin", "font_gate_fc")
        if use_alpha_branch:
            load_alpha_projection(pipe.transformer.alpha_proj_out, sidecar_dir / "alpha_proj_out.bin", args.lora_adapter_name)
            load_module_state(pipe.transformer.alpha_fusion_head, sidecar_dir / "alpha_fusion_head.bin", "alpha_fusion_head")
    pipe = pipe.to(device=device, dtype=dtype)
    pipe.set_progress_bar_config(disable=False)

    ref_img, ref_rgba = prepare_ref_image(
        ref_path=ref_path,
        resolution=args.resolution,
        device=device,
        dtype=dtype,
        joint_rgb_alpha_canvas=bool(args.joint_rgb_alpha_canvas),
        ref_quad_view=bool(args.ref_quad_view),
        ref_guide_mode=args.ref_guide_mode,
    )

    rgba_dir = output_dir / "rgba_png"
    rgb_dir = output_dir / "rgb_png"
    alpha_dir = output_dir / "alpha_png"
    alpha_rgb_dir = output_dir / "alpha_rgb_proxy"
    joint_canvas_dir = output_dir / "joint_canvas_png"
    compare_dir = output_dir / "comparison_grid"
    input_dir = output_dir / "inputs"
    for path in (rgba_dir, rgb_dir, alpha_dir, alpha_rgb_dir, joint_canvas_dir, compare_dir):
        path.mkdir(parents=True, exist_ok=True)
    if args.save_inputs:
        input_dir.mkdir(parents=True, exist_ok=True)
        ref_img.save(input_dir / "ref_black_composite.png")
        if ref_rgba is not None:
            ref_rgba.save(input_dir / "ref_rgba_source.png")

    rows = []
    use_autocast = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    autocast_ctx = torch.autocast(device_type=device.type, dtype=dtype) if use_autocast else nullcontext()

    for idx, mask in enumerate(masks):
        sample_seed = base_seed + idx * args.seed_stride
        packed_font_mask, mask_tensor, mask_preview, mask_ref_img = make_mask_tensor(
            mask,
            args.resolution,
            device,
            dtype,
            joint_rgb_alpha_canvas=bool(args.joint_rgb_alpha_canvas),
            joint_single_mask_ref=bool(args.joint_single_mask_ref),
            use_font_mask_adapter=bool(args.use_font_mask_adapter),
        )
        glyph_contour_ref_img = None
        if args.use_glyph_contour_ref_condition:
            glyph_contour_ref_img = make_glyph_contour_ref_image(
                mask_ref_img.convert("L"),
                kernel=args.glyph_contour_ref_kernel,
                blur=args.glyph_contour_ref_blur,
            )
        stem = f"{idx + 1:03d}_{safe_name(mask.stem)}_seed{sample_seed}"
        sweep_tiles = []
        condition_images = [ref_img, mask_ref_img]
        if glyph_contour_ref_img is not None:
            condition_images.append(glyph_contour_ref_img)
        if args.save_inputs:
            mask_preview.save(input_dir / f"{stem}_mask_source.png")
            mask_ref_img.save(input_dir / f"{stem}_mask_ref_condition.png")
            if glyph_contour_ref_img is not None:
                glyph_contour_ref_img.save(input_dir / f"{stem}_glyph_contour_ref_condition.png")

        for guidance_scale in guidance_scales:
            tag = scale_tag(guidance_scale)
            name_stem = stem if len(guidance_scales) == 1 else f"{stem}_cfg{tag}"
            generator = torch.Generator(device=device).manual_seed(sample_seed)
            with torch.inference_mode(), autocast_ctx:
                result = pipe(
                    prompt=prompt,
                    image=condition_images,
                    height=args.resolution,
                    width=args.resolution * 2 if args.joint_rgb_alpha_canvas else args.resolution,
                    max_sequence_length=args.max_sequence_length,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                    **condition_kwargs(font_mask=packed_font_mask, return_alpha=use_alpha_branch),
                )

            if args.joint_rgb_alpha_canvas:
                joint_image = result.images[0].convert("RGB")
                rgb_image, alpha_image, rgba_image = unpack_joint_canvas(joint_image, args.resolution)
                joint_image.save(joint_canvas_dir / f"{name_stem}_joint_canvas.png")
                rgb_image.save(rgb_dir / f"{name_stem}_rgb.png")
                alpha_image.save(alpha_dir / f"{name_stem}_alpha.png")
                rgba_image.save(rgba_dir / f"{name_stem}_rgba.png")
            else:
                rgb_image = result.images[0].convert("RGB")
                rgb_image.save(rgb_dir / f"{name_stem}_rgb.png")
                if args.return_alpha and getattr(result, "rgba_images", None):
                    alpha_image = result.alpha_images[0].convert("L")
                    rgba_image = result.rgba_images[0].convert("RGBA")
                    alpha_image.save(alpha_dir / f"{name_stem}_alpha.png")
                    rgba_image.save(rgba_dir / f"{name_stem}_rgba.png")
                    if getattr(result, "alpha_rgb_images", None):
                        result.alpha_rgb_images[0].save(alpha_rgb_dir / f"{name_stem}_alpha_rgb.png")
                else:
                    alpha_image = Image.new("L", rgb_image.size, 255)
                    rgba_image = rgb_image.convert("RGBA")
                    rgba_image.save(rgba_dir / f"{name_stem}_rgba.png")

            row = make_compare_row(rgb_image, alpha_image, rgba_image, mask_preview, min(args.compare_tile_size, args.resolution))
            row.save(compare_dir / f"{name_stem}_compare.png")
            rows.append(row)
            sweep_tiles.append((f"cfg {guidance_scale:g}", rgb_image))

        if len(sweep_tiles) > 1:
            save_scale_sheet(
                sweep_tiles,
                compare_dir / f"{stem}_cfg_sweep.png",
                min(args.compare_tile_size, args.resolution),
            )
        if args.save_inputs:
            mask_preview.save(input_dir / f"{stem}_mask.png")
        print(f"[done] {idx + 1}/{len(masks)} saved: {stem}")

    save_contact_sheet(rows, compare_dir / "validation_compare_batch.png", args.max_sheet_pixels)
    metadata = {
        "pretrained_model_name_or_path": args.pretrained_model_name_or_path,
        "checkpoint_dir": str(checkpoint_dir),
        "lora_weight_name": args.lora_weight_name,
        "lora_adapter_name": args.lora_adapter_name,
        "lora_scale": args.lora_scale,
        "skip_lora": bool(args.skip_lora),
        "extra_lora_dir": str(extra_lora_dir) if extra_lora_dir else None,
        "extra_lora_weight_name": args.extra_lora_weight_name,
        "extra_lora_adapter_name": args.extra_lora_adapter_name,
        "extra_lora_scale": args.extra_lora_scale,
        "mask_dir": str(mask_dir) if mask_dir else None,
        "mask_path": str(mask_path) if mask_path else None,
        "mask_keys": mask_keys,
        "ref_path": str(ref_path),
        "prompt": prompt,
        "resolution": args.resolution,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "guidance_scales": guidance_scales,
        "seed_arg": args.seed,
        "base_seed": base_seed,
        "seed_stride": args.seed_stride,
        "return_alpha": bool(args.return_alpha),
        "joint_rgb_alpha_canvas": bool(args.joint_rgb_alpha_canvas),
        "joint_single_mask_ref": bool(args.joint_single_mask_ref),
        "ref_quad_view": bool(args.ref_quad_view),
        "ref_guide_mode": args.ref_guide_mode,
        "use_font_mask_adapter": bool(args.use_font_mask_adapter),
        "use_glyph_contour_ref_condition": bool(args.use_glyph_contour_ref_condition),
        "glyph_contour_ref_kernel": args.glyph_contour_ref_kernel,
        "glyph_contour_ref_blur": args.glyph_contour_ref_blur,
        "count": len(masks),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "infer_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Batch inference outputs: {output_dir}")


if __name__ == "__main__":
    main()
