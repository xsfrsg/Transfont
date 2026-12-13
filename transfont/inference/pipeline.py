"""Shared image conditioning, LoRA loading and inference options."""

import argparse
import random
from contextlib import nullcontext
import re
from pathlib import Path

import torch
from PIL import Image

from diffusers import Flux2KleinPipeline

from ..config import advanced_options, DATA, LORA_NAME, lora_path, model_path
from ..canvas import make_ref_quad_view


def add_inference_arguments(parser, argv):
    """Options shared by the RGBA and BSG command-line interfaces."""
    advanced = advanced_options(parser, argv)
    parser.add_argument("--config", type=Path, help="Weight settings INI file. Defaults to weights.ini.")
    parser.add_argument("--pretrained_model_name_or_path")
    parser.add_argument("--checkpoint_dir", type=Path)
    advanced("--lora_weight_name", default=LORA_NAME)
    advanced("--lora_scale", type=float, default=1.0)
    parser.add_argument("--mask_dir", default=str(DATA / "masks"))
    parser.add_argument("--mask_path", default=None)
    advanced("--mask_keys", default=None, help="Comma-separated filename fragments, e.g. 000014,000018.")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--seed", type=int, default=-1, help="-1 draws a fresh random base seed for this batch.")
    advanced("--seed_stride", type=int, default=1009, help="Add this value per mask index. 0 keeps the same seed.")
    advanced("--limit", type=int, default=None)
    advanced("--max_sequence_length", type=int, default=512)
    advanced("--device", default="auto")
    advanced("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="bf16")

    return advanced


def resolve_inference_weights(parser, args, task):
    args.pretrained_model_name_or_path = model_path(parser, args.pretrained_model_name_or_path, args.config)
    args.checkpoint_dir = lora_path(parser, args.checkpoint_dir, task, args.config, args.lora_weight_name)
    return args


def load_inference_pipeline(args, device, dtype):
    pipe = Flux2KleinPipeline.from_pretrained(args.pretrained_model_name_or_path, torch_dtype=dtype)
    weight = args.checkpoint_dir  # lora_path resolves files and checkpoint folders.
    pipe.load_lora_weights(str(weight.parent), weight_name=weight.name, adapter_name=args.lora_adapter_name)
    pipe.set_adapters([args.lora_adapter_name], adapter_weights=[args.lora_scale])
    return pipe.to(device=device, dtype=dtype)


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


def prepare_glyph_mask(mask_path, resolution):
    with Image.open(mask_path) as image:
        if image.mode in ("P", "PA"):
            image = image.convert("RGBA")
        mask = image.convert("L").resize((resolution, resolution), Image.Resampling.NEAREST)
    return mask, mask.convert("RGB")


def prepare_reference(ref_path: Path, resolution: int, *, quad_view: bool):
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference image does not exist: {ref_path}")
    ref_img = Image.open(ref_path)
    if ref_img.mode in ("P", "PA"):
        ref_img = ref_img.convert("RGBA")
    if ref_img.mode == "RGBA":
        ref_rgba = ref_img.resize((resolution, resolution), Image.Resampling.LANCZOS)
        black = Image.new("RGBA", ref_rgba.size, (0, 0, 0, 255))
        ref_rgb = Image.alpha_composite(black, ref_rgba).convert("RGB")
        if quad_view:
            ref_rgb = make_ref_quad_view(ref_rgba, resolution)
        return ref_rgb, ref_rgba
    ref_rgb = ref_img.convert("RGB").resize((resolution, resolution), Image.Resampling.LANCZOS)
    return ref_rgb, None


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


def select_masks(args, base_dir):
    mask_dir = resolve_path(args.mask_dir, base_dir)
    mask_path = resolve_path(args.mask_path, base_dir)
    mask_keys = [part.strip() for part in args.mask_keys.split(",") if part.strip()] if args.mask_keys else None
    masks = list_masks(mask_dir, mask_path, mask_keys, args.limit)
    source = {
        "mask_dir": str(mask_dir) if mask_dir else None,
        "mask_path": str(mask_path) if mask_path else None,
    }
    return masks, source, mask_keys


def setup_pipeline(args):
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    base_seed = args.seed if args.seed >= 0 else random.SystemRandom().randint(0, 2**31 - 1)
    print(f"[info] Device: {device}, dtype: {dtype}")
    pipe = load_inference_pipeline(args, device, dtype)
    use_autocast = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    autocast_ctx = torch.autocast(device_type=device.type, dtype=dtype) if use_autocast else nullcontext()
    return pipe, device, base_seed, autocast_ctx
