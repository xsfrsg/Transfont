"""Map appearance and opacity between RGBA and the Klein RGB canvas."""

import torch
from PIL import Image


def pack_joint_canvas(rgb: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Join CHW RGB in [-1, 1] and one-channel CHW opacity in [0, 1]."""
    alpha_rgb = alpha.repeat(3, 1, 1) * 2.0 - 1.0
    return torch.cat([rgb, alpha_rgb], dim=-1)


def unpack_joint_canvas(canvas: Image.Image, resolution: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Return square RGB, grayscale opacity and combined RGBA from the decoded canvas."""
    canvas = canvas.convert("RGB")
    rgb = canvas.crop((0, 0, resolution, resolution))
    alpha = canvas.crop((resolution, 0, 2 * resolution, resolution)).convert("L")
    rgba = rgb.convert("RGBA")
    rgba.putalpha(alpha)
    return rgb, alpha, rgba
