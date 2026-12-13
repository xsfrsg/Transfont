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


def make_ref_quad_view(ref_rgba: Image.Image, resolution: int) -> Image.Image:
    lanczos = getattr(Image, "Resampling", Image).LANCZOS
    ref_rgba = ref_rgba.convert("RGBA").resize((resolution, resolution), lanczos)
    black = Image.new("RGBA", ref_rgba.size, (0, 0, 0, 255))
    green = Image.new("RGBA", ref_rgba.size, (0, 255, 0, 255))
    black_comp = Image.alpha_composite(black, ref_rgba).convert("RGB")
    green_comp = Image.alpha_composite(green, ref_rgba).convert("RGB")
    straight_rgb = ref_rgba.convert("RGB")
    alpha_rgb = Image.merge("RGB", (ref_rgba.getchannel("A"),) * 3)

    tile = resolution // 2
    canvas = Image.new("RGB", (resolution, resolution), (0, 0, 0))
    for image, xy in (
        (black_comp, (0, 0)),
        (green_comp, (tile, 0)),
        (straight_rgb, (0, tile)),
        (alpha_rgb, (tile, tile)),
    ):
        canvas.paste(image.resize((tile, tile), lanczos), xy)
    return canvas
