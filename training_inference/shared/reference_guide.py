"""Build the four-panel material guide for inference and training validation."""

from PIL import Image


def make_ref_quad_view(ref_rgba: Image.Image, resolution: int, ref_guide_mode: str = "full") -> Image.Image:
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
    second_view = green_comp if str(ref_guide_mode) != "no_green" else Image.new("RGB", ref_rgba.size, (0, 0, 0))
    for image, xy in (
        (black_comp, (0, 0)),
        (second_view, (tile, 0)),
        (straight_rgb, (0, tile)),
        (alpha_rgb, (tile, tile)),
    ):
        canvas.paste(image.resize((tile, tile), lanczos), xy)
    return canvas
