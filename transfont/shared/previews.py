"""Image previews and contact sheets for validation and inference."""

from pathlib import Path

from PIL import Image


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


def make_preview_row(
    rgb_image: Image.Image,
    alpha_image: Image.Image,
    rgba_image: Image.Image,
    mask_image: Image.Image,
    tile_size: int = 256,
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


def save_contact_sheet(rows: list[Image.Image], path: Path, max_pixels: int = 25_000_000) -> bool:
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
