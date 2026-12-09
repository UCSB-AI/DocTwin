"""Full-resolution tiling helpers (an alternative to resizing the page).
"""
import math

from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None


def tile_grid(W, H, tile):
    """Top-left (tx, ty) coords of every tile covering a WxH image, plus the padded canvas size. Tiles are non-overlapping; the canvas is padded to a multiple of `tile` on the right/bottom so the original pixel grid (and thus bbox coordinates) is unchanged."""
    nx, ny = math.ceil(W / tile), math.ceil(H / tile)
    coords = [(tx * tile, ty * tile) for ty in range(ny) for tx in range(nx)]
    return coords, (nx * tile, ny * tile)


def pad_to_multiple(img, tile, fill=(255, 255, 255)):
    """Pad an RGB image (white) so W,H are multiples of `tile`. Returns the padded image and the original (W, H)."""
    W, H = img.size
    _, (PW, PH) = tile_grid(W, H, tile)
    if (PW, PH) != (W, H):
        canvas = Image.new("RGB", (PW, PH), fill)
        canvas.paste(img, (0, 0))
        img = canvas
    return img, (W, H)


def tile_tampered_px(tx, ty, tile, bboxes):
    """Number of tampered pixels (from [x,y,w,h] bboxes) inside the tile at (tx, ty). Used to decide whether a tile is a positive (tampered) sample."""
    total = 0
    for x, y, w, h in bboxes:
        ix0, iy0 = max(tx, x), max(ty, y)
        ix1, iy1 = min(tx + tile, x + w), min(ty + tile, y + h)
        if ix1 > ix0 and iy1 > iy0:
            total += (ix1 - ix0) * (iy1 - iy0)
    return total


def tile_mask(tx, ty, tile, bboxes):
    """Binary PIL mask (mode L, 0/255) of the tampered region *within* the tile at (tx, ty). Bboxes are translated into tile-local coords; PIL clips the parts that fall outside the tile."""
    m = Image.new("L", (tile, tile), 0)
    if bboxes:
        draw = ImageDraw.Draw(m)
        for x, y, w, h in bboxes:
            draw.rectangle([x - tx, y - ty, x - tx + w - 1, y - ty + h - 1], fill=255)
    return m
