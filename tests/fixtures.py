"""Synthetic test images, generated from a seed (no real photos).

These only test that the code behaves; they are not a measurement of how
well it finds copied photos on iNaturalist.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageEnhance


def synthetic_photo(seed: int, size: tuple[int, int] = (640, 480)) -> Image.Image:
    """A smooth, photo-like RGB image: blurred noise blobs plus a few shapes."""
    rng = np.random.default_rng(seed)
    w, h = size
    coarse = rng.random((h // 32 + 2, w // 32 + 2, 3))
    img = Image.fromarray((coarse * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(4):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(min(w, h) * 0.08, min(w, h) * 0.3)
        col = rng.uniform(0, 255, 3)
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < r * r
        arr[mask] = 0.4 * arr[mask] + 0.6 * col
    arr += rng.normal(0, 4, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def sixteen_bit(img: Image.Image) -> Image.Image:
    """The picture's grayscale as a 16-bit PNG, saved and opened again (mode I;16)."""
    gray = np.asarray(img.convert("L"), dtype=np.uint16) * 257  # 255 -> 65535
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, "PNG")
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out


def crop_frac(img: Image.Image, frac: float) -> Image.Image:
    """Trim `frac` of the width and height, split evenly between the sides."""
    w, h = img.size
    dx, dy = int(w * frac / 2), int(h * frac / 2)
    return img.crop((dx, dy, w - dx, h - dy))


EDITS = {
    "jpeg_q60": lambda im: jpeg(im, 60),
    "jpeg_q30": lambda im: jpeg(im, 30),
    "half_size": lambda im: im.resize((im.width // 2, im.height // 2), Image.Resampling.BILINEAR),
    "thumb_200": lambda im: im.resize((200, 150), Image.Resampling.BILINEAR),
    "brighter_15": lambda im: ImageEnhance.Brightness(im).enhance(1.15),
    "contrast_12": lambda im: ImageEnhance.Contrast(im).enhance(1.2),
    "crop_5pct": lambda im: crop_frac(im, 0.05),
    "grayscale": lambda im: im.convert("L").convert("RGB"),
}
