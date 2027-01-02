"""Perceptual hashes for finding the same photo again after small edits.

Two 64-bit hashes, both computed on a grayscale copy of the image:

- dhash: compares neighbouring pixels of a 9x8 thumbnail (left brighter
  than right -> 1). Cheap and robust to re-encoding and resizing.
- phash: low-frequency 8x8 block of the 2D DCT of a 32x32 thumbnail,
  each coefficient compared with the block's median. Robust to re-encoding,
  resizing, mild colour/brightness changes and small crops.

Neither survives large crops or heavy edits, and mirroring only through
`mirror_hashes` (the same hashes of the flipped photo); the rest is what an
image embedding is for (a later step). Distances are Hamming distances
(number of differing bits, 0..64).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


def to_8bit(img: Image.Image) -> Image.Image:
    """`img` with 8 bits per channel; 8-bit images are returned as they are.

    Pillow opens a 16-bit grayscale PNG or TIFF as mode I;16, and its own
    convert("L") / convert("RGB") clip every value above 255, so such a
    photo would come out almost all white. This scales it instead: I;16
    by 1/257 (65535 -> 255). Modes I (32-bit int) and F (float) carry no
    bit depth, so their range decides: F within 0..1 is stretched to
    0..255, anything above 255 is read as 16-bit, the rest is kept.
    """
    if img.mode.startswith("I;16"):
        arr = np.asarray(img, dtype=np.float64) / 257
    elif img.mode in ("I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        top = float(arr.max()) if arr.size else 0.0
        if img.mode == "F" and top <= 1.0:
            arr = arr * 255
        elif top > 255:
            arr = arr / 257
    else:
        return img
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "L")


def _gray(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    # Respect the EXIF orientation so a rotated upload hashes like the
    # original, then drop colour and shrink.
    img = to_8bit(ImageOps.exif_transpose(img))
    img = img.convert("L").resize(size, Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float64)


def _pack(bits: np.ndarray) -> int:
    out = 0
    for b in bits.ravel():
        out = (out << 1) | int(bool(b))
    return out


def dhash(img: Image.Image) -> int:
    px = _gray(img, (9, 8))
    return _pack(px[:, :-1] > px[:, 1:])


def _dct_matrix(n: int) -> np.ndarray:
    # Orthonormal DCT-II matrix, so dct2(x) = C @ x @ C.T
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    c[0, :] *= 1 / np.sqrt(2)
    return c * np.sqrt(2 / n)


_C32 = _dct_matrix(32)


def phash(img: Image.Image) -> int:
    px = _gray(img, (32, 32))
    low = (_C32 @ px @ _C32.T)[:8, :8]
    # The DC term (0,0) is just the mean brightness; it is kept in the
    # block but excluded from the median so it doesn't skew the threshold.
    med = np.median(low.ravel()[1:])
    return _pack(low > med)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def hashes(img: Image.Image) -> dict[str, int]:
    return {"phash": phash(img), "dhash": dhash(img)}


def mirror_hashes(img: Image.Image) -> dict[str, int]:
    """The hashes the photo would have if it were flipped left to right."""
    return hashes(ImageOps.exif_transpose(img).transpose(Image.Transpose.FLIP_LEFT_RIGHT))


def to_hex(h: int) -> str:
    return f"{h:016x}"


def from_hex(s: str) -> int:
    return int(s, 16)
