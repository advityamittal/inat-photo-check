"""Perceptual hashes for finding the same photo again after small edits.

Two 64-bit hashes, both computed on a grayscale copy of the image:

- dhash: compares neighbouring pixels of a 9x8 thumbnail (left brighter
  than right -> 1). Cheap and robust to re-encoding and resizing.
- phash: low-frequency 8x8 block of the 2D DCT of a 32x32 thumbnail,
  each coefficient compared with the block's median. Robust to re-encoding,
  resizing, mild colour/brightness changes and small crops.

Neither survives large crops, mirroring or heavy edits; that is what an
image embedding is for (a later step). Distances are Hamming distances
(number of differing bits, 0..64).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

HASH_BITS = 64


def _gray(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    # Respect the EXIF orientation so a rotated upload hashes like the
    # original, then drop colour and shrink.
    img = ImageOps.exif_transpose(img)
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


def to_hex(h: int) -> str:
    return f"{h:016x}"


def from_hex(s: str) -> int:
    return int(s, 16)
