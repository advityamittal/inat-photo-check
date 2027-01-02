import pytest
from PIL import Image

import numpy as np

from inatcheck.hashing import dhash, from_hex, hamming, hashes, mirror_hashes, phash, to_8bit, to_hex
from fixtures import EDITS, crop_frac, sixteen_bit, synthetic_photo

SEEDS = range(12)


def test_hash_is_64_bit_and_deterministic():
    img = synthetic_photo(1)
    for fn in (phash, dhash):
        a, b = fn(img), fn(img.copy())
        assert a == b
        assert 0 <= a < 2**64


def test_hex_round_trip():
    h = phash(synthetic_photo(2))
    assert len(to_hex(h)) == 16
    assert from_hex(to_hex(h)) == h


def test_hamming():
    assert hamming(0, 0) == 0
    assert hamming(0b1011, 0b0001) == 2
    assert hamming(2**64 - 1, 0) == 64


@pytest.mark.parametrize("edit", sorted(e for e in EDITS if e != "crop_5pct"))
def test_small_edits_stay_close(edit):
    # Re-encoding, resizing, brightness, contrast and grayscale barely move
    # either hash (a few bits at most).
    for s in SEEDS:
        img = synthetic_photo(s)
        a, b = hashes(img), hashes(EDITS[edit](img))
        assert hamming(a["phash"], b["phash"]) <= 4, (edit, s)
        assert hamming(a["dhash"], b["dhash"]) <= 4, (edit, s)


def test_small_crop_is_where_hashes_get_weak():
    # A 5% crop moves the hashes much more (up to ~12 bits on these
    # synthetic images): most crops are still found at the default
    # thresholds, not all. Guard so a change that makes crops worse shows up.
    found = 0
    for s in SEEDS:
        img = synthetic_photo(s)
        a, b = hashes(img), hashes(EDITS["crop_5pct"](img))
        if hamming(a["phash"], b["phash"]) <= 10 and hamming(a["dhash"], b["dhash"]) <= 12:
            found += 1
    assert found >= 10


def test_different_photos_are_far_apart():
    hs = [hashes(synthetic_photo(s)) for s in range(40)]
    close = 0
    for i in range(len(hs)):
        for j in range(i + 1, len(hs)):
            if hamming(hs[i]["phash"], hs[j]["phash"]) <= 10 and hamming(hs[i]["dhash"], hs[j]["dhash"]) <= 12:
                close += 1
    assert close == 0


def test_exif_rotation_is_undone():
    img = synthetic_photo(3)
    rotated = img.rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: rotate 90 CW to display
    import io
    buf = io.BytesIO()
    rotated.save(buf, "JPEG", quality=95, exif=exif.tobytes())
    buf.seek(0)
    shown = Image.open(buf)
    assert hamming(phash(img), phash(shown)) <= 10


def test_known_limits_large_crop_is_missed_and_mirror_needs_mirror_hashes():
    # Documented limits of hashes alone (an image embedding is the next step):
    # a 40% crop is NOT found, a mirror image only through mirror_hashes. If this test starts failing,
    # the docs about what the hashes miss need updating.
    img = synthetic_photo(4)
    big_crop = crop_frac(img, 0.4)
    mirror = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    assert hamming(phash(img), phash(big_crop)) > 10 or hamming(dhash(img), dhash(big_crop)) > 12
    assert hamming(phash(img), phash(mirror)) > 10
    m = mirror_hashes(mirror)
    assert hamming(phash(img), m["phash"]) <= 2 and hamming(dhash(img), m["dhash"]) <= 2


def test_a_16_bit_copy_hashes_like_the_8_bit_picture():
    # Pillow's own conversion clips 16-bit values to white; the hash must not.
    img = synthetic_photo(3)
    copy = sixteen_bit(img)
    assert copy.mode == "I;16"
    assert hashes(copy) == hashes(img.convert("L"))
    assert hamming(phash(copy), phash(img)) <= 4 and hamming(dhash(copy), dhash(img)) <= 4


def test_to_8bit_scales_each_high_bit_depth_mode():
    gray = np.asarray(synthetic_photo(4).convert("L"))
    as_int = Image.fromarray(gray.astype(np.int32) * 257)             # mode I, 16-bit range
    as_float = Image.fromarray(gray.astype(np.float32) / 255)          # mode F, 0..1
    small_int = Image.fromarray(gray.astype(np.int32))                 # mode I, already 0..255
    big_endian = Image.frombytes("I;16B", (gray.shape[1], gray.shape[0]),
                                 (gray.astype(np.uint16) * 257).astype(">u2").tobytes())  # e.g. a TIFF
    for im in (sixteen_bit(synthetic_photo(4)), big_endian, as_int, as_float, small_int):
        out = to_8bit(im)
        assert out.mode == "L", im.mode
        assert np.abs(np.asarray(out, dtype=int) - gray).max() <= 1, im.mode


def test_to_8bit_leaves_8_bit_images_alone():
    for im in (synthetic_photo(5), synthetic_photo(5).convert("L"), synthetic_photo(5).convert("P")):
        assert to_8bit(im) is im


def test_to_8bit_edge_values():
    # past 16 bits: clipped to white, not wrapped round to dark
    hot = to_8bit(Image.fromarray(np.array([[0, 70_000]], dtype=np.int32)))
    assert list(np.asarray(hot)[0]) == [0, 255]
    # only "F" within 0..1 is stretched; an int image of 0s and 1s stays dark
    assert list(np.asarray(to_8bit(Image.fromarray(np.array([[0, 1]], dtype=np.int32))))[0]) == [0, 1]
