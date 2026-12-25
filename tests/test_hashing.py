import pytest
from PIL import Image

from inatcheck.hashing import dhash, from_hex, hamming, hashes, phash, to_hex
from fixtures import EDITS, crop_frac, synthetic_photo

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


def test_known_limits_large_crop_and_mirror_are_missed():
    # Documented limits of hashes alone (an image embedding is the next step):
    # a 40% crop or a mirror image is NOT found. If this test starts failing,
    # the docs about what the hashes miss need updating.
    img = synthetic_photo(4)
    big_crop = crop_frac(img, 0.4)
    mirror = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    assert hamming(phash(img), phash(big_crop)) > 10 or hamming(dhash(img), dhash(big_crop)) > 12
    assert hamming(phash(img), phash(mirror)) > 10
