"""The near-duplicate benchmark on synthetic photos (no real photos, no network).

These check that the benchmark counts right; the numbers on synthetic images
are not a measurement of how the finder does on iNaturalist photos.
"""

import io
import json

import pytest
from PIL import Image

from inatcheck import cli
from inatcheck.bench import EDITS, Bench, format_result, wilson
from fixtures import sixteen_bit, synthetic_photo


def _bench(n=8, **kw):
    b = Bench(**kw)
    for s in range(n):
        b.add_original(f"u{s % 3}/{s}.jpg", f"u{s % 3}", synthetic_photo(s))
    return b


def test_edits_do_what_their_names_say():
    img = synthetic_photo(1, (400, 300))
    assert EDITS["resize_240"](img).size == (240, 180)
    assert EDITS["crop_10pct"](img).size == (360, 270)  # 10% of each side in all, half on each edge
    assert EDITS["crop_20pct"](img).size == (320, 240)
    framed = EDITS["border_10pct"](img)
    assert framed.size == (440, 330) and framed.getpixel((0, 0)) == (255, 255, 255)
    assert EDITS["mirror"](img).getpixel((0, 0)) == img.getpixel((399, 0))
    g = EDITS["grayscale"](img).getpixel((10, 10))
    assert g[0] == g[1] == g[2]
    assert EDITS["jpeg_q30"](img).size == img.size
    q30, q60 = EDITS["jpeg_q30"](img).quantization[0], EDITS["jpeg_q60"](img).quantization[0]
    assert sum(q30) > sum(q60)  # coarser quantisation = lower quality


def test_edits_are_deterministic():
    img = synthetic_photo(2)
    a, b = _bench(0), _bench(0)
    a.add_original("x", "u", img)
    b.add_original("x", "u", img.copy())
    assert a.edited == b.edited and a.originals == b.originals


def test_light_edits_are_found_and_mirror_and_big_crop_are_not():
    r = _bench(12).result()
    e = r["edits"]
    for name in ("jpeg_q60", "jpeg_q30", "resize_240", "crop_2pct", "grayscale"):
        assert e[name]["found"] == 12, name
    # what the hashes can't do (same limits as tests/test_hashing.py)
    assert e["mirror"]["found"] == 0
    assert e["crop_20pct"]["found"] < 12
    assert all(x["of"] == 12 for x in e.values())
    assert r["originals"] == 12 and r["accounts"] == 3 and r["distractors"] == 0
    assert r["pairs"] == 66 and r["joined"] == []


def test_a_real_duplicate_in_the_folder_is_reported_as_joined():
    b = _bench(4)
    b.add_original("u9/copy.jpg", "u9", EDITS["jpeg_q60"](synthetic_photo(2)))  # u2/2.jpg uploaded again
    r = b.result()
    (j,) = r["joined"]
    assert set(j["photos"]) == {"u2/2.jpg", "u9/copy.jpg"}
    assert j["cross_account"] is True and j["with_distractor"] is False
    # and each of the two edited copies now also lands near the other photo: a wrong match
    assert r["edits"]["jpeg_q60"]["wrong_matches"] == 2


def test_distractors_count_in_false_links_and_wrong_matches_but_not_in_recall():
    b = _bench(3)
    b.add_distractor("d/0.jpg", "d", EDITS["grayscale"](synthetic_photo(0)))  # looks like original 0
    b.add_distractor("d/50.jpg", "d", synthetic_photo(50))
    r = b.result()
    assert r["distractors"] == 2 and r["pairs"] == 10
    (j,) = r["joined"]
    assert j["photos"] == ["u0/0.jpg", "d/0.jpg"] and j["with_distractor"] is True
    assert r["edits"]["jpeg_q60"]["of"] == 3
    assert r["edits"]["jpeg_q60"]["wrong_matches"] == 1  # original 0's copy also lands near d/0.jpg


def test_thresholds_are_used():
    tight = _bench(6, max_phash=0, max_dhash=0).result()
    assert tight["edits"]["crop_5pct"]["found"] < 6
    assert tight["thresholds"] == {"phash": 0, "dhash": 0}


def test_found_needs_both_thresholds():
    # Either hash alone being close isn't enough, as in dups: with one threshold
    # wide open, the other one still decides.
    dhash_only = _bench(6, max_phash=64, max_dhash=0).result()["edits"]
    phash_only = _bench(6, max_phash=0, max_dhash=64).result()["edits"]
    assert dhash_only["crop_5pct"]["found"] < 6
    assert phash_only["crop_5pct"]["found"] < 6


def test_originals_are_edited_upright():
    # A photo stored sideways with an EXIF rotation: the edits (crops) must be made
    # on the picture as shown, or the cropped copy is cut from the wrong sides.
    img = synthetic_photo(5, (640, 480))
    buf = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6
    img.rotate(90, expand=True).save(buf, "JPEG", quality=95, exif=exif.tobytes())
    buf.seek(0)
    b = Bench()
    b.add_original("u/5.jpg", "u", Image.open(buf))
    r = b.result()
    for name in ("jpeg_q60", "crop_2pct", "resize_240", "grayscale"):
        assert r["edits"][name]["found"] == 1, name


def test_a_16_bit_original_is_edited_as_the_picture_not_as_white():
    # Clipped to white, every edit (the mirror too) would "find" the flat original.
    b = Bench()
    for s in range(4):
        b.add_original(f"u/{s}.png", "u", sixteen_bit(synthetic_photo(s)))
    e = b.result()["edits"]
    assert e["mirror"]["found"] == 0
    assert e["jpeg_q60"]["found"] == e["grayscale"]["found"] == 4


def test_wilson_interval():
    assert wilson(0, 0) == (0.0, 1.0)
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
    lo, hi = wilson(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.7225, abs=1e-4)


def test_summary_text():
    b = _bench(4)
    b.add_original("u9/copy.jpg", "u9", synthetic_photo(2))
    text = format_result(b.result(), skipped=1)
    assert text.startswith("inatcheck bench (phash <= 10, dhash <= 12)\n")
    assert "originals: 5 (from 4 accounts), distractors: 0, unreadable: 1" in text
    assert "  jpeg_q60      5/5 (100.0%, 56.5-100.0%), wrong matches 2" in text
    assert "different photos joined: 1 of 10 pairs (100.000 per 1,000); 1 across accounts, 0 same account" in text
    assert "[ACROSS ACCOUNTS] u2/2.jpg ~ u9/copy.jpg (phash 0, dhash 0)" in text
    assert "look at each before calling it a false link" in text


def test_summary_lists_at_most_show_pairs():
    b = Bench()
    for k in range(5):
        b.add_original(f"u{k}/x.jpg", f"u{k}", synthetic_photo(7))  # 5 copies: 10 pairs
    text = format_result(b.result(), show=3)
    assert "different photos joined: 10 of 10 pairs" in text and "... 7 more (--json lists all)" in text


# --- command line -------------------------------------------------------------

def _tree(tmp_path):
    for s in range(4):
        (tmp_path / "o" / f"u{s}").mkdir(parents=True)
        synthetic_photo(s).save(tmp_path / "o" / f"u{s}" / f"{s}.jpg", quality=92)
    (tmp_path / "o" / "u0" / "broken.jpg").write_bytes(b"not an image")
    (tmp_path / "o" / "attribution.csv").write_text("file\n")  # ignored: not an image
    (tmp_path / "d" / "x").mkdir(parents=True)
    synthetic_photo(1).save(tmp_path / "d" / "x" / "1.jpg", quality=80)  # same picture as u1/1.jpg
    synthetic_photo(60).save(tmp_path / "d" / "x" / "60.png")
    (tmp_path / "d" / "x" / "broken.jpg").write_bytes(b"not an image either")
    return tmp_path


def test_bench_command(tmp_path, capsys):
    root = _tree(tmp_path)
    assert cli.main(["bench", str(root / "o"), "--distractors", str(root / "d")]) == 0
    out = capsys.readouterr().out
    assert "originals: 4 (from 4 accounts), distractors: 2, unreadable: 2" in out
    assert "different photos joined: 1 of 15 pairs" in out and "1 involving a distractor" in out
    assert "u1/1.jpg ~ distractor:x/1.jpg" in out


def test_bench_command_json(tmp_path, capsys):
    root = _tree(tmp_path)
    assert cli.main(["bench", str(root / "o"), "--json", "--max-phash", "8"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["thresholds"] == {"phash": 8, "dhash": 12}
    assert data["skipped"] == ["u0/broken.jpg"]
    assert set(data["edits"]) == set(EDITS) and data["edits"]["jpeg_q60"]["of"] == 4
    assert data["joined"] == []


def test_an_unreadable_distractor_is_listed_as_one(tmp_path, capsys):
    root = _tree(tmp_path)
    assert cli.main(["bench", str(root / "o"), "--distractors", str(root / "d"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["skipped"] == ["u0/broken.jpg", "distractor:x/broken.jpg"]
    assert data["distractors"] == 2


def test_bench_command_errors(tmp_path, capsys):
    root = _tree(tmp_path)
    assert cli.main(["bench", str(root / "nope")]) == 2
    assert cli.main(["bench", str(root / "o"), "--distractors", str(root / "nope")]) == 2
    assert "not a folder" in capsys.readouterr().err
    (root / "empty").mkdir()
    assert cli.main(["bench", str(root / "empty")]) == 2
    assert "no readable photos" in capsys.readouterr().err
