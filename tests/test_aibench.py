"""The detector false-positive benchmark, with a fake classifier (no model, no network)."""

import io
import json
import sys
import types

import numpy as np
import pytest
from PIL import Image

from inatcheck import cli
from inatcheck.aibench import AIBench, centre_crop, format_result, histogram
from inatcheck.aiscore import Detector
from fixtures import sixteen_bit, synthetic_photo


def preds(p):
    return [{"label": "artificial", "score": p}, {"label": "human", "score": 1 - p}]


def by_grey(full, crop):
    """A classifier for flat grey pictures: the score depends on the grey level and on
    whether it sees the whole 64x48 photo or its crop."""
    def classify(img):
        grey = img.getpixel((0, 0))[0]
        return preds((full if img.size == (64, 48) else crop)[grey])
    return classify


def grey(level, size=(64, 48)):
    return Image.new("RGB", size, (level, level, level))


def test_centre_crop_keeps_the_middle():
    img = synthetic_photo(1, (400, 300))
    c = centre_crop(img, 0.5)
    assert c.size == (200, 150)
    assert c.getpixel((0, 0)) == img.getpixel((100, 75))
    assert centre_crop(img, 1.0).size == (400, 300)
    assert centre_crop(Image.new("L", (3, 3)), 0.1).size == (1, 1)  # never empty
    for bad in (0, -0.5, 1.5):
        with pytest.raises(ValueError):
            centre_crop(img, bad)


def test_histogram_bins():
    assert histogram([0.0, 0.05, 0.1, 0.5, 0.89999, 0.9, 1.0]) == [2, 1, 0, 0, 0, 1, 0, 0, 1, 2]
    assert histogram([]) == [0] * 10
    assert histogram([-0.5, 1.5]) == [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]  # out of range: the end bins, not an error


def test_false_positives_whole_crop_and_either():
    full = {10: 0.95, 20: 0.10, 30: 0.89, 40: 0.20}
    crop = {10: 0.50, 20: 0.99, 30: 0.95, 40: 0.30}
    b = AIBench(Detector(classify=by_grey(full, crop)))
    for i, level in enumerate((10, 20, 30, 40)):
        b.add(f"u{i % 2}/{level}.jpg", f"u{i % 2}", grey(level))
    r = b.result()
    fp = r["false_positives"]
    assert (fp["full"]["flagged"], fp["crop"]["flagged"], fp["either"]["flagged"]) == (1, 2, 3)
    assert all(v["of"] == 4 for v in fp.values())
    assert fp["full"]["ci95"] == [0.0456, 0.6994]  # Wilson 1/4
    assert r["photos"] == 4 and r["accounts"] == 2
    assert r["flagged"] == ["u1/20.jpg", "u0/10.jpg", "u0/30.jpg"]  # highest score in either view first
    assert r["scores"][-1] == {"id": "u1/40.jpg", "account": "u1", "full": 0.2, "crop": 0.3}
    assert r["histogram"]["full"][9] == 1 and r["histogram"]["crop"][9] == 2
    assert (r["model"], r["revision"], r["threshold"], r["crop_keep"]) == ("Organika/sdxl-detector", None, 0.9, 0.5)


def test_threshold_is_inclusive_and_uses_the_raw_score():
    b = AIBench(Detector(threshold=0.9, classify=by_grey({1: 0.9, 2: 0.89996}, {1: 0.0, 2: 0.0})))
    b.add("a", "u", grey(1))
    b.add("b", "u", grey(2))
    r = b.result()
    assert r["false_positives"]["full"]["flagged"] == 1 and r["flagged"] == ["a"]
    assert r["scores"][1]["full"] == 0.9  # shown rounded, compared raw


def test_the_crop_is_cut_from_the_upright_photo():
    seen = []

    def classify(img):
        seen.append((img.mode, img.size))
        return preds(0.1)

    img = synthetic_photo(5, (64, 48)).rotate(90, expand=True)  # stored 48x64
    exif = Image.Exif()
    exif[0x0112] = 6  # shown rotated back to 64x48
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif.tobytes())
    buf.seek(0)
    AIBench(Detector(classify=classify)).add("x", "u", Image.open(buf))
    assert seen == [("RGB", (64, 48)), ("RGB", (32, 24))]


def test_a_16_bit_photo_is_cropped_as_the_picture():
    seen = []

    def classify(img):
        seen.append(np.asarray(img))
        return preds(0.1)

    img = synthetic_photo(6, (64, 48))
    AIBench(Detector(classify=classify)).add("x", "u", sixteen_bit(img))
    want = np.asarray(centre_crop(img.convert("L").convert("RGB")))
    assert np.array_equal(seen[1], want)  # not clipped to white


def test_a_bad_crop_fails_before_any_photo():
    with pytest.raises(ValueError):
        AIBench(Detector(classify=lambda i: preds(0.1)), keep=0)


def test_summary_text():
    full = {10: 0.95, 20: 0.10}
    crop = {10: 0.97, 20: 0.93}
    b = AIBench(Detector(classify=by_grey(full, crop), revision="abc123"))
    b.add("u0/10.jpg", "u0", grey(10))
    b.add("u1/20.jpg", "u1", grey(20))
    text = format_result(b.result(), skipped=3)
    assert text.startswith("inatcheck aibench (Organika/sdxl-detector, revision abc123, threshold 0.9)\n")
    assert "photos: 2 (from 2 accounts), unreadable: 3" in text
    assert "taken as real" in text
    assert "  whole photo        1/2 (50.0%, 9.4-90.5%)" in text
    assert "  centre crop 50%    2/2 (100.0%, 34.2-100.0%)" in text
    assert "  0.9-1.0      1 /     2" in text and "  0.1-0.2      1 /     0" in text
    assert "  u0                   u0/10.jpg  0.95 / 0.97" in text
    assert "  u1                   u1/20.jpg  0.10 / 0.93" in text


def test_summary_lists_at_most_show_photos():
    b = AIBench(Detector(classify=lambda i: preds(0.99)))
    for k in range(5):
        b.add(f"u/{k}.jpg", "u", grey(k))
    text = format_result(b.result(), show=2)
    assert text.count("0.99 / 0.99") == 2 and "... 3 more (--json lists all)" in text


def test_nothing_flagged_lists_nothing():
    b = AIBench(Detector(classify=lambda i: preds(0.1)))
    b.add("u/0.jpg", "u", grey(0))
    text = format_result(b.result())
    assert "  whole photo        0/1 (0.0%, 0.0-79.3%)" in text and "rated likely AI" not in text


# --- command line -------------------------------------------------------------

def _tree(tmp_path):
    for i, level in enumerate((10, 20, 30)):
        (tmp_path / f"u{i}").mkdir()
        grey(level).save(tmp_path / f"u{i}" / f"{level}.png")
    (tmp_path / "u0" / "broken.jpg").write_bytes(b"not an image")
    return tmp_path


def _wire(monkeypatch, full, crop):
    monkeypatch.setattr(cli, "make_detector", lambda **kw: Detector(classify=by_grey(full, crop), **kw))


def test_aibench_command(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path)
    _wire(monkeypatch, {10: 0.95, 20: 0.1, 30: 0.2}, {10: 0.2, 20: 0.1, 30: 0.91})
    assert cli.main(["aibench", str(root)]) == 0
    out = capsys.readouterr().out
    assert "photos: 3 (from 3 accounts), unreadable: 1" in out
    assert "whole photo        1/3" in out and "centre crop 50%    1/3" in out and "either view        2/3" in out


def test_aibench_command_json_and_options(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path)
    seen = []

    def make(**kw):
        def classify(img):
            seen.append(img.size)
            return preds(0.5)
        return Detector(classify=classify, **kw)

    monkeypatch.setattr(cli, "make_detector", make)
    args = ["aibench", str(root), "--json", "--threshold", "0.5", "--revision", "r1", "--crop", "0.25"]
    assert cli.main(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert (data["threshold"], data["revision"], data["crop_keep"]) == (0.5, "r1", 0.25)
    assert data["false_positives"]["full"]["flagged"] == 3
    assert data["skipped"] == ["u0/broken.jpg"]
    assert [s["id"] for s in data["scores"]] == ["u0/10.png", "u1/20.png", "u2/30.png"]
    assert set(seen) == {(64, 48), (16, 12)}


def test_aibench_command_errors(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path)
    assert cli.main(["aibench", str(root / "nope")]) == 2
    assert "not a folder" in capsys.readouterr().err
    _wire(monkeypatch, {}, {})
    assert cli.main(["aibench", str(root), "--crop", "0"]) == 2
    assert "--crop" in capsys.readouterr().err
    (root / "empty").mkdir()
    assert cli.main(["aibench", str(root / "empty")]) == 2
    assert "no readable photos" in capsys.readouterr().err
    monkeypatch.setattr(cli, "make_detector", lambda **kw: Detector(classify=lambda i: [{"label": "LABEL_0",
                                                                                         "score": 1.0}], **kw))
    assert cli.main(["aibench", str(root)]) == 2
    assert "LABEL_0" in capsys.readouterr().err


def test_aibench_model_that_wont_load_exits_2_without_reading_photos(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path)
    calls = []

    def pipeline(task, model, revision, device):
        assert device == "cpu"
        calls.append(model)
        raise OSError("Can't load the configuration of 'someone/detectr'")

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=pipeline))
    assert cli.main(["aibench", str(root), "--model", "someone/detectr"]) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("couldn't load model someone/detectr: ")
    assert calls == ["someone/detectr"]


@pytest.mark.parametrize("contents", ["only_unreadable", "empty"])
def test_aibench_model_that_wont_load_exits_2_even_with_nothing_to_score(tmp_path, monkeypatch, capsys, contents):
    root = tmp_path / "photos"
    (root / "u").mkdir(parents=True)
    if contents == "only_unreadable":
        (root / "u" / "broken.jpg").write_bytes(b"not an image")

    def pipeline(task, model, revision, device):
        assert device == "cpu"
        raise OSError("Can't load the configuration of 'someone/detectr'")

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=pipeline))
    assert cli.main(["aibench", str(root), "--model", "someone/detectr"]) == 2
    assert capsys.readouterr().err.startswith("couldn't load model someone/detectr: ")


def test_aibench_errors_while_scoring_are_not_counted_as_unreadable(tmp_path, monkeypatch):
    root = _tree(tmp_path)

    def broken(**kw):
        def classify(img):
            raise OSError("model files went missing")
        return Detector(classify=classify, **kw)

    monkeypatch.setattr(cli, "make_detector", broken)
    with pytest.raises(OSError, match="went missing"):
        cli.main(["aibench", str(root)])
