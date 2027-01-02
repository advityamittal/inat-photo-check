"""The AI-image detector wrapper, with a fake classifier (no model, no network)."""

import builtins
import io
import json
import sys
import types

import numpy as np
import pytest
from PIL import Image

from inatcheck import cli
from inatcheck.aiscore import (DEFAULT_THRESHOLD, Detector, MissingExtras, ModelLoadError,
                               UnknownLabels, ai_probability, ai_score_reason)
from fixtures import sixteen_bit, synthetic_photo


def preds(**scores):
    return [{"label": k, "score": v} for k, v in scores.items()]


def test_probability_from_both_labels():
    assert ai_probability(preds(artificial=0.8, human=0.2)) == pytest.approx(0.8)
    assert ai_probability(preds(hum=0.7, ai=0.3)) == pytest.approx(0.3)
    # scores that don't add up to 1 (e.g. top_k cut) are renormalised
    assert ai_probability(preds(fake=0.3, real=0.1)) == pytest.approx(0.75)


def test_labels_are_matched_loosely():
    # 0.7 / (0.7 + 0.1). If " Artificial " weren't matched, "HUMAN" alone would give 0.9.
    p = [{"label": " Artificial ", "score": 0.7}, {"label": "HUMAN", "score": 0.1}]
    assert ai_probability(p) == pytest.approx(0.875)


def test_probability_from_one_label():
    assert ai_probability(preds(artificial=0.85)) == pytest.approx(0.85)
    assert ai_probability(preds(human=0.85)) == pytest.approx(0.15)


def test_other_labels_are_ignored():
    assert ai_probability(preds(artificial=0.6, human=0.2, cat=0.2)) == pytest.approx(0.75)


def test_unknown_labels_are_an_error_not_a_guess():
    with pytest.raises(UnknownLabels, match="LABEL_0"):
        ai_probability(preds(LABEL_0=0.6, LABEL_1=0.4))
    with pytest.raises(UnknownLabels):
        ai_probability([])


def test_reason_fires_at_the_threshold_and_not_below():
    assert ai_score_reason(DEFAULT_THRESHOLD).code == "ai_score"
    assert ai_score_reason(DEFAULT_THRESHOLD - 0.001) is None
    r = ai_score_reason(0.99)
    assert "detector" in r.text and "real photos" in r.text and "%" not in r.text
    assert Detector(threshold=0.5, classify=lambda i: []).reason(0.5) is not None


def test_detector_sees_an_upright_rgb_image():
    seen = []

    def classify(img):
        seen.append((img.mode, img.size))
        return preds(artificial=0.25, human=0.75)

    img = synthetic_photo(5, (64, 48)).rotate(90, expand=True)  # stored 48x64
    exif = Image.Exif()
    exif[0x0112] = 6  # shown rotated back to 64x48
    buf = io.BytesIO()
    img.convert("RGBA").convert("RGB").save(buf, "JPEG", exif=exif.tobytes())
    buf.seek(0)
    d = Detector(classify=classify)
    assert d.score(Image.open(buf)) == pytest.approx(0.25)
    assert d.score(Image.new("LA", (10, 10))) == pytest.approx(0.25)
    assert seen == [("RGB", (64, 48)), ("RGB", (10, 10))]


def test_detector_sees_a_16_bit_photo_as_the_picture():
    seen = []

    def classify(img):
        seen.append(img)
        return preds(artificial=0.5, human=0.5)

    img = synthetic_photo(6, (64, 48))
    Detector(classify=classify).score(sixteen_bit(img))
    (shown,) = seen
    assert shown.mode == "RGB"
    assert np.array_equal(np.asarray(shown), np.asarray(img.convert("L").convert("RGB")))  # not clipped to white


def test_missing_transformers_gives_a_plain_message(monkeypatch):
    real_import = builtins.__import__

    def no_transformers(name, *a, **kw):
        if name == "transformers":
            raise ImportError("no transformers")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_transformers)
    with pytest.raises(MissingExtras, match="requirements-ai.txt"):
        Detector().score(synthetic_photo(1, (32, 32)))


def test_pipeline_is_built_once_with_model_and_revision(monkeypatch):
    built = []

    def pipeline(task, model, revision, device):
        assert device == "cpu"
        built.append((task, model, revision))
        return lambda img: preds(artificial=0.4, human=0.6)

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=pipeline))
    d = Detector(model="someone/detector", revision="abc123")
    assert d.score(synthetic_photo(1, (32, 32))) == pytest.approx(0.4)
    d.score(synthetic_photo(2, (32, 32)))
    assert built == [("image-classification", "someone/detector", "abc123")]


def _failing_transformers(monkeypatch, error):
    calls = []

    def pipeline(task, model, revision, device):
        assert device == "cpu"
        calls.append(model)
        raise error

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=pipeline))
    return calls


def test_a_model_that_wont_load_is_a_load_error(monkeypatch):
    _failing_transformers(monkeypatch, OSError("Can't load the configuration of 'someone/detectr'"))
    with pytest.raises(ModelLoadError, match=r"couldn't load model someone/detectr \(revision r9\): Can't load"):
        Detector(model="someone/detectr", revision="r9").load()


# --- command line ---------------------------------------------------------

def _tree(tmp_path):
    (tmp_path / "alice").mkdir()
    (tmp_path / "mallory").mkdir()
    synthetic_photo(1).save(tmp_path / "alice" / "a.jpg")
    synthetic_photo(2).save(tmp_path / "mallory" / "m.png")
    synthetic_photo(3).save(tmp_path / "mallory" / "n.jpg")
    (tmp_path / "alice" / "broken.jpg").write_bytes(b"not an image")
    return tmp_path


def _fake_detector(scores):
    """A Detector whose classifier answers from the image's top-left pixel."""
    def make(**kw):
        def classify(img):
            p = scores[img.getpixel((0, 0))]
            return preds(artificial=p, human=1 - p)
        return Detector(classify=classify, **kw)
    return make


def _scores_for(root):
    files = {"alice/a.jpg": 0.95, "mallory/m.png": 0.2, "mallory/n.jpg": 0.91}
    out = {}
    for rel, p in files.items():
        with Image.open(root / rel) as img:
            out[img.convert("RGB").getpixel((0, 0))] = p
    return out


def test_aiscore_lists_photos_above_the_threshold(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path)
    monkeypatch.setattr(cli, "make_detector", _fake_detector(_scores_for(root)))
    assert cli.main(["aiscore", str(root)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("3 photos, 2 rated likely AI-generated by Organika/sdxl-detector")
    lines = out.splitlines()
    assert "alice/a.jpg" in lines[1] and "mallory/n.jpg" in lines[2]  # most likely first
    assert "mallory/m.png" not in out
    assert "treat it as a hint" in out
    assert "skipped 1 unreadable file(s)" in out


def test_aiscore_json_has_every_photo_and_the_settings(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path)
    monkeypatch.setattr(cli, "make_detector", _fake_detector(_scores_for(root)))
    assert cli.main(["aiscore", str(root), "--json", "--threshold", "0.5", "--revision", "r1"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [p["id"] for p in data["photos"]] == ["alice/a.jpg", "mallory/n.jpg", "mallory/m.png"]
    assert [p["ai_probability"] for p in data["photos"]] == [0.95, 0.91, 0.2]
    assert data["skipped"] == ["alice/broken.jpg"]
    assert (data["model"], data["revision"], data["threshold"]) == ("Organika/sdxl-detector", "r1", 0.5)


def test_aiscore_threshold_option(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path)
    monkeypatch.setattr(cli, "make_detector", _fake_detector(_scores_for(root)))
    assert cli.main(["aiscore", str(root), "--threshold", "0.93"]) == 0
    assert capsys.readouterr().out.startswith("3 photos, 1 rated likely AI-generated")


def test_aiscore_without_extras_or_with_odd_labels_exits_2(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path)

    def missing(**kw):
        def classify(img):
            raise MissingExtras("the AI-image score needs extra packages: pip install -r requirements-ai.txt")
        return Detector(classify=classify, **kw)

    monkeypatch.setattr(cli, "make_detector", missing)
    assert cli.main(["aiscore", str(root)]) == 2
    assert "requirements-ai.txt" in capsys.readouterr().err
    monkeypatch.setattr(cli, "make_detector", lambda **kw: Detector(classify=lambda i: preds(LABEL_0=1.0), **kw))
    assert cli.main(["aiscore", str(root)]) == 2
    assert "LABEL_0" in capsys.readouterr().err


def test_aiscore_missing_folder(tmp_path):
    assert cli.main(["aiscore", str(tmp_path / "nope")]) == 2


def test_aiscore_model_that_wont_load_exits_2_without_reading_photos(tmp_path, monkeypatch, capsys):
    # A mistyped --model, no network or a bad --revision: transformers raises
    # OSError, which must not turn into "unreadable files" and an empty result.
    root = _tree(tmp_path)
    calls = _failing_transformers(monkeypatch, OSError("Can't load the configuration of 'someone/detectr'"))
    assert cli.main(["aiscore", str(root), "--model", "someone/detectr", "--json"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("couldn't load model someone/detectr: ")
    assert calls == ["someone/detectr"]  # tried once, not once per photo


@pytest.mark.parametrize("contents", ["only_unreadable", "empty"])
def test_aiscore_model_that_wont_load_exits_2_even_with_nothing_to_score(tmp_path, monkeypatch, capsys, contents):
    # The model is loaded before the folder is read, so a bad --model is reported
    # even when no photo would ever reach the detector.
    root = tmp_path / "photos"
    (root / "alice").mkdir(parents=True)
    if contents == "only_unreadable":
        (root / "alice" / "broken.jpg").write_bytes(b"not an image")
    _failing_transformers(monkeypatch, OSError("Can't load the configuration of 'someone/detectr'"))
    assert cli.main(["aiscore", str(root), "--model", "someone/detectr"]) == 2
    assert capsys.readouterr().err.startswith("couldn't load model someone/detectr: ")


def test_aiscore_errors_while_scoring_are_not_counted_as_unreadable(tmp_path, monkeypatch):
    root = _tree(tmp_path)

    def broken(**kw):
        def classify(img):
            raise OSError("model files went missing")
        return Detector(classify=classify, **kw)

    monkeypatch.setattr(cli, "make_detector", broken)
    with pytest.raises(OSError, match="went missing"):
        cli.main(["aiscore", str(root)])


def test_aiscore_compares_the_raw_score_with_the_threshold(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path)
    scores = {k: 0.2 for k in _scores_for(root)}
    scores[next(iter(_scores_for(root)))] = 0.89996  # alice/a.jpg; rounds to 0.9
    monkeypatch.setattr(cli, "make_detector", _fake_detector(scores))
    assert cli.main(["aiscore", str(root)]) == 0
    assert capsys.readouterr().out.startswith("3 photos, 0 rated likely AI-generated")
    assert cli.main(["aiscore", str(root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["photos"][0]["ai_probability"] == 0.9
