import json

from PIL import Image

from inatcheck.cli import main
from fixtures import EDITS, sixteen_bit, synthetic_photo


def _tree(tmp_path):
    a = synthetic_photo(40)
    (tmp_path / "alice").mkdir()
    (tmp_path / "mallory").mkdir()
    a.save(tmp_path / "alice" / "p1.jpg", quality=92)
    EDITS["crop_5pct"](a).save(tmp_path / "mallory" / "q1.jpg", quality=70)
    synthetic_photo(41).save(tmp_path / "alice" / "p2.png")
    (tmp_path / "alice" / "notes.jpg").write_bytes(b"not an image")
    return tmp_path


def test_dups_text(tmp_path, capsys):
    root = _tree(tmp_path)
    assert main(["dups", str(root)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("3 photos, 1 near-duplicate groups, 1 across accounts")
    assert "ACROSS ACCOUNTS" in out
    assert "alice/p1.jpg" in out and "mallory/q1.jpg" in out
    assert "skipped 1 unreadable file(s)" in out


def test_dups_json(tmp_path, capsys):
    root = _tree(tmp_path)
    assert main(["dups", str(root), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["photos"] == 3
    assert data["skipped"] == ["alice/notes.jpg"]
    (g,) = data["groups"]
    assert g["cross_account"] is True
    assert {p["account"] for p in g["photos"]} == {"alice", "mallory"}
    assert all(len(p["phash"]) == 16 for p in g["photos"])


def test_missing_folder(tmp_path, capsys):
    assert main(["dups", str(tmp_path / "nope")]) == 2


def test_a_16_bit_copy_joins_its_8_bit_original(tmp_path, capsys):
    (tmp_path / "alice").mkdir()
    (tmp_path / "trudy").mkdir()
    synthetic_photo(42).save(tmp_path / "alice" / "p.jpg", quality=92)
    sixteen_bit(synthetic_photo(42)).save(tmp_path / "trudy" / "t.png")
    synthetic_photo(43).save(tmp_path / "trudy" / "other.png")
    assert main(["dups", str(tmp_path), "--json"]) == 0
    (g,) = json.loads(capsys.readouterr().out)["groups"]
    assert sorted(p["id"] for p in g["photos"]) == ["alice/p.jpg", "trudy/t.png"]


def test_dups_finds_a_flipped_and_resaved_copy(tmp_path, capsys):
    a = synthetic_photo(42)
    for name, img, q in (("alice", a, 92), ("mallory", a.transpose(Image.Transpose.FLIP_LEFT_RIGHT), 60)):
        (tmp_path / name).mkdir()
        img.save(tmp_path / name / "p.jpg", quality=q)
    assert main(["dups", str(tmp_path)]) == 0
    assert "1 near-duplicate groups, 1 across accounts" in capsys.readouterr().out
