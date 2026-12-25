from inatcheck.hashing import hashes
from inatcheck.index import NearDupIndex
from fixtures import EDITS, synthetic_photo


def _add(index, pid, account, img):
    h = hashes(img)
    index.add(pid, account, h["phash"], h["dhash"])


def test_empty_index():
    idx = NearDupIndex()
    assert idx.query(0, 0) == []
    assert idx.pairs() == []
    assert idx.groups() == []


def test_query_finds_edited_copy_first():
    idx = NearDupIndex()
    orig = synthetic_photo(10)
    for s in range(11, 30):
        _add(idx, f"other{s}", "a", synthetic_photo(s))
    _add(idx, "copy", "b", EDITS["jpeg_q60"](orig))
    h = hashes(orig)
    hits = idx.query(h["phash"], h["dhash"])
    assert [r.photo_id for r, _, _ in hits] == ["copy"]


def test_groups_mark_cross_account_and_same_account():
    idx = NearDupIndex()
    a, b, c = synthetic_photo(20), synthetic_photo(21), synthetic_photo(22)
    _add(idx, "a1", "alice", a)
    _add(idx, "a2", "mallory", EDITS["crop_5pct"](a))
    _add(idx, "a3", "trudy", EDITS["half_size"](a))
    _add(idx, "b1", "bob", b)
    _add(idx, "b2", "bob", EDITS["jpeg_q30"](b))
    _add(idx, "c1", "carol", c)
    groups = idx.groups()
    assert [sorted(g.photo_ids) for g in groups] == [["a1", "a2", "a3"], ["b1", "b2"]]
    assert groups[0].cross_account is True
    assert groups[1].cross_account is False
    assert groups[0].max_phash <= idx.max_phash


def test_thresholds_are_respected():
    a = synthetic_photo(30)
    crop = EDITS["crop_5pct"](a)
    ha, hc = hashes(a), hashes(crop)
    from inatcheck.hashing import hamming
    dp, dd = hamming(ha["phash"], hc["phash"]), hamming(ha["dhash"], hc["dhash"])
    assert dp > 0 and dd > 0
    for max_p, max_d, expect in [(dp, dd, True), (dp - 1, dd, False), (dp, dd - 1, False)]:
        idx = NearDupIndex(max_phash=max_p, max_dhash=max_d)
        _add(idx, "x", "u1", a)
        _add(idx, "y", "u2", crop)
        assert bool(idx.groups()) is expect, (max_p, max_d)
