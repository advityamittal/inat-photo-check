from PIL import Image

from inatcheck.hashing import hashes, mirror_hashes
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


def _bits(n):
    """A 64-bit hash with the lowest n bits set (distance n from 0)."""
    return (1 << n) - 1


def test_one_close_hash_is_not_enough():
    # Close on phash only, or on dhash only: not a near-duplicate.
    idx = NearDupIndex(max_phash=10, max_dhash=12)
    idx.add("p_only", "u1", 0, _bits(30))
    idx.add("d_only", "u2", _bits(30), 0)
    assert idx.query(0, 0) == []
    idx.add("ref", "u3", 0, 0)
    assert idx.pairs() == []
    assert idx.groups() == []


def test_group_reports_worst_linked_pair():
    # a~b at (3, 5), b~c at (9, 2): the group's worst is (9, 5), and a and c
    # (distance 12 / 7) are only joined through b (single linkage).
    idx = NearDupIndex(max_phash=10, max_dhash=12)
    a_p, a_d = 0, 0
    b_p, b_d = _bits(3), _bits(5)
    c_p, c_d = _bits(12), _bits(7)
    idx.add("a", "u1", a_p, a_d)
    idx.add("b", "u2", b_p, b_d)
    idx.add("c", "u3", c_p, c_d)
    assert [(i, j) for i, j, _, _ in idx.pairs()] == [(0, 1), (1, 2)]
    (g,) = idx.groups()
    assert sorted(g.photo_ids) == ["a", "b", "c"]
    assert (g.max_phash, g.max_dhash) == (9, 5)


def _add_both_ways(index, pid, account, img):
    h, m = hashes(img), mirror_hashes(img)
    index.add(pid, account, h["phash"], h["dhash"], mirror=(m["phash"], m["dhash"]))


def test_a_flipped_copy_is_found_only_with_mirror_hashes():
    img = synthetic_photo(23)
    for flipped_first in (False, True):
        photos = [("orig", "alice", img), ("flip", "mallory", EDITS["jpeg_q60"](img.transpose(Image.Transpose.FLIP_LEFT_RIGHT))),
                  ("other", "bob", synthetic_photo(24))]
        photos[:2] = photos[1::-1] if flipped_first else photos[:2]
        plain, both = NearDupIndex(), NearDupIndex()
        for p in photos:
            _add(plain, *p)
            _add_both_ways(both, *p)
        assert plain.groups() == []
        (g,) = both.groups()
        assert set(g.photo_ids) == {"orig", "flip"} and g.cross_account
        assert g.max_phash <= 4 and g.max_dhash <= 4  # distances of the flipped comparison


def test_both_hashes_must_be_close_the_same_way_round():
    idx = NearDupIndex(max_phash=10, max_dhash=12)
    far = 2**64 - 1
    idx.add("a", "u1", 0, far, mirror=(far, 0))  # phash close as is, dhash close only when flipped
    idx.add("b", "u2", 0, 0)
    assert idx.pairs() == []


def test_the_closer_way_round_gives_the_distance():
    idx = NearDupIndex(max_phash=10, max_dhash=12)
    idx.add("a", "u1", 0b111, 0b111, mirror=(0b1, 0b0))
    idx.add("b", "u2", 0, 0)
    assert idx.pairs() == [(0, 1, 1, 0)]
    idx.records[0] = type(idx.records[0])("a", "u1", 0b1, 0b0, (0b111, 0b111))
    assert idx.pairs() == [(0, 1, 1, 0)]
