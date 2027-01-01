"""Same-taxon distractors, on a fake API and a fake photo host (no network, synthetic images)."""

import csv
import io
import json
from urllib.parse import parse_qsl, urlsplit

import pytest

from inatcheck import cli
from inatcheck.client import INatClient
from inatcheck.distractors import TAXA_FIELDS, group_by_taxon, lookup_taxa, read_originals, read_taxa, write_taxa
from inatcheck.photos import MediaFetcher, photo_url, update_attribution
from fixtures import synthetic_photo

BUCKET = "https://inaturalist-open-data.s3.amazonaws.com/photos/{}/square.jpg"
HIDDEN = "https://www.inaturalist.org/assets/copyright-infringement-square.png"


class FakeTime:
    def __init__(self):
        self.t = 1_766_534_400.0

    def clock(self):
        return self.t

    def sleep(self, s):
        self.t += s


def photo(pid, licence="cc-by", url=None):
    return {"id": pid, "license_code": licence, "url": url or BUCKET.format(pid), "flags": []}


def jpeg_bytes(seed):
    buf = io.BytesIO()
    synthetic_photo(seed % 997, (64, 48)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _originals(root, rows):
    """A folder as `photos` leaves it: one photo per (observation id, account id), plus attribution.csv."""
    credits = []
    for obs_id, account in rows:
        dest = root / str(account) / f"{obs_id * 10}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(jpeg_bytes(obs_id))
        credits.append({"file": f"{account}/{obs_id * 10}.jpg", "photo_id": str(obs_id * 10),
                        "account_id": str(account), "observation_url": f"https://www.inaturalist.org/observations/{obs_id}",
                        "photo_url": "p", "license_code": "cc-by", "attribution": ""})
    update_attribution(root, credits)
    return root


class FakeAPI:
    """Looked up by id, an observation's taxon is `taxa[id]` (absent: no taxon). A taxon search
    answers `searches[taxon]`, a list of observations, newest first, paged like the real one."""

    def __init__(self, taxa, searches):
        self.taxa, self.searches, self.calls = taxa, searches, []

    def __call__(self, url, headers, timeout):
        self.calls.append(url)
        q = dict(parse_qsl(urlsplit(url).query))
        if "id" in q:
            rows = []
            for i in map(int, q["id"].split(",")):
                row = {"id": i}
                if i in self.taxa:
                    row["taxon"] = {"id": self.taxa[i][0], "rank": self.taxa[i][1]}
                rows.append(row)
            return 200, {}, json.dumps({"results": rows}).encode()
        obs = self.searches.get(int(q["taxon_id"]), [])
        if "id_below" in q:
            obs = [o for o in obs if o["id"] < int(q["id_below"])]
        return 200, {}, json.dumps({"results": obs[:int(q["per_page"])]}).encode()

    def searched(self):
        return [dict(parse_qsl(urlsplit(u).query)) for u in self.calls if "taxon_id=" in u]


class FakeCDN:
    def __init__(self, missing=()):
        self.missing, self.calls = set(missing), []

    def __call__(self, url, headers, timeout):
        self.calls.append(url)
        pid = int(url.split("/photos/")[1].split("/")[0])
        if pid in self.missing:
            return 404, {}, b"gone"
        return 200, {}, jpeg_bytes(pid)


def _wire(monkeypatch, api, cdn=None, **fetcher_kw):
    ft, cdn = FakeTime(), cdn or FakeCDN()
    monkeypatch.setattr(cli, "make_client", lambda **kw: INatClient(transport=api, clock=ft.clock, sleep=ft.sleep, **kw))
    monkeypatch.setattr(cli, "make_fetcher", lambda **kw: MediaFetcher(transport=cdn, clock=ft.clock, sleep=ft.sleep,
                                                                       **dict(kw, **fetcher_kw)))
    return cdn


def _obs(oid, user, *photos):
    return {"id": oid, "user": {"id": user}, "photos": list(photos) or [photo(oid * 10)]}


def _got(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.jpg"))


def _run(tmp_path, *extra):
    return cli.main(["distractors", str(tmp_path / "o"), str(tmp_path / "d"), "--cache", str(tmp_path / "c"), *extra])


# --- reading the originals and their taxa --------------------------------------

def test_read_originals_skips_gone_files_and_odd_links(tmp_path):
    root = _originals(tmp_path / "o", [(11, 1), (12, 2), (13, 2)])
    (root / "2" / "120.jpg").unlink()  # listed, but gone
    text = (root / "attribution.csv").read_text().replace("observations/13", "observations/")
    (root / "attribution.csv").write_bytes(b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode())  # Excel's way
    assert read_originals(root) == [{"file": "1/110.jpg", "observation_id": 11, "account_id": "1"}]


def test_lookup_taxa_asks_200_ids_at_a_time_and_skips_observations_without_one(tmp_path):
    api = FakeAPI({i: (7, "species") for i in range(1, 451) if i != 5}, {})
    client = INatClient(cache_dir=tmp_path, transport=api, clock=FakeTime().clock, sleep=lambda s: None)
    taxa = lookup_taxa(client, list(range(450, 0, -1)) + [3])
    assert len(api.calls) == 3 and all("per_page=200" in u for u in api.calls)
    assert len(taxa) == 449 and 5 not in taxa and taxa[1] == (7, "species")
    assert lookup_taxa(client, []) == {}


def test_group_by_taxon():
    originals = [{"observation_id": 1, "account_id": "a"}, {"observation_id": 2, "account_id": "b"},
                 {"observation_id": 3, "account_id": "a"}, {"observation_id": 4, "account_id": "c"}]
    groups = group_by_taxon(originals, {1: (90, "species"), 2: (90, "species"), 3: (20, "genus")})
    assert list(groups) == [20, 90]
    assert groups[90] == {"rank": "species", "observations": {1, 2}, "accounts": {"a", "b"}}


# --- the command --------------------------------------------------------------

def test_takes_other_accounts_photos_of_the_same_taxon(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1), (12, 2), (13, 3)])
    api = FakeAPI({11: (500, "species"), 12: (500, "species"), 13: (600, "genus")}, {
        500: [_obs(99, 8), _obs(98, 1), _obs(12, 2), _obs(97, 8), _obs(96, 9), _obs(95, 10)],
        600: [_obs(89, 3), _obs(88, 1)],
    })
    cdn = _wire(monkeypatch, api)
    assert _run(tmp_path, "--per-taxon", "2", "--created-d1", "2026-09-01", "--created-d2", "2026-10-31") == 0
    out = capsys.readouterr().out
    # taxon 500: 99 (account 8), not 98 (an original's account), not 12 (an original), not 97 (8 again), 96
    # taxon 600: not 89 (account 3 has its original), 88 (account 1 is fine here: its original is another taxon)
    assert _got(tmp_path / "d") == ["1/880.jpg", "8/990.jpg", "9/960.jpg"]
    assert [(q["taxon_id"], q["created_d1"], q["created_d2"], q["photos"]) for q in api.searched()] == [
        ("500", "2026-09-01", "2026-10-31", "true"), ("600", "2026-09-01", "2026-10-31", "true")]
    assert "originals: 3 photos from 3 observations in" in out
    assert "taxa: 2 (species 1, other ranks 1), observations without a taxon: 0" in out
    assert "distractors: 3 photos into" in out and "taxa searched: 2 of 2" in out
    assert "per taxon (--per-taxon 2): min 1, max 2, taxa with none 0" in out
    assert ("observations passed over: account already used for this taxon 1, an original's account 2, "
            "an original's observation 1") in out
    assert len(cdn.calls) == 3
    rows = (tmp_path / "d" / "attribution.csv").read_text().splitlines()
    assert len(rows) == 4 and "observations/99" in rows[2]


def test_one_photo_per_observation_the_first_it_can_have(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1)])
    api = FakeAPI({11: (500, "species")}, {500: [
        _obs(99, 8, photo(991, licence=None), photo(992, url=HIDDEN), photo(993), photo(994)),
        _obs(98, 9, photo(981), photo(982)),
    ]})
    cdn = _wire(monkeypatch, api, FakeCDN(missing={981}))
    assert _run(tmp_path) == 0
    out = capsys.readouterr().out
    assert _got(tmp_path / "d") == ["8/993.jpg", "9/982.jpg"]  # a gone photo doesn't use up its observation
    assert "not downloaded: hidden 1, not cc-licensed 1, not found 1" in out
    assert len(cdn.calls) == 3


def test_a_taxon_stops_at_its_share_without_another_page(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1)])
    api = FakeAPI({11: (500, "species")}, {500: [_obs(90 - k, 20 + k) for k in range(10)]})
    _wire(monkeypatch, api)
    assert _run(tmp_path, "--per-page", "2", "--pages", "5", "--per-taxon", "3") == 0
    assert len(_got(tmp_path / "d")) == 3
    assert len(api.searched()) == 2  # page 1 gave 2, page 2 the third: no page 3


def test_pages_limit_a_taxon_with_few_other_accounts(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1)])
    api = FakeAPI({11: (500, "species")}, {500: [_obs(90 - k, 1) for k in range(6)] + [_obs(50, 7)]})
    _wire(monkeypatch, api)
    assert _run(tmp_path, "--per-page", "2", "--pages", "2") == 0
    out = capsys.readouterr().out
    assert _got(tmp_path / "d") == [] and len(api.searched()) == 2
    assert "per taxon (--per-taxon 4): min 0, max 0, taxa with none 1" in out
    assert "an original's account 4" in out
    assert (tmp_path / "d").is_dir()  # there, empty, so `bench --distractors` still runs


def test_per_account_counts_across_taxa(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1), (12, 2)])
    api = FakeAPI({11: (500, "species"), 12: (600, "species")},
                  {500: [_obs(99, 8), _obs(98, 9)], 600: [_obs(89, 8), _obs(88, 9), _obs(87, 10)]})
    _wire(monkeypatch, api)
    assert _run(tmp_path, "--per-account", "1") == 0
    out = capsys.readouterr().out
    assert _got(tmp_path / "d") == ["10/870.jpg", "8/990.jpg", "9/980.jpg"]
    assert "per-account cap 2" in out


def test_max_photos_stops_before_searching_the_next_taxon(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1), (12, 2), (13, 3)])
    api = FakeAPI({11: (500, "species"), 12: (600, "species"), 13: (700, "species")},
                  {t: [_obs(t + k, 30 + k) for k in range(3, 0, -1)] for t in (500, 600, 700)})
    _wire(monkeypatch, api)
    assert _run(tmp_path, "--per-taxon", "2", "--max-photos", "3") == 0
    out = capsys.readouterr().out
    assert len(_got(tmp_path / "d")) == 3 and [q["taxon_id"] for q in api.searched()] == ["500", "600"]
    assert "taxa searched: 2 of 3" in out and "min 1, max 2" in out and "stopped at --max-photos 3" in out


def test_observations_without_a_taxon_get_none(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1), (12, 2)])
    api = FakeAPI({11: (500, "species")}, {500: [_obs(99, 8)]})
    _wire(monkeypatch, api)
    assert _run(tmp_path) == 0
    out = capsys.readouterr().out
    assert "taxa: 1 (species 1, other ranks 0), observations without a taxon: 1" in out
    assert [q["taxon_id"] for q in api.searched()] == ["500"]


def test_a_rerun_downloads_nothing_and_takes_the_same_photos(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1), (12, 2)])
    api = FakeAPI({11: (500, "species"), 12: (600, "species")},
                  {500: [_obs(99, 8), _obs(98, 9)], 600: [_obs(89, 8), _obs(88, 9)]})
    cdn = _wire(monkeypatch, api)
    assert _run(tmp_path, "--per-account", "1", "--max-photos", "3") == 0
    first, n_api, n_cdn = _got(tmp_path / "d"), len(api.calls), len(cdn.calls)
    capsys.readouterr()
    assert _run(tmp_path, "--per-account", "1", "--max-photos", "3") == 0
    out = capsys.readouterr().out
    assert _got(tmp_path / "d") == first and len(api.calls) == n_api and len(cdn.calls) == n_cdn
    assert "downloaded: 0" in out and "already downloaded 2" in out


def test_stops_after_too_many_missing_in_a_row(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1)])
    api = FakeAPI({11: (500, "species")}, {500: [
        _obs(99, 8, photo(991), photo(992)),  # 991 gone, 992 fine (resets the count)
        _obs(98, 9, photo(981), photo(982)),  # both gone: 2 in a row -> stop
        _obs(97, 10, photo(971)),  # never asked for
    ]})
    cdn = _wire(monkeypatch, api, FakeCDN(missing={991, 981, 982}))
    monkeypatch.setattr(cli, "MAX_UNAVAILABLE_IN_A_ROW", 2)
    assert _run(tmp_path) == 3
    out = capsys.readouterr().out
    assert len(cdn.calls) == 4 and _got(tmp_path / "d") == ["8/992.jpg"]
    assert "downloaded: 1" in out and "not found 3" in out
    assert "stopped early: 2 photos in a row couldn't be downloaded (last: not found, HTTP 404" in out
    assert "credits: 1 photos listed" in out


def test_a_failure_part_way_keeps_the_credits_and_exits_3(tmp_path, monkeypatch, capsys):
    import urllib.error
    _originals(tmp_path / "o", [(11, 1), (12, 2)])
    api = FakeAPI({11: (500, "species"), 12: (600, "species")}, {500: [_obs(99, 8)], 600: [_obs(89, 9)]})

    def flaky(url, headers, timeout):
        if "taxon_id=600" in url:
            raise urllib.error.URLError("timed out")
        return api(url, headers, timeout)

    _wire(monkeypatch, flaky)
    assert _run(tmp_path) == 3
    out = capsys.readouterr().out
    assert "stopped early: URLError" in out and "credits: 1 photos listed" in out
    assert _got(tmp_path / "d") == ["8/990.jpg"]


def test_the_photo_data_cap_stops_it(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1)])
    _wire(monkeypatch, FakeAPI({11: (500, "species")}, {500: [_obs(99, 8), _obs(98, 9)]}), hourly_bytes=1)
    assert _run(tmp_path) == 3
    out = capsys.readouterr().out
    assert "downloaded: 1" in out and "stopped early:" in out and "this hour" in out


def test_errors_exit_2_before_any_request(tmp_path, monkeypatch, capsys):
    api = FakeAPI({}, {})
    _wire(monkeypatch, api)
    (tmp_path / "o").mkdir()
    assert _run(tmp_path) == 2
    err = capsys.readouterr().err
    assert err.startswith("needs ") and "attribution.csv" in err
    _originals(tmp_path / "o", [(11, 1)])
    assert cli.main(["distractors", str(tmp_path / "o"), str(tmp_path / "o" / "d"), "--cache", str(tmp_path / "c")]) == 2
    assert "outside PHOTO_DIR" in capsys.readouterr().err
    assert cli.main(["distractors", str(tmp_path / "o"), str(tmp_path / "o"), "--cache", str(tmp_path / "c")]) == 2
    for flag in ("--per-taxon", "--per-account"):
        assert _run(tmp_path, flag, "0") == 2
        assert f"{flag} must be 1 or more" in capsys.readouterr().err
    assert api.calls == [] and not (tmp_path / "d").exists()


def test_an_unreadable_credits_file_exits_2(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, FakeAPI({}, {}))
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "attribution.csv").write_bytes(b"file,observation_url\n\xff\xfe\n")
    assert _run(tmp_path) == 2
    assert "couldn't read" in capsys.readouterr().err and not (tmp_path / "d").exists()


@pytest.mark.parametrize("rank", ["species", "subspecies"])
def test_only_species_rank_counts_as_species(tmp_path, monkeypatch, capsys, rank):
    _originals(tmp_path / "o", [(11, 1)])
    _wire(monkeypatch, FakeAPI({11: (500, rank)}, {}))
    assert _run(tmp_path) == 0
    want = "species 1, other ranks 0" if rank == "species" else "species 0, other ranks 1"
    assert want in capsys.readouterr().out


def test_photo_url_used_is_the_requested_size(tmp_path, monkeypatch):
    _originals(tmp_path / "o", [(11, 1)])
    cdn = _wire(monkeypatch, FakeAPI({11: (500, "species")}, {500: [_obs(99, 8)]}))
    assert _run(tmp_path, "--size", "small") == 0
    assert cdn.calls == [photo_url(photo(990), "small")] and _got(tmp_path / "d") == ["8/990.jpg"]


def test_a_cap_reached_at_the_end_of_a_taxon_asks_for_no_further_taxon(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1), (12, 2), (13, 3)])
    api = FakeAPI({11: (500, "species"), 12: (600, "species"), 13: (700, "species")},
                  {t: [_obs(t + k, 30 + k) for k in range(3, 0, -1)] for t in (500, 600, 700)})
    _wire(monkeypatch, api)
    assert _run(tmp_path, "--per-taxon", "2", "--max-photos", "4") == 0
    out = capsys.readouterr().out
    assert [q["taxon_id"] for q in api.searched()] == ["500", "600"]  # 700 is never asked for
    assert "taxa searched: 2 of 3" in out and "min 2, max 2, taxa with none 0" in out
    assert "stopped at --max-photos 4" in out


# --- taxa.csv, for bench --taxa ------------------------------------------------

def _taxa_rows(path):
    with open(path, newline="") as f:
        return [(r["folder"], r["file"], r["observation_id"], r["taxon_id"], r["rank"]) for r in csv.DictReader(f)]


def test_writes_the_taxon_of_every_original_and_distractor(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1), (12, 2), (13, 3), (14, 4)])  # 14 has no taxon
    api = FakeAPI({11: (500, "species"), 12: (500, "species"), 13: (600, "genus")}, {
        500: [_obs(99, 8), _obs(96, 9)], 600: [_obs(88, 1)]})
    _wire(monkeypatch, api)
    assert _run(tmp_path, "--per-taxon", "2") == 0
    out = capsys.readouterr().out
    # a distractor gets the taxon it was picked for (a genus here: 88 could be any species in it)
    assert _taxa_rows(tmp_path / "d" / "taxa.csv") == [
        ("distractors", "1/880.jpg", "88", "600", "genus"),
        ("distractors", "8/990.jpg", "99", "500", "species"),
        ("distractors", "9/960.jpg", "96", "500", "species"),
        ("originals", "1/110.jpg", "11", "500", "species"),
        ("originals", "2/120.jpg", "12", "500", "species"),
        ("originals", "3/130.jpg", "13", "600", "genus"),
    ]
    assert f"taxa: 6 photos listed in {tmp_path / 'd' / 'taxa.csv'} (for bench --taxa)" in out
    assert read_taxa(tmp_path / "d" / "taxa.csv")[("originals", "3/130.jpg")] == 600


def test_taxa_file_is_written_even_when_no_distractor_was_found(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1)])
    _wire(monkeypatch, FakeAPI({11: (500, "species")}, {}))
    assert _run(tmp_path) == 0
    assert _taxa_rows(tmp_path / "d" / "taxa.csv") == [("originals", "1/110.jpg", "11", "500", "species")]


def test_taxa_file_keeps_rows_whose_file_is_still_there(tmp_path):
    o, d = tmp_path / "o", tmp_path / "d"
    for folder, f in ((o, "1/1.jpg"), (d, "8/8.jpg"), (d, "9/9.jpg")):
        (folder / f).parent.mkdir(parents=True, exist_ok=True)
        (folder / f).write_bytes(b"x")
    roots = {"originals": o, "distractors": d}
    row = lambda folder, f, t: {"folder": folder, "file": f, "observation_id": 1, "taxon_id": t, "rank": "species"}
    write_taxa(d, [row("originals", "1/1.jpg", 5), row("distractors", "8/8.jpg", 5), row("distractors", "9/9.jpg", 5)],
               roots)
    (d / "9" / "9.jpg").unlink()
    # a rerun stopped before reaching 8/8.jpg; 1/1.jpg's taxon changed; 9/9.jpg is gone
    assert write_taxa(d, [row("originals", "1/1.jpg", 6)], roots) == 2
    assert read_taxa(d / "taxa.csv") == {("distractors", "8/8.jpg"): 5, ("originals", "1/1.jpg"): 6}
    # opened and saved in Excel: BOM + CRLF; the old rows still have to count on the next run
    excel = (d / "taxa.csv").read_text().replace("\n", "\r\n").encode("utf-8-sig")
    (d / "taxa.csv").write_bytes(excel)
    assert write_taxa(d, [], roots) == 2
    assert read_taxa(d / "taxa.csv") == {("distractors", "8/8.jpg"): 5, ("originals", "1/1.jpg"): 6}


def test_read_taxa_skips_rows_without_a_taxon_and_needs_its_columns(tmp_path):
    path = tmp_path / "taxa.csv"
    path.write_bytes(b"\xef\xbb\xbf" + ("folder,file,observation_id,taxon_id,rank\r\n"
                                         "originals,a/1.jpg,1,7,species\r\noriginals,a/2.jpg,2,,\r\n"
                                         "elsewhere,a/3.jpg,3,7,species\r\n").encode())
    assert read_taxa(path) == {("originals", "a/1.jpg"): 7}
    path.write_text("file,taxon\na/1.jpg,7\n")
    with pytest.raises(ValueError, match="folder, taxon_id"):
        read_taxa(path)
    assert TAXA_FIELDS[:2] == ("folder", "file")


def test_a_taxa_file_that_cant_be_written_is_said_and_the_run_still_counts(tmp_path, monkeypatch, capsys):
    _originals(tmp_path / "o", [(11, 1)])
    (tmp_path / "d" / "taxa.csv").mkdir(parents=True)  # in the way: a folder of that name
    _wire(monkeypatch, FakeAPI({11: (500, "species")}, {500: [_obs(99, 8)]}))
    assert _run(tmp_path) == 0
    out = capsys.readouterr().out
    assert "taxa: couldn't update" in out and "left it as it was (IsADirectoryError" in out
    assert _got(tmp_path / "d") == ["8/990.jpg"]
