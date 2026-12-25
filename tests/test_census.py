"""Census on hand-made API answers shaped like /v1/observations (not real data)."""

import http.client
import json

import pytest

from inatcheck import cli
from inatcheck.census import format_summary, is_placeholder, summarize, to_json
from inatcheck.client import INatClient

SITE = "https://www.inaturalist.org/"
PHOTO = "https://inaturalist-open-data.s3.amazonaws.com/photos/{}/square.jpg"


def flag(kind, resolved, fid=1):
    return {"id": fid, "flag": kind, "resolved": resolved, "resolver_id": 9 if resolved else None,
            "comment": None, "created_at": "2026-12-01T00:00:00Z", "user": {"id": 5}}


def photo(pid, flags=(), url=None):
    return {"id": pid, "url": url or PHOTO.format(pid), "license_code": "cc-by-nc",
            "attribution": "(c) someone, some rights reserved (CC BY-NC)",
            "original_dimensions": {"width": 2048, "height": 1536}, "flags": list(flags)}


def obs(oid, user, photos, day="2026-12-01", flags=()):
    return {"id": oid, "uuid": f"00000000-0000-4000-8000-{oid:012d}", "user": {"id": user, "login": f"u{user}"},
            "observed_on": day, "quality_grade": "needs_id", "photos": list(photos), "flags": list(flags)}


def sample():
    cp_hidden = SITE + "assets/copyright-infringement-square.png"
    ai_hidden = SITE + "assets/artificially-generated-content-square.png"
    return [
        obs(110, 1, [photo(1), photo(2)]),
        obs(109, 2, [photo(3, [flag("copyright infringement", False)], url=cp_hidden)], day="2026-11-20"),
        obs(108, 2, [photo(4, [flag("artificially generated content", False)], url=ai_hidden),
                     photo(5)]),
        obs(107, 3, [photo(6, [flag("copyright infringement", True)])], day="2026-12-05"),
        obs(106, 4, [photo(7, [flag("spam", False)])], flags=[flag("spam", True)]),
        obs(105, 4, []),
    ]


def test_placeholder_detection():
    assert is_placeholder(SITE + "assets/copyright-infringement-square.png")
    assert is_placeholder(SITE + "assets/artificially-generated-content-square.png?v=2")
    assert not is_placeholder(PHOTO.format(1))
    # a normal photo that happens to be a .png is not a placeholder
    assert not is_placeholder("https://inaturalist-open-data.s3.amazonaws.com/photos/1/square.png")
    assert not is_placeholder(None)


def test_summarize_counts():
    s = summarize(sample())
    assert s["observations"] == 6 and s["photos"] == 7
    assert s["photos_with_flags"] == 4
    assert s["placeholder_photos"] == 2
    assert s["photo_flags"][("copyright infringement", False)] == 1
    assert s["photo_flags"][("copyright infringement", True)] == 1
    assert s["photo_flags"][("artificially generated content", False)] == 1
    assert s["photo_flags"][("spam", False)] == 1
    assert s["observation_flags"][("spam", True)] == 1
    assert s["resolved_watched_visible"] == 1 and s["resolved_watched_hidden"] == 0
    assert [r["observation_id"] for r in s["flagged_observations"]] == [109, 108, 107]
    assert s["flagged_accounts"] == 2
    assert (s["first_id"], s["last_id"]) == (110, 105)
    assert (s["observed_on_min"], s["observed_on_max"]) == ("2026-11-20", "2026-12-05")
    rec = s["flagged_observations"][1]
    assert rec["photos"] == [{"photo_id": 4, "hidden": True,
                              "flags": [{"flag": "artificially generated content", "resolved": False}],
                              "signals": []}]
    assert s["open_watched_photos"] == 2


def test_photos_with_several_flags_count_once():
    cp_hidden = SITE + "assets/copyright-infringement-square.png"
    s = summarize([
        # flagged twice: one flag resolved, one still open -> hidden, open
        obs(20, 1, [photo(1, [flag("copyright infringement", True, 1),
                              flag("copyright infringement", False, 2)], url=cp_hidden)]),
        # flagged twice, both resolved -> visible again, one hard negative
        obs(19, 2, [photo(2, [flag("copyright infringement", True, 3),
                              flag("artificially generated content", True, 4)])]),
    ])
    assert s["photos_with_flags"] == 2
    assert s["open_watched_photos"] == 1
    assert s["resolved_watched_visible"] == 1 and s["resolved_watched_hidden"] == 0
    # per-flag counts still count every flag
    assert s["photo_flags"][("copyright infringement", True)] == 2
    assert s["photo_flags"][("copyright infringement", False)] == 1
    assert s["photo_flags"][("artificially generated content", True)] == 1
    first, second = s["flagged_observations"]
    assert [p["photo_id"] for p in first["photos"]] == [1]
    assert first["photos"][0]["flags"] == [{"flag": "copyright infringement", "resolved": True},
                                           {"flag": "copyright infringement", "resolved": False}]
    assert [p["photo_id"] for p in second["photos"]] == [2]
    assert len(second["photos"][0]["flags"]) == 2


def test_unknown_flag_kinds_count_as_other():
    s = summarize([obs(1, 1, [photo(1, [flag("Something New", False)])])])
    assert s["photo_flags"][("other", False)] == 1
    assert s["flagged_observations"] == []


def test_summary_text_and_json():
    s = summarize(sample())
    text = format_summary(s, {"photos": "true", "d1": "2026-11-01"})
    assert "query: d1=2026-11-01 photos=true" in text
    assert "photos: 7, with any flag: 4, served as placeholder: 2" in text
    assert "flags on photos (a photo can carry several):" in text
    assert "  copyright infringement: 1 unresolved / 1 resolved" in text
    assert "photos with an open copyright/AI flag: 2" in text
    assert "photos whose copyright/AI flags are all resolved: visible 1, still hidden 0" in text
    assert "observations with a copyright/AI photo flag: 3 from 2 accounts" in text
    j = json.loads(json.dumps(to_json(s)))
    assert j["photo_flags"]["copyright infringement|resolved"] == 1


def test_census_command(tmp_path, monkeypatch, capsys):
    calls = []
    slept = []

    def fake_transport(url, headers, timeout):
        calls.append(url)
        return 200, {}, json.dumps({"total_results": 6, "page": 1, "per_page": 200,
                                    "results": sample()}).encode()

    def make_client(**kw):
        return INatClient(transport=fake_transport, sleep=slept.append, **kw)

    monkeypatch.setattr(cli, "make_client", make_client)
    out_file = tmp_path / "census.json"
    args = ["census", "--cache", str(tmp_path / "cache"), "--pages", "3", "--d1", "2026-11-01",
            "--out", str(out_file)]
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    # 6 results < per_page, so one page is enough
    assert len(calls) == 1 and "d1=2026-11-01" in calls[0] and "photos=true" in calls[0]
    assert "observations: 6" in text and "requests: 1 new, 0 from cache" in text
    saved = json.loads(out_file.read_text())
    assert [r["observation_id"] for r in saved["flagged_observations"]] == [109, 108, 107]
    assert saved["query"]["d1"] == "2026-11-01"
    # second run: answered from the cache, no request
    assert cli.main(args) == 0
    assert len(calls) == 1 and "requests: 0 new, 1 from cache" in capsys.readouterr().out


def test_census_stops_cleanly_at_the_daily_cap(tmp_path, monkeypatch, capsys):
    def fake_transport(url, headers, timeout):
        top = int(url.split("id_below=")[1].split("&")[0]) if "id_below=" in url else 10_000
        rows = [obs(top - 1 - k, 1, [photo(top - 1 - k)]) for k in range(200)]
        return 200, {}, json.dumps({"results": rows}).encode()

    monkeypatch.setattr(cli, "make_client",
                        lambda **kw: INatClient(transport=fake_transport, sleep=lambda s: None, **kw))
    rc = cli.main(["census", "--cache", str(tmp_path), "--pages", "5", "--daily-cap", "2"])
    out = capsys.readouterr().out
    assert rc == 3
    assert "observations: 400" in out and "stopped early" in out



def _paged_transport(fail_on_call, failure):
    """Full pages of 200 until call number `fail_on_call`, which fails."""
    calls = []

    def transport(url, headers, timeout):
        calls.append(url)
        if len(calls) == fail_on_call:
            if isinstance(failure, Exception):
                raise failure
            return failure
        top = int(url.split("id_below=")[1].split("&")[0]) if "id_below=" in url else 10_000
        rows = [obs(top - 1 - k, 1, [photo(top - 1 - k)]) for k in range(200)]
        return 200, {}, json.dumps({"results": rows}).encode()

    return transport, calls


def test_census_keeps_what_it_read_when_the_server_errors(tmp_path, monkeypatch, capsys):
    transport, calls = _paged_transport(2, (500, {}, b"oops"))
    monkeypatch.setattr(cli, "make_client",
                        lambda **kw: INatClient(transport=transport, sleep=lambda s: None, **kw))
    out_file = tmp_path / "census.json"
    rc = cli.main(["census", "--cache", str(tmp_path / "cache"), "--pages", "5",
                   "--out", str(out_file)])
    out = capsys.readouterr().out
    assert rc == 3 and len(calls) == 2
    assert "observations: 200" in out
    assert "stopped early: APIError: HTTP 500" in out
    assert json.loads(out_file.read_text())["observations"] == 200


def test_census_keeps_what_it_read_when_the_network_fails(tmp_path, monkeypatch, capsys):
    import urllib.error
    transport, calls = _paged_transport(3, urllib.error.URLError("timed out"))
    monkeypatch.setattr(cli, "make_client",
                        lambda **kw: INatClient(transport=transport, sleep=lambda s: None, **kw))
    rc = cli.main(["census", "--cache", str(tmp_path), "--pages", "5"])
    out = capsys.readouterr().out
    assert rc == 3 and len(calls) == 3
    assert "observations: 400" in out and "stopped early: URLError" in out


@pytest.mark.parametrize("failure", [http.client.IncompleteRead(b"partial"),
                                     http.client.BadStatusLine("garbage")])
def test_census_keeps_what_it_read_when_a_response_is_cut_off(tmp_path, monkeypatch, capsys, failure):
    transport, calls = _paged_transport(2, failure)
    monkeypatch.setattr(cli, "make_client",
                        lambda **kw: INatClient(transport=transport, sleep=lambda s: None, **kw))
    rc = cli.main(["census", "--cache", str(tmp_path), "--pages", "5"])
    out = capsys.readouterr().out
    assert rc == 3 and len(calls) == 2
    assert "observations: 200" in out
    assert f"stopped early: {type(failure).__name__}" in out


def _sized(pid, w, h, flags=(), url=None):
    p = photo(pid, flags, url)
    p["original_dimensions"] = {"width": w, "height": h}
    return p


def test_checks_are_counted_per_photo_group():
    ai_hidden = SITE + "assets/artificially-generated-content-square.png"
    cp_hidden = SITE + "assets/copyright-infringement-square.png"
    new_user = {"id": 7, "login": "u7", "created_at": "2026-12-01T10:00:00Z", "observations_count": 2}
    old_user = {"id": 8, "login": "u8", "created_at": "2015-01-01T10:00:00Z", "observations_count": 900}
    rows = [
        # open AI flag, generator size, brand-new account
        dict(obs(30, 7, [_sized(1, 1024, 1024, [flag("artificially generated content", False)], ai_hidden)]),
             user=new_user, created_at="2026-12-01T12:00:00Z"),
        # open copyright flag, small photo, old account
        dict(obs(29, 8, [_sized(2, 640, 480, [flag("copyright infringement", False)], cp_hidden)]),
             user=old_user, created_at="2026-12-01T12:00:00Z"),
        # both flags open on one photo: counted in both open groups
        dict(obs(28, 8, [_sized(3, 2048, 1536, [flag("copyright infringement", False, 1),
                                                flag("artificially generated content", False, 2)], ai_hidden)]),
             user=old_user, created_at="2026-12-01T12:00:00Z"),
        # resolved AI flag, visible again, generator size
        dict(obs(27, 8, [_sized(4, 1024, 1024, [flag("artificially generated content", True)])]),
             user=old_user, created_at="2026-12-01T12:00:00Z"),
        # unflagged: one ordinary, one small; spam flag doesn't make it "flagged"
        dict(obs(26, 8, [_sized(5, 2048, 1536), _sized(6, 500, 375, [flag("spam", False)])]),
             user=old_user, created_at="2026-12-01T12:00:00Z"),
    ]
    s = summarize(rows)
    assert dict(s["group_photos"]) == {"open AI flag": 2, "open copyright flag": 2,
                                       "resolved copyright/AI flags": 1, "no copyright/AI flag": 2}
    g = s["group_signals"]
    assert g[("open AI flag", "ai_size")] == 1
    assert g[("open AI flag", "new_account")] == 1 and g[("open AI flag", "few_observations")] == 1
    assert g[("open copyright flag", "small_photo")] == 1
    assert g[("open copyright flag", "ai_size")] == 0
    assert g[("resolved copyright/AI flags", "ai_size")] == 1
    assert g[("no copyright/AI flag", "small_photo")] == 1 and g[("no copyright/AI flag", "ai_size")] == 0
    assert sum(s["missing"].values()) == 0
    # the --out record carries each flagged photo's reasons
    first = s["flagged_observations"][0]
    assert first["photos"][0]["signals"] == ["ai_size", "new_account", "few_observations"]
    text = format_summary(s)
    assert "checks firing, by photo group (photos, % of the group):" in text
    assert ("  open AI flag (n=2): ai_size 1 (50.0%), small_photo 0 (0.0%), "
            "new_account 1 (50.0%), few_observations 1 (50.0%)") in text
    assert "  no copyright/AI flag (n=2): ai_size 0 (0.0%), small_photo 1 (50.0%)," in text
    assert "photos missing data for a check: size 0, account created_at 0, account observations_count 0" in text
    j = json.loads(json.dumps(to_json(s)))
    assert j["group_signals"]["open AI flag|ai_size"] == 1


def test_missing_data_is_counted_not_hidden():
    s = summarize(sample())  # these fixtures have no account dates or counts
    assert s["missing"]["account created_at"] == 7 and s["missing"]["account observations_count"] == 7
    assert s["missing"]["size"] == 0
    no_size = photo(1)
    no_size["original_dimensions"] = None
    assert summarize([obs(1, 1, [no_size, _sized(2, None, 300)])])["missing"]["size"] == 2
    text = format_summary(summarize([]))
    assert "  open AI flag (n=0): ai_size 0, small_photo 0, new_account 0, few_observations 0" in text
