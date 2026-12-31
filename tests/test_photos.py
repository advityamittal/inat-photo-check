"""Photo downloads with a fake transport (no network, synthetic images)."""

import csv
import io
import json

import pytest

from inatcheck import cli
from inatcheck.cli import sample_days
from inatcheck.client import APIError, INatClient
from inatcheck.photos import (ATTRIBUTION_FIELDS, DEFAULT_DAILY_BYTES, MediaBudgetExceeded, MediaFetcher,
                              PhotoUnavailable, attribution_row, photo_path, photo_url, skip_reason,
                              update_attribution)
from fixtures import synthetic_photo

BUCKET = "https://inaturalist-open-data.s3.amazonaws.com/photos/{}/square.{}"
HIDDEN = "https://www.inaturalist.org/assets/artificially-generated-content-square.png"


def jpeg_bytes(seed, size=(64, 48)):
    buf = io.BytesIO()
    synthetic_photo(seed, size).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def photo(pid, licence="cc-by-nc", url=None, ext="jpg"):
    return {"id": pid, "license_code": licence, "url": url or BUCKET.format(pid, ext), "flags": []}


class FakeTime:
    def __init__(self, t=1_766_534_400.0):  # 2025-12-24 00:00 UTC
        self.t = t
        self.slept = []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


class FakeCDN:
    """Serves photo bytes by URL; records every request."""

    def __init__(self, files=None, answers=None):
        self.files = files or {}
        self.answers = list(answers or [])
        self.calls = []

    def __call__(self, url, headers, timeout):
        self.calls.append((url, headers))
        if self.answers:
            return self.answers.pop(0)
        if url in self.files:
            return 200, {}, self.files[url]
        return 404, {}, b"not found"


def _fetcher(tmp_path, cdn, ft, **kw):
    return MediaFetcher(cache_dir=tmp_path / "cache", transport=cdn, clock=ft.clock, sleep=ft.sleep, **kw)


# --- which photos, which URL ----------------------------------------------

def test_url_asks_for_the_requested_size():
    assert photo_url(photo(7)) == "https://inaturalist-open-data.s3.amazonaws.com/photos/7/medium.jpg"
    assert photo_url(photo(7, ext="jpeg"), "large").endswith("/photos/7/large.jpeg")
    assert photo_url(photo(7, ext="png"), "original").endswith("/photos/7/original.png")
    with pytest.raises(ValueError):
        photo_url(photo(7), "huge")


@pytest.mark.parametrize("p,reason", [
    (photo(1, url=HIDDEN), "hidden"),                  # open flag: iNat shows a placeholder
    (photo(1, licence=None), "not cc-licensed"),       # all rights reserved
    (photo(1, licence=""), "not cc-licensed"),
    ({"id": 1, "license_code": "cc0"}, "no url"),
])
def test_photos_that_are_never_fetched(p, reason):
    assert skip_reason(p) == reason
    assert photo_url(p) is None


@pytest.mark.parametrize("url", [
    "https://static.inaturalist.org/photos/1/square.jpg",                  # not the open-data bucket
    "http://inaturalist-open-data.s3.amazonaws.com/photos/1/square.jpg",   # not https
    "https://inaturalist-open-data.s3.amazonaws.com.example.com/photos/1/square.jpg",
    "https://inaturalist-open-data.s3.amazonaws.com/photos/1/square.jpg?x=1",
    "https://inaturalist-open-data.s3.amazonaws.com/photos/1/thumb.jpg",   # not the usual form
])
def test_other_hosts_and_odd_urls_are_refused(url):
    p = photo(1, url=url)
    assert skip_reason(p) is None and photo_url(p) is None


def test_cc0_and_other_cc_licences_are_fine():
    for code in ("cc0", "cc-by", "CC-BY-SA", "cc-by-nc-nd"):
        assert photo_url(photo(1, licence=code)) is not None


def test_photo_path_matches_the_dups_layout(tmp_path):
    o = {"id": 9, "user": {"id": 42, "login": "someone"}}
    url = photo_url(photo(7, ext="JPG"))
    assert photo_path(tmp_path, o, photo(7), url) == tmp_path / "42" / "7.jpg"
    assert photo_path(tmp_path, {"id": 9}, photo(7), url) == tmp_path / "-" / "7.jpg"


# --- fetching ---------------------------------------------------------------

def test_fetch_saves_once_and_waits_between_requests(tmp_path):
    ft = FakeTime()
    urls = [photo_url(photo(i)) for i in range(3)]
    cdn = FakeCDN({u: jpeg_bytes(i) for i, u in enumerate(urls)})
    f = _fetcher(tmp_path, cdn, ft)
    for i, u in enumerate(urls):
        assert f.fetch(u, tmp_path / "out" / f"{i}.jpg") is True
    assert ft.slept == [pytest.approx(1.0), pytest.approx(1.0)]
    assert (tmp_path / "out" / "1.jpg").read_bytes() == jpeg_bytes(1)
    assert f.fetch(urls[0], tmp_path / "out" / "0.jpg") is False  # already there: no request
    assert len(cdn.calls) == 3 and f.downloaded == 3
    assert f.bytes_downloaded == sum(len(jpeg_bytes(i)) for i in range(3))
    assert cdn.calls[0][1]["User-Agent"].startswith("inatcheck/")
    assert not any(k.lower() in ("authorization", "cookie") for k in cdn.calls[0][1])


def test_refuses_caps_above_inaturalists_limits(tmp_path):
    with pytest.raises(ValueError):
        MediaFetcher(cache_dir=tmp_path, hourly_bytes=6_000_000_000)
    with pytest.raises(ValueError):
        MediaFetcher(cache_dir=tmp_path, daily_bytes=25_000_000_000)
    with pytest.raises(ValueError):
        MediaFetcher(cache_dir=tmp_path, min_interval=0.5)
    assert MediaFetcher(cache_dir=tmp_path).daily_bytes == DEFAULT_DAILY_BYTES


def test_hourly_cap_stops_before_the_next_request_and_resets(tmp_path):
    ft = FakeTime()
    urls = [photo_url(photo(i)) for i in range(3)]
    body = jpeg_bytes(0)
    cdn = FakeCDN({u: body for u in urls})
    f = _fetcher(tmp_path, cdn, ft, hourly_bytes=2 * len(body))
    f.fetch(urls[0], tmp_path / "0.jpg")
    f.fetch(urls[1], tmp_path / "1.jpg")  # under the cap before it starts, so it runs; now exactly at it
    with pytest.raises(MediaBudgetExceeded, match="this hour"):
        f.fetch(urls[2], tmp_path / "2.jpg")
    assert len(cdn.calls) == 2
    # a second run in the same hour sees the same count
    f2 = _fetcher(tmp_path, cdn, ft, hourly_bytes=2 * len(body))
    assert f2.used() == (2 * len(body), 2 * len(body))
    with pytest.raises(MediaBudgetExceeded):
        f2.fetch(urls[2], tmp_path / "2.jpg")
    ft.t += 3600
    assert f2.fetch(urls[2], tmp_path / "2.jpg") is True
    assert f2.used() == (len(body), 3 * len(body))


def test_daily_cap_and_reset_next_utc_day(tmp_path):
    ft = FakeTime()
    urls = [photo_url(photo(i)) for i in range(2)]
    body = jpeg_bytes(0)
    f = _fetcher(tmp_path, FakeCDN({u: body for u in urls}), ft, daily_bytes=len(body))
    f.fetch(urls[0], tmp_path / "0.jpg")
    ft.t += 3600  # new hour, same day
    with pytest.raises(MediaBudgetExceeded, match="today"):
        f.fetch(urls[1], tmp_path / "1.jpg")
    ft.t += 86_400
    assert f.fetch(urls[1], tmp_path / "1.jpg") is True


@pytest.mark.parametrize("body", [b"<html>error</html>", jpeg_bytes(1, (640, 480))[:30_000]])  # header fine, data cut off
def test_an_error_page_or_cut_off_photo_is_not_saved(tmp_path, body):
    ft = FakeTime()
    url = photo_url(photo(1))
    f = _fetcher(tmp_path, FakeCDN({url: body}), ft)
    with pytest.raises(PhotoUnavailable) as e:
        f.fetch(url, tmp_path / "1.jpg")
    assert e.value.reason == "not an image"
    assert not (tmp_path / "1.jpg").exists()
    assert f.downloaded == 0 and f.bytes_downloaded == 0  # not a download
    assert f.used()[0] == len(body)  # but the bytes still count against the caps


def test_busy_answers_are_retried_and_404_is_not(tmp_path):
    ft = FakeTime()
    url = photo_url(photo(1))
    cdn = FakeCDN({url: jpeg_bytes(1)}, answers=[(503, {}, b"busy"), (429, {"Retry-After": "12"}, b"")])
    f = _fetcher(tmp_path, cdn, ft)
    assert f.fetch(url, tmp_path / "1.jpg") is True
    assert ft.slept == [5.0, 12.0]
    with pytest.raises(PhotoUnavailable) as e:
        f.fetch(photo_url(photo(2)), tmp_path / "2.jpg")
    assert (e.value.status, e.value.reason) == (404, "not found") and len(cdn.calls) == 4


@pytest.mark.parametrize("status,reason", [(404, "not found"), (410, "not found"), (403, "refused"),
                                           (400, "http 400")])
def test_a_photo_that_cant_be_had_is_skippable(tmp_path, status, reason):
    ft = FakeTime()
    cdn = FakeCDN(answers=[(status, {}, b"no")])
    f = _fetcher(tmp_path, cdn, ft)
    with pytest.raises(PhotoUnavailable) as e:
        f.fetch(photo_url(photo(1)), tmp_path / "1.jpg")
    assert e.value.reason == reason and len(cdn.calls) == 1 and f.downloaded == 0


@pytest.mark.parametrize("status", [429, 500, 503])
def test_busy_or_broken_server_after_retries_is_not_skippable(tmp_path, status):
    ft = FakeTime()
    cdn = FakeCDN(answers=[(status, {}, b"busy")] * 3)
    f = _fetcher(tmp_path, cdn, ft, max_retries=2)
    with pytest.raises(APIError) as e:
        f.fetch(photo_url(photo(1)), tmp_path / "1.jpg")
    assert not isinstance(e.value, PhotoUnavailable) and e.value.status == status


def test_a_cut_off_write_leaves_no_photo(tmp_path, monkeypatch):
    from inatcheck import client as client_mod
    ft = FakeTime()
    url = photo_url(photo(1))
    f = _fetcher(tmp_path, FakeCDN({url: jpeg_bytes(1)}), ft)
    real_replace = client_mod.os.replace

    def interrupted(src, dst):
        if str(dst).endswith(".jpg"):
            raise KeyboardInterrupt
        real_replace(src, dst)

    monkeypatch.setattr(client_mod.os, "replace", interrupted)
    (tmp_path / "out").mkdir()
    with pytest.raises(KeyboardInterrupt):
        f.fetch(url, tmp_path / "out" / "1.jpg")
    assert list((tmp_path / "out").iterdir()) == []
    assert f.downloaded == 0 and f.bytes_downloaded == 0  # not saved, so not a download
    monkeypatch.undo()
    assert f.fetch(url, tmp_path / "out" / "1.jpg") is True


# --- command line -------------------------------------------------------------

def _observations():
    same = jpeg_bytes(100, (320, 240))
    obs = [
        {"id": 30, "user": {"id": 1}, "photos": [photo(301), photo(302, licence=None)]},
        {"id": 29, "user": {"id": 2}, "photos": [photo(291, url=HIDDEN), photo(292)]},
        {"id": 28, "user": {"id": 3}, "photos": [photo(281, url="https://static.inaturalist.org/photos/281/square.jpg")]},
    ]
    files = {photo_url(photo(301)): same,             # account 1
             photo_url(photo(292)): same,             # account 2 re-uploaded the same picture
             photo_url(photo(302)): jpeg_bytes(7)}    # never asked for (not CC)
    return obs, files


def _wire(monkeypatch, obs, files, ft, **fetcher_kw):
    api_calls, cdn = [], FakeCDN(files)

    def api(url, headers, timeout):
        api_calls.append(url)
        return 200, {}, json.dumps({"results": obs}).encode()

    monkeypatch.setattr(cli, "make_client",
                        lambda **kw: INatClient(transport=api, clock=ft.clock, sleep=ft.sleep, **kw))
    monkeypatch.setattr(cli, "make_fetcher",
                        lambda **kw: MediaFetcher(transport=cdn, clock=ft.clock, sleep=ft.sleep,
                                                  **dict(kw, **fetcher_kw)))
    return api_calls, cdn


def test_photos_command_fills_a_folder_dups_can_read(tmp_path, monkeypatch, capsys):
    obs, files = _observations()
    api_calls, cdn = _wire(monkeypatch, obs, files, FakeTime())
    out_dir = tmp_path / "photos"
    args = ["photos", str(out_dir), "--cache", str(tmp_path / "cache"), "--d1", "2026-12-01"]
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*.jpg")) == ["1/301.jpg", "2/292.jpg"]
    assert "photos seen: 5, downloaded: 2" in text
    assert "not downloaded: hidden 1, not cc-licensed 1, other host or url 1" in text
    assert [u for u, _ in cdn.calls] == [photo_url(photo(301)), photo_url(photo(292))]
    assert "d1=2026-12-01" in api_calls[0] and "photos=true" in api_calls[0]
    # the same picture under two accounts shows up in dups
    assert cli.main(["dups", str(out_dir)]) == 0
    assert "1 across accounts" in capsys.readouterr().out
    # a rerun reads the API cache and downloads nothing
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert len(api_calls) == 1 and len(cdn.calls) == 2
    assert "downloaded: 0" in text and "already downloaded 2" in text


def test_photos_command_max_photos(tmp_path, monkeypatch, capsys):
    obs, files = _observations()
    _, cdn = _wire(monkeypatch, obs, files, FakeTime())
    rc = cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--max-photos", "1"])
    out = capsys.readouterr().out
    assert rc == 0 and len(cdn.calls) == 1
    assert "downloaded: 1" in out and "stopped at --max-photos 1" in out


def test_photos_command_stops_cleanly_at_the_media_cap(tmp_path, monkeypatch, capsys):
    obs, files = _observations()
    _, cdn = _wire(monkeypatch, obs, files, FakeTime(), hourly_bytes=1)
    rc = cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c")])
    out = capsys.readouterr().out
    assert rc == 3 and len(cdn.calls) == 1
    assert "downloaded: 1" in out and "stopped early:" in out and "this hour" in out


def _three_photos():
    obs = [{"id": 30, "user": {"id": 1}, "photos": [photo(301), photo(302), photo(303)]}]
    files = {photo_url(photo(i)): jpeg_bytes(i) for i in (302, 303)}  # 301 is gone: 404
    return obs, files


def test_photos_command_skips_a_missing_photo_and_goes_on(tmp_path, monkeypatch, capsys):
    obs, files = _three_photos()
    _, cdn = _wire(monkeypatch, obs, files, FakeTime())
    args = ["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c")]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "p" / "1").iterdir()) == ["302.jpg", "303.jpg"]
    assert "photos seen: 3, downloaded: 2" in out and "not downloaded: not found 1" in out
    assert "stopped early" not in out
    # a rerun asks for the missing one again, downloads nothing and doesn't stop
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "downloaded: 0" in out and "already downloaded 2, not found 1" in out
    assert len(cdn.calls) == 4


def test_photos_command_counts_a_photo_that_isnt_an_image(tmp_path, monkeypatch, capsys):
    obs, files = _three_photos()
    files[photo_url(photo(301))] = b"<html>err</html>"
    _wire(monkeypatch, obs, files, FakeTime())
    assert cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c")]) == 0
    out = capsys.readouterr().out
    assert "downloaded: 2" in out and "not downloaded: not an image 1" in out


def test_photos_command_stops_after_too_many_missing_in_a_row(tmp_path, monkeypatch, capsys):
    obs = [{"id": 30, "user": {"id": 1}, "photos": [photo(i) for i in range(301, 306)]}]
    files = {photo_url(photo(302)): jpeg_bytes(2)}  # 301 gone, 302 fine, then 303.. all gone
    _, cdn = _wire(monkeypatch, obs, files, FakeTime())
    monkeypatch.setattr(cli, "MAX_UNAVAILABLE_IN_A_ROW", 2)
    rc = cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c")])
    out = capsys.readouterr().out
    assert rc == 3 and len(cdn.calls) == 4  # 301 miss, 302 ok (resets), 303 + 304 miss -> stop
    assert "downloaded: 1" in out and "not found 3" in out
    assert "stopped early: 2 photos in a row couldn't be downloaded (last: not found, HTTP 404" in out


def test_photos_command_stops_and_reports_when_the_server_stays_busy(tmp_path, monkeypatch, capsys):
    obs, files = _three_photos()
    files[photo_url(photo(301))] = jpeg_bytes(1)
    _, cdn = _wire(monkeypatch, obs, files, FakeTime())
    cdn.answers = [(200, {}, jpeg_bytes(1))] + [(503, {}, b"busy")] * 5  # 302: busy through every retry
    rc = cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c")])
    out = capsys.readouterr().out
    assert rc == 3 and len(cdn.calls) == 6
    assert "downloaded: 1" in out and "stopped early: APIError: HTTP 503" in out


def test_photos_command_stops_and_reports_when_the_network_fails(tmp_path, monkeypatch, capsys):
    import urllib.error
    obs, files = _three_photos()
    files[photo_url(photo(301))] = jpeg_bytes(1)
    _, cdn = _wire(monkeypatch, obs, files, FakeTime())
    real = FakeCDN.__call__

    def flaky(self, url, headers, timeout):
        if url == photo_url(photo(302)):
            raise urllib.error.URLError("timed out")
        return real(self, url, headers, timeout)

    monkeypatch.setattr(FakeCDN, "__call__", flaky)
    rc = cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c")])
    out = capsys.readouterr().out
    assert rc == 3
    assert "photos seen: 2, downloaded: 1" in out and "stopped early: URLError" in out


def test_photos_already_on_disk_reset_the_in_a_row_count(tmp_path, monkeypatch, capsys):
    # Every second photo is gone. Run 1 saves the rest; on the rerun the saved
    # ones are on disk, and they sit between the missing ones in search order,
    # so no two missing photos are in a row and the rerun must not stop.
    ids = list(range(1001, 1051))
    obs = [{"id": 30, "user": {"id": 1}, "photos": [photo(i) for i in ids]}]
    files = {photo_url(photo(i)): jpeg_bytes(i) for i in ids[1::2]}
    _, cdn = _wire(monkeypatch, obs, files, FakeTime())
    args = ["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--max-photos", "100"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "downloaded: 25" in out and "not found 25" in out and "stopped early" not in out
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "photos seen: 50, downloaded: 0" in out
    assert "already downloaded 25, not found 25" in out and "stopped early" not in out


def test_the_stop_line_says_why_the_last_photo_failed(tmp_path, monkeypatch, capsys):
    obs = [{"id": 30, "user": {"id": 1}, "photos": [photo(i) for i in range(301, 304)]}]
    files = {photo_url(photo(i)): b"<html>err</html>" for i in range(301, 304)}  # 200, not an image
    _wire(monkeypatch, obs, files, FakeTime())
    monkeypatch.setattr(cli, "MAX_UNAVAILABLE_IN_A_ROW", 3)
    assert cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c")]) == 3
    assert "(last: not an image, HTTP 200 for" in capsys.readouterr().out


# --- credits ------------------------------------------------------------------

def _credits(root):
    with open(root / "attribution.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_attribution_row_says_who_which_licence_and_where(tmp_path):
    p = dict(photo(7, licence="cc-by"), attribution="(c) Ana Lopes, some rights reserved (CC BY)")
    o = {"id": 99, "user": {"id": 42}}
    row = attribution_row(tmp_path, o, p, tmp_path / "42" / "7.jpg")
    assert row == {"file": "42/7.jpg", "photo_id": "7", "account_id": "42",
                   "observation_url": "https://www.inaturalist.org/observations/99",
                   "photo_url": "https://www.inaturalist.org/photos/7",
                   "license_code": "cc-by", "attribution": "(c) Ana Lopes, some rights reserved (CC BY)"}
    assert tuple(row) == ATTRIBUTION_FIELDS


def test_photos_command_writes_credits_for_every_photo_it_has(tmp_path, monkeypatch, capsys):
    obs, files = _observations()
    obs[0]["photos"][0]["attribution"] = "(c) Zoë, some rights reserved (CC BY-NC)"  # non-ASCII on purpose
    _wire(monkeypatch, obs, files, FakeTime())
    out_dir = tmp_path / "photos"
    args = ["photos", str(out_dir), "--cache", str(tmp_path / "cache")]
    assert cli.main(args) == 0
    assert f"credits: 2 photos listed in {out_dir / 'attribution.csv'}" in capsys.readouterr().out
    rows = _credits(out_dir)
    assert [(r["file"], r["observation_url"]) for r in rows] == [
        ("1/301.jpg", "https://www.inaturalist.org/observations/30"),
        ("2/292.jpg", "https://www.inaturalist.org/observations/29")]
    assert rows[0]["attribution"] == "(c) Zoë, some rights reserved (CC BY-NC)"
    # skipped photos (hidden, not CC, other host) are not listed; dups ignores the file
    assert cli.main(["dups", str(out_dir)]) == 0
    assert capsys.readouterr().out.startswith("2 photos,")


def test_credits_are_kept_across_runs_and_backfilled(tmp_path, monkeypatch, capsys):
    obs, files = _observations()
    _, cdn = _wire(monkeypatch, obs, files, FakeTime())
    out_dir = tmp_path / "photos"
    assert cli.main(["photos", str(out_dir), "--cache", str(tmp_path / "c1")]) == 0
    # a folder filled before credits existed: the file is gone, the photos aren't
    (out_dir / "attribution.csv").unlink()
    # a second search over the same folder that only returns the first observation
    monkeypatch.setattr(cli, "make_client", lambda **kw: INatClient(
        transport=lambda u, h, t: (200, {}, json.dumps({"results": obs[:1]}).encode()),
        clock=FakeTime().clock, sleep=lambda s: None, **kw))
    assert cli.main(["photos", str(out_dir), "--cache", str(tmp_path / "c2")]) == 0
    assert [r["file"] for r in _credits(out_dir)] == ["1/301.jpg"]  # already on disk, still credited
    assert len(cdn.calls) == 2  # nothing downloaded again
    # and the first search again: rows from both runs, one per file
    monkeypatch.setattr(cli, "make_client", lambda **kw: INatClient(
        transport=lambda u, h, t: (200, {}, json.dumps({"results": obs}).encode()),
        clock=FakeTime().clock, sleep=lambda s: None, **kw))
    assert cli.main(["photos", str(out_dir), "--cache", str(tmp_path / "c3")]) == 0
    assert [r["file"] for r in _credits(out_dir)] == ["1/301.jpg", "2/292.jpg"]


def test_update_attribution_merges_by_file_and_replaces_the_old_row(tmp_path):
    def row(f, who):
        return {"file": f, "photo_id": f[2], "account_id": "1", "observation_url": "o", "photo_url": "p",
                "license_code": "cc0", "attribution": who}
    assert update_attribution(tmp_path, [row("1/5.jpg", "old"), row("1/3.jpg", "x")]) == 2
    assert update_attribution(tmp_path, [row("1/5.jpg", "new"), row("1/4.jpg", "y")]) == 3
    assert [(r["file"], r["attribution"]) for r in _credits(tmp_path)] == [
        ("1/3.jpg", "x"), ("1/4.jpg", "y"), ("1/5.jpg", "new")]


def test_credits_are_written_when_the_run_stops_early(tmp_path, monkeypatch, capsys):
    obs, files = _observations()
    _wire(monkeypatch, obs, files, FakeTime(), hourly_bytes=1)
    rc = cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c")])
    out = capsys.readouterr().out
    assert rc == 3 and "credits: 1 photos listed" in out
    assert [r["file"] for r in _credits(tmp_path / "p")] == ["1/301.jpg"]


def test_no_photos_means_no_credits_file(tmp_path, monkeypatch, capsys):
    obs, files = _observations()
    _wire(monkeypatch, obs, {}, FakeTime())  # every CC photo is gone
    assert cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c")]) == 0
    assert "credits:" not in capsys.readouterr().out
    assert not (tmp_path / "p" / "attribution.csv").exists()


def test_an_unreadable_credits_file_is_left_alone_and_the_summary_still_prints(tmp_path, monkeypatch, capsys):
    obs, files = _observations()
    _wire(monkeypatch, obs, files, FakeTime())
    out_dir = tmp_path / "p"
    out_dir.mkdir()
    bad = b"file,photo_id\n\xff\xfe not utf-8\n"
    (out_dir / "attribution.csv").write_bytes(bad)
    assert cli.main(["photos", str(out_dir), "--cache", str(tmp_path / "c")]) == 0
    out = capsys.readouterr().out
    assert "photos seen: 5, downloaded: 2" in out
    assert "credits: couldn't update" in out and "UnicodeDecodeError" in out
    assert (out_dir / "attribution.csv").read_bytes() == bad


def test_a_credits_file_saved_by_a_spreadsheet_keeps_its_rows(tmp_path):
    def row(f):
        return {"file": f, "photo_id": f[2], "account_id": "1", "observation_url": "o", "photo_url": "p",
                "license_code": "cc-by", "attribution": "(c) Zoë"}
    assert update_attribution(tmp_path, [row("1/3.jpg"), row("1/4.jpg"), row("1/5.jpg")]) == 3
    path = tmp_path / "attribution.csv"
    # what Excel's "CSV UTF-8" gives back: a byte-order mark and CRLF line ends
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes().replace(b"\n", b"\r\n"))
    assert update_attribution(tmp_path, [row("1/6.jpg")]) == 4
    rows = _credits(tmp_path)
    assert [r["file"] for r in rows] == ["1/3.jpg", "1/4.jpg", "1/5.jpg", "1/6.jpg"]
    assert rows[0]["attribution"] == "(c) Zoë"
    assert not path.read_bytes().startswith(b"\xef\xbb\xbf")  # written back as plain UTF-8


def test_a_csv_without_a_file_column_is_left_alone(tmp_path, monkeypatch, capsys):
    obs, files = _observations()
    _wire(monkeypatch, obs, files, FakeTime())
    out_dir = tmp_path / "p"
    out_dir.mkdir()
    foreign = b"name,licence\r\nAna,cc-by\r\nBo,cc0\r\n"  # someone else's attribution.csv
    (out_dir / "attribution.csv").write_bytes(foreign)
    assert cli.main(["photos", str(out_dir), "--cache", str(tmp_path / "c")]) == 0
    out = capsys.readouterr().out
    assert "photos seen: 5, downloaded: 2" in out
    assert "credits: couldn't update" in out and "no 'file' column" in out
    assert (out_dir / "attribution.csv").read_bytes() == foreign


def test_an_empty_credits_file_is_simply_rewritten(tmp_path):
    (tmp_path / "attribution.csv").write_bytes(b"")
    row = {"file": "1/3.jpg", "photo_id": "3", "account_id": "1", "observation_url": "o", "photo_url": "p",
           "license_code": "cc0", "attribution": ""}
    assert update_attribution(tmp_path, [row]) == 1
    assert [r["file"] for r in _credits(tmp_path)] == ["1/3.jpg"]


def test_a_cut_off_credits_write_leaves_the_old_file(tmp_path, monkeypatch):
    from inatcheck import client as client_mod
    row = {"file": "1/3.jpg", "photo_id": "3", "account_id": "1", "observation_url": "o", "photo_url": "p",
           "license_code": "cc0", "attribution": ""}
    update_attribution(tmp_path, [row])
    before = (tmp_path / "attribution.csv").read_bytes()
    real_replace = client_mod.os.replace

    def interrupted(src, dst):
        if str(dst).endswith("attribution.csv"):
            raise KeyboardInterrupt  # Ctrl-C between writing the new file and renaming it
        real_replace(src, dst)

    monkeypatch.setattr(client_mod.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        update_attribution(tmp_path, [dict(row, file="1/4.jpg")])
    assert (tmp_path / "attribution.csv").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["attribution.csv"]  # no temp file left


def _row(f, who=""):
    return {"file": f, "photo_id": f.split("/")[1].split(".")[0], "account_id": "1", "observation_url": "o",
            "photo_url": "p", "license_code": "cc0", "attribution": who}


def test_a_column_someone_added_is_kept_with_its_values(tmp_path):
    update_attribution(tmp_path, [_row("1/3.jpg"), _row("1/4.jpg")])
    path = tmp_path / "attribution.csv"
    lines = path.read_text().splitlines()
    lines[0] += ",notes"
    lines[1] += ",used in slide 3"
    lines[2] += ","
    path.write_text("\n".join(lines) + "\n")
    assert update_attribution(tmp_path, [_row("1/5.jpg")]) == 3
    rows = _credits(tmp_path)
    assert list(rows[0]) == [*ATTRIBUTION_FIELDS, "notes"]
    assert [(r["file"], r["notes"]) for r in rows] == [("1/3.jpg", "used in slide 3"), ("1/4.jpg", ""),
                                                       ("1/5.jpg", "")]


def test_a_file_listed_again_keeps_its_note(tmp_path):
    path = tmp_path / "attribution.csv"
    path.write_text("notes,file,photo_id,attribution,keep\nmine!,1/3.jpg,3,old,x\n")  # their own column order
    assert update_attribution(tmp_path, [_row("1/3.jpg", "new")]) == 1
    (r,) = _credits(tmp_path)
    assert (r["attribution"], r["notes"], r["keep"]) == ("new", "mine!", "x")
    assert list(r) == [*ATTRIBUTION_FIELDS, "notes", "keep"]  # ours first, theirs after, in their order


@pytest.mark.parametrize("blank", [b"\r\n\r\n", b"\n", b"  \n\t\n"])
def test_a_file_of_blank_lines_counts_as_empty(tmp_path, blank):
    (tmp_path / "attribution.csv").write_bytes(blank)
    assert update_attribution(tmp_path, [_row("1/3.jpg")]) == 1
    assert [r["file"] for r in _credits(tmp_path)] == ["1/3.jpg"]


def test_blank_lines_above_the_header_dont_lose_rows(tmp_path):
    update_attribution(tmp_path, [_row("1/3.jpg", "a"), _row("1/4.jpg", "b")])
    path = tmp_path / "attribution.csv"
    path.write_bytes(b"\r\n\r\n" + path.read_bytes())
    assert update_attribution(tmp_path, [_row("1/5.jpg")]) == 3
    assert [(r["file"], r["attribution"]) for r in _credits(tmp_path)] == [
        ("1/3.jpg", "a"), ("1/4.jpg", "b"), ("1/5.jpg", "")]


# --- spreading the sample over upload days ------------------------------------


def test_sample_days_steps_through_the_window():
    assert sample_days("2021-01-01", "2021-01-10", 3) == ["2021-01-01", "2021-01-04", "2021-01-07", "2021-01-10"]
    assert sample_days("2021-01-01", "2021-01-09", 3)[-1] == "2021-01-07"  # the last day only if the step lands on it
    assert sample_days("2020-02-28", "2020-03-01", 1) == ["2020-02-28", "2020-02-29", "2020-03-01"]
    assert sample_days("2021-05-05", "2021-05-05", 30) == ["2021-05-05"]
    assert len(sample_days("2019-01-01", "2021-12-31", 30)) == 37
    assert sample_days(None, None, None) == [None]  # no --every-days: one search, as before


@pytest.mark.parametrize("d1,d2,every,msg", [
    ("2021-01-01", "2021-01-10", 0, "1 or more"),
    (None, "2021-01-10", 3, "needs both"),
    ("2021-01-01", None, 3, "needs both"),
    ("2021-01-10", "2021-01-01", 3, "after"),
    ("2021-1-1", "2021-01-10", 3, "YYYY-MM-DD"),
    ("yesterday", "2021-01-10", 3, "YYYY-MM-DD"),
])
def test_sample_days_refuses_what_it_cant_spread(d1, d2, every, msg):
    with pytest.raises(ValueError, match=msg):
        sample_days(d1, d2, every)


def _by_day(n_per_day, missing=(), hidden=(), not_cc=()):
    """An API answering each upload day with its own observations (n_per_day photos, one per
    observation, one account each), newest first and paged by per_page / id_below like the real
    one, and a CDN holding every photo except `missing`. Photos in `hidden` are served as the
    placeholder, photos in `not_cc` have no licence."""
    calls = []

    def one(pid):
        if pid in hidden:
            return photo(pid, url=HIDDEN)
        return photo(pid, licence=None) if pid in not_cc else photo(pid)

    def api(url, headers, timeout):
        calls.append(url)
        q = dict(p.split("=", 1) for p in url.split("?", 1)[1].split("&"))
        day = q["created_d1"]
        assert q["created_d2"] == day
        base = int(day.replace("-", "")) * 100
        below = int(q.get("id_below", base + n_per_day))
        ids = [i for i in range(base + n_per_day - 1, base - 1, -1) if i < below][:int(q["per_page"])]
        rows = [{"id": i, "user": {"id": i}, "photos": [one(i)]} for i in ids]
        return 200, {}, json.dumps({"results": rows}).encode()

    files = {}
    for d in ("20210101", "20210104", "20210107", "20210110"):
        for k in range(n_per_day):
            pid = int(d) * 100 + k
            if pid not in missing:
                files[photo_url(photo(pid))] = jpeg_bytes(k)
    return api, calls, files


def _wire_days(monkeypatch, api, files, ft):
    cdn = FakeCDN(files)
    monkeypatch.setattr(cli, "make_client",
                        lambda **kw: INatClient(transport=api, clock=ft.clock, sleep=ft.sleep, **kw))
    monkeypatch.setattr(cli, "make_fetcher",
                        lambda **kw: MediaFetcher(transport=cdn, clock=ft.clock, sleep=ft.sleep, **kw))
    return cdn


DAYS = ["--created-d1", "2021-01-01", "--created-d2", "2021-01-10", "--every-days", "3"]


def test_every_days_searches_each_day_on_its_own_and_caps_each_day(tmp_path, monkeypatch, capsys):
    api, calls, files = _by_day(5)
    cdn = _wire_days(monkeypatch, api, files, FakeTime())
    args = ["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--per-day", "2", *DAYS]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert [u.split("created_d1=")[1][:10] for u in calls] == ["2021-01-01", "2021-01-04", "2021-01-07",
                                                               "2021-01-10"]  # oldest first, one search each
    got = sorted(int(p.stem) // 100 for p in (tmp_path / "p").rglob("*.jpg"))
    assert got == [20210101] * 2 + [20210104] * 2 + [20210107] * 2 + [20210110] * 2
    assert len(cdn.calls) == 8
    assert "photos seen: 8, downloaded: 8" in out
    assert ("days: 4 of 4 searched, every 3 days from 2021-01-01 to 2021-01-10; "
            "photos per day (--per-day 2): min 2, max 2, days with none 0") in out
    # a rerun reads the cache, downloads nothing, and takes the same photos per day
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert len(calls) == 4 and len(cdn.calls) == 8
    assert "downloaded: 0" in out and "already downloaded 8" in out and "min 2, max 2" in out


def test_a_missing_photo_doesnt_use_up_its_days_share(tmp_path, monkeypatch, capsys):
    api, _, files = _by_day(5, missing={2021010404})  # the day's newest photo
    _wire_days(monkeypatch, api, files, FakeTime())
    args = ["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--per-day", "2", *DAYS]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert sorted(p.stem for p in (tmp_path / "p").rglob("20210104*.jpg")) == ["2021010402", "2021010403"]
    assert "not downloaded: not found 1" in out and "min 2, max 2" in out


def test_without_per_day_each_day_gives_what_its_pages_hold(tmp_path, monkeypatch, capsys):
    api, calls, files = _by_day(3)
    _wire_days(monkeypatch, api, files, FakeTime())
    assert cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), *DAYS]) == 0
    out = capsys.readouterr().out
    assert "downloaded: 12" in out and "photos per day: min 3, max 3" in out and len(calls) == 4


def test_max_photos_still_caps_the_whole_run_and_says_how_far_it_got(tmp_path, monkeypatch, capsys):
    api, calls, files = _by_day(5)
    _wire_days(monkeypatch, api, files, FakeTime())
    args = ["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--per-day", "2", "--max-photos", "5",
            *DAYS]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "downloaded: 5" in out and "stopped at --max-photos 5" in out
    assert "days: 3 of 4 searched" in out and "min 1, max 2" in out
    assert len(calls) == 3  # the 4th day is never asked for


def test_a_day_with_no_photos_is_counted(tmp_path, monkeypatch, capsys):
    api, _, files = _by_day(2)

    def sparse(url, headers, timeout):
        if "created_d1=2021-01-07" in url:
            return 200, {}, json.dumps({"results": []}).encode()
        return api(url, headers, timeout)

    _wire_days(monkeypatch, sparse, files, FakeTime())
    assert cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), *DAYS]) == 0
    out = capsys.readouterr().out
    assert "days: 4 of 4 searched" in out and "min 0, max 2, days with none 1" in out


def test_a_failure_mid_way_reports_the_days_it_reached(tmp_path, monkeypatch, capsys):
    import urllib.error
    api, _, files = _by_day(2)

    def flaky(url, headers, timeout):
        if "created_d1=2021-01-07" in url:
            raise urllib.error.URLError("timed out")
        return api(url, headers, timeout)

    _wire_days(monkeypatch, flaky, files, FakeTime())
    rc = cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), *DAYS])
    out = capsys.readouterr().out
    assert rc == 3 and "downloaded: 4" in out
    assert "days: 3 of 4 searched" in out and "min 0, max 2, days with none 1" in out
    assert "stopped early: URLError" in out
    assert len(_credits(tmp_path / "p")) == 4  # credits for what it got


def test_a_hidden_or_unlicensed_photo_doesnt_use_up_its_days_share(tmp_path, monkeypatch, capsys):
    api, _, files = _by_day(5, hidden={2021010404}, not_cc={2021010403})
    _wire_days(monkeypatch, api, files, FakeTime())
    args = ["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--per-day", "2", *DAYS]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert sorted(p.stem for p in (tmp_path / "p").rglob("20210104*.jpg")) == ["2021010401", "2021010402"]
    assert "not downloaded: hidden 1, not cc-licensed 1" in out and "min 2, max 2" in out


def test_pages_are_per_day(tmp_path, monkeypatch, capsys):
    api, calls, files = _by_day(5)
    _wire_days(monkeypatch, api, files, FakeTime())
    args = ["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--per-page", "2", "--pages", "2", *DAYS]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert len(calls) == 8 and "downloaded: 16" in out and "photos per day: min 4, max 4" in out
    assert sum("id_below=" in u for u in calls) == 4  # each day starts at its own newest photo


def test_a_day_stops_at_its_share_without_asking_for_another_page(tmp_path, monkeypatch, capsys):
    api, calls, files = _by_day(5)
    _wire_days(monkeypatch, api, files, FakeTime())
    args = ["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--per-page", "2", "--pages", "3",
            "--per-day", "2", *DAYS]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert len(calls) == 4 and "downloaded: 8" in out and "min 2, max 2" in out


def test_a_day_that_runs_out_at_max_photos_is_not_counted_as_the_next_one_empty(tmp_path, monkeypatch, capsys):
    api, calls, files = _by_day(2)
    _wire_days(monkeypatch, api, files, FakeTime())
    args = ["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--max-photos", "4", *DAYS]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert len(calls) == 2  # the 3rd day is never asked for
    assert "days: 2 of 4 searched" in out and "min 2, max 2, days with none 0" in out
    assert "stopped at --max-photos 4" in out


def test_max_photos_zero_searches_no_day(tmp_path, monkeypatch, capsys):
    api, calls, files = _by_day(2)
    cdn = _wire_days(monkeypatch, api, files, FakeTime())
    assert cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--max-photos", "0", *DAYS]) == 0
    out = capsys.readouterr().out
    assert calls == [] and cdn.calls == []
    assert "days: 0 of 4 searched, every 3 days from 2021-01-01 to 2021-01-10\n" in out


@pytest.mark.parametrize("extra,msg", [
    (["--every-days", "3"], "needs both"),
    (["--every-days", "0", "--created-d1", "2021-01-01", "--created-d2", "2021-01-10"], "1 or more"),
    (["--every-days", "3", "--created-d1", "2021-01-10", "--created-d2", "2021-01-01"], "after"),
    (["--per-day", "2"], "--per-day needs --every-days"),
    (["--per-day", "0", *DAYS], "--per-day needs --every-days"),
])
def test_every_days_and_per_day_errors_exit_2_before_any_request(tmp_path, monkeypatch, capsys, extra, msg):
    api, calls, files = _by_day(2)
    cdn = _wire_days(monkeypatch, api, files, FakeTime())
    assert cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), *extra]) == 2
    assert msg in capsys.readouterr().err
    assert calls == [] and cdn.calls == [] and not (tmp_path / "p").exists()


# --- per-account and per-observation caps -------------------------------------


def _prolific():
    """Account 1 uploads three observations (two photos each); account 2 one."""
    obs = [{"id": 40, "user": {"id": 1}, "photos": [photo(401), photo(402)]},
           {"id": 39, "user": {"id": 2}, "photos": [photo(391)]},
           {"id": 38, "user": {"id": 1}, "photos": [photo(381), photo(382)]},
           {"id": 37, "user": {"id": 1}, "photos": [photo(371), photo(372)]}]
    files = {photo_url(photo(i)): jpeg_bytes(i) for i in (401, 402, 391, 381, 382, 371, 372)}
    return obs, files


def _got(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.jpg"))


def test_per_account_caps_one_account_and_skips_without_asking(tmp_path, monkeypatch, capsys):
    obs, files = _prolific()
    _, cdn = _wire(monkeypatch, obs, files, FakeTime())
    out_dir = tmp_path / "p"
    assert cli.main(["photos", str(out_dir), "--cache", str(tmp_path / "c"), "--per-account", "3"]) == 0
    out = capsys.readouterr().out
    assert _got(out_dir) == ["1/381.jpg", "1/401.jpg", "1/402.jpg", "2/391.jpg"]  # newest first per account
    assert len(cdn.calls) == 4  # capped photos are never asked for
    assert "photos seen: 7, downloaded: 4" in out and "not downloaded: per-account cap 3" in out
    assert "accounts: 2 (most from one: 3), observations: 3 (most from one: 2)" in out


def test_per_observation_takes_the_first_photo_it_can_have(tmp_path, monkeypatch, capsys):
    obs = [{"id": 50, "user": {"id": 1}, "photos": [photo(501, licence=None), photo(502), photo(503)]},
           {"id": 49, "user": {"id": 1}, "photos": [photo(491), photo(492)]}]
    files = {photo_url(photo(i)): jpeg_bytes(i) for i in (502, 503, 492)}  # 491 is gone
    _, cdn = _wire(monkeypatch, obs, files, FakeTime())
    out_dir = tmp_path / "p"
    assert cli.main(["photos", str(out_dir), "--cache", str(tmp_path / "c"), "--per-observation", "1"]) == 0
    out = capsys.readouterr().out
    # not-CC 501 and missing 491 don't use up their observation's share
    assert _got(out_dir) == ["1/492.jpg", "1/502.jpg"]
    assert "not downloaded: not cc-licensed 1, not found 1, per-observation cap 1" in out
    assert len(cdn.calls) == 3
    assert "accounts: 1 (most from one: 2), observations: 2 (most from one: 1)" in out


def test_both_caps_together(tmp_path, monkeypatch, capsys):
    obs, files = _prolific()
    _wire(monkeypatch, obs, files, FakeTime())
    out_dir = tmp_path / "p"
    args = ["photos", str(out_dir), "--cache", str(tmp_path / "c"), "--per-account", "2", "--per-observation", "1"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert _got(out_dir) == ["1/381.jpg", "1/401.jpg", "2/391.jpg"]
    # a photo over both caps is counted once, under the account cap (checked first)
    assert "per-account cap 3, per-observation cap 1" in out


def test_caps_count_photos_already_on_disk_so_a_rerun_takes_the_same_ones(tmp_path, monkeypatch, capsys):
    obs, files = _prolific()
    _, cdn = _wire(monkeypatch, obs, files, FakeTime())
    out_dir = tmp_path / "p"
    args = ["photos", str(out_dir), "--cache", str(tmp_path / "c"), "--per-account", "2"]
    assert cli.main(args) == 0
    first = _got(out_dir)
    capsys.readouterr()
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert _got(out_dir) == first and len(cdn.calls) == 3
    assert "downloaded: 0" in out and "already downloaded 3" in out and "per-account cap 4" in out
    assert [r["file"] for r in _credits(out_dir)] == first


def test_per_account_counts_across_days(tmp_path, monkeypatch, capsys):
    api, calls, files = _by_day(5)

    def one_account(url, headers, timeout):
        status, h, body = api(url, headers, timeout)
        data = json.loads(body)
        for o in data["results"]:
            o["user"] = {"id": 7}
        return status, h, json.dumps(data).encode()

    _wire_days(monkeypatch, one_account, files, FakeTime())
    args = ["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--per-day", "2", "--per-account", "3",
            *DAYS]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert len(list((tmp_path / "p" / "7").iterdir())) == 3
    assert "days: 4 of 4 searched" in out and "min 0, max 2, days with none 2" in out
    assert "accounts: 1 (most from one: 3)" in out


def test_without_caps_the_summary_has_no_accounts_line(tmp_path, monkeypatch, capsys):
    obs, files = _prolific()
    _wire(monkeypatch, obs, files, FakeTime())
    assert cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c")]) == 0
    out = capsys.readouterr().out
    assert "downloaded: 7" in out and "accounts:" not in out and "not downloaded" not in out


@pytest.mark.parametrize("extra,msg", [
    (["--per-account", "0"], "--per-account must be 1 or more"),
    (["--per-observation", "-1"], "--per-observation must be 1 or more"),
])
def test_cap_errors_exit_2_before_any_request(tmp_path, monkeypatch, capsys, extra, msg):
    obs, files = _prolific()
    api_calls, cdn = _wire(monkeypatch, obs, files, FakeTime())
    assert cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), *extra]) == 2
    assert msg in capsys.readouterr().err
    assert api_calls == [] and cdn.calls == [] and not (tmp_path / "p").exists()


def test_max_photos_counts_photos_already_on_disk(tmp_path, monkeypatch, capsys):
    obs, files = _prolific()
    _, cdn = _wire(monkeypatch, obs, files, FakeTime())
    out_dir = tmp_path / "p"
    args = ["photos", str(out_dir), "--cache", str(tmp_path / "c")]
    assert cli.main([*args, "--max-photos", "2"]) == 0
    first = _got(out_dir)
    capsys.readouterr()
    # the same run again stops where it did: the two on disk fill the cap, nothing new is asked for
    assert cli.main([*args, "--max-photos", "2"]) == 0
    out = capsys.readouterr().out
    assert _got(out_dir) == first and len(cdn.calls) == 2
    assert "photos seen: 2, downloaded: 0" in out and "stopped at --max-photos 2" in out
    # a bigger cap takes one more, the next in search order
    assert cli.main([*args, "--max-photos", "3"]) == 0
    assert "downloaded: 1" in capsys.readouterr().out
    assert _got(out_dir) == ["1/401.jpg", "1/402.jpg", "2/391.jpg"] and len(cdn.calls) == 3


def test_caps_with_no_photo_had_print_no_accounts_line(tmp_path, monkeypatch, capsys):
    obs, _ = _prolific()
    _wire(monkeypatch, obs, {}, FakeTime())  # every photo is gone
    rc = cli.main(["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--per-account", "2"])
    out = capsys.readouterr().out
    assert rc == 0 and "not downloaded: not found 7" in out and "accounts:" not in out


def test_a_rerun_with_a_full_cap_asks_for_no_further_day(tmp_path, monkeypatch, capsys):
    api, calls, files = _by_day(2)
    _wire_days(monkeypatch, api, files, FakeTime())
    args = ["photos", str(tmp_path / "p"), "--cache", str(tmp_path / "c"), "--max-photos", "4", *DAYS]
    assert cli.main(args) == 0
    assert len(calls) == 2
    capsys.readouterr()
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert len(calls) == 2  # day 3 is never asked for: the 4 on disk already fill the cap
    assert "downloaded: 0" in out and "days: 2 of 4 searched" in out and "stopped at --max-photos 4" in out
