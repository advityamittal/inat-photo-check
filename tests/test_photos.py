"""Photo downloads with a fake transport (no network, synthetic images)."""

import io
import json

import pytest

from inatcheck import cli
from inatcheck.client import APIError, INatClient
from inatcheck.photos import (DEFAULT_DAILY_BYTES, MediaBudgetExceeded, MediaFetcher, PhotoUnavailable,
                              photo_path, photo_url, skip_reason)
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
