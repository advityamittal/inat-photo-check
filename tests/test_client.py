import json
from pathlib import Path

import pytest

from inatcheck import client as client_mod
from inatcheck.client import (APIError, BudgetExceeded, INatClient, USER_AGENT)


class FakeTime:
    def __init__(self, t=1_766_534_400.0):  # 2025-12-24 00:00 UTC
        self.t = t
        self.slept = []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


class FakeAPI:
    """Answers GETs from a list of (status, headers, body) or a callable."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, url, headers, timeout):
        self.calls.append((url, headers))
        a = self.answers.pop(0)
        if callable(a):
            a = a(url)
        status, hdrs, body = a
        return status, hdrs, body if isinstance(body, bytes) else json.dumps(body).encode()


def _client(tmp_path, api, ft, **kw):
    return INatClient(cache_dir=tmp_path, transport=api, clock=ft.clock, sleep=ft.sleep, **kw)


def test_sends_user_agent_and_no_credentials(tmp_path):
    ft, api = FakeTime(), FakeAPI([(200, {}, {"results": []})])
    c = _client(tmp_path, api, ft)
    c.get("observations", {"photos": True, "taxon_id": [1, 2]})
    url, headers = api.calls[0]
    assert url == "https://api.inaturalist.org/v1/observations?photos=true&taxon_id=1%2C2"
    assert headers["User-Agent"] == USER_AGENT and USER_AGENT.startswith("inatcheck/")
    assert not any(k.lower() in ("authorization", "cookie") for k in headers)


def test_waits_a_second_between_requests(tmp_path):
    ft = FakeTime()
    api = FakeAPI([(200, {}, {"n": i}) for i in range(3)])
    c = _client(tmp_path, api, ft)
    for i in range(3):
        c.get("x", {"i": i})
        ft.t += 0.25  # the caller does a little work between calls
    assert ft.slept == [pytest.approx(0.75), pytest.approx(0.75)]


def test_refuses_faster_than_one_per_second(tmp_path):
    with pytest.raises(ValueError):
        INatClient(cache_dir=tmp_path, min_interval=0.5)


def test_refuses_more_than_ten_thousand_a_day(tmp_path):
    with pytest.raises(ValueError):
        INatClient(cache_dir=tmp_path, daily_cap=10_001)
    INatClient(cache_dir=tmp_path, daily_cap=10_000)  # the ceiling itself is fine


def test_cache_hit_makes_no_request(tmp_path):
    ft = FakeTime()
    api = FakeAPI([(200, {}, {"total_results": 7})])
    c = _client(tmp_path, api, ft)
    assert c.get("observations", {"id": 5}) == {"total_results": 7}
    assert c.get("observations", {"id": 5}) == {"total_results": 7}
    # a fresh client on the same cache folder also reads from disk
    c2 = _client(tmp_path, FakeAPI([]), ft)
    assert c2.get("observations", {"id": 5}) == {"total_results": 7}
    assert len(api.calls) == 1 and c.cache_hits == 1 and c2.cache_hits == 1


def test_backs_off_on_429_then_succeeds(tmp_path):
    ft = FakeTime()
    api = FakeAPI([(429, {}, b""), (429, {"Retry-After": "30"}, b""), (200, {}, {"ok": 1})])
    c = _client(tmp_path, api, ft)
    assert c.get("x") == {"ok": 1}
    assert ft.slept == [5.0, 30.0]
    assert c.requests_made == 3


@pytest.mark.parametrize("status", [502, 503, 504])
def test_backs_off_when_server_is_busy(tmp_path, status):
    ft = FakeTime()
    api = FakeAPI([(status, {}, b"busy"), (200, {}, {"ok": 1})])
    c = _client(tmp_path, api, ft)
    assert c.get("x") == {"ok": 1}
    assert ft.slept == [5.0]
    assert c.requests_made == 2


def test_gives_up_after_max_retries(tmp_path):
    ft = FakeTime()
    api = FakeAPI([(429, {}, b"")] * 3)
    c = _client(tmp_path, api, ft, max_retries=2)
    with pytest.raises(APIError) as e:
        c.get("x")
    assert e.value.status == 429
    assert ft.slept == [5.0, 10.0]


def test_other_errors_are_not_retried(tmp_path):
    ft = FakeTime()
    api = FakeAPI([(404, {}, b"nope")])
    c = _client(tmp_path, api, ft)
    with pytest.raises(APIError):
        c.get("x")
    assert len(api.calls) == 1


def test_ok_status_with_a_non_json_body_is_an_api_error(tmp_path):
    ft = FakeTime()
    api = FakeAPI([(200, {}, b"<html>maintenance</html>")])
    c = _client(tmp_path, api, ft)
    with pytest.raises(APIError) as e:
        c.get("x")
    assert e.value.status == 200
    assert not list((tmp_path / "api").iterdir())  # nothing cached


def test_daily_cap_is_shared_across_runs_and_resets_next_utc_day(tmp_path):
    ft = FakeTime()
    api = FakeAPI([(200, {}, {"i": i}) for i in range(4)])
    c = _client(tmp_path, api, ft, daily_cap=2)
    c.get("x", {"i": 0})
    c2 = _client(tmp_path, api, ft, daily_cap=2)  # a second run the same day
    c2.get("x", {"i": 1})
    with pytest.raises(BudgetExceeded):
        c2.get("x", {"i": 2})
    assert c2.get("x", {"i": 1}) == {"i": 1}  # cached answers still work
    ft.t += 86_400
    assert c2.get("x", {"i": 2}) == {"i": 2}
    assert len(api.calls) == 3


def _page(ids):
    return {"total_results": 999, "results": [{"id": i} for i in ids]}


def test_iter_observations_pages_by_id_below(tmp_path):
    ft = FakeTime()
    api = FakeAPI([(200, {}, _page([10, 9])), (200, {}, _page([8, 7])), (200, {}, _page([6]))])
    c = _client(tmp_path, api, ft)
    got = [o["id"] for o in c.iter_observations({"photos": True, "per_page": 2}, max_pages=5)]
    assert got == [10, 9, 8, 7, 6]
    urls = [u for u, _ in api.calls]
    assert "id_below" not in urls[0]
    assert "id_below=9" in urls[1] and "id_below=7" in urls[2]
    assert all("order_by=id" in u and "order=desc" in u for u in urls)


def test_iter_observations_stops_at_max_pages_and_caps_per_page(tmp_path):
    ft = FakeTime()
    api = FakeAPI([lambda url: (200, {}, _page(range(1000, 800, -1)))] * 2)
    c = _client(tmp_path, api, ft)
    got = list(c.iter_observations({"per_page": 500}, max_pages=2))
    assert len(got) == 400
    assert all("per_page=200" in u for u, _ in api.calls)


@pytest.mark.parametrize("damage", [
    lambda text: text[:20],          # cut off mid-write by an older version
    lambda text: "",                 # empty file
    lambda text: json.dumps({"url": "x"}),  # valid JSON, no body
])
def test_unreadable_cache_file_is_fetched_again(tmp_path, damage):
    ft = FakeTime()
    api = FakeAPI([(200, {}, {"total_results": 7}), (200, {}, {"total_results": 8})])
    c = _client(tmp_path, api, ft)
    c.get("observations", {"id": 5})
    (cf,) = (tmp_path / "api").iterdir()
    cf.write_text(damage(cf.read_text()))
    c2 = _client(tmp_path, api, ft)
    assert c2.get("observations", {"id": 5}) == {"total_results": 8}
    assert len(api.calls) == 2 and c2.cache_hits == 0
    # the bad file was replaced by a good one
    assert json.loads(cf.read_text())["body"] == {"total_results": 8}


def test_a_write_cut_off_midway_leaves_no_cache_file(tmp_path, monkeypatch):
    ft = FakeTime()
    api = FakeAPI([(200, {}, {"ok": 1}), (200, {}, {"ok": 2})])
    c = _client(tmp_path, api, ft)

    real_replace = client_mod.os.replace

    def interrupted(src, dst):
        if Path(dst).parent.name == "api":
            raise KeyboardInterrupt  # Ctrl-C between writing the answer and renaming it
        real_replace(src, dst)

    monkeypatch.setattr(client_mod.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        c.get("x")
    assert len(api.calls) == 1
    # no half-written cache file and no temp file left behind
    assert list((tmp_path / "api").iterdir()) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["api", "usage.json"]
    monkeypatch.undo()
    assert c.get("x") == {"ok": 2}  # the rerun simply fetches it again
    assert len(list((tmp_path / "api").iterdir())) == 1


def test_usage_file_is_replaced_whole(tmp_path, monkeypatch):
    ft = FakeTime()
    api = FakeAPI([(200, {}, {"i": i}) for i in range(2)])
    c = _client(tmp_path, api, ft)
    c.get("x", {"i": 0})
    assert c.used_today() == 1
    real_replace = client_mod.os.replace

    def interrupted(src, dst):
        if Path(dst).name == "usage.json":
            raise KeyboardInterrupt  # Ctrl-C while the new count is being saved
        real_replace(src, dst)

    monkeypatch.setattr(client_mod.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        c.get("x", {"i": 1})
    # the old count is still there and readable, and no temp file is left
    assert json.loads((tmp_path / "usage.json").read_text())["requests"] == 1
    assert c.used_today() == 1
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
