"""The eval command end to end, on a fake API, a fake photo host and a fake detector."""

import io
import json
from collections import Counter
from urllib.parse import parse_qsl, urlsplit

import pytest

from inatcheck import cli
from inatcheck.aiscore import Detector, MissingExtras
from inatcheck.client import INatClient
from inatcheck.evalrun import Q2, Q3, SETTINGS_FILE, distractors_per_taxon, per_day, settings, steps
from inatcheck.photos import MediaFetcher
from fixtures import synthetic_photo

BUCKET = "https://inaturalist-open-data.s3.amazonaws.com/photos/{}/square.jpg"
FLAGGED = "https://www.inaturalist.org/assets/copyright-infringement-square.png"


class FakeTime:
    def __init__(self):
        self.t = 1_766_534_400.0

    def clock(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _photo(pid, url=None, flags=()):
    return {"id": pid, "license_code": "cc-by", "url": url or BUCKET.format(pid), "flags": list(flags),
            "original_dimensions": {"width": 2048, "height": 1536}}


def fake_api(calls):
    """Each sampled upload day has 4 observations of 2 photos from 2 accounts; the census
    (no upload day) gets 3 observations, one with an open copyright flag. Looked up by id,
    even observation ids are taxon 500 and odd ones taxon 501; a taxon search over the q2
    window gives 6 observations of that taxon from 6 other accounts."""
    def api(url, headers, timeout):
        calls.append(url)
        q = dict(parse_qsl(urlsplit(url).query))
        if "id" in q:
            rows = [{"id": int(i), "taxon": {"id": 500 + int(i) % 2, "rank": "species"}} for i in q["id"].split(",")]
            return 200, {}, json.dumps({"results": rows}).encode()
        if "taxon_id" in q:
            assert (q["created_d1"], q["created_d2"]) == ("2026-09-01", "2026-10-31")
            base = int(q["taxon_id"]) * 100
            below = int(q.get("id_below", base + 6))
            ids = [i for i in range(base + 5, base - 1, -1) if i < below][:int(q["per_page"])]
            rows = [{"id": i, "user": {"id": 50 + i % 100}, "photos": [_photo(i * 10)]} for i in ids]
            return 200, {}, json.dumps({"results": rows}).encode()
        if "created_d1" not in q:
            rows = [{"id": 3, "user": {"id": 9}, "photos": [_photo(31)]},
                    {"id": 2, "user": {"id": 9}, "photos": [_photo(21, FLAGGED, [
                        {"flag": "copyright infringement", "resolved": False}])]},
                    {"id": 1, "user": {"id": 8}, "photos": [_photo(11)]}]
            return 200, {}, json.dumps({"results": rows}).encode()
        assert q["created_d2"] == q["created_d1"]
        base = int(q["created_d1"].replace("-", "")) * 10
        below = int(q.get("id_below", base + 4))
        ids = [i for i in range(base + 3, base - 1, -1) if i < below][:int(q["per_page"])]
        rows = [{"id": i, "user": {"id": i % 2}, "photos": [_photo(i * 10), _photo(i * 10 + 1)]} for i in ids]
        return 200, {}, json.dumps({"results": rows}).encode()
    return api


class FakeCDN:
    def __init__(self):
        self.calls = []

    def __call__(self, url, headers, timeout):
        self.calls.append(url)
        pid = int(url.split("/photos/")[1].split("/")[0])
        buf = io.BytesIO()
        synthetic_photo(pid % 997, (64, 48)).save(buf, "JPEG", quality=90)
        return 200, {}, buf.getvalue()


def _wire(monkeypatch, detector=None, **fetcher_kw):
    ft, api_calls, cdn, made = FakeTime(), [], FakeCDN(), []
    monkeypatch.setattr(cli, "make_client", lambda **kw: INatClient(transport=fake_api(api_calls), clock=ft.clock,
                                                                    sleep=ft.sleep, **kw))
    monkeypatch.setattr(cli, "make_fetcher", lambda **kw: MediaFetcher(transport=cdn, clock=ft.clock, sleep=ft.sleep,
                                                                       **dict(kw, **fetcher_kw)))

    def make_detector(**kw):
        made.append(kw)
        classify = detector or (lambda img: [{"label": "artificial", "score": 0.1},
                                             {"label": "human", "score": 0.9}])
        return Detector(classify=classify, **kw)

    monkeypatch.setattr(cli, "make_detector", make_detector)
    return api_calls, cdn, made


def _photos(folder):
    return sorted(p for p in folder.rglob("*.jpg"))


SMALL = ["--census-pages", "1", "--pages-per-day", "1", "--q2-photos", "6", "--q3-photos", "4",
         "--q2-distractors", "12"]


# --- the plan -----------------------------------------------------------------

def test_the_plan_is_the_preregistered_one():
    s = settings(50, 2, 500, 520, 2000)
    assert s == settings(50, 2, 500, 520)  # 2000 distractors is the default
    assert (Q2["created_d1"], Q2["created_d2"], Q2["every_days"]) == ("2026-09-01", "2026-10-31", 3)
    assert (Q3["created_d1"], Q3["created_d2"], Q3["every_days"]) == ("2019-01-01", "2021-12-31", 30)
    assert per_day(Q2, 500) == 24  # 21 sampled days
    assert per_day(Q3, 520) == 15  # 37 sampled days
    assert per_day(Q2, 1) == 1
    assert distractors_per_taxon(500, 2000) == 4
    assert distractors_per_taxon(500, 2001) == 5  # rounded up
    assert distractors_per_taxon(10, 2000) == 20  # never more than the pre-registered 20
    plan = dict(steps("out", "cache", s, 8000))
    assert list(plan) == ["census", "q2 photos", "q2 distractors", "q2 dups", "q2 bench", "q3 photos",
                          "q3 aibench"]
    q2 = plan["q2 photos"]
    assert q2[:2] == ["photos", "out/q2"]
    flags = dict(zip(q2[2::2], q2[3::2]))
    assert flags == {"--cache": "cache", "--daily-cap": "8000", "--created-d1": "2026-09-01",
                     "--created-d2": "2026-10-31", "--every-days": "3", "--pages": "2", "--per-day": "24",
                     "--per-account": "5", "--per-observation": "1", "--max-photos": "500"}
    assert plan["census"] == ["census", "--cache", "cache", "--daily-cap", "8000", "--pages", "50",
                              "--out", "out/census.json"]
    qd = plan["q2 distractors"]
    assert qd[:3] == ["distractors", "out/q2", "out/q2-distractors"]
    assert dict(zip(qd[3::2], qd[4::2])) == {"--cache": "cache", "--daily-cap": "8000", "--created-d1": "2026-09-01",
                                             "--created-d2": "2026-10-31", "--per-taxon": "4",
                                             "--per-account": "5", "--max-photos": "2000"}
    assert plan["q2 bench"] == ["bench", "out/q2", "--distractors", "out/q2-distractors",
                                "--taxa", "out/q2-distractors/taxa.csv"]
    assert plan["q2 dups"] == ["dups", "out/q2"]  # real duplicates in the sample itself
    assert plan["q3 aibench"] == ["aibench", "out/q3"]
    assert "q3 aibench" not in dict(steps("out", "cache", s, 8000, skip_ai=True))
    assert "skip_ai" not in s  # which steps run isn't part of which photos are taken


# --- running it -----------------------------------------------------------------

def test_eval_runs_every_step_into_a_new_folder(tmp_path, monkeypatch, capsys):
    api_calls, cdn, made = _wire(monkeypatch)
    out = tmp_path / "run1"
    assert cli.main(["eval", str(out), "--cache", str(tmp_path / "c"), *SMALL]) == 0
    text = capsys.readouterr().out
    assert text.startswith(f"inatcheck eval 0.11.2 (new run into {out})\n")
    assert ("q2: uploaded 2026-09-01..2026-10-31, every 3 days, <= 1 per day, <= 1 per observation, "
            "<= 5 per account, up to 6 photos") in text
    assert ("q2 distractors: same taxon as a q2 photo, same upload window, other accounts, <= 2 per taxon, "
            "<= 5 per account, up to 12 photos") in text
    for label in ("census", "q2 photos", "q2 distractors", "q2 dups", "q2 bench", "q3 photos", "q3 aibench"):
        assert f"\n== {label}: inatcheck " in text, label
    assert ("steps: census 0, q2 photos 0, q2 distractors 0, q2 dups 0, q2 bench 0, q3 photos 0, q3 aibench 0\n"
            "complete\n") in text
    # each step's own summary is in the output
    assert "copyright infringement: 1 unresolved / 0 resolved" in text
    assert "inatcheck bench (phash" in text and "inatcheck aibench (Organika/sdxl-detector" in text
    q2, q3 = _photos(out / "q2"), _photos(out / "q3")
    assert len(q2) == 6 and len(q3) == 4
    for folder in (q2, q3):  # caps: one photo per observation (photo ids are obs*10 + 0/1)
        obs = Counter(int(p.stem) // 10 for p in folder)
        assert max(obs.values()) == 1
        assert max(Counter(p.parent.name for p in folder).values()) <= 5
    assert {p.stem[:4] for p in q2} == {"2026"} and {p.stem[:4] for p in q3} == {"2019"}
    assert json.loads((out / "census.json").read_text())["observations"] == 3
    assert json.loads((out / SETTINGS_FILE).read_text()) == settings(1, 1, 6, 4, 12)
    # 2 taxa among the q2 photos, 2 distractors each, none from a q2 account; bench used them
    qd = _photos(out / "q2-distractors")
    assert len(qd) == 4 and not {p.parent.name for p in qd} & {p.parent.name for p in q2}
    assert "taxa: 2 (species 2, other ranks 0)" in text and "distractors: 4 photos into" in text
    assert "originals: 6 (from 2 accounts), distractors: 4, unreadable: 0" in text
    # bench counted pairs within each taxon: (q2 photos of it + its 2 distractors) choose 2, summed
    assert "\nsame taxon: " in text and "  photos with a taxon: 10 of 10, taxa: 2" in text
    assert len(made) == 1  # one detector, for aibench


def test_the_same_command_again_continues_and_downloads_nothing_new(tmp_path, monkeypatch, capsys):
    api_calls, cdn, _ = _wire(monkeypatch)
    out, args = tmp_path / "run", ["eval", str(tmp_path / "run"), "--cache", str(tmp_path / "c"), *SMALL]
    assert cli.main(args) == 0
    before, n_cdn, n_api = _photos(out), len(cdn.calls), len(api_calls)
    capsys.readouterr()
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert text.startswith(f"inatcheck eval 0.11.2 (continuing the run in {out})\n")
    assert _photos(out) == before and len(cdn.calls) == n_cdn and len(api_calls) == n_api
    assert "complete\n" in text


def test_a_folder_filled_with_other_settings_is_refused(tmp_path, monkeypatch, capsys):
    api_calls, cdn, _ = _wire(monkeypatch)
    out = tmp_path / "run"
    assert cli.main(["eval", str(out), "--cache", str(tmp_path / "c"), *SMALL]) == 0
    before, n_cdn, n_api = _photos(out), len(cdn.calls), len(api_calls)
    capsys.readouterr()
    other = [a if a != "6" else "8" for a in SMALL]  # --q2-photos 8
    assert cli.main(["eval", str(out), "--cache", str(tmp_path / "c"), *other]) == 2
    out_text, err = capsys.readouterr()
    assert out_text == "" and "isn't empty (different settings)" in err
    assert _photos(out) == before and len(cdn.calls) == n_cdn and len(api_calls) == n_api


@pytest.mark.parametrize("junk", ["photo", "bad settings"])
def test_a_folder_not_filled_by_eval_is_refused(tmp_path, monkeypatch, capsys, junk):
    api_calls, cdn, _ = _wire(monkeypatch)
    out = tmp_path / "photos"
    (out / "1").mkdir(parents=True)
    if junk == "photo":
        synthetic_photo(1).save(out / "1" / "5.jpg")  # an earlier `photos` run's folder
    else:
        (out / SETTINGS_FILE).write_text("{not json")
    assert cli.main(["eval", str(out), "--cache", str(tmp_path / "c"), *SMALL]) == 2
    assert "no eval settings in it" in capsys.readouterr().err
    assert api_calls == [] and cdn.calls == [] and not (out / "q2").exists()


def test_an_empty_folder_is_fine(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch)
    (tmp_path / "run").mkdir()
    assert cli.main(["eval", str(tmp_path / "run"), "--cache", str(tmp_path / "c"), *SMALL]) == 0
    assert "(new run into" in capsys.readouterr().out


def test_skip_ai_downloads_q3_but_never_loads_a_detector(tmp_path, monkeypatch, capsys):
    _, _, made = _wire(monkeypatch)
    out = tmp_path / "run"
    assert cli.main(["eval", str(out), "--cache", str(tmp_path / "c"), *SMALL, "--skip-ai"]) == 0
    text = capsys.readouterr().out
    assert "aibench" not in text and len(_photos(out / "q3")) == 4 and made == []
    assert text.rstrip().endswith("steps: census 0, q2 photos 0, q2 distractors 0, q2 dups 0, q2 bench 0, "
                                  "q3 photos 0\ncomplete")


def test_a_skip_ai_run_can_be_finished_with_the_detector_without_new_downloads(tmp_path, monkeypatch, capsys):
    api_calls, cdn, made = _wire(monkeypatch)
    args = ["eval", str(tmp_path / "run"), "--cache", str(tmp_path / "c"), *SMALL]
    assert cli.main([*args, "--skip-ai"]) == 0
    n_cdn, n_api = len(cdn.calls), len(api_calls)
    capsys.readouterr()
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "(continuing the run in" in text and "q3 aibench 0\ncomplete\n" in text
    assert "photos: 4 (from 1 accounts), unreadable: 0" in text  # aibench scored the q3 photos already there
    assert len(cdn.calls) == n_cdn and len(api_calls) == n_api and len(made) == 1


def test_a_folder_with_only_hidden_files_counts_as_empty(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch)
    out = tmp_path / "run"
    out.mkdir()
    (out / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
    (out / "._run").write_bytes(b"\x00\x05\x16\x07")  # what a Mac leaves on a USB or network drive
    assert cli.main(["eval", str(out), "--cache", str(tmp_path / "c"), *SMALL]) == 0
    assert "(new run into" in capsys.readouterr().out
    assert (out / SETTINGS_FILE).exists() and (out / ".DS_Store").exists()


def test_a_stopped_step_and_a_failed_one_say_to_run_it_again(tmp_path, monkeypatch, capsys):
    # The photo-data cap stops q2 after one photo, the distractors and q3 before any, so aibench
    # finds no q3 folder and fails: running the same command again (next hour) fixes all of them.
    _wire(monkeypatch, hourly_bytes=1)
    rc = cli.main(["eval", str(tmp_path / "run"), "--cache", str(tmp_path / "c"), *SMALL])
    out = capsys.readouterr().out
    assert rc == 3
    assert "q2 photos 3, q2 distractors 3, q2 dups 0, q2 bench 0, q3 photos 3, q3 aibench 2\n" in out
    assert "not complete (q2 photos, q2 distractors, q3 photos, q3 aibench): run the same command again" in out


def test_a_step_that_fails_doesnt_stop_the_others(tmp_path, monkeypatch, capsys):
    def no_extras(img):
        raise MissingExtras("the AI-image score needs extra packages: pip install -r requirements-ai.txt")

    _wire(monkeypatch, detector=no_extras)
    rc = cli.main(["eval", str(tmp_path / "run"), "--cache", str(tmp_path / "c"), *SMALL])
    out, err = capsys.readouterr()
    assert rc == 2 and "requirements-ai.txt" in err
    assert "q3 photos 0, q3 aibench 2\nnot complete (q3 aibench): see that step's message above" in out


def test_a_step_that_stops_early_says_to_run_it_again(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch, hourly_bytes=1)  # the photo-data cap is hit after the first photo
    rc = cli.main(["eval", str(tmp_path / "run"), "--cache", str(tmp_path / "c"), *SMALL, "--skip-ai"])
    out = capsys.readouterr().out
    assert rc == 3
    assert "steps: census 0, q2 photos 3, q2 distractors 3, q2 dups 0, q2 bench 0, q3 photos 3" in out
    assert ("not complete (q2 photos, q2 distractors, q3 photos): run the same command again, same --cache, "
            "to continue") in out


@pytest.mark.parametrize("flag", ["--census-pages", "--pages-per-day", "--q2-photos", "--q3-photos",
                                  "--q2-distractors"])
def test_sizes_below_1_exit_2_before_anything(tmp_path, monkeypatch, capsys, flag):
    api_calls, cdn, _ = _wire(monkeypatch)
    assert cli.main(["eval", str(tmp_path / "run"), "--cache", str(tmp_path / "c"), flag, "0"]) == 2
    assert f"{flag} must be 1 or more" in capsys.readouterr().err
    assert api_calls == [] and not (tmp_path / "run").exists()


def test_a_file_where_the_folder_should_be(tmp_path, monkeypatch, capsys):
    _wire(monkeypatch)
    (tmp_path / "run").write_text("x")
    assert cli.main(["eval", str(tmp_path / "run"), "--cache", str(tmp_path / "c")]) == 2
    assert "not a folder" in capsys.readouterr().err
