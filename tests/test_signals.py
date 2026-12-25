"""Signals on hand-made objects shaped like /v1/observations (not real data)."""

import pytest

from inatcheck.signals import (AI_SIZES, FEW_OBSERVATIONS, NEW_ACCOUNT_DAYS, SMALL_LONG_SIDE,
                               ai_size, few_observations, new_account, photo_reasons, small_photo)

PLACEHOLDER = "https://www.inaturalist.org/assets/artificially-generated-content-square.png"


def photo(w=2048, h=1536, url="https://inaturalist-open-data.s3.amazonaws.com/photos/1/square.jpg"):
    return {"id": 1, "url": url, "original_dimensions": {"width": w, "height": h}, "flags": []}


def obs(created="2026-12-10T09:00:00-08:00", joined="2019-04-02T17:30:00+00:00", n_obs=812):
    return {"id": 9, "created_at": created, "observed_on": "2026-12-09",
            "user": {"id": 3, "login": "u3", "created_at": joined, "observations_count": n_obs}}


def codes(o, p):
    return [r.code for r in photo_reasons(o, p)]


def test_an_ordinary_photo_from_an_established_account_has_no_reasons():
    assert codes(obs(), photo()) == []


@pytest.mark.parametrize("w,h", [(1024, 1024), (1792, 1024), (1024, 1792), (832, 1216), (1536, 1024)])
def test_generator_sizes_fire_in_either_orientation(w, h):
    r = ai_size(obs(), photo(w, h))
    assert r.code == "ai_size" and f"{w}x{h}" in r.text


@pytest.mark.parametrize("w,h", [(2048, 1536), (2048, 1365), (1024, 768), (1023, 1024), (2048, 2048)])
def test_camera_like_sizes_do_not(w, h):
    assert ai_size(obs(), photo(w, h)) is None


def test_size_list_has_no_duplicates_across_orientations():
    assert not any((h, w) in AI_SIZES for (w, h) in AI_SIZES if w != h)


def test_hidden_photos_still_get_size_reasons():
    # The API swaps the URL of a photo with an open AI flag but keeps its size.
    assert codes(obs(), photo(1024, 1024, url=PLACEHOLDER)) == ["ai_size"]


def test_small_photo_threshold():
    assert small_photo(obs(), photo(SMALL_LONG_SIDE - 1, 400)).code == "small_photo"
    assert small_photo(obs(), photo(400, SMALL_LONG_SIDE - 1)) is not None
    assert small_photo(obs(), photo(SMALL_LONG_SIDE, 600)) is None


def test_missing_size_means_no_size_reasons():
    p = photo()
    p["original_dimensions"] = None
    assert ai_size(obs(), p) is None and small_photo(obs(), p) is None
    p["original_dimensions"] = {"width": None, "height": None}
    assert ai_size(obs(), p) is None and small_photo(obs(), p) is None


@pytest.mark.parametrize("created,expect", [
    ("2026-12-01T20:00:00Z", "Uploaded less than a day after the account was created."),
    ("2026-12-02T19:00:00Z", "Uploaded 1 day after the account was created."),
    ("2026-12-07T21:00:00Z", "Uploaded 6 days after the account was created."),
    ("2026-12-08T19:00:01Z", None),          # just past a week
    ("2026-11-30T12:00:00Z", None),          # before the account existed: bad data, not a reason
])
def test_new_account(created, expect):
    r = new_account(obs(created=created, joined="2026-12-01T19:00:00Z"), photo())
    assert (r.text if r else None) == expect


@pytest.mark.parametrize("created,expect", [
    # 13:00 at UTC-8 on the 8th is 21:00 UTC: 7 days 2 hours after joining, so no
    # reason. Read without the offset it would be 6 days 18 hours and fire.
    ("2026-12-08T13:00:00-08:00", None),
    # 12:00 at UTC-8 on the 1st is 20:00 UTC: 1 hour after joining, so it fires.
    # Read without the offset it would be 7 hours before the account existed.
    ("2026-12-01T12:00:00-08:00", "Uploaded less than a day after the account was created."),
])
def test_new_account_compares_across_time_zones(created, expect):
    r = new_account(obs(created=created, joined="2026-12-01T19:00:00Z"), photo())
    assert (r.text if r else None) == expect


def test_new_account_exactly_a_week_is_not_new():
    assert NEW_ACCOUNT_DAYS == 7
    joined = "2026-12-01T19:00:00Z"
    assert new_account(obs(created="2026-12-08T19:00:00Z", joined=joined), photo()) is None
    assert new_account(obs(created="2026-12-08T18:59:59Z", joined=joined), photo()) is not None


@pytest.mark.parametrize("o", [
    obs(joined=None), obs(created=None), obs(joined="not a date"),
    obs(joined="2026-12-01T19:00:00"),  # no time zone
    {"id": 1},
])
def test_new_account_needs_both_dates(o):
    assert new_account(o, photo()) is None


def test_few_observations():
    assert few_observations(obs(n_obs=1), photo()).text == "The account has only 1 observation."
    assert few_observations(obs(n_obs=FEW_OBSERVATIONS), photo()).text.endswith(f"{FEW_OBSERVATIONS} observations.")
    assert few_observations(obs(n_obs=FEW_OBSERVATIONS + 1), photo()) is None
    assert few_observations(obs(n_obs=None), photo()) is None
    assert few_observations({"id": 1}, photo()) is None


def test_reasons_come_in_a_fixed_order():
    o = obs(created="2026-12-01T20:00:00Z", joined="2026-12-01T19:00:00Z", n_obs=2)
    assert codes(o, photo(512, 512)) == ["ai_size", "small_photo", "new_account", "few_observations"]
