"""One command for the whole measurement, so it runs the same way every time.

`eval OUT_DIR` runs, in order:

1. census: flag counts and checks on the newest uploads (base rates only);
2. q2: a near-duplicate sample from the dev upload window, spread over
   every 3rd day, one photo per observation and at most 5 per account;
   then distractors: a few photos of each sample photo's taxon from other
   accounts, uploaded in the same window (the hard case: same species,
   different picture); then `dups` (real duplicates in the sample) and
   `bench` (the finder measured on the sample, with the distractors, and
   false links counted per pair of photos of the same taxon);
3. q3: photos uploaded before 2022 (presumed real), spread over every 30th
   day with the same caps, then `aibench` (the detector's false positives).

The windows and caps are fixed here, not options: changing them is a code
change with a date, not something a rerun can drift into. Only the sizes
(pages and photo counts) can be set, because they depend on how much the
census says there is.

Each sample (and the distractors) goes into its own empty folder: the caps count what one run
takes, and `bench` / `aibench` read the whole folder, so photos left by
another search would break the "at most 5 per account" promise. A rerun
into the same OUT_DIR with the same settings (and the same --cache) picks
the same photos, so an interrupted run can simply be started again. A
folder holding only hidden files (a Finder .DS_Store, say) counts as empty.
"""

from __future__ import annotations

import math
from datetime import date

SETTINGS_FILE = "eval-settings.json"

# Upload windows (created_d1 .. created_d2) and how each is sampled.
Q2 = {"created_d1": "2026-09-01", "created_d2": "2026-10-31", "every_days": 3,
      "per_account": 5, "per_observation": 1}
Q3 = {"created_d1": "2019-01-01", "created_d2": "2021-12-31", "every_days": 30,
      "per_account": 5, "per_observation": 1}

# Same-taxon distractors for q2: from other accounts, same upload window as Q2.
DISTRACTORS = {"per_account": 5, "max_per_taxon": 20}

DEFAULTS = {"census_pages": 50, "pages_per_day": 2, "q2_photos": 500, "q3_photos": 520, "q2_distractors": 2000}


def _days(window: dict) -> int:
    first, last = date.fromisoformat(window["created_d1"]), date.fromisoformat(window["created_d2"])
    return len(range(0, (last - first).days + 1, window["every_days"]))


def per_day(window: dict, photos: int) -> int:
    """Photos per sampled day so the window can give `photos` in all."""
    return math.ceil(photos / _days(window))


def distractors_per_taxon(photos: int, distractors: int) -> int:
    """Photos per taxon so `distractors` can be reached even if every sample photo is a different taxon."""
    return min(DISTRACTORS["max_per_taxon"], math.ceil(distractors / photos))


def settings(census_pages: int, pages_per_day: int, q2_photos: int, q3_photos: int,
             q2_distractors: int = DEFAULTS["q2_distractors"]) -> dict:
    """Everything that decides which photos land in OUT_DIR, as saved in SETTINGS_FILE.

    --skip-ai isn't in it: it changes which steps run, not which photos are
    taken, so a run made with it can be finished later without it.
    """
    return {"census_pages": census_pages, "pages_per_day": pages_per_day,
            "q2": dict(Q2, photos=q2_photos, per_day=per_day(Q2, q2_photos)),
            "q2_distractors": dict(DISTRACTORS, photos=q2_distractors,
                                   per_taxon=distractors_per_taxon(q2_photos, q2_distractors)),
            "q3": dict(Q3, photos=q3_photos, per_day=per_day(Q3, q3_photos))}


def _photos_args(folder: str, cache: str, s: dict, pages: int, daily_cap: int) -> list[str]:
    return ["photos", folder, "--cache", cache, "--daily-cap", str(daily_cap),
            "--created-d1", s["created_d1"], "--created-d2", s["created_d2"],
            "--every-days", str(s["every_days"]), "--pages", str(pages), "--per-day", str(s["per_day"]),
            "--per-account", str(s["per_account"]), "--per-observation", str(s["per_observation"]),
            "--max-photos", str(s["photos"])]


def steps(out: str, cache: str, s: dict, daily_cap: int, skip_ai: bool = False) -> list[tuple[str, list[str]]]:
    """(label, argv) for each step, in the order they run."""
    q2, q2d, q3 = f"{out}/q2", f"{out}/q2-distractors", f"{out}/q3"
    d = s["q2_distractors"]
    plan = [
        ("census", ["census", "--cache", cache, "--daily-cap", str(daily_cap), "--pages", str(s["census_pages"]),
                    "--out", f"{out}/census.json"]),
        ("q2 photos", _photos_args(q2, cache, s["q2"], s["pages_per_day"], daily_cap)),
        ("q2 distractors", ["distractors", q2, q2d, "--cache", cache, "--daily-cap", str(daily_cap),
                            "--created-d1", s["q2"]["created_d1"], "--created-d2", s["q2"]["created_d2"],
                            "--per-taxon", str(d["per_taxon"]), "--per-account", str(d["per_account"]),
                            "--max-photos", str(d["photos"])]),
        ("q2 dups", ["dups", q2]),
        ("q2 bench", ["bench", q2, "--distractors", q2d, "--taxa", f"{q2d}/taxa.csv"]),
        ("q3 photos", _photos_args(q3, cache, s["q3"], s["pages_per_day"], daily_cap)),
    ]
    if not skip_ai:
        plan.append(("q3 aibench", ["aibench", q3]))
    return plan
