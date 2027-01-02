"""Command line.

    python -m inatcheck dups PHOTO_DIR [--max-phash N] [--max-dhash N] [--json]
    python -m inatcheck census [--cache DIR] [--pages N] [filters] [--out FILE] [--json]
    python -m inatcheck aiscore PHOTO_DIR [--model ID] [--revision REV] [--threshold X] [--json]
    python -m inatcheck photos PHOTO_DIR [--cache DIR] [--pages N] [filters] [--size S] [--max-photos N]
                               [--every-days N [--per-day N]] [--per-account N] [--per-observation N]
    python -m inatcheck distractors PHOTO_DIR OUT_DIR [--cache DIR] [--per-taxon N] [--per-account N]
                                    [--created-d1 D] [--created-d2 D] [--max-photos N]
    python -m inatcheck bench PHOTO_DIR [--distractors DIR] [--max-phash N] [--max-dhash N] [--json]
    python -m inatcheck aibench PHOTO_DIR [--model ID] [--revision REV] [--threshold X] [--crop F] [--json]
    python -m inatcheck eval OUT_DIR [--cache DIR] [--census-pages N] [--pages-per-day N]
                             [--q2-photos N] [--q3-photos N] [--q2-distractors N] [--skip-ai]

dups: near-duplicate photos in a local folder. PHOTO_DIR holds one
sub-folder per account, each with that account's photos
(PHOTO_DIR/<account>/<photo>.jpg). Photos directly in PHOTO_DIR count as
account "-". Nothing is fetched or sent anywhere.

census: reads observations from the public iNaturalist API (read-only, at
most 1 request per second, answers cached in --cache) and counts the photo
flags it can see. See inatcheck/census.py.

aiscore: runs an open AI-image detector locally on the photos in a folder
(same layout as dups) and lists the ones it rates as likely AI-generated.
Needs the extras in requirements-ai.txt. See inatcheck/aiscore.py.

photos: downloads the visible, CC-licensed photos of the observations a
search returns into PHOTO_DIR/<account id>/<photo id>.jpg, for dups and
aiscore (read-only, polite, capped), and lists each one with its licence and
author in PHOTO_DIR/attribution.csv. --every-days N spreads the sample over
the upload window (every Nth day, newest photos of each day), --per-day caps
each day. --per-account and --per-observation cap how many photos one
account or one observation gives, so a few prolific accounts can't fill
the sample. See inatcheck/photos.py.

distractors: for a folder made by photos, downloads a few photos of the
same taxa from other accounts into OUT_DIR (same layout, own
attribution.csv), the hard case for bench --distractors. See
inatcheck/distractors.py.

bench: measures the near-duplicate finder on the photos in a folder: edits
each one the ways copies usually are and counts how often the copy is found
again, and how often different photos are joined. See inatcheck/bench.py.

aibench: measures the AI-image detector on a folder of photos known to be
real: how many it rates as likely AI, whole and as a centre crop. See
inatcheck/aibench.py.

eval: runs census, then the two fixed photo samples with distractors, dups,
bench and aibench, into a new OUT_DIR, and prints every step's summary. See
inatcheck/evalrun.py.
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from . import __version__
from .aibench import DEFAULT_KEEP, AIBench
from .aibench import format_result as format_aibench
from .aiscore import (DEFAULT_MODEL, DEFAULT_THRESHOLD, Detector, MissingExtras, ModelLoadError,
                      UnknownLabels)
from .bench import Bench, format_result
from .census import format_summary, summarize, to_json
from .distractors import TAXA_FILE, group_by_taxon, lookup_taxa, read_originals, read_taxa, write_taxa
from .evalrun import DEFAULTS as EVAL_DEFAULTS
from .evalrun import SETTINGS_FILE, settings, steps
from .client import DEFAULT_DAILY_CAP, APIError, BudgetExceeded, INatClient
from .hashing import hashes, mirror_hashes, to_hex
from .index import DEFAULT_MAX_DHASH, DEFAULT_MAX_PHASH, NearDupIndex
from .photos import (ATTRIBUTION_FILE, SIZES, MediaBudgetExceeded, MediaFetcher, PhotoUnavailable,
                     attribution_row, photo_path, photo_url, skip_reason, update_attribution)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}


def iter_photos(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXT:
            rel = path.relative_to(root)
            account = rel.parts[0] if len(rel.parts) > 1 else "-"
            yield account, rel.as_posix(), path


def open_image(path: Path) -> Image.Image:
    """Open and decode a photo; raises for files that aren't readable images."""
    img = Image.open(path)
    try:
        img.load()
    except BaseException:
        img.close()
        raise
    return img


def build_index(root: Path, max_phash: int, max_dhash: int) -> tuple[NearDupIndex, list[str]]:
    index = NearDupIndex(max_phash=max_phash, max_dhash=max_dhash)
    skipped = []
    for account, photo_id, path in iter_photos(root):
        try:
            with Image.open(path) as img:
                h, m = hashes(img), mirror_hashes(img)
        except (UnidentifiedImageError, OSError):
            skipped.append(photo_id)
            continue
        index.add(photo_id, account, h["phash"], h["dhash"], mirror=(m["phash"], m["dhash"]))
    return index, skipped


def cmd_dups(args: argparse.Namespace) -> int:
    root = Path(args.photo_dir)
    if not root.is_dir():
        print(f"not a folder: {root}", file=sys.stderr)
        return 2
    index, skipped = build_index(root, args.max_phash, args.max_dhash)
    groups = index.groups()
    if args.json:
        by_id = {r.photo_id: r for r in index.records}
        print(json.dumps({
            "photos": len(index.records),
            "skipped": skipped,
            "thresholds": {"phash": args.max_phash, "dhash": args.max_dhash},
            "groups": [{
                "cross_account": g.cross_account,
                "max_phash": g.max_phash,
                "max_dhash": g.max_dhash,
                "photos": [{"id": pid, "account": acc,
                            "phash": to_hex(by_id[pid].phash),
                            "dhash": to_hex(by_id[pid].dhash)}
                           for pid, acc in zip(g.photo_ids, g.accounts)],
            } for g in groups],
        }, indent=2))
        return 0
    cross = [g for g in groups if g.cross_account]
    print(f"{len(index.records)} photos, {len(groups)} near-duplicate groups, "
          f"{len(cross)} across accounts (phash <= {args.max_phash}, dhash <= {args.max_dhash})")
    for g in groups:
        tag = "ACROSS ACCOUNTS" if g.cross_account else "same account"
        print(f"\n[{tag}] {len(g.photo_ids)} photos, worst linked pair phash {g.max_phash} / dhash {g.max_dhash}")
        for pid, acc in zip(g.photo_ids, g.accounts):
            print(f"  {acc:20s} {pid}")
    if skipped:
        print(f"\nskipped {len(skipped)} unreadable file(s)")
    return 0


def cmd_aiscore(args: argparse.Namespace) -> int:
    root = Path(args.photo_dir)
    if not root.is_dir():
        print(f"not a folder: {root}", file=sys.stderr)
        return 2
    detector = make_detector(model=args.model, revision=args.revision, threshold=args.threshold)
    rows, skipped = [], []
    try:
        detector.load()  # once, before any photo: a bad model id is an error, not "unreadable files"
        for account, photo_id, path in iter_photos(root):
            try:
                img = open_image(path)
            except (UnidentifiedImageError, OSError):
                skipped.append(photo_id)
                continue
            with img:
                p = detector.score(img)  # model errors are not caught here
            rows.append({"id": photo_id, "account": account, "ai_probability": p})
    except (MissingExtras, ModelLoadError, UnknownLabels) as e:
        print(str(e), file=sys.stderr)
        return 2
    rows.sort(key=lambda r: (-r["ai_probability"], r["id"]))
    flagged = [r for r in rows if detector.reason(r["ai_probability"])]  # raw score, not rounded
    if args.json:
        shown = [dict(r, ai_probability=round(r["ai_probability"], 4)) for r in rows]
        print(json.dumps({"model": args.model, "revision": args.revision, "threshold": args.threshold,
                          "photos": shown, "skipped": skipped}, indent=2))
        return 0
    print(f"{len(rows)} photos, {len(flagged)} rated likely AI-generated by {args.model}")
    for r in flagged:
        print(f"  {r['account']:20s} {r['id']}")
    if flagged:
        print("\n" + detector.reason(flagged[0]["ai_probability"]).text)
    if skipped:
        print(f"\nskipped {len(skipped)} unreadable file(s)")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    root = Path(args.photo_dir)
    bench = Bench(max_phash=args.max_phash, max_dhash=args.max_dhash)
    sources = [(root, bench.add_original, "")]
    if args.distractors:  # their ids get a prefix so they can't clash with the originals'
        sources.append((Path(args.distractors), bench.add_distractor, "distractor:"))
    for folder, _, _ in sources:
        if not folder.is_dir():
            print(f"not a folder: {folder}", file=sys.stderr)
            return 2
    skipped = []
    for folder, add, prefix in sources:
        for account, photo_id, path in iter_photos(folder):
            try:
                img = open_image(path)
            except (UnidentifiedImageError, OSError):
                skipped.append(prefix + photo_id)
                continue
            with img:
                add(prefix + photo_id, account, img)
    if not bench.originals:
        print(f"no readable photos in {root}", file=sys.stderr)
        return 2
    taxa = None
    if args.taxa:
        try:
            listed = read_taxa(Path(args.taxa))
        except (OSError, ValueError, csv.Error, UnicodeDecodeError) as e:
            print(f"couldn't read --taxa {args.taxa}: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        # keyed like bench's photo ids: originals by path, distractors with their prefix
        taxa = {("distractor:" if folder == "distractors" else "") + file: t for (folder, file), t in listed.items()}
    result = bench.result(taxa=taxa)
    if args.json:
        print(json.dumps(dict(result, skipped=skipped), indent=2))
    else:
        print(format_result(result, skipped=len(skipped)))
    return 0


def cmd_aibench(args: argparse.Namespace) -> int:
    root = Path(args.photo_dir)
    if not root.is_dir():
        print(f"not a folder: {root}", file=sys.stderr)
        return 2
    detector = make_detector(model=args.model, revision=args.revision, threshold=args.threshold)
    try:
        bench = AIBench(detector, keep=args.crop)
    except ValueError as e:
        print(f"--crop: {e}", file=sys.stderr)
        return 2
    skipped = []
    try:
        detector.load()  # once, before any photo: a bad model id is an error, not "unreadable files"
        for account, photo_id, path in iter_photos(root):
            try:
                img = open_image(path)
            except (UnidentifiedImageError, OSError):
                skipped.append(photo_id)
                continue
            with img:
                bench.add(photo_id, account, img)  # model errors are not caught here
    except (MissingExtras, ModelLoadError, UnknownLabels) as e:
        print(str(e), file=sys.stderr)
        return 2
    if not bench.rows:
        print(f"no readable photos in {root}", file=sys.stderr)
        return 2
    result = bench.result()
    if args.json:
        print(json.dumps(dict(result, skipped=skipped), indent=2))
    else:
        print(format_aibench(result, skipped=len(skipped)))
    return 0


make_client = INatClient  # swapped in tests
make_detector = Detector  # swapped in tests
make_fetcher = MediaFetcher  # swapped in tests

# This many photos in a row that can't be had: something is wrong beyond one
# photo (blocked, bucket moved), so stop instead of asking for every other one.
MAX_UNAVAILABLE_IN_A_ROW = 20


CENSUS_FILTERS = {
    "d1": "observed on or after (YYYY-MM-DD)",
    "d2": "observed on or before (YYYY-MM-DD)",
    "created_d1": "uploaded on or after (YYYY-MM-DD)",
    "created_d2": "uploaded on or before (YYYY-MM-DD)",
    "place_id": "iNaturalist place id",
    "taxon_id": "iNaturalist taxon id",
    "user_id": "iNaturalist user id or login",
    "quality_grade": "casual, needs_id or research",
}


def _query(args: argparse.Namespace) -> dict:
    query = {"photos": "true"}
    for name in CENSUS_FILTERS:
        v = getattr(args, name)
        if v is not None:
            query[name] = v
    return query


def sample_days(created_d1: str | None, created_d2: str | None, every: int | None) -> list[str | None]:
    """The upload days to sample: every `every`-th day from created_d1 to created_d2.

    [None] when `every` isn't given (one search over the whole window, as
    before). Taking the newest photos of a whole window gives only its last
    days; a fixed step over the window spreads the sample instead.
    """
    if every is None:
        return [None]
    if every < 1:
        raise ValueError("must be 1 or more")
    if not created_d1 or not created_d2:
        raise ValueError("needs both --created-d1 and --created-d2")
    try:
        first, last = date.fromisoformat(created_d1), date.fromisoformat(created_d2)
    except ValueError:
        raise ValueError(f"dates must be YYYY-MM-DD (got {created_d1!r}, {created_d2!r})") from None
    if first > last:
        raise ValueError(f"--created-d1 {first} is after --created-d2 {last}")
    return [(first + timedelta(days=k)).isoformat() for k in range(0, (last - first).days + 1, every)]


def cmd_photos(args: argparse.Namespace) -> int:
    try:
        days = sample_days(args.created_d1, args.created_d2, args.every_days)
    except ValueError as e:
        print(f"--every-days: {e}", file=sys.stderr)
        return 2
    if args.per_day is not None and (args.every_days is None or args.per_day < 1):
        print("--per-day needs --every-days and must be 1 or more", file=sys.stderr)
        return 2
    for name in ("per_account", "per_observation"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            print(f"--{name.replace('_', '-')} must be 1 or more", file=sys.stderr)
            return 2
    root = Path(args.photo_dir)
    client = make_client(cache_dir=args.cache, daily_cap=args.daily_cap)
    fetcher = make_fetcher(cache_dir=args.cache)
    seen, skipped, stopped, full, in_a_row = 0, Counter(), None, False, 0
    # photos had (saved now or before) per account and per observation, over the whole run
    per_account, per_observation = Counter(), Counter()
    credits = []  # one row per photo in the folder, saved now or before
    per_day = []  # [day, photos had that day (saved now or before)], oldest day first
    try:
        for day in days:
            if len(credits) >= args.max_photos:  # before asking for a day it can't take from
                full = True
                break
            query = dict(_query(args), per_page=args.per_page)
            if day:
                query.update(created_d1=day, created_d2=day)
            per_day.append([day, 0])
            observations = client.iter_observations(query, max_pages=args.pages)
            for o, p in ((o, p) for o in observations for p in o.get("photos") or []):
                if len(credits) >= args.max_photos:  # photos had, like the other caps: a rerun stops in the same place
                    full = True
                    break
                seen += 1
                url = photo_url(p, args.size)
                if url is None:
                    skipped[skip_reason(p) or "other host or url"] += 1
                    continue
                dest = photo_path(root, o, p, url)
                account, obs_id = dest.parent.name, o.get("id")
                if args.per_account is not None and per_account[account] >= args.per_account:
                    skipped["per-account cap"] += 1
                    continue
                if args.per_observation is not None and per_observation[obs_id] >= args.per_observation:
                    skipped["per-observation cap"] += 1
                    continue
                try:
                    if not fetcher.fetch(url, dest):
                        skipped["already downloaded"] += 1
                    credits.append(attribution_row(root, o, p, dest))
                    per_day[-1][1] += 1
                    per_account[account] += 1
                    per_observation[obs_id] += 1
                    in_a_row = 0  # saved now or before: either way the run isn't stuck
                    if args.per_day is not None and per_day[-1][1] >= args.per_day:
                        break  # this day is done (no request for a page it won't use); next day
                except PhotoUnavailable as e:  # this photo only: count it and go on
                    skipped[e.reason] += 1
                    in_a_row += 1
                    if in_a_row >= MAX_UNAVAILABLE_IN_A_ROW:
                        stopped = f"{in_a_row} photos in a row couldn't be downloaded (last: {e.reason}, {e})"
                        break
            if full or stopped:
                break
    except (BudgetExceeded, MediaBudgetExceeded) as e:
        stopped = str(e)
    except (APIError, OSError, http.client.HTTPException) as e:
        stopped = f"{type(e).__name__}: {e}"
    listed = credit_error = None
    if credits:
        try:
            listed = update_attribution(root, credits)
        except (OSError, csv.Error, UnicodeDecodeError) as e:  # never lose the run's summary over it
            credit_error = f"{type(e).__name__}: {e}"
    hour_b, day_b = fetcher.used()
    print(f"photos seen: {seen}, downloaded: {fetcher.downloaded} ({fetcher.bytes_downloaded / 1e6:.1f} MB) "
          f"into {root}")
    if skipped:
        print("not downloaded: " + ", ".join(f"{k} {n}" for k, n in sorted(skipped.items())))
    if days != [None]:
        counts = [n for _, n in per_day]
        cap = f" (--per-day {args.per_day})" if args.per_day is not None else ""
        spread = (f"; photos per day{cap}: min {min(counts)}, max {max(counts)}, days with none {counts.count(0)}"
                  if counts else "")
        print(f"days: {len(per_day)} of {len(days)} searched, every {args.every_days} days from {days[0]} "
              f"to {days[-1]}{spread}")
    if (args.per_account is not None or args.per_observation is not None) and per_account:
        print(f"accounts: {len(per_account)} (most from one: {max(per_account.values())}), "
              f"observations: {len(per_observation)} (most from one: {max(per_observation.values())})")
    print(f"requests: {client.requests_made} new API, {client.cache_hits} API from cache; "
          f"photo data this hour {hour_b / 1e6:.1f} MB, today {day_b / 1e6:.1f} MB (UTC)")
    if listed is not None:
        print(f"credits: {listed} photos listed in {root / ATTRIBUTION_FILE}")
    if credit_error:
        print(f"credits: couldn't update {root / ATTRIBUTION_FILE}, left it as it was ({credit_error})")
    if full:
        print(f"stopped at --max-photos {args.max_photos}")
    if stopped:
        print(f"stopped early: {stopped}")
        return 3
    return 0


def cmd_distractors(args: argparse.Namespace) -> int:
    for name in ("per_taxon", "per_account"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            print(f"--{name.replace('_', '-')} must be 1 or more", file=sys.stderr)
            return 2
    root, out = Path(args.photo_dir), Path(args.out_dir)
    if not (root / ATTRIBUTION_FILE).is_file():
        print(f"needs {root / ATTRIBUTION_FILE} (made by `photos`) to know which observations the photos are from",
              file=sys.stderr)
        return 2
    if out.resolve() == root.resolve() or root.resolve() in out.resolve().parents:
        print("OUT_DIR must be outside PHOTO_DIR: bench reads every photo under PHOTO_DIR as an original",
              file=sys.stderr)
        return 2
    try:
        originals = read_originals(root)
    except (OSError, csv.Error, UnicodeDecodeError) as e:
        print(f"couldn't read {root / ATTRIBUTION_FILE}: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    client = make_client(cache_dir=args.cache, daily_cap=args.daily_cap)
    fetcher = make_fetcher(cache_dir=args.cache)
    out.mkdir(parents=True, exist_ok=True)  # even with nothing to add, so `bench --distractors` can run
    original_obs = {o["observation_id"] for o in originals}
    taxa, groups = {}, {}
    seen, skipped, passed, stopped, full, in_a_row = 0, Counter(), Counter(), None, False, 0
    per_taxon, per_account, credits, taxon_rows = Counter(), Counter(), [], []
    searched = 0
    try:
        taxa = lookup_taxa(client, original_obs)
        groups = group_by_taxon(originals, taxa)
        for taxon, g in groups.items():
            if len(credits) >= args.max_photos:  # before asking for a taxon it can't take from
                full = True
                break
            query = {"photos": "true", "taxon_id": taxon, "per_page": args.per_page}
            for name in ("created_d1", "created_d2"):
                if getattr(args, name):
                    query[name] = getattr(args, name)
            searched += 1
            used_accounts = set()
            for o in client.iter_observations(query, max_pages=args.pages):
                account = str((o.get("user") or {}).get("id") or "-")
                if o.get("id") in original_obs:
                    passed["an original's observation"] += 1
                    continue
                if account in g["accounts"]:
                    passed["an original's account"] += 1
                    continue
                if account in used_accounts:
                    passed["account already used for this taxon"] += 1
                    continue
                if args.per_account is not None and per_account[account] >= args.per_account:
                    passed["per-account cap"] += 1
                    continue
                for p in o.get("photos") or []:  # the first photo of the observation it can have
                    if len(credits) >= args.max_photos:
                        full = True
                        break
                    seen += 1
                    url = photo_url(p, args.size)
                    if url is None:
                        skipped[skip_reason(p) or "other host or url"] += 1
                        continue
                    dest = photo_path(out, o, p, url)
                    try:
                        if not fetcher.fetch(url, dest):
                            skipped["already downloaded"] += 1
                    except PhotoUnavailable as e:
                        skipped[e.reason] += 1
                        in_a_row += 1
                        if in_a_row >= MAX_UNAVAILABLE_IN_A_ROW:
                            stopped = f"{in_a_row} photos in a row couldn't be downloaded (last: {e.reason}, {e})"
                            break
                        continue
                    credits.append(attribution_row(out, o, p, dest))
                    taxon_rows.append({"folder": "distractors", "file": credits[-1]["file"],
                                       "observation_id": o.get("id"), "taxon_id": taxon, "rank": g["rank"]})
                    per_taxon[taxon] += 1
                    per_account[account] += 1
                    used_accounts.add(account)
                    in_a_row = 0
                    break
                if full or stopped or per_taxon[taxon] >= args.per_taxon:
                    break  # this taxon is done (no request for a page it won't use)
            if full or stopped:
                break
    except (BudgetExceeded, MediaBudgetExceeded) as e:
        stopped = str(e)
    except (APIError, OSError, http.client.HTTPException) as e:
        stopped = f"{type(e).__name__}: {e}"
    listed = credit_error = None
    if credits:
        try:
            listed = update_attribution(out, credits)
        except (OSError, csv.Error, UnicodeDecodeError) as e:
            credit_error = f"{type(e).__name__}: {e}"
    # every photo's taxon, for `bench --taxa`; written even when nothing was added
    originals_rows = [{"folder": "originals", "file": o["file"], "observation_id": o["observation_id"],
                       "taxon_id": taxa[o["observation_id"]][0], "rank": taxa[o["observation_id"]][1]}
                      for o in originals if o["observation_id"] in taxa]
    taxa_listed = taxa_error = None
    try:
        taxa_listed = write_taxa(out, originals_rows + taxon_rows, {"originals": root, "distractors": out})
    except (OSError, csv.Error, UnicodeDecodeError) as e:
        taxa_error = f"{type(e).__name__}: {e}"
    species = sum(1 for g in groups.values() if g["rank"] == "species")
    no_taxon = len(original_obs) - len(original_obs & set(taxa))
    print(f"originals: {len(originals)} photos from {len(original_obs)} observations in {root}; "
          f"taxa: {len(groups)} (species {species}, other ranks {len(groups) - species}), "
          f"observations without a taxon: {no_taxon}")
    counts = [per_taxon[t] for t in list(groups)[:searched]]
    spread = (f"; per taxon (--per-taxon {args.per_taxon}): min {min(counts)}, max {max(counts)}, "
              f"taxa with none {counts.count(0)}" if counts else "")
    print(f"distractors: {len(credits)} photos into {out}, taxa searched: {searched} of {len(groups)}{spread}")
    print(f"photos seen: {seen}, downloaded: {fetcher.downloaded} ({fetcher.bytes_downloaded / 1e6:.1f} MB)")
    if passed:
        print("observations passed over: " + ", ".join(f"{k} {n}" for k, n in sorted(passed.items())))
    if skipped:
        print("not downloaded: " + ", ".join(f"{k} {n}" for k, n in sorted(skipped.items())))
    hour_b, day_b = fetcher.used()
    print(f"requests: {client.requests_made} new API, {client.cache_hits} API from cache; "
          f"photo data this hour {hour_b / 1e6:.1f} MB, today {day_b / 1e6:.1f} MB (UTC)")
    if listed is not None:
        print(f"credits: {listed} photos listed in {out / ATTRIBUTION_FILE}")
    if credit_error:
        print(f"credits: couldn't update {out / ATTRIBUTION_FILE}, left it as it was ({credit_error})")
    if taxa_listed is not None:
        print(f"taxa: {taxa_listed} photos listed in {out / TAXA_FILE} (for bench --taxa)")
    if taxa_error:
        print(f"taxa: couldn't update {out / TAXA_FILE}, left it as it was ({taxa_error})")
    if full:
        print(f"stopped at --max-photos {args.max_photos}")
    if stopped:
        print(f"stopped early: {stopped}")
        return 3
    return 0


def cmd_census(args: argparse.Namespace) -> int:
    query = _query(args)
    client = make_client(cache_dir=args.cache, daily_cap=args.daily_cap)
    observations, stopped = [], None
    try:
        for o in client.iter_observations(dict(query, per_page=args.per_page), max_pages=args.pages):
            observations.append(o)
    except BudgetExceeded as e:
        stopped = str(e)
    except (APIError, OSError, http.client.HTTPException) as e:
        # A server or network error mid-run: keep what was read so far.
        # HTTPException covers a body cut off mid-read (IncompleteRead) and
        # a garbled status line; urllib only wraps OSErrors into URLError.
        stopped = f"{type(e).__name__}: {e}"
    summary = summarize(observations)
    if args.out:
        Path(args.out).write_text(json.dumps(dict(to_json(summary), query=query), indent=2))
    if args.json:
        print(json.dumps(dict(to_json(summary), query=query), indent=2))
    else:
        print(format_summary(summary, query))
        print(f"requests: {client.requests_made} new, {client.cache_hits} from cache, "
              f"{client.used_today()}/{args.daily_cap} used today (UTC)")
        if stopped:
            print(f"stopped early: {stopped}")
    return 0 if not stopped else 3


def cmd_eval(args: argparse.Namespace) -> int:
    for name in EVAL_DEFAULTS:
        if getattr(args, name) < 1:
            print(f"--{name.replace('_', '-')} must be 1 or more", file=sys.stderr)
            return 2
    s = settings(args.census_pages, args.pages_per_day, args.q2_photos, args.q3_photos, args.q2_distractors)
    out = Path(args.out_dir)
    if out.exists() and not out.is_dir():
        print(f"not a folder: {out}", file=sys.stderr)
        return 2
    # hidden files (a Finder .DS_Store, say) don't make a folder non-empty
    resuming = out.is_dir() and any(not p.name.startswith(".") for p in out.iterdir())
    if resuming:
        # The caps only hold for photos one sample's searches pick, so never mix in a folder
        # filled any other way. Same settings and same cache = the same photos, so it can resume.
        try:
            saved = json.loads((out / SETTINGS_FILE).read_text())
        except (OSError, ValueError):
            saved = None
        if saved != s:
            why = "different settings" if saved is not None else "no eval settings in it"
            print(f"{out} isn't empty ({why}): use a new folder, or the same settings to continue that run",
                  file=sys.stderr)
            return 2
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / SETTINGS_FILE).write_text(json.dumps(s, indent=2) + "\n")
    print(f"inatcheck eval {__version__} ({'continuing the run in' if resuming else 'new run into'} {out})")
    for q in ("q2", "q3"):
        w = s[q]
        print(f"{q}: uploaded {w['created_d1']}..{w['created_d2']}, every {w['every_days']} days, "
              f"<= {w['per_day']} per day, <= {w['per_observation']} per observation, "
              f"<= {w['per_account']} per account, up to {w['photos']} photos")
        if q == "q2":
            d = s["q2_distractors"]
            print(f"q2 distractors: same taxon as a q2 photo, same upload window, other accounts, "
                  f"<= {d['per_taxon']} per taxon, <= {d['per_account']} per account, up to {d['photos']} photos")
    results = []
    for label, argv in steps(str(out), args.cache, s, args.daily_cap, args.skip_ai):
        print(f"\n== {label}: inatcheck {' '.join(argv)}")
        sys.stdout.flush()
        results.append((label, main(argv)))
        sys.stdout.flush()
    print("\nsteps: " + ", ".join(f"{label} {rc}" for label, rc in results))
    failed = [label for label, rc in results if rc]
    if not failed:
        print("complete")
        return 0
    if any(rc == 3 for _, rc in results):
        print(f"not complete ({', '.join(failed)}): run the same command again, same --cache, to continue")
        return 3
    print(f"not complete ({', '.join(failed)}): see that step's message above")
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="inatcheck")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dups", help="near-duplicate photos in a local folder")
    d.add_argument("photo_dir")
    d.add_argument("--max-phash", type=int, default=DEFAULT_MAX_PHASH)
    d.add_argument("--max-dhash", type=int, default=DEFAULT_MAX_DHASH)
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=cmd_dups)
    c = sub.add_parser("census", help="count photo flags visible in the public API (read-only)")
    c.add_argument("--cache", default="cache", help="folder for cached API answers (default ./cache)")
    c.add_argument("--pages", type=int, default=25, help="pages to read (one request each; default 25)")
    c.add_argument("--per-page", type=int, default=200)
    c.add_argument("--daily-cap", type=int, default=DEFAULT_DAILY_CAP)
    for name, help_text in CENSUS_FILTERS.items():
        c.add_argument("--" + name.replace("_", "-"), dest=name, help=help_text)
    c.add_argument("--out", help="also write the full result (incl. flagged observation ids) as JSON")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_census)
    a = sub.add_parser("aiscore", help="run an open AI-image detector on photos in a local folder")
    a.add_argument("photo_dir")
    a.add_argument("--model", default=DEFAULT_MODEL, help=f"image-classification model (default {DEFAULT_MODEL})")
    a.add_argument("--revision", help="model revision (commit) to pin")
    a.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help=f"list photos rated at least this likely AI (0-1, default {DEFAULT_THRESHOLD})")
    a.add_argument("--json", action="store_true", help="every photo with its raw detector output")
    a.set_defaults(func=cmd_aiscore)
    ph = sub.add_parser("photos", help="download visible CC-licensed photos of a search (read-only, capped)")
    ph.add_argument("photo_dir", help="folder to fill: PHOTO_DIR/<account id>/<photo id>.jpg")
    ph.add_argument("--cache", default="cache", help="folder for cached API answers and usage (default ./cache)")
    ph.add_argument("--pages", type=int, default=5,
                    help="search pages to read (one request each; default 5; per day with --every-days)")
    ph.add_argument("--per-page", type=int, default=200)
    ph.add_argument("--daily-cap", type=int, default=DEFAULT_DAILY_CAP)
    ph.add_argument("--size", choices=SIZES, default="medium", help="photo size (default medium, about 500 px)")
    ph.add_argument("--max-photos", type=int, default=200, help="at most this many photos in the run, photos already in PHOTO_DIR included (default 200)")
    ph.add_argument("--every-days", type=int, metavar="N",
                    help="spread the sample: search every Nth upload day from --created-d1 to --created-d2, "
                         "each day on its own (--pages is then per day)")
    ph.add_argument("--per-day", type=int, metavar="N",
                    help="with --every-days: at most N photos from each day")
    ph.add_argument("--per-account", type=int, metavar="N",
                    help="at most N photos from any one account in this run (photos already on disk count)")
    ph.add_argument("--per-observation", type=int, metavar="N",
                    help="at most N photos from any one observation in this run")
    for name, help_text in CENSUS_FILTERS.items():
        ph.add_argument("--" + name.replace("_", "-"), dest=name, help=help_text)
    ph.set_defaults(func=cmd_photos)
    ds = sub.add_parser("distractors", help="photos of the same taxa from other accounts, for bench --distractors")
    ds.add_argument("photo_dir", help="the originals, a folder made by `photos` (reads its attribution.csv)")
    ds.add_argument("out_dir", help="folder to fill: OUT_DIR/<account id>/<photo id>.jpg (outside PHOTO_DIR)")
    ds.add_argument("--cache", default="cache", help="folder for cached API answers and usage (default ./cache)")
    ds.add_argument("--pages", type=int, default=1, help="search pages to read per taxon (default 1)")
    ds.add_argument("--per-page", type=int, default=30, help="observations per search page (default 30)")
    ds.add_argument("--daily-cap", type=int, default=DEFAULT_DAILY_CAP)
    ds.add_argument("--size", choices=SIZES, default="medium", help="photo size (default medium, about 500 px)")
    ds.add_argument("--per-taxon", type=int, default=4, help="at most N photos per taxon (default 4)")
    ds.add_argument("--per-account", type=int, metavar="N",
                    help="at most N photos from any one account in all (photos already on disk count)")
    ds.add_argument("--max-photos", type=int, default=1000,
                    help="at most this many photos in the run, photos already in OUT_DIR included (default 1000)")
    ds.add_argument("--created-d1", help="uploaded on or after (YYYY-MM-DD)")
    ds.add_argument("--created-d2", help="uploaded on or before (YYYY-MM-DD)")
    ds.set_defaults(func=cmd_distractors)
    b = sub.add_parser("bench", help="measure the near-duplicate finder on photos in a local folder")
    b.add_argument("photo_dir", help="the originals: PHOTO_DIR/<account>/<photo>.jpg")
    b.add_argument("--distractors", help="more photos (same layout) that should NOT match the originals")
    b.add_argument("--taxa", metavar="FILE",
                   help=f"each photo's taxon ({TAXA_FILE}, written by `distractors`): also count false links "
                        "per pair of photos of the same taxon")
    b.add_argument("--max-phash", type=int, default=DEFAULT_MAX_PHASH)
    b.add_argument("--max-dhash", type=int, default=DEFAULT_MAX_DHASH)
    b.add_argument("--json", action="store_true", help="every number and every joined pair")
    b.set_defaults(func=cmd_bench)
    ab = sub.add_parser("aibench", help="how often the AI-image detector flags photos known to be real")
    ab.add_argument("photo_dir", help="real photos: PHOTO_DIR/<account>/<photo>.jpg")
    ab.add_argument("--model", default=DEFAULT_MODEL, help=f"image-classification model (default {DEFAULT_MODEL})")
    ab.add_argument("--revision", help="model revision (commit) to pin")
    ab.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help=f"count photos rated at least this likely AI (0-1, default {DEFAULT_THRESHOLD})")
    ab.add_argument("--crop", type=float, default=DEFAULT_KEEP,
                    help=f"the centre crop keeps this share of the width and height (default {DEFAULT_KEEP})")
    ab.add_argument("--json", action="store_true", help="every photo's two scores and the full histogram")
    ab.set_defaults(func=cmd_aibench)
    ev = sub.add_parser("eval", help="census + the fixed photo samples + dups, bench and aibench, in one go")
    ev.add_argument("out_dir", help="a new (or empty) folder: census.json, q2/, q2-distractors/ and q3/ go here")
    ev.add_argument("--cache", default="cache", help="folder for cached API answers and usage (default ./cache)")
    ev.add_argument("--daily-cap", type=int, default=DEFAULT_DAILY_CAP)
    ev.add_argument("--census-pages", type=int, default=EVAL_DEFAULTS["census_pages"],
                    help=f"census pages (default {EVAL_DEFAULTS['census_pages']})")
    ev.add_argument("--pages-per-day", type=int, default=EVAL_DEFAULTS["pages_per_day"],
                    help=f"search pages per sampled day (default {EVAL_DEFAULTS['pages_per_day']})")
    ev.add_argument("--q2-photos", type=int, default=EVAL_DEFAULTS["q2_photos"],
                    help=f"near-duplicate sample size (default {EVAL_DEFAULTS['q2_photos']})")
    ev.add_argument("--q3-photos", type=int, default=EVAL_DEFAULTS["q3_photos"],
                    help=f"pre-2022 sample size for the detector (default {EVAL_DEFAULTS['q3_photos']})")
    ev.add_argument("--q2-distractors", type=int, default=EVAL_DEFAULTS["q2_distractors"],
                    help=f"same-taxon photos for the near-duplicate test (default {EVAL_DEFAULTS['q2_distractors']})")
    ev.add_argument("--skip-ai", action="store_true", help="download the q3 photos but don't run aibench")
    ev.set_defaults(func=cmd_eval)
    args = ap.parse_args(argv)
    return args.func(args)
