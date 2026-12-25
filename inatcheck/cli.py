"""Command line.

    python -m inatcheck dups PHOTO_DIR [--max-phash N] [--max-dhash N] [--json]
    python -m inatcheck census [--cache DIR] [--pages N] [filters] [--out FILE] [--json]

dups: near-duplicate photos in a local folder. PHOTO_DIR holds one
sub-folder per account, each with that account's photos
(PHOTO_DIR/<account>/<photo>.jpg). Photos directly in PHOTO_DIR count as
account "-". Nothing is fetched or sent anywhere.

census: reads observations from the public iNaturalist API (read-only, at
most 1 request per second, answers cached in --cache) and counts the photo
flags it can see. See inatcheck/census.py.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from . import __version__
from .census import format_summary, summarize, to_json
from .client import DEFAULT_DAILY_CAP, APIError, BudgetExceeded, INatClient
from .hashing import hashes, to_hex
from .index import DEFAULT_MAX_DHASH, DEFAULT_MAX_PHASH, NearDupIndex

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}


def iter_photos(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXT:
            rel = path.relative_to(root)
            account = rel.parts[0] if len(rel.parts) > 1 else "-"
            yield account, rel.as_posix(), path


def build_index(root: Path, max_phash: int, max_dhash: int) -> tuple[NearDupIndex, list[str]]:
    index = NearDupIndex(max_phash=max_phash, max_dhash=max_dhash)
    skipped = []
    for account, photo_id, path in iter_photos(root):
        try:
            with Image.open(path) as img:
                h = hashes(img)
        except (UnidentifiedImageError, OSError):
            skipped.append(photo_id)
            continue
        index.add(photo_id, account, h["phash"], h["dhash"])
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


make_client = INatClient  # swapped in tests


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


def cmd_census(args: argparse.Namespace) -> int:
    query = {"photos": "true"}
    for name in CENSUS_FILTERS:
        v = getattr(args, name)
        if v is not None:
            query[name] = v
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
    args = ap.parse_args(argv)
    return args.func(args)
