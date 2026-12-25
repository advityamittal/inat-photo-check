"""Command line: find near-duplicate photos in a local folder.

    python -m inatcheck dups PHOTO_DIR [--max-phash N] [--max-dhash N] [--json]

PHOTO_DIR holds one sub-folder per account, each with that account's photos
(PHOTO_DIR/<account>/<photo>.jpg). Photos directly in PHOTO_DIR count as
account "-". Read-only: nothing is fetched, written or sent anywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from . import __version__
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
    args = ap.parse_args(argv)
    return args.func(args)
