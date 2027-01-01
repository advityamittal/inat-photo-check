"""Other photos of the same species, to make the near-duplicate test harder.

`bench --distractors DIR` counts how often two different photos land within
the hash thresholds. Random photos are easy to tell apart; two photos of the
same species by different people (same bird, similar pose, similar
background) are the hard case. This picks those: for each taxon among the
originals in a folder made by `photos`, a few photos of that taxon from
other accounts, from the observations a search returns.

The originals' taxa come from their observations (looked up by id, 200 at a
time, cached like every other answer). The taxon is whatever the
observation is identified as: usually a species, sometimes a genus or
family, and an iNaturalist taxon search includes everything below it, so a
genus-level original gets photos from anywhere in that genus. The summary
says how many taxa were species.

Per taxon it takes at most `per_taxon` photos, one per observation and one
per account, never from an observation that has an original or from an
account with an original of that taxon (its photos of other taxa are fine).

It also writes OUT_DIR/taxa.csv: the taxon of every original and every
distractor (a distractor gets the taxon it was picked for), so `bench
--taxa` can count false links per pair of photos of the same taxon, the
hard case, instead of per pair of any two photos.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from .client import _write_atomic
from .photos import ATTRIBUTION_FILE

ID_BATCH = 200  # ids per lookup request (the API's page size)

TAXA_FILE = "taxa.csv"
TAXA_FIELDS = ("folder", "file", "observation_id", "taxon_id", "rank")
FOLDERS = ("originals", "distractors")  # `folder` values: PHOTO_DIR and OUT_DIR


def read_originals(root: Path) -> list[dict]:
    """File, observation and account id of each photo listed in ROOT/attribution.csv that is still there.

    Rows whose file is gone or whose observation link has no id are left out.
    """
    root = Path(root)
    with open(root / ATTRIBUTION_FILE, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if not r.get("file") or not (root / r["file"]).is_file():
            continue
        tail = (r.get("observation_url") or "").rstrip("/").rsplit("/", 1)[-1]
        if not tail.isdigit():
            continue
        out.append({"file": r["file"], "observation_id": int(tail), "account_id": r.get("account_id") or "-"})
    return out


def lookup_taxa(client, observation_ids) -> dict[int, tuple[int, str]]:
    """{observation id: (taxon id, rank)} for the observations that have a taxon."""
    ids = sorted(set(observation_ids))
    out = {}
    for k in range(0, len(ids), ID_BATCH):
        data = client.get("observations", {"id": ids[k:k + ID_BATCH], "per_page": ID_BATCH})
        for o in data.get("results") or []:
            t = o.get("taxon") or {}
            if o.get("id") is not None and t.get("id"):
                out[int(o["id"])] = (int(t["id"]), str(t.get("rank") or ""))
    return out


def group_by_taxon(originals: list[dict], taxa: dict) -> dict[int, dict]:
    """{taxon id: {"rank", "observations", "accounts"}} of the originals, smallest taxon id first."""
    groups: dict[int, dict] = {}
    for o in originals:
        if o["observation_id"] not in taxa:
            continue
        taxon, rank = taxa[o["observation_id"]]
        g = groups.setdefault(taxon, {"rank": rank, "observations": set(), "accounts": set()})
        g["observations"].add(o["observation_id"])
        g["accounts"].add(str(o["account_id"]))
    return dict(sorted(groups.items()))


def write_taxa(out: Path, rows: list[dict], roots: dict[str, Path]) -> int:
    """Merge `rows` into OUT_DIR/taxa.csv, one row per (folder, file); return its row count.

    `roots` maps each folder name to its path. Rows from an earlier run are
    kept while their file is still there (a rerun stopped early still lists
    what is on disk); a file listed again gets this run's row.
    """
    path = Path(out) / TAXA_FILE
    merged: dict[tuple[str, str], dict] = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                folder, file = r.get("folder") or "", r.get("file") or ""
                if folder in roots and file and (Path(roots[folder]) / file).is_file():
                    merged[(folder, file)] = {k: r.get(k) or "" for k in TAXA_FIELDS}
    for r in rows:
        merged[(r["folder"], r["file"])] = {k: str(r.get(k, "")) for k in TAXA_FIELDS}
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=TAXA_FIELDS, lineterminator="\n")
    w.writeheader()
    for key in sorted(merged):
        w.writerow(merged[key])
    _write_atomic(path, buf.getvalue().encode("utf-8"))
    return len(merged)


def read_taxa(path: Path) -> dict[tuple[str, str], int]:
    """{(folder, file): taxon id} from a taxa.csv; rows without a numeric taxon id are left out.

    Raises ValueError if the header lacks folder, file or taxon_id.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [k for k in ("folder", "file", "taxon_id") if k not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{Path(path).name} has no {', '.join(missing)} column")
        out = {}
        for r in reader:
            t = (r.get("taxon_id") or "").strip()
            if r.get("folder") in FOLDERS and r.get("file") and t.isdigit():
                out[(r["folder"], r["file"])] = int(t)
    return out
