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
"""

from __future__ import annotations

import csv
from pathlib import Path

from .photos import ATTRIBUTION_FILE

ID_BATCH = 200  # ids per lookup request (the API's page size)


def read_originals(root: Path) -> list[dict]:
    """Observation and account id of each photo listed in ROOT/attribution.csv that is still there.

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
        out.append({"observation_id": int(tail), "account_id": r.get("account_id") or "-"})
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
