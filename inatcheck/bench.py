"""How well the near-duplicate finder does on your own photos.

`dups` finds the same picture uploaded twice. This measures it on real
photos instead of synthetic ones: each photo in a folder is edited the ways
copies usually are (re-saved, shrunk, cropped, framed like a screenshot,
made grey, mirrored), and we count how often the edited copy still lands
within the thresholds of its original. It also counts how often two
DIFFERENT photos land within them (false links), which is the price of
looser thresholds. A folder of distractors (say, other photos of the same
species from other accounts) makes that count harder to pass.

Some of the "different photos" pairs it reports are real duplicates in the
folder (the same picture uploaded twice); look at each before calling it a
false link. Nothing is written to disk: the edits happen in memory, and
every edit is deterministic, so a rerun gives the same numbers.
"""

from __future__ import annotations

import io
import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

from .hashing import hashes, mirror_hashes, to_8bit
from .index import DEFAULT_MAX_DHASH, DEFAULT_MAX_PHASH, NearDupIndex


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out


def _long_side(img: Image.Image, px: int) -> Image.Image:
    scale = px / max(img.size)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img.resize(size, Image.Resampling.LANCZOS)


def _crop(img: Image.Image, frac: float) -> Image.Image:
    """Trim `frac` of the width and height, split evenly between the sides."""
    dx, dy = int(img.width * frac / 2), int(img.height * frac / 2)
    return img.crop((dx, dy, img.width - dx, img.height - dy))


def _border(img: Image.Image, frac: float) -> Image.Image:
    """A white frame adding `frac` to the width and height, as in a screenshot."""
    dx, dy = max(1, round(img.width * frac / 2)), max(1, round(img.height * frac / 2))
    return ImageOps.expand(img, border=(dx, dy, dx, dy), fill="white")


# The edits copies usually go through; fixed, so results are comparable.
EDITS = {
    "jpeg_q60": lambda im: _jpeg(im, 60),
    "jpeg_q30": lambda im: _jpeg(im, 30),
    "resize_240": lambda im: _long_side(im, 240),
    "crop_2pct": lambda im: _crop(im, 0.02),
    "crop_5pct": lambda im: _crop(im, 0.05),
    "crop_10pct": lambda im: _crop(im, 0.10),
    "crop_20pct": lambda im: _crop(im, 0.20),
    "border_10pct": lambda im: _border(im, 0.10),
    "grayscale": lambda im: im.convert("L").convert("RGB"),
    "mirror": lambda im: im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for k successes out of n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


@dataclass
class Bench:
    max_phash: int = DEFAULT_MAX_PHASH
    max_dhash: int = DEFAULT_MAX_DHASH
    edits: dict = field(default_factory=lambda: dict(EDITS))
    originals: list = field(default_factory=list)    # (id, account, phash, dhash)
    distractors: list = field(default_factory=list)  # (id, account, phash, dhash)
    mirrors: dict = field(default_factory=dict)      # (is distractor, index) -> (phash, dhash) of the flipped photo
    edited: dict = field(default_factory=dict)       # edit -> [(original index, phash, dhash)]

    def add_original(self, photo_id: str, account: str, img: Image.Image) -> None:
        img = to_8bit(ImageOps.exif_transpose(img)).convert("RGB")  # edit what people see
        h = hashes(img)
        i = len(self.originals)
        self.mirrors[False, i] = tuple(mirror_hashes(img).values())
        self.originals.append((photo_id, account, h["phash"], h["dhash"]))
        for name, edit in self.edits.items():
            e = hashes(edit(img))
            self.edited.setdefault(name, []).append((i, e["phash"], e["dhash"]))

    def add_distractor(self, photo_id: str, account: str, img: Image.Image) -> None:
        h = hashes(img)
        self.mirrors[True, len(self.distractors)] = tuple(mirror_hashes(img).values())
        self.distractors.append((photo_id, account, h["phash"], h["dhash"]))

    def result(self, taxa: dict | None = None) -> dict:
        """Every number. `taxa` ({photo id: taxon id}) adds false links among same-taxon pairs."""
        everyone = self.originals + self.distractors
        n = len(self.originals)
        index = NearDupIndex(max_phash=self.max_phash, max_dhash=self.max_dhash)
        for k, (pid, acc, p, d) in enumerate(everyone):
            index.add(pid, acc, p, d, mirror=self.mirrors[k >= n, k - n if k >= n else k])
        all_p, all_d = index._arrays()
        flip_p = np.array([r.mirror[0] for r in index.records], dtype=np.uint64)
        flip_d = np.array([r.mirror[1] for r in index.records], dtype=np.uint64)
        per_edit = {}
        for name in self.edits:
            found = wrong = 0
            for i, p, d in self.edited.get(name, []):
                near = index._near(all_p, all_d, p, d, None)[0] | index._near(flip_p, flip_d, p, d, None)[0]
                found += bool(near[i])
                near[i] = False
                wrong += bool(near.any())  # the edited copy also lands near some OTHER photo
            lo, hi = wilson(found, n)
            per_edit[name] = {"found": found, "of": n, "ci95": [round(lo, 4), round(hi, 4)],
                              "wrong_matches": wrong}
        m = len(everyone)
        joined = [{"photos": [everyone[i][0], everyone[j][0]], "accounts": [everyone[i][1], everyone[j][1]],
                   "cross_account": everyone[i][1] != everyone[j][1],
                   "with_distractor": j >= n,  # pairs are i < j, distractors come after originals
                   "phash": dp, "dhash": dd}
                  for i, j, dp, dd in index.pairs()]
        out = {"thresholds": {"phash": self.max_phash, "dhash": self.max_dhash},
               "originals": n, "accounts": len({o[1] for o in self.originals}),
               "distractors": len(self.distractors),
               "edits": per_edit,
               "pairs": m * (m - 1) // 2, "joined": joined}
        if taxa is not None:
            out["same_taxon"] = _same_taxon(everyone, joined, taxa)
        return out


def _same_taxon(everyone: list, joined: list, taxa: dict) -> dict:
    """False links among pairs of photos of the same taxon (the hard case); marks each joined pair.

    A photo missing from `taxa` is in no same-taxon pair. Pairs are counted
    in all and across accounts, since a link across accounts is the one that
    would point a curator at someone else's photo.
    """
    tx = {pid: taxa.get(pid) for pid, *_ in everyone}
    by_taxon: dict[int, Counter] = {}
    for pid, acc, *_ in everyone:
        if tx[pid] is not None:
            by_taxon.setdefault(tx[pid], Counter())[acc] += 1
    pairs = cross_pairs = 0
    for accounts in by_taxon.values():
        k = sum(accounts.values())
        pairs += k * (k - 1) // 2
        cross_pairs += k * (k - 1) // 2 - sum(a * (a - 1) // 2 for a in accounts.values())
    hits = cross = 0
    for x in joined:
        a, b = (tx[p] for p in x["photos"])
        x["same_taxon"] = a is not None and a == b
        hits += x["same_taxon"]
        cross += x["same_taxon"] and x["cross_account"]
    lo, hi = wilson(hits, pairs)
    return {"photos_with_taxon": sum(v is not None for v in tx.values()), "taxa": len(by_taxon),
            "pairs": pairs, "cross_account_pairs": cross_pairs, "joined": hits, "cross_account_joined": cross,
            "per_1000": round(1000 * hits / pairs, 3) if pairs else None,
            "ci95_per_1000": [round(1000 * lo, 3), round(1000 * hi, 3)]}


def format_result(r: dict, skipped: int = 0, show: int = 20) -> str:
    t = r["thresholds"]
    lines = [f"inatcheck bench (phash <= {t['phash']}, dhash <= {t['dhash']})",
             f"originals: {r['originals']} (from {r['accounts']} accounts), distractors: {r['distractors']}, "
             f"unreadable: {skipped}",
             "found again after each edit (edited copy within both thresholds of its original, 95% CI):"]
    for name, e in r["edits"].items():
        pct = f"{100 * e['found'] / e['of']:.1f}%" if e["of"] else "-"
        lo, hi = e["ci95"]
        lines.append(f"  {name:13s} {e['found']}/{e['of']} ({pct}, {100 * lo:.1f}-{100 * hi:.1f}%), "
                     f"wrong matches {e['wrong_matches']}")
    j, pairs = r["joined"], r["pairs"]
    rate = f"{1000 * len(j) / pairs:.3f}" if pairs else "-"
    cross = sum(x["cross_account"] for x in j)
    dist = sum(x["with_distractor"] for x in j)
    lines.append(f"different photos joined: {len(j)} of {pairs} pairs ({rate} per 1,000); "
                 f"{cross} across accounts, {len(j) - cross} same account, {dist} involving a distractor")
    for x in sorted(j, key=lambda x: (x["phash"] + x["dhash"], x["photos"]))[:show]:
        tag = "ACROSS ACCOUNTS" if x["cross_account"] else "same account"
        lines.append(f"  [{tag}] {x['photos'][0]} ~ {x['photos'][1]} (phash {x['phash']}, dhash {x['dhash']})")
    if len(j) > show:
        lines.append(f"  ... {len(j) - show} more (--json lists all)")
    st = r.get("same_taxon")
    if st is not None:
        if st["pairs"]:
            lo, hi = st["ci95_per_1000"]
            lines.append(f"same taxon: {st['joined']} joined of {st['pairs']} pairs ({st['per_1000']:.3f} per 1,000, "
                         f"95% CI {lo:.3f}-{hi:.3f}); across accounts {st['cross_account_joined']} of "
                         f"{st['cross_account_pairs']}")
        else:
            lines.append("same taxon: no pairs")
        lines.append(f"  photos with a taxon: {st['photos_with_taxon']} of {r['originals'] + r['distractors']}, "
                     f"taxa: {st['taxa']}")
    if j:
        lines.append("  some of these may be real duplicates in the folder: look at each before calling it a false link")
    return "\n".join(lines)
