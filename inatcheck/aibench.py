"""How often the AI-image detector calls real photos AI-generated.

Free detectors are known to flag real photos, and curators have seen it
happen on cropped wildlife photos in particular. This measures it on a
folder of photos you know (or presume) are real, for example photos
uploaded to iNaturalist before text-to-image generators were common: every
photo the detector rates at or above the threshold is a false positive.

Each photo is scored twice: as it is, and as a centre crop (by default the
middle half of its width and height, a quarter of the picture), because a
detector that only behaves on whole photos isn't much use on the crops
people upload. The crop is cut from the photo as shown (EXIF rotation
undone) and in 8 bits, the same picture the detector sees for the full view.

The false-positive rates come with 95% Wilson intervals, plus a histogram
of the scores so a different threshold can be read off without a rerun.
Nothing is written to disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image, ImageOps

from .aiscore import Detector
from .bench import wilson
from .hashing import to_8bit

DEFAULT_KEEP = 0.5  # the crop keeps this share of the width and of the height
BINS = 10


def centre_crop(img: Image.Image, keep: float = DEFAULT_KEEP) -> Image.Image:
    """The middle `keep` of the width and the height (at least 1 px each)."""
    if not 0 < keep <= 1:
        raise ValueError("keep must be above 0 and at most 1")
    w, h = max(1, round(img.width * keep)), max(1, round(img.height * keep))
    left, top = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((left, top, left + w, top + h))


def histogram(scores: list[float], bins: int = BINS) -> list[int]:
    """Counts of scores in [0, 0.1), [0.1, 0.2) ... [0.9, 1.0] (1.0 goes in the last)."""
    out = [0] * bins
    for s in scores:
        out[min(max(int(s * bins), 0), bins - 1)] += 1
    return out


@dataclass
class AIBench:
    detector: Detector
    keep: float = DEFAULT_KEEP
    rows: list = field(default_factory=list)  # (photo id, account, full score, crop score)

    def __post_init__(self) -> None:
        centre_crop(Image.new("L", (1, 1)), self.keep)  # a bad --crop fails before any photo is read

    def add(self, photo_id: str, account: str, img: Image.Image) -> None:
        upright = to_8bit(ImageOps.exif_transpose(img)).convert("RGB")
        full = self.detector.score(upright)
        crop = self.detector.score(centre_crop(upright, self.keep))
        self.rows.append((photo_id, account, full, crop))

    def result(self) -> dict:
        t = self.detector.threshold
        n = len(self.rows)
        views = {}
        for name, flagged in (("full", lambda r: r[2] >= t), ("crop", lambda r: r[3] >= t),
                              ("either", lambda r: r[2] >= t or r[3] >= t)):
            k = sum(1 for r in self.rows if flagged(r))
            lo, hi = wilson(k, n)
            views[name] = {"flagged": k, "of": n, "ci95": [round(lo, 4), round(hi, 4)]}
        ranked = sorted(self.rows, key=lambda r: (-max(r[2], r[3]), r[0]))
        return {
            "model": self.detector.model, "revision": self.detector.revision, "threshold": t,
            "crop_keep": self.keep,
            "photos": n, "accounts": len({r[1] for r in self.rows}),
            "false_positives": views,
            "histogram": {"full": histogram([r[2] for r in self.rows]),
                          "crop": histogram([r[3] for r in self.rows])},
            "scores": [{"id": pid, "account": acc, "full": round(f, 4), "crop": round(c, 4)}
                       for pid, acc, f, c in ranked],
            "flagged": [pid for pid, _, f, c in ranked if f >= t or c >= t],
        }


def format_result(r: dict, skipped: int = 0, show: int = 20) -> str:
    rev = r["revision"] or "default"
    keep = f"{100 * r['crop_keep']:g}%"
    lines = [f"inatcheck aibench ({r['model']}, revision {rev}, threshold {r['threshold']})",
             f"photos: {r['photos']} (from {r['accounts']} accounts), unreadable: {skipped}",
             "every photo here is taken as real, so each one rated at or above the threshold is a false positive:"]
    labels = {"full": "whole photo", "crop": f"centre crop {keep}", "either": "either view"}
    for name, v in r["false_positives"].items():
        pct = f"{100 * v['flagged'] / v['of']:.1f}%" if v["of"] else "-"
        lo, hi = v["ci95"]
        lines.append(f"  {labels[name]:18s} {v['flagged']}/{v['of']} ({pct}, {100 * lo:.1f}-{100 * hi:.1f}%)")
    lines.append("scores (whole / crop):")
    full, crop = r["histogram"]["full"], r["histogram"]["crop"]
    for i in range(len(full)):
        lo, hi = i / len(full), (i + 1) / len(full)
        lines.append(f"  {lo:.1f}-{hi:.1f}  {full[i]:5d} / {crop[i]:5d}")
    flagged = set(r["flagged"])
    shown = [s for s in r["scores"] if s["id"] in flagged][:show]
    if shown:
        lines.append("rated likely AI (whole / crop):")
        for s in shown:
            lines.append(f"  {s['account']:20s} {s['id']}  {s['full']:.2f} / {s['crop']:.2f}")
        if len(flagged) > show:
            lines.append(f"  ... {len(flagged) - show} more (--json lists all)")
    return "\n".join(lines)
