"""Signals that need no pixels: photo size and account history.

Each check looks at one photo of one observation (objects as returned by
/v1/observations) and returns a Reason when it fires: a short code and a
plain sentence a curator can verify on the observation page. None of these
is proof on its own; plenty of honest photos trip one of them. They exist to
put the photos worth a second look near the top of a list.

They work on photos iNaturalist hides behind a placeholder too: the API
still sends `original_dimensions` and the account fields for those, only the
image URL is swapped.

All thresholds are starting values. They get fixed on real data in a
pre-registration before any test run, not tuned on the test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

# Exact output sizes of common image generators, either orientation:
# Stable Diffusion 1.x / 2.x squares, SDXL's training buckets, DALL-E 3,
# gpt-image-1, Midjourney's default aspect ratios. A camera photo almost
# never lands on one of these exactly; a square crop of one sometimes does,
# which is why this is a reason to look, not a verdict.
AI_SIZES = frozenset({
    (512, 512), (768, 768), (1024, 1024),
    (1152, 896), (1216, 832), (1344, 768), (1536, 640),
    (1792, 1024),
    (1536, 1024),
    (1456, 816), (1232, 928), (1344, 896),
})

SMALL_LONG_SIDE = 800       # px; photos saved from websites and social media are often this small
NEW_ACCOUNT_DAYS = 7        # uploaded within a week of the account being created
FEW_OBSERVATIONS = 5        # the account has this many observations or fewer


@dataclass(frozen=True)
class Reason:
    code: str
    text: str


def _size(photo: dict) -> tuple[int, int] | None:
    d = photo.get("original_dimensions") or {}
    w, h = d.get("width"), d.get("height")
    if not w or not h:
        return None
    return int(w), int(h)


def _when(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        t = datetime.fromisoformat(s.replace("Z", "+00:00"))  # Python < 3.11 can't read "Z"
    except ValueError:
        return None
    return t if t.tzinfo else None  # a time without a zone can't be compared safely


def ai_size(obs: dict, photo: dict) -> Reason | None:
    size = _size(photo)
    if size and (size in AI_SIZES or size[::-1] in AI_SIZES):
        w, h = size
        return Reason("ai_size", f"Photo is exactly {w}x{h} px, a standard output size of AI image generators.")
    return None


def small_photo(obs: dict, photo: dict) -> Reason | None:
    size = _size(photo)
    if size and max(size) < SMALL_LONG_SIDE:
        w, h = size
        return Reason("small_photo", f"Photo is only {w}x{h} px; copies saved from websites are often this small.")
    return None


def new_account(obs: dict, photo: dict) -> Reason | None:
    uploaded = _when(obs.get("created_at"))
    joined = _when((obs.get("user") or {}).get("created_at"))
    if not uploaded or not joined:
        return None
    days = (uploaded - joined).total_seconds() / 86_400
    if 0 <= days < NEW_ACCOUNT_DAYS:
        n = int(days)
        if n == 0:
            text = "Uploaded less than a day after the account was created."
        else:
            text = f"Uploaded {n} day{'s' if n > 1 else ''} after the account was created."
        return Reason("new_account", text)
    return None


def few_observations(obs: dict, photo: dict) -> Reason | None:
    n = (obs.get("user") or {}).get("observations_count")
    if isinstance(n, int) and n <= FEW_OBSERVATIONS:
        return Reason("few_observations", f"The account has only {n} observation{'s' if n != 1 else ''}.")
    return None


CHECKS = (ai_size, small_photo, new_account, few_observations)


def photo_reasons(obs: dict, photo: dict) -> list[Reason]:
    """Every check that fires for this photo, in a fixed order."""
    return [r for r in (check(obs, photo) for check in CHECKS) if r]
