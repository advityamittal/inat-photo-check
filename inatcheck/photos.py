"""Download visible, CC-licensed photo files, politely, for local checks.

`dups` and `aiscore` work on a local folder of photos. This fills one from
observation search results, in the same layout (PHOTO_DIR/<account>/<photo>),
so near-duplicates and detector scores can be measured on real photos.

What it fetches, and what it never does:
- Only photos with a Creative Commons licence, served from the iNaturalist
  open-data bucket (inaturalist-open-data.s3.amazonaws.com). Other hosts are
  refused.
- Never a photo iNaturalist is hiding: while a copyright or AI-generated
  flag is open, the API sends a placeholder instead of the photo URL, and
  those are skipped. No other way of getting them is tried.
- At most one request per second (shared rules with the API client), and
  at most 1 GB per hour and 5 GB per day of photo data, well below the
  5 GB per hour / 24 GB per day iNaturalist's API Recommended Practices
  warn about. The byte counts are kept in a small file, so separate runs
  share the budget; when a cap is reached the run stops and says so.
- A photo already on disk is never downloaded again. Files are written to a
  temp file and renamed, so a cut-off run leaves no half-written photo.
- One photo that is gone (404, or the 403 S3 sends for a missing file) or
  that doesn't decode is skipped and counted, and the run goes on. Caps,
  busy answers that outlast the retries, and network errors still stop it.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PIL import Image, UnidentifiedImageError

from .census import is_placeholder
from .client import (RETRY_STATUSES, USER_AGENT, APIError, Transport, _retry_after, _write_atomic,
                     urllib_transport)

OPEN_DATA_HOST = "inaturalist-open-data.s3.amazonaws.com"
SIZES = ("small", "medium", "large", "original")  # about 240, 500, 1024 and up to 2048 px
GB = 1_000_000_000
DEFAULT_HOURLY_BYTES = 1 * GB
DEFAULT_DAILY_BYTES = 5 * GB
MAX_HOURLY_BYTES = 5 * GB    # iNaturalist's stated limit per hour
MAX_DAILY_BYTES = 24 * GB    # and per day

ATTRIBUTION_FILE = "attribution.csv"
ATTRIBUTION_FIELDS = ("file", "photo_id", "account_id", "observation_url", "photo_url", "license_code",
                      "attribution")
SITE = "https://www.inaturalist.org"

_SQUARE = re.compile(r"/square\.(jpe?g|png|gif)$", re.IGNORECASE)


class MediaBudgetExceeded(RuntimeError):
    """The hourly or daily photo-data cap is used up."""


class PhotoUnavailable(APIError):
    """This one photo can't be had (gone, refused, or not an image); skip it."""

    def __init__(self, status: int, url: str, reason: str, body: bytes = b""):
        super().__init__(status, url, body)
        self.reason = reason


def _unavailable_reason(status: int) -> str | None:
    """Why a per-photo answer means "skip this photo", or None to stop the run."""
    if status in (404, 410):
        return "not found"
    if status == 403:
        return "refused"  # S3 also answers 403 for a missing file when listing isn't allowed
    if 400 <= status < 500 and status not in RETRY_STATUSES:
        return f"http {status}"
    return None


def photo_url(photo: dict, size: str = "medium") -> str | None:
    """The URL of `photo` at `size`, or None when it must not be fetched.

    None for: no URL, a placeholder (hidden while a flag is open), no
    Creative Commons licence, a host other than the open-data bucket, or a
    URL that isn't the usual .../square.<ext> form.
    """
    if size not in SIZES:
        raise ValueError(f"size must be one of {SIZES}")
    if skip_reason(photo):
        return None
    parts = urllib.parse.urlsplit(photo["url"])
    if parts.scheme != "https" or parts.hostname != OPEN_DATA_HOST or parts.query:
        return None
    m = _SQUARE.search(parts.path)
    if not m:
        return None
    return urllib.parse.urlunsplit(parts._replace(path=parts.path[:m.start()] + f"/{size}.{m.group(1)}"))


def skip_reason(photo: dict) -> str | None:
    """Why a photo is left alone, or None if it may be fetched."""
    url = photo.get("url")
    if not url:
        return "no url"
    if is_placeholder(url):
        return "hidden"
    code = (photo.get("license_code") or "").lower()
    if not code.startswith("cc"):
        return "not cc-licensed"
    return None


def _hour(now: float) -> str:
    return datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%dT%H")


@dataclass
class MediaFetcher:
    cache_dir: Path | str
    user_agent: str = USER_AGENT
    min_interval: float = 1.0
    hourly_bytes: int = DEFAULT_HOURLY_BYTES
    daily_bytes: int = DEFAULT_DAILY_BYTES
    max_retries: int = 4
    timeout: float = 60.0
    transport: Transport = urllib_transport
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep
    downloaded: int = field(default=0, init=False)
    bytes_downloaded: int = field(default=0, init=False)
    _last_request: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.min_interval < 1.0:
            raise ValueError("min_interval below 1 s goes over iNaturalist's ~1 request/second")
        if self.hourly_bytes > MAX_HOURLY_BYTES or self.daily_bytes > MAX_DAILY_BYTES:
            raise ValueError("media caps above 5 GB/hour or 24 GB/day go over iNaturalist's limits")
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # --- budget ---------------------------------------------------------

    @property
    def _usage_path(self) -> Path:
        return self.cache_dir / "media_usage.json"

    def used(self) -> tuple[int, int]:
        """Bytes downloaded (this UTC hour, this UTC day), across runs."""
        try:
            u = json.loads(self._usage_path.read_text())
        except (OSError, ValueError):
            return 0, 0
        hour = _hour(self.clock())
        hour_b = int(u.get("hour_bytes", 0)) if u.get("hour") == hour else 0
        day_b = int(u.get("day_bytes", 0)) if u.get("day") == hour[:10] else 0
        return hour_b, day_b

    def _count_bytes(self, n: int) -> None:
        """Add `n` transferred bytes to this hour's and day's budget."""
        hour_b, day_b = self.used()
        hour = _hour(self.clock())
        _write_atomic(self._usage_path, json.dumps(
            {"hour": hour, "hour_bytes": hour_b + n, "day": hour[:10], "day_bytes": day_b + n}))

    def _check_budget(self) -> None:
        hour_b, day_b = self.used()
        if day_b >= self.daily_bytes:
            raise MediaBudgetExceeded(f"{day_b} bytes of photos already downloaded today (UTC); "
                                      f"cap {self.daily_bytes}")
        if hour_b >= self.hourly_bytes:
            raise MediaBudgetExceeded(f"{hour_b} bytes of photos already downloaded this hour (UTC); "
                                      f"cap {self.hourly_bytes}")

    # --- download -------------------------------------------------------

    def fetch(self, url: str, dest: Path) -> bool:
        """Save the photo at `url` to `dest`. False if it was already there.

        Raises PhotoUnavailable for a photo to skip (gone, refused, not an
        image) and APIError when the run should stop (busy too long).
        """
        dest = Path(dest)
        if dest.exists():
            return False
        delay = 5.0
        for attempt in range(self.max_retries + 1):
            self._check_budget()
            self._wait_turn()
            self._last_request = self.clock()
            status, headers, body = self.transport(url, {"User-Agent": self.user_agent}, self.timeout)
            if status == 200:
                self._count_bytes(len(body))  # transferred, so they count against the caps
                try:
                    with Image.open(io.BytesIO(body)) as img:
                        img.load()  # decodes it all: catches error pages and cut-off files
                except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
                    raise PhotoUnavailable(status, url, "not an image", body[:200]) from None
                dest.parent.mkdir(parents=True, exist_ok=True)
                _write_atomic(dest, body)
                self.downloaded += 1  # only once it's saved
                self.bytes_downloaded += len(body)
                return True
            if status in RETRY_STATUSES and attempt < self.max_retries:
                self.sleep(_retry_after(headers, delay))
                delay *= 2
                continue
            reason = _unavailable_reason(status)
            if reason:
                raise PhotoUnavailable(status, url, reason, body[:200])
            raise APIError(status, url, body[:200])
        raise AssertionError("unreachable")

    def _wait_turn(self) -> None:
        if self._last_request is None:
            return
        gap = self.clock() - self._last_request
        if gap < self.min_interval:
            self.sleep(self.min_interval - gap)


def photo_path(root: Path, obs: dict, photo: dict, url: str) -> Path:
    """PHOTO_DIR/<account id>/<photo id>.<ext>, the layout dups and aiscore read."""
    account = str((obs.get("user") or {}).get("id") or "-")
    ext = url.rsplit(".", 1)[-1].lower()
    return Path(root) / account / f"{photo.get('id')}.{ext}"


def attribution_row(root: Path, obs: dict, photo: dict, dest: Path) -> dict:
    """Who took the photo, under which licence, and where it came from."""
    return {
        "file": Path(dest).relative_to(root).as_posix(),
        "photo_id": str(photo.get("id")),
        "account_id": str((obs.get("user") or {}).get("id") or "-"),
        "observation_url": f"{SITE}/observations/{obs.get('id')}",
        "photo_url": f"{SITE}/photos/{photo.get('id')}",
        "license_code": photo.get("license_code") or "",
        "attribution": photo.get("attribution") or "",
    }


def update_attribution(root: Path, rows: list[dict]) -> int:
    """Merge `rows` into PHOTO_DIR/attribution.csv (one row per file); return its row count.

    Rows from earlier runs are kept, so photos fetched by different searches
    stay listed; a file listed again gets this run's row.

    A file re-saved by a spreadsheet (byte-order mark, CRLF line ends) reads
    fine. One whose header has no `file` column raises csv.Error instead of
    being overwritten, since rewriting it would drop every row in it.

    Columns someone added (notes, say) are kept after ours, with their
    values, also for a file this run lists again; new files get them empty.
    A file with nothing but blank lines counts as empty.
    """
    path = Path(root) / ATTRIBUTION_FILE
    merged: dict[str, dict] = {}
    extra: list[str] = []
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:  # -sig: skips Excel's BOM
            text = f.read()
        if text.strip():
            reader = csv.DictReader(io.StringIO(text.lstrip("\r\n")))  # blank lines above the header
            if reader.fieldnames is None or "file" not in reader.fieldnames:
                raise csv.Error(f"{path.name} has no 'file' column (header: {reader.fieldnames})")
            extra = list(dict.fromkeys(k for k in reader.fieldnames if k not in ATTRIBUTION_FIELDS))
            for r in reader:
                if r.get("file"):
                    merged[r["file"]] = {k: r.get(k) or "" for k in (*ATTRIBUTION_FIELDS, *extra)}
    for r in rows:
        old = merged.get(r["file"], {})
        merged[r["file"]] = dict(r, **{k: old.get(k, "") for k in extra})
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=(*ATTRIBUTION_FIELDS, *extra), lineterminator="\n")
    w.writeheader()
    for key in sorted(merged):
        w.writerow(merged[key])
    Path(root).mkdir(parents=True, exist_ok=True)
    _write_atomic(path, buf.getvalue().encode("utf-8"))
    return len(merged)
