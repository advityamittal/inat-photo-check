"""A polite, read-only client for the public iNaturalist API (v1).

iNaturalist's API Recommended Practices ask for about 1 request per second,
around 10k requests a day, a custom User-Agent, and authentication only when
needed. This client:

- waits at least `min_interval` seconds (default 1.0) between requests;
- stops at `daily_cap` requests per UTC day (default 8,000, below 10k),
  counted in a small usage file so separate runs share the budget;
- backs off when the API is busy (HTTP 429, 502, 503, 504; honours
  Retry-After, else 5 s, 10 s, 20 s ...) and gives up after `max_retries`;
- sends a User-Agent naming this tool and never sends credentials;
- asks for gzip: a page of 200 observations is 4-11 MB of JSON, about 17x
  less compressed;
- caches every JSON answer on disk, so re-running a check costs nothing.
  Cache files are written to a temp file and then renamed, so a run that
  is cut off (Ctrl-C, killed, disk full) never leaves a half-written one;
  a cache file that can't be read anyway is treated as a miss and fetched
  again.

It only does GET requests. Photo downloads are in photos.py.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

from . import __version__

API_BASE = "https://api.inaturalist.org/v1"
USER_AGENT = f"inatcheck/{__version__} (read-only curation helper)"
DEFAULT_MIN_INTERVAL = 1.0
DEFAULT_DAILY_CAP = 8000
MAX_PER_PAGE = 200
MAX_DAILY_CAP = 10_000
# Too many requests, or a gateway / server that is busy for a moment.
RETRY_STATUSES = (429, 502, 503, 504)

# (status, headers, body) for one GET. Swappable so tests never touch the network.
Transport = Callable[[str, dict, float], tuple[int, dict, bytes]]


class BudgetExceeded(RuntimeError):
    """The daily request cap is used up; try again after midnight UTC."""


class APIError(RuntimeError):
    def __init__(self, status: int, url: str, body: bytes = b""):
        super().__init__(f"HTTP {status} for {url}")
        self.status = status
        self.url = url
        self.body = body


def urllib_transport(url: str, headers: dict, timeout: float) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(url, headers={**headers, "Accept-Encoding": "gzip"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), _unzipped(resp.headers, resp.read())
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), _unzipped(e.headers or {}, e.read() or b"")


def _unzipped(headers, body: bytes) -> bytes:
    if not body or (headers.get("Content-Encoding") or "").lower() != "gzip":
        return body
    try:
        return gzip.decompress(body)
    except (EOFError, zlib.error) as e:  # cut off or damaged: a network error like any other
        raise OSError(f"bad gzip body: {e}") from e


def _write_atomic(path: Path, data: str | bytes) -> None:
    """Write `data` to `path` so readers see the old file or the new one, never half."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb" if isinstance(data, bytes) else "w") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _utc_day(now: float) -> str:
    return datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")


@dataclass
class INatClient:
    cache_dir: Path | str
    base_url: str = API_BASE
    user_agent: str = USER_AGENT
    min_interval: float = DEFAULT_MIN_INTERVAL
    daily_cap: int = DEFAULT_DAILY_CAP
    max_retries: int = 4
    timeout: float = 60.0
    transport: Transport = urllib_transport
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep
    requests_made: int = field(default=0, init=False)
    cache_hits: int = field(default=0, init=False)
    _last_request: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.min_interval < 1.0:
            raise ValueError("min_interval below 1 s goes over iNaturalist's ~1 request/second")
        if self.daily_cap > MAX_DAILY_CAP:
            raise ValueError("daily_cap above 10,000 goes over iNaturalist's ~10k requests/day")
        self.cache_dir = Path(self.cache_dir)
        (self.cache_dir / "api").mkdir(parents=True, exist_ok=True)

    # --- budget ---------------------------------------------------------

    @property
    def _usage_path(self) -> Path:
        return self.cache_dir / "usage.json"

    def used_today(self) -> int:
        try:
            u = json.loads(self._usage_path.read_text())
        except (OSError, ValueError):
            return 0
        return int(u.get("requests", 0)) if u.get("day") == _utc_day(self.clock()) else 0

    def _count_request(self) -> None:
        n = self.used_today() + 1
        _write_atomic(self._usage_path, json.dumps({"day": _utc_day(self.clock()), "requests": n}))
        self.requests_made += 1

    # --- requests -------------------------------------------------------

    def url(self, path: str, params: dict | None = None) -> str:
        items = sorted((k, _param(v)) for k, v in (params or {}).items() if v is not None)
        q = urllib.parse.urlencode(items)
        return f"{self.base_url}/{path.lstrip('/')}" + (f"?{q}" if q else "")

    def _cache_file(self, url: str) -> Path:
        return self.cache_dir / "api" / (hashlib.sha256(url.encode()).hexdigest()[:32] + ".json")

    def get(self, path: str, params: dict | None = None, use_cache: bool = True) -> dict:
        url = self.url(path, params)
        cf = self._cache_file(url)
        if use_cache and cf.exists():
            try:
                body = json.loads(cf.read_text())["body"]
            except (OSError, ValueError, KeyError, TypeError):
                pass  # unreadable (e.g. cut off by an older version): fetch again
            else:
                self.cache_hits += 1
                return body
        delay = 5.0
        for attempt in range(self.max_retries + 1):
            if self.used_today() >= self.daily_cap:
                raise BudgetExceeded(f"{self.daily_cap} requests already made today (UTC)")
            self._wait_turn()
            self._last_request = self.clock()
            self._count_request()
            status, headers, body = self.transport(
                url, {"User-Agent": self.user_agent, "Accept": "application/json"}, self.timeout)
            if status == 200:
                try:
                    data = json.loads(body)
                except ValueError:
                    raise APIError(status, url, body[:500]) from None
                _write_atomic(cf, json.dumps({"url": url, "fetched_at": self.clock(), "body": data}))
                return data
            if status in RETRY_STATUSES and attempt < self.max_retries:
                self.sleep(_retry_after(headers, delay))
                delay *= 2
                continue
            raise APIError(status, url, body[:500])
        raise AssertionError("unreachable")

    def _wait_turn(self) -> None:
        if self._last_request is None:
            return
        gap = self.clock() - self._last_request
        if gap < self.min_interval:
            self.sleep(self.min_interval - gap)

    # --- helpers --------------------------------------------------------

    def iter_observations(self, params: dict, max_pages: int) -> Iterator[dict]:
        """Observations matching `params`, newest id first, paged by id_below.

        id_below paging (rather than page=N) is what iNaturalist suggests for
        walking past the first 10,000 results.
        """
        q = dict(params)
        q.update(order_by="id", order="desc", per_page=min(int(q.get("per_page", MAX_PER_PAGE)), MAX_PER_PAGE))
        for _ in range(max_pages):
            data = self.get("observations", q)
            results = data.get("results") or []
            yield from results
            if len(results) < q["per_page"]:
                return
            q["id_below"] = min(o["id"] for o in results)


def _param(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return ",".join(str(x) for x in v)
    return str(v)


def _retry_after(headers: dict, default: float) -> float:
    for k, v in headers.items():
        if k.lower() == "retry-after":
            try:
                return max(float(v), 1.0)
            except ValueError:
                break
    return default
