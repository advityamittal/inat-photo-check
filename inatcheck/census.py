"""Count what flag data the public API actually shows, before building on it.

Photos in iNaturalist observation responses carry their flags (type,
resolved or not). While a "copyright infringement" or "artificially
generated content" flag on a photo is unresolved, the API serves a
placeholder image instead of the photo, on purpose; this tool respects that
and never tries to get the hidden picture another way.

summarize() takes observation objects (as returned by /v1/observations) and
counts:
- flags on photos, by flag type and resolved / unresolved (a photo can carry
  several flags, e.g. two people flagging it, so this counts flags);
- photos with any flag, and photos served as a placeholder;
- photos with an open copyright / AI flag;
- photos whose copyright / AI flags are all resolved, split into visible
  again (useful as hard negatives: a curator looked and kept the photo) and
  still hidden;
- observations and accounts with at least one copyright / AI photo flag.
Everything except the per-flag counts counts each photo once.
"""

from __future__ import annotations

from collections import Counter

COPYRIGHT = "copyright infringement"
AI_GENERATED = "artificially generated content"
WATCHED = (COPYRIGHT, AI_GENERATED)
PLACEHOLDERS = ("copyright-infringement-square.png", "artificially-generated-content-square.png")


def is_placeholder(url: str | None) -> bool:
    return bool(url) and any(url.split("?")[0].endswith(p) for p in PLACEHOLDERS)


def _kind(flag: dict) -> str:
    f = (flag.get("flag") or "").strip().lower()
    return f if f in WATCHED or f in ("spam", "inappropriate") else "other"


def summarize(observations) -> dict:
    s = {
        "observations": 0, "photos": 0, "photos_with_flags": 0, "placeholder_photos": 0,
        "photo_flags": Counter(), "observation_flags": Counter(),
        "open_watched_photos": 0, "resolved_watched_visible": 0, "resolved_watched_hidden": 0,
        "first_id": None, "last_id": None, "observed_on_min": None, "observed_on_max": None,
    }
    flagged_obs: dict[int, dict] = {}
    for o in observations:
        s["observations"] += 1
        oid = o.get("id")
        s["first_id"] = oid if s["first_id"] is None else s["first_id"]
        s["last_id"] = oid
        day = o.get("observed_on")
        if day:
            s["observed_on_min"] = min(day, s["observed_on_min"] or day)
            s["observed_on_max"] = max(day, s["observed_on_max"] or day)
        for f in o.get("flags") or []:
            s["observation_flags"][(_kind(f), bool(f.get("resolved")))] += 1
        for p in o.get("photos") or []:
            s["photos"] += 1
            flags = p.get("flags") or []
            hidden = is_placeholder(p.get("url"))
            s["placeholder_photos"] += hidden
            if flags:
                s["photos_with_flags"] += 1
            kinds = [(_kind(f), bool(f.get("resolved"))) for f in flags]
            for kr in kinds:
                s["photo_flags"][kr] += 1
            watched = [r for k, r in kinds if k in WATCHED]
            if not watched:
                continue
            if not all(watched):
                s["open_watched_photos"] += 1
            else:
                s["resolved_watched_hidden" if hidden else "resolved_watched_visible"] += 1
            rec = flagged_obs.setdefault(oid, {
                "observation_id": oid,
                "user_id": (o.get("user") or {}).get("id"),
                "observed_on": day,
                "photos": [],
            })
            rec["photos"].append({"photo_id": p.get("id"), "hidden": hidden,
                                  "flags": [{"flag": k, "resolved": r} for k, r in kinds]})
    s["flagged_observations"] = sorted(flagged_obs.values(), key=lambda r: -(r["observation_id"] or 0))
    s["flagged_accounts"] = len({r["user_id"] for r in flagged_obs.values()})
    return s


def format_summary(s: dict, query: dict | None = None) -> str:
    def flag_line(counter, kind):
        u, r = counter.get((kind, False), 0), counter.get((kind, True), 0)
        return f"{u} unresolved / {r} resolved"

    lines = ["inatcheck census"]
    if query:
        lines.append("query: " + " ".join(f"{k}={v}" for k, v in sorted(query.items())))
    lines += [
        f"observations: {s['observations']} (ids {s['first_id']}..{s['last_id']}, "
        f"observed {s['observed_on_min']}..{s['observed_on_max']})",
        f"photos: {s['photos']}, with any flag: {s['photos_with_flags']}, "
        f"served as placeholder: {s['placeholder_photos']}",
        "flags on photos (a photo can carry several):",
    ]
    for kind in (COPYRIGHT, AI_GENERATED, "spam", "inappropriate", "other"):
        lines.append(f"  {kind}: {flag_line(s['photo_flags'], kind)}")
    lines += [
        f"photos with an open copyright/AI flag: {s['open_watched_photos']}",
        f"photos whose copyright/AI flags are all resolved: visible {s['resolved_watched_visible']}, "
        f"still hidden {s['resolved_watched_hidden']}",
        f"observations with a copyright/AI photo flag: {len(s['flagged_observations'])} "
        f"from {s['flagged_accounts']} accounts",
        "observation flags: " + (", ".join(
            f"{k} {'resolved' if r else 'unresolved'} {n}"
            for (k, r), n in sorted(s["observation_flags"].items())) or "none"),
    ]
    return "\n".join(lines)


def to_json(s: dict) -> dict:
    """The summary with tuple keys flattened, ready for json.dumps."""
    out = dict(s)
    for key in ("photo_flags", "observation_flags"):
        out[key] = {f"{k}|{'resolved' if r else 'unresolved'}": n for (k, r), n in sorted(s[key].items())}
    return out
