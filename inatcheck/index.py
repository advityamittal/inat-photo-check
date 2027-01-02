"""An in-memory index of photo hashes and the near-duplicate groups in it.

A pair of photos counts as a near-duplicate when BOTH hashes are close:
phash distance <= max_phash and dhash distance <= max_dhash. Requiring
both cuts chance matches between different photos that happen to share
one hash's coarse layout (two dark-background close-ups, say).

A photo added with its mirror hashes is also found when it was flipped left
to right: the pair counts when it is close either way, and the distances
are those of the closer way.

The default thresholds are starting points, not tuned values: they get
fixed on real held-out photos, before the test run, in a pre-registration.

Pairs are found by brute force with numpy (XOR + popcount over uint64
arrays): fine for the tens of thousands of photos one check looks at.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULT_MAX_PHASH = 10
DEFAULT_MAX_DHASH = 12


@dataclass(frozen=True)
class PhotoRecord:
    photo_id: str
    account: str
    phash: int
    dhash: int
    mirror: tuple[int, int] | None = None  # (phash, dhash) of the flipped photo


@dataclass
class DupGroup:
    """A connected group of near-duplicate photos.

    Groups use single linkage: a photo joins when it is close to ANY member,
    so a chain a~b~c puts a and c together even if a and c are far apart.
    max_phash / max_dhash are the worst distances over the LINKED pairs
    (pairs within the thresholds), not over every pair in the group.
    """

    photo_ids: list[str]
    accounts: list[str]
    max_phash: int = 0
    max_dhash: int = 0

    @property
    def cross_account(self) -> bool:
        """The same picture under two or more accounts: the copyright signal."""
        return len(set(self.accounts)) > 1


@dataclass
class NearDupIndex:
    max_phash: int = DEFAULT_MAX_PHASH
    max_dhash: int = DEFAULT_MAX_DHASH
    records: list[PhotoRecord] = field(default_factory=list)

    def add(self, photo_id: str, account: str, phash: int, dhash: int,
            mirror: tuple[int, int] | None = None) -> None:
        self.records.append(PhotoRecord(str(photo_id), str(account), phash, dhash, mirror))

    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        p = np.array([r.phash for r in self.records], dtype=np.uint64)
        d = np.array([r.dhash for r in self.records], dtype=np.uint64)
        return p, d

    def _near(self, p, d, phash: int, dhash: int, mirror) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(hit, phash distance, dhash distance) of every (p, d) against one photo, as is or flipped."""
        dp, dd = np.bitwise_count(p ^ np.uint64(phash)), np.bitwise_count(d ^ np.uint64(dhash))
        hit = (dp <= self.max_phash) & (dd <= self.max_dhash)
        if mirror is not None:
            mp, md = np.bitwise_count(p ^ np.uint64(mirror[0])), np.bitwise_count(d ^ np.uint64(mirror[1]))
            m_hit = (mp <= self.max_phash) & (md <= self.max_dhash)
            use = m_hit & (~hit | (mp + md < dp + dd))
            dp, dd, hit = np.where(use, mp, dp), np.where(use, md, dd), hit | m_hit
        return hit, dp, dd

    def query(self, phash: int, dhash: int, mirror: tuple[int, int] | None = None) -> list[tuple[PhotoRecord, int, int]]:
        """Records near the given hashes, closest first, as (record, dp, dd)."""
        if not self.records:
            return []
        p, d = self._arrays()
        hit, dp, dd = self._near(p, d, phash, dhash, mirror)
        out = [(self.records[i], int(dp[i]), int(dd[i])) for i in np.nonzero(hit)[0]]
        out.sort(key=lambda t: (t[1] + t[2], t[0].photo_id))
        return out

    def pairs(self) -> list[tuple[int, int, int, int]]:
        """All near-duplicate pairs as (i, j, phash_dist, dhash_dist), i < j."""
        n = len(self.records)
        if n < 2:
            return []
        p, d = self._arrays()
        out = []
        for i in range(n - 1):
            hit, dp, dd = self._near(p[i + 1:], d[i + 1:], p[i], d[i], self.records[i].mirror)
            for k in np.nonzero(hit)[0]:
                out.append((i, i + 1 + int(k), int(dp[k]), int(dd[k])))
        return out

    def groups(self) -> list[DupGroup]:
        """Connected near-duplicate groups (size >= 2), largest first.

        Single linkage (see DupGroup): chains can join photos that are not
        near each other directly.
        """
        n = len(self.records)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        pairs = self.pairs()
        worst: dict[int, tuple[int, int]] = {}
        for i, j, _, _ in pairs:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
        for i, j, dp, dd in pairs:
            r = find(i)
            wp, wd = worst.get(r, (0, 0))
            worst[r] = (max(wp, dp), max(wd, dd))

        members: dict[int, list[int]] = {}
        for i in range(n):
            members.setdefault(find(i), []).append(i)
        out = []
        for root, idx in members.items():
            if len(idx) < 2:
                continue
            wp, wd = worst.get(root, (0, 0))
            out.append(DupGroup(
                photo_ids=[self.records[i].photo_id for i in idx],
                accounts=[self.records[i].account for i in idx],
                max_phash=wp, max_dhash=wd))
        out.sort(key=lambda g: (-len(g.photo_ids), g.photo_ids[0]))
        return out
