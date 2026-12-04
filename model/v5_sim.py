"""Model v5, method A: the % chance of an open dock and an 80% range from each count model's real errors.

Decisions (docs/model-v2-decisions.md, "v5 plan", 2026-12-03):
  1  method A: re-use the count model's real errors (method C, Poisson spread, comes later)
  2  exact calculation: every error in the bucket counts, no random draws
  3  errors measured from the unrounded prediction         4  out-of-sample errors from the 10 day splits
  5  scoring a day leaves that day's whole week out of the pool
  6  Thanksgiving Thu/Fri errors are not in the pool
  8  bucket = situation x trip length x docks-now band x station busyness tier
  9  docks-now bands 0, 1-2, 3-5, 6-10, 11+
  11 at least 1,000 errors per bucket, else merge (drop busyness, then the band)
  12 errors added as-is   13 results kept between 0 and capacity   14 open = at least 1 free dock
  15 80% range (10th-90th percentile)
Rows (2026-12-03): v3's 10% sample for both count models. Busyness: thirds of stations by average
docks changing per hour on the split's training days.

"Open" counts a simulated result as at least 1 dock when it rounds to 1 or more (pred + error >= 0.5):
free docks are whole numbers, and each error is (whole-number answer - prediction).
"""

from __future__ import annotations

import numpy as np

BAND_EDGES = [1, 3, 6, 11]               # 0 | 1-2 | 3-5 | 6-10 | 11+
N_SIT, N_H, N_BAND, N_TIER = 14, 12, 5, 3
N0 = N_SIT * N_H * N_BAND * N_TIER       # full buckets
N1 = N_SIT * N_H * N_BAND                # busyness dropped
N2 = N_SIT * N_H                         # band dropped too
N_IDS = N0 + N1 + N2
MIN_BUCKET = 1000
OPEN_AT = 0.5
SPAN, HALF = 1000.0, 400.0               # errors packed as group * SPAN + error + HALF


def band(n: np.ndarray) -> np.ndarray:
    return np.digitize(n, BAND_EDGES).astype("int64")


def activity(P: dict, train_days: np.ndarray) -> np.ndarray:
    """Average docks changing per hour (absolute 5-minute changes) per station, on training days."""
    d = P["docks"]
    on = train_days[P["day"][:-1]] & (P["day"][1:] == P["day"][:-1])
    diff = np.abs(d[:, 1:][:, on] - d[:, :-1][:, on])
    ok = ~np.isnan(diff)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, diff, 0).sum(axis=1) / ok.sum(axis=1) * 12


def tiers(act: np.ndarray) -> np.ndarray:
    """Quiet (0), medium (1), busy (2): equal thirds of stations; no data -> medium."""
    q = np.nanquantile(act, [1 / 3, 2 / 3])
    return np.where(np.isnan(act), 1, np.digitize(act, q)).astype("int64")


def levels(sit, hi, bnd, tier) -> np.ndarray:
    """Bucket id at each merge level (rows x 3): full, busyness dropped, band dropped."""
    k2 = np.asarray(sit, "int64") * N_H + hi
    k1 = k2 * N_BAND + bnd
    k0 = k1 * N_TIER + tier
    return np.stack([k0, N0 + k1, N0 + N1 + k2], axis=1)


def choose(pool_levels: np.ndarray, row_levels: np.ndarray, min_size: int = MIN_BUCKET) -> np.ndarray:
    """Each row's bucket: the finest level whose pool has at least `min_size` errors."""
    cnt = np.bincount(pool_levels.ravel(), minlength=N_IDS)
    out = row_levels[:, 2].copy()
    for lv in (1, 0):
        ok = cnt[row_levels[:, lv]] >= min_size
        out[ok] = row_levels[ok, lv]
    return out


class Pool:
    """Errors kept sorted inside each (bucket, week) group, for exact counts and percentiles."""

    def __init__(self, err, pool_levels, week, used, n_weeks):
        self.W = n_weeks
        used_mask = np.zeros(N_IDS, dtype=bool)
        used_mask[np.unique(used)] = True
        ids, es, ws = [], [], []
        for lv in range(3):
            m = used_mask[pool_levels[:, lv]]
            ids.append(pool_levels[m, lv]); es.append(err[m]); ws.append(week[m])
        g = np.concatenate(ids).astype("int64") * n_weeks + np.concatenate(ws).astype("int64")
        e = np.clip(np.concatenate(es).astype("float64"), -HALF, HALF)
        self.v = np.sort(g * SPAN + e + HALF)
        self.n = np.bincount(g, minlength=N_IDS * n_weeks).reshape(N_IDS, n_weeks)

    def _count_ge(self, bucket, w, t):
        g = bucket * self.W + w
        lo = np.searchsorted(self.v, g * SPAN + np.clip(t, -HALF, HALF) + HALF, "left")
        hi = np.searchsorted(self.v, (g + 1) * SPAN, "left")
        return hi - lo

    def chance(self, bucket, pred, allowed):
        """P(pred + error rounds to >= 1) using the pool weeks allowed for each row (rows x W)."""
        t = OPEN_AT - np.asarray(pred, "float64")
        num = np.zeros(len(t))
        den = np.zeros(len(t))
        for w in range(self.W):
            a = allowed[:, w]
            if a.any():
                num[a] += self._count_ge(bucket[a], w, t[a])
                den[a] += self.n[bucket[a], w]
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den, den

    def errors(self, bucket: int, weeks) -> np.ndarray:
        parts = []
        for w in weeks:
            g = bucket * self.W + w
            lo, hi = np.searchsorted(self.v, [g * SPAN, (g + 1) * SPAN])
            parts.append(self.v[lo:hi] - g * SPAN - HALF)
        return np.concatenate(parts) if parts else np.zeros(0)

    def ranges(self, bucket, pattern, patterns, q=(0.1, 0.9)) -> np.ndarray:
        """Error percentiles per row; `pattern` indexes `patterns` (each a list of allowed weeks)."""
        key = np.asarray(bucket, "int64") * len(patterns) + pattern
        uniq, inv = np.unique(key, return_inverse=True)
        table = np.full((len(uniq), len(q)), np.nan)
        for i, k in enumerate(uniq):
            e = self.errors(int(k // len(patterns)), patterns[int(k % len(patterns))])
            if len(e):
                table[i] = np.quantile(e, q)
        return table[inv.ravel()]


APP_GRID = np.round(np.arange(0, 20.0001, 0.05), 2)   # predicted free docks the app's table covers


def chance_table(pool: "Pool", buckets: np.ndarray, grid: np.ndarray = APP_GRID) -> np.ndarray:
    """The app's lookup (factor 20, user 2026-12-03): exact % open for each bucket at each grid point,
    every pool week allowed. Shape (buckets, grid)."""
    b = np.repeat(np.asarray(buckets, "int64"), len(grid))
    pred = np.tile(np.asarray(grid, "float64"), len(buckets))
    p, _ = pool.chance(b, pred, np.ones((len(b), pool.W), dtype=bool))
    return p.reshape(len(buckets), len(grid))


def minutes_lost(go: np.ndarray, actual: np.ndarray, full_cost: float = 8, detour_cost: float = 3) -> np.ndarray:
    """v3's costs: going to a full dock loses 8 minutes; rerouting from a free one loses 3."""
    full = actual < 0.5
    return np.where(go & full, full_cost, 0.0) + np.where(~go & ~full, detour_cost, 0.0)


def best_cutoff(full_by_bin: np.ndarray, open_by_bin: np.ndarray, full_cost=8, detour_cost=3):
    """Cutoff (on the chance bins 0, 0.001 ... 1) with the fewest minutes lost; go when chance >= cutoff.

    full_by_bin / open_by_bin: rows per chance bin whose dock turned out full / open.
    Returns (cutoff, minutes lost per row at each cutoff).
    """
    # cutoff index c: rows in bins >= c go, bins < c reroute
    go_full = np.cumsum(full_by_bin[::-1])[::-1]
    reroute_open = np.concatenate([[0], np.cumsum(open_by_bin)[:-1]])
    lost = (full_cost * go_full + detour_cost * reroute_open) / max(full_by_bin.sum() + open_by_bin.sum(), 1)
    c = int(np.argmin(lost))
    return c / (len(full_by_bin) - 1), lost
