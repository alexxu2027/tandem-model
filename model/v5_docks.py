"""Model v5, step 2: choose the drop-off dock by expected trip time (factor 22, "lowest expected trip time").

The user's idea (2026-12-03): weigh a dock that is a minute further but almost certainly open against a
closer one that may be full. For each of the 3 docks nearest the destination:

    expected time = ride there + walk to destination + (1 - chance open) x extra time if it is full
    extra time if full = ride on to the best other candidate + change in walking
                         + (1 - that dock's chance) x 3 minutes

Choices (user, 2026-12-03): next-best-dock penalty; candidates = 3 nearest docks; travel times from the
app's own formula (app/routing.py: straight line x 1.3, bike 230 m/min, walk 80 m/min), checked against
a Google sample; riders from October's real trips; rivals: always the nearest dock, the nearest dock
with a free space now, the dock with the highest chance.

The replay scores what really happened: ride to the chosen dock; if it was full on arrival, ride to the
backup; if that was full too, to the last candidate; if all three were full, add ALL_FULL_MINUTES.
"""

from __future__ import annotations

import numpy as np

WALK_M_PER_MIN, BIKE_M_PER_MIN, DETOUR = 80.0, 230.0, 1.3     # Tandem-App's straight-line router
SECOND_FULL_MINUTES = 3.0                                       # the backup's own risk, in the formula
ALL_FULL_MINUTES = 5.0                                          # replay: all three candidates full
K = 3
KM_PER_LAT = 110.57
KM_PER_LON = 111.32 * np.cos(np.radians(40.73))


def xy(lat, lon) -> np.ndarray:
    """Metres east/north (flat-earth, fine across New York)."""
    return np.stack([np.asarray(lon, float) * KM_PER_LON * 1000, np.asarray(lat, float) * KM_PER_LAT * 1000], -1)


def metres(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(((a - b) ** 2).sum(-1))


def ride_min(m):
    return np.asarray(m) * DETOUR / BIKE_M_PER_MIN


def walk_min(m):
    return np.asarray(m) * DETOUR / WALK_M_PER_MIN


def nearest(dest_xy: np.ndarray, dock_xy: np.ndarray, k: int = K) -> np.ndarray:
    """Indices of the k docks nearest each destination (rows), nearest first."""
    out = np.empty((len(dest_xy), k), dtype="int64")
    for s in range(0, len(dest_xy), 20000):
        d = metres(dest_xy[s:s + 20000, None, :], dock_xy[None, :, :])
        idx = np.argpartition(d, k, axis=1)[:, :k]
        order = np.take_along_axis(d, idx, 1).argsort(1)
        out[s:s + 20000] = np.take_along_axis(idx, order, 1)
    return out


def expected_times(ride, walk, between, chance):
    """Expected minutes per candidate and its backup.

    ride, walk, chance: (trips, K); between: (trips, K, K) ride minutes from candidate i to j.
    Returns (expected (trips, K), backup index (trips, K)).
    """
    n = ride.shape[1]
    extra = between + walk[:, None, :] - walk[:, :, None] + (1 - chance[:, None, :]) * SECOND_FULL_MINUTES
    extra[:, np.arange(n), np.arange(n)] = np.inf
    backup = extra.argmin(axis=2)
    penalty = np.take_along_axis(extra, backup[..., None], 2)[..., 0]
    return ride + walk + (1 - chance) * penalty, backup


def order_from(first: np.ndarray, second: np.ndarray, k: int = K) -> np.ndarray:
    """Visiting order (trips, K): first choice, its backup, then the remaining candidate."""
    rest = np.full(len(first), sum(range(k))) - first - second
    return np.stack([first, second, rest], axis=1)


def realised(order, ride, walk, between, is_open):
    """Actual minutes when visiting candidates in `order` until one is open.

    is_open(trips, K, leg) is evaluated by the caller beforehand as open_at[t, c, leg]: whether candidate
    c had a free dock when reached on the leg-th try (0 = first). Passed in as (trips, K, K).
    """
    t = np.arange(len(order))
    a, b, c = order[:, 0], order[:, 1], order[:, 2]
    first = ride[t, a] + walk[t, a]
    to_b = ride[t, a] + between[t, a, b]
    to_c = to_b + between[t, b, c]
    minutes = np.where(is_open[t, a, 0], first,
                       np.where(is_open[t, b, 1], to_b + walk[t, b],
                                np.where(is_open[t, c, 2], to_c + walk[t, c], to_c + walk[t, c] + ALL_FULL_MINUTES)))
    tries = np.where(is_open[t, a, 0], 1, np.where(is_open[t, b, 1], 2, 3))
    return minutes, tries


def arrival_minutes(order, ride, between):
    """Minutes after leaving at which each candidate would be reached on each try: (trips, K, K) with
    [t, c, leg] filled for the candidate visited on that leg (others NaN)."""
    t = np.arange(len(order))
    out = np.full(ride.shape + (ride.shape[1],), np.nan)
    a, b, c = order[:, 0], order[:, 1], order[:, 2]
    out[t, a, 0] = ride[t, a]
    out[t, b, 1] = ride[t, a] + between[t, a, b]
    out[t, c, 2] = out[t, b, 1] + between[t, b, c]
    return out
