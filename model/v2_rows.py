"""Model v2, step 2: training rows and the weekly rolling split.

Each row is one question with a known answer: "at this station, at this moment, how many free
docks will there be h minutes from now?" The answer is what the recordings show h minutes later.

Decisions (docs/model-v2-decisions.md):
  D1 all hours and all days      D2 h = 5, 10 ... 60 minutes
  D3 weekly rolling test          D4 docks only
  Sampling: every 15 minutes, 25% of moments (10% for quick experiments)
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

HORIZONS = list(range(5, 61, 5))  # D2
NEW_YORK = "America/New_York"
# Sampling (decided with the user): starting moments on a 15-minute grid, a random share kept
# with a fixed seed. 25% for real results and reported scores, 10% for quick experiments.
ANCHOR_EVERY_MIN = 15
FINAL_SAMPLE = 0.25
EXPERIMENT_SAMPLE = 0.10
SEED = 42
FIRST_TEST_WEEK = 3  # D3: train on weeks 0-2, test week 3; then 0-3 -> 4; ... (weeks counted from 0)

ROW_COLS = ["station_id", "anchor", "local_date", "week", "hour_local", "day_of_week",
            "capacity", "n", "n_5ago", "n_15ago", "h", "n_future"]
SLOT = 300_000_000_000  # 5 minutes in nanoseconds


def _slot_number(times: pd.Series) -> np.ndarray:
    return times.dt.as_unit("ns").astype("int64").to_numpy() // SLOT  # pandas 3 may store us or s


def build_rows(panel: pd.DataFrame, stations: pd.DataFrame, horizons: list[int] = HORIZONS,
               anchor_every_min: int = ANCHOR_EVERY_MIN, sample_fraction: float = 1.0, seed: int = SEED) -> pd.DataFrame:
    """One row per (station, starting moment, minutes ahead) whose answer exists in the recordings.

    A row needs the station to have a known capacity above 0 and to accept returns both at the
    starting moment and at the answer time. Missing 5/15-minute history stays NaN (row kept).
    `anchor_every_min` keeps starting moments on that grid of New York local time;
    `sample_fraction` keeps a reproducible share of starting moments (all their horizons).
    """
    caps = stations.set_index("station_id")["capacity"]
    caps = caps[caps > 0]
    p = panel[panel["station_id"].astype(str).isin(caps.index)].reset_index(drop=True)
    if p.empty:
        return pd.DataFrame(columns=ROW_COLS)

    codes = p["station_id"].astype(str).astype("category")
    code = codes.cat.codes.to_numpy().astype("int64")
    slot = _slot_number(p["slot"])
    key = pd.Index(code * 10_000_000 + slot)

    def look(offset_slots: np.ndarray | int, col: str, at: np.ndarray, at_code: np.ndarray) -> np.ndarray:
        pos = key.get_indexer(at_code * 10_000_000 + at + offset_slots)
        vals = p[col].to_numpy().astype("float64")
        return np.where(pos >= 0, vals[np.clip(pos, 0, None)], np.nan)

    local = p["slot"].dt.tz_convert(NEW_YORK)
    minute_of_day = local.dt.hour * 60 + local.dt.minute
    is_anchor = (p["returning"].to_numpy() == 1) & (minute_of_day.to_numpy() % anchor_every_min == 0)
    if sample_fraction < 1.0:
        is_anchor &= np.random.default_rng(seed).random(len(p)) < sample_fraction
    a = np.flatnonzero(is_anchor)
    a_code, a_slot = code[a], slot[a]

    day = local.dt.tz_localize(None).dt.normalize()          # local calendar day, as datetime64
    first_day = day.min()
    a_day = day.iloc[a]
    a_local = local.iloc[a]
    base = pd.DataFrame({
        "station_id": codes.iloc[a].to_numpy(),
        "anchor": p["slot"].iloc[a].to_numpy(),
        "local_date": a_day.to_numpy(),
        "week": ((a_day - first_day).dt.days // 7).astype("int8").to_numpy(),
        "hour_local": (a_local.dt.hour + a_local.dt.minute / 60).astype("float32").to_numpy(),
        "day_of_week": a_local.dt.day_of_week.astype("int8").to_numpy(),
        "capacity": codes.iloc[a].map(caps).astype("int16").to_numpy(),
        "n": p["docks"].iloc[a].to_numpy().astype("float32"),
        "n_5ago": look(-1, "docks", a_slot, a_code).astype("float32"),
        "n_15ago": look(-3, "docks", a_slot, a_code).astype("float32"),
    })

    parts = []
    for h in horizons:
        future = look(h // 5, "docks", a_slot, a_code)
        returning = look(h // 5, "returning", a_slot, a_code)
        ok = ~np.isnan(future) & (returning == 1)
        part = base[ok].copy()
        part["h"] = np.int8(h)
        part["n_future"] = future[ok].astype("float32")
        parts.append(part)
    rows = pd.concat(parts, ignore_index=True)
    rows["station_id"] = rows["station_id"].astype("category")
    rows["anchor"] = pd.to_datetime(rows["anchor"], utc=True)
    rows["h"] = rows["h"].astype("int8")
    return rows.sort_values(["station_id", "anchor", "h"]).reset_index(drop=True)[ROW_COLS]


def week_start(first_day: pd.Timestamp, week: int) -> pd.Timestamp:
    """Midnight New York time at the start of `week` (weeks counted from first_day)."""
    return (pd.Timestamp(first_day) + pd.Timedelta(days=7 * week)).tz_localize(NEW_YORK).tz_convert("UTC")


def weekly_folds(rows: pd.DataFrame, first_test_week: int = FIRST_TEST_WEEK) -> list[dict]:
    """D3: for each week from `first_test_week` on, train on all earlier weeks and test on that week.

    Training rows whose answer time (anchor + h) falls at or after the test week's start are
    dropped, so no training answer comes from the test week.
    """
    first_day = min(rows["local_date"]) - timedelta(days=7 * int(rows["week"].min()))
    answer_time = rows["anchor"] + pd.to_timedelta(rows["h"], unit="min")
    folds = []
    for w in sorted(int(x) for x in rows["week"].unique() if x >= first_test_week):
        start = week_start(first_day, w)
        train = rows.index[(rows["week"] < w) & (answer_time < start)]
        test = rows.index[rows["week"] == w]
        folds.append({"test_week": w, "train": train, "test": test})
    return folds
