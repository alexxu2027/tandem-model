"""Model v2, step 3: when and where. Decisions D5-D8 (docs/model-v2-decisions.md).

  D6 day types:  Mon-Thu, Friday, Weekend
  D5 blocks:     Mon-Thu and Friday: overnight 0-6, morning rush 6-10, midday 10-16,
                 evening rush 16-20, evening 20-24.  Weekend: late night 0-4, early morning 4-9,
                 daytime 9-19, evening 19-24.  -> 14 situations
  D7 areas:      about 30 clusters of nearby stations (k-means on location)
  D8 habit:      each station's average change in free docks per minute, by day type and local
                 hour, from training weeks only, blended toward its area's average:
                 (days x own + BLEND_DAYS x area) / (days + BLEND_DAYS)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NEW_YORK = "America/New_York"
DAY_TYPES = ["Mon-Thu", "Friday", "Weekend"]
WEEKDAY_BLOCKS = ["overnight", "morning rush", "midday", "evening rush", "evening"]
WEEKDAY_EDGES = [6, 10, 16, 20]
WEEKEND_BLOCKS = ["late night", "early morning", "daytime", "evening"]
WEEKEND_EDGES = [4, 9, 19]
SITUATIONS = ([f"Mon-Thu {b}" for b in WEEKDAY_BLOCKS] + [f"Friday {b}" for b in WEEKDAY_BLOCKS]
              + [f"Weekend {b}" for b in WEEKEND_BLOCKS])
N_AREAS = 30
BLEND_DAYS = 3
KM_PER_LAT = 110.57
KM_PER_LON = 111.32 * np.cos(np.radians(40.73))


def day_type(day_of_week: np.ndarray) -> np.ndarray:
    """0 = Mon-Thu, 1 = Friday, 2 = Weekend (Monday is 0)."""
    dow = np.asarray(day_of_week)
    return np.where(dow <= 3, 0, np.where(dow == 4, 1, 2)).astype("int8")


def situation(day_of_week: np.ndarray, hour_local: np.ndarray) -> np.ndarray:
    """Index into SITUATIONS for each (day of week, local hour as a decimal)."""
    dt = day_type(day_of_week)
    hour = np.asarray(hour_local, dtype="float64")
    weekday_block = np.searchsorted(WEEKDAY_EDGES, hour, side="right")
    weekend_block = np.searchsorted(WEEKEND_EDGES, hour, side="right")
    return np.where(dt == 0, weekday_block, np.where(dt == 1, 5 + weekday_block, 10 + weekend_block)).astype("int8")


def _km(lat, lon) -> np.ndarray:
    return np.column_stack([np.asarray(lat, float) * KM_PER_LAT, np.asarray(lon, float) * KM_PER_LON])


def fit_areas(stations: pd.DataFrame, k: int = N_AREAS, seed: int = 42, iterations: int = 100) -> np.ndarray:
    """k-means on station locations (in km). Returns the k area centres as [[lat, lon], ...]."""
    s = stations[stations["capacity"] > 0]
    pts = _km(s["lat"], s["lon"])
    rng = np.random.default_rng(seed)
    centers = [pts[rng.integers(len(pts))]]
    for _ in range(1, k):                                      # k-means++ start
        d2 = np.min(((pts[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        centers.append(pts[rng.choice(len(pts), p=d2 / d2.sum())])
    centers = np.array(centers)
    for _ in range(iterations):
        label = np.argmin(((pts[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        new = np.array([pts[label == j].mean(axis=0) if (label == j).any() else centers[j] for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return np.column_stack([centers[:, 0] / KM_PER_LAT, centers[:, 1] / KM_PER_LON])


def assign_areas(lat, lon, centers: np.ndarray) -> np.ndarray:
    """Nearest area centre for each location."""
    pts, c = _km(lat, lon), _km(centers[:, 0], centers[:, 1])
    return np.argmin(((pts[:, None, :] - c[None]) ** 2).sum(-1), axis=1).astype("int16")


def compute_habits(panel: pd.DataFrame, area_of: dict, train_end: pd.Timestamp,
                   blend_days: int = BLEND_DAYS) -> dict:
    """Habits from snapshots before `train_end` only.

    A 5-minute change is credited to the local hour and day type of its starting snapshot.
    Returns {"station": DataFrame[(station_id, day_type, hour) -> rate, days, blended],
             "area": Series[(area, day_type, hour) -> rate]}; rates are free docks per minute.
    """
    p = panel[(panel["slot"] < train_end) & (panel["returning"] == 1)]
    ids = p["station_id"].astype("category")
    code = ids.cat.codes.to_numpy()
    slot = p["slot"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()   # plain UTC times
    order = np.lexsort((slot, code))                         # by station, then time (no text copies)
    code, slot = code[order], slot[order]
    docks = p["docks"].to_numpy("float64")[order]
    ok = np.r_[(code[1:] == code[:-1]) & ((slot[1:] - slot[:-1]) == np.timedelta64(5, "m")), False]
    chg = np.r_[docks[1:] - docks[:-1], 0.0]
    local = pd.DatetimeIndex(slot[ok]).tz_localize("UTC").tz_convert(NEW_YORK)
    names = np.asarray(ids.cat.categories.astype(str))
    d = pd.DataFrame({
        "station_id": pd.Categorical.from_codes(code[ok], categories=names),
        "day_type": day_type(local.day_of_week.to_numpy()),
        "hour": local.hour.to_numpy().astype("int8"),
        "date": local.tz_localize(None).normalize().to_numpy(),
        "chg": chg[ok],
    })
    d["area"] = d["station_id"].map(area_of).astype("float64")
    station = d.groupby(["station_id", "day_type", "hour"], observed=True).agg(rate=("chg", "mean"), days=("date", "nunique"))
    station.index = station.index.set_levels(station.index.levels[0].astype(str), level=0)
    station["rate"] /= 5
    area = d.dropna(subset=["area"]).groupby(["area", "day_type", "hour"])["chg"].mean() / 5
    area.index = area.index.set_levels(area.index.levels[0].astype(int), level=0)
    keys = pd.MultiIndex.from_arrays([
        station.index.get_level_values(0).map(area_of).fillna(-1).astype(int),
        station.index.get_level_values(1), station.index.get_level_values(2)])
    area_rate = area.reindex(keys).fillna(0.0).to_numpy()
    station["blended"] = (station["days"] * station["rate"] + blend_days * area_rate) / (station["days"] + blend_days)
    return {"station": station, "area": area}


def habit_for(rows: pd.DataFrame, habits: dict, area_of: dict) -> np.ndarray:
    """Blended habit for each row (station_id, day_of_week, hour_local).

    Falls back to the area's average for stations or hours with no own data, then to 0.
    """
    sid = rows["station_id"].astype(str).to_numpy()
    dt = day_type(rows["day_of_week"].to_numpy())
    hour = np.floor(rows["hour_local"].to_numpy()).astype("int8")
    own = habits["station"]["blended"].reindex(pd.MultiIndex.from_arrays([sid, dt, hour])).to_numpy()
    areas = pd.Series(sid).map(area_of).fillna(-1).astype(int).to_numpy()
    fallback = habits["area"].reindex(pd.MultiIndex.from_arrays([areas, dt, hour])).fillna(0.0).to_numpy()
    return np.where(np.isnan(own), fallback, own)
