"""Model v6 test: new inputs for the v5 trees, from columns the recordings already have.

The v5 trees (model/v4_gbt.py) see only the dock's own numbers. Candidates, each one live in Citi Bike's
feed so the app can compute it at plan time:

  neighbours  nbr_fill   share of the 5 nearest docks' (within 600 m) spaces that hold the count now
                         (free docks for the docks model, bikes for the bikes model)
              nbr_t15    change in those neighbours' total count over the last 15 minutes
                         (both over the neighbours recorded at that moment; one missing neighbour
                         doesn't blank the input)
              Same neighbours as the app's "Filling fast nearby" note (Tandem-App app/nearby.py).
  broken      docks_disabled, bikes_disabled   out of service / broken at this dock now
  ebikes      ebikes     e-bikes at this dock now (bikes model only; they are part of the bike count)

Rows are exactly v4/v5's (v4_gbt.day_rows: 15-minute starting moments, 10% random draw), so every
variant is scored on the same test rows as the shipped trees.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from model.v2_data import status_files

NEIGHBOURS, MAX_METERS = 5, 600.0
# The v3-v5 panel (run_v3.PANEL, Oct 14 - Dec 1): the 1,241 recordings up to this one.
PANEL_LAST = ("2026-12-02", "004021")
EXTRA_COLS = {"docks_disabled": "docks_disabled", "bikes_disabled": "bikes_disabled",
              "ebikes_available": "ebikes"}
KM_PER_LAT = 110.57
KM_PER_LON = 111.32 * np.cos(np.radians(40.73))

GROUPS = {
    "neighbours": ["nbr_fill", "nbr_t15"],
    "broken": ["docks_disabled", "bikes_disabled"],
    "ebikes": ["ebikes"],
}
VARIANTS = {
    "docks": {"today": [], "neighbours": ["neighbours"], "broken": ["broken"],
              "all": ["neighbours", "broken"]},
    "bikes": {"today": [], "neighbours": ["neighbours"], "broken": ["broken"], "ebikes": ["ebikes"],
              "all": ["neighbours", "broken", "ebikes"]},
}


def variant_features(count: str, variant: str) -> list[str]:
    return [f for g in VARIANTS[count][variant] for f in GROUPS[g]]


# ---------------------------------------------------------------- recordings
def panel_files(data_dir: Path, last: tuple[str, str] = PANEL_LAST) -> list[Path]:
    return [f for f in status_files(data_dir) if (f.parent.name, f.stem) <= last]


def file_extra(path: Path) -> pd.DataFrame:
    """One hourly file -> broken / e-bike counts per station per snapshot, carried forward like
    v2_data.file_to_panel (a file lists a full snapshot, then only stations that changed)."""
    head = pd.read_csv(path, nrows=0).columns
    cols = ["fetched_at", "station_id", "is_installed"] + [c for c in EXTRA_COLS if c in head]
    df = pd.read_csv(path, usecols=cols, dtype={"station_id": str})
    for c in EXTRA_COLS:
        if c not in df:
            df[c] = np.nan
    out_cols = ["station_id", "slot", *EXTRA_COLS.values()]
    if df.empty:
        return pd.DataFrame(columns=out_cols)
    df["slot"] = pd.to_datetime(df["fetched_at"], utc=True).dt.floor("5min")
    df = df.drop_duplicates(["station_id", "slot"], keep="last").set_index(["station_id", "slot"])
    grid = pd.MultiIndex.from_product(
        [df.index.get_level_values(0).unique(), sorted(df.index.get_level_values(1).unique())],
        names=["station_id", "slot"])
    full = df.drop(columns="fetched_at").reindex(grid).groupby(level="station_id").ffill()
    full = full.dropna(subset=["is_installed"]).reset_index()
    full = full[full["is_installed"] == 1]
    out = pd.DataFrame({"station_id": full["station_id"].astype(str), "slot": full["slot"]})
    for src, name in EXTRA_COLS.items():
        out[name] = full[src].astype("float32")
    return out


def load_extra(files: list[Path], cache: Path | None = None) -> pd.DataFrame:
    if cache is not None and cache.exists():
        return pd.read_parquet(cache)
    parts = [file_extra(f) for f in files]
    df = (pd.concat(parts, ignore_index=True).drop_duplicates(["station_id", "slot"], keep="last")
          .reset_index(drop=True))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache, index=False)
    return df


def dense_extra(extra: pd.DataFrame, P: dict) -> dict[str, np.ndarray]:
    """The extra counts as (stations, slots) arrays lined up with P (NaN where not recorded)."""
    N, T = P["docks"].shape
    pos = {s: i for i, s in enumerate(P["ids"])}
    row = extra["station_id"].astype(str).map(pos)
    slot = ((extra["slot"] - P["t0"]) // pd.Timedelta(minutes=5)).to_numpy()
    ok = (row.notna().to_numpy() & (slot >= 0) & (slot < T))
    r, s = row[ok].astype("int64").to_numpy(), slot[ok].astype("int64")
    out = {}
    for name in EXTRA_COLS.values():
        a = np.full((N, T), np.nan, dtype="float32")
        a[r, s] = extra[name].to_numpy()[ok]
        out[name] = a
    return out


# ---------------------------------------------------------------- neighbours
def neighbours(lat: np.ndarray, lon: np.ndarray, k: int = NEIGHBOURS, max_m: float = MAX_METERS) -> np.ndarray:
    """(stations, k) indices of each station's k nearest others within max_m metres, nearest first;
    -1 where there are fewer. Flat-earth metres, as v5_docks.xy (fine across New York)."""
    xy = np.stack([np.asarray(lon, float) * KM_PER_LON * 1000, np.asarray(lat, float) * KM_PER_LAT * 1000], -1)
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    idx = np.argsort(d, axis=1)[:, :k]
    near = np.take_along_axis(d, idx, 1) <= max_m
    return np.where(near, idx, -1)


def neighbour_arrays(count: np.ndarray, capacity: np.ndarray, nb: np.ndarray) -> dict[str, np.ndarray]:
    """nbr_fill and nbr_t15 as (stations, slots), from the neighbours that were recorded at that moment
    (as the app would: it uses whichever neighbours the live feed reports).

    nbr_fill  their count / their spaces, over the neighbours recorded now
    nbr_t15   sum of their 15-minute changes, over the neighbours recorded now and 15 minutes ago
    NaN when no neighbour qualifies, or the station has none within range (LightGBM: missing)."""
    N, T = count.shape
    total = np.zeros((N, T), dtype="float32")
    cap = np.zeros((N, T), dtype="float32")
    t15 = np.zeros((N, T), dtype="float32")
    n15 = np.zeros((N, T), dtype="int8")
    for j in range(nb.shape[1]):
        col = nb[:, j]
        on = np.flatnonzero(col >= 0)
        c = count[col[on]]
        seen = ~np.isnan(c)
        total[on] += np.where(seen, c, 0)
        cap[on] += np.where(seen, capacity[col[on]][:, None], 0).astype("float32")
        d = np.full_like(c, np.nan)
        d[:, 3:] = c[:, 3:] - c[:, :-3]
        both = ~np.isnan(d)
        t15[on] += np.where(both, d, 0)
        n15[on] += both
    with np.errstate(invalid="ignore", divide="ignore"):
        fill = np.where(cap > 0, total / cap, np.nan).astype("float32")
    t15[n15 == 0] = np.nan
    return {"nbr_fill": fill, "nbr_t15": t15}


# ---------------------------------------------------------------- rows
def row_slots(P: dict, R: dict) -> np.ndarray:
    """Global slot of each row's starting moment: a day's slots are contiguous, so first slot + col."""
    first = np.array([np.flatnonzero(P["day"] == d)[0] for d in range(len(P["days"]))])
    return first[R["day"]] + R["col"]


def row_features(arrays: dict[str, np.ndarray], R: dict, slots: np.ndarray) -> dict[str, np.ndarray]:
    return {k: a[R["station"], slots].astype("float32") for k, a in arrays.items()}
