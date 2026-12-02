"""Model v2, step 1: the recorded Citi Bike feed as a 5-minute panel.

Each hourly file in tandem-data starts with a full snapshot of every station and
then only lists stations whose numbers changed. So inside a file, a station's
value carries forward from one snapshot to the next. Slots where no snapshot was
taken (the collector ran late) are left out, never invented.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

STATUS_COLS = ["fetched_at", "station_id", "bikes_available", "docks_available",
               "is_installed", "is_renting", "is_returning"]
PANEL_COLS = ["station_id", "slot", "docks", "bikes", "returning", "renting"]


def status_files(data_dir: Path) -> list[Path]:
    return sorted((Path(data_dir) / "citibike" / "station_status").glob("*/*.csv"))


def file_to_panel(path: Path) -> pd.DataFrame:
    """One hourly file -> one row per station per snapshot taken in that file."""
    df = pd.read_csv(path, usecols=STATUS_COLS, dtype={"station_id": str})
    if df.empty:
        return pd.DataFrame(columns=PANEL_COLS)
    df["slot"] = pd.to_datetime(df["fetched_at"], utc=True).dt.floor("5min")
    df = df.drop_duplicates(["station_id", "slot"], keep="last").set_index(["station_id", "slot"])
    grid = pd.MultiIndex.from_product(
        [df.index.get_level_values(0).unique(), sorted(df.index.get_level_values(1).unique())],
        names=["station_id", "slot"])
    full = df.drop(columns="fetched_at").reindex(grid).groupby(level="station_id").ffill()
    full = full.dropna(subset=["docks_available"]).reset_index()
    full = full[full["is_installed"] == 1]
    return pd.DataFrame({
        "station_id": full["station_id"].astype(str),
        "slot": full["slot"],
        "docks": full["docks_available"].astype("int16"),
        "bikes": full["bikes_available"].astype("int16"),
        "returning": full["is_returning"].astype("int8"),
        "renting": full["is_renting"].astype("int8"),
    })


def load_panel(data_dir: Path, cache_dir: Path | None = None) -> pd.DataFrame:
    """Every recorded snapshot as (station_id, slot, docks, bikes, returning, renting).

    With cache_dir, the result is saved as parquet named after the newest file, so a
    rerun on the same recordings skips the CSVs.
    """
    files = status_files(data_dir)
    cache = None
    if cache_dir is not None and files:
        cache = Path(cache_dir) / f"panel-{files[-1].parent.name}-{files[-1].stem}-{len(files)}.parquet"
        if cache.exists():
            return pd.read_parquet(cache)
    parts = [file_to_panel(f) for f in files]
    panel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=PANEL_COLS)
    panel = (panel.drop_duplicates(["station_id", "slot"], keep="last")
             .sort_values(["station_id", "slot"]).reset_index(drop=True))
    panel["station_id"] = panel["station_id"].astype("category")  # ~2,500 ids repeated 30M+ times
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(cache, index=False)
    return panel


def load_stations(data_dir: Path) -> pd.DataFrame:
    """Latest known lat, lon and capacity per station (newest stations file wins)."""
    files = sorted((Path(data_dir) / "citibike" / "stations").glob("*.csv"))
    frames = [pd.read_csv(f, usecols=["station_id", "lat", "lon", "capacity"], dtype={"station_id": str})
              for f in files]
    stations = pd.concat(frames).drop_duplicates("station_id", keep="last")
    return stations.set_index("station_id")[["lat", "lon", "capacity"]].reset_index()
