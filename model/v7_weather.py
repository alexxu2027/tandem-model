"""Challenger A (docs/model-challengers-protocol.md): weather at the arrival hour.

Three inputs, fixed in advance, no variations:
  rain_mm   precipitation in the arrival hour (mm)
  temp_f    temperature (F)
  wind_mph  wind speed at 10 m (mph)

History: Open-Meteo's historical archive (keyless), hourly, one point per area (the ~30 k-means areas
of v2_situation, the same areas the habits use). Requested in UTC (timezone=GMT), so the Nov 1 clock
change can't shift anything: the dock panel's slots are UTC too (v3.dense_panel t0).

Which hour: the hour whose stamp is the arrival time rounded down to the hour, i.e. stamp H stands for
[H, H+1). That is how the app reads its forecast (Tandem-App app/weather.py hours_covering), so
training and the app look up the same hour. (Open-Meteo's precipitation at stamp H is strictly the
hour before H; the app treats it the same way, so the two stay consistent.)

Training uses observed weather; the app will use a forecast, which is less exact. So any gain here
is a best case.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
START, END = "2026-10-13", "2026-12-13"        # a day either side of the panel and the final exam
COLUMNS = {"precipitation": "rain_mm", "temperature_2m": "temp_f", "wind_speed_10m": "wind_mph"}
FEATURES = list(COLUMNS.values())


def fetch(centres: np.ndarray, start: str = START, end: str = END) -> pd.DataFrame:
    """Hourly weather for each area centre, as rows (area, time_utc, rain_mm, temp_f, wind_mph)."""
    q = {
        "latitude": ",".join(f"{a:.4f}" for a in centres[:, 0]),
        "longitude": ",".join(f"{b:.4f}" for b in centres[:, 1]),
        "start_date": start, "end_date": end, "hourly": ",".join(COLUMNS),
        "timezone": "GMT", "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
        "precipitation_unit": "mm",
    }
    req = urllib.request.Request(ARCHIVE_URL + "?" + urllib.parse.urlencode(q),
                                 headers={"User-Agent": "tandem-model (student project)"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as res:
                payload = json.loads(res.read())
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(10)
    if isinstance(payload, dict):
        payload = [payload]
    parts = []
    for a, loc in enumerate(payload):
        h = loc["hourly"]
        df = pd.DataFrame({"area": a, "time_utc": pd.to_datetime(h["time"]).tz_localize("UTC")})
        for src, name in COLUMNS.items():
            df[name] = pd.to_numeric(pd.Series(h[src]), errors="coerce").astype("float32")
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def load(centres: np.ndarray, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    df = fetch(centres)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def row_weather(weather: pd.DataFrame, P: dict, R: dict, slots: np.ndarray,
                area: np.ndarray) -> dict[str, np.ndarray]:
    """Weather for each row at its dock's area and arrival hour (start + h minutes, rounded down)."""
    arrive = P["t0"] + pd.to_timedelta(slots.astype("int64") * 5 + R["h"].astype("int64"), unit="m")
    hour0 = weather["time_utc"].min()
    n_hours = int((weather["time_utc"].max() - hour0) / pd.Timedelta(hours=1)) + 1
    n_areas = int(weather["area"].max()) + 1
    hi = ((weather["time_utc"] - hour0) // pd.Timedelta(hours=1)).to_numpy()
    ri = ((arrive - hour0) // pd.Timedelta(hours=1)).to_numpy().astype("int64")
    a = area[R["station"]]
    ok = (a >= 0) & (ri >= 0) & (ri < n_hours)
    out = {}
    for name in FEATURES:
        grid = np.full((n_areas, n_hours), np.nan, dtype="float32")
        grid[weather["area"].to_numpy(), hi] = weather[name].to_numpy()
        v = np.full(len(ri), np.nan, dtype="float32")
        v[ok] = grid[a[ok], ri[ok]]
        out[name] = v
    return out
