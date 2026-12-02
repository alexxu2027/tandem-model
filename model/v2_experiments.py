"""Model v2: run the weekly test rounds for one setup (D3, D14).

A setup ("config") changes one thing from BASE at a time:
  formulas     "group" (420, D11) or "situation" (14)
  blend        station-habit blend days (D8: 3)
  max_h_train  longest arrival time used for training (D2: 60); scoring always uses every row
  trend5       include the 5-minute trend (D12: True)
For each test week: habits from the weeks before it, fit on those weeks, predict the test week with
v2, v1 (as Tandem-App uses it), "no change" and the training average.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from model.v2_data import load_panel, load_stations
from model.v2_evaluate import no_change_predict, training_average_predict, v1_predict
from model.v2_model import fit, predict
from model.v2_rows import ANCHOR_EVERY_MIN, build_rows, week_start, weekly_folds
from model.v2_situation import N_AREAS, assign_areas, compute_habits, fit_areas, habit_for, situation

BASE = {"name": "v2 (as decided)", "formulas": "group", "blend": 3, "max_h_train": 60, "trend5": True}


def prepare_from(panel: pd.DataFrame, stations: pd.DataFrame, sample_fraction: float,
                 n_areas: int = N_AREAS, anchor_every_min: int = ANCHOR_EVERY_MIN) -> dict:
    """Everything the rounds share: rows with situation and area, the areas, the panel."""
    st = stations[stations["capacity"] > 0].copy()
    centers = fit_areas(st, k=n_areas)
    st["area"] = assign_areas(st["lat"], st["lon"], centers)
    area_of = dict(zip(st["station_id"].astype(str), st["area"].astype(int)))
    rows = build_rows(panel, stations, anchor_every_min=anchor_every_min, sample_fraction=sample_fraction)
    rows["situation"] = situation(rows["day_of_week"].to_numpy(), rows["hour_local"].to_numpy())
    rows["area"] = rows["station_id"].astype(str).map(area_of).astype("int16")
    first_day = min(rows["local_date"])
    return {"panel": panel, "rows": rows, "area_of": area_of, "centers": centers, "first_day": first_day,
            "n_areas": n_areas}


def prepare(data_dir: Path, sample_fraction: float, cache_dir: Path | None = None) -> dict:
    return prepare_from(load_panel(data_dir, cache_dir=cache_dir), load_stations(data_dir), sample_fraction)


def _without_trend5(rows: pd.DataFrame) -> pd.DataFrame:
    """Make the 5-minute trend 0 everywhere (keeping the missing-history flag), so fit skips it."""
    r = rows.copy()
    r["n_5ago"] = r["n_5ago"].where(r["n_5ago"].isna(), r["n"])
    return r


def run_config(ctx: dict, config: dict) -> pd.DataFrame:
    """Test-week predictions for every model under `config`, one row per test row."""
    rows = ctx["rows"] if config.get("trend5", True) else _without_trend5(ctx["rows"])
    out = []
    for fold in weekly_folds(rows):
        start = week_start(ctx["first_day"], fold["test_week"])
        habits = compute_habits(ctx["panel"], ctx["area_of"], train_end=start, blend_days=config["blend"])
        train = rows.loc[fold["train"]]
        train = train[train["h"] <= config["max_h_train"]].copy()
        test = rows.loc[fold["test"]].copy()
        train["habit"] = habit_for(train, habits, ctx["area_of"])
        test["habit"] = habit_for(test, habits, ctx["area_of"])
        params = fit(train, n_areas=ctx["n_areas"])
        if config["formulas"] == "situation":
            params["group"][:] = params["situation"][:, None, :]
        test["v2"] = predict(params, test).astype("float32")
        test["v1"] = v1_predict(test).astype("float32")
        test["no_change"] = no_change_predict(test).astype("float32")
        test["train_average"] = training_average_predict(test, train["n_future"].mean()).astype("float32")
        test["test_week"] = fold["test_week"]
        out.append(test[["station_id", "anchor", "local_date", "test_week", "hour_local", "day_of_week",
                         "situation", "area", "h", "n", "n_future", "v2", "v1", "no_change", "train_average"]])
    return pd.concat(out, ignore_index=True)
