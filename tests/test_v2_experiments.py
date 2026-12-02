"""Task 5: the weekly-round runner used for D14's experiments."""

import numpy as np
import pandas as pd

from model.v2_experiments import BASE, prepare_from, run_config


def synthetic(weeks=4, stations=6):
    """Stations that fill on weekday mornings and empty in the evening, every 5 minutes."""
    start = pd.Timestamp("2026-10-14T04:00:00Z")              # midnight Oct 14, New York
    slots = pd.date_range(start, periods=weeks * 7 * 288, freq="5min")
    local_hour = slots.tz_convert("America/New_York").hour
    rows = []
    for s in range(stations):
        swing = np.where((local_hour >= 7) & (local_hour < 10), -0.4, np.where((local_hour >= 16) & (local_hour < 19), 0.4, 0))
        docks = np.clip(20 + np.cumsum(swing * (1 + s % 3)) % 25, 0, 30)
        rows.append(pd.DataFrame({"station_id": f"S{s}", "slot": slots, "docks": docks.round(),
                                  "bikes": 5, "returning": 1, "renting": 1}))
    panel = pd.concat(rows, ignore_index=True)
    panel["station_id"] = panel["station_id"].astype("category")
    st = pd.DataFrame({"station_id": [f"S{s}" for s in range(stations)], "lat": 40.70 + 0.01 * np.arange(stations),
                       "lon": -74.0, "capacity": 30})
    return panel, st


def test_run_config_scores_each_test_week_for_v2_and_the_baselines():
    panel, st = synthetic()
    ctx = prepare_from(panel, st, sample_fraction=1.0, n_areas=2, anchor_every_min=60)
    out = run_config(ctx, BASE)
    assert sorted(out["test_week"].unique()) == [3]
    assert set(out.columns) >= {"v2", "v1", "no_change", "train_average", "n_future", "h", "situation", "area"}
    assert len(out) > 0 and out["v2"].between(0, 30).all()


def test_situation_only_and_trend5_off_variants_run():
    panel, st = synthetic()
    ctx = prepare_from(panel, st, sample_fraction=1.0, n_areas=2, anchor_every_min=60)
    a = run_config(ctx, {**BASE, "formulas": "situation"})
    b = run_config(ctx, {**BASE, "trend5": False})
    c = run_config(ctx, {**BASE, "max_h_train": 45})
    assert len(a) == len(b) == len(c)                          # same test rows, different models
    assert not np.allclose(a["v2"], run_config(ctx, BASE)["v2"])
