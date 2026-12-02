"""Task 2: training rows for every arrival time, and the weekly rolling split (D1-D4)."""

import numpy as np
import pandas as pd
import pytest

from model.v2_rows import HORIZONS, build_rows, weekly_folds

START = pd.Timestamp("2026-11-20T21:00:00Z")  # Friday 4:00 PM in New York


def make_panel(stations=("A",), hours=3, start=START, docks=None, returning=1):
    """Every 5 minutes for `hours`; docks go 10, 11, 12 ... unless `docks` gives a function."""
    rows = []
    for sid in stations:
        for i in range(hours * 12):
            slot = start + pd.Timedelta(minutes=5 * i)
            d = docks(sid, i) if docks else 10 + i
            rows.append((sid, slot, d, 5, returning, 1))
    p = pd.DataFrame(rows, columns=["station_id", "slot", "docks", "bikes", "returning", "renting"])
    p["station_id"] = p["station_id"].astype("category")
    return p


def make_stations(capacity=100, ids=("A",)):
    return pd.DataFrame({"station_id": list(ids), "lat": 40.7, "lon": -74.0, "capacity": capacity})


def test_horizons_are_every_5_minutes_from_5_to_60():
    assert HORIZONS == [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]


def test_one_row_per_anchor_per_horizon_when_the_future_exists():
    rows = build_rows(make_panel(hours=2), make_stations(), anchor_every_min=60)
    first = rows[rows["anchor"] == START]
    assert sorted(first["h"]) == HORIZONS                    # 4:00 PM: answers up to 5:00 PM exist
    second = rows[rows["anchor"] == START + pd.Timedelta(hours=1)]
    assert sorted(second["h"]) == [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55]  # data ends at 5:55


def test_answer_is_the_docks_exactly_h_minutes_later():
    rows = build_rows(make_panel(hours=2), make_stations(), anchor_every_min=60)
    r = rows[(rows["anchor"] == START) & (rows["h"] == 35)].iloc[0]
    assert r["n"] == 10 and r["n_future"] == 10 + 7       # 35 minutes = 7 slots later


def test_history_is_5_and_15_minutes_back_and_missing_history_keeps_the_row():
    rows = build_rows(make_panel(hours=2), make_stations(), anchor_every_min=60)
    first = rows[rows["anchor"] == START].iloc[0]
    assert np.isnan(first["n_5ago"]) and np.isnan(first["n_15ago"])
    later = rows[rows["anchor"] == START + pd.Timedelta(hours=1)].iloc[0]
    assert later["n_5ago"] == 10 + 11 and later["n_15ago"] == 10 + 9


def test_all_hours_and_days_are_kept():
    overnight = START + pd.Timedelta(hours=7)                   # 11:00 PM Friday -> past midnight
    rows = build_rows(make_panel(hours=6, start=overnight), make_stations(), anchor_every_min=60)
    assert set(rows["hour_local"].round()) >= {23, 0, 1, 2, 3}
    assert set(rows["day_of_week"]) == {4, 5}                   # Friday and Saturday


def test_local_time_uses_new_york():
    t = pd.Timestamp("2026-11-21T03:30:00Z")                    # Friday 10:30 PM in New York (EST)
    rows = build_rows(make_panel(hours=2, start=t), make_stations(), anchor_every_min=30)
    r = rows[rows["anchor"] == t].iloc[0]
    assert r["hour_local"] == 22.5 and r["day_of_week"] == 4
    assert pd.Timestamp(r["local_date"]) == pd.Timestamp("2026-11-20")


def test_stations_without_capacity_are_dropped():
    panel = make_panel(stations=("A", "B", "C"), hours=2)
    stations = pd.DataFrame({"station_id": ["A", "B"], "lat": 40.7, "lon": -74.0, "capacity": [30, 0]})
    rows = build_rows(panel, stations, anchor_every_min=60)
    assert set(rows["station_id"]) == {"A"}                     # B capacity 0, C unknown
    assert (rows["capacity"] == 30).all()


def test_rows_need_the_station_accepting_returns_now_and_at_arrival():
    panel = make_panel(hours=2)
    panel.loc[panel["slot"] == START + pd.Timedelta(minutes=30), "returning"] = 0
    rows = build_rows(panel, make_stations(), anchor_every_min=60)
    first = rows[rows["anchor"] == START]
    assert 30 not in set(first["h"]) and 25 in set(first["h"])
    assert len(build_rows(make_panel(hours=2, returning=0), make_stations(), anchor_every_min=60)) == 0


def test_anchor_every_thins_the_starting_moments():
    every_15 = build_rows(make_panel(hours=2), make_stations(), anchor_every_min=15)
    assert set(every_15["anchor"].dt.minute) == {0, 15, 30, 45}


def test_sampling_is_reproducible_and_keeps_all_horizons_of_a_moment():
    panel = make_panel(stations=tuple("ABCDEFGHIJ"), hours=2)
    st = make_stations(ids=tuple("ABCDEFGHIJ"))
    a = build_rows(panel, st, anchor_every_min=15, sample_fraction=0.5, seed=1)
    b = build_rows(panel, st, anchor_every_min=15, sample_fraction=0.5, seed=1)
    pd.testing.assert_frame_equal(a, b)
    full = build_rows(panel, st, anchor_every_min=15)
    assert 0.3 < len(a) / len(full) < 0.7
    per_moment = a.groupby(["station_id", "anchor"], observed=True)["h"].nunique()
    full_per_moment = full.groupby(["station_id", "anchor"], observed=True)["h"].nunique()
    assert (per_moment == full_per_moment.loc[per_moment.index]).all()


def test_week_number_counts_from_the_first_local_day():
    panel = make_panel(hours=24 * 15, start=pd.Timestamp("2026-10-14T04:00:00Z"))  # midnight Oct 14 NY
    rows = build_rows(panel, make_stations(), anchor_every_min=24 * 60)
    by_date = rows.drop_duplicates("local_date").set_index("local_date")["week"]
    by_date.index = pd.to_datetime(by_date.index)
    assert by_date[pd.Timestamp("2026-10-14")] == 0
    assert by_date[pd.Timestamp("2026-10-20")] == 0
    assert by_date[pd.Timestamp("2026-10-21")] == 1
    assert by_date[pd.Timestamp("2026-10-28")] == 2


def fold_rows():
    """Four weeks of rows, anchors every hour, from midnight Oct 14 (New York)."""
    panel = make_panel(hours=24 * 28, start=pd.Timestamp("2026-10-14T04:00:00Z"), docks=lambda s, i: i % 50)
    return build_rows(panel, make_stations(), anchor_every_min=60)


def test_weekly_folds_test_each_week_after_the_first_three():
    rows = fold_rows()
    folds = weekly_folds(rows, first_test_week=3)
    assert [f["test_week"] for f in folds] == [3]
    seven = rows.copy()
    seven["week"] = seven["week"] + 3                            # pretend there are 7 weeks
    assert [f["test_week"] for f in weekly_folds(seven, first_test_week=3)] == [3, 4, 5, 6]


def test_training_rows_never_see_the_test_week():
    rows = fold_rows()
    fold = weekly_folds(rows, first_test_week=3)[0]
    train, test = rows.loc[fold["train"]], rows.loc[fold["test"]]
    assert (train["week"] < 3).all() and (test["week"] == 3).all()
    test_start = test["anchor"].min()
    assert (train["anchor"] + pd.to_timedelta(train["h"], unit="min") < test_start).all()
    # rows just before the boundary whose answer lands in the test week were dropped
    last_hour = train["anchor"].max()
    assert last_hour + pd.Timedelta(minutes=60) <= test_start + pd.Timedelta(minutes=60)
    dropped = rows[(rows["week"] < 3) & (rows["anchor"] + pd.to_timedelta(rows["h"], unit="min") >= test_start)]
    assert len(dropped) > 0 and not dropped.index.isin(train.index).any()


def test_rows_have_exactly_these_columns():
    rows = build_rows(make_panel(hours=2), make_stations(), anchor_every_min=60)
    assert list(rows.columns) == ["station_id", "anchor", "local_date", "week", "hour_local", "day_of_week",
                                  "capacity", "n", "n_5ago", "n_15ago", "h", "n_future"]


def test_rows_are_stored_compactly():
    rows = build_rows(make_panel(hours=2), make_stations(), anchor_every_min=60)
    assert isinstance(rows["station_id"].dtype, pd.CategoricalDtype)
    assert str(rows["local_date"].dtype).startswith("datetime64")      # not Python date objects
    for col in ("n", "n_5ago", "n_15ago", "n_future", "hour_local"):
        assert rows[col].dtype == "float32", col
    for col in ("h", "day_of_week", "week"):
        assert rows[col].dtype == "int8", col
    assert rows["capacity"].dtype == "int16"


def test_sampling_decision_constants():
    from model.v2_rows import ANCHOR_EVERY_MIN, EXPERIMENT_SAMPLE, FINAL_SAMPLE, SEED
    assert ANCHOR_EVERY_MIN == 15 and FINAL_SAMPLE == 0.25 and EXPERIMENT_SAMPLE == 0.10 and SEED == 42
