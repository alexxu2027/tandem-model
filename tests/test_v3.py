"""Model v3: running totals must give exactly v2's formulas and predictions (S1, D3, D8, D7b)."""

import numpy as np
import pandas as pd
import pytest

from model.v2_evaluate import V1, v1_predict
from model.v2_model import fit, predict
from model.v2_rows import build_rows, week_start, weekly_folds
from model.v2_situation import compute_habits, habit_for, situation
from model import v3

N_STATIONS, N_AREAS = 6, 2


def synthetic(days=29, seed=0):
    """A small recorded feed crossing the Nov 1 clock change, with gaps and closed docks."""
    rng = np.random.default_rng(seed)
    slots = pd.date_range("2026-10-20 12:00", periods=days * 288, freq="5min", tz="UTC")
    rows = []
    for i in range(N_STATIONS):
        cap = 20 + 5 * i
        hour = slots.tz_convert("America/New_York").hour.to_numpy()
        drift = np.where((hour >= 7) & (hour < 10), -1 if i % 2 else 1, 0) * (i + 1) * 0.3
        walk = np.clip(np.round(cap / 2 + np.cumsum(rng.normal(drift, 1.2))), 0, cap)
        docks = np.clip(walk + rng.integers(-1, 2, len(slots)), 0, cap).astype("int16")
        keep = rng.random(len(slots)) > 0.03                   # the collector missed 3% of slots
        rows.append(pd.DataFrame({"station_id": f"s{i}", "slot": slots[keep], "docks": docks[keep],
                                  "bikes": (cap - docks)[keep],
                                  "returning": (rng.random(keep.sum()) > 0.02).astype("int8"),
                                  "renting": np.int8(1)}))
    panel = pd.concat(rows, ignore_index=True)
    panel["station_id"] = panel["station_id"].astype("category")
    stations = pd.DataFrame({"station_id": [f"s{i}" for i in range(N_STATIONS)],
                             "lat": 40.7, "lon": -74.0, "capacity": [20 + 5 * i for i in range(N_STATIONS)]})
    area_of = {f"s{i}": i % N_AREAS for i in range(N_STATIONS)}
    return panel, stations, area_of


@pytest.fixture(scope="module")
def setup():
    panel, stations, area_of = synthetic()
    P = v3.dense_panel(panel, stations)
    parts = [v3.day_totals(P, d) for d in range(len(P["days"]))]
    store = {k: np.stack([p[k] for p in parts]) for k in parts[0]}
    rows = build_rows(panel, stations, anchor_every_min=5, sample_fraction=1.0)
    rows["situation"] = situation(rows["day_of_week"].to_numpy(), rows["hour_local"].to_numpy())
    rows["area"] = rows["station_id"].astype(str).map(area_of).astype("int16")
    area = np.array([area_of[s] for s in P["ids"]])
    return panel, stations, area_of, P, store, rows, area


def v2_round(panel, area_of, rows, test_week):
    fold = next(f for f in weekly_folds(rows) if f["test_week"] == test_week)
    start = week_start(min(rows["local_date"]), test_week)
    habits = compute_habits(panel, area_of, train_end=start)
    train, test = rows.loc[fold["train"]].copy(), rows.loc[fold["test"]].copy()
    train["habit"] = habit_for(train, habits, area_of)
    test["habit"] = habit_for(test, habits, area_of)
    return fit(train, n_areas=N_AREAS), test


def v3_round(P, store, area, train, group=None, n_groups=N_AREAS):
    C = v3.train_totals(store, train, P["day_type"])
    H = v3.habits(store, train, P["day_type"], area, N_AREAS)
    group = area if group is None else group
    XtX, Xty, yy, n = v3.group_equations(C, H, group, n_groups)
    return v3.fit_groups(XtX, Xty, n, n_groups), H, (XtX, Xty, yy, n)


def test_totals_reproduce_v2_formulas_on_a_weekly_round(setup):
    panel, stations, area_of, P, store, rows, area = setup
    params2, _ = v2_round(panel, area_of, rows, test_week=3)
    params3, _, _ = v3_round(P, store, area, P["week"] < 3)
    np.testing.assert_array_equal(params3["rows"], params2["rows"])
    np.testing.assert_array_equal(params3["fallback"], params2["fallback"])
    np.testing.assert_allclose(params3["situation"], params2["situation"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(params3["group"], params2["group"], rtol=1e-6, atol=1e-8)


def test_predictions_match_v2_and_v1(setup):
    panel, stations, area_of, P, store, rows, area = setup
    params2, test = v2_round(panel, area_of, rows, test_week=3)
    params3, H, _ = v3_round(P, store, area, P["week"] < 3)
    t0 = panel["slot"].min()
    want2, want1 = predict(params2, test), v1_predict(test)
    st = np.searchsorted(P["ids"], test["station_id"].astype(str).to_numpy())
    slot = ((test["anchor"] - t0) // pd.Timedelta(minutes=5)).to_numpy()
    got2, got1 = np.full(len(test), np.nan), np.full(len(test), np.nan)
    for d in np.flatnonzero(P["week"] == 3):
        inp = v3.day_inputs(P, d)
        c = v3.gather(params3["group"], inp, area)
        Hs = H[:, inp["day_type"], inp["hour"]]
        col = {s: j for j, s in enumerate(inp["A"])}
        for h in sorted(test["h"].unique()):
            pr, p1 = v3.predict(c, inp, Hs, int(h)), v3.v1_day(inp, int(h), V1)
            sel = np.flatnonzero((test["h"].to_numpy() == h) & np.isin(slot, inp["A"]))
            j = np.array([col[s] for s in slot[sel]])
            got2[sel], got1[sel] = pr[st[sel], j], p1[st[sel], j]
    assert not np.isnan(got2).any()
    np.testing.assert_allclose(got2, want2, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got1, want1, rtol=1e-6, atol=1e-6)


def test_day_split_drops_training_answers_on_test_days(setup):
    panel, stations, area_of, P, store, rows, area = setup
    test_days = np.zeros(len(P["days"]), dtype=bool)
    test_days[[3, 10, 17]] = True
    train = ~test_days
    params3, _, _ = v3_round(P, store, area, train)
    # v2-style rows: training days only, answer not on a test day
    day_of = pd.Series(np.arange(len(P["days"])), index=P["days"])
    anchor_day = day_of.reindex(pd.DatetimeIndex(rows["local_date"])).to_numpy()
    answer = (rows["anchor"] + pd.to_timedelta(rows["h"], unit="min")).dt.tz_convert("America/New_York")
    answer_day = day_of.reindex(answer.dt.tz_localize(None).dt.normalize()).to_numpy()
    keep = train[anchor_day] & train[answer_day]
    tr = rows[keep].copy()
    H = v3.habits(store, train, P["day_type"], area, N_AREAS)
    st = np.searchsorted(P["ids"], tr["station_id"].astype(str).to_numpy())
    dt = P["day_type"][anchor_day[keep]]
    tr["habit"] = H[st, dt, np.floor(tr["hour_local"].to_numpy()).astype(int)]
    params2 = fit(tr, n_areas=N_AREAS)
    np.testing.assert_allclose(params3["group"], params2["group"], rtol=1e-6, atol=1e-8)


def test_habits_match_v2_on_a_weekly_cutoff(setup):
    panel, stations, area_of, P, store, rows, area = setup
    start = week_start(min(rows["local_date"]), 3)
    h2 = compute_habits(panel, area_of, train_end=start)
    H = v3.habits(store, P["week"] < 3, P["day_type"], area, N_AREAS)
    st = h2["station"]
    for (sid, dt, hour), blended in st["blended"].items():
        assert H[np.searchsorted(P["ids"], sid), dt, hour] == pytest.approx(blended, rel=1e-9, abs=1e-12)


def test_traffic_type_grouping_fits_one_formula_per_type(setup):
    panel, stations, area_of, P, store, rows, area = setup
    train = P["week"] < 3
    H = v3.habits(store, train, P["day_type"], area, N_AREAS)
    types, centers = v3.traffic_types(H, k=2)
    assert set(types) <= {0, 1} and centers.shape == (2, 72)
    params, _, _ = v3_round(P, store, area, train, group=types, n_groups=2)
    assert params["group"].shape == (14, 2, 12)


def test_coefficient_table_matches_statsmodels(setup):
    panel, stations, area_of, P, store, rows, area = setup
    from model.v2_model import statsmodels_table
    params2, _ = v2_round(panel, area_of, rows, test_week=3)
    params3, H, (XtX, Xty, yy, n) = v3_round(P, store, area, P["week"] < 3)
    s, g = 2, 0                                     # Mon-Thu midday, area 0
    fold = next(f for f in weekly_folds(rows) if f["test_week"] == 3)
    habits = compute_habits(panel, area_of, train_end=week_start(min(rows["local_date"]), 3))
    tr = rows.loc[fold["train"]].copy()
    tr["habit"] = habit_for(tr, habits, area_of)
    tr = tr[(tr["situation"] == s) & (tr["area"] == g)]
    want = statsmodels_table(tr)
    i = s * N_AREAS + g
    got = v3.coefficient_table(XtX[i], Xty[i], yy[i], n[i], params3["group"][s, g], params3["skipped"][s, g])
    np.testing.assert_allclose(got["coef"], want["coef"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(got["std_err"], want["std_err"], rtol=1e-5)


def test_day_splits_are_seventy_thirty_and_cover_day_types():
    weeks = np.repeat(np.arange(7), 7)
    day_types = np.tile([0, 0, 0, 0, 1, 2, 2], 7)
    splits = v3.day_splits(weeks, day_types, n_splits=10)
    assert len(splits) == 10
    for s in splits:
        assert s["test"].sum() == 14 and not (s["test"] & s["train"]).any()
        assert set(day_types[s["test"]]) == {0, 1, 2}
        assert all(s["test"][weeks == w].sum() == 2 for w in range(7))
    assert len({tuple(s["test"]) for s in splits}) == 10


def test_round_toward_now_keeps_only_whole_docks_of_change():
    n = np.array([8.0, 5.0, 9.0, 9.0])
    pred = np.array([6.6, 6.6, 9.6, 11.7])
    np.testing.assert_array_equal(v3.round_toward_now(pred, n), [7, 6, 9, 11])


def test_solve_skips_an_input_that_never_varies():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(500), rng.normal(size=(500, 11))])
    X[:, 6] = 0.0                                    # missing-history flag never set
    y = X @ np.arange(12) + rng.normal(0, 0.1, 500)
    coef, ok, skipped = v3.solve(X.T @ X, X.T @ y, 500)
    assert ok and skipped[6] and coef[6] == 0
    np.testing.assert_allclose(coef[[1, 2, 11]], [1, 2, 11], atol=0.05)
