"""Task 4: the v2 count model (D9-D13)."""

import numpy as np
import pandas as pd
import pytest

from model.v2_model import FEATURES, design, fit, predict, statsmodels_table


def rows_for(n_rows=2000, situation=0, area=0, seed=0, coef=None, noise=0.5):
    """Synthetic training rows for one group; the answer follows `coef` over FEATURES."""
    rng = np.random.default_rng(seed)
    r = pd.DataFrame({
        "n": rng.integers(0, 40, n_rows).astype("float32"),
        "capacity": rng.integers(20, 60, n_rows).astype("int16"),
        "n_5ago": rng.integers(0, 40, n_rows).astype("float32"),
        "n_15ago": rng.integers(0, 40, n_rows).astype("float32"),
        "h": rng.choice(np.arange(5, 61, 5), n_rows).astype("int8"),
        "habit": rng.normal(0, 0.2, n_rows),
        "situation": situation, "area": area,
    })
    r.loc[r.index[:50], "n_15ago"] = np.nan                    # some missing history
    if coef is not None:
        X = design(r)
        r["n_future"] = X @ np.array([coef[f] for f in FEATURES]) + rng.normal(0, noise, n_rows)
    return r


TRUE = {"const": 1.0, "n": 0.9, "capacity": 0.05, "trend15": 0.3, "trend5": 0.1, "habit": 2.0,
        "missing_history": -0.5, "h": -0.02, "h_x_n": -0.004, "h_x_trend15": 0.01, "h_x_trend5": 0.002,
        "h_x_habit": 0.9}


def test_features_are_the_12_decided_in_d12():
    assert FEATURES == ["const", "n", "capacity", "trend15", "trend5", "habit", "missing_history",
                        "h", "h_x_n", "h_x_trend15", "h_x_trend5", "h_x_habit"]


def test_design_builds_trends_flag_and_time_terms():
    r = pd.DataFrame({"n": [10.0, 10.0], "capacity": [30, 30], "n_5ago": [12.0, np.nan], "n_15ago": [16.0, 9.0],
                      "h": [20, 20], "habit": [-0.1, -0.1]})
    X = pd.DataFrame(design(r), columns=FEATURES)
    assert X.loc[0, "trend15"] == -6 and X.loc[0, "trend5"] == -2 and X.loc[0, "missing_history"] == 0
    assert X.loc[1, "trend5"] == 0 and X.loc[1, "trend15"] == 1 and X.loc[1, "missing_history"] == 1
    assert X.loc[0, "h_x_trend15"] == -120 and X.loc[0, "h_x_habit"] == pytest.approx(-2.0)
    assert X.loc[0, "h_x_n"] == 200 and X.loc[0, "const"] == 1


def test_fit_recovers_known_coefficients():
    params = fit(rows_for(coef=TRUE, noise=0.01))
    got = dict(zip(FEATURES, params["group"][0, 0]))
    for f, v in TRUE.items():
        assert got[f] == pytest.approx(v, abs=2e-3), f


def test_each_group_gets_its_own_formula():
    slow = {**TRUE, "h_x_trend15": 0.0}
    fast = {**TRUE, "h_x_trend15": 0.05}
    rows = pd.concat([rows_for(coef=slow, area=0, seed=1), rows_for(coef=fast, area=1, seed=2)], ignore_index=True)
    params = fit(rows)
    assert params["group"][0, 0][FEATURES.index("h_x_trend15")] == pytest.approx(0.0, abs=5e-3)
    assert params["group"][0, 1][FEATURES.index("h_x_trend15")] == pytest.approx(0.05, abs=5e-3)
    assert not params["fallback"][0, 0] and not params["fallback"][0, 1]


def test_input_that_never_varies_in_a_group_is_skipped_not_a_fallback():
    rows = rows_for(coef=TRUE, area=0, seed=3)
    rows["n_15ago"] = rows["n_15ago"].fillna(5.0)                 # no missing history in this group
    rows["n_future"] = design(rows) @ np.array([TRUE[f] for f in FEATURES])
    params = fit(rows)
    assert not params["fallback"][0, 0]
    flag = FEATURES.index("missing_history")
    assert params["group"][0, 0][flag] == 0.0 and params["skipped"][0, 0][flag]
    others = [i for i, f in enumerate(FEATURES) if f != "missing_history"]
    np.testing.assert_allclose(params["group"][0, 0][others], [TRUE[FEATURES[i]] for i in others], atol=1e-6)


def test_group_whose_inputs_cannot_be_told_apart_falls_back_to_its_situation_formula():
    ok = rows_for(coef=TRUE, area=0, seed=3)
    twin = rows_for(coef=TRUE, area=1, seed=4, n_rows=500)
    twin["n_5ago"] = twin["n_15ago"]                               # 5- and 15-minute trends are identical
    twin["n_future"] = design(twin) @ np.array([TRUE[f] for f in FEATURES])
    params = fit(pd.concat([ok, twin], ignore_index=True))
    assert params["fallback"][0, 1] and not params["fallback"][0, 0]
    np.testing.assert_allclose(params["group"][0, 1], params["situation"][0])


def test_unseen_area_uses_the_situation_formula():
    params = fit(rows_for(coef=TRUE, area=0))
    assert params["fallback"][0, 5]
    r = rows_for(n_rows=5, area=5, seed=9)
    np.testing.assert_allclose(predict(params, r), np.clip(design(r) @ params["situation"][0], 0, r["capacity"]))


def test_predictions_stay_between_zero_and_capacity():
    params = fit(rows_for(coef=TRUE))
    r = rows_for(n_rows=200, seed=5)
    r["n"] = 0.0
    r["habit"] = -5.0                                             # would predict far below 0
    assert (predict(params, r) >= 0).all()
    r["n"], r["habit"], r["capacity"] = 25.0, 5.0, 30              # would predict above capacity
    assert (predict(params, r) <= 30).all()


def test_numpy_and_statsmodels_give_the_same_coefficients():
    rows = rows_for(coef=TRUE, noise=0.5)
    params = fit(rows)
    table = statsmodels_table(rows)
    np.testing.assert_allclose(table["coef"].to_numpy(), params["group"][0, 0], rtol=1e-6, atol=1e-8)
    assert list(table.index) == FEATURES and {"std_err", "p_value"} <= set(table.columns)
