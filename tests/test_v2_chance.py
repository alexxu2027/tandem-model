"""v2's % chance of at least one free dock on arrival (P1-P3)."""

import numpy as np
import pandas as pd
import pytest

from model.v2_chance import (
    CHANCE_FEATURES, bell_curve_chance, brier, calibration, chance_inputs, fit_bell_curve, fit_chance,
    predict_chance,
)


def synthetic(n=40_000, situations=(0, 1), seed=0):
    """Rows where the real chance of a free dock follows a known logistic curve in count and minutes."""
    rng = np.random.default_rng(seed)
    r = pd.DataFrame({
        "count": rng.uniform(0, 8, n), "h": rng.choice(np.arange(5, 61, 5), n), "capacity": rng.integers(15, 60, n),
        "situation": rng.choice(list(situations), n),
    })
    logit = -2.0 + 1.8 * r["count"] - 0.02 * r["h"] - 0.01 * r["count"] * r["h"]
    r["true_p"] = 1 / (1 + np.exp(-logit))
    r["n_future"] = (rng.random(n) < r["true_p"]).astype(float) * 5.0     # 5 docks if free, 0 if full
    return r


def test_chance_inputs_are_the_four_decided_in_p1():
    assert CHANCE_FEATURES == ["count", "h", "count_x_h", "capacity"]
    X = chance_inputs(pd.DataFrame({"count": [2.0], "h": [10], "capacity": [30]}))
    np.testing.assert_array_equal(X, [[2.0, 10.0, 20.0, 30.0]])


def test_logistic_learns_the_real_chance():
    r = synthetic()
    params = fit_chance(r)
    p = predict_chance(params, r)
    assert ((p > 0) & (p < 1)).all()
    assert np.abs(p - r["true_p"]).mean() < 0.02


def test_more_docks_means_a_higher_chance():
    params = fit_chance(synthetic())
    rows = pd.DataFrame({"count": [0.2, 1.0, 3.0], "h": [20, 20, 20], "capacity": [30, 30, 30], "situation": [0, 0, 0]})
    p = predict_chance(params, rows)
    assert p[0] < p[1] < p[2]


def test_unseen_situation_uses_the_overall_formula():
    params = fit_chance(synthetic(situations=(0,)))
    rows = pd.DataFrame({"count": [2.0], "h": [20], "capacity": [30], "situation": [9]})
    assert 0 < predict_chance(params, rows)[0] < 1
    assert params["fitted"][9] == False  # noqa: E712


def test_exported_numbers_reproduce_the_fit():
    r = synthetic()
    params = fit_chance(r)
    rows = r.head(50)
    s = rows["situation"].to_numpy()
    z = params["intercept"][s] + np.einsum("ij,ij->i", chance_inputs(rows), params["coef"][s])
    np.testing.assert_allclose(predict_chance(params, rows), 1 / (1 + np.exp(-z)), rtol=1e-9)


def test_bell_curve_check():
    train = pd.DataFrame({"count": [5.0] * 4, "n_future": [4.0, 6.0, 5.0, 5.0], "h": [10] * 4, "situation": [0] * 4})
    spread = fit_bell_curve(train)
    rows = pd.DataFrame({"count": [5.0, 0.0], "h": [10, 10], "situation": [0, 0]})
    p = bell_curve_chance(spread, rows)
    assert p[0] > 0.99 and p[1] < 0.5


def test_brier_and_calibration_on_a_hand_example():
    p = np.array([0.9, 0.9, 0.1, 0.5])
    y = np.array([1.0, 0.0, 0.0, 1.0])
    assert brier(p, y) == pytest.approx((0.01 + 0.81 + 0.01 + 0.25) / 4)
    c = calibration(p, y, bins=10)
    top = c[c["bin"] == "90-100%"].iloc[0]
    assert top["rows"] == 2 and top["share_free"] == 0.5 and top["mean_chance"] == pytest.approx(0.9)
    assert c["rows"].sum() == 4
