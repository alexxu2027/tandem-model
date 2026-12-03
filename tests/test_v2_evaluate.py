"""Task 5: scoring v2 against v1 and the baselines (D14)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model.v2_evaluate import (
    breakdown, minutes_lost, no_change_predict, score, training_average_predict, v1_predict,
)

V1 = json.loads((Path(__file__).resolve().parents[1] / "app" / "model_v1.json").read_text())


def rows(**cols):
    base = {"n": [10.0], "n_15ago": [16.0], "capacity": [40], "h": [15], "hour_local": [17.0],
            "day_of_week": [2], "n_future": [7.0]}
    base.update(cols)
    return pd.DataFrame(base)


def test_v1_is_scaled_the_way_tandem_app_does_today():
    r = rows()
    c = V1["coefficients"]
    pred30 = V1["intercept"] + c["docks_now"] * 10 + c["docks_change_15"] * -6 + c["capacity"] * 40 \
        + c["minutes_after_4pm"] * 60
    assert v1_predict(r)[0] == pytest.approx(10 + (pred30 - 10) * 15 / 30)


def test_v1_uses_its_30_minute_answer_for_longer_trips_and_clamps_time_of_day():
    long = rows(h=[50], hour_local=[9.0], n_15ago=[np.nan])        # 9 AM -> clamped to 4 PM; no history
    c = V1["coefficients"]
    pred30 = V1["intercept"] + c["docks_now"] * 10 + c["capacity"] * 40
    assert v1_predict(long)[0] == pytest.approx(pred30)


def test_baselines():
    r = rows(n=[3.0, 9.0], n_15ago=[3.0, 9.0], capacity=[40, 40], h=[5, 5], hour_local=[1.0, 1.0],
             day_of_week=[0, 0], n_future=[4.0, 8.0])
    np.testing.assert_array_equal(no_change_predict(r), [3.0, 9.0])
    np.testing.assert_array_equal(training_average_predict(r, train_mean=6.5), [6.5, 6.5])


def test_score_on_a_hand_example():
    actual = np.array([0.0, 4.0, 10.0, 20.0])
    pred = np.array([1.0, 4.0, 13.0, 20.0])
    s = score(actual, pred)
    assert s["mae"] == pytest.approx(1.0)
    assert s["rmse"] == pytest.approx(np.sqrt(10 / 4))
    assert s["within_2"] == pytest.approx(0.75)
    assert s["r2"] == pytest.approx(1 - 10 / np.sum((actual - actual.mean()) ** 2))
    assert s["rows"] == 4


def test_minutes_lost_counts_both_mistakes_with_v1s_rule():
    actual = np.array([0.0, 6.0, 0.0, 6.0])          # full, room, full, room
    pred = np.array([5.0, 2.0, 1.0, 9.0])            # go (full!) / divert (room!) / divert / go
    assert minutes_lost(actual, pred) == pytest.approx((8 + 3 + 0 + 0) / 4)


def test_breakdown_scores_each_group():
    r = pd.DataFrame({"h": [5, 5, 60, 60], "n_future": [1.0, 3.0, 10.0, 20.0]})
    out = breakdown(r, {"v2": np.array([1.0, 3.0, 12.0, 20.0])}, by="h")
    assert list(out["h"]) == [5, 60]
    assert out.set_index("h").loc[5, "mae"] == 0 and out.set_index("h").loc[60, "mae"] == 1.0
    assert set(out["model"]) == {"v2"}


def test_three_rounding_rules():
    from model.v2_evaluate import round_down, round_nearest, round_toward_now
    now = np.array([9.0, 9.0, 9.0, 9.0, 3.0])
    pred = np.array([9.4, 9.6, 8.6, 11.7, 0.2])
    np.testing.assert_array_equal(round_nearest(pred), [9, 10, 9, 12, 0])
    np.testing.assert_array_equal(round_down(pred), [9, 9, 8, 11, 0])
    # toward now: keep only the whole docks of predicted change (9 -> 9.6 is "no change", 9 -> 11.7 is +2)
    np.testing.assert_array_equal(round_toward_now(pred, now), [9, 9, 9, 11, 1])
