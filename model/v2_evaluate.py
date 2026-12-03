"""Model v2, step 5: scoring. Decision D14 (docs/model-v2-decisions.md).

Measures: average error in docks (MAE, headline), rider minutes lost with v1's 3-dock rule
(headline), RMSE, R-squared, and the share of predictions within 2 docks.
Comparisons: v1 (scaled to the arrival time exactly as Tandem-App does today), "no change"
(docks free now) and the training average (v1's own baseline).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

V1 = json.loads((Path(__file__).resolve().parents[1] / "app" / "model_v1.json").read_text())

# v1's decision rule and value assumptions (model/README.md, made up for v1's slides)
LOW_DOCKS = 3
MINUTES_LOST_FULL = 8
MINUTES_LOST_DETOUR = 3


def v1_predict(rows: pd.DataFrame) -> np.ndarray:
    """v1's 30-minute answer, scaled to h minutes the way Tandem-App's planner does.

    Same steps as Tandem-App: unknown 15-minute history counts as no change, time of day is
    clamped to v1's 4-7 PM window, the 30-minute answer is kept within 0..capacity, and arrivals
    sooner than 30 minutes get a proportional share of the change (later ones get all of it).
    """
    c = V1["coefficients"]
    start, end = V1["rush_hours_new_york"]
    n = rows["n"].to_numpy("float64")
    cap = rows["capacity"].to_numpy("float64")
    change15 = np.nan_to_num(n - rows["n_15ago"].to_numpy("float64"))
    minutes = np.clip((rows["hour_local"].to_numpy("float64") - start) * 60, 0, (end - start) * 60)
    pred30 = np.clip(V1["intercept"] + c["docks_now"] * n + c["docks_change_15"] * change15
                     + c["capacity"] * cap + c["minutes_after_4pm"] * minutes, 0, cap)
    share = np.clip(rows["h"].to_numpy("float64"), 0, V1["minutes_ahead"]) / V1["minutes_ahead"]
    return np.clip(n + (pred30 - n) * share, 0, cap)


def no_change_predict(rows: pd.DataFrame) -> np.ndarray:
    return rows["n"].to_numpy("float64")


def training_average_predict(rows: pd.DataFrame, train_mean: float) -> np.ndarray:
    return np.full(len(rows), float(train_mean))


def minutes_lost(actual: np.ndarray, pred: np.ndarray) -> float:
    """Average rider minutes lost per arrival under v1's rule (fewer than 3 predicted -> go elsewhere)."""
    divert = pred < LOW_DOCKS
    full = actual < 0.5
    lost = np.where(~divert & full, MINUTES_LOST_FULL, 0) + np.where(divert & ~full, MINUTES_LOST_DETOUR, 0)
    return float(lost.mean()) if len(lost) else float("nan")


def score(actual: np.ndarray, pred: np.ndarray) -> dict:
    actual, pred = np.asarray(actual, "float64"), np.asarray(pred, "float64")
    err = pred - actual
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    return {
        "rows": int(len(actual)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
        "within_2": float(np.mean(np.abs(err) <= 2)),
        "minutes_lost": minutes_lost(actual, pred),
    }


def breakdown(rows: pd.DataFrame, preds: dict[str, np.ndarray], by: str | list[str]) -> pd.DataFrame:
    """One row of scores per model per value of `by`."""
    keys = [by] if isinstance(by, str) else list(by)
    out = []
    actual = rows["n_future"].to_numpy("float64")
    for name, pred in preds.items():
        for value, idx in rows.groupby(keys, observed=True).indices.items():
            value = value if isinstance(value, tuple) else (value,)
            out.append({**dict(zip(keys, value)), "model": name, **score(actual[idx], np.asarray(pred)[idx])})
    return pd.DataFrame(out)


# Turning a predicted count like 9.4 into whole docks (tested on all four weeks, user's request).
def round_nearest(pred: np.ndarray) -> np.ndarray:
    """9.4 -> 9, 9.5 -> 10 (halves round up)."""
    return np.floor(np.asarray(pred, "float64") + 0.5)


def round_down(pred: np.ndarray) -> np.ndarray:
    """Never promise more than expected: 9.9 -> 9."""
    return np.floor(np.asarray(pred, "float64"))


def round_toward_now(pred: np.ndarray, now: np.ndarray) -> np.ndarray:
    """Keep only the whole docks of predicted change from now: 9 -> 9.6 shows 9, 9 -> 11.7 shows 11."""
    now = np.asarray(now, "float64")
    return now + np.trunc(np.asarray(pred, "float64") - now)
