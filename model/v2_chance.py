"""Model v2: the % chance of at least one free dock on arrival. Decisions P1-P3.

  P1 a logistic regression per time situation (14), fed v2's predicted count (unrounded), minutes
     to arrival, count x minutes and capacity; fitted with scikit-learn. A bell-curve method
     (v2's count plus its typical error spread) is scored alongside as a check.
  P2 "available" = at least 1 free dock when the rider arrives.
  P3 scored with the Brier score and a calibration chart, overall and on tight docks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression

from model.v2_situation import SITUATIONS

CHANCE_FEATURES = ["count", "h", "count_x_h", "capacity"]
MAX_ROWS_PER_FIT = 1_000_000
SPREAD_FLOOR = 0.3


def chance_inputs(rows: pd.DataFrame) -> np.ndarray:
    count = rows["count"].to_numpy("float64")
    h = rows["h"].to_numpy("float64")
    return np.column_stack([count, h, count * h, rows["capacity"].to_numpy("float64")])


def _logistic(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[float, np.ndarray]:
    """Plain (effectively unpenalized) logistic regression; returns numbers in the inputs' own units."""
    if len(y) > MAX_ROWS_PER_FIT:
        keep = np.random.default_rng(seed).choice(len(y), MAX_ROWS_PER_FIT, replace=False)
        X, y = X[keep], y[keep]
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale == 0] = 1.0
    m = LogisticRegression(C=1e12, max_iter=2000).fit((X - mean) / scale, y)
    coef = m.coef_[0] / scale
    return float(m.intercept_[0] - np.sum(coef * mean)), coef


def fit_chance(rows: pd.DataFrame, n_situations: int = len(SITUATIONS), seed: int = 42) -> dict:
    """rows needs count (v2's prediction), h, capacity, situation and n_future."""
    X = chance_inputs(rows)
    y = (rows["n_future"].to_numpy("float64") >= 1).astype(int)
    sit = rows["situation"].to_numpy()
    b0, w0 = _logistic(X, y, seed)
    intercept = np.full(n_situations, b0)
    coef = np.tile(w0, (n_situations, 1))
    fitted = np.zeros(n_situations, dtype=bool)
    for s in range(n_situations):
        in_s = sit == s
        if in_s.sum() >= 100 and 0 < y[in_s].mean() < 1:
            intercept[s], coef[s] = _logistic(X[in_s], y[in_s], seed)
            fitted[s] = True
    return {"features": CHANCE_FEATURES, "intercept": intercept, "coef": coef, "fitted": fitted,
            "overall": (b0, w0)}


def predict_chance(params: dict, rows: pd.DataFrame) -> np.ndarray:
    s = rows["situation"].to_numpy()
    known = s < len(params["intercept"])
    b0, w0 = params["overall"]
    X = chance_inputs(rows)
    b = np.where(known, params["intercept"][np.where(known, s, 0)], b0)
    w = np.where(known[:, None], params["coef"][np.where(known, s, 0)], w0)
    return 1 / (1 + np.exp(-(b + np.einsum("ij,ij->i", X, w))))


def fit_bell_curve(rows: pd.DataFrame) -> dict:
    """Typical size of v2's count error by situation and minutes to arrival."""
    err = rows["n_future"].to_numpy("float64") - rows["count"].to_numpy("float64")
    d = pd.DataFrame({"situation": rows["situation"].to_numpy(), "h": rows["h"].to_numpy(), "err": err})
    table = d.groupby(["situation", "h"])["err"].std(ddof=0).clip(lower=SPREAD_FLOOR)
    return {"table": table, "overall": max(float(np.std(err)), SPREAD_FLOOR)}


def bell_curve_chance(spread: dict, rows: pd.DataFrame) -> np.ndarray:
    """P(at least 1 free dock) if the count's errors follow a bell curve around v2's prediction."""
    keys = pd.MultiIndex.from_arrays([rows["situation"].to_numpy(), rows["h"].to_numpy()])
    sigma = spread["table"].reindex(keys).fillna(spread["overall"]).to_numpy()
    return ndtr((rows["count"].to_numpy("float64") - 0.5) / sigma)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Average squared gap between the chance and what happened (1 = free dock, 0 = full). Lower is better."""
    return float(np.mean((np.asarray(p, "float64") - np.asarray(y, "float64")) ** 2))


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """For each band of predicted chance, how often a dock really was free."""
    p, y = np.asarray(p, "float64"), np.asarray(y, "float64")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        label = f"{int(edges[b] * 100)}-{int(edges[b + 1] * 100)}%"
        out.append({"bin": label, "rows": int(m.sum()),
                    "mean_chance": float(p[m].mean()) if m.any() else np.nan,
                    "share_free": float(y[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(out)
