"""Model v2, step 4: the count model. Decisions D9-D13 (docs/model-v2-decisions.md).

  D9  predicts free docks at arrival directly (like v1)
  D10 minutes to arrival is an input, and the trends, habit and docks now each also enter
      multiplied by minutes, so their effect grows with the length of the trip
  D11 an own formula for each of the 420 groups (14 time situations x 30 areas); an input that
      never varies inside a group is skipped there (its number is 0); a group whose varying
      inputs still can't be told apart falls back to its situation's formula
  D12 12 numbers per formula (FEATURES)
  D13 numpy least squares for every fit; statsmodels only for coefficient tables with p-values
Predictions are kept between 0 and the station's capacity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.v2_situation import N_AREAS, SITUATIONS

FEATURES = ["const", "n", "capacity", "trend15", "trend5", "habit", "missing_history",
            "h", "h_x_n", "h_x_trend15", "h_x_trend5", "h_x_habit"]
NO_CHANGE = np.array([1.0 if f == "n" else 0.0 for f in FEATURES])  # "same as now" if nothing to learn from


def design(rows: pd.DataFrame) -> np.ndarray:
    """The 12 inputs for each row, in FEATURES order.

    Needs columns n, capacity, n_5ago, n_15ago, h, habit. Unknown history -> trend 0 and the
    missing-history flag set to 1.
    """
    n = rows["n"].to_numpy("float64")
    ago5, ago15 = rows["n_5ago"].to_numpy("float64"), rows["n_15ago"].to_numpy("float64")
    missing = (np.isnan(ago5) | np.isnan(ago15)).astype("float64")
    trend5 = np.nan_to_num(n - ago5)
    trend15 = np.nan_to_num(n - ago15)
    h = rows["h"].to_numpy("float64")
    habit = rows["habit"].to_numpy("float64")
    return np.column_stack([np.ones(len(rows)), n, rows["capacity"].to_numpy("float64"), trend15, trend5, habit,
                            missing, h, h * n, h * trend15, h * trend5, h * habit])


def _solve(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, bool, np.ndarray]:
    """Least squares on the inputs that vary.

    An input that has the same value in every row (other than the constant) is skipped: its
    number is 0. Returns (coefficients, fitted_ok, skipped); not ok when the inputs that do vary
    still can't all be told apart, or there are fewer rows than inputs.
    """
    skipped = np.zeros(X.shape[1], dtype=bool)
    if len(y) < X.shape[1]:
        return NO_CHANGE.copy(), False, skipped
    skipped[1:] = np.ptp(X[:, 1:], axis=0) == 0
    keep = ~skipped
    coef = np.zeros(X.shape[1])
    coef[keep], _, rank, _ = np.linalg.lstsq(X[:, keep], y, rcond=None)
    return coef, rank == keep.sum(), skipped


def fit(rows: pd.DataFrame, n_situations: int = len(SITUATIONS), n_areas: int = N_AREAS) -> dict:
    """Fit the 14 situation formulas and the 420 group formulas from training rows.

    rows needs the design columns plus situation, area and n_future.
    """
    X = design(rows)
    y = rows["n_future"].to_numpy("float64")
    sit = rows["situation"].to_numpy()
    area = rows["area"].to_numpy()
    situation = np.tile(NO_CHANGE, (n_situations, 1))
    group = np.zeros((n_situations, n_areas, len(FEATURES)))
    fallback = np.ones((n_situations, n_areas), dtype=bool)
    counts = np.zeros((n_situations, n_areas), dtype=int)
    skipped = np.zeros((n_situations, n_areas, len(FEATURES)), dtype=bool)
    for s in range(n_situations):
        in_s = sit == s
        if in_s.any():
            situation[s], _, _ = _solve(X[in_s], y[in_s])
        group[s] = situation[s]
        for a in np.unique(area[in_s]):
            in_g = in_s & (area == a)
            counts[s, a] = in_g.sum()
            coef, ok, skip = _solve(X[in_g], y[in_g])
            if ok:
                group[s, a], fallback[s, a], skipped[s, a] = coef, False, skip
    return {"features": FEATURES, "situation": situation, "group": group, "fallback": fallback,
            "skipped": skipped, "rows": counts}


def predict(params: dict, rows: pd.DataFrame) -> np.ndarray:
    """Predicted free docks at arrival, kept between 0 and capacity."""
    coef = params["group"][rows["situation"].to_numpy(), rows["area"].to_numpy()]
    raw = np.einsum("ij,ij->i", design(rows), coef)
    return np.clip(raw, 0, rows["capacity"].to_numpy("float64"))


def statsmodels_table(rows: pd.DataFrame) -> pd.DataFrame:
    """v1-style coefficient table (estimate, standard error, t, p-value) for one group's rows."""
    import statsmodels.api as sm

    result = sm.OLS(rows["n_future"].to_numpy("float64"), design(rows)).fit()
    return pd.DataFrame({"coef": result.params, "std_err": result.bse, "t": result.tvalues,
                         "p_value": result.pvalues}, index=FEATURES)
