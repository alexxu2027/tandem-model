"""Model v4 test: gradient boosted trees (LightGBM) against v3 (docs/model-v2-decisions.md, 2026-12-03).

Choices made by the user (2026-12-03):
  inputs   v3's raw inputs: docks now, capacity, 15- and 5-minute trend, missing flag, station habit,
           minutes until arrival, plus local time of day and day type (the trees find their own blocks)
  target   change from docks now (future - now); the prediction adds docks now back
  tool     LightGBM
  tuning   standard settings + early stopping on held-out training days
Rows: exactly v3's 10% sample (15-minute starting moments, same random draw as v3.day_totals), so
v3 and the trees are scored on identical test rows. Habit comes from each split's training days.
"""

from __future__ import annotations

import numpy as np

from model import v3
from model.v2_rows import HORIZONS, SEED

FEATURES = ["n", "capacity", "trend15", "trend5", "missing_history", "habit", "h", "hour_dec", "day_type"]
PARAMS = {"objective": "regression", "learning_rate": 0.1, "num_leaves": 127, "min_data_in_leaf": 500,
          "max_bin": 255, "verbose": -1, "num_threads": 8}
VALID_SHARE = 0.15            # share of training days held out for early stopping
EARLY_STOP = 30
MAX_ROUNDS = 2000


def day_rows(P: dict, d: int, seed: int = SEED) -> dict:
    """v3's sample rows for day d (same random draw as v3.day_totals), all 12 arrival times."""
    inp = v3.day_inputs(P, d)
    N, S = inp["n"].shape
    rng = np.random.default_rng([seed, d])
    sample = (inp["minute"] % v3.SAMPLE_EVERY_MIN == 0)[None, :] & (rng.random((N, S)) < v3.SAMPLE_SHARE)
    parts = []
    for h in HORIZONS:
        y, valid, cross = v3.horizon(P, inp, h)
        st, col = np.nonzero(valid & sample)
        parts.append({
            "station": st.astype("int32"), "col": col.astype("int32"),
            "day": np.full(len(st), d, "int32"), "h": np.full(len(st), h, "int8"),
            "n": inp["n"][st, col].astype("float32"), "cap": inp["cap"][st, col].astype("float32"),
            "t15": inp["t15"][st, col].astype("float32"), "t5": inp["t5"][st, col].astype("float32"),
            "miss": inp["miss"][st, col].astype("float32"), "y": y[st, col].astype("float32"),
            "cross": cross[col], "hour": inp["hour"][col].astype("int8"),
            "hour_dec": inp["hour_dec"][col].astype("float32"), "sit": inp["sit"][col].astype("int8"),
            "day_type": np.full(len(st), inp["day_type"], "int8"),
        })
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def build_rows(P: dict, seed: int = SEED) -> dict:
    days = [day_rows(P, d, seed) for d in range(len(P["days"]))]
    return {k: np.concatenate([x[k] for x in days]) for k in days[0]}


def train_rows(R: dict, train_days: np.ndarray) -> np.ndarray:
    """Rows on training days whose answer is not on a test day (v3's rule for cross-midnight rows)."""
    on = train_days[R["day"]]
    nxt = np.minimum(R["day"] + 1, len(train_days) - 1)
    next_ok = train_days[nxt] & (R["day"] + 1 < len(train_days))
    return on & (~R["cross"] | next_ok)


def habit(R: dict, H: np.ndarray, m=slice(None)) -> np.ndarray:
    return H[R["station"][m], R["day_type"][m], R["hour"][m]].astype("float32")


def matrix(R: dict, H: np.ndarray, m) -> np.ndarray:
    cols = [R["n"][m], R["cap"][m], R["t15"][m], R["t5"][m], R["miss"][m], habit(R, H, m),
            R["h"][m].astype("float32"), R["hour_dec"][m], R["day_type"][m].astype("float32")]
    return np.column_stack(cols)


def fit(R: dict, H: np.ndarray, train_days: np.ndarray, seed: int = SEED, max_rounds: int = MAX_ROUNDS,
        not_valid: np.ndarray | None = None):
    """Trees on the change from docks now; early stopping on ~15% of the training days.

    `not_valid` marks days never held out for early stopping (Thanksgiving week: its unusual days
    stopped the trees after 7-16 trees in the first run). They still train the trees.
    """
    import lightgbm as lgb

    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(train_days if not_valid is None else train_days & ~not_valid)
    val_days = np.zeros_like(train_days)
    val_days[rng.choice(tr, size=max(1, round(VALID_SHARE * len(tr))), replace=False)] = True
    fit_m = train_rows(R, train_days & ~val_days)
    val_m = train_rows(R, val_days)
    target = R["y"] - R["n"]
    ds = lgb.Dataset(matrix(R, H, fit_m), target[fit_m], feature_name=FEATURES,
                     categorical_feature=["day_type"], free_raw_data=True)
    dv = lgb.Dataset(matrix(R, H, val_m), target[val_m], reference=ds)
    model = lgb.train({**PARAMS, "seed": seed}, ds, num_boost_round=max_rounds, valid_sets=[dv],
                      callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    return model, {"rounds": int(model.best_iteration or max_rounds), "fit_rows": int(fit_m.sum()),
                   "valid_rows": int(val_m.sum()), "valid_days": int(val_days.sum())}


def fit_fixed(R: dict, H: np.ndarray, train_days: np.ndarray, rounds: int, seed: int = SEED):
    """The shipped trees (user, 2026-12-03): every training day, a fixed number of trees (the median
    the 10 day splits stopped at), no days held out for early stopping."""
    import lightgbm as lgb

    m = train_rows(R, train_days)
    ds = lgb.Dataset(matrix(R, H, m), (R["y"] - R["n"])[m], feature_name=FEATURES,
                     categorical_feature=["day_type"], free_raw_data=True)
    return lgb.train({**PARAMS, "seed": seed}, ds, num_boost_round=rounds)


def predict(model, R: dict, H: np.ndarray, m) -> np.ndarray:
    change = model.predict(matrix(R, H, m), num_iteration=model.best_iteration or None)
    return np.clip(R["n"][m] + change, 0, R["cap"][m])


def v3_predict(group_coef: np.ndarray, area: np.ndarray, R: dict, H: np.ndarray, m=slice(None)) -> np.ndarray:
    """v3.predict for the rows: the 12 numbers of (situation, area) applied to each row."""
    c = group_coef[R["sit"][m], area[R["station"][m]]].astype("float64")
    n, t15, t5, miss = (R[k][m].astype("float64") for k in ("n", "t15", "t5", "miss"))
    cap, h = R["cap"][m].astype("float64"), R["h"][m].astype("float64")
    Hs = H[R["station"][m], R["day_type"][m], R["hour"][m]]          # float64, as v3.predict uses
    raw = (c[:, 0] + c[:, 1] * n + c[:, 2] * cap + c[:, 3] * t15 + c[:, 4] * t5 + c[:, 5] * Hs + c[:, 6] * miss
           + h * (c[:, 7] + c[:, 8] * n + c[:, 9] * t15 + c[:, 10] * t5 + c[:, 11] * Hs))
    return np.clip(raw, 0, cap)
