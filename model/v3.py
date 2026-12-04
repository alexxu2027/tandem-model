"""Model v3: the v2 count model trained on all the data (docs/model-v2-decisions.md, 2026-12-03).

What changes from v2 (model/v2_*.py):
  S1   all data: every 5-minute starting moment, all 12 arrival times. Least squares only needs
       running totals (X'X, X'y), so they are kept per day, per station and local hour; any set of
       training days is then a sum of daily totals.
  D3   repeated 70/30 splits of whole days (main score) plus the weekly rolling test (check)
  D8   station habit learned from each split's training days only (also kept per day)
  D7b  traffic-type groups (k-means on each station's hourly habit shape) tested against areas
  D14a the count shown is rounded toward docks now
The rows, inputs and formulas are v2's; tests/test_v3.py checks the totals give v2's numbers.

How the habit fits into the totals: a station's habit is one number per day type and local hour,
so inside a (station, day type, hour) "cell" it is a constant. The totals keep, per cell, the sums
of products of the six "base" inputs (1, docks now, capacity, 15- and 5-minute trend, missing flag)
times h^0, h^1, h^2. Every one of the 12 inputs is a base times h^0 or h^1, times the habit or not,
so X'X and X'y for any split follow once that split's habits are known.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.v2_model import FEATURES, NO_CHANGE
from model.v2_rows import HORIZONS, NEW_YORK, SEED
from model.v2_situation import BLEND_DAYS, SITUATIONS, day_type, situation

N_BASES = 6                                     # 1, n, capacity, trend15, trend5, missing
PAIRS = [(i, j) for i in range(N_BASES) for j in range(i, N_BASES)]
K_UU = len(PAIRS) * 3                           # sum of base_i * base_j * h^k, k = 0, 1, 2
K_UY = N_BASES * 2                              # sum of base_i * y * h^k, k = 0, 1
K = K_UU + K_UY + 1                             # + sum of y^2
IDX_YY = K - 1
# Each FEATURE = base x h^power x habit^flag (same order as v2's FEATURES)
F_BASE = np.array([0, 1, 2, 3, 4, 0, 5, 0, 1, 3, 4, 0])
F_POW = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
F_HAB = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1])
DAY_TYPE_DOW = [0, 4, 5]                        # a weekday standing for each day type
SAMPLE_EVERY_MIN, SAMPLE_SHARE = 15, 0.10       # the v2 experiment setup, kept for comparison
LOW_DOCKS, MINUTES_LOST_FULL, MINUTES_LOST_DETOUR = 3, 8, 3
METRICS = ["rows", "abs", "sq", "within_2", "lost", "y", "y2"]

assert [FEATURES[i] for i in range(12)] == ["const", "n", "capacity", "trend15", "trend5", "habit",
                                             "missing_history", "h", "h_x_n", "h_x_trend15",
                                             "h_x_trend5", "h_x_habit"]


# ---------------------------------------------------------------- the panel as dense arrays
COUNTS = {"docks": ("docks", "returning"), "bikes": ("bikes", "renting")}


def dense_panel(panel: pd.DataFrame, stations: pd.DataFrame, count: str = "docks") -> dict:
    """Stations with capacity > 0 as rows, every 5-minute slot as columns (missing slot = NaN).

    `count` picks what is predicted: "docks" (free docks; usable while the station is returning) or
    "bikes" (bikes to rent; usable while it is renting). The arrays keep the names "docks" and "ret"
    either way, so every later step runs unchanged on bikes.
    """
    value, usable = COUNTS[count]
    caps = stations.set_index(stations["station_id"].astype(str))["capacity"]
    caps = caps[caps > 0]
    sid = panel["station_id"].astype(str)
    keep = sid.isin(caps.index).to_numpy()
    p = panel[keep]
    ids, code = np.unique(sid[keep].to_numpy(), return_inverse=True)
    t0 = p["slot"].min()
    slot = ((p["slot"] - t0) // pd.Timedelta(minutes=5)).to_numpy().astype("int64")
    T = int(slot.max()) + 1
    docks = np.full((len(ids), T), np.nan, dtype="float32")
    docks[code, slot] = p[value].to_numpy()
    ret = np.zeros((len(ids), T), dtype="int8")
    ret[code, slot] = p[usable].to_numpy()
    times = pd.date_range(t0, periods=T, freq="5min")
    local = times.tz_convert(NEW_YORK)
    local_date = local.tz_localize(None).normalize()
    days = pd.DatetimeIndex(np.unique(local_date))
    return {
        "ids": ids, "capacity": caps.reindex(ids).to_numpy("float64"), "docks": docks, "ret": ret,
        "t0": t0, "count": count,
        "day": np.searchsorted(days, local_date).astype("int32"), "days": days,
        "day_type": day_type(days.day_of_week.to_numpy()),
        "week": ((days - days[0]).days // 7).to_numpy().astype("int16"),
        "hour": local.hour.to_numpy().astype("int8"), "minute": local.minute.to_numpy().astype("int8"),
        "hour_dec": (local.hour + local.minute / 60).to_numpy().astype("float64"),
        "dow": local.day_of_week.to_numpy().astype("int8"),
    }


def day_inputs(P: dict, d: int) -> dict:
    """Inputs for every station x starting moment on local day d (rows: stations, columns: moments)."""
    A = np.flatnonzero(P["day"] == d)
    T = P["docks"].shape[1]

    def col(off):
        idx = A + off
        ok = (idx >= 0) & (idx < T)
        v = P["docks"][:, np.clip(idx, 0, T - 1)].astype("float64")
        v[:, ~ok] = np.nan
        return v

    n, n5, n15 = col(0), col(-1), col(-3)
    return {
        "d": d, "A": A,
        "n": np.nan_to_num(n), "n15": n15,
        "t5": np.nan_to_num(n - n5), "t15": np.nan_to_num(n - n15),
        "miss": (np.isnan(n5) | np.isnan(n15)).astype("float64"),
        "ret0": P["ret"][:, A] == 1,
        "cap": np.broadcast_to(P["capacity"][:, None], n.shape),
        "hour": P["hour"][A], "hour_dec": P["hour_dec"][A], "minute": P["minute"][A],
        "sit": situation(P["dow"][A], P["hour_dec"][A]),
        "day_type": int(P["day_type"][d]),
    }


def horizon(P: dict, inp: dict, h: int):
    """(answer, valid, crosses_midnight) for arrival h minutes after each starting moment."""
    A, T = inp["A"], P["docks"].shape[1]
    idx = A + h // 5
    inb = idx < T
    ci = np.clip(idx, 0, T - 1)
    fut = P["docks"][:, ci].astype("float64")
    valid = inp["ret0"] & (P["ret"][:, ci] == 1) & inb[None, :] & ~np.isnan(fut)
    cross = (P["day"][ci] != inp["d"]) & inb
    return np.nan_to_num(fut), valid, cross


def bases(inp: dict) -> list[np.ndarray]:
    return [np.ones_like(inp["n"]), inp["n"], np.asarray(inp["cap"]), inp["t15"], inp["t5"], inp["miss"]]


def _accumulate(part, u, y, m, H, h):
    """Add one horizon's sums into `part` (stations x 24 hours x K, or stations x K when H is None)."""
    agg = (lambda v: v @ H) if H is not None else (lambda v: v.sum(axis=1))
    w = m.astype("float64")
    wu = [w * ui for ui in u]
    hk = [1.0, float(h), float(h) ** 2]
    for p, (i, j) in enumerate(PAIRS):
        s = agg(wu[i] * u[j])
        for k in range(3):
            part[..., p * 3 + k] += hk[k] * s
    for i in range(N_BASES):
        s = agg(wu[i] * y)
        for k in range(2):
            part[..., K_UU + i * 2 + k] += hk[k] * s
    part[..., IDX_YY] += agg(w * y * y)


def day_totals(P: dict, d: int, seed: int = SEED) -> dict:
    """Running totals for day d: all data and the v2-style sample, plus the habit sums.

    tot_*   (stations, 24 local hours, K): rows whose answer is on the same local day
    cross_* (stations, K): rows whose answer falls on the next day (starting hour 23); used only
            when the next day is also a training day, so no training answer comes from a test day
    chg, cnt (stations, 24): sum and number of 5-minute changes in free docks (D8 habit);
            *_cross: the change ending after midnight, used like cross_* above
    """
    inp = day_inputs(P, d)
    A = inp["A"]
    N, S = inp["n"].shape
    H = np.zeros((S, 24))
    H[np.arange(S), inp["hour"]] = 1.0
    u = bases(inp)
    rng = np.random.default_rng([seed, d])
    sample = (inp["minute"] % SAMPLE_EVERY_MIN == 0)[None, :] & (rng.random((N, S)) < SAMPLE_SHARE)
    out = {"tot_all": np.zeros((N, 24, K)), "tot_sample": np.zeros((N, 24, K)),
           "cross_all": np.zeros((N, K)), "cross_sample": np.zeros((N, K))}
    for h in HORIZONS:
        y, valid, cross = horizon(P, inp, h)
        cols = np.flatnonzero(cross)
        if valid[:, cols].any():
            assert (inp["hour"][cols[valid[:, cols].any(axis=0)]] == 23).all()
        for name, m in (("all", valid), ("sample", valid & sample)):
            same = m & ~cross[None, :]
            keep = np.flatnonzero(same.any(axis=0))
            if len(keep):
                _accumulate(out[f"tot_{name}"], [b[:, keep] for b in u], y[:, keep], same[:, keep], H[keep], h)
            if len(cols) and m[:, cols].any():
                _accumulate(out[f"cross_{name}"], [b[:, cols] for b in u], y[:, cols], m[:, cols], None, h)
    T = P["docks"].shape[1]
    nxt = np.clip(A + 1, 0, T - 1)
    both = (P["ret"][:, A] == 1) & (P["ret"][:, nxt] == 1) & (A + 1 < T)[None, :]
    chg = np.where(both, P["docks"][:, nxt].astype("float64") - P["docks"][:, A], 0.0)
    over = P["day"][nxt] != d                 # the 23:55 -> 00:00 change ends on the next day
    out["chg"] = chg[:, ~over] @ H[~over]
    out["cnt"] = both[:, ~over].astype("float64") @ H[~over]
    out["chg_cross"] = chg[:, over].sum(axis=1)
    out["cnt_cross"] = both[:, over].sum(axis=1).astype("float64")
    return out


# ---------------------------------------------------------------- one split's habits and formulas
def train_totals(store: dict, train: np.ndarray, day_types: np.ndarray, which: str = "all") -> np.ndarray:
    """Sum of daily totals over the training days -> (stations, 3 day types, 24 hours, K)."""
    tot, cross = store[f"tot_{which}"], store[f"cross_{which}"]
    D, N = tot.shape[0], tot.shape[1]
    C = np.zeros((N, 3, 24, K))
    for d in np.flatnonzero(train):
        t = day_types[d]
        C[:, t] += tot[d]
        if d + 1 < D and train[d + 1]:
            C[:, t, 23] += cross[d]
    return C


def habits(store: dict, train: np.ndarray, day_types: np.ndarray, area: np.ndarray, n_areas: int,
           blend: float = BLEND_DAYS) -> np.ndarray:
    """D8 habit per (station, day type, hour) from the training days only, blended toward the area."""
    N = store["chg"].shape[1]
    chg, cnt, days = (np.zeros((N, 3, 24)) for _ in range(3))
    D = len(train)
    for d in np.flatnonzero(train):
        t = day_types[d]
        c_chg, c_cnt = store["chg"][d].copy(), store["cnt"][d].copy()
        if d + 1 < D and train[d + 1]:          # same rule as training answers: none from a test day
            c_chg[:, 23] += store["chg_cross"][d]
            c_cnt[:, 23] += store["cnt_cross"][d]
        chg[:, t] += c_chg
        cnt[:, t] += c_cnt
        days[:, t] += c_cnt > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        own = chg / cnt / 5
    has = area >= 0
    ach, acnt = np.zeros((n_areas, 3, 24)), np.zeros((n_areas, 3, 24))
    np.add.at(ach, area[has], chg[has])
    np.add.at(acnt, area[has], cnt[has])
    with np.errstate(invalid="ignore", divide="ignore"):
        arate = np.where(acnt > 0, ach / acnt / 5, 0.0)
    ar = np.zeros((N, 3, 24))
    ar[has] = arate[area[has]]
    blended = (days * np.nan_to_num(own) + blend * ar) / (days + blend)
    return np.where(cnt > 0, blended, ar)


def cell_situations() -> np.ndarray:
    """Situation index for each (day type, local hour)."""
    dow = np.repeat(DAY_TYPE_DOW, 24)
    hour = np.tile(np.arange(24), 3).astype("float64")
    return situation(dow, hour).reshape(3, 24)


def group_equations(C: np.ndarray, H: np.ndarray, group: np.ndarray, n_groups: int):
    """X'X (G, 12, 12), X'y (G, 12), y'y (G,), rows (G,) per (situation x group), G = 14 x n_groups."""
    N = C.shape[0]
    M = N * 72
    Cf, Hf = C.reshape(M, K), H.reshape(M)
    Suu = np.zeros((M, N_BASES, N_BASES, 3))
    for p, (i, j) in enumerate(PAIRS):
        Suu[:, i, j, :] = Cf[:, p * 3:(p + 1) * 3]
        Suu[:, j, i, :] = Cf[:, p * 3:(p + 1) * 3]
    Suy = Cf[:, K_UU:K_UU + K_UY].reshape(M, N_BASES, 2)
    hab = F_HAB[:, None] + F_HAB[None, :]
    xtx = Suu[:, F_BASE[:, None], F_BASE[None, :], F_POW[:, None] + F_POW[None, :]] * Hf[:, None, None] ** hab
    xty = Suy[:, F_BASE, F_POW] * Hf[:, None] ** F_HAB
    g = (cell_situations()[None, :, :].astype("int64") * n_groups + group[:, None, None]).reshape(M)
    G = len(SITUATIONS) * n_groups
    XtX = np.zeros((G, 12, 12))
    for a in range(12):
        for b in range(a, 12):
            XtX[:, a, b] = XtX[:, b, a] = np.bincount(g, xtx[:, a, b], minlength=G)
    Xty = np.stack([np.bincount(g, xty[:, a], minlength=G) for a in range(12)], axis=1)
    yy = np.bincount(g, Cf[:, IDX_YY], minlength=G)
    rows = np.bincount(g, Cf[:, 0], minlength=G)
    return XtX, Xty, yy, rows


def solve(XtX: np.ndarray, Xty: np.ndarray, rows: float):
    """v2's _solve on totals: skip inputs that never vary, least squares on the rest.

    Returns (coefficients, fitted_ok, skipped).
    """
    p = XtX.shape[0]
    skipped = np.zeros(p, dtype=bool)
    if rows < p:
        return NO_CHANGE.copy(), False, skipped
    mean_sq = np.diag(XtX) / rows
    var = mean_sq - (XtX[0] / rows) ** 2
    skipped[1:] = var[1:] <= 1e-9 * np.maximum(mean_sq[1:], 1e-12)
    keep = ~skipped
    A, b = XtX[np.ix_(keep, keep)], Xty[keep]
    sc = 1 / np.sqrt(np.diag(A))
    z, _, rank, _ = np.linalg.lstsq(A * sc[:, None] * sc[None, :], b * sc, rcond=1e-12)
    coef = np.zeros(p)
    coef[keep] = z * sc
    return coef, rank == keep.sum(), skipped


def fit_groups(XtX, Xty, rows, n_groups: int) -> dict:
    """v2's fit (D11): 14 situation formulas, then a formula per (situation, group) or fallback."""
    S = len(SITUATIONS)
    XtX, Xty, rows = XtX.reshape(S, n_groups, 12, 12), Xty.reshape(S, n_groups, 12), rows.reshape(S, n_groups)
    sit = np.tile(NO_CHANGE, (S, 1))
    group = np.zeros((S, n_groups, 12))
    fallback = np.ones((S, n_groups), dtype=bool)
    skipped = np.zeros((S, n_groups, 12), dtype=bool)
    for s in range(S):
        if rows[s].sum() > 0:
            sit[s], _, _ = solve(XtX[s].sum(0), Xty[s].sum(0), rows[s].sum())
        group[s] = sit[s]
        for g in np.flatnonzero(rows[s] > 0):
            coef, ok, skip = solve(XtX[s, g], Xty[s, g], rows[s, g])
            if ok:
                group[s, g], fallback[s, g], skipped[s, g] = coef, False, skip
    return {"features": FEATURES, "situation": sit, "group": group, "fallback": fallback,
            "skipped": skipped, "rows": rows}


def coefficient_table(XtX, Xty, yy, rows, coef, skipped) -> pd.DataFrame:
    """v1-style table (estimate, standard error, t, p-value) from one group's totals."""
    from scipy import stats

    keep = ~skipped
    A, b, beta = XtX[np.ix_(keep, keep)], Xty[keep], coef[keep]
    rss = yy - 2 * beta @ b + beta @ A @ beta
    dof = rows - keep.sum()
    cov = rss / dof * np.linalg.inv(A)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    out = pd.DataFrame({"coef": coef, "std_err": np.nan, "t": np.nan, "p_value": np.nan}, index=FEATURES)
    out.loc[keep, "std_err"], out.loc[keep, "t"] = se, t
    out.loc[keep, "p_value"] = 2 * stats.t.sf(np.abs(t), dof)
    return out


# ---------------------------------------------------------------- traffic types (D7b)
def traffic_types(H: np.ndarray, k: int, seed: int = 42):
    """k-means on each station's hourly habit shape (Mon-Thu, Friday, weekend; scaled to size 1)."""
    from sklearn.cluster import KMeans

    x = H.reshape(H.shape[0], -1)
    size = np.sqrt(np.mean(x ** 2, axis=1))
    x = x / np.where(size > 0, size, 1.0)[:, None]
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
    return km.labels_.astype("int64"), km.cluster_centers_


# ---------------------------------------------------------------- predicting a day
def gather(coef: np.ndarray, inp: dict, group: np.ndarray) -> np.ndarray:
    """Each row's 12 numbers: coef[situation of the moment, group of the station]."""
    return coef[inp["sit"][None, :], group[:, None]]


def predict(c: np.ndarray, inp: dict, Hs: np.ndarray, h: int) -> np.ndarray:
    """Predicted free docks for one arrival time; c from gather, Hs = habit of each row."""
    n, t15, t5 = inp["n"], inp["t15"], inp["t5"]
    raw = (c[..., 0] + c[..., 1] * n + c[..., 2] * inp["cap"] + c[..., 3] * t15 + c[..., 4] * t5
           + c[..., 5] * Hs + c[..., 6] * inp["miss"]
           + h * (c[..., 7] + c[..., 8] * n + c[..., 9] * t15 + c[..., 10] * t5 + c[..., 11] * Hs))
    return np.clip(raw, 0, inp["cap"])


def v1_day(inp: dict, h: int, v1: dict) -> np.ndarray:
    """model/v2_evaluate.py v1_predict on the dense arrays."""
    c = v1["coefficients"]
    start, end = v1["rush_hours_new_york"]
    n, cap = inp["n"], inp["cap"]
    change15 = np.nan_to_num(n - inp["n15"])
    minutes = np.clip((inp["hour_dec"] - start) * 60, 0, (end - start) * 60)[None, :]
    pred30 = np.clip(v1["intercept"] + c["docks_now"] * n + c["docks_change_15"] * change15
                     + c["capacity"] * cap + c["minutes_after_4pm"] * minutes, 0, cap)
    share = min(h, v1["minutes_ahead"]) / v1["minutes_ahead"]
    return np.clip(n + (pred30 - n) * share, 0, cap)


def round_toward_now(pred: np.ndarray, n: np.ndarray) -> np.ndarray:
    return n + np.trunc(pred - n)


def metric_sums(actual: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Per-row values that add up to the METRICS (rows, |error|, error^2, within 2, minutes lost, y, y^2)."""
    err = pred - actual
    divert = pred < LOW_DOCKS
    full = actual < 0.5
    lost = np.where(~divert & full, MINUTES_LOST_FULL, 0) + np.where(divert & ~full, MINUTES_LOST_DETOUR, 0)
    return np.stack([np.ones_like(err), np.abs(err), err ** 2, (np.abs(err) <= 2).astype("float64"),
                     lost.astype("float64"), actual, actual ** 2])


# ---------------------------------------------------------------- splits (D3)
def weekly_rounds(weeks: np.ndarray, first_test_week: int = 3) -> list[dict]:
    """Train on every earlier week, test on the next (the check)."""
    out = []
    for w in range(first_test_week, int(weeks.max()) + 1):
        out.append({"name": f"week {w}", "kind": "weekly", "week": w,
                    "train": weeks < w, "test": weeks == w})
    return out


def day_splits(weeks: np.ndarray, day_types: np.ndarray, n_splits: int = 10, test_per_week: int = 2,
               seed: int = 42) -> list[dict]:
    """Repeated 70/30 splits of whole days: inside every week, `test_per_week` random test days.

    A split is redrawn until its test days include every day type (Mon-Thu, Friday, weekend).
    """
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n_splits:
        test = np.zeros(len(weeks), dtype=bool)
        for w in np.unique(weeks):
            days = np.flatnonzero(weeks == w)
            test[rng.choice(days, size=min(test_per_week, len(days)), replace=False)] = True
        if set(day_types[test]) == {0, 1, 2}:
            out.append({"name": f"split {len(out) + 1}", "kind": "days", "train": ~test, "test": test})
    return out
