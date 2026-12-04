"""Model v5, method A: % chance of an open dock and 80% range, for v3 and the v4 trees.

    .venv/bin/python model/run_v5.py            # predictions (cached), pools, scoring, report
    .venv/bin/python model/run_v5.py --report   # report from the saved scores

1. Per split (10 day splits + 4 weekly rounds): v3 and the trees fitted on the training days, unrounded
   predictions for the test rows of v3's 10% sample (cached in model/cache/v5/).
2. Error pools: every day-split test row's error (answer - prediction), Thanksgiving Thu/Fri left out.
3. Scoring: a day-split row's chance uses the pool without its own week; a weekly-round row uses only
   earlier weeks. Rivals (factor 17): v2's logistic fed each count, the same logistic recalibrated
   (isotonic, on one held-out week), the count rule used today (go when the rounded count >= 3) and
   "free now = 100%, full now = 0%".
4. Go/reroute cutoff (factor 22): chosen to minimise minutes lost on the other weeks, applied to each week.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import v2_chance, v3, v5_sim  # noqa: E402
from model.run_v3 import THANKSGIVING, build_store  # noqa: E402
from model.run_v4_gbt import load, rows, split_predictions  # noqa: E402
from model.v2_rows import HORIZONS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "model" / "cache" / "v5"
OUT = REPO / "Visualizing_Models"
COUNTS = ["v3", "trees"]
METHODS = ["sim_v3", "sim_trees", "logit_v3", "logit_trees", "recal_v3", "recal_trees",
           "rule_v3", "rule_trees", "free_now"]
LABEL = {"sim_v3": "Simulation on v3", "sim_trees": "Simulation on trees", "logit_v3": "Logistic on v3",
         "logit_trees": "Logistic on trees", "recal_v3": "Recalibrated logistic on v3",
         "recal_trees": "Recalibrated logistic on trees", "rule_v3": "Today's rule on v3 (count >= 3)",
         "rule_trees": "Count rule on trees (count >= 3)", "free_now": "Free now = 100%, full now = 0%"}
BINS = 1001
LOGIT_ROWS = 5_000_000
v2_chance.MAX_ROWS_PER_FIT = 300_000


# ---------------------------------------------------------------- 1. predictions
def predictions(P, area, store, R, splits):
    CACHE.mkdir(parents=True, exist_ok=True)
    holiday_week = np.isin(P["week"], P["week"][np.isin(P["days"], THANKSGIVING)])
    out = []
    for i, s in enumerate(splits):
        path = CACHE / f"preds_{i}.npz"
        if not path.exists():
            t = time.time()
            test, pv3, pg, info = split_predictions(P, area, store, R, s, seed=i, not_valid=holiday_week)
            np.savez(path, test=test.astype("int64"), v3=pv3.astype("float32"), trees=pg.astype("float32"),
                     rounds=np.int64(info["rounds"]))
            print(f"  predictions {s['name']}: {info['rounds']} trees ({time.time() - t:.0f}s)", flush=True)
        z = np.load(path)
        out.append({k: z[k] for k in z.files})
    return out


# ---------------------------------------------------------------- 2. pools
def row_levels(R, idx, tier):
    return v5_sim.levels(R["sit"][idx], np.searchsorted(HORIZONS, R["h"][idx]),
                         v5_sim.band(R["n"][idx]), tier[R["station"][idx]])


def build_pools(P, R, splits, preds, tiers, holiday):
    """Per count model: errors, merge levels, week of every day-split test row (holidays left out)."""
    pools = {}
    day_idx = [i for i, s in enumerate(splits) if s["kind"] == "days"]
    for c in COUNTS:
        err, lv, wk, cnt, h, cap, sit, ans = [], [], [], [], [], [], [], []
        for i in day_idx:
            idx = preds[i]["test"]
            keep = ~holiday[R["day"][idx]]
            idx, p = idx[keep], preds[i][c][keep].astype("float64")
            err.append((R["y"][idx] - p).astype("float32"))
            lv.append(row_levels(R, idx, tiers[i]).astype("int16"))
            wk.append(P["week"][R["day"][idx]])
            cnt.append(p); h.append(R["h"][idx]); cap.append(R["cap"][idx]); sit.append(R["sit"][idx])
            ans.append(R["y"][idx])
        pools[c] = {"err": np.concatenate(err), "levels": np.concatenate(lv), "week": np.concatenate(wk)}
        rng = np.random.default_rng(7)
        n = len(pools[c]["err"])
        pick = rng.choice(n, size=min(LOGIT_ROWS, n), replace=False)
        cat = lambda a: np.concatenate(a)[pick]  # noqa: E731
        pools[c]["logit_rows"] = pd.DataFrame({
            "count": cat(cnt), "h": cat(h), "capacity": cat(cap), "situation": cat(sit),
            "n_future": cat(ans), "week": cat(wk)})
        print(f"  pool {c}: {n:,} errors", flush=True)
    return pools


# ---------------------------------------------------------------- 3. logistic rivals
def logistic_models(pools, n_weeks, weekly_weeks):
    """Plain and recalibrated logistic per count model, for each way of leaving weeks out."""
    from sklearn.isotonic import IsotonicRegression

    def fit(df, weeks):
        return v2_chance.fit_chance(df[df["week"].isin(weeks)])

    def recal(df, fit_weeks, cal_week):
        params = fit(df, fit_weeks)
        cal = df[df["week"] == cal_week]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            v2_chance.predict_chance(params, cal), (cal["n_future"] >= 1).astype(float))
        return params, iso

    out = {}
    all_w = list(range(n_weeks))
    for c in COUNTS:
        df = pools[c]["logit_rows"]
        for w in all_w:                                       # day splits: own week left out
            v = (w + 1) % n_weeks
            out[(c, "days", w)] = (fit(df, [x for x in all_w if x != w]),
                                   recal(df, [x for x in all_w if x not in (w, v)], v))
        for w in weekly_weeks:                                # weekly rounds: earlier weeks only
            out[(c, "weekly", w)] = (fit(df, list(range(w))), recal(df, list(range(w - 1)), w - 1))
        print(f"  logistic fits {c} done", flush=True)
    return out


# ---------------------------------------------------------------- 4. scoring
def score(P, R, splits, preds, tiers, pools, logits, holiday):
    W, D = int(P["week"].max()) + 1, len(P["days"])
    patterns = [[x for x in range(W) if x != w] for w in range(W)] + [list(range(w)) for w in range(W)]
    sims = {c: v5_sim.Pool(pools[c]["err"], pools[c]["levels"], pools[c]["week"],
                           used=pools[c]["levels"].ravel(), n_weeks=W) for c in COUNTS}
    pool_lv = {c: pools[c]["levels"] for c in COUNTS}
    S, M = len(splits), len(METHODS)
    hist = np.zeros((S, M, D, 2, BINS, 2), dtype="float32")     # rows per chance bin: [full, open]
    brier = np.zeros((S, M, D, 2))
    cover = np.zeros((S, len(COUNTS), D, 2, 2))               # [inside range, range width]
    # by trip length: rows per (week, h, chance bin, full/open); Thanksgiving Thu/Fri as "week" W
    hist_h = np.zeros((S, M, W + 1, len(HORIZONS), BINS, 2), dtype="float32")
    merged = {c: np.zeros(3) for c in COUNTS}
    for i, s in enumerate(splits):
        t = time.time()
        idx = preds[i]["test"]
        day, n, y = R["day"][idx], R["n"][idx].astype("float64"), R["y"][idx].astype("float64")
        cap = R["cap"][idx].astype("float64")
        wk = P["week"][day].astype("int64")
        tight = (n <= v3.LOW_DOCKS).astype("int64")
        wk_h = np.where(holiday[day], W, wk) * len(HORIZONS) + np.searchsorted(HORIZONS, R["h"][idx])
        opened = (y >= 0.5).astype("int64")
        allowed = np.ones((len(idx), W), dtype=bool)
        if s["kind"] == "days":
            allowed[np.arange(len(idx)), wk] = False
            pattern = wk
        else:
            allowed[:, s["week"]:] = False
            pattern = np.full(len(idx), W + s["week"])
        lv = row_levels(R, idx, tiers[i])
        chance = {}
        for ci, c in enumerate(COUNTS):
            pred = preds[i][c].astype("float64")
            b = v5_sim.choose(pool_lv[c], lv)
            merged[c] += np.bincount((b >= v5_sim.N0).astype(int) + (b >= v5_sim.N0 + v5_sim.N1), minlength=3)
            chance[f"sim_{c}"], _ = sims[c].chance(b, pred, allowed)
            q = sims[c].ranges(b, pattern, patterns)
            lo, hi = np.clip(pred + q[:, 0], 0, cap), np.clip(pred + q[:, 1], 0, cap)
            key = day.astype("int64") * 2 + tight
            cover[i, ci, ..., 0] = np.bincount(key, (y >= lo - 1e-9) & (y <= hi + 1e-9), minlength=D * 2).reshape(D, 2)
            cover[i, ci, ..., 1] = np.bincount(key, hi - lo, minlength=D * 2).reshape(D, 2)
            df = pd.DataFrame({"count": pred, "h": R["h"][idx], "capacity": cap, "situation": R["sit"][idx]})
            pl, pr = np.zeros(len(idx)), np.zeros(len(idx))
            weeks = np.unique(wk) if s["kind"] == "days" else [s["week"]]
            for w in weeks:
                m = wk == w if s["kind"] == "days" else np.ones(len(idx), dtype=bool)
                plain, (rp, iso) = logits[(c, s["kind"], int(w))]
                pl[m] = v2_chance.predict_chance(plain, df[m])
                pr[m] = iso.predict(v2_chance.predict_chance(rp, df[m]))
            chance[f"logit_{c}"], chance[f"recal_{c}"] = pl, pr
            chance[f"rule_{c}"] = (v3.round_toward_now(pred, n) >= v3.LOW_DOCKS).astype(float)
        chance["free_now"] = (n >= 1).astype(float)
        for mi, m in enumerate(METHODS):
            p = np.nan_to_num(chance[m], nan=0.5)
            bins = np.clip(np.round(p * (BINS - 1)).astype("int64"), 0, BINS - 1)
            k = ((day.astype("int64") * 2 + tight) * BINS + bins) * 2 + opened
            hist[i, mi] = np.bincount(k, minlength=D * 2 * BINS * 2).reshape(D, 2, BINS, 2)
            kh = (wk_h * BINS + bins) * 2 + opened
            hist_h[i, mi] = np.bincount(kh, minlength=(W + 1) * len(HORIZONS) * BINS * 2).reshape(
                W + 1, len(HORIZONS), BINS, 2)
            brier[i, mi] = np.bincount(day.astype("int64") * 2 + tight, (p - opened) ** 2, minlength=D * 2).reshape(D, 2)
        print(f"  scored {s['name']} ({time.time() - t:.0f}s)", flush=True)
    return hist, brier, cover, {c: (merged[c] / merged[c].sum()).tolist() for c in COUNTS}, hist_h


# ---------------------------------------------------------------- 5. report
def day_bootstrap(a_num, b_num, rows, n_boot=5000, seed=0):
    keep = rows > 0
    a_num, b_num, rows = a_num[keep], b_num[keep], rows[keep]
    idx = np.random.default_rng(seed).integers(0, len(rows), size=(n_boot, len(rows)))
    diff = (a_num[idx].sum(1) - b_num[idx].sum(1)) / rows[idx].sum(1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"difference": float((a_num.sum() - b_num.sum()) / rows.sum()), "low": float(lo), "high": float(hi),
            "days": int(len(rows))}


def lost_by_day(H, weeks_of_day, normal, cut_weeks_fn, full_cost=8, detour_cost=3):
    """H: (days, bins, 2) for one method. Each week's cutoff is chosen on cut_weeks_fn(w)'s normal days.

    Returns per-day minutes lost (sum), and the cutoff used per week.
    """
    D = H.shape[0]
    lost, cuts = np.zeros(D), {}
    for w in np.unique(weeks_of_day):
        src = normal & np.isin(weeks_of_day, cut_weeks_fn(w))
        tot = H[src].sum(axis=0)
        c, _ = v5_sim.best_cutoff(tot[:, 0], tot[:, 1], full_cost, detour_cost)
        cuts[int(w)] = c
        ci = int(round(c * (BINS - 1)))
        for d in np.flatnonzero(weeks_of_day == w):
            lost[d] = full_cost * H[d, ci:, 0].sum() + detour_cost * H[d, :ci, 1].sum()
    return lost, cuts


def calibration_table(H):
    """H: (bins, 2) -> share open per 10-point band of chance."""
    edges = np.linspace(0, BINS - 1, 11).round().astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        hi = b + 1 if b == BINS - 1 else b
        seg = H[a:hi]
        rows = seg.sum()
        mean_p = (seg.sum(axis=1) * np.arange(a, hi) / (BINS - 1)).sum() / rows if rows else np.nan
        out.append({"band": f"{a // 10}-{(b // 10)}%", "rows": int(rows), "mean_chance": mean_p,
                    "share_open": seg[:, 1].sum() / rows if rows else np.nan})
    return out


def report(P, splits, hist, brier, cover, merged):
    days = P["days"]
    holiday = np.isin(days, THANKSGIVING)
    tg_week = set(P["week"][holiday].tolist())
    weeks = P["week"].astype(int)
    W = int(weeks.max()) + 1
    di = [i for i, s in enumerate(splits) if s["kind"] == "days"]
    wi = [i for i, s in enumerate(splits) if s["kind"] == "weekly" and s["week"] not in tg_week]
    normal = ~holiday
    out = {"bucket_level_share(full, busyness dropped, band dropped)": merged}

    Hd = hist[di].sum(axis=0)                                  # (M, D, tight, bins, 2)
    Bd = brier[di].sum(axis=0)                                 # (M, D, tight)
    rows_d = Hd.sum(axis=(3, 4))                               # (M, D, tight)
    res, per_day = {}, {}
    for mi, m in enumerate(METHODS):
        H_all = Hd[mi].sum(axis=1)                             # (D, bins, 2)
        lost, cuts = lost_by_day(H_all, weeks, normal, lambda w: [x for x in range(W) if x != w])
        lost_t, _ = lost_by_day(Hd[mi, :, 1], weeks, normal, lambda w: [x for x in range(W) if x != w])
        r = rows_d[mi].sum(axis=1)
        per_day[m] = {"brier": Bd[mi].sum(axis=1), "lost": lost, "rows": r}
        nr = r[normal].sum()
        res[m] = {"label": LABEL[m], "brier": Bd[mi][normal].sum() / nr, "minutes_lost": lost[normal].sum() / nr,
                  "cutoffs_by_week": cuts,
                  "tight_brier": Bd[mi][normal, 1].sum() / rows_d[mi][normal, 1].sum(),
                  "tight_minutes_lost": lost_t[normal].sum() / rows_d[mi][normal, 1].sum(),
                  "thanksgiving_brier": Bd[mi][holiday].sum() / r[holiday].sum()}
    for ci, c in enumerate(COUNTS):
        cv = cover[di, ci].sum(axis=0)                         # (D, tight, 2)
        rr = rows_d[METHODS.index(f"sim_{c}")]
        res[f"sim_{c}"].update({
            "range_coverage": cv[normal, :, 0].sum() / rr[normal].sum(),
            "range_width": cv[normal, :, 1].sum() / rr[normal].sum(),
            "tight_range_coverage": cv[normal, 1, 0].sum() / rr[normal, 1].sum(),
            "tight_range_width": cv[normal, 1, 1].sum() / rr[normal, 1].sum()})
    out["day_splits"] = res

    # per split: which simulation has the lower Brier
    per_split = []
    for i in di:
        b = {m: brier[i, mi][normal].sum() / hist[i, mi][normal].sum() for mi, m in enumerate(METHODS)}
        per_split.append(b)
    out["sim_trees_beats_sim_v3_brier_in_splits"] = int(sum(p["sim_trees"] < p["sim_v3"] for p in per_split))

    def boot(a, b, k):
        return day_bootstrap(per_day[a][k][normal], per_day[b][k][normal], per_day[a]["rows"][normal])
    out["bootstrap"] = {
        "brier sim_trees - sim_v3": boot("sim_trees", "sim_v3", "brier"),
        "minutes_lost sim_trees - sim_v3": boot("sim_trees", "sim_v3", "lost"),
        "brier sim_v3 - logit_v3": boot("sim_v3", "logit_v3", "brier"),
        "brier sim_v3 - recal_v3": boot("sim_v3", "recal_v3", "brier"),
        "brier sim_trees - recal_trees": boot("sim_trees", "recal_trees", "brier"),
        "minutes_lost sim_v3 - rule_v3": boot("sim_v3", "rule_v3", "lost"),
        "minutes_lost sim_trees - rule_v3": boot("sim_trees", "rule_v3", "lost"),
        "minutes_lost recal_v3 - rule_v3": boot("recal_v3", "rule_v3", "lost"),
    }

    # weekly check (normal weeks): cutoff chosen on earlier weeks' day-split rows
    wk_res = {}
    for mi, m in enumerate(METHODS):
        H = hist[wi, mi].sum(axis=0).sum(axis=1)               # (D, bins, 2)
        Hcut = Hd[mi].sum(axis=1)
        lost = 0.0
        for i in wi:
            w = splits[i]["week"]
            src = normal & (weeks < w)
            tot = Hcut[src].sum(axis=0)
            c, _ = v5_sim.best_cutoff(tot[:, 0], tot[:, 1])
            ci = int(round(c * (BINS - 1)))
            sel = weeks == w
            lost += 8 * H[sel, ci:, 0].sum() + 3 * H[sel, :ci, 1].sum()
        rows = H.sum()
        wk_res[m] = {"brier": brier[wi, mi].sum() / rows, "minutes_lost": lost / rows}
    out["weekly_check_normal_weeks"] = wk_res

    # factor 23: does the cutoff hold when the minute costs change? (simulation methods, all normal days)
    sens = {}
    for m in ("sim_v3", "sim_trees"):
        tot = Hd[METHODS.index(m)].sum(axis=1)[normal].sum(axis=0)
        sens[m] = {f"full {f} / detour {d}": v5_sim.best_cutoff(tot[:, 0], tot[:, 1], f, d)[0]
                   for f in (5, 8, 12) for d in (2, 3, 5)}
    out["cutoff_by_costs"] = sens
    out["calibration"] = {m: calibration_table(Hd[mi][normal].sum(axis=(0, 1))) for mi, m in enumerate(METHODS)}

    (REPO / "model" / "output" / "v5_summary.json").write_text(json.dumps(out, indent=2, default=float))
    t = pd.DataFrame([{"method": v["label"], **{k: v.get(k) for k in (
        "brier", "minutes_lost", "tight_brier", "tight_minutes_lost", "range_coverage", "range_width",
        "thanksgiving_brier")}} for v in res.values()])
    t.round(4).to_csv(OUT / "v5_day_splits.csv", index=False)
    pd.DataFrame([{"method": LABEL[m], **row} for m, rows in out["calibration"].items() for row in rows]) \
        .round(4).to_csv(OUT / "v5_calibration.csv", index=False)
    print(t.round(4).to_string(index=False))
    print(json.dumps({k: out[k] for k in ("sim_trees_beats_sim_v3_brier_in_splits", "bootstrap",
                                          "weekly_check_normal_weeks", "cutoff_by_costs",
                                          "bucket_level_share(full, busyness dropped, band dropped)")},
                     indent=1, default=float))


def lost_at(H, c, full_cost=8, detour_cost=3):
    """Minutes lost (sum) for H (bins, 2) when going at chance >= c."""
    ci = int(round(c * (BINS - 1)))
    return full_cost * H[ci:, 0].sum() + detour_cost * H[:ci, 1].sum()


def report_trip_length(splits, hist_h):
    """Minutes lost by trip length (day splits, normal days). Cutoffs are chosen on the other weeks:
    one cutoff for all trip lengths (as in the main report), and one per trip length."""
    di = [i for i, s in enumerate(splits) if s["kind"] == "days"]
    Hh = hist_h[di].sum(axis=0)                                # (M, W+1, h, bins, 2)
    W = Hh.shape[1] - 1
    out = {}
    for mi, m in enumerate(METHODS):
        one, per_h, rows = np.zeros(len(HORIZONS)), np.zeros(len(HORIZONS)), np.zeros(len(HORIZONS))
        cuts_h = np.zeros((W, len(HORIZONS)))
        for w in range(W):
            others = [x for x in range(W) if x != w]
            tot = Hh[mi, others].sum(axis=(0, 1))
            c_all, _ = v5_sim.best_cutoff(tot[:, 0], tot[:, 1])
            for hi in range(len(HORIZONS)):
                t_h = Hh[mi, others, hi].sum(axis=0)
                c_h, _ = v5_sim.best_cutoff(t_h[:, 0], t_h[:, 1])
                cuts_h[w, hi] = c_h
                H = Hh[mi, w, hi]
                one[hi] += lost_at(H, c_all)
                per_h[hi] += lost_at(H, c_h)
                rows[hi] += H.sum()
        out[m] = {"one_cutoff": dict(zip(HORIZONS, (one / rows).round(4).tolist())),
                  "cutoff_per_trip_length": dict(zip(HORIZONS, (per_h / rows).round(4).tolist())),
                  "per_trip_length_cutoffs_median": dict(zip(HORIZONS, np.median(cuts_h, axis=0).round(3).tolist())),
                  "overall_one_cutoff": float(one.sum() / rows.sum()),
                  "overall_cutoff_per_trip_length": float(per_h.sum() / rows.sum())}
    # combined rule: for each trip length, the better of free-now and each simulation (chosen per h
    # on the other weeks, then scored on the left-out week)
    comb = {}
    for c in COUNTS:
        a, b = METHODS.index(f"sim_{c}"), METHODS.index("free_now")
        lost, rows, picks = 0.0, 0.0, np.zeros((W, len(HORIZONS)), dtype=int)
        for w in range(W):
            others = [x for x in range(W) if x != w]
            for hi in range(len(HORIZONS)):
                cand = {}
                for k in (a, b):
                    t_h = Hh[k, others, hi].sum(axis=0)
                    c_h, curve = v5_sim.best_cutoff(t_h[:, 0], t_h[:, 1])
                    cand[k] = (curve.min(), c_h)
                k = min(cand, key=lambda x: cand[x][0])
                picks[w, hi] = k == a
                lost += lost_at(Hh[k, w, hi], cand[k][1])
                rows += Hh[k, w, hi].sum()
        comb[f"best_of_sim_{c}_and_free_now"] = {
            "minutes_lost": lost / rows,
            "share_of_weeks_simulation_picked_by_trip_length": dict(zip(HORIZONS, picks.mean(axis=0).round(2).tolist()))}
    out["combined"] = comb
    path = REPO / "model" / "output" / "v5_by_trip_length.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    t = pd.DataFrame({LABEL[m]: out[m]["cutoff_per_trip_length"] for m in METHODS}).T
    t.columns = [f"{h} min" for h in HORIZONS]
    t.round(4).to_csv(OUT / "v5_minutes_lost_by_trip_length.csv")
    print(t[[c for c in t.columns if c in ("5 min", "10 min", "20 min", "30 min", "45 min", "60 min")]]
          .loc[[LABEL[m] for m in ("sim_v3", "sim_trees", "recal_v3", "free_now", "rule_v3")]].round(4).to_string())
    print(json.dumps({m: {k: out[m][k] for k in ("overall_one_cutoff", "overall_cutoff_per_trip_length")}
                      for m in METHODS}, indent=1))
    print(json.dumps(comb, indent=1, default=float))


def main(report_only=False):
    t = time.time()
    P, area = load()
    store = build_store(P)
    R = rows(P)
    splits = v3.day_splits(P["week"], P["day_type"]) + v3.weekly_rounds(P["week"])
    holiday = np.isin(P["days"], THANKSGIVING)
    print(f"loaded ({time.time() - t:.0f}s)", flush=True)
    saved = CACHE / "scores.npz"
    if report_only and saved.exists():
        z = np.load(saved, allow_pickle=True)
        report(P, splits, z["hist"], z["brier"], z["cover"], z["merged"].item())
        return report_trip_length(splits, np.load(CACHE / "hist_by_trip_length.npy"))
    preds = predictions(P, area, store, R, splits)
    tiers = [v5_sim.tiers(v5_sim.activity(P, s["train"])) for s in splits]
    pools = build_pools(P, R, splits, preds, tiers, holiday)
    W = int(P["week"].max()) + 1
    logits = logistic_models(pools, W, [s["week"] for s in splits if s["kind"] == "weekly"])
    hist, brier, cover, merged, hist_h = score(P, R, splits, preds, tiers, pools, logits, holiday)
    np.savez(saved, hist=hist, brier=brier, cover=cover, merged=np.array(merged, dtype=object))
    np.save(CACHE / "hist_by_trip_length.npy", hist_h)
    report(P, splits, hist, brier, cover, merged)
    report_trip_length(splits, hist_h)


if __name__ == "__main__":
    main(report_only="--report" in sys.argv[1:])
