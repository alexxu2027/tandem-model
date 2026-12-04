"""Fit and score model v3 on all the data; write tables and charts to Visualizing_Models/.

    .venv/bin/python model/run_v3.py            # everything
    .venv/bin/python model/run_v3.py --report   # reuse the cached totals and scores

1. Running totals per day (cached in model/cache/v3/): all data, and the v2 experiment sample.
2. Splits: 10 repeated 70/30 splits of whole days (main score) + 4 weekly rounds (check).
3. Per split: habits from its training days; formulas for areas, traffic types (6, 8, 10) and the
   v2 setup (10% sample, 15-minute starts, areas).
4. Scoring pass over every test day: v3 variants (unrounded and rounded toward now), v2 setup,
   v1 (as Tandem-App uses it), docks now, training average.
5. Final model: FINAL_GROUPING (D7b, decided 2026-12-03: 30 areas), fit on all days
   -> model/output/v3_params.npz.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import v3  # noqa: E402
from model.v2_data import load_stations  # noqa: E402
from model.v2_evaluate import V1  # noqa: E402
from model.v2_rows import HORIZONS  # noqa: E402
from model.v2_situation import N_AREAS, SITUATIONS, assign_areas, fit_areas  # noqa: E402
from model.run_v2_experiments import COLORS, GRID, INK, MUTED, SURF, style  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO.parent / "tandem-data"
PANEL = REPO / "model" / "cache" / "panel-2026-12-02-004021-1241.parquet"  # Oct 14 - Dec 1, as v2
CACHE = REPO / "model" / "cache" / "v3"
OUT = REPO / "Visualizing_Models"
OUTPUT = REPO / "model" / "output"
TYPE_KS = [6, 8, 10]
FINAL_GROUPING = "areas"   # D7b: traffic types tied with areas (not significant) and were unstable
CONFIGS = ["areas"] + [f"types{k}" for k in TYPE_KS] + ["v2_setup"]
MODELS = ([f"{c}{r}" for c in CONFIGS for r in ("", "_rounded")] + ["v1", "no_change", "train_average"])
LABEL = {"areas": "v3, 30 areas", **{f"types{k}": f"v3, {k} traffic types" for k in TYPE_KS},
         "v2_setup": "v2 setup (10% sample, areas)", "v1": "v1 (as the app uses it)",
         "no_change": "Docks now", "train_average": "Training average"}
# Days left out of scores and the error pool: travel is unusual. Thanksgiving Thu/Fri (seen in the
# data) and, ahead of time, Christmas Eve/Day and New Year's Eve/Day.
HOLIDAYS = [pd.Timestamp(d) for d in ("2026-11-26", "2026-11-27", "2026-12-24", "2026-12-25",
                                      "2026-12-31", "2027-01-01")]
STORE_KEYS = ["tot_all", "tot_sample", "cross_all", "cross_sample", "chg", "cnt", "chg_cross", "cnt_cross"]


def label(m: str) -> str:
    base = m.replace("_rounded", "")
    return LABEL[base] + (" rounded" if m.endswith("_rounded") else "")


def build_store(P: dict) -> dict:
    """Pass 1: daily totals, saved as .npy files so later runs skip this."""
    CACHE.mkdir(parents=True, exist_ok=True)
    D, N = len(P["days"]), len(P["ids"])
    meta = {"panel": PANEL.name, "days": D, "stations": N, "K": v3.K}
    meta_path = CACHE / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) == meta:
        return {k: np.load(CACHE / f"{k}.npy", mmap_mode="r") for k in STORE_KEYS}
    shapes = {"tot_all": (D, N, 24, v3.K), "tot_sample": (D, N, 24, v3.K), "cross_all": (D, N, v3.K),
              "cross_sample": (D, N, v3.K), "chg": (D, N, 24), "cnt": (D, N, 24), "chg_cross": (D, N),
              "cnt_cross": (D, N)}
    store = {k: np.lib.format.open_memmap(CACHE / f"{k}.npy", mode="w+", dtype="float64", shape=s)
             for k, s in shapes.items()}
    t = time.time()
    for d in range(D):
        part = v3.day_totals(P, d)
        for k in STORE_KEYS:
            store[k][d] = part[k]
        if d % 7 == 0:
            print(f"  totals: day {d + 1}/{D} ({time.time() - t:.0f}s)", flush=True)
    for a in store.values():
        a.flush()
    meta_path.write_text(json.dumps(meta))
    return {k: np.load(CACHE / f"{k}.npy", mmap_mode="r") for k in STORE_KEYS}


def fit_split(store: dict, P: dict, train: np.ndarray, area: np.ndarray) -> dict:
    """Habits and every grouping's formulas from one split's training days."""
    dts = P["day_type"]
    H = v3.habits(store, train, dts, area, N_AREAS)
    C_all = v3.train_totals(store, train, dts, "all")
    out = {"H": H, "params": {}, "group": {}, "eq": {},
           "train_average": C_all[..., v3.K_UU].sum() / C_all[..., 0].sum()}
    groupings = {"areas": (area, N_AREAS)}
    for k in TYPE_KS:
        types, centers = v3.traffic_types(H, k)
        groupings[f"types{k}"] = (types, k)
        out[f"centers{k}"] = centers
    for name, (group, G) in groupings.items():
        eq = v3.group_equations(C_all, H, group, G)
        out["params"][name], out["group"][name] = v3.fit_groups(eq[0], eq[1], eq[3], G), group
        out["eq"][name] = eq
    del C_all
    C_s = v3.train_totals(store, train, dts, "sample")
    eq = v3.group_equations(C_s, H, area, N_AREAS)
    out["params"]["v2_setup"], out["group"]["v2_setup"] = v3.fit_groups(eq[0], eq[1], eq[3], N_AREAS), area
    return out


def score_pass(P: dict, splits: list[dict], fits: list[dict]) -> np.ndarray:
    """Pass 2: metric sums per (split, model, day, h, situation, tight dock) for every test row."""
    D = len(P["days"])
    acc = np.zeros((len(splits), len(MODELS), D, len(HORIZONS), len(SITUATIONS), 2, len(v3.METRICS)))
    nkey = len(SITUATIONS) * 2
    t = time.time()
    for d in range(D):
        which = [i for i, s in enumerate(splits) if s["test"][d]]
        if not which:
            continue
        inp = v3.day_inputs(P, d)
        tight = (inp["n"] <= 3).astype("int64")
        key = inp["sit"][None, :].astype("int64") * 2 + tight
        hz = [v3.horizon(P, inp, h) for h in HORIZONS]
        preds = {}
        for hi, h in enumerate(HORIZONS):
            preds[(hi, "v1")] = v3.v1_day(inp, h, V1)
        for i in which:
            f = fits[i]
            Hs = f["H"][:, inp["day_type"], inp["hour"]]
            per = {}
            for c in CONFIGS:
                coef = v3.gather(f["params"][c]["group"], inp, f["group"][c])
                for hi, h in enumerate(HORIZONS):
                    per[(hi, c)] = v3.predict(coef, inp, Hs, h)
                del coef
            for hi, h in enumerate(HORIZONS):
                y, valid, _ = hz[hi]
                kv, yv, nv = key[valid], y[valid], inp["n"][valid]
                rowpreds = {}
                for c in CONFIGS:
                    p = per[(hi, c)][valid]
                    rowpreds[c], rowpreds[f"{c}_rounded"] = p, v3.round_toward_now(p, nv)
                rowpreds["v1"] = preds[(hi, "v1")][valid]
                rowpreds["no_change"] = nv
                rowpreds["train_average"] = np.full(len(yv), f["train_average"])
                for mi, m in enumerate(MODELS):
                    sums = v3.metric_sums(yv, rowpreds[m])
                    for k in range(len(v3.METRICS)):
                        acc[i, mi, d, hi, :, :, k] += np.bincount(kv, sums[k], minlength=nkey).reshape(-1, 2)
        if d % 7 == 0:
            print(f"  scoring: day {d + 1}/{D} ({time.time() - t:.0f}s)", flush=True)
    return acc


def scores(m: np.ndarray) -> dict:
    """METRICS sums (last axis) -> the usual scores."""
    rows, ab, sq, w2, lost, y, y2 = (m[..., k] for k in range(7))
    with np.errstate(invalid="ignore", divide="ignore"):
        ss_tot = y2 - y ** 2 / rows
        return {"rows": rows, "mae": ab / rows, "rmse": np.sqrt(sq / rows), "r2": 1 - sq / ss_tot,
                "within_2": w2 / rows, "minutes_lost": lost / rows}


def table(acc_sel: np.ndarray, sum_axes: tuple, index: dict) -> pd.DataFrame:
    """Scores after summing `sum_axes`; `index` names the remaining leading axes."""
    m = acc_sel.sum(axis=sum_axes)
    s = scores(m)
    grids = np.meshgrid(*[np.arange(len(v)) for v in index.values()], indexing="ij")
    out = pd.DataFrame({name: np.asarray(vals)[g.ravel()] for (name, vals), g in zip(index.items(), grids)})
    for k, v in s.items():
        out[k] = v.ravel()
    return out


def bootstrap_days(acc_days: np.ndarray, a: int, b: int, n_boot: int = 5000, seed: int = 0) -> dict:
    """Difference in average error (model a - model b) with a 95% interval from resampling whole days.

    acc_days: (models, days, METRICS) summed over the day splits where each day was a test day.
    """
    rows, ab_a, ab_b = acc_days[a, :, 0], acc_days[a, :, 1], acc_days[b, :, 1]
    keep = rows > 0
    rows, ab_a, ab_b = rows[keep], ab_a[keep], ab_b[keep]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rows), size=(n_boot, len(rows)))
    diff = (ab_a[idx].sum(1) - ab_b[idx].sum(1)) / rows[idx].sum(1)
    point = (ab_a.sum() - ab_b.sum()) / rows.sum()
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"difference": point, "low": lo, "high": hi, "share_of_resamples_below_0": float((diff < 0).mean()),
            "days": int(len(rows))}


def describe_types(H: np.ndarray, types: np.ndarray, k: int) -> pd.DataFrame:
    """Each traffic type's average habit (free docks per hour) at key times, to name it."""
    out = []
    for t in range(k):
        h = H[types == t].mean(axis=0) * 60                      # per hour
        out.append({"type": t, "stations": int((types == t).sum()),
                    "MonThu_7_10am": h[0, 7:10].mean(), "MonThu_4_7pm": h[0, 16:19].mean(),
                    "MonThu_midday": h[0, 10:16].mean(), "weekend_10am_6pm": h[2, 10:18].mean(),
                    "overnight": h[0, 0:5].mean(), "busyness": np.sqrt((h ** 2).mean())})
    return pd.DataFrame(out)


def chart_trip_length(t: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200); fig.patch.set_facecolor(SURF); style(ax)
    lines = [("best_rounded", "#2a78d6"), ("v2_setup_rounded", "#85B7EB"), ("v1", COLORS["v1"]),
             ("no_change", COLORS["no_change"])]
    for m, col in lines:
        d = t[t["model"] == m]
        ax.plot(d["h"], d["mae"], color=col, lw=2, marker="o", ms=4, label=d["label"].iloc[0])
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("Minutes until arrival", color=MUTED, fontsize=9)
    ax.set_ylabel("Average error (docks)", color=MUTED, fontsize=9)
    ax.set_title("v3: average error by trip length (10 day splits, all data)", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(path, facecolor=SURF); plt.close(fig)


def chart_configs(c: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=200); fig.patch.set_facecolor(SURF); style(ax)
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.yaxis.grid(False)
    y = np.arange(len(c))[::-1]
    ax.barh(y, c["mae_mean"], color="#85B7EB", height=0.6)
    ax.errorbar(c["mae_mean"], y, xerr=[c["mae_mean"] - c["mae_min"], c["mae_max"] - c["mae_mean"]],
                fmt="none", ecolor=INK, lw=1, capsize=3)
    ax.set_yticks(y, c["label"], fontsize=8.5, color=INK)
    ax.set_xlim(c["mae_min"].min() * 0.97, c["mae_max"].max() * 1.01)
    for yi, v in zip(y, c["mae_mean"]):
        ax.text(v, yi + 0.33, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("Average error, rounded toward now (docks); bar = mean of 10 day splits, line = range",
                  color=MUTED, fontsize=8.5)
    ax.set_title("v3 groupings compared (axis zoomed in)", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(path, facecolor=SURF); plt.close(fig)


def main(report_only: bool = False):
    OUT.mkdir(exist_ok=True); OUTPUT.mkdir(exist_ok=True)
    t = time.time()
    stations = load_stations(DATA)
    P = v3.dense_panel(pd.read_parquet(PANEL), stations)
    st = stations[stations["capacity"] > 0].copy()
    st["area"] = assign_areas(st["lat"], st["lon"], fit_areas(st, k=N_AREAS))
    area_of = dict(zip(st["station_id"].astype(str), st["area"].astype(int)))
    area = np.array([area_of.get(s, -1) for s in P["ids"]])
    print(f"panel: {len(P['ids'])} stations x {P['docks'].shape[1]} slots, {len(P['days'])} days "
          f"({time.time() - t:.0f}s)", flush=True)

    store = build_store(P)
    splits = v3.day_splits(P["week"], P["day_type"]) + v3.weekly_rounds(P["week"])
    t = time.time()
    fits = []
    for s in splits:
        fits.append(fit_split(store, P, s["train"], area))
        print(f"  fitted {s['name']} ({time.time() - t:.0f}s)", flush=True)
    for f in fits:
        f.pop("eq")
    if report_only:
        acc = np.load(CACHE / "scores.npy")
    else:
        acc = score_pass(P, splits, fits)
        np.save(CACHE / "scores.npy", acc)
    report(P, splits, fits, acc, store, area)


def report(P, splits, fits, acc, store, area):
    days = P["days"]
    day_idx = [i for i, s in enumerate(splits) if s["kind"] == "days"]
    week_idx = [i for i, s in enumerate(splits) if s["kind"] == "weekly"]
    holiday = np.isin(days, HOLIDAYS)
    summary = {}

    # Day splits: per split, per model (all test days; Thanksgiving Thu/Fri reported apart)
    normal = acc[day_idx][:, :, ~holiday]
    per_split = table(normal, (2, 3, 4, 5), {"split": [splits[i]["name"] for i in day_idx], "model": MODELS})
    per_split["label"] = per_split["model"].map(label)
    per_split.round(4).to_csv(OUT / "v3_results_by_day_split.csv", index=False)
    agg = per_split.groupby("model", sort=False).agg(
        mae_mean=("mae", "mean"), mae_min=("mae", "min"), mae_max=("mae", "max"), rmse=("rmse", "mean"),
        within_2=("within_2", "mean"), minutes_lost=("minutes_lost", "mean"), r2=("r2", "mean")).reset_index()
    agg["label"] = agg["model"].map(label)
    agg.round(4).to_csv(OUT / "v3_results_overall_day_splits.csv", index=False)

    # Which grouping wins (rounded, mean over splits); type count chosen by the same score
    cand = agg[agg["model"].isin([f"{c}_rounded" for c in CONFIGS if c != "v2_setup"])].sort_values("mae_mean")
    summary["lowest_error_config"] = cand["model"].iloc[0].replace("_rounded", "")
    best = FINAL_GROUPING
    best_types = min((f"types{k}" for k in TYPE_KS),
                     key=lambda c: float(agg.loc[agg["model"] == f"{c}_rounded", "mae_mean"].iloc[0]))
    summary["final_config"], summary["best_types"] = best, best_types
    wins = {}
    for other in ["v1", "no_change", "v2_setup_rounded", f"{best_types}_rounded"]:
        a = per_split[per_split["model"] == f"{best}_rounded"].set_index("split")
        b = per_split[per_split["model"] == other].set_index("split")
        wins[other] = {"mae": int((a["mae"] < b["mae"]).sum()), "minutes_lost": int((a["minutes_lost"] < b["minutes_lost"]).sum()),
                       "of": len(a)}
    summary["final_beats_in_splits"] = wins

    # Thanksgiving Thursday/Friday, when a split tested them
    hol = acc[day_idx][:, :, holiday]
    ht = table(hol.sum(axis=0, keepdims=True), (0, 2, 3, 4, 5), {"model": MODELS})
    ht["label"] = ht["model"].map(label)
    ht.round(4).to_csv(OUT / "v3_results_thanksgiving_days.csv", index=False)

    # Weekly check
    wk = table(acc[week_idx], (2, 3, 4, 5), {"week": [splits[i]["week"] for i in week_idx], "model": MODELS})
    wk["label"] = wk["model"].map(label)
    wk.round(4).to_csv(OUT / "v3_results_weekly_check.csv", index=False)
    nw = table(acc[[i for i in week_idx if splits[i]["week"] < 6]].sum(axis=0), (1, 2, 3, 4), {"model": MODELS})
    nw["label"] = nw["model"].map(label)
    nw.round(4).to_csv(OUT / "v3_results_weekly_check_normal_weeks.csv", index=False)

    # Breakdowns on the day splits (summed over splits)
    pooled = normal.sum(axis=0)                                  # (models, days, h, sit, tight, M)
    by_h = table(pooled, (1, 3, 4), {"model": MODELS, "h": HORIZONS})
    by_h["label"] = by_h["model"].map(label)
    by_h.round(4).to_csv(OUT / "v3_results_by_trip_length.csv", index=False)
    by_sit = table(pooled, (1, 2, 4), {"model": MODELS, "situation": SITUATIONS})
    by_sit.round(4).to_csv(OUT / "v3_results_by_situation.csv", index=False)
    by_tight = table(pooled, (1, 2, 3), {"model": MODELS, "tight (3 or fewer free now)": [False, True]})
    by_tight.round(4).to_csv(OUT / "v3_results_tight_docks.csv", index=False)

    # Significance of the improvement: bootstrap over whole test days
    per_day = normal.sum(axis=(0, 3, 4, 5))                      # (models, days, M)
    bi = MODELS.index(f"{best}_rounded")
    summary["bootstrap_mae_difference"] = {other: bootstrap_days(per_day, bi, MODELS.index(other))
                                           for other in ["v1", "no_change", "v2_setup_rounded"]}
    summary["bootstrap_types_minus_areas"] = bootstrap_days(per_day, MODELS.index(f"{best_types}_rounded"), bi)

    # Traffic types: stability across splits, and what each type is
    from sklearn.metrics import adjusted_rand_score
    stability = {}
    for k in TYPE_KS:
        labs = [f["group"][f"types{k}"] for f in [fits[i] for i in day_idx]]
        aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(len(labs)) for j in range(i + 1, len(labs))]
        stability[k] = {"mean_ARI": float(np.mean(aris)), "min_ARI": float(np.min(aris))}
    summary["type_stability"] = stability

    # Final model: winning grouping, all days
    all_days = np.ones(len(days), dtype=bool)
    H = v3.habits(store, all_days, P["day_type"], area, N_AREAS)
    C = v3.train_totals(store, all_days, P["day_type"], "all")
    if best == "areas":
        group, G = area, N_AREAS
    else:
        group, _ = v3.traffic_types(H, int(best.replace("types", "")))
        G = int(best.replace("types", ""))
    XtX, Xty, yy, rows = v3.group_equations(C, H, group, G)
    params = v3.fit_groups(XtX, Xty, rows, G)
    np.savez(OUTPUT / "v3_params.npz", group_coef=params["group"], situation_coef=params["situation"],
             fallback=params["fallback"], rows=params["rows"], station_ids=P["ids"], station_group=group,
             habit=H, features=np.array(params["features"]), situations=np.array(SITUATIONS))
    summary["final"] = {"grouping": best, "groups": int(len(SITUATIONS) * G),
                        "fallbacks": int(params["fallback"].sum()), "training_rows": int(rows.sum()),
                        "min_group_rows": int(params["rows"][~params["fallback"]].min()),
                        "median_group_rows": float(np.median(params["rows"][~params["fallback"]]))}
    if best != "areas":
        describe_types(H, group, G).round(3).to_csv(OUT / "v3_traffic_types.csv", index=False)
    tt_k = int(best_types.replace("types", ""))
    tgroup, _ = v3.traffic_types(H, tt_k)
    describe_types(H, tgroup, tt_k).round(3).to_csv(OUT / f"v3_traffic_types_{tt_k}.csv", index=False)
    # Coefficient table for the largest group (v1-style, for the slides)
    s_big, g_big = np.unravel_index(np.argmax(np.where(params["fallback"], 0, params["rows"])), params["rows"].shape)
    i = s_big * G + g_big
    tab = v3.coefficient_table(XtX[i], Xty[i], yy[i], rows[i], params["group"][s_big, g_big], params["skipped"][s_big, g_big])
    tab.to_csv(OUT / "v3_coefficients_largest_group.csv")
    summary["largest_group"] = {"situation": SITUATIONS[s_big], "group": int(g_big), "rows": int(rows[i])}
    # Same-situation coefficients across groups: how much do formulas differ?
    summary["coef_spread_mon_thu_morning_rush"] = {
        f: [float(np.percentile(params["group"][1, ~params["fallback"][1], j], q)) for q in (10, 50, 90)]
        for j, f in enumerate(params["features"])}

    best_rounded_h = by_h[by_h["model"] == f"{best}_rounded"].assign(model="best_rounded")
    chart_trip_length(pd.concat([by_h, best_rounded_h]), OUT / "v3_error_by_trip_length.png")
    cc = agg[agg["model"].isin([f"{c}_rounded" for c in CONFIGS])].copy()
    chart_configs(cc, OUT / "v3_groupings_compared.png")
    (OUTPUT / "v3_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main(report_only="--report" in sys.argv)
