"""Model v4 test: gradient boosted trees vs v3 on the same splits and the same test rows.

    .venv/bin/python model/run_v4_gbt.py --only 1   # time one split
    .venv/bin/python model/run_v4_gbt.py            # all 10 day splits + 4 weekly rounds (resumes)
    .venv/bin/python model/run_v4_gbt.py --report   # tables from the saved scores

Rows: v3's 10% sample (model/v4_gbt.py). Per split, v3 (30 areas) is refit from the cached totals
(model/cache/v3, built by run_v3.py) and both models predict the split's test rows.
Bar (user, 2026-12-03): keep the trees only if they beat v3 and the bootstrap 95% range of the
difference is below 0; otherwise scrap them.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import v3, v4_gbt  # noqa: E402
from model.run_v3 import (CACHE as V3_CACHE, DATA, PANEL, THANKSGIVING, bootstrap_days,  # noqa: E402
                          build_store, scores)
from model.v2_data import load_stations  # noqa: E402
from model.v2_rows import HORIZONS  # noqa: E402
from model.v2_situation import N_AREAS, assign_areas, fit_areas  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "model" / "cache" / "v4"
OUT = REPO / "Visualizing_Models"
MODELS = ["v3", "v3_rounded", "gbt", "gbt_rounded", "no_change"]
LABEL = {"v3": "v3 unrounded", "v3_rounded": "v3 (rounded toward now)", "gbt": "Trees unrounded",
         "gbt_rounded": "Trees (rounded toward now)", "no_change": "Docks now"}


def load():
    stations = load_stations(DATA)
    P = v3.dense_panel(pd.read_parquet(PANEL), stations)
    st = stations[stations["capacity"] > 0].copy()
    st["area"] = assign_areas(st["lat"], st["lon"], fit_areas(st, k=N_AREAS))
    area_of = dict(zip(st["station_id"].astype(str), st["area"].astype(int)))
    area = np.array([area_of.get(s, -1) for s in P["ids"]])
    return P, area


def rows(P):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "rows.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    R = v4_gbt.build_rows(P)
    np.savez(path, **R)
    return R


def fit_split_models(P, area, store, R, s, seed, not_valid):
    """v3's formulas, the habits and the trees, fitted on a split's training days."""
    dts = P["day_type"]
    H = v3.habits(store, s["train"], dts, area, N_AREAS)
    C = v3.train_totals(store, s["train"], dts, "all")
    eq = v3.group_equations(C, H, area, N_AREAS)
    del C
    params = v3.fit_groups(eq[0], eq[1], eq[3], N_AREAS)
    t = time.time()
    model, info = v4_gbt.fit(R, H, s["train"], seed=seed, not_valid=not_valid)
    info["fit_seconds"] = round(time.time() - t)
    return params, H, model, info


def split_predictions(P, area, store, R, s, seed, not_valid):
    """Fit v3 and the trees on a split's training days; unrounded predictions for its test rows."""
    params, H, model, info = fit_split_models(P, area, store, R, s, seed, not_valid)
    test = np.flatnonzero(s["test"][R["day"]])
    pv3 = v4_gbt.v3_predict(params["group"], area, R, H, test)
    pg = v4_gbt.predict(model, R, H, test).astype("float64")
    imp = dict(zip(v4_gbt.FEATURES, model.feature_importance("gain").tolist()))
    info.update({"test_rows": int(len(test)), "importance_gain": imp})
    return test, pv3, pg, info


def run_split(P, area, store, R, s, seed, not_valid):
    test, pv3, pg, info = split_predictions(P, area, store, R, s, seed, not_valid)
    y, n = R["y"][test].astype("float64"), R["n"][test].astype("float64")
    preds = {"v3": pv3, "v3_rounded": v3.round_toward_now(pv3, n), "gbt": pg,
             "gbt_rounded": v3.round_toward_now(pg, n), "no_change": n}
    D = len(P["days"])
    hi = np.searchsorted(HORIZONS, R["h"][test])
    key = (R["day"][test].astype("int64") * len(HORIZONS) + hi) * 2 + (n <= v3.LOW_DOCKS)
    acc = np.zeros((len(MODELS), D, len(HORIZONS), 2, len(v3.METRICS)))
    for mi, m in enumerate(MODELS):
        sums = v3.metric_sums(y, preds[m])
        for k in range(len(v3.METRICS)):
            acc[mi, ..., k] = np.bincount(key, sums[k], minlength=D * len(HORIZONS) * 2).reshape(D, -1, 2)
    return acc, info


def report(P, splits, acc, infos):
    days = P["days"]
    holiday = np.isin(days, THANKSGIVING)
    tg_week = set(P["week"][holiday].tolist())
    day_idx = [i for i, s in enumerate(splits) if s["kind"] == "days"]
    week_idx = [i for i, s in enumerate(splits) if s["kind"] == "weekly" and s["week"] not in tg_week]
    out = {}

    def tab(a):
        sc = scores(a)
        return {m: {k: float(sc[k][mi]) for k in ("mae", "within_2", "minutes_lost", "rmse")}
                for mi, m in enumerate(MODELS)}

    normal = acc[day_idx][:, :, ~holiday]                         # (splits, models, days, h, tight, M)
    per_split = [tab(normal[i].sum(axis=(1, 2, 3))) for i in range(len(day_idx))]
    out["day_splits_mean"] = {m: {k: float(np.mean([p[m][k] for p in per_split])) for k in per_split[0][m]}
                              for m in MODELS}
    a, b = MODELS.index("gbt_rounded"), MODELS.index("v3_rounded")
    out["trees_beat_v3_in_splits"] = {
        "mae": int(sum(p["gbt_rounded"]["mae"] < p["v3_rounded"]["mae"] for p in per_split)),
        "minutes_lost": int(sum(p["gbt_rounded"]["minutes_lost"] < p["v3_rounded"]["minutes_lost"] for p in per_split)),
        "unrounded_mae": int(sum(p["gbt"]["mae"] < p["v3"]["mae"] for p in per_split)), "of": len(per_split)}
    per_day = normal.sum(axis=(0, 3, 4))                          # (models, days, M)
    out["bootstrap_mae"] = {
        "trees_rounded_minus_v3_rounded": bootstrap_days(per_day, a, b),
        "trees_unrounded_minus_v3_unrounded": bootstrap_days(per_day, MODELS.index("gbt"), MODELS.index("v3")),
        "trees_rounded_minus_docks_now": bootstrap_days(per_day, a, MODELS.index("no_change"))}
    pooled = normal.sum(axis=(0, 2))                              # (models, h, tight, M)
    out["by_trip_length_mae"] = {m: dict(zip(HORIZONS, scores(pooled[mi].sum(axis=1))["mae"].round(4).tolist()))
                                 for mi, m in enumerate(MODELS)}
    for name, t in (("tight_docks", 1), ("other_docks", 0)):
        out[name] = tab(pooled[:, :, t].sum(axis=1))
    out["thanksgiving_thu_fri"] = tab(acc[day_idx][:, :, holiday].sum(axis=(0, 2, 3, 4)))
    out["weekly_check_normal_weeks"] = tab(acc[week_idx].sum(axis=(0, 2, 3, 4)))
    out["weekly_per_week"] = {splits[i]["name"]: tab(acc[i].sum(axis=(1, 2, 3))) for i in week_idx}
    out["fits"] = infos
    imp = pd.DataFrame([i["importance_gain"] for i in infos.values()]).mean()
    out["importance_share"] = (imp / imp.sum()).round(4).sort_values(ascending=False).to_dict()
    bs = out["bootstrap_mae"]["trees_rounded_minus_v3_rounded"]
    out["verdict"] = "keep trees" if bs["high"] < 0 else "scrap trees"
    (REPO / "model" / "output" / "v4_gbt_summary.json").write_text(json.dumps(out, indent=2, default=float))
    rows = [{"split": splits[day_idx[i]]["name"], "model": LABEL[m], **p[m]} for i, p in enumerate(per_split)
            for m in MODELS]
    pd.DataFrame(rows).round(4).to_csv(OUT / "v4_gbt_day_splits.csv", index=False)
    print(json.dumps({k: out[k] for k in ("day_splits_mean", "trees_beat_v3_in_splits", "bootstrap_mae",
                                          "tight_docks", "weekly_check_normal_weeks", "importance_share",
                                          "verdict")}, indent=1, default=float))


def main(only: int | None = None, report_only: bool = False):
    t = time.time()
    P, area = load()
    store = build_store(P)
    R = rows(P)
    print(f"rows: {len(R['y']):,} ({time.time() - t:.0f}s)", flush=True)
    splits = v3.day_splits(P["week"], P["day_type"]) + v3.weekly_rounds(P["week"])
    acc_path, info_path = CACHE / "scores.npy", CACHE / "fits.json"
    acc = np.load(acc_path) if acc_path.exists() else np.zeros(
        (len(splits), len(MODELS), len(P["days"]), len(HORIZONS), 2, len(v3.METRICS)))
    infos = json.loads(info_path.read_text()) if info_path.exists() else {}
    # Thanksgiving week is never held out for early stopping (first run: it stopped two splits early)
    holiday_week = np.isin(P["week"], P["week"][np.isin(P["days"], THANKSGIVING)])
    todo = [] if report_only else [i for i, s in enumerate(splits) if s["name"] not in infos]
    if only:
        todo = todo[:only]
    for i in todo:
        t = time.time()
        acc[i], infos[splits[i]["name"]] = run_split(P, area, store, R, splits[i], seed=i,
                                                    not_valid=holiday_week)
        np.save(acc_path, acc)
        info_path.write_text(json.dumps(infos, indent=1))
        f = infos[splits[i]["name"]]
        print(f"  {splits[i]['name']}: {f['rounds']} trees, fit {f['fit_seconds']}s, total {time.time() - t:.0f}s",
              flush=True)
    if len(infos) == len(splits):
        report(P, splits, acc, infos)


if __name__ == "__main__":
    args = sys.argv[1:]
    main(only=int(args[args.index("--only") + 1]) if "--only" in args else None, report_only="--report" in args)
