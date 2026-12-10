"""Export v6 for Tandem-App: the v5 trees plus the inputs that passed the v6 test (model/run_v6_inputs.py).

    .venv/Scripts/python model/export_v6_app.py        # writes model/output/app_v6/{docks,bikes}/

Same as model/export_v5_app.py (fixed tree count = median of the 10 day splits, % table from the day
splits' out-of-sample errors, holidays left out), with these extra inputs (user, 2026-12-10):
  docks  nbr_fill, nbr_t15
  bikes  nbr_fill, nbr_t15, ebikes
Broken docks/bikes are left out (too small a gain). The weekly rounds are skipped: the table uses only
the day splits. Data: the v3-v5 panel (Oct 14 - Dec 1), as the shipped v5.
meta.json lists the inputs in order; check.json carries them, for the app's parity test.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import v3, v4_gbt, v5_sim, v6_inputs as v6  # noqa: E402
from model import run_v6_inputs as run  # noqa: E402
from model.export_v5_app import CHECK_ROWS, app_chance, cell_levels  # noqa: E402
from model.run_v3 import HOLIDAYS  # noqa: E402
from model.run_v5 import row_levels  # noqa: E402
from model.v2_rows import HORIZONS  # noqa: E402
from model.v2_situation import N_AREAS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "model" / "output" / "app_v6"
EXTRA = {"docks": ["nbr_fill", "nbr_t15"], "bikes": ["nbr_fill", "nbr_t15", "ebikes"]}


def build(count: str) -> dict:
    import lightgbm as lgb

    t = time.time()
    D = run.prepare(count, smoke=False)
    P, R, X, area, store = D["P"], D["R"], D["X"], D["area"], D["store"]
    extra = EXTRA[count]
    holiday = np.isin(P["days"], HOLIDAYS)
    every = np.ones(len(P["days"]), dtype=bool)
    day_splits = [s for s in D["splits"] if s["kind"] == "days"]

    # 1. the day splits: out-of-sample predictions (unrounded, as run_v4_gbt.split_predictions) and tree counts
    err, lv, wk, rounds = [], [], [], []
    for i, s in enumerate(day_splits):
        H = v3.habits(store, s["train"], P["day_type"], area, N_AREAS)
        model = run.fit(R, H, X, extra, s["train"], seed=i, not_valid=D["holiday_week"],
                        max_rounds=v4_gbt.MAX_ROUNDS)
        test = np.flatnonzero(s["test"][R["day"]])
        change = model.predict(run.matrix(R, H, X, extra, test), num_iteration=model.best_iteration)
        pred = np.clip(R["n"][test] + change, 0, R["cap"][test])
        keep = ~holiday[R["day"][test]]
        idx, p = test[keep], pred[keep]
        tier = v5_sim.tiers(v5_sim.activity(P, s["train"]))
        err.append((R["y"][idx] - p).astype("float32"))
        lv.append(row_levels(R, idx, tier).astype("int16"))
        wk.append(P["week"][R["day"][idx]])
        rounds.append(int(model.best_iteration))
        print(f"  {count} {s['name']}: {rounds[-1]} trees ({time.time() - t:.0f}s)", flush=True)
    n_trees = int(np.median(rounds))

    # 2. the shipped trees, from every day
    H = v3.habits(store, every, P["day_type"], area, N_AREAS)
    m = v4_gbt.train_rows(R, every)
    ds = lgb.Dataset(run.matrix(R, H, X, extra, m), (R["y"] - R["n"])[m], feature_name=v4_gbt.FEATURES + extra,
                     categorical_feature=["day_type"], free_raw_data=True)
    model = lgb.train({**v4_gbt.PARAMS, "seed": v4_gbt.SEED if hasattr(v4_gbt, "SEED") else 0}, ds,
                      num_boost_round=n_trees)
    print(f"{count}: {n_trees} trees on all {len(P['days'])} days ({time.time() - t:.0f}s)", flush=True)

    # 3. busyness from every day; the table from the day splits' errors (as export_v5_app.build)
    tier = v5_sim.tiers(v5_sim.activity(P, every))
    err, lv, wk = np.concatenate(err), np.concatenate(lv), np.concatenate(wk)
    W = int(P["week"].max()) + 1
    pool = v5_sim.Pool(err, lv, wk, used=lv.ravel(), n_weeks=W)
    cells = cell_levels()
    bucket = v5_sim.choose(lv, cells)
    merged = [int((bucket == cells[:, k]).sum()) for k in range(3)]
    chance = v5_sim.chance_table(pool, bucket)
    shape = (v5_sim.N_SIT, v5_sim.N_H, v5_sim.N_BAND, v5_sim.N_TIER)
    chance_u16 = np.round(chance * 10000).astype("uint16").reshape(shape + (len(v5_sim.APP_GRID),))
    low_high = pool.ranges(bucket, np.zeros(len(bucket), "int64"), [list(range(W))]).astype("float32")
    low_high = low_high.reshape(shape + (2,))

    # 4. write
    out = OUT / count
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / "trees.txt"))
    np.savez_compressed(out / "tables.npz", station_id=P["ids"].astype("U"), habit=H.astype("float32"),
                        tier=tier.astype("int8"), chance=chance_u16, low_high=low_high)
    meta = {
        "built": date.today().isoformat(), "version": "v6", "count": count,
        "data": [str(P["days"][0].date()), str(P["days"][-1].date())],
        "trees": n_trees, "split_trees": rounds, "features": v4_gbt.FEATURES + extra,
        "neighbours": {"k": v6.NEIGHBOURS, "max_meters": v6.MAX_METERS, "minutes": 15},
        "trip_lengths": [int(h) for h in HORIZONS], "band_edges": v5_sim.BAND_EDGES,
        "grid": {"start": 0.0, "stop": float(v5_sim.APP_GRID[-1]), "step": 0.05},
        "open_at": v5_sim.OPEN_AT, "range": [0.1, 0.9],
        "pool_errors": int(len(err)), "holidays_left_out": [str(d.date()) for d in HOLIDAYS],
        "cells_by_merge_level": {"full": merged[0], "busyness_dropped": merged[1], "band_dropped": merged[2]},
        "stations": int(len(P["ids"])),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    # 5. parity rows, with the new inputs (NaN written as null)
    rng = np.random.default_rng(3)
    pick = rng.choice(len(R["y"]), CHECK_ROWS, replace=False)
    change = model.predict(run.matrix(R, H, X, extra, pick))
    pred = np.clip(R["n"][pick] + change, 0, R["cap"][pick])
    hab = v4_gbt.habit(R, H, pick)
    hi = np.searchsorted(HORIZONS, R["h"][pick])
    bnd = v5_sim.band(R["n"][pick])
    checks = []
    for j, k in enumerate(pick):
        p, lo, up = app_chance(chance_u16, low_high, R["sit"][k], hi[j], bnd[j], tier[R["station"][k]], pred[j])
        row = {"station_id": str(P["ids"][R["station"][k]]), "n": float(R["n"][k]), "capacity": float(R["cap"][k]),
               "trend15": float(R["t15"][k]), "trend5": float(R["t5"][k]), "missing": float(R["miss"][k]),
               "h": int(R["h"][k]), "hour_dec": float(R["hour_dec"][k]), "day_type": int(R["day_type"][k]),
               "situation": int(R["sit"][k]), "habit": float(hab[j]),
               "pred": float(pred[j]), "chance": p, "err_low": lo, "err_high": up}
        for f in extra:
            v = float(X[f][k])
            row[f] = None if np.isnan(v) else v
        checks.append(row)
    (out / "check.json").write_text(json.dumps(checks))
    print(f"wrote {out} ({time.time() - t:.0f}s)", flush=True)
    return meta


if __name__ == "__main__":
    for c in ("docks", "bikes"):
        build(c)
