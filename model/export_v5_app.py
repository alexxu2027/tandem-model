"""Export v5 for Tandem-App: the shipped trees, each station's habit and busyness, and the % lookup table.

    .venv/bin/python model/export_v5_app.py                 # writes model/output/app_v5/
    .venv/bin/python model/export_v5_app.py --to ../Tandem-App/app/model_v5

Choices (user, 2026-12-03):
  the app runs LightGBM itself (model file + lightgbm in the image)
  trees fitted on every day with a fixed number of trees: the median the 10 day splits stopped at
  table = % open per bucket at predicted counts 0 to 20 in steps of 0.05, plus the 10th / 90th error
          for the 80% range; built from every day split's out-of-sample errors (holidays out: run_v3.HOLIDAYS)
  the dock chooser is expected trip time (model/v5_docks.py), used for the end dock and for reroutes

Files:
  trees.txt      LightGBM model (inputs: v4_gbt.FEATURES; predicts the change from docks now)
  tables.npz     station_id, habit (stations, day type, hour), tier (stations),
                 chance (situation, trip length, band, tier, grid) in 1/10,000, low_high (... , 2) errors
  meta.json      what was built and how; the constants the app must match
  check.json     sample rows with the exact answers, for the app's parity test
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import v3, v4_gbt, v5_sim  # noqa: E402
from model.run_v3 import HOLIDAYS, build_store  # noqa: E402
from model.run_v4_gbt import load, rows  # noqa: E402
from model.run_v5 import build_pools, predictions  # noqa: E402
from model.v2_rows import HORIZONS  # noqa: E402
from model.v2_situation import N_AREAS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "model" / "output" / "app_v5"
FITS = REPO / "model" / "cache" / "v4" / "fits.json"
CHECK_ROWS = 300
APP_FILES = ("trees.txt", "tables.npz", "meta.json", "check.json")


def shipped_rounds() -> int:
    f = json.loads(FITS.read_text())
    return int(np.median([v["rounds"] for k, v in f.items() if k.startswith("split")]))


def cell_levels() -> np.ndarray:
    """Every (situation, trip length, band, tier) cell, in C order, as merge levels."""
    s, h, b, t = np.meshgrid(np.arange(v5_sim.N_SIT), np.arange(v5_sim.N_H), np.arange(v5_sim.N_BAND),
                             np.arange(v5_sim.N_TIER), indexing="ij")
    return v5_sim.levels(s.ravel(), h.ravel(), b.ravel(), t.ravel())


def app_chance(table, low_high, sit, hi, bnd, tier, pred):
    """The app's arithmetic (mirrored in Tandem-App/app/model_v5.py): interpolate the grid."""
    row = table[sit, hi, bnd, tier] / 10000
    p = np.interp(min(pred, v5_sim.APP_GRID[-1]), v5_sim.APP_GRID, row)
    lo, hi_ = low_high[sit, hi, bnd, tier]
    return float(p), float(lo), float(hi_)


def build(P, area, store, R, splits, out: Path, rounds: int | None = None, count: str = "docks") -> dict:
    """Fit the shipped trees, build the table, write the app's files to `out`.

    Returns what the weekly retrain reuses: the trees' error pool, split predictions and tiers.
    """
    t = time.time()
    holiday = np.isin(P["days"], HOLIDAYS)
    every = np.ones(len(P["days"]), dtype=bool)

    # 1. the day splits' predictions (their errors fill the table; their tree counts set the final fit)
    preds = predictions(P, area, store, R, splits)
    if rounds is None:
        split_rounds = [int(p["rounds"]) for p, s in zip(preds, splits) if s["kind"] == "days" and "rounds" in p]
        rounds = int(np.median(split_rounds)) if split_rounds else shipped_rounds()

    # 2. the shipped trees and habits, from every day
    H = v3.habits(store, every, P["day_type"], area, N_AREAS)
    model = v4_gbt.fit_fixed(R, H, every, rounds)
    print(f"trees: {rounds} on all {len(P['days'])} days ({time.time() - t:.0f}s)", flush=True)

    # 3. busyness from every day; the table from the day splits' out-of-sample errors
    tier = v5_sim.tiers(v5_sim.activity(P, every))
    split_tiers = [v5_sim.tiers(v5_sim.activity(P, s["train"])) for s in splits]
    pools = build_pools(P, R, splits, preds, split_tiers, holiday)
    pt = pools["trees"]
    W = int(P["week"].max()) + 1
    pool = v5_sim.Pool(pt["err"], pt["levels"], pt["week"], used=pt["levels"].ravel(), n_weeks=W)
    cells = cell_levels()
    bucket = v5_sim.choose(pt["levels"], cells)
    merged = [int((bucket == cells[:, lv]).sum()) for lv in range(3)]
    chance = v5_sim.chance_table(pool, bucket)
    shape = (v5_sim.N_SIT, v5_sim.N_H, v5_sim.N_BAND, v5_sim.N_TIER)
    chance_u16 = np.round(chance * 10000).astype("uint16").reshape(shape + (len(v5_sim.APP_GRID),))
    low_high = pool.ranges(bucket, np.zeros(len(bucket), "int64"), [list(range(W))]).astype("float32")
    low_high = low_high.reshape(shape + (2,))
    print(f"table: {len(bucket)} cells, merged {merged} ({time.time() - t:.0f}s)", flush=True)

    # 4. write
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / "trees.txt"))
    np.savez_compressed(out / "tables.npz", station_id=P["ids"].astype("U"), habit=H.astype("float32"),
                        tier=tier.astype("int8"), chance=chance_u16, low_high=low_high)
    meta = {
        "built": date.today().isoformat(), "count": count,
        "data": [str(P["days"][0].date()), str(P["days"][-1].date())],
        "trees": rounds, "features": v4_gbt.FEATURES,
        "trip_lengths": [int(h) for h in HORIZONS], "band_edges": v5_sim.BAND_EDGES,
        "grid": {"start": 0.0, "stop": float(v5_sim.APP_GRID[-1]), "step": 0.05},
        "open_at": v5_sim.OPEN_AT, "range": [0.1, 0.9],
        "pool_errors": int(len(pt["err"])), "holidays_left_out": [str(d.date()) for d in HOLIDAYS],
        "cells_by_merge_level": {"full": merged[0], "busyness_dropped": merged[1], "band_dropped": merged[2]},
        "stations": int(len(P["ids"])),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    # 5. parity rows: the app must give the same prediction and % for these inputs
    rng = np.random.default_rng(3)
    pick = rng.choice(len(R["y"]), CHECK_ROWS, replace=False)
    pred = v4_gbt.predict(model, R, H, pick)
    hab = v4_gbt.habit(R, H, pick)
    hi = np.searchsorted(HORIZONS, R["h"][pick])
    bnd = v5_sim.band(R["n"][pick])
    checks = []
    for j, k in enumerate(pick):
        p, lo, up = app_chance(chance_u16, low_high, R["sit"][k], hi[j], bnd[j], tier[R["station"][k]], pred[j])
        checks.append({
            "station_id": str(P["ids"][R["station"][k]]), "n": float(R["n"][k]), "capacity": float(R["cap"][k]),
            "trend15": float(R["t15"][k]), "trend5": float(R["t5"][k]), "missing": float(R["miss"][k]),
            "h": int(R["h"][k]), "hour_dec": float(R["hour_dec"][k]), "day_type": int(R["day_type"][k]),
            "situation": int(R["sit"][k]), "habit": float(hab[j]),
            "pred": float(pred[j]), "chance": p, "err_low": lo, "err_high": up})
    (out / "check.json").write_text(json.dumps(checks))
    print(f"wrote {out} ({time.time() - t:.0f}s)", flush=True)
    return {"meta": meta, "pool": pool, "pools": pools, "preds": preds, "split_tiers": split_tiers}


def copy_to(out: Path, to: Path) -> None:
    to.mkdir(parents=True, exist_ok=True)
    for f in APP_FILES:
        shutil.copy2(out / f, to / f)
    print(f"copied to {to}")


def main(to: Path | None):
    t = time.time()
    P, area = load()
    store = build_store(P)
    R = rows(P)
    splits = v3.day_splits(P["week"], P["day_type"]) + v3.weekly_rounds(P["week"])
    print(f"loaded ({time.time() - t:.0f}s)", flush=True)
    build(P, area, store, R, splits, OUT, rounds=shipped_rounds())
    if to is not None:
        copy_to(OUT, to)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(Path(a[a.index("--to") + 1]).resolve() if "--to" in a else None)
