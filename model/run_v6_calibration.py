"""Calibration check before v6 replaces v5 in the app: does v6's % come true as often as it says?

    .venv/Scripts/python -u model/run_v6_calibration.py            # full run (~30-40 min)
    .venv/Scripts/python -u model/run_v6_calibration.py --smoke    # small panel, to test the script

Same rows, day splits, seeds and fit as model/run_v6_inputs.py, so "v5" here is that test's "today"
variant and "v6" its shipped inputs (export_v6_app.EXTRA). Per count model (docks, bikes):

1. Each of the 10 day splits: fit v5 and v6 on the training days; unrounded predictions for the test rows.
2. The % for a test row is the app's method (v5_sim.Pool.chance): the share of past errors in the row's
   bucket that would leave at least one dock/bike. Its own week's errors are never used (leave one week
   out, as run_v5.py), so no row is scored with its own error.
3. Scored on normal days (holidays left out, as everywhere): calibration by 10-point band, Brier score,
   expected calibration error (ECE), splits won on Brier, and a bootstrap over days for the Brier change.

Pass = v6's Brier no worse in at least 8 of 10 splits, the bootstrap 95% range of (v6 - v5) Brier at or
below 0 at the top end, or within +0.0005 (practically equal), and ECE no worse by more than 0.005.
Writes model/output/v6_calibration_report.md and v6_calibration_summary.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import run_v6_inputs as run, v3, v4_gbt, v5_sim  # noqa: E402
from model.export_v6_app import EXTRA  # noqa: E402
from model.run_v3 import HOLIDAYS  # noqa: E402
from model.run_v5 import row_levels  # noqa: E402
from model.v2_situation import N_AREAS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "model" / "output"
MODELS = ["v5", "v6"]
BANDS = np.linspace(0, 1, 11)
N_BOOT = 5000
BRIER_TOLERANCE = 0.0005
ECE_TOLERANCE = 0.005


def split_rows(D: dict, count: str) -> list[dict]:
    """Per day split: test rows (holidays out) with v5 and v6 predictions, errors and bucket levels."""
    P, R, X = D["P"], D["R"], D["X"]
    holiday = np.isin(P["days"], HOLIDAYS)
    out = []
    for i, s in enumerate(D["splits"]):
        if s["kind"] != "days":
            continue
        t = time.time()
        H = v3.habits(D["store"], s["train"], P["day_type"], D["area"], N_AREAS)
        test = np.flatnonzero(s["test"][R["day"]])
        test = test[~holiday[R["day"][test]]]
        tier = v5_sim.tiers(v5_sim.activity(P, s["train"]))
        row = {"idx": test, "week": P["week"][R["day"][test]].astype("int64"),
               "day": R["day"][test].astype("int64"), "levels": row_levels(R, test, tier).astype("int16"),
               "opened": (R["y"][test] >= v5_sim.OPEN_AT).astype("float64")}
        for m, extra in (("v5", []), ("v6", EXTRA[count])):
            model = run.fit(R, H, X, extra, s["train"], seed=i, not_valid=D["holiday_week"],
                            max_rounds=v4_gbt.MAX_ROUNDS)
            change = model.predict(run.matrix(R, H, X, extra, test), num_iteration=model.best_iteration)
            pred = np.clip(R["n"][test] + change, 0, R["cap"][test]).astype("float64")
            row[m] = pred
            row[f"err_{m}"] = (R["y"][test] - pred).astype("float32")
        out.append(row)
        print(f"  {count} {s['name']}: {len(test):,} rows ({time.time() - t:.0f}s)", flush=True)
    return out


def chances(rows: list[dict], n_weeks: int) -> None:
    """Adds row["p_v5"], row["p_v6"]: the app's % from every other week's errors (leave own week out)."""
    lv = np.concatenate([r["levels"] for r in rows])
    wk = np.concatenate([r["week"] for r in rows])
    for m in MODELS:
        err = np.concatenate([r[f"err_{m}"] for r in rows])
        pool = v5_sim.Pool(err, lv, wk, used=lv.ravel(), n_weeks=n_weeks)
        for r in rows:
            b = v5_sim.choose(lv, r["levels"])
            allowed = np.ones((len(b), n_weeks), dtype=bool)
            allowed[np.arange(len(b)), r["week"]] = False
            p, _ = pool.chance(b, r[m], allowed)
            r[f"p_{m}"] = np.nan_to_num(p, nan=0.5)


def calibration(p: np.ndarray, y: np.ndarray) -> tuple[list[dict], float]:
    k = np.clip(np.digitize(p, BANDS[1:-1]), 0, 9)
    table, ece = [], 0.0
    for b in range(10):
        m = k == b
        n = int(m.sum())
        said = float(p[m].mean()) if n else float("nan")
        came = float(y[m].mean()) if n else float("nan")
        table.append({"band": f"{b * 10}-{b * 10 + 10}%", "rows": n, "said": said, "came_true": came})
        if n:
            ece += n / len(p) * abs(said - came)
    return table, ece


def score(rows: list[dict], n_days: int) -> dict:
    y = np.concatenate([r["opened"] for r in rows])
    res = {}
    for m in MODELS:
        p = np.concatenate([r[f"p_{m}"] for r in rows])
        table, ece = calibration(p, y)
        res[m] = {"brier": float(np.mean((p - y) ** 2)), "ece": ece, "calibration": table,
                  "said_90_plus_wasnt_there": float(((p >= 0.9) & (y == 0)).sum() / max(1, (p >= 0.9).sum()))}
    split_brier = [{m: float(np.mean((r[f"p_{m}"] - r["opened"]) ** 2)) for m in MODELS} for r in rows]
    won = sum(b["v6"] <= b["v5"] for b in split_brier)
    # bootstrap over days: each day's rows move together (rows within a day are not independent)
    day = np.concatenate([r["day"] for r in rows])
    rows_d = np.bincount(day, minlength=n_days).astype("float64")
    sq = {m: np.bincount(day, (np.concatenate([r[f"p_{m}"] for r in rows]) - y) ** 2, minlength=n_days)
          for m in MODELS}
    have = np.flatnonzero(rows_d > 0)
    rng = np.random.default_rng(0)
    diffs = np.empty(N_BOOT)
    for k in range(N_BOOT):
        d = rng.choice(have, len(have), replace=True)
        diffs[k] = sq["v6"][d].sum() / rows_d[d].sum() - sq["v5"][d].sum() / rows_d[d].sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    change = res["v6"]["brier"] - res["v5"]["brier"]
    passes = (won >= 8 and hi <= BRIER_TOLERANCE
              and res["v6"]["ece"] <= res["v5"]["ece"] + ECE_TOLERANCE)
    return {"models": res, "brier_change": change, "brier_change_95": [float(lo), float(hi)],
            "splits_won": int(won), "splits": len(rows), "split_brier": split_brier, "rows": int(len(y)),
            "passes": bool(passes)}


def report(summary: dict) -> str:
    lines = ["# Model v6 calibration check (v6 vs v5)", "",
             "Made by `model/run_v6_calibration.py`. Same day splits, seeds and fit as the v6 input test. "
             "Each % uses only other weeks' errors. Holidays left out. Lower Brier and ECE are better.", ""]
    for count, s in summary.items():
        a, b = s["models"]["v5"], s["models"]["v6"]
        lines += [f"## {count.capitalize()} model", "",
                  f"Rows scored: {s['rows']:,}. Brier v5 {a['brier']:.5f}, v6 {b['brier']:.5f} "
                  f"(change {s['brier_change']:+.5f}, 95% range {s['brier_change_95'][0]:+.5f} to "
                  f"{s['brier_change_95'][1]:+.5f}); v6 no worse in {s['splits_won']} of {s['splits']} splits. "
                  f"ECE v5 {a['ece']:.4f}, v6 {b['ece']:.4f}. "
                  f"Said 90%+ but wasn't there: v5 {a['said_90_plus_wasnt_there']:.2%}, "
                  f"v6 {b['said_90_plus_wasnt_there']:.2%}. **Passes: {'yes' if s['passes'] else 'no'}**", "",
                  "| Band | Rows | v5 said | v5 came true | v6 said | v6 came true |", "|---|---|---|---|---|---|"]
        for x, z in zip(a["calibration"], b["calibration"]):
            lines.append(f"| {x['band']} | {x['rows']:,} | {x['said']:.3f} | {x['came_true']:.3f} | "
                         f"{z['said']:.3f} | {z['came_true']:.3f} |")
        lines.append("")
    return "\n".join(lines)


def main(smoke: bool) -> None:
    summary = {}
    for count in ("docks", "bikes"):
        t = time.time()
        D = run.prepare(count, smoke=smoke)
        rows = split_rows(D, count)
        chances(rows, int(D["P"]["week"].max()) + 1)
        summary[count] = score(rows, D["n_days"])
        print(f"{count}: passes={summary[count]['passes']} ({time.time() - t:.0f}s)", flush=True)
        del D, rows
    tag = "_smoke" if smoke else ""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"v6_calibration_summary{tag}.json").write_text(json.dumps(summary, indent=1))
    text = report(summary)
    (OUT / f"v6_calibration_report{tag}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main(smoke="--smoke" in sys.argv)
