"""Score v2's % chance of a free dock on the four weekly test rounds (10% sample). P1-P3.

    .venv/bin/python model/run_v2_chance.py
Writes Visualizing_Models/chance_scores_10pct.csv, chance_calibration_10pct.csv and a chart.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.run_v2_experiments import DATA, GRID, INK, MUTED, OUT, SURF, THANKSGIVING_WEEK, style, week_label  # noqa: E402
from model.v2_chance import bell_curve_chance, brier, calibration, fit_bell_curve, fit_chance, predict_chance  # noqa: E402
from model.v2_experiments import prepare  # noqa: E402
from model.v2_model import fit, predict  # noqa: E402
from model.v2_rows import EXPERIMENT_SAMPLE, week_start, weekly_folds  # noqa: E402
from model.v2_situation import compute_habits, habit_for  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TIGHT = 3  # "tight" docks: 3 or fewer free when you look


def main():
    OUT.mkdir(exist_ok=True)
    ctx = prepare(DATA, EXPERIMENT_SAMPLE, cache_dir=REPO / "model" / "cache")
    rows = ctx["rows"]
    parts = []
    for fold in weekly_folds(rows):
        habits = compute_habits(ctx["panel"], ctx["area_of"], train_end=week_start(ctx["first_day"], fold["test_week"]))
        train, test = rows.loc[fold["train"]].copy(), rows.loc[fold["test"]].copy()
        train["habit"] = habit_for(train, habits, ctx["area_of"])
        test["habit"] = habit_for(test, habits, ctx["area_of"])
        params = fit(train)
        train["count"], test["count"] = predict(params, train), predict(params, test)
        chance = fit_chance(train)
        spread = fit_bell_curve(train)
        base_rate = float((train["n_future"] >= 1).mean())
        test["test_week"] = fold["test_week"]
        out = test[["test_week", "situation", "h", "n", "n_future", "count"]].copy()
        out["logistic"] = predict_chance(chance, test)
        out["bell_curve"] = bell_curve_chance(spread, test)
        out["free_now"] = (test["n"] >= 1).astype(float)
        out["base_rate"] = base_rate
        parts.append(out)
        print(f"test week {fold['test_week']} done", flush=True)
    p = pd.concat(parts, ignore_index=True)
    p["free"] = (p["n_future"] >= 1).astype(float)

    methods = {"logistic": "Logistic regression (v2)", "bell_curve": "Bell-curve check",
               "free_now": "Free now = 100%, full now = 0%", "base_rate": "Same % for every dock"}
    rows_out = []
    for period, idx in p.groupby(p["test_week"].map(week_label)).indices.items():
        sub = p.iloc[idx]
        for which, part in (("all docks", sub), ("tight docks (3 or fewer free now)", sub[sub["n"] <= TIGHT])):
            for m, label in methods.items():
                rows_out.append({"period": period, "docks": which, "method": label, "rows": len(part),
                                 "share_free": part["free"].mean(), "brier": brier(part[m], part["free"])})
    scores = pd.DataFrame(rows_out)
    scores.round(4).to_csv(OUT / "chance_scores_10pct.csv", index=False)
    print(scores[scores["period"] == "Normal weeks"].round(4).to_string(index=False), flush=True)

    normal = p[p["test_week"] != THANKSGIVING_WEEK]
    cal = []
    for which, part in (("all docks", normal), ("tight docks", normal[normal["n"] <= TIGHT])):
        for m in ("logistic", "bell_curve"):
            c = calibration(part[m].to_numpy(), part["free"].to_numpy())
            c["docks"], c["method"] = which, methods[m]
            cal.append(c)
    cal = pd.concat(cal, ignore_index=True)
    cal.round(4).to_csv(OUT / "chance_calibration_10pct.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), dpi=200, sharey=True); fig.patch.set_facecolor(SURF)
    colors = {methods["logistic"]: "#2a78d6", methods["bell_curve"]: "#eb6834"}
    for ax, which in zip(axes, ("all docks", "tight docks")):
        style(ax); ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (3, 3)))
        for label, color in colors.items():
            d = cal[(cal["docks"] == which) & (cal["method"] == label) & (cal["rows"] >= 200)]
            ax.plot(d["mean_chance"], d["share_free"], color=color, lw=2, marker="o", ms=4, label=label)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(which.capitalize() + (" (3 or fewer free now)" if which == "tight docks" else ""),
                     loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Predicted chance of a free dock", color=MUTED, fontsize=9)
    axes[0].set_ylabel("How often a dock was really free", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Is the % honest? Dots on the dashed line = 'says 80%, right 80% of the time' (normal test weeks, 10%)",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "chance_calibration_10pct.png", facecolor=SURF); plt.close(fig)


if __name__ == "__main__":
    main()
