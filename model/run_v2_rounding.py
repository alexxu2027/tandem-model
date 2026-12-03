"""Score v2 with three rounding rules on the four weekly test rounds (10% sample).

    .venv/bin/python model/run_v2_rounding.py
Writes Visualizing_Models/rounding_rules_10pct.csv, rounding_by_trip_length_10pct.csv and a chart.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.run_v2_experiments import DATA, OUT, SURF, INK, MUTED, THANKSGIVING_WEEK, style, week_label  # noqa: E402
from model.v2_evaluate import breakdown, round_down, round_nearest, round_toward_now, score  # noqa: E402
from model.v2_experiments import BASE, prepare, run_config  # noqa: E402
from model.v2_rows import EXPERIMENT_SAMPLE  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    OUT.mkdir(exist_ok=True)
    ctx = prepare(DATA, EXPERIMENT_SAMPLE, cache_dir=REPO / "model" / "cache")
    p = run_config(ctx, BASE)
    n = p["n"].to_numpy()
    variants = {
        "v2 (unrounded)": p["v2"].to_numpy(),
        "v2 rounded to nearest": round_nearest(p["v2"].to_numpy()),
        "v2 rounded down": round_down(p["v2"].to_numpy()),
        "v2 rounded toward now": round_toward_now(p["v2"].to_numpy(), n),
        "v1 (unrounded)": p["v1"].to_numpy(),
        "v1 rounded to nearest": round_nearest(p["v1"].to_numpy()),
        "No change (docks now)": n,
    }
    actual = p["n_future"].to_numpy()
    rows = []
    for period, idx in p.groupby(p["test_week"].map(week_label)).indices.items():
        for name, pred in variants.items():
            rows.append({"period": period, "model": name, **score(actual[idx], pred[idx])})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT / "rounding_rules_10pct.csv", index=False)
    print(table[table["period"] == "Normal weeks"].round(4).to_string(index=False), flush=True)

    normal = p[p["test_week"] != THANKSGIVING_WEEK]
    keep = p["test_week"] != THANKSGIVING_WEEK
    by_h = breakdown(normal, {k: v[keep.to_numpy()] for k, v in variants.items()}, by="h")
    by_h.round(4).to_csv(OUT / "rounding_by_trip_length_10pct.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200); fig.patch.set_facecolor(SURF); style(ax)
    shown = {"v2 rounded to nearest": "#2a78d6", "v2 rounded toward now": "#6250d6", "v2 rounded down": "#eda100",
             "No change (docks now)": "#1baf7a", "v1 rounded to nearest": "#eb6834"}
    ends = []
    for name, color in shown.items():
        d = by_h[by_h["model"] == name]
        ax.plot(d["h"], d["mae"], color=color, lw=2, marker="o", ms=4)
        ends.append([d["mae"].iloc[-1], name])
    ends.sort()
    span = by_h[by_h["model"].isin(shown)]["mae"]
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + (span.max() - span.min()) * 0.05)
    for y, name in ends:
        ax.text(61.5, y, name, color=INK, fontsize=8.5, va="center")
    ax.set_xlim(3, 82); ax.set_xticks(range(5, 61, 5))
    ax.set_xlabel("Minutes until arrival", color=MUTED, fontsize=9); ax.set_ylabel("Average error (docks)", color=MUTED, fontsize=9)
    ax.set_title("Rounding rules: average error by trip length, normal test weeks (10% sample)", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "rounding_by_trip_length_10pct.png", facecolor=SURF); plt.close(fig)


if __name__ == "__main__":
    main()
