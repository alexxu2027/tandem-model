"""Run D14's experiments on the 10% sample and write tables and charts to Visualizing_Models/.

    .venv/bin/python model/run_v2_experiments.py            # 10% sample (experiments)
    .venv/bin/python model/run_v2_experiments.py --final    # 25% sample, base setup only
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.v2_evaluate import breakdown, score  # noqa: E402
from model.v2_experiments import BASE, prepare, run_config  # noqa: E402
from model.v2_rows import EXPERIMENT_SAMPLE, FINAL_SAMPLE  # noqa: E402
from model.v2_situation import SITUATIONS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO.parent / "tandem-data"
OUT = REPO / "Visualizing_Models"
THANKSGIVING_WEEK = 6
MODELS = {"v2": "Model v2", "v1": "Model v1 (as the app uses it)", "no_change": "No change (docks now)",
          "train_average": "Training average"}
CONFIGS = [
    BASE,
    {**BASE, "name": "14 situation formulas (not 420)", "formulas": "situation"},
    {**BASE, "name": "Habit blend 1 day", "blend": 1},
    {**BASE, "name": "Habit blend 7 days", "blend": 7},
    {**BASE, "name": "Trained on 5-45 min only", "max_h_train": 45},
    {**BASE, "name": "Without the 5-minute trend", "trend5": False},
]
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLORS = {"v2": "#2a78d6", "v1": "#eb6834", "no_change": "#1baf7a", "train_average": "#888780"}


def week_label(w: int) -> str:
    return "Thanksgiving week" if w == THANKSGIVING_WEEK else "Normal weeks"


def summarize(preds: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    out = []
    actual = preds["n_future"].to_numpy()
    for period, idx in preds.groupby(preds["test_week"].map(week_label)).indices.items():
        for m in models:
            out.append({"period": period, "model": MODELS.get(m, m), **score(actual[idx], preds[m].to_numpy()[idx])})
    return pd.DataFrame(out)


def style(ax):
    ax.set_facecolor(SURF)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)


def chart_by_trip_length(t: pd.DataFrame, path: Path, sample: str):
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200); fig.patch.set_facecolor(SURF); style(ax)
    ends = []
    for m in ["v2", "v1", "no_change"]:
        d = t[t["model"] == MODELS[m]]
        ax.plot(d["h"], d["mae"], color=COLORS[m], lw=2, marker="o", ms=4)
        ends.append([d["mae"].iloc[-1], m])
    ends.sort()
    shown = t[t["model"].isin([MODELS[m] for m in ["v2", "v1", "no_change"]])]["mae"]
    gap = (shown.max() - shown.min()) * 0.05                    # keep end labels from overlapping
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, m in ends:
        ax.text(61.5, y, MODELS[m], color=INK, fontsize=8.5, va="center")
    ax.set_xlim(3, 80); ax.set_xticks(range(5, 61, 5))
    ax.set_xlabel("Minutes until arrival", color=MUTED, fontsize=9); ax.set_ylabel("Average error (docks)", color=MUTED, fontsize=9)
    ax.set_title(f"Average error by trip length, normal test weeks ({sample} sample)", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(path, facecolor=SURF); plt.close(fig)


def chart_experiments(e: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200); fig.patch.set_facecolor(SURF); style(ax)
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.yaxis.grid(False)
    y = np.arange(len(e))[::-1]
    ax.barh(y, e["mae_normal"], color=["#2a78d6" if i == 0 else "#85B7EB" for i in range(len(e))], height=0.6)
    ax.set_yticks(y, e["config"], fontsize=8.5, color=INK)
    lo = e["mae_normal"].min()
    ax.set_xlim(lo * 0.97, e["mae_normal"].max() * 1.01)
    for yi, v in zip(y, e["mae_normal"]):
        ax.text(v, yi, f" {v:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Average error on normal test weeks (docks) — shorter is better; axis zoomed in", color=MUTED, fontsize=9)
    ax.set_title("Experiments: one change at a time from v2 as decided (10% sample)", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(path, facecolor=SURF); plt.close(fig)


def chart_heatmap(preds: pd.DataFrame, path: Path, sample: str):
    p = preds[preds["test_week"] != THANKSGIVING_WEEK]
    err = p.assign(e2=(p["v2"] - p["n_future"]).abs(), e1=(p["v1"] - p["n_future"]).abs())
    g = err.groupby(["situation", "area"])[["e1", "e2"]].mean()
    gain = (g["e1"] - g["e2"]).unstack("area").reindex(index=range(len(SITUATIONS)))
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=200); fig.patch.set_facecolor(SURF)
    lim = np.nanmax(np.abs(gain.to_numpy()))
    im = ax.imshow(gain.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(SITUATIONS)), SITUATIONS, fontsize=7.5, color=INK)
    ax.set_xticks(range(gain.shape[1]), gain.columns, fontsize=7, color=MUTED)
    ax.set_xlabel("Area (see the D7 map)", color=MUTED, fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Docks closer than v1 (blue = v2 better)", color=MUTED, fontsize=8); cb.ax.tick_params(labelsize=7, colors=MUTED)
    ax.set_title(f"Where v2 beats v1: average error improvement by situation and area ({sample} sample, normal weeks)",
                 loc="left", fontsize=10.5, color=INK)
    fig.tight_layout(); fig.savefig(path, facecolor=SURF); plt.close(fig)


def main(final: bool = False):
    OUT.mkdir(exist_ok=True)
    sample = FINAL_SAMPLE if final else EXPERIMENT_SAMPLE
    tag = "25pct" if final else "10pct"
    t = time.time()
    ctx = prepare(DATA, sample, cache_dir=REPO / "model" / "cache")
    print(f"prepared {len(ctx['rows']):,} rows in {time.time()-t:.0f}s", flush=True)

    t = time.time()
    preds = run_config(ctx, BASE)
    print(f"base setup in {time.time()-t:.0f}s", flush=True)
    models = list(MODELS)
    overall = summarize(preds, models)
    overall.round(4).to_csv(OUT / f"results_overall_{tag}.csv", index=False)
    per_week = breakdown(preds, {MODELS[m]: preds[m].to_numpy() for m in models}, by="test_week")
    per_week.round(4).to_csv(OUT / f"results_by_test_week_{tag}.csv", index=False)
    normal = preds[preds["test_week"] != THANKSGIVING_WEEK]
    by_h = breakdown(normal, {MODELS[m]: normal[m].to_numpy() for m in models}, by="h")
    by_h.round(4).to_csv(OUT / f"results_by_trip_length_{tag}.csv", index=False)
    rush = normal[(normal["day_of_week"] < 5) & (normal["hour_local"] >= 16) & (normal["hour_local"] < 19)]
    pd.DataFrame([{"model": MODELS[m], **score(rush["n_future"].to_numpy(), rush[m].to_numpy())} for m in models]) \
        .round(4).to_csv(OUT / f"results_weekday_4_7pm_{tag}.csv", index=False)
    by_sit = breakdown(normal, {MODELS[m]: normal[m].to_numpy() for m in ["v2", "v1"]}, by="situation")
    by_sit["situation"] = by_sit["situation"].map(lambda s: SITUATIONS[s])
    by_sit.round(4).to_csv(OUT / f"results_by_situation_{tag}.csv", index=False)
    chart_by_trip_length(by_h, OUT / f"error_by_trip_length_{tag}.png", "25%" if final else "10%")
    chart_heatmap(preds, OUT / f"improvement_by_situation_and_area_{tag}.png", "25%" if final else "10%")
    del preds

    if final:
        return
    rows = []
    for config in CONFIGS:
        t = time.time()
        p = preds_c = run_config(ctx, config)
        n = p[p["test_week"] != THANKSGIVING_WEEK]
        tg = p[p["test_week"] == THANKSGIVING_WEEK]
        s_n, s_t = score(n["n_future"].to_numpy(), n["v2"].to_numpy()), score(tg["n_future"].to_numpy(), tg["v2"].to_numpy())
        short = n[n["h"] <= 25]; upto45 = n[n["h"] <= 45]
        rows.append({"config": config["name"], "mae_normal": s_n["mae"], "rmse_normal": s_n["rmse"],
                     "within_2_normal": s_n["within_2"], "minutes_lost_normal": s_n["minutes_lost"],
                     "mae_thanksgiving": s_t["mae"],
                     "mae_trips_5_25": score(short["n_future"].to_numpy(), short["v2"].to_numpy())["mae"],
                     "mae_trips_5_45": score(upto45["n_future"].to_numpy(), upto45["v2"].to_numpy())["mae"]})
        print(f"{config['name']}: MAE {s_n['mae']:.4f} ({time.time()-t:.0f}s)", flush=True)
        del p, preds_c
    e = pd.DataFrame(rows)
    e.round(4).to_csv(OUT / "experiments_10pct.csv", index=False)
    chart_experiments(e, OUT / "experiments_10pct.png")


if __name__ == "__main__":
    main(final="--final" in sys.argv)
