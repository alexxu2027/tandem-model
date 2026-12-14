"""Challenger A test: does weather at the arrival hour improve the v6 champion? (model/v7_weather.py)

    .venv/Scripts/python model/run_v7_weather.py --smoke    # ~200 docks, 3 splits, a few minutes
    .venv/Scripts/python model/run_v7_weather.py            # the full test (resumes where it stopped)
    .venv/Scripts/python model/run_v7_weather.py --report   # the report from the saved scores

Rules: docs/model-challengers-protocol.md (written before this test). Same rows, splits, seeds,
tree settings and early-stopping days as model/run_v6_inputs.py, whose data preparation this reuses.
Two variants per model:
  champion  v6 inputs (docks: neighbours; bikes: neighbours + e-bikes), as shipped in the app
  weather   champion + rain_mm, temp_f, wind_mph at the arrival hour
plus docks_now (the count right now) as the plain baseline.
Calibration is a separate step (as run_v6_calibration.py), run only if this passes.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import run_v6_inputs as rv6, v3, v4_gbt, v7_weather as wx  # noqa: E402
from model import v6_inputs as v6  # noqa: E402
from model.v2_data import load_stations  # noqa: E402
from model.v2_situation import N_AREAS, fit_areas  # noqa: E402

REPO = rv6.REPO
OUTPUT = rv6.OUTPUT
CHAMPION = {"docks": ["nbr_fill", "nbr_t15"], "bikes": ["nbr_fill", "nbr_t15", "ebikes"]}  # export_v6_app.EXTRA
VARIANTS = {c: {"champion": CHAMPION[c], "weather": CHAMPION[c] + wx.FEATURES} for c in CHAMPION}
BASE = "champion"


def cache_dir(smoke: bool) -> Path:
    return REPO / "model" / "cache" / ("v7_weather_smoke" if smoke else "v7_weather")


def prepare(count: str, smoke: bool) -> dict:
    D = rv6.prepare(count, smoke)          # rows, neighbours, e-bikes: from the v6 caches
    stations = load_stations(rv6.DATA)
    centres = fit_areas(stations[stations["capacity"] > 0], k=N_AREAS)   # the same areas as D["area"]
    weather = wx.load(centres, REPO / "model" / "cache" / "weather.parquet")
    W = wx.row_weather(weather, D["P"], D["R"], v6.row_slots(D["P"], D["R"]), D["area"])
    D["X"].update(W)
    print("  weather: " + ", ".join(f"{k} missing {np.isnan(v).mean():.2%}, mean {np.nanmean(v):.2f}"
                                    for k, v in W.items()), flush=True)
    return D


def run_split(D: dict, i: int, max_rounds: int):
    R, X, s = D["R"], D["X"], D["splits"][i]
    H = v3.habits(D["store"], s["train"], D["P"]["day_type"], D["area"], N_AREAS)
    test = np.flatnonzero(s["test"][R["day"]])
    y, n = R["y"][test].astype("float64"), R["n"][test].astype("float64")
    names = list(VARIANTS[D["count"]]) + ["docks_now"]
    acc = np.zeros((len(names), D["n_days"], len(rv6.GROUP_NAMES), len(rv6.METRIC_NAMES)))
    day = R["day"][test].astype("int64")
    groups = [np.ones(len(test), bool), D["rush_tight"][test]]
    info = {}
    for vi, name in enumerate(names):
        t = time.time()
        if name == "docks_now":
            pred = n
        else:
            extra = VARIANTS[D["count"]][name]
            model = rv6.fit(R, H, X, extra, s["train"], seed=i, not_valid=D["holiday_week"], max_rounds=max_rounds)
            pred = np.clip(n + model.predict(rv6.matrix(R, H, X, extra, test), num_iteration=model.best_iteration),
                           0, R["cap"][test]).astype("float64")
            info[name] = {"rounds": int(model.best_iteration or max_rounds), "seconds": round(time.time() - t),
                          "importance_gain": dict(zip(v4_gbt.FEATURES + extra,
                                                      model.feature_importance("gain").round(1).tolist()))}
        S = rv6.sums(y, pred, n)
        for gi, g in enumerate(groups):
            for k in range(len(rv6.METRIC_NAMES)):
                acc[vi, :, gi, k] = np.bincount(day[g], S[k][g], minlength=D["n_days"])
    return names, acc, info


# ---------------------------------------------------------------- report
def summarize(count: str, results: dict) -> dict:
    """As run_v6_inputs.summarize, with the champion as the baseline."""
    names, day_units, weekly = None, [], []
    for key, r in sorted(results.items()):
        names = r["names"]
        (day_units if r["kind"] == "days" else weekly).append(r["acc"])
    if not day_units:
        return {}
    out = {"count": count, "day_splits_done": len(day_units), "weekly_rounds_done": len(weekly), "variants": {}}
    base = names.index(BASE)
    A = np.stack(day_units)
    ri, ai = rv6.METRIC_NAMES.index("rows"), rv6.METRIC_NAMES.index("abs")

    def err(X, vi, gi=0):
        return float(X[:, vi, :, gi, ai].sum() / X[:, vi, :, gi, ri].sum())

    for vi, name in enumerate(names):
        v = {}
        for gi, g in enumerate(rv6.GROUP_NAMES):
            tot = A[:, vi, :, gi].sum((0, 1))
            v[g] = {m: float(tot[k] / tot[ri]) for k, m in enumerate(rv6.METRIC_NAMES) if m != "rows"}
            v[g]["rows"] = int(tot[ri])
        if vi != base:
            per_split = A[:, vi, :, 0, ai].sum(1) / A[:, vi, :, 0, ri].sum(1)
            base_split = A[:, base, :, 0, ai].sum(1) / A[:, base, :, 0, ri].sum(1)
            diff = (A[:, vi, :, 0, ai] - A[:, base, :, 0, ai]).sum(0)
            rows = A[:, base, :, 0, ri].sum(0)
            keep = rows > 0
            lo, hi = rv6.bootstrap(diff[keep], rows[keep])
            rush = err(A, vi, 1) - err(A, base, 1)
            wins = int((per_split < base_split).sum())
            c = {"error_change": err(A, vi) - err(A, base), "range_95": [lo, hi], "splits_won": wins,
                 "of": len(day_units), "rush_tight_error_change": rush}
            weekly_ok = True
            if weekly:
                W = np.stack(weekly)
                c["weekly_error_change"] = err(W, vi) - err(W, base)
                weekly_ok = c["weekly_error_change"] <= 0
            c["passes_splits"] = bool(len(day_units) == 10 and wins >= 8 and hi < 0 and rush <= 0
                                      and len(weekly) == 4 and weekly_ok)
            v["vs_champion"] = c
        out["variants"][name] = v
    return out


def report_md(summaries: list[dict], fits: dict) -> str:
    lines = ["# Challenger A: weather at the arrival hour", "",
             "Made by `model/run_v7_weather.py` under the rules in `docs/model-challengers-protocol.md`. "
             "Same rows, splits, seeds and tree settings as the v6 test; scores on the prediction as shipped "
             "(rounded toward now). Lower error is better. The baseline is the v6 champion.", "",
             "**Best case, not a forecast test.** Training and scoring use the weather that was observed in "
             "the arrival hour. The app would use a forecast, which is less exact, so a real gain would be "
             "smaller than shown here.", ""]
    for s in summaries:
        if not s:
            continue
        what = "free docks at the drop-off" if s["count"] == "docks" else "bikes at the pick-up"
        lines += [f"## {s['count'].title()} model ({what})", "",
                  f"Day splits done: {s['day_splits_done']} of 10; weekly rounds done: {s['weekly_rounds_done']} of 4.", "",
                  "| Inputs | Error (all) | Change vs champion | 95% range | Splits won | Rush-hour tight error | "
                  "Change | Within 2 | Said yes, wasn't there | Weekly change | Passes the splits |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, v in s["variants"].items():
            c = v.get("vs_champion")
            row = [name, f"{v['all']['abs']:.4f}"]
            row += ([f"{c['error_change']:+.4f}", f"{c['range_95'][0]:+.4f} to {c['range_95'][1]:+.4f}",
                     f"{c['splits_won']} of {c['of']}"] if c else ["", "", ""])
            row += [f"{v['rush_tight']['abs']:.3f}", f"{c['rush_tight_error_change']:+.3f}" if c else "",
                    f"{v['all']['within_2']:.1%}", f"{v['all']['false_yes']:.2%}",
                    f"{c['weekly_error_change']:+.4f}" if c and "weekly_error_change" in c else "",
                    ("yes" if c["passes_splits"] else "no") if c and name != "docks_now" else ""]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        shares: dict = {}
        for key, f in fits.items():
            if key.startswith(s["count"] + "/") and "weather" in f:
                g = f["weather"]["importance_gain"]
                tot = sum(g.values()) or 1.0
                for feat, val in g.items():
                    shares.setdefault(feat, []).append(val / tot)
        if shares:
            top = sorted(((k, float(np.mean(v))) for k, v in shares.items()), key=lambda kv: -kv[1])
            lines += ["Share of the weather trees' gain: " + ", ".join(f"{k} {v:.1%}" for k, v in top), ""]
    lines += ["`docks_now` is the count right now (what the Citi Bike app shows).",
              "Passes the splits = beats the champion in 8+ of 10 day splits, 95% range below 0, rush-hour "
              "tight not worse, weekly rounds not worse. Still to come if it passes: calibration, then the "
              "once-only final exam on Dec 2-12.", ""]
    return "\n".join(lines)


def write_report(smoke: bool) -> str:
    cache = cache_dir(smoke)
    fits = json.loads((cache / "fits.json").read_text()) if (cache / "fits.json").exists() else {}
    summaries = []
    for count in ("docks", "bikes"):
        results = {}
        for f in sorted(cache.glob(f"scores_{count}_*.npz")):
            z = np.load(f, allow_pickle=False)
            results[f.stem] = {"names": [str(x) for x in z["names"]], "acc": z["acc"], "kind": str(z["kind"])}
        summaries.append(summarize(count, results))
    md = report_md(summaries, fits)
    out = cache if smoke else OUTPUT
    (out / "v7_weather_report.md").write_text(md, encoding="utf-8")
    (out / "v7_weather_summary.json").write_text(json.dumps({"summaries": summaries, "fits": fits}, indent=1))
    return md


def main(smoke: bool = False, report_only: bool = False):
    cache = cache_dir(smoke)
    cache.mkdir(parents=True, exist_ok=True)
    fits_path = cache / "fits.json"
    fits = json.loads(fits_path.read_text()) if fits_path.exists() else {}
    max_rounds = 40 if smoke else v4_gbt.MAX_ROUNDS
    if not report_only:
        D = None
        start = time.time()
        for count, i in rv6.plan(14, smoke):
            path = cache / f"scores_{count}_{i:02d}.npz"
            if path.exists():
                continue
            if D is None or D["count"] != count:
                D = None
                D = prepare(count, smoke)
            if i >= len(D["splits"]):
                continue
            t = time.time()
            names, acc, info = run_split(D, i, max_rounds)
            np.savez(path, names=np.array(names), acc=acc, kind=np.array(D["splits"][i]["kind"]))
            fits[f"{count}/{D['splits'][i]['name']}"] = info
            fits_path.write_text(json.dumps(fits, indent=1))
            print(f"  {count} {D['splits'][i]['name']}: {time.time() - t:.0f}s "
                  f"({', '.join(f'{k} {v['rounds']} trees' for k, v in info.items())}); "
                  f"{(time.time() - start) / 60:.0f} min so far", flush=True)
            write_report(smoke)
    print(write_report(smoke))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(smoke="--smoke" in args, report_only="--report" in args)
