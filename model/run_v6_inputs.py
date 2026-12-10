"""Model v6 test: do neighbours, broken equipment or e-bikes improve the v5 trees? (model/v6_inputs.py)

    .venv/Scripts/python model/run_v6_inputs.py --smoke    # ~200 docks, 2 splits, a few minutes: checks it runs
    .venv/Scripts/python model/run_v6_inputs.py            # the full test (resumes where it stopped)
    .venv/Scripts/python model/run_v6_inputs.py --report   # the report from the saved scores

For both models (free docks at the drop-off, bikes at the pick-up), every variant is fitted on the same
training days with the same settings and the same early-stopping days as the shipped v5 trees, and scored
on the same test rows: Max's 10 whole-day splits, then the weekly forward rounds.
Order: the first 3 day splits of both models first (a screening answer early), then the rest.

Scores use the prediction as shipped (rounded toward docks now, as v4/v5 "gbt_rounded"):
  error      average |predicted - actual| count (lower is better)
  within 2   share of predictions within 2 of the actual count
  said yes, wasn't there   share of rows predicted 3+ where the count was actually 0
Groups: all rows; rush-hour tight (Mon-Fri 4-7 PM, 3 or fewer now).
Bar (planned with Alex, 2026-12-09): a variant passes if it beats today's inputs in at least 8 of the 10
day splits, the day-bootstrap 95% range of the difference is below 0, and rush-hour tight isn't worse.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import v3, v4_gbt, v6_inputs as v6  # noqa: E402
from model.run_v3 import HOLIDAYS, PANEL  # noqa: E402
from model.v2_data import file_to_panel, load_stations  # noqa: E402
from model.v2_situation import N_AREAS, assign_areas, fit_areas  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TANDEM_DATA", REPO.parent / "tandem-data"))
OUTPUT = REPO / "model" / "output"
SMOKE_CENTRE, SMOKE_STATIONS = (40.7359, -73.9911), 200        # Union Square
GROUP_NAMES = ["all", "rush_tight"]
METRIC_NAMES = ["rows", "abs", "abs_unrounded", "within_2", "false_yes"]
FIRST_SPLITS = 3


def cache_dir(smoke: bool) -> Path:
    return REPO / "model" / "cache" / ("v6_smoke" if smoke else "v6")


# ---------------------------------------------------------------- data
def load_panel(smoke: bool) -> pd.DataFrame:
    """Max's v3-v5 panel (Oct 14 - Dec 1); built from tandem-data with his loader if it isn't cached."""
    if PANEL.exists():
        panel = pd.read_parquet(PANEL)
    else:
        files = v6.panel_files(DATA)
        print(f"building the panel from {len(files)} recordings in {DATA} (once)...", flush=True)
        parts = [file_to_panel(f) for f in files]
        panel = (pd.concat(parts, ignore_index=True).drop_duplicates(["station_id", "slot"], keep="last")
                 .sort_values(["station_id", "slot"]).reset_index(drop=True))
        panel["station_id"] = panel["station_id"].astype("category")
        PANEL.parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(PANEL, index=False)
    if smoke:
        panel = panel[panel["station_id"].astype(str).isin(smoke_ids())]
        panel = panel.assign(station_id=panel["station_id"].astype(str))
    return panel


def smoke_ids() -> set[str]:
    st = load_stations(DATA)
    st = st[st["capacity"] > 0]
    d = (st["lat"] - SMOKE_CENTRE[0]) ** 2 + ((st["lon"] - SMOKE_CENTRE[1]) * 0.76) ** 2
    return set(st.loc[d.nsmallest(SMOKE_STATIONS).index, "station_id"].astype(str))


def habit_store(P: dict) -> dict:
    """Only the habit sums of run_v3.build_store (v3.day_totals' chg / cnt), which is all the trees use."""
    D, (N, T) = len(P["days"]), P["docks"].shape
    out = {"chg": np.zeros((D, N, 24)), "cnt": np.zeros((D, N, 24)),
           "chg_cross": np.zeros((D, N)), "cnt_cross": np.zeros((D, N))}
    for d in range(D):
        A = np.flatnonzero(P["day"] == d)
        Hm = np.zeros((len(A), 24))
        Hm[np.arange(len(A)), P["hour"][A]] = 1.0
        nxt = np.clip(A + 1, 0, T - 1)
        both = (P["ret"][:, A] == 1) & (P["ret"][:, nxt] == 1) & (A + 1 < T)[None, :]
        chg = np.where(both, P["docks"][:, nxt].astype("float64") - P["docks"][:, A], 0.0)
        over = P["day"][nxt] != d
        out["chg"][d] = chg[:, ~over] @ Hm[~over]
        out["cnt"][d] = both[:, ~over].astype("float64") @ Hm[~over]
        out["chg_cross"][d] = chg[:, over].sum(axis=1)
        out["cnt_cross"][d] = both[:, over].sum(axis=1)
    return out


def prepare(count: str, smoke: bool) -> dict:
    """Everything one model's runs need: panel arrays, areas, habit sums, rows and the new inputs."""
    t = time.time()
    cache = cache_dir(smoke)
    cache.mkdir(parents=True, exist_ok=True)
    stations = load_stations(DATA)
    P = v3.dense_panel(load_panel(smoke), stations, count=count)
    st = stations[stations["capacity"] > 0].copy()
    st["area"] = assign_areas(st["lat"], st["lon"], fit_areas(st, k=N_AREAS))
    area_of = dict(zip(st["station_id"].astype(str), st["area"].astype(int)))
    area = np.array([area_of.get(s, -1) for s in P["ids"]])
    store = habit_store(P)

    rows_path = cache / f"rows_{count}.npz"
    if rows_path.exists():
        z = np.load(rows_path)
        R = {k: z[k] for k in z.files}
    else:
        R = v4_gbt.build_rows(P)
        np.savez(rows_path, **R)

    ll = stations.set_index(stations["station_id"].astype(str)).loc[P["ids"], ["lat", "lon"]].to_numpy()
    nb = v6.neighbours(ll[:, 0], ll[:, 1])
    arrays = v6.neighbour_arrays(P["docks"], P["capacity"], nb)
    arrays.update(v6.dense_extra(v6.load_extra(v6.panel_files(DATA), cache / "extra.parquet"), P))
    X = v6.row_features(arrays, R, v6.row_slots(P, R))
    del arrays
    splits = v3.day_splits(P["week"], P["day_type"]) + v3.weekly_rounds(P["week"])
    holiday_week = np.isin(P["week"], P["week"][np.isin(P["days"], HOLIDAYS)])
    rush_tight = ((R["day_type"] <= 1) & (R["hour_dec"] >= 16) & (R["hour_dec"] < 19)
                  & (R["n"] <= v3.LOW_DOCKS))
    print(f"{count}: {len(P['ids'])} docks, {len(P['days'])} days, {len(R['y']):,} rows, "
          f"neighbours for {int((nb >= 0).any(1).sum())} docks ({time.time() - t:.0f}s)", flush=True)
    print("  missing share of rows: " + ", ".join(f"{k} {np.isnan(v).mean():.1%}" for k, v in X.items()),
          flush=True)
    return {"count": count, "P": P, "area": area, "store": store, "R": R, "X": X, "splits": splits,
            "holiday_week": holiday_week, "rush_tight": rush_tight, "n_days": len(P["days"])}


# ---------------------------------------------------------------- one split
def matrix(R: dict, H: np.ndarray, X: dict, extra: list[str], m) -> np.ndarray:
    base = v4_gbt.matrix(R, H, m)
    return np.column_stack([base] + [X[f][m] for f in extra]) if extra else base


def fit(R, H, X, extra, train_days, seed, not_valid, max_rounds):
    """v4_gbt.fit with extra columns: same settings, same early-stopping days for every variant."""
    import lightgbm as lgb

    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(train_days & ~not_valid)
    val_days = np.zeros_like(train_days)
    val_days[rng.choice(tr, size=max(1, round(v4_gbt.VALID_SHARE * len(tr))), replace=False)] = True
    fit_m = v4_gbt.train_rows(R, train_days & ~val_days)
    val_m = v4_gbt.train_rows(R, val_days)
    target = R["y"] - R["n"]
    names = v4_gbt.FEATURES + extra
    params = {**v4_gbt.PARAMS, "seed": seed, "num_threads": os.cpu_count() or 8}
    ds = lgb.Dataset(matrix(R, H, X, extra, fit_m), target[fit_m], feature_name=names,
                     categorical_feature=["day_type"], free_raw_data=True)
    dv = lgb.Dataset(matrix(R, H, X, extra, val_m), target[val_m], reference=ds)
    model = lgb.train(params, ds, num_boost_round=max_rounds, valid_sets=[dv],
                      callbacks=[lgb.early_stopping(v4_gbt.EARLY_STOP, verbose=False)])
    return model


def sums(y, pred, n):
    """Per-row values that add up to METRIC_NAMES, on the shipped (rounded toward now) prediction."""
    shown = v3.round_toward_now(pred, n)
    return np.stack([np.ones_like(y), np.abs(shown - y), np.abs(pred - y), (np.abs(shown - y) <= 2),
                     (shown >= v3.LOW_DOCKS) & (y < 0.5)]).astype("float64")


def run_split(D: dict, i: int, max_rounds: int):
    R, X, s = D["R"], D["X"], D["splits"][i]
    H = v3.habits(D["store"], s["train"], D["P"]["day_type"], D["area"], N_AREAS)
    test = np.flatnonzero(s["test"][R["day"]])
    y, n = R["y"][test].astype("float64"), R["n"][test].astype("float64")
    variants = list(v6.VARIANTS[D["count"]])
    names = variants + ["docks_now"]
    acc = np.zeros((len(names), D["n_days"], len(GROUP_NAMES), len(METRIC_NAMES)))
    day = R["day"][test].astype("int64")
    groups = [np.ones(len(test), bool), D["rush_tight"][test]]
    info = {}
    for vi, name in enumerate(names):
        t = time.time()
        if name == "docks_now":
            pred = n
        else:
            extra = v6.variant_features(D["count"], name)
            model = fit(R, H, X, extra, s["train"], seed=i, not_valid=D["holiday_week"], max_rounds=max_rounds)
            pred = np.clip(n + model.predict(matrix(R, H, X, extra, test), num_iteration=model.best_iteration),
                           0, R["cap"][test]).astype("float64")
            info[name] = {"rounds": int(model.best_iteration or max_rounds), "seconds": round(time.time() - t),
                          "importance_gain": dict(zip(v4_gbt.FEATURES + extra,
                                                      model.feature_importance("gain").round(1).tolist()))}
        S = sums(y, pred, n)
        for gi, g in enumerate(groups):
            for k in range(len(METRIC_NAMES)):
                acc[vi, :, gi, k] = np.bincount(day[g], S[k][g], minlength=D["n_days"])
    return names, acc, info


# ---------------------------------------------------------------- report
def bootstrap(diff: np.ndarray, rows: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% range of sum(diff) / sum(rows) when test days (units) are resampled."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    est = diff[pick].sum(1) / rows[pick].sum(1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def summarize(count: str, results: dict) -> dict:
    names = None
    day_units, weekly = [], []
    for key, r in sorted(results.items()):
        names = r["names"]
        (day_units if r["kind"] == "days" else weekly).append(r["acc"])
    if not day_units:
        return {}
    out = {"count": count, "day_splits_done": len(day_units), "weekly_rounds_done": len(weekly), "variants": {}}
    today = names.index("today")
    A = np.stack(day_units)                                  # (splits, variants, days, groups, metrics)
    ri, ai = METRIC_NAMES.index("rows"), METRIC_NAMES.index("abs")
    for vi, name in enumerate(names):
        v = {}
        for gi, g in enumerate(GROUP_NAMES):
            tot = A[:, vi, :, gi].sum((0, 1))
            v[g] = {m: float(tot[k] / tot[ri]) for k, m in enumerate(METRIC_NAMES) if m != "rows"}
            v[g]["rows"] = int(tot[ri])
        if vi != today:
            per_split = A[:, vi, :, 0, ai].sum(1) / A[:, vi, :, 0, ri].sum(1)
            base_split = A[:, today, :, 0, ai].sum(1) / A[:, today, :, 0, ri].sum(1)
            # The 10 splits reuse test days, so add up each day over its splits and resample days
            # (as run_v3.bootstrap_days); resampling (split, day) cells would count a day several times.
            diff = (A[:, vi, :, 0, ai] - A[:, today, :, 0, ai]).sum(0)
            rows = A[:, today, :, 0, ri].sum(0)
            keep = rows > 0
            lo, hi = bootstrap(diff[keep], rows[keep])
            rush = v["rush_tight"]["abs"] - float(A[:, today, :, 1, ai].sum() / A[:, today, :, 1, ri].sum())
            wins = int((per_split < base_split).sum())
            v["vs_today"] = {"error_change": v["all"]["abs"] - float(A[:, today, :, 0, ai].sum() / A[:, today, :, 0, ri].sum()),
                             "range_95": [lo, hi], "splits_won": wins, "of": len(day_units),
                             "rush_tight_error_change": rush,
                             "passes": bool(len(day_units) == 10 and wins >= 8 and hi < 0 and rush <= 0)}
            if weekly:
                W = np.stack(weekly)
                v["vs_today"]["weekly_error_change"] = float(
                    W[:, vi, :, 0, ai].sum() / W[:, vi, :, 0, ri].sum() - W[:, today, :, 0, ai].sum() / W[:, today, :, 0, ri].sum())
        out["variants"][name] = v
    return out


def report_md(summaries: list[dict], fits: dict) -> str:
    lines = ["# Model v6 test: new inputs for the v5 trees", "",
             "Made by `model/run_v6_inputs.py`. Same rows, splits and settings as the shipped v5 trees; "
             "scores on the prediction as shipped (rounded toward now). Lower error is better.", ""]
    for s in summaries:
        if not s:
            continue
        what = "free docks at the drop-off" if s["count"] == "docks" else "bikes at the pick-up"
        lines += [f"## {s['count'].title()} model ({what})", "",
                  f"Day splits done: {s['day_splits_done']} of 10; weekly rounds done: {s['weekly_rounds_done']}.", "",
                  "| Inputs | Error (all) | Change vs today | 95% range | Splits won | Rush-hour tight error | Change | "
                  "Within 2 | Said yes, wasn't there | Weekly change | Passes |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, v in s["variants"].items():
            c = v.get("vs_today")
            row = [name, f"{v['all']['abs']:.4f}"]
            if c:
                row += [f"{c['error_change']:+.4f}", f"{c['range_95'][0]:+.4f} to {c['range_95'][1]:+.4f}",
                        f"{c['splits_won']} of {c['of']}"]
            else:
                row += ["", "", ""]
            row += [f"{v['rush_tight']['abs']:.3f}", f"{c['rush_tight_error_change']:+.3f}" if c else "",
                    f"{v['all']['within_2']:.1%}", f"{v['all']['false_yes']:.2%}",
                    f"{c['weekly_error_change']:+.4f}" if c and "weekly_error_change" in c else "",
                    ("yes" if c["passes"] else "no") if c and name != "docks_now" else ""]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        shares = {}
        for key, f in fits.items():
            if not key.startswith(s["count"] + "/"):
                continue
            for name, info in f.items():
                g = info["importance_gain"]
                tot = sum(g.values()) or 1.0
                for feat, val in g.items():
                    shares.setdefault(name, {}).setdefault(feat, []).append(val / tot)
        if "all" in shares:
            avg = {k: float(np.mean(v)) for k, v in shares["all"].items()}
            top = sorted(avg.items(), key=lambda kv: -kv[1])
            lines += ["Share of the trees' gain, all inputs: " + ", ".join(f"{k} {v:.0%}" for k, v in top), ""]
    lines += ["`docks_now` is the baseline: the count right now (what the Citi Bike app shows).",
              "Passes = beats today in 8+ of 10 day splits, 95% range below 0, rush-hour tight not worse.", ""]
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
    (out / "v6_inputs_report.md").write_text(md, encoding="utf-8")
    (out / "v6_inputs_summary.json").write_text(json.dumps({"summaries": summaries, "fits": fits}, indent=1))
    return md


# ---------------------------------------------------------------- main
def plan(n_splits: int, smoke: bool) -> list[tuple[str, int]]:
    if smoke:
        return [(c, i) for c in ("docks", "bikes") for i in (0, 1, 10)]
    first = [(c, i) for c in ("docks", "bikes") for i in range(FIRST_SPLITS)]
    rest = [(c, i) for c in ("docks", "bikes") for i in range(FIRST_SPLITS, n_splits)]
    return first + rest


def main(smoke: bool = False, report_only: bool = False):
    cache = cache_dir(smoke)
    cache.mkdir(parents=True, exist_ok=True)
    fits_path = cache / "fits.json"
    fits = json.loads(fits_path.read_text()) if fits_path.exists() else {}
    max_rounds = 40 if smoke else v4_gbt.MAX_ROUNDS
    if not report_only:
        D = None
        start = time.time()
        for count, i in plan(14, smoke):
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
            write_report(smoke)          # a usable report after every split
    print(write_report(smoke))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(smoke="--smoke" in args, report_only="--report" in args)
