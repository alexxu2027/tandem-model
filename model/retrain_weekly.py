"""R1, the weekly retrain: rebuild v5 on every recorded day, check it, and write the app's files.

    .venv/bin/python model/retrain_weekly.py --data ../tandem-data --work /tmp/retrain --out /tmp/retrain/app_v5

Choices (user, 2026-12-04):
  runs      GitHub Actions in tandem-model, weekly (.github/workflows/weekly-retrain.yml)
  ships     a pull request on Tandem-App that the user merges; merging deploys on Railway
  rebuild   everything: the 10 day splits (whose errors fill the % table), the trees on all days, the table
  check     ship only if the app's tests and parity check pass AND the newest week, trained on the weeks
            before it, scores within TOLERANCE of the usual: docks error, Brier and minutes lost each at most
            (1 + TOLERANCE) x the median of the earlier weekly rounds

Data: every recorded day before `--until` (default: today's New York midnight, so only whole days count).
Weeks start on the first recorded day (a Wednesday), so a Wednesday-morning run ends on a whole week.
Holidays (run_v3.HOLIDAYS) stay out of the scores and the error pool, as in v5.

Two models, built one after the other with the same pipeline (user, 2026-12-04):
  docks   free docks at the drop-off dock          -> --out            (app/model_v5)
  bikes   bikes to rent at the pick-up dock        -> --out/bikes      (app/model_v5_bikes)

Writes to each: trees.txt, tables.npz, meta.json, check.json (the app's files) and report.json, report.md;
--out/report.md covers both. Exit code 0 when every check passes, CHECK_FAILED (3) when one doesn't (the
files are still written, for a look); any other non-zero code means the run itself broke.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import export_v5_app, run_v3, run_v4_gbt, run_v5, v3, v4_gbt, v5_sim  # noqa: E402
from model.run_v3 import HOLIDAYS  # noqa: E402
from model.v2_data import load_panel, load_stations  # noqa: E402
from model.v2_rows import HORIZONS  # noqa: E402
from model.v2_situation import N_AREAS, NEW_YORK, assign_areas, fit_areas  # noqa: E402

TOLERANCE = 0.15
CHECK_FAILED = 3
BASELINE_WEEKS = 6          # at most this many earlier weekly rounds make "the usual" (bounds the run time)
GO_AT = 8 / 11              # minutes-lost cutoff: go when the % is at least 8 / (8 + 3)
METRICS = ["docks_error", "brier", "minutes_lost"]      # "docks_error" is the count's error (docks or bikes)
COUNTS = ("docks", "bikes")
WHAT = {"docks": "free docks at the drop-off dock", "bikes": "bikes at the pick-up dock"}
CALIBRATION_BINS = np.linspace(0, 1, 11)


def new_york_midnight(day: pd.Timestamp | None = None) -> pd.Timestamp:
    day = pd.Timestamp.now(tz=NEW_YORK) if day is None else pd.Timestamp(day, tz=NEW_YORK)
    return day.normalize().tz_convert("UTC")


def whole_days(panel: pd.DataFrame, until: pd.Timestamp) -> pd.DataFrame:
    """Only snapshots before `until` (a UTC time), so a half-recorded last day is left out."""
    return panel[panel["slot"] < until].reset_index(drop=True)


def point_caches(work: Path) -> None:
    """Send every cache the pipeline writes to `work` (a fresh folder each week on GitHub Actions;
    one per count, since the caches are named by date only)."""
    run_v3.CACHE = work / "v3"
    run_v4_gbt.CACHE = work / "v4"
    run_v5.CACHE = work / "v5"


def areas(stations: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    st = stations[stations["capacity"] > 0].copy()
    st["area"] = assign_areas(st["lat"], st["lon"], fit_areas(st, k=N_AREAS))
    area_of = dict(zip(st["station_id"].astype(str), st["area"].astype(int)))
    return np.array([area_of.get(s, -1) for s in ids])


# ---------------------------------------------------------------- the check
def week_scores(P, area, store, R, pool, pool_levels, rounds_cap: int | None = None) -> list[dict]:
    """Each weekly round (train on earlier weeks, test the next): docks error of the rounded trees,
    and Brier and minutes lost of the % (pool errors from the weeks before the tested one only)."""
    holiday = np.isin(P["days"], HOLIDAYS)
    holiday_week = np.isin(P["week"], P["week"][holiday])
    rounds = v3.weekly_rounds(P["week"])
    if rounds_cap is not None:
        rounds = rounds[-(rounds_cap + 1):]
    out = []
    for s in rounds:
        t = time.time()
        _, H, model, _ = run_v4_gbt.fit_split_models(P, area, store, R, s, seed=100 + s["week"],
                                                      not_valid=holiday_week)
        idx = np.flatnonzero(s["test"][R["day"]] & ~holiday[R["day"]])
        pred = v4_gbt.predict(model, R, H, idx).astype("float64")
        n, y = R["n"][idx].astype("float64"), R["y"][idx].astype("float64")
        tier = v5_sim.tiers(v5_sim.activity(P, s["train"]))
        lv = run_v5.row_levels(R, idx, tier)
        allowed = np.zeros((len(idx), pool.W), dtype=bool)
        allowed[:, :s["week"]] = True
        chance, _ = pool.chance(v5_sim.choose(pool_levels, lv), pred, allowed)
        opened = (y >= v5_sim.OPEN_AT).astype("float64")
        ok = ~np.isnan(chance)
        b = np.clip(np.digitize(chance[ok], CALIBRATION_BINS) - 1, 0, len(CALIBRATION_BINS) - 2)
        n_bin = np.bincount(b, minlength=10)
        out.append({
            "week": int(s["week"]),
            "first_day": str(P["days"][P["week"] == s["week"]][0].date()),
            "rows": int(len(idx)),
            "docks_error": float(np.mean(np.abs(v3.round_toward_now(pred, n) - y))),
            "brier": float(np.mean((chance[ok] - opened[ok]) ** 2)),
            "minutes_lost": float(np.mean(v5_sim.minutes_lost(chance[ok] >= GO_AT, y[ok]))),
            "holiday_week": bool(holiday_week[P["week"] == s["week"]].any()),
            # per 10%-wide bin of the %: rows, sum of the %, how many really had room / a bike
            "calibration": {"rows": n_bin.tolist(),
                            "chance": np.bincount(b, chance[ok], 10).tolist(),
                            "opened": np.bincount(b, opened[ok], 10).tolist()},
        })
        shown = {k: v for k, v in out[-1].items() if k != "calibration"}
        print(f"  check {s['name']}: {shown} ({time.time() - t:.0f}s)", flush=True)
    return out


def check(scores: list[dict], tolerance: float = TOLERANCE) -> dict:
    """Newest week vs the median of the earlier ones (holiday weeks left out of the median)."""
    if len(scores) < 2:
        return {"passed": True, "reason": "not enough weeks yet to compare", "limits": {}, "newest": None}
    newest, earlier = scores[-1], [s for s in scores[:-1] if not s["holiday_week"]] or scores[:-1]
    limits, failed = {}, []
    for m in METRICS:
        usual = float(np.median([s[m] for s in earlier]))
        limits[m] = {"usual": usual, "limit": usual * (1 + tolerance), "newest": newest[m]}
        if newest[m] > usual * (1 + tolerance):
            failed.append(m)
    reason = ("newest week within the usual range" if not failed
              else "newest week worse than usual on " + ", ".join(failed))
    return {"passed": not failed, "reason": reason, "limits": limits, "newest": newest["week"],
            "failed": failed}


def calibration(scores: list[dict], holiday_weeks: bool = False) -> list[dict]:
    """Said % vs what happened, over every checked week (holiday weeks out unless asked)."""
    use = [s for s in scores if holiday_weeks or not s["holiday_week"]] or scores
    rows = np.sum([s["calibration"]["rows"] for s in use], axis=0)
    chance = np.sum([s["calibration"]["chance"] for s in use], axis=0)
    opened = np.sum([s["calibration"]["opened"] for s in use], axis=0)
    return [{"bin": f"{int(CALIBRATION_BINS[i] * 100)}-{int(CALIBRATION_BINS[i + 1] * 100)}%",
             "rows": int(rows[i]), "said": float(chance[i] / rows[i]), "happened": float(opened[i] / rows[i])}
            for i in range(10) if rows[i] > 0]


def report_md(meta: dict, scores: list[dict], verdict: dict, minutes: float, count: str = "docks") -> str:
    lines = [f"## Weekly retrain ({count}: {WHAT[count]}): data {meta['data'][0]} to {meta['data'][1]}", "",
             f"**Check: {'passed' if verdict['passed'] else 'FAILED'}** ({verdict['reason']}).", "",
             f"- Trees: {meta['trees']} on {meta['stations']} stations; % table from "
             f"{meta['pool_errors']:,} out-of-sample errors",
             f"- Run time: {minutes:.0f} min", ""]
    if verdict["limits"]:
        lines += ["| Newest week vs usual | Usual (median) | Limit | Newest |", "|---|---|---|---|"]
        names = {"docks_error": f"{count.title()} error", "brier": "Brier", "minutes_lost": "Minutes lost"}
        for m, v in verdict["limits"].items():
            lines.append(f"| {names[m]} | {v['usual']:.4f} | {v['limit']:.4f} | {v['newest']:.4f} |")
        lines.append("")
    lines += [f"| Week starting | Rows | {count.title()} error | Brier | Minutes lost |", "|---|---|---|---|---|"]
    for s in scores:
        flag = " (holiday)" if s["holiday_week"] else ""
        lines.append(f"| {s['first_day']}{flag} | {s['rows']:,} | {s['docks_error']:.4f} | {s['brier']:.4f} "
                     f"| {s['minutes_lost']:.4f} |")
    if scores and "calibration" in scores[0]:
        lines += ["", "| % said (checked weeks, holidays out) | Rows | Average % said | Really happened |",
                  "|---|---|---|---|"]
        lines += [f"| {c['bin']} | {c['rows']:,} | {c['said']:.1%} | {c['happened']:.1%} |"
                  for c in calibration(scores)]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the run
def run(panel: pd.DataFrame, stations: pd.DataFrame, work: Path, out: Path, area: np.ndarray | None = None,
        baseline_weeks: int = BASELINE_WEEKS, count: str = "docks") -> dict:
    t = time.time()
    work = work / count
    work.mkdir(parents=True, exist_ok=True)
    point_caches(work)
    P = v3.dense_panel(panel, stations, count=count)
    if area is None:
        area = areas(stations, P["ids"])
    run_v3.PANEL = work / f"panel-{P['days'][0].date()}-{P['days'][-1].date()}.parquet"   # names the cache
    store = run_v3.build_store(P)
    R = run_v4_gbt.rows(P)
    splits = v3.day_splits(P["week"], P["day_type"])
    print(f"data: {len(P['days'])} days, {len(P['ids'])} stations, {len(R['y']):,} rows "
          f"({time.time() - t:.0f}s)", flush=True)
    built = export_v5_app.build(P, area, store, R, splits, out, count=count)
    scores = week_scores(P, area, store, R, built["pool"], built["pools"]["trees"]["levels"],
                         rounds_cap=baseline_weeks)
    verdict = check(scores)
    minutes = (time.time() - t) / 60
    report = {"count": count, "meta": built["meta"], "scores": scores, "check": verdict,
              "calibration": calibration(scores), "minutes": round(minutes, 1)}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "report.md").write_text(report_md(built["meta"], scores, verdict, minutes, count))
    print(f"check ({count}): {'passed' if verdict['passed'] else 'FAILED'} - {verdict['reason']} "
          f"({minutes:.0f} min)")
    return report


def main(argv=None) -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--data", type=Path, required=True, help="tandem-data checkout")
    a.add_argument("--work", type=Path, required=True, help="scratch folder for caches")
    a.add_argument("--out", type=Path, required=True, help="where the app's files and the report go")
    a.add_argument("--until", help="first New York day NOT used (YYYY-MM-DD); default today")
    a.add_argument("--counts", default=",".join(COUNTS), help="which models: docks,bikes (default both)")
    args = a.parse_args(argv)
    until = new_york_midnight(args.until)
    panel = whole_days(load_panel(args.data, cache_dir=args.work), until)
    stations = load_stations(args.data)
    reports = {}
    for count in args.counts.split(","):
        out = args.out if count == "docks" else args.out / count
        reports[count] = run(panel, stations, args.work, out, count=count)
    if len(reports) > 1:     # one report for the pull request: docks first, then bikes
        parts = [(args.out if c == "docks" else args.out / c) / "report.md" for c in reports]
        (args.out / "report.md").write_text("\n".join(p.read_text() for p in parts))
    return 0 if all(r["check"]["passed"] for r in reports.values()) else CHECK_FAILED


if __name__ == "__main__":
    sys.exit(main())
