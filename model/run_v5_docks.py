"""Model v5, step 2: replay real October trips to test choosing the drop-off dock by expected trip time.

    .venv/bin/python model/run_v5_docks.py            # chances (cached), replay, report
    .venv/bin/python model/run_v5_docks.py --google   # also check the time formula on ~3,000 Google times

Trips: Citi Bike's October 2026 file (model/cache/trips/, Oct 14-31), a random 200,000 that end at a
recorded dock. Destination = the end dock's location; origin = the start point. Each trip's % chances
are out-of-sample: models from the first day split that held the trip's day out, error pool without
the trip's week (as in run_v5.py). Strategies are scored on what really happened at the docks.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import v3, v4_gbt, v5_docks as vd, v5_sim  # noqa: E402
from model.run_v3 import DATA, THANKSGIVING, build_store  # noqa: E402
from model.run_v4_gbt import fit_split_models, load, rows  # noqa: E402
from model.run_v5 import COUNTS, build_pools, predictions, row_levels  # noqa: E402
from model.v2_data import load_stations  # noqa: E402
from model.v2_rows import HORIZONS, NEW_YORK  # noqa: E402
from model.v2_situation import situation  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "model" / "cache" / "v5"
TRIPS = REPO / "model" / "cache" / "trips" / "trips_2026-10-14_31.parquet"
APP_ENV = REPO.parent / "Tandem-App" / ".env"
N_TRIPS, SEED = 200_000, 11
# Destinations (2026-12-03 rerun): a random point within JITTER_M of the end dock, so the nearest
# candidate is not simply the dock where the rider found room. 0 = the end dock itself (first replay).
JITTER_M = 400.0
SUFFIX = "_jitter"
STRATEGIES = ["ev_trees", "ev_v3", "nearest", "nearest_free_now", "highest_chance", "fastest_if_open"]
LABEL = {"ev_trees": "Expected time, trees' %", "ev_v3": "Expected time, v3's %",
         "nearest": "Always the nearest dock", "nearest_free_now": "Nearest dock with a free space now",
         "highest_chance": "Highest % (trees), ignoring time", "fastest_if_open": "Fastest if open (extra check)"}
ROUTES_URL = "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"


# ---------------------------------------------------------------- trips
def short_names() -> dict:
    files = sorted((DATA / "citibike" / "stations").glob("*.csv"))
    st = pd.concat([pd.read_csv(f, usecols=["station_id", "short_name"], dtype=str) for f in files])
    return dict(zip(st["short_name"], st["station_id"]))


def load_trips(P) -> pd.DataFrame:
    t = pd.read_parquet(TRIPS)
    pos = {s: i for i, s in enumerate(P["ids"])}
    sid = t["end_station_id"].map(short_names())
    t["dest"] = sid.map(pos)
    t = t[t["dest"].notna() & t["start_lat"].notna()].copy()
    t["dest"] = t["dest"].astype("int64")
    start = t["started_at"].dt.tz_localize(NEW_YORK).dt.tz_convert("UTC")
    t["slot"] = ((start - P["t0"]) // pd.Timedelta(minutes=5)).astype("int64")
    t = t[(t["slot"] >= 3) & (t["slot"] < P["docks"].shape[1])]
    return t.sample(n=min(N_TRIPS, len(t)), random_state=SEED).reset_index(drop=True)


def jitter(n: int, radius: float, seed: int = SEED) -> np.ndarray:
    """Uniform random offsets (metres east, north) inside a disc of `radius`."""
    rng = np.random.default_rng(seed)
    r = radius * np.sqrt(rng.random(n))
    a = rng.random(n) * 2 * np.pi
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


def geometry(P, t, radius: float = 0.0):
    st = load_stations(DATA)
    st = st.assign(station_id=st["station_id"].astype(str)).set_index("station_id")
    ll = st.loc[P["ids"], ["lat", "lon"]].to_numpy("float64")
    dock_xy = vd.xy(ll[:, 0], ll[:, 1])
    dest_xy = dock_xy[t["dest"].to_numpy()] + (jitter(len(t), radius) if radius else 0.0)
    org_xy = vd.xy(t["start_lat"], t["start_lng"])
    cand = vd.nearest(dest_xy, dock_xy)
    cxy = dock_xy[cand]                                           # (trips, K, 2)
    ride = vd.ride_min(vd.metres(org_xy[:, None, :], cxy))
    walk = vd.walk_min(vd.metres(cxy, dest_xy[:, None, :]))
    between = vd.ride_min(vd.metres(cxy[:, :, None, :], cxy[:, None, :, :]))
    dest_ll = np.stack([dest_xy[:, 1] / (vd.KM_PER_LAT * 1000), dest_xy[:, 0] / (vd.KM_PER_LON * 1000)], -1)
    return cand, ride, walk, between, ll, dest_ll


# ---------------------------------------------------------------- chances
def query(P, station, slot, h):
    """R-style rows for (station, start slot, minutes ahead) so v3 / the trees can predict them."""
    d = P["docks"]
    n, n5, n15 = d[station, slot], d[station, slot - 1], d[station, slot - 3]
    times = P["t0"] + pd.to_timedelta(slot * 5, unit="min")
    local = pd.DatetimeIndex(times).tz_convert(NEW_YORK)
    day = P["day"][slot]
    hour_dec = (local.hour + local.minute / 60).to_numpy()
    return {"station": station, "day": day, "h": np.asarray(h, "int8"),
            "n": np.nan_to_num(n).astype("float32"), "cap": P["capacity"][station].astype("float32"),
            "t5": np.nan_to_num(n - n5).astype("float32"), "t15": np.nan_to_num(n - n15).astype("float32"),
            "miss": (np.isnan(n5) | np.isnan(n15)).astype("float32"),
            "hour": local.hour.to_numpy().astype("int8"), "hour_dec": hour_dec.astype("float32"),
            "sit": situation(local.day_of_week.to_numpy(), hour_dec).astype("int8"),
            "day_type": P["day_type"][day].astype("int8")}


def chances(P, area, store, R, splits, trips, cand, ride):
    path = CACHE / f"dock_chances{SUFFIX}.npz"
    if path.exists():
        z = np.load(path)
        return {c: z[c] for c in COUNTS}, z["valid"]
    holiday = np.isin(P["days"], THANKSGIVING)
    holiday_week = np.isin(P["week"], P["week"][holiday])
    preds = predictions(P, area, store, R, splits)
    tiers = [v5_sim.tiers(v5_sim.activity(P, s["train"])) for s in splits]
    pools = build_pools(P, R, splits, preds, tiers, holiday)
    W = int(P["week"].max()) + 1
    sims = {c: v5_sim.Pool(pools[c]["err"], pools[c]["levels"], pools[c]["week"],
                           used=pools[c]["levels"].ravel(), n_weeks=W) for c in COUNTS}
    T, K = len(trips), cand.shape[1]
    slot = np.repeat(trips["slot"].to_numpy(), K)
    station = cand.ravel()
    r = ride.ravel()
    valid = ~np.isnan(P["docks"][station, slot]) & (P["ret"][station, slot] == 1)
    day = P["day"][slot]
    wk = P["week"][day]
    h_lo = np.clip(np.floor(r / 5) * 5, 5, 60).astype(int)
    h_hi = np.minimum(h_lo + 5, 60)
    wt = np.clip((r - h_lo) / 5, 0, 1)
    out = {c: np.full(T * K, np.nan) for c in COUNTS}
    day_splits = [i for i, s in enumerate(splits) if s["kind"] == "days"]
    which = np.full(len(P["days"]), -1)
    for i in day_splits[::-1]:
        which[splits[i]["test"]] = i
    for i in day_splits:
        m = np.flatnonzero(which[day] == i)
        if not len(m):
            continue
        t = time.time()
        params, H, model, _ = fit_split_models(P, area, store, R, splits[i], seed=i, not_valid=holiday_week)
        allowed = np.ones((len(m), W), dtype=bool)
        allowed[np.arange(len(m)), wk[m]] = False
        for c in COUNTS:
            p = np.zeros(len(m))
            for hh, share in ((h_lo[m], 1 - wt[m]), (h_hi[m], wt[m])):
                Q = query(P, station[m], slot[m], hh)
                pred = (v4_gbt.v3_predict(params["group"], area, Q, H) if c == "v3"
                        else v4_gbt.predict(model, Q, H, slice(None)).astype("float64"))
                lv = row_levels(Q, slice(None), tiers[i])
                b = v5_sim.choose(pools[c]["levels"], lv)
                ch, _ = sims[c].chance(b, pred, allowed)
                p += share * ch
            out[c][m] = p
        print(f"  chances for {splits[i]['name']}: {len(m):,} dock checks ({time.time() - t:.0f}s)", flush=True)
    res = {c: out[c].reshape(T, K) for c in COUNTS}
    valid = valid.reshape(T, K).all(axis=1) & ~np.isnan(res["v3"]).any(1) & ~np.isnan(res["trees"]).any(1)
    np.savez(path, valid=valid, **res)
    return res, valid


# ---------------------------------------------------------------- replay
def is_open(P, cand, slot, arrive):
    """Free dock (and accepting returns) at the slot nearest each arrival; unknown slots count as open."""
    T, K = cand.shape
    out = np.zeros(arrive.shape, dtype=bool)
    for leg in range(K):
        a = arrive[:, :, leg]
        ok = ~np.isnan(a)
        tt, kk = np.nonzero(ok)
        s = np.clip(slot[tt] + np.round(a[ok] / 5).astype(int), 0, P["docks"].shape[1] - 1)
        docks = P["docks"][cand[tt, kk], s]
        ret = P["ret"][cand[tt, kk], s]
        out[tt, kk, leg] = np.isnan(docks) | ((docks >= 1) & (ret == 1))
    return out


def strategy_orders(ch, n_now, ride, walk, between):
    K = ride.shape[1]
    orders = {}
    for c in COUNTS:
        exp, backup = vd.expected_times(ride, walk, between, ch[c])
        first = exp.argmin(1)
        orders[f"ev_{c}"] = vd.order_from(first, backup[np.arange(len(first)), first])
    orders["nearest"] = np.tile(np.arange(K), (len(ride), 1))
    orders["nearest_free_now"] = np.argsort(n_now < 1, axis=1, kind="stable")
    orders["highest_chance"] = np.argsort(-ch["trees"], axis=1, kind="stable")
    orders["fastest_if_open"] = np.argsort(ride + walk, axis=1, kind="stable")
    return orders


def replay(P, trips, cand, ride, walk, between, ch):
    slot = trips["slot"].to_numpy()
    n_now = P["docks"][cand, slot[:, None]]
    res = {}
    for name, order in strategy_orders(ch, n_now, ride, walk, between).items():
        arrive = vd.arrival_minutes(order, ride, between)
        minutes, tries = vd.realised(order, ride, walk, between, is_open(P, cand, slot, arrive))
        res[name] = {"minutes": minutes, "tries": tries, "first": order[:, 0]}
    return res


def bootstrap(a, b, day, n_boot=5000, seed=0):
    days = np.unique(day)
    sa = np.array([a[day == d].sum() for d in days])
    sb = np.array([b[day == d].sum() for d in days])
    nn = np.array([(day == d).sum() for d in days])
    idx = np.random.default_rng(seed).integers(0, len(days), (n_boot, len(days)))
    diff = (sa[idx].sum(1) - sb[idx].sum(1)) / nn[idx].sum(1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"difference": float((sa.sum() - sb.sum()) / nn.sum()), "low": float(lo), "high": float(hi),
            "days": int(len(days))}


def report(P, trips, cand, res, valid, ride, walk):
    day = P["day"][trips["slot"].to_numpy()][valid]
    n_near = P["docks"][cand[:, 0], trips["slot"].to_numpy()][valid]
    tight = n_near <= v3.LOW_DOCKS
    best_possible = np.minimum.reduce([res[s]["minutes"][valid] for s in STRATEGIES])
    out = {"trips": int(valid.sum()), "tight_share": float(tight.mean()), "strategies": {}}
    for s in STRATEGIES:
        m, tr = res[s]["minutes"][valid], res[s]["tries"][valid]
        out["strategies"][s] = {
            "label": LABEL[s], "minutes": float(m.mean()), "first_choice_full": float((tr > 1).mean()),
            "picked_nearest": float((res[s]["first"][valid] == 0).mean()),
            "tight_minutes": float(m[tight].mean()), "tight_first_choice_full": float((tr[tight] > 1).mean())}
    out["bootstrap_minutes"] = {f"{a} - {b}": bootstrap(res[a]["minutes"][valid], res[b]["minutes"][valid], day)
                                for a, b in [("ev_trees", "nearest"), ("ev_trees", "nearest_free_now"),
                                             ("ev_trees", "ev_v3"), ("ev_trees", "highest_chance"),
                                             ("ev_trees", "fastest_if_open"), ("nearest_free_now", "nearest")]}
    out["best_of_these_in_hindsight"] = float(best_possible.mean())
    out["destination_radius_m"] = JITTER_M
    (REPO / "model" / "output" / f"v5_docks_summary{SUFFIX}.json").write_text(json.dumps(out, indent=2))
    t = pd.DataFrame([{"strategy": v["label"], **{k: v[k] for k in v if k != "label"}}
                      for v in out["strategies"].values()])
    t.round(4).to_csv(REPO / "Visualizing_Models" / f"v5_docks_replay{SUFFIX}.csv", index=False)
    print(t.round(4).to_string(index=False))
    print(json.dumps({k: out[k] for k in ("trips", "tight_share", "bootstrap_minutes",
                                          "best_of_these_in_hindsight")}, indent=1))
    return out


# ---------------------------------------------------------------- Google check
def google_key() -> str:
    for line in APP_ENV.read_text().splitlines():
        if line.startswith("GOOGLE_MAPS_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no GOOGLE_MAPS_API_KEY in Tandem-App/.env")


def matrix(key, origins, dests, mode):
    wp = lambda p: {"waypoint": {"location": {"latLng": {"latitude": p[0], "longitude": p[1]}}}}  # noqa: E731
    body = {"origins": [wp(o) for o in origins], "destinations": [wp(d) for d in dests], "travelMode": mode}
    req = urllib.request.Request(ROUTES_URL, data=json.dumps(body).encode(), method="POST", headers={
        "Content-Type": "application/json", "X-Goog-Api-Key": key,
        "X-Goog-FieldMask": "originIndex,destinationIndex,duration,condition"})
    with urllib.request.urlopen(req, timeout=20) as r:
        els = json.load(r)
    out = np.full((len(origins), len(dests)), np.nan)
    for e in els:
        if e.get("condition") == "ROUTE_EXISTS" and "duration" in e:
            out[e.get("originIndex", 0), e.get("destinationIndex", 0)] = float(e["duration"].rstrip("s")) / 60
    return out


def google_check(trips, cand, ride, walk, ll, dest_ll, n=500):
    """3 bike times (start -> each candidate) + 3 walk times (each candidate -> destination) per trip."""
    path = CACHE / ("google_check.npz" if not JITTER_M else f"google_check{SUFFIX}.npz")
    if path.exists():
        z = np.load(path)
    else:
        key = google_key()
        pick = np.random.default_rng(3).choice(np.flatnonzero(VALID), n, replace=False)
        g_ride, g_walk = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
        for j, t in enumerate(pick):
            cpts = [tuple(ll[k]) for k in cand[t]]
            org = (float(trips["start_lat"].iloc[t]), float(trips["start_lng"].iloc[t]))
            dst = tuple(dest_ll[t])
            g_ride[j] = matrix(key, [org], cpts, "BICYCLE")[0]
            g_walk[j] = matrix(key, cpts, [dst], "WALK")[:, 0]
            if j % 100 == 0:
                print(f"  google: {j}/{n}", flush=True)
            time.sleep(0.05)
        np.savez(path, pick=pick, g_ride=g_ride, g_walk=g_walk)
        z = np.load(path)
    pick = z["pick"]
    f_ride, f_walk = ride[pick], walk[pick]
    out = {}
    for name, g, f in (("bike", z["g_ride"], f_ride), ("walk", z["g_walk"], f_walk)):
        ok = ~np.isnan(g) & (f > 0.5)
        ratio = g[ok] / f[ok]
        out[name] = {"pairs": int(ok.sum()), "median_google_over_formula": float(np.median(ratio)),
                     "mean_abs_diff_min": float(np.abs(g[ok] - f[ok]).mean()),
                     "within_1_min": float((np.abs(g[ok] - f[ok]) <= 1).mean())}
    out["elements_used"] = int(6 * len(pick))
    (REPO / "model" / "output" / f"v5_google_check{SUFFIX if JITTER_M else ''}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    return out


VALID = None


def main(google=False):
    global VALID
    t0 = time.time()
    P, area = load()
    store = build_store(P)
    R = rows(P)
    splits = v3.day_splits(P["week"], P["day_type"]) + v3.weekly_rounds(P["week"])
    trips = load_trips(P)
    cand, ride, walk, between, ll, dest_ll = geometry(P, trips, JITTER_M)
    print(f"loaded {len(trips):,} trips ({time.time() - t0:.0f}s)", flush=True)
    ch, valid = chances(P, area, store, R, splits, trips, cand, ride)
    valid &= ride.max(1) <= 60
    VALID = valid
    res = replay(P, trips, cand, ride, walk, between, ch)
    report(P, trips, cand, res, valid, ride, walk)
    if google:
        google_check(trips, cand, ride, walk, ll, dest_ll)


if __name__ == "__main__":
    main(google="--google" in sys.argv[1:])
