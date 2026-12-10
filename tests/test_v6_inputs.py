"""model/v6_inputs.py: the new inputs line up with the right dock and moment."""

import numpy as np
import pandas as pd

from model import v6_inputs as v6


def test_neighbours_are_nearest_within_range():
    # three docks ~100 m apart on a line, one ~5 km away
    lat = np.array([40.7300, 40.7309, 40.7318, 40.7750])
    lon = np.full(4, -73.99)
    nb = v6.neighbours(lat, lon, k=2, max_m=600)
    assert nb[0].tolist() == [1, 2]
    assert nb[1].tolist()[0] in (0, 2)
    assert nb[3].tolist() == [-1, -1]                 # nobody within 600 m


def test_neighbour_fill_and_15_minute_change():
    count = np.array([[0, 0, 0, 0, 0],
                      [2, 4, 6, 8, 10],
                      [1, 1, 1, 1, np.nan]], dtype="float32")
    cap = np.array([10.0, 10.0, 10.0])
    nb = np.array([[1, 2], [0, -1], [-1, -1]])
    a = v6.neighbour_arrays(count, cap, nb)
    assert a["nbr_fill"][0, 0] == np.float32(3 / 20)
    assert a["nbr_fill"][0, 4] == np.float32(10 / 10)  # a neighbour not recorded -> use the others
    assert a["nbr_t15"][0, 3] == np.float32((8 + 1) - (2 + 1))
    assert a["nbr_t15"][0, 4] == np.float32(10 - 4)    # only the neighbour recorded both times
    assert np.isnan(a["nbr_t15"][0, 2])                # no 15-minute history yet
    assert np.isnan(a["nbr_fill"][2]).all()            # no neighbours at all


def test_neighbour_never_recorded_is_skipped_and_all_missing_is_nan():
    count = np.array([[0, 0, 0, 0],
                      [np.nan] * 4,
                      [5, 5, 5, np.nan]], dtype="float32")
    cap = np.array([10.0, 20.0, 10.0])
    a = v6.neighbour_arrays(count, cap, np.array([[1, 2], [-1, -1], [-1, -1]]))
    assert a["nbr_fill"][0, :3].tolist() == [0.5, 0.5, 0.5]   # the dead neighbour's spaces don't count
    assert np.isnan(a["nbr_fill"][0, 3])                       # nobody recorded -> missing
    assert np.isnan(a["nbr_t15"][0, 3])


def test_row_slots_and_features():
    P = {"day": np.array([0, 0, 0, 1, 1]), "days": [0, 1]}
    R = {"day": np.array([0, 1, 1]), "col": np.array([2, 0, 1]), "station": np.array([0, 1, 0])}
    slots = v6.row_slots(P, R)
    assert slots.tolist() == [2, 3, 4]
    arr = {"x": np.arange(10, dtype="float32").reshape(2, 5)}
    assert v6.row_features(arr, R, slots)["x"].tolist() == [2.0, 8.0, 4.0]


def test_file_extra_carries_values_forward(tmp_path):
    f = tmp_path / "000000.csv"
    pd.DataFrame({
        "fetched_at": ["2026-10-14T20:00:00Z", "2026-10-14T20:00:00Z", "2026-10-14T20:05:00Z"],
        "station_id": ["A", "B", "A"], "is_installed": [1, 1, 1],
        "docks_disabled": [1, 0, 3], "bikes_disabled": [0, 2, 0], "ebikes_available": [4, 5, 6],
    }).to_csv(f, index=False)
    e = v6.file_extra(f).set_index(["station_id", "slot"]).sort_index()
    b_later = e.loc[("B", pd.Timestamp("2026-10-14T20:05:00Z"))]
    assert b_later["bikes_disabled"] == 2 and b_later["ebikes"] == 5     # unchanged, carried forward
    assert e.loc[("A", pd.Timestamp("2026-10-14T20:05:00Z"))]["docks_disabled"] == 3


def test_dense_extra_lines_up_with_panel():
    P = {"ids": np.array(["A", "B"]), "docks": np.zeros((2, 3), "float32"),
         "t0": pd.Timestamp("2026-10-14T20:00:00Z")}
    extra = pd.DataFrame({"station_id": ["B", "Z"], "slot": pd.to_datetime(["2026-10-14T20:10:00Z"] * 2, utc=True),
                          "docks_disabled": [2.0, 9.0], "bikes_disabled": [1.0, 9.0], "ebikes": [3.0, 9.0]})
    d = v6.dense_extra(extra, P)
    assert d["docks_disabled"][1, 2] == 2 and np.isnan(d["docks_disabled"][0]).all()


def test_range_resamples_days_not_split_day_cells():
    """A day repeated across splits is one piece of evidence: 10 identical splits give the same 95%
    range as one split, not a narrower one."""
    from model import run_v6_inputs as run

    rng = np.random.default_rng(1)
    days, M = 30, len(run.METRIC_NAMES)
    one = np.zeros((2, days, len(run.GROUP_NAMES), M))
    one[:, :, :, 0] = 100                                         # rows per day
    one[0, :, :, 1] = 50 + rng.normal(0, 5, days)[:, None]        # "today" error sums
    one[1, :, :, 1] = one[0, :, :, 1] - 1 + rng.normal(0, 5, days)[:, None]
    res = lambda n: {f"s{i}": {"names": ["today", "x"], "acc": one, "kind": "days"} for i in range(n)}
    r1 = run.summarize("docks", res(1))["variants"]["x"]["vs_today"]["range_95"]
    r10 = run.summarize("docks", res(10))["variants"]["x"]["vs_today"]["range_95"]
    assert np.allclose(r1, r10)
