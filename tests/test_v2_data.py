"""Task 1: turning the recorded hourly files into a 5-minute panel."""

from pathlib import Path

import pandas as pd

from model.v2_data import load_panel, load_stations

HEADER = ("fetched_at,feed_updated_at,station_id,reported_at,bikes_available,ebikes_available,"
          "bikes_disabled,docks_available,docks_disabled,is_installed,is_renting,is_returning\n")


def row(t, sid, bikes, docks, installed=1, renting=1, returning=1):
    return f"2026-11-20T{t}:00Z,,{sid},,{bikes},0,0,{docks},0,{installed},{renting},{returning}\n"


def write_data(root: Path) -> Path:
    """Two hourly files for one day.

    File 1 (00:00-00:15): full snapshot at 00:00, then only changes.
      A: 6 bikes / 4 docks at 00:00, changes to 5 docks at 00:10.
      B: 10 / 10 at 00:00, changes to 9 docks at 00:15.
      C: not installed.
    No snapshot is taken from 00:20 to 00:55 (the collector ran late).
    File 2 (01:00-01:05): full snapshot at 01:00, then B changes at 01:05.
    """
    day = root / "citibike" / "station_status" / "2026-11-20"
    day.mkdir(parents=True)
    (day / "000000.csv").write_text(HEADER + "".join([
        row("00:00", "A", 6, 4), row("00:00", "B", 10, 10), row("00:00", "C", 0, 0, installed=0),
        row("00:05", "B", 10, 10),
        row("00:10", "A", 5, 5),
        row("00:15", "B", 11, 9),
    ]))
    (day / "010000.csv").write_text(HEADER + "".join([
        row("01:00", "A", 3, 7), row("01:00", "B", 12, 8),
        row("01:05", "B", 13, 7),
    ]))
    stations = root / "citibike" / "stations"
    stations.mkdir(parents=True)
    head = "station_id,short_name,name,lat,lon,capacity,region_id,last_seen_at\n"
    (stations / "2026-11-19.csv").write_text(head + "A,1,A St,40.70,-74.00,8,71,x\nB,2,B St,40.71,-74.00,20,71,x\n")
    (stations / "2026-11-20.csv").write_text(head + "A,1,A St,40.70,-74.00,10,71,x\n")
    return root


def value(panel, sid, hhmm, col="docks"):
    t = pd.Timestamp(f"2026-11-20T{hhmm}:00Z")
    hit = panel[(panel["station_id"] == sid) & (panel["slot"] == t)]
    return None if hit.empty else hit[col].iloc[0]


def test_panel_has_one_row_per_station_per_slot(tmp_path):
    panel = load_panel(write_data(tmp_path))
    assert not panel.duplicated(["station_id", "slot"]).any()
    assert (panel["slot"].dt.minute % 5 == 0).all()
    assert list(panel.columns) == ["station_id", "slot", "docks", "bikes", "returning", "renting"]


def test_unchanged_station_carries_forward_across_taken_snapshots(tmp_path):
    panel = load_panel(write_data(tmp_path))
    assert value(panel, "A", "00:05") == 4     # no row for A at 00:05: unchanged since 00:00
    assert value(panel, "A", "00:10") == 5     # then its new value
    assert value(panel, "A", "00:15") == 5
    assert value(panel, "B", "00:10") == 10


def test_slots_without_a_snapshot_are_not_invented(tmp_path):
    panel = load_panel(write_data(tmp_path))
    for hhmm in ("00:20", "00:30", "00:55"):
        assert value(panel, "A", hhmm) is None
    assert value(panel, "A", "01:00") == 7     # the next file starts fresh
    assert value(panel, "A", "01:05") == 7


def test_not_installed_rows_are_dropped(tmp_path):
    panel = load_panel(write_data(tmp_path))
    assert "C" not in set(panel["station_id"])


def test_bikes_are_kept_alongside_docks(tmp_path):
    panel = load_panel(write_data(tmp_path))
    assert value(panel, "B", "00:15", "bikes") == 11


def test_panel_is_cached_and_reused(tmp_path):
    data = write_data(tmp_path / "data")
    cache = tmp_path / "cache"
    first = load_panel(data, cache_dir=cache)
    assert len(list(cache.glob("*.parquet"))) == 1
    (data / "citibike" / "station_status" / "2026-11-20" / "000000.csv").write_text(HEADER)  # would change results
    again = load_panel(data, cache_dir=cache)
    pd.testing.assert_frame_equal(first, again)


def test_load_stations_keeps_latest_capacity(tmp_path):
    stations = load_stations(write_data(tmp_path)).set_index("station_id")
    assert stations.loc["A", "capacity"] == 10   # from the newer file
    assert stations.loc["B", "capacity"] == 20   # only in the older file
    assert list(stations.columns) == ["lat", "lon", "capacity"]


def test_station_ids_are_stored_compactly(tmp_path):
    panel = load_panel(write_data(tmp_path))
    assert isinstance(panel["station_id"].dtype, pd.CategoricalDtype)
