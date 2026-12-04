"""R1: the weekly retrain's data cut-off, check and an end-to-end run on the synthetic feed."""

import json

import numpy as np
import pandas as pd
import pytest

from model import retrain_weekly as rw
from tests.test_v3 import synthetic


def test_only_whole_new_york_days_are_used():
    until = rw.new_york_midnight("2026-12-02")
    assert until == pd.Timestamp("2026-12-02 05:00", tz="UTC")           # EST
    slots = pd.to_datetime(["2026-12-02 04:55", "2026-12-02 05:00"], utc=True)
    panel = pd.DataFrame({"slot": slots, "docks": [1, 2]})
    assert rw.whole_days(panel, until)["docks"].tolist() == [1]


def week(w, err, brier, lost, holiday=False):
    return {"week": w, "first_day": f"w{w}", "rows": 10, "docks_error": err, "brier": brier,
            "minutes_lost": lost, "holiday_week": holiday}


def test_check_passes_inside_the_tolerance_and_names_what_failed():
    earlier = [week(3, 0.80, 0.030, 0.20), week(4, 0.82, 0.031, 0.21), week(5, 2.0, 0.09, 0.9, holiday=True)]
    ok = rw.check(earlier + [week(6, 0.90, 0.034, 0.23)])
    assert ok["passed"] and ok["limits"]["docks_error"]["usual"] == pytest.approx(0.81)   # holiday left out
    bad = rw.check(earlier + [week(6, 0.95, 0.034, 0.30)])
    assert not bad["passed"] and bad["failed"] == ["docks_error", "minutes_lost"]


def test_check_needs_two_weeks():
    assert rw.check([week(3, 9, 9, 9)])["passed"]


def test_end_to_end_on_the_synthetic_feed(tmp_path, monkeypatch):
    """Whole pipeline on a small feed: app files, parity rows and a report come out."""
    monkeypatch.setattr(rw.v4_gbt, "MAX_ROUNDS", 20)
    monkeypatch.setattr(rw.v5_sim, "MIN_BUCKET", 50)
    for mod in (rw.run_v3, rw.run_v4_gbt, rw.run_v5):                  # restored after the test
        monkeypatch.setattr(mod, "CACHE", mod.CACHE)
    monkeypatch.setattr(rw.run_v3, "PANEL", rw.run_v3.PANEL)
    panel, stations, area_of = synthetic()
    area = np.array([area_of[s] for s in sorted(area_of)])
    out = tmp_path / "out"
    report = rw.run(panel, stations, tmp_path / "work", out, area=area)
    for f in ("trees.txt", "tables.npz", "meta.json", "check.json", "report.json", "report.md"):
        assert (out / f).exists(), f
    assert [s["week"] for s in report["scores"]] == [3, 4]
    assert all(0 <= s["brier"] <= 1 and s["docks_error"] >= 0 for s in report["scores"])
    assert json.loads((out / "meta.json").read_text())["data"][0] == "2026-10-20"
    assert "Weekly retrain" in (out / "report.md").read_text()
