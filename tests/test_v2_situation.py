"""Task 3: when (day type, time block) and where (area, station habit). Decisions D5-D8."""

import numpy as np
import pandas as pd
import pytest

from model.v2_situation import (
    BLEND_DAYS, SITUATIONS, assign_areas, compute_habits, day_type, fit_areas, habit_for, situation,
)

MON, TUE, WED, THU, FRI, SAT, SUN = range(7)


@pytest.mark.parametrize(("dow", "expected"), [(MON, 0), (THU, 0), (FRI, 1), (SAT, 2), (SUN, 2)])
def test_day_types_are_mon_thu_friday_weekend(dow, expected):
    assert day_type(np.array([dow]))[0] == expected


@pytest.mark.parametrize(("dow", "hour", "name"), [
    (WED, 3.0, "Mon-Thu overnight"), (MON, 7.5, "Mon-Thu morning rush"), (TUE, 12.0, "Mon-Thu midday"),
    (THU, 17.25, "Mon-Thu evening rush"), (WED, 23.0, "Mon-Thu evening"),
    (FRI, 9.99, "Friday morning rush"), (FRI, 10.0, "Friday midday"), (FRI, 21.0, "Friday evening"),
    (SAT, 1.0, "Weekend late night"), (SUN, 5.0, "Weekend early morning"),
    (SAT, 12.0, "Weekend daytime"), (SUN, 20.0, "Weekend evening"),
])
def test_time_blocks_follow_d5(dow, hour, name):
    assert SITUATIONS[situation(np.array([dow]), np.array([hour]))[0]] == name


def test_there_are_14_situations():
    assert len(SITUATIONS) == 14 and len(set(SITUATIONS)) == 14


def two_blobs():
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"station_id": [f"a{i}" for i in range(20)], "lat": 40.70 + rng.normal(0, .002, 20),
                      "lon": -74.00 + rng.normal(0, .002, 20), "capacity": 20})
    b = pd.DataFrame({"station_id": [f"b{i}" for i in range(20)], "lat": 40.80 + rng.normal(0, .002, 20),
                      "lon": -73.95 + rng.normal(0, .002, 20), "capacity": 20})
    return pd.concat([a, b], ignore_index=True)


def test_areas_group_nearby_stations():
    stations = two_blobs()
    centers = fit_areas(stations, k=2, seed=1)
    areas = assign_areas(stations["lat"], stations["lon"], centers)
    assert len(set(areas[:20])) == 1 and len(set(areas[20:])) == 1 and areas[0] != areas[20]


def test_areas_are_reproducible_and_assign_new_points():
    stations = two_blobs()
    c1, c2 = fit_areas(stations, k=2, seed=1), fit_areas(stations, k=2, seed=1)
    np.testing.assert_array_equal(c1, c2)
    near_a = assign_areas(pd.Series([40.701]), pd.Series([-74.001]), c1)[0]
    assert near_a == assign_areas(stations["lat"][:1], stations["lon"][:1], c1)[0]


def habit_panel(days=4, a_loss=3, b_loss=0, start="2026-11-16"):
    """Mon-Thu 5-6 PM New York: A loses `a_loss` docks every 15 min, B loses `b_loss`; flat otherwise."""
    rows = []
    for d in range(days):
        day = pd.Timestamp(start) + pd.Timedelta(days=d)                     # Mon 16 Nov onwards
        for sid, loss in (("A", a_loss), ("B", b_loss)):
            docks = 50.0
            for i in range(24 * 12):
                t = (day + pd.Timedelta(minutes=5 * i)).tz_localize("America/New_York").tz_convert("UTC")
                local_hour = i // 12
                rows.append((sid, t, docks, 1))
                if local_hour == 17 and i % 3 == 2:
                    docks -= loss
    p = pd.DataFrame(rows, columns=["station_id", "slot", "docks", "returning"])
    p["station_id"] = p["station_id"].astype("category")
    return p


AREA_OF = {"A": 0, "B": 0}
END = pd.Timestamp("2026-12-01T05:00:00Z")


def test_habit_is_average_change_per_minute_for_that_hour():
    h = compute_habits(habit_panel(b_loss=3), AREA_OF, train_end=END)
    own = h["station"].loc[("A", 0, 17)]
    assert own["rate"] == pytest.approx(-0.2) and own["days"] == 4       # -3 docks per 15 min
    assert h["station"].loc[("A", 0, 12)]["rate"] == pytest.approx(0.0)


def test_habit_blends_toward_the_area_average():
    h = compute_habits(habit_panel(a_loss=3, b_loss=0), AREA_OF, train_end=END)
    area = -0.1                                                           # A and B averaged
    expected = (4 * -0.2 + BLEND_DAYS * area) / (4 + BLEND_DAYS)
    rows = pd.DataFrame({"station_id": ["A"], "day_of_week": [TUE], "hour_local": [17.5]})
    assert habit_for(rows, h, AREA_OF)[0] == pytest.approx(expected)
    assert BLEND_DAYS == 3


def test_habits_ignore_data_from_the_test_period():
    panel = habit_panel(days=4)
    cut = pd.Timestamp("2026-11-18T05:00:00Z")                            # only Mon and Tue are training
    h = compute_habits(panel, AREA_OF, train_end=cut)
    assert h["station"].loc[("A", 0, 17)]["days"] == 2


def test_unknown_station_gets_its_area_average_and_unknown_area_gets_zero():
    h = compute_habits(habit_panel(a_loss=3, b_loss=0), AREA_OF, train_end=END)
    rows = pd.DataFrame({"station_id": ["NEW", "NOWHERE"], "day_of_week": [WED, WED], "hour_local": [17.0, 17.0]})
    vals = habit_for(rows, h, {**AREA_OF, "NEW": 0})
    assert vals[0] == pytest.approx(-0.1) and vals[1] == 0.0


def test_hours_without_data_get_zero():
    h = compute_habits(habit_panel(), AREA_OF, train_end=END)
    rows = pd.DataFrame({"station_id": ["A"], "day_of_week": [SAT], "hour_local": [17.0]})   # no weekend data
    assert habit_for(rows, h, AREA_OF)[0] == 0.0
