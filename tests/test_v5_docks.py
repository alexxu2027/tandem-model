"""v5 step 2: choosing the drop-off dock by expected trip time."""

import numpy as np

from model import v5_docks as d


def test_the_users_example_prefers_the_sure_dock():
    # A: 10 min, 100% open. B: 9 min, 30% open. C: far backup. Riding between docks takes 2 min.
    ride = np.array([[8.0, 7.0, 12.0]])
    walk = np.array([[2.0, 2.0, 2.0]])
    between = np.full((1, 3, 3), 2.0)
    chance = np.array([[1.0, 0.3, 1.0]])
    exp, backup = d.expected_times(ride, walk, between, chance)
    assert exp[0, 0] == 10.0
    assert exp[0, 1] > 10.0                       # 9 + 0.7 x (2 min to A + 0 walk change + 0 risk)
    assert np.isclose(exp[0, 1], 9 + 0.7 * 2)
    assert backup[0, 1] == 0                      # from B, the backup is A


def test_a_close_backup_makes_the_risky_dock_worth_it():
    ride = np.array([[8.0, 7.0, 12.0]])
    walk = np.array([[2.0, 2.0, 2.0]])
    between = np.full((1, 3, 3), 0.5)
    chance = np.array([[1.0, 0.3, 1.0]])
    exp, _ = d.expected_times(ride, walk, between, chance)
    assert exp[0, 1] < exp[0, 0]                  # 9 + 0.7 x 0.5 = 9.35 < 10


def test_realised_time_follows_the_backups():
    order = np.array([[1, 0, 2]] * 4)
    ride = np.tile([[8.0, 7.0, 12.0]], (4, 1))
    walk = np.tile([[2.0, 1.0, 3.0]], (4, 1))
    between = np.full((4, 3, 3), 2.0)
    is_open = np.zeros((4, 3, 3), dtype=bool)
    is_open[0, 1, 0] = True                       # first choice open
    is_open[1, 0, 1] = True                       # first full, backup open
    is_open[2, 2, 2] = True                       # only the last one open
    minutes, tries = d.realised(order, ride, walk, between, is_open)
    assert minutes.tolist() == [8.0, 7 + 2 + 2, 7 + 2 + 2 + 3, 7 + 2 + 2 + 3 + d.ALL_FULL_MINUTES]
    assert tries.tolist() == [1, 2, 3, 3]


def test_arrival_minutes_add_up_along_the_route():
    order = np.array([[2, 0, 1]])
    ride = np.array([[5.0, 6.0, 4.0]])
    between = np.full((1, 3, 3), 1.5)
    arr = d.arrival_minutes(order, ride, between)
    assert arr[0, 2, 0] == 4.0 and arr[0, 0, 1] == 5.5 and arr[0, 1, 2] == 7.0
    assert np.isnan(arr[0, 0, 0])


def test_nearest_and_order():
    docks = d.xy(np.array([40.70, 40.701, 40.705, 40.71]), np.full(4, -74.0))
    dest = d.xy(np.array([40.7004]), np.array([-74.0]))
    assert d.nearest(dest, docks).tolist() == [[0, 1, 2]]
    assert d.order_from(np.array([2]), np.array([0])).tolist() == [[2, 0, 1]]


def test_random_destinations_stay_within_the_radius():
    from model.run_v5_docks import jitter
    off = jitter(20000, 400.0, seed=1)
    r = np.sqrt((off ** 2).sum(1))
    assert r.max() <= 400.0
    assert abs(np.median(r) - 400 / np.sqrt(2)) < 10      # uniform over the disc
