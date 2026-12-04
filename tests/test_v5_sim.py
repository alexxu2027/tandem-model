"""Model v5, method A: exact % chance and range from the pooled errors."""

import numpy as np

from model import v5_sim as s


def brute_chance(err, week, pred, allowed_weeks):
    e = err[np.isin(week, allowed_weeks)]
    return np.mean(pred + e >= s.OPEN_AT)


def make_pool(seed=0, n=5000, W=4):
    rng = np.random.default_rng(seed)
    err = np.round(rng.normal(0, 2, n), 3)
    week = rng.integers(0, W, n)
    lv = s.levels(np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int))
    return err, week, lv


def test_bands():
    assert s.band(np.array([0, 1, 2, 3, 5, 6, 10, 11, 40])).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_chance_matches_brute_force_with_weeks_left_out():
    err, week, lv = make_pool()
    pool = s.Pool(err, lv, week, used=lv[:, 0], n_weeks=4)
    preds = np.array([-1.0, 0.2, 0.5, 1.3, 4.0])
    for left_out in range(4):
        allowed = np.ones((len(preds), 4), dtype=bool)
        allowed[:, left_out] = False
        p, den = pool.chance(lv[: len(preds), 0], preds, allowed)
        want = [brute_chance(err, week, x, [w for w in range(4) if w != left_out]) for x in preds]
        np.testing.assert_allclose(p, want)
        assert (den == (week != left_out).sum()).all()


def test_ranges_are_error_percentiles_of_the_allowed_weeks():
    err, week, lv = make_pool()
    pool = s.Pool(err, lv, week, used=lv[:, 0], n_weeks=4)
    patterns = [[0, 1, 2], [0]]
    got = pool.ranges(lv[:2, 0], np.array([0, 1]), patterns)
    np.testing.assert_allclose(got[0], np.quantile(err[week <= 2], [0.1, 0.9]))
    np.testing.assert_allclose(got[1], np.quantile(err[week == 0], [0.1, 0.9]))


def test_small_buckets_merge_into_broader_ones():
    n = 3000
    sit = np.zeros(n, int)
    tier = np.r_[np.zeros(2500, int), np.ones(500, int)]       # tier 1 has only 500 errors
    bnd = np.r_[np.zeros(1200, int), np.ones(1800, int)]
    lv = s.levels(sit, np.zeros(n, int), bnd, tier)
    rows = s.levels(np.zeros(3, int), np.zeros(3, int), np.array([0, 1, 1]), np.array([0, 0, 1]))
    b = s.choose(lv, rows, min_size=1000)
    assert b[0] == rows[0, 0]                                   # 1,200 errors: own bucket
    assert b[1] == rows[1, 0]                                   # band 1, tier 0: 1,300 errors
    assert b[2] == rows[2, 1]                                   # 500 errors: busyness dropped


def test_tiers_are_thirds():
    t = s.tiers(np.array([1.0, 2, 3, 4, 5, 6, np.nan]))
    assert t.tolist() == [0, 0, 1, 1, 2, 2, 1]


def test_best_cutoff_matches_direct_minutes_lost():
    rng = np.random.default_rng(1)
    p = rng.random(20000)
    actual = (rng.random(20000) < p).astype(float)              # calibrated chances
    bins = np.round(p * 1000).astype(int)
    full = np.bincount(bins, actual < 0.5, minlength=1001)
    opn = np.bincount(bins, actual >= 0.5, minlength=1001)
    c, lost = s.best_cutoff(full, opn)
    direct = s.minutes_lost(bins >= round(c * 1000), actual).mean()
    assert abs(lost.min() - direct) < 1e-12
    assert abs(c - 8 / 11) < 0.05                               # expected-cost cutoff for 8 vs 3 minutes


def test_app_table_matches_exact_chance_on_the_grid():
    err, week, lv = make_pool()
    pool = s.Pool(err, lv, week, used=lv[:, 0], n_weeks=4)
    buckets = lv[:3, 0]
    table = s.chance_table(pool, buckets)
    assert table.shape == (3, len(s.APP_GRID))
    every = np.ones((1, 4), dtype=bool)
    for g in (0, 7, 40, len(s.APP_GRID) - 1):
        want, _ = pool.chance(buckets[:1], s.APP_GRID[g:g + 1], every)
        assert table[0, g] == want[0]
    assert (np.diff(table, axis=1) >= 0).all()                # more docks predicted, never a lower %
