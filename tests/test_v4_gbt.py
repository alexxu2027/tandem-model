"""Model v4 test: gradient boosted trees on v3's sample rows, scored on the same rows as v3."""

import numpy as np
import pytest

from model import v3, v4_gbt
from tests.test_v3 import N_AREAS, synthetic


@pytest.fixture(scope="module")
def setup():
    panel, stations, area_of = synthetic()
    P = v3.dense_panel(panel, stations)
    parts = [v3.day_totals(P, d) for d in range(len(P["days"]))]
    store = {k: np.stack([p[k] for p in parts]) for k in parts[0]}
    area = np.array([area_of[s] for s in P["ids"]])
    R = v4_gbt.build_rows(P)
    return P, store, area, R


def test_rows_are_exactly_v3s_sample(setup):
    """Same rows as v3's 10% sample: per day, the row count matches the sample totals."""
    P, store, area, R = setup
    for d in range(len(P["days"])):
        on_day = R["day"] == d
        same = on_day & ~R["cross"]
        assert same.sum() == store["tot_sample"][d][..., 0].sum()
        assert (on_day & R["cross"]).sum() == store["cross_sample"][d][:, 0].sum()


def test_rows_hold_the_right_answers(setup):
    P, store, area, R = setup
    i = np.flatnonzero(R["h"] == 30)[:50]
    for k in i:
        d, s, c = R["day"][k], R["station"][k], R["col"][k]
        A = np.flatnonzero(P["day"] == d)
        assert R["y"][k] == P["docks"][s, A[c] + 6]
        assert R["n"][k] == P["docks"][s, A[c]]
        assert R["hour"][k] == P["hour"][A[c]]


def test_v3_on_rows_matches_v3_on_the_day_grid(setup):
    P, store, area, R = setup
    train = P["week"] < 3
    C = v3.train_totals(store, train, P["day_type"])
    H = v3.habits(store, train, P["day_type"], area, N_AREAS)
    eq = v3.group_equations(C, H, area, N_AREAS)
    params = v3.fit_groups(eq[0], eq[1], eq[3], N_AREAS)
    got = v4_gbt.v3_predict(params["group"], area, R, H)
    d = int(np.flatnonzero(P["week"] == 3)[0])
    inp = v3.day_inputs(P, d)
    coef = v3.gather(params["group"], inp, area)
    Hs = H[:, inp["day_type"], inp["hour"]]
    for h in (5, 30, 60):
        grid = v3.predict(coef, inp, Hs, h)
        m = (R["day"] == d) & (R["h"] == h)
        np.testing.assert_allclose(got[m], grid[R["station"][m], R["col"][m]], rtol=1e-5, atol=1e-5)


def test_train_rows_never_take_answers_from_test_days(setup):
    P, store, area, R = setup
    train_days = np.ones(len(P["days"]), dtype=bool)
    train_days[5] = False
    m = v4_gbt.train_rows(R, train_days)
    assert not (m & (R["day"] == 5)).any()
    assert not (m & (R["day"] == 4) & R["cross"]).any()          # answer would land on day 5
    assert (m & (R["day"] == 3) & R["cross"]).any()


def test_trees_learn_and_predict_within_limits(setup):
    P, store, area, R = setup
    H = v3.habits(store, P["week"] < 3, P["day_type"], area, N_AREAS)
    train_days = P["week"] < 3
    model, info = v4_gbt.fit(R, H, train_days, seed=1, max_rounds=40)
    test = R["day"] == np.flatnonzero(P["week"] == 3)[0]
    pred = v4_gbt.predict(model, R, H, test)
    assert info["rounds"] >= 1
    assert (pred >= 0).all() and (pred <= R["cap"][test]).all()
    no_change = np.abs(R["n"][test] - R["y"][test]).mean()
    assert np.abs(pred - R["y"][test]).mean() < no_change * 1.2   # learns something sensible


def test_early_stopping_never_holds_out_excluded_days(setup, monkeypatch):
    P, store, area, R = setup
    import lightgbm as lgb
    seen = {}
    real = lgb.Dataset

    def spy(data, label=None, reference=None, **kw):
        seen["valid" if reference is not None else "fit"] = len(label)
        return real(data, label, reference=reference, **kw)

    monkeypatch.setattr(lgb, "Dataset", spy)
    H = v3.habits(store, P["week"] < 3, P["day_type"], area, N_AREAS)
    train_days = P["week"] < 3
    not_valid = P["week"] != 1                     # only week 1 may be held out
    _, info = v4_gbt.fit(R, H, train_days, seed=1, max_rounds=5, not_valid=not_valid)
    week1 = v4_gbt.train_rows(R, P["week"] == 1)
    assert info["valid_rows"] <= week1.sum()
    assert seen["valid"] == info["valid_rows"]


def test_fixed_rounds_fit_uses_every_training_day(setup, monkeypatch):
    import lightgbm as lgb
    P, store, area, R = setup
    seen = []
    real = lgb.Dataset

    def spy(data, *a, **k):
        seen.append(len(data))
        return real(data, *a, **k)

    monkeypatch.setattr(lgb, "Dataset", spy)
    every = np.ones(len(P["days"]), dtype=bool)
    H = v3.habits(store, every, P["day_type"], area, N_AREAS)
    model = v4_gbt.fit_fixed(R, H, every, rounds=5)
    assert model.num_trees() == 5
    assert seen == [int(v4_gbt.train_rows(R, every).sum())]       # one dataset, no held-out days
    p = v4_gbt.predict(model, R, H, slice(0, 100))
    assert ((p >= 0) & (p <= R["cap"][:100])).all()
