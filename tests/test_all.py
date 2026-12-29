import numpy as np
import pytest

from tabturing.features import describe, make_plan
from tabturing.generators import CPU_GENERATORS, find_grid, g2_splice, snap_to_grid
from tabturing.metric import auc, competition_score, table_scores
from tabturing.model import fit_predict, split_scores
from tabturing.rules import find_count_rules, mean_possible, std_possible
from tabturing.table import Schema, Table
from tabturing.toy import make_toy_table


@pytest.fixture(scope="module")
def toy():
    frame = make_toy_table(900, seed=3)
    schema = Schema([frame], list(frame.columns))
    return frame, schema, schema.encode(frame)


def test_schema_round_trip(toy):
    frame, schema, table = toy
    back = schema.decode(table)
    assert (back["site"] == frame["site"]).all()
    assert np.allclose(back["total"], frame["total"])


def test_auc():
    assert auc(np.array([2.0, 3]), np.array([0.0, 1])) == 1
    assert auc(np.array([1.0, 1]), np.array([1.0, 1])) == 0.5


def test_metric_ignores_real_rows_in_naming():
    labels = np.array(["real", "G1", "G1", "G2", "G2"])
    names = np.array([[9.0, 9], [1, 0], [1, 0], [0, 1], [0, 1]])
    scores = table_scores(labels, np.array([0.0, 1, 1, 1, 1]), names, ["G1", "G2"])
    assert scores == {"G1": (1.0, 1.0), "G2": (1.0, 1.0)}
    assert competition_score(list(scores.values())) == 1


@pytest.mark.parametrize("name", CPU_GENERATORS)
def test_generators_make_valid_rows(toy, name):
    _, _, real = toy
    fake = CPU_GENERATORS[name](real, 200, np.random.default_rng(0))
    assert fake.X.shape == (200, real.X.shape[1]) and fake.C.shape == (200, real.C.shape[1])
    assert np.isfinite(fake.X).all()
    assert (fake.X >= real.X.min(0) - 1e-9).all() and (fake.X <= real.X.max(0) + 1e-9).all()
    for j in range(real.C.shape[1]):
        assert set(fake.C[:, j]) <= set(real.C[:, j])


def test_g2_takes_each_side_from_one_real_row(toy):
    _, _, real = toy
    left = np.arange(real.X.shape[1]) < 3
    fake = g2_splice(real, 50, np.random.default_rng(0), (left, np.zeros(real.C.shape[1], bool)))
    rows = {tuple(r) for r in real.X[:, left]}
    assert all(tuple(r) in rows for r in fake.X[:, left])


def test_snap_to_grid():
    x = np.random.default_rng(0).integers(0, 400, 500) * 0.013 - 2
    step, _ = find_grid(x)
    assert step == pytest.approx(0.013, rel=1e-4)
    real = Table(x[:, None], np.zeros((500, 0), int))
    fake = Table(x[:, None] + 0.004, real.C)
    assert np.allclose(snap_to_grid(fake, real).X, real.X, atol=1e-5)


def test_mean_and_std_rules_accept_every_real_case():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 40))
        x = rng.integers(0, 15, n)
        assert mean_possible(np.array([round(x.mean(), 3)]), np.array([n]), 3)[0]
        assert std_possible(np.array([round(x.std(ddof=1), 4)]), np.array([n]), 4)[0]
    assert not mean_possible(np.array([2.51]), np.array([10]), 2)[0]


def test_rules_are_found_and_not_invented(toy):
    frame, schema, real = toy
    rules = find_count_rules(real.X, np.random.default_rng(0))
    found = {(schema.num[r.target], r.kind, schema.num[r.count], r.offset) for r in rules}
    assert ("grade_mean", "mean", "count", 0) in found
    assert all(target.startswith("grade") for target, *_ in found)


def test_features_line_up_between_references(toy):
    _, _, real = toy
    rng = np.random.default_rng(0)
    plan = make_plan(real, rng)
    a, b = real.take(np.arange(400)), real.take(np.arange(400, 900))
    x, y = describe(a, b, plan), describe(b, a, plan)
    assert x.shape[1] == y.shape[1] and np.isfinite(x).all() and np.isfinite(y).all()


def test_no_leak_between_known_and_unseen_real_rows(toy):
    """Real rows used in training and fresh real rows must look alike, or something leaks."""
    _, _, real = toy
    rng = np.random.default_rng(0)
    plan = make_plan(real.take(np.arange(600)), rng)
    known = describe(real.take(np.arange(300)), real.take(np.arange(300, 600)), plan)
    fresh = describe(real.take(np.arange(600, 900)), real.take(np.arange(300, 600)), plan)
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.model_selection import cross_val_predict

    y = np.r_[np.zeros(300), np.ones(300)]
    forest = ExtraTreesClassifier(200, min_samples_leaf=5, random_state=0)
    p = cross_val_predict(forest, np.vstack([known, fresh]), y, cv=5, method="predict_proba")[:, 1]
    assert 0.4 < auc(p[y == 1], p[y == 0]) < 0.6


def test_end_to_end(toy):
    _, _, real = toy
    rng = np.random.default_rng(0)
    known, hidden, fresh = (real.take(i) for i in np.split(np.arange(900), [400, 700]))
    fake = CPU_GENERATORS["G9"](hidden, 100, rng)
    logp = fit_predict(known, Table.concat([fresh, fake]), CPU_GENERATORS, rng, 200, trees=80, boost=False)
    synthetic, _ = split_scores(logp)
    assert auc(synthetic[200:], synthetic[:200]) > 0.9
