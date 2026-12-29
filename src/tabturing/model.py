"""One small model per table, trained on real rows and our own copies of the generators."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

from .features import GROUPS, describe, make_plan
from .generators import snap_to_grid
from .table import Table

Recipe = Callable[[Table, int, np.random.Generator], Table]


def fit_predict(
    real: Table,
    rows: Table,
    recipes: Mapping[str, Recipe],
    rng: np.random.Generator,
    n_copies: int = 600,
    pools: Mapping[str, Table] | None = None,
    groups: tuple[str, ...] = GROUPS,
    trees: int = 300,
    boost: bool = True,
) -> np.ndarray:
    """Log probabilities of [real, G1, ..., Gk] for ``rows``.

    The known real rows are split into halves A and B. Copies made from A are described against
    B and the other way round, and so are the real rows of A and B. That way a copy never meets
    its own source row, exactly like the host's fakes, whose sources are not in our files.

    ``pools`` holds ready-made copies for generators that are too slow to refit (the neural ones).
    """
    pools = pools or {}
    plan = make_plan(real, rng)
    halves = np.array_split(rng.permutation(len(real)), 2)
    names = [*recipes, *pools]
    X, y, Q = [], [], []
    for own, other in (halves, halves[::-1]):
        source, ref = real.take(own), real.take(other)
        parts = [source]
        for name in names:
            if name in recipes:
                copy = recipes[name](source, n_copies // 2, rng)
            else:
                pool = pools[name]
                copy = pool.take(rng.integers(len(pool), size=n_copies // 2))
            parts.append(snap_to_grid(copy, real))
        X.append(describe(Table.concat(parts), ref, plan, groups))
        y.append(np.repeat(np.arange(len(parts)), [len(p) for p in parts]))
        Q.append(describe(rows, ref, plan, groups))
    X, y = np.vstack(X), np.concatenate(y)
    # Real rows get as much weight as all fakes together, every generator the same.
    share = np.bincount(y).astype(float)
    weight = np.where(y == 0, 0.5 / share[0], 0.5 / (len(names) * share[y])) * len(y)

    seed = int(rng.integers(2**31))
    models = [ExtraTreesClassifier(trees, min_samples_leaf=3, max_features=0.3, random_state=seed, n_jobs=1)]
    if boost:
        models.append(
            HistGradientBoostingClassifier(
                max_iter=80,
                learning_rate=0.08,
                max_leaf_nodes=15,
                l2_regularization=5.0,
                max_features=0.3,
                early_stopping=False,
                random_state=seed,
            )  # fmt: skip
        )
    total = 0.0
    for model in models:
        model.fit(X, y, sample_weight=weight)
        for q in Q:  # both reference halves, averaged
            total = total + np.log(np.clip(model.predict_proba(q), 1e-5, 1))
    return total / (len(models) * len(Q))


def split_scores(logp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn log probabilities into the two things that are scored.

    Detection: log odds of fake against real. Naming: odds of one generator against the other
    generators, with the real class taken out.
    """
    fake = np.logaddexp.reduce(logp[:, 1:], 1)
    share = np.exp(logp[:, 1:] - fake[:, None])
    return fake - logp[:, 0], np.log(share + 1e-9) - np.log(1 - share + 1e-9)
