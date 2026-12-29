"""The competition metric: average AUC over (table, generator) pairs."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that a positive row scores higher than a negative one (ties count half)."""
    n, m = len(positive), len(negative)
    if n == 0 or m == 0:
        raise ValueError("AUC needs at least one positive and one negative row")
    ranks = rankdata(np.r_[positive, negative])
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * m))


def table_scores(
    labels: np.ndarray, synthetic: np.ndarray, names: np.ndarray, classes: list[str]
) -> dict[str, tuple[float, float]]:
    """Detection and naming AUC of every generator present in one table.

    Detection compares a generator's rows with the real rows. Naming compares them with the
    rows of the *other* generators, so real rows play no part in it.
    """
    labels = np.asarray(labels)
    out = {}
    for j, g in enumerate(classes):
        own = labels == g
        if not own.any():
            continue
        others = (labels != g) & (labels != "real")
        naming = auc(names[own, j], names[others, j]) if others.any() else float("nan")
        out[g] = (auc(synthetic[own], synthetic[labels == "real"]), naming)
    return out


def competition_score(pairs: list[tuple[float, float]]) -> float:
    """0.5 x mean detection AUC + 0.5 x mean naming AUC."""
    a = np.asarray(pairs, float)
    return float(0.5 * np.nanmean(a[:, 0]) + 0.5 * np.nanmean(a[:, 1]))
