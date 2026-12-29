"""A made-up table with the kinds of structure found in real ones. No competition data."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_toy_table(n: int, seed: int = 0) -> pd.DataFrame:
    """An imaginary list of warehouse batches.

    It has a tight link (total ~ a + b), a border (net never exceeds gross), a mean and a
    standard deviation of a visible number of whole numbers, and two related categories.
    """
    rng = np.random.default_rng(seed)
    size = rng.normal(0, 1, n)
    count = 4 + rng.poisson(14, n)
    a = np.round(np.exp(3 + 0.5 * size + rng.normal(0, 0.25, n)), 2)
    b = np.round(np.exp(2.4 + 0.3 * size + rng.normal(0, 0.4, n)), 2)
    total = np.round(1.07 * a + 0.98 * b + rng.normal(0, 0.05, n), 2)
    gross = np.round(total * rng.uniform(1.1, 1.8, n), 1)
    net = np.round(gross * rng.beta(6, 1.5, n), 1)
    level = np.clip(6 + 1.5 * size, 1, 14)
    grades = [rng.poisson(m, c) for m, c in zip(level, count)]
    region = rng.choice(list("NESW"), n, p=[0.4, 0.3, 0.2, 0.1])
    offset = pd.Series(region).map(dict(N=0, E=2, S=4, W=6)).to_numpy()
    site = np.char.add("s", (offset + rng.choice(4, n, p=[0.5, 0.3, 0.15, 0.05])).astype(str))
    return pd.DataFrame(
        {
            "count": count.astype(float),
            "a": a,
            "b": b,
            "total": total,
            "gross": gross,
            "net": net,
            "grade_mean": [round(float(g.mean()), 3) for g in grades],
            "grade_sd": [round(float(g.std(ddof=1)), 4) for g in grades],
            "region": region,
            "site": site,
        }
    )
