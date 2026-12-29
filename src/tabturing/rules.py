"""Exact arithmetic that real rows obey and fakes break.

A mean of N whole numbers can only take the values k/N. So if a table holds both N and the mean,
rounded to a few decimals, most (N, mean) combinations are impossible. Psychologists know this as
the GRIM test. A generator that draws or copies the two cells independently breaks the rule in
most rows. The same holds for standard deviations of whole numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def mean_possible(value: np.ndarray, count: np.ndarray, decimals: int) -> np.ndarray:
    """Can ``value`` be the mean of ``count`` whole numbers, rounded to ``decimals``?"""
    count = np.asarray(count, float)
    unit = 10.0**-decimals
    nearest = np.round(value * count) / np.maximum(count, 1)
    return (count >= 1) & (np.abs(nearest - value) <= unit / 2 * (1 + 1e-6))


def std_possible(value: np.ndarray, count: np.ndarray, decimals: int) -> np.ndarray:
    """Can ``value`` be the sample standard deviation of ``count`` whole numbers?

    N(N-1)s^2 = N*sum(x^2) - sum(x)^2 is a whole number, so the interval that rounds to
    ``value`` must contain one.
    """
    count = np.asarray(count, float)
    unit = 10.0**-decimals
    factor = count * (count - 1)
    low = factor * np.maximum(value - unit / 2, 0) ** 2
    high = factor * (value + unit / 2) ** 2
    return (count >= 2) & (np.floor(high + 1e-9) >= low - 1e-9)


TESTS = {"mean": mean_possible, "std": std_possible}


@dataclass(frozen=True)
class CountRule:
    """Column ``target`` is a ``kind`` of N = column ``count`` + ``offset`` whole numbers."""

    target: int
    count: int
    offset: int
    kind: str
    decimals: int
    real_pass: float
    chance_pass: float

    def holds(self, X: np.ndarray) -> np.ndarray:
        N = X[:, self.count] + self.offset
        return TESTS[self.kind](X[:, self.target], N, self.decimals)

    def evidence(self, X: np.ndarray) -> np.ndarray:
        """log P(outcome | fake) - log P(outcome | real), one number per row.

        A broken rule is strong evidence for a fake. A kept rule says little, because fakes that
        copy both cells from one real row keep it too.
        """
        ok = self.holds(X)
        kept = np.log(self.chance_pass / self.real_pass)
        broken = np.log((1 - self.chance_pass) / (1 - self.real_pass))
        return np.where(ok, kept, broken)


def decimals_of(x: np.ndarray, most: int = 6) -> int:
    """Number of decimals a column is rounded to."""
    for k in range(most):
        if np.abs(x - np.round(x, k)).max() < 1e-9:
            return k
    return most


def find_count_rules(
    X: np.ndarray, rng: np.random.Generator, offsets: range = range(-3, 9), gap: float = 0.25
) -> list[CountRule]:
    """Search known real rows for count rules.

    A rule counts only if real rows pass almost always *and* pass far less often once the count
    column is shuffled. The second test is what separates a rule from a coincidence.
    """
    d = X.shape[1]
    decimals = [decimals_of(X[:, j]) for j in range(d)]
    counts = [j for j in range(d) if decimals[j] == 0 and len(np.unique(X[:, j])) > 5]
    rules = []
    for y in range(d):
        if decimals[y] == 0:
            continue
        best = None
        for z in counts:
            for offset in offsets:
                N = X[:, z] + offset
                if (N < 2).mean() > 0.01:
                    continue
                for kind, test in TESTS.items():
                    real = test(X[:, y], N, decimals[y]).mean()
                    if real < 0.98:
                        continue
                    chance = test(X[:, y], rng.permutation(N), decimals[y]).mean()
                    if real - chance < gap or (best and real - chance <= best.real_pass - best.chance_pass):
                        continue
                    n = len(X)
                    best = CountRule(
                        y, z, offset, kind, decimals[y],
                        (real * n + 1) / (n + 2), (chance * n + 1) / (n + 2),
                    )  # fmt: skip
        if best:
            rules.append(best)
    return rules
