"""Clues that tell a row apart from the real rows of its table.

All clues compare a row with a set of *reference* rows, which are real. The reference must never
hold the row itself or a source row of a fake, or the class leaks. ``model.py`` takes care of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.stats import norm

from .table import Table

GROUPS = ("values", "links", "borders", "categories")


@dataclass
class Plan:
    """Which links and borders to look at. Chosen once per fold, so columns always line up."""

    scale: np.ndarray
    links: list[tuple[tuple[int, ...], int]]
    pairs: list[tuple[int, int]]
    triples: list[tuple[int, int, int]]


def make_plan(real: Table, rng: np.random.Generator, max_links: int = 12, max_pairs: int = 12) -> Plan:
    """Search the real rows for tight links and for sharp borders."""
    X = real.X
    d = X.shape[1]
    iqr = np.subtract(*np.percentile(X, [75, 25], axis=0)) if d else np.zeros(0)
    scale = np.maximum(np.maximum(iqr, 0.05 * X.std(0)), 1e-3)
    usable = [j for j in range(d) if len(np.unique(X[:, j])) >= 12]
    return Plan(
        scale,
        _find_links(X / scale, usable, rng, max_links),
        _find_borders(X / scale, usable, rng, max_pairs),
        [tuple(t) for t in _some_triples(usable, rng)],
    )


def _some_triples(usable: list[int], rng: np.random.Generator, most: int = 30) -> list:
    triples = list(combinations(usable, 3))
    return [triples[i] for i in rng.permutation(len(triples))[:most]]


def _find_links(
    Z: np.ndarray, usable: list[int], rng: np.random.Generator, most: int
) -> list[tuple[tuple[int, ...], int]]:
    """For every number, greedily pick up to three others that pin it down locally."""
    if len(usable) < 2:
        return []
    probe = rng.permutation(len(Z))[:250]
    found = []
    for y in usable:
        chosen: tuple[int, ...] = ()
        best = np.inf
        for _ in range(3):
            trials = []
            for x in usable:
                if x == y or x in chosen:
                    continue
                error = _local_fit(Z, Z[probe], (*chosen, x), y, skip_self=True)[0]
                trials.append((np.median(error), x))
            if not trials:
                break
            score, x = min(trials)
            if score > 0.7 * best:
                break
            best, chosen = score, (*chosen, x)
            found.append((score, chosen, y))
    found.sort(key=lambda f: f[0])
    return [(inputs, y) for _, inputs, y in found[:most]]


def _local_fit(
    ref: np.ndarray, rows: np.ndarray, inputs: tuple[int, ...], y: int, skip_self: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a straight line on the nearest reference rows and return the miss and the local noise."""
    cols, m = list(inputs), len(inputs) + 1
    k = min(12 if len(cols) < 3 else 16, len(ref) - 1)
    near = cKDTree(ref[:, cols]).query(rows[:, cols], k + skip_self)[1][:, int(skip_self) :]
    dx = ref[near][:, :, cols] - rows[:, None, cols]
    design = np.concatenate([np.ones((len(rows), k, 1)), dx], 2)
    target = ref[near, y]
    gram = design.transpose(0, 2, 1) @ design
    ridge = 1e-6 * (dx**2).mean((1, 2)) + 1e-9
    gram[:, range(m), range(m)] += ridge[:, None]
    beta = np.linalg.solve(gram, design.transpose(0, 2, 1) @ target[..., None])
    rest = target - (design @ beta)[..., 0]
    noise = np.sqrt((rest**2).sum(1) / max(k - m, 1))
    return np.abs(beta[:, 0, 0] - rows[:, y]), noise


def _hull(points: np.ndarray) -> np.ndarray | None:
    try:
        return ConvexHull(points).equations
    except (QhullError, ValueError):
        return None


def _outside(planes: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Signed distance to the hull: positive outside, negative inside."""
    return (rows @ planes[:, :-1].T + planes[:, -1]).max(1)


def _find_borders(
    Z: np.ndarray, usable: list[int], rng: np.random.Generator, most: int
) -> list[tuple[int, int]]:
    """Column pairs whose real rows fill much less space than shuffled columns would."""
    found = []
    for i, j in combinations(usable, 2):
        planes = _hull(Z[:, [i, j]])
        if planes is None:
            continue
        shuffled = np.column_stack([Z[:, i], rng.permutation(Z[:, j])])
        found.append(((_outside(planes, shuffled) > 1e-3).mean(), i, j))
    found.sort(key=lambda f: -f[0])
    return [(i, j) for share, i, j in found[:most] if share > 0]


def describe(rows: Table, ref: Table, plan: Plan, groups: tuple[str, ...] = GROUPS) -> np.ndarray:
    """Feature matrix of ``rows`` against the reference rows ``ref``."""
    out: list[np.ndarray] = [rows.X, rows.C]
    if "values" in groups:
        out += _value_clues(rows.X, ref.X)
    if "links" in groups and plan.links:
        Z, R = rows.X / plan.scale, ref.X / plan.scale
        miss, ratio = [], []
        for inputs, y in plan.links:
            error, noise = _local_fit(R, Z, inputs, y)
            miss.append(np.log(error + 1e-4))
            ratio.append(np.log(error / (noise + 1e-4) + 1e-2))
        miss, ratio = np.column_stack(miss), np.column_stack(ratio)
        out += [miss, ratio, miss.mean(1), ratio.mean(1), ratio.max(1)]
    if "borders" in groups:
        out += _border_clues(rows.X / plan.scale, ref.X / plan.scale, plan)
    if "categories" in groups and ref.C.shape[1]:
        out += _category_clues(rows.C, ref.C)
    return np.column_stack(out).astype(np.float32)


def _value_clues(X: np.ndarray, R: np.ndarray) -> list[np.ndarray]:
    """Per number: rank, was this exact value seen before and how often, is it out of range."""
    out, beyond = [], np.zeros(len(X))
    for j in range(X.shape[1]):
        ref = np.sort(R[:, j])
        lo = np.searchsorted(ref, X[:, j] - 2e-6, "left")
        hi = np.searchsorted(ref, X[:, j] + 2e-6, "right")
        score = norm.ppf(np.clip((lo + hi) / 2 / len(ref), 0.0015, 0.9985))
        out += [score, np.log1p(hi - lo)]
        beyond += (hi == 0) | (lo == len(ref))
    if out:
        scores = np.column_stack(out[::2])
        out += [beyond, np.column_stack(out[1::2]).mean(1), np.abs(scores).mean(1)]
    return out


def _border_clues(Z: np.ndarray, R: np.ndarray, plan: Plan) -> list[np.ndarray]:
    """How far a row sticks out of the convex hull of the real rows, in 2 and 3 columns."""
    squash = lambda v: np.sign(v) * np.log1p(1e3 * np.abs(v))  # noqa: E731
    out = []
    for sets in (plan.pairs, plan.triples):
        dist = []
        for cols in sets:
            planes = _hull(R[:, list(cols)])
            if planes is not None:
                dist.append(_outside(planes, Z[:, list(cols)]))
            else:
                dist.append(np.zeros(len(Z)))
        if dist:
            D = np.column_stack(dist)
            if sets is plan.pairs:
                out.append(squash(D))
            out += [squash(D.max(1)), (D > 1e-3).sum(1)]
    return out


def _category_clues(C: np.ndarray, R: np.ndarray) -> list[np.ndarray]:
    """How common single categories, pairs and whole combinations are among the real rows."""

    def frequency(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        keys, count = np.unique(b, return_counts=True)
        at = np.clip(np.searchsorted(keys, a), 0, len(keys) - 1)
        return np.log1p(np.where(keys[at] == a, count[at], 0))

    base = int(max(C.max(), R.max())) + 2
    k = C.shape[1]
    out = [frequency(C[:, j], R[:, j]) for j in range(k)]
    pairs = [
        frequency((C[:, i] + 1) * base + C[:, j] + 1, (R[:, i] + 1) * base + R[:, j] + 1)
        for i, j in combinations(range(k), 2)
    ]
    if pairs:
        P = np.column_stack(pairs)
        out += [P.min(1), P.mean(1), (P == 0).sum(1)]
    # Largest number of categories shared with any single real row.
    same = np.zeros(len(C))
    for a in range(0, len(C), 512):
        same[a : a + 512] = (C[a : a + 512, None] == R[None]).sum(2).max(1)
    return [*out, same]
