"""Our own versions of the nine anonymous generators G1 to G9.

Every function has the same signature: it takes the known real rows, how many rows to make and
a random generator, and returns fake rows. The recipes were worked out by comparing the few
labelled fakes with imitations until a classifier could no longer tell them apart, see
``docs/02-generators.md``. G3, G6 and G8 are neural networks and live in ``deep.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.random import Generator
from scipy.stats import truncnorm
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .table import Table


def _uniform_between(lo: np.ndarray, hi: np.ndarray, rng: Generator) -> np.ndarray:
    """One random integer in [lo, hi) per element."""
    return (lo + rng.random(len(lo)) * (hi - lo)).astype(int)


def g1_perturb(real: Table, n: int, rng: Generator, window: float = 0.055, redraw: float = 0.18) -> Table:
    """G1: one real row, slightly disturbed.

    Each number is swapped for a real value of the same column at most ``window`` of the ranks
    away. Each category is redrawn from its column with probability ``redraw``.
    """
    rows = real.take(rng.integers(len(real), size=n))
    X, C = rows.X.copy(), rows.C.copy()
    for j in range(X.shape[1]):
        ref = np.sort(real.X[:, j])
        rank = _uniform_between(
            np.searchsorted(ref, X[:, j], "left"), np.searchsorted(ref, X[:, j], "right"), rng
        )
        shift = rng.uniform(-window, window, n) * len(ref)
        X[:, j] = ref[np.clip((rank + shift).astype(int), 0, len(ref) - 1)]
    for j in range(C.shape[1]):
        hit = rng.random(n) < redraw
        C[hit, j] = rng.choice(real.C[:, j], hit.sum())
    return Table(X, C)


def g2_splice(
    real: Table,
    n: int,
    rng: Generator,
    side: tuple[np.ndarray, np.ndarray] | None = None,
    share: float = 0.4,
) -> Table:
    """G2: two real rows cut along the columns and glued together.

    ``side`` marks the columns taken from the first row. The host uses one fixed set per table,
    holding 40% of the columns. Without ``side`` a random set of that size is used.
    """
    d, k = real.X.shape[1], real.C.shape[1]
    if side is None:
        pick = np.zeros(d + k, bool)
        pick[rng.permutation(d + k)[: max(1, round(share * (d + k)))]] = True
        side = pick[:d], pick[d:]
    a, b = (real.take(rng.integers(len(real), size=n)) for _ in range(2))
    return Table(np.where(side[0], a.X, b.X), np.where(side[1], a.C, b.C))


def g4_cart(real: Table, n: int, rng: Generator, leaf: int = 40, order: np.ndarray | None = None) -> Table:
    """G4: sequential decision trees (CART synthesis, as in the R package synthpop).

    Columns are visited one by one. A tree predicts the column from those already made, and the
    new value is a real value drawn from the leaf the fake row falls into.
    """
    d, k = real.X.shape[1], real.C.shape[1]
    order = rng.permutation(d + k) if order is None else order
    source = np.column_stack([real.X, real.C]).astype(float)
    fake = np.zeros((n, d + k))
    for step, j in enumerate(order):
        y = source[:, j]
        if step == 0:
            fake[:, j] = rng.choice(y, n)
            continue
        seen = order[:step]
        cls = DecisionTreeRegressor if j < d else DecisionTreeClassifier
        tree = cls(min_samples_leaf=min(leaf, max(2, len(y) // 5)), random_state=int(rng.integers(2**31)))
        tree.fit(source[:, seen], y)
        leaves, wanted = tree.apply(source[:, seen]), tree.apply(fake[:, seen])
        by_leaf = np.argsort(leaves, kind="stable")
        lo = np.searchsorted(leaves[by_leaf], wanted, "left")
        hi = np.searchsorted(leaves[by_leaf], wanted, "right")
        fake[:, j] = y[by_leaf[_uniform_between(lo, hi, rng)]]
    return Table(fake[:, :d], fake[:, d:].astype(int))


def g5_smote(real: Table, n: int, rng: Generator, k: int = 5) -> Table:
    """G5: SMOTE. A point on the straight line between a real row and one of its neighbours.

    Categories are picked at random from the two parents.
    """
    scale = real.X.std(0) + 1e-9
    onehot = [0.7 * (real.C[:, [j]] == np.unique(real.C[:, j])[None]) for j in range(real.C.shape[1])]
    space = np.column_stack([real.X / scale, *onehot])
    k = min(k, len(real) - 1)
    near = NearestNeighbors(n_neighbors=k + 1).fit(space).kneighbors(return_distance=False)
    i = rng.integers(len(real), size=n)
    j = near[i, rng.integers(k, size=n)]
    t = rng.random(n)[:, None]
    take_second = rng.random((n, real.C.shape[1])) < 0.5
    return Table(real.X[i] + t * (real.X[j] - real.X[i]), np.where(take_second, real.C[j], real.C[i]))


def g7_arf(real: Table, n: int, rng: Generator, trees: int = 30, leaf: int = 5, rounds: int = 10) -> Table:
    """G7: adversarial random forest (Watson et al., 2023).

    A forest learns to tell real rows from rows with independent columns, and is retrained on its
    own leaf-wise samples until it can no longer do so. Inside a leaf the columns are then
    treated as independent: truncated normals for numbers, observed shares for categories.
    """
    d = real.X.shape[1]
    source = np.column_stack([real.X, real.C]).astype(float)
    fake = np.column_stack([rng.permutation(c) for c in source.T])
    y = np.r_[np.ones(len(source)), np.zeros(len(source))]
    best, last = None, 1.0
    for _ in range(rounds):
        forest = RandomForestClassifier(
            trees, min_samples_leaf=leaf, oob_score=True, random_state=int(rng.integers(2**31))
        )
        with warnings.catch_warnings():  # with few trees, some rows have no out-of-bag vote
            warnings.simplefilter("ignore", UserWarning)
            forest.fit(np.vstack([source, fake]), y)
        if best is not None and forest.oob_score_ >= last:
            break
        best, last = forest, forest.oob_score_
        if last <= 0.5:
            break
        fake = _sample_leaves(best, source, d, len(source), rng, smooth=False)
    out = _sample_leaves(best, source, d, n, rng, smooth=True)
    # The host's G7 never leaves the range of the rows it was fitted on.
    out[:, :d] = np.clip(out[:, :d], real.X.min(0), real.X.max(0)) if d else out[:, :d]
    return Table(out[:, :d], out[:, d:].astype(int))


def _sample_leaves(
    forest: RandomForestClassifier,
    source: np.ndarray,
    d: int,
    n: int,
    rng: Generator,
    smooth: bool,
) -> np.ndarray:
    """Draw rows leaf by leaf: random tree, leaf of a random real row, independent columns."""
    leaves = forest.apply(source)
    which = rng.integers(leaves.shape[1], size=n)
    start = rng.integers(len(source), size=n)
    out = np.zeros((n, source.shape[1]))
    for t in np.unique(which):
        rows = np.flatnonzero(which == t)
        order = np.argsort(leaves[:, t], kind="stable")
        ordered = leaves[order, t]
        lo = np.searchsorted(ordered, leaves[start[rows], t], "left")
        hi = np.searchsorted(ordered, leaves[start[rows], t], "right")
        for j in range(source.shape[1]):
            x = source[order, j]
            if j >= d or not smooth:
                out[rows, j] = x[_uniform_between(lo, hi, rng)]
                continue
            s1, s2 = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(x * x)]
            size = hi - lo
            mean = (s1[hi] - s1[lo]) / size
            sd = np.sqrt(np.maximum((s2[hi] - s2[lo]) / size - mean**2, 0))
            flat = sd < 1e-7
            sd = np.where(flat, 1.0, sd)
            low = np.minimum.reduceat(np.r_[x, np.inf], np.column_stack([lo, hi]).ravel())[::2]
            high = np.maximum.reduceat(np.r_[x, -np.inf], np.column_stack([lo, hi]).ravel())[::2]
            draw = truncnorm.rvs(
                (low - mean) / sd - 1e-9, (high - mean) / sd + 1e-9, mean, sd, random_state=rng
            )
            out[rows, j] = np.where(flat, mean, draw)
    return out


def g9_mst(
    real: Table, n: int, rng: Generator, bins: int = 64, tail: float = 0.005, noise: float = 20.0
) -> Table:
    """G9: MST-style private marginals (McKenna et al., 2021).

    Numbers are cut at the 0.5% and 99.5% points and put into equal-count bins. A maximum
    spanning tree picks column pairs, their count tables get Gaussian noise, and rows are drawn
    along the tree. Inside a bin values are uniform. With this much noise most links are lost.
    This is an approximation: the second-place solution identified G9 as TabularARGN.
    """
    d = real.X.shape[1]
    codes, edges, sizes = [], [], []
    for j in range(d):
        q = np.r_[tail, np.linspace(0, 1, bins + 1)[1:-1], 1 - tail]
        e = np.unique(np.quantile(real.X[:, j], q))
        e = e if len(e) > 1 else np.r_[e, e]
        edges.append(e)
        sizes.append(len(e) - 1)
        codes.append(np.clip(np.searchsorted(e, real.X[:, j], "right") - 1, 0, len(e) - 2))
    for j in range(real.C.shape[1]):
        codes.append(real.C[:, j])
        sizes.append(int(real.C[:, j].max()) + 1)
    p, m = len(codes), len(real)
    marginal = [np.bincount(c, minlength=s) / m for c, s in zip(codes, sizes)]

    def joint(a: int, b: int) -> np.ndarray:
        flat = np.bincount(codes[a] * sizes[b] + codes[b], minlength=sizes[a] * sizes[b])
        return flat.reshape(sizes[a], sizes[b]).astype(float)

    weight = np.full((p, p), -np.inf)
    for a in range(p):
        for b in range(a):
            gap = np.abs(joint(a, b) - m * np.outer(marginal[a], marginal[b])).sum()
            weight[a, b] = weight[b, a] = gap + rng.gumbel() * 2 * noise
    done = [int(rng.integers(p))]
    fake = np.zeros((p, n), int)
    fake[done[0]] = rng.choice(sizes[done[0]], n, p=marginal[done[0]])
    while len(done) < p:
        rest = [b for b in range(p) if b not in done]
        a, b = max(((a, b) for a in done for b in rest), key=lambda e: weight[e])
        done.append(b)
        table = np.maximum(joint(a, b) + rng.normal(0, noise, (sizes[a], sizes[b])), 0) + 1e-6
        for _ in range(12):  # keep both marginals right
            table *= (marginal[a] / np.maximum(table.sum(1), 1e-12))[:, None]
            table *= marginal[b] / np.maximum(table.sum(0), 1e-12)
        cdf = np.cumsum(table / np.maximum(table.sum(1, keepdims=True), 1e-300), 1)
        fake[b] = np.minimum((rng.random(n)[:, None] > cdf[fake[a]]).sum(1), sizes[b] - 1)
    X = np.zeros((n, d))
    for j, e in enumerate(edges):
        X[:, j] = e[fake[j]] + (e[fake[j] + 1] - e[fake[j]]) * rng.random(n)
    return Table(X, fake[d:].T.reshape(n, -1))


#: Generators that need nothing but NumPy and scikit-learn.
CPU_GENERATORS = {
    "G1": g1_perturb,
    "G2": g2_splice,
    "G4": g4_cart,
    "G5": g5_smote,
    "G7": g7_arf,
    "G9": g9_mst,
}


def snap_to_grid(fake: Table, real: Table, share: float = 0.995) -> Table:
    """Round fake numbers the way the column is rounded.

    If (nearly) all real values of a column sit on a regular grid, fakes are moved to that grid.
    Without this step a detector learns "has too many decimals", which the host's rows never show.
    """
    X = fake.X.copy()
    for j in range(X.shape[1]):
        grid = find_grid(real.X[:, j], share)
        if grid is not None:
            step, start = grid
            X[:, j] = np.round(start + np.round((X[:, j] - start) / step) * step, 6)
    return Table(X, fake.C)


def find_grid(x: np.ndarray, share: float = 0.995) -> tuple[float, float] | None:
    """Step and start of the coarsest regular grid that holds ``share`` of the values."""
    u = np.unique(np.round(x, 6))
    if len(u) < 3:
        return None
    gaps = np.diff(u)
    gaps = gaps[gaps > 2e-5]
    if not len(gaps):
        return None
    start = float(np.sort(x)[len(x) // 2])
    for raw in np.unique(np.round(np.quantile(gaps, [0, 0.01, 0.02, 0.05]), 6)):
        step = float(raw)
        for _ in range(4):  # refine the step on the values that already fit
            k = np.round((x - start) / step)
            fit = np.abs(x - start - k * step) < 0.2 * step
            if fit.sum() < 3 or not np.abs(k[fit]).any():
                break
            step = float((k[fit] @ (x[fit] - start)) / (k[fit] @ k[fit]))
        off = np.abs(x - start - np.round((x - start) / step) * step)
        if step > 2e-5 and (off < 2.5e-6).mean() >= share:
            return step, start
    return None
