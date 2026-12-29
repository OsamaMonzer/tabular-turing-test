"""Which recipe explains which anonymous generator?

For every labelled (table, generator) pair, make copies with each of our recipes and train a
classifier to tell the host's 50 labelled rows from the copies. An AUC near 0.5 means "cannot
tell them apart", so the recipe fits. Averaged over tables this gives a 9 x 9 matrix that should
be lowest on its diagonal.
"""

from __future__ import annotations

import argparse
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold

from tabturing.competition import GENERATORS, TABLES, deep_pools, load_case, recipes_for
from tabturing.features import describe, make_plan
from tabturing.generators import snap_to_grid
from tabturing.metric import auc
from tabturing.table import Table


def run_table(name: str, args: argparse.Namespace) -> list[dict]:
    case = load_case(args.data, name)
    if not len(case.labelled):
        return []
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    recipes, pools = recipes_for(case, args.g2), deep_pools(case, args.cache, args.pool)
    out = []
    # Copies are made from one half of the real rows and described against the other half.
    a, b = np.array_split(rng.permutation(len(case.real)), 2)
    source, ref = case.real.take(a), case.real.take(b)
    plan = make_plan(case.real, rng)
    for ours in GENERATORS:
        if ours in recipes:
            copies = recipes[ours](source, args.copies, rng)
        elif ours in pools:
            copies = pools[ours].take(rng.permutation(len(pools[ours]))[: args.copies])
        else:
            continue
        copies = snap_to_grid(copies, case.real)
        for theirs in np.unique(case.labels):
            host = case.labelled.take(np.flatnonzero(case.labels == theirs))
            X = describe(Table.concat([host, copies]), ref, plan)
            y = np.r_[np.ones(len(host)), np.zeros(len(copies))]
            p = np.zeros(len(y))
            for r in range(args.repeats):
                split = StratifiedKFold(5, shuffle=True, random_state=r)
                for fit, held in split.split(X, y):
                    model = ExtraTreesClassifier(
                        200, min_samples_leaf=3, class_weight="balanced", random_state=r
                    ).fit(X[fit], y[fit])
                    p[held] += model.predict_proba(X[held])[:, 1]
            out.append(
                {"table": name, "host": str(theirs), "recipe": ours,
                 "auc": auc(p[y == 1], p[y == 0])}
            )  # fmt: skip
    print(name, flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--g2", type=Path, default=Path("configs/g2_columns.json"))
    p.add_argument("--tables", nargs="*", default=TABLES)
    p.add_argument("--copies", type=int, default=400)
    p.add_argument("--pool", type=int, default=2000)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results/identification.json"))
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(run_table, args.tables, [args] * len(args.tables)) for r in part]
    args.out.write_text(json.dumps(rows, indent=1))
    print("host rows (down) against our recipes (across), mean AUC, 0.5 = identical")
    print("      " + "  ".join(GENERATORS))
    for g in GENERATORS:
        cells = [[r["auc"] for r in rows if r["host"] == g and r["recipe"] == h] for h in GENERATORS]
        print(g, "  ".join(f"{np.mean(c):.2f}" if c else "  - " for c in cells))


if __name__ == "__main__":
    main()
