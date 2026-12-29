"""Run the compact version on the competition tables, on a CPU.

    python scripts/run_competition.py --data <folder with train/ and test/> --cache .cache

Scores the labelled fakes of the training files, which are used for nothing else, and can write
a submission file. ``--groups`` switches clue groups off for the ablation.
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from tabturing.competition import GENERATORS, TABLES, deep_pools, load_case, recipes_for
from tabturing.features import GROUPS
from tabturing.generators import snap_to_grid
from tabturing.metric import auc
from tabturing.model import fit_predict, split_scores
from tabturing.table import Table


def run_table(name: str, args: argparse.Namespace) -> tuple[list[dict], pd.DataFrame | None]:
    start = time.time()
    case = load_case(args.data, name)
    if not len(case.labelled) and not args.submission:
        return [], None
    rng = np.random.default_rng(zlib.crc32(name.encode()) + args.seed)
    recipes = recipes_for(case, args.g2)
    pools = deep_pools(case, args.cache, args.pool)
    names = [*recipes, *pools]
    fold = rng.permutation(len(case.real)) % args.folds
    pairs = {g: [] for g in np.unique(case.labels)}
    test_logp = 0.0
    for k in range(args.folds):
        known, held = case.real.take(np.flatnonzero(fold != k)), case.real.take(np.flatnonzero(fold == k))
        # Copies of the *other* generators, needed to score naming. They come from held-out real
        # rows, and from a part of the neural pools that is never trained on.
        cut = {g: len(p) * 3 // 4 for g, p in pools.items()}
        extra = [recipes[g](held, 100, rng) for g in recipes]
        extra += [p.take(cut[g] + rng.integers(len(p) - cut[g], size=100)) for g, p in pools.items()]
        extra = [snap_to_grid(e, case.real) for e in extra]
        blocks = [held, case.labelled, *extra] + ([case.test] if args.submission else [])
        logp = fit_predict(
            known, Table.concat(blocks), recipes, rng, args.copies,
            {g: p.take(np.arange(cut[g])) for g, p in pools.items()},
            tuple(args.groups), args.trees, not args.no_boost,
        )  # fmt: skip
        at = np.cumsum([0, *map(len, blocks)])
        part = [logp[a:b] for a, b in zip(at, at[1:])]
        detect_real = split_scores(part[0])[0]
        detect, naming = split_scores(part[1])
        for g in pairs:
            own, j = case.labels == g, names.index(g) if g in names else None
            row = [auc(detect[own], detect_real), np.nan]
            if j is not None:
                others = [split_scores(p)[1][:, j] for i, p in enumerate(part[2 : 2 + len(names)]) if i != j]
                row[1] = auc(naming[own, j], np.concatenate(others))
            pairs[g].append(row)
        if args.submission:
            test_logp = test_logp + part[-1] / args.folds
    rows = [
        {"table": name, "generator": g, "detection": float(d), "naming": float(m)}
        for g, v in pairs.items()
        for d, m in [np.mean(v, 0)]
    ]
    sub = None
    if args.submission:
        detect, naming = split_scores(test_logp)
        sub = pd.DataFrame({"row_id": case.test_ids, "synthetic": detect})
        for g in GENERATORS:
            sub[g] = naming[:, names.index(g)] if g in names else -20.0
    print(name, *(f"{r['generator']} {r['detection']:.3f}/{r['naming']:.3f}" for r in rows),
          f"{time.time() - start:.0f}s", flush=True)  # fmt: skip
    return rows, sub


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, help="folder for the neural copies; leave out to skip them")
    p.add_argument("--g2", type=Path, default=Path("configs/g2_columns.json"))
    p.add_argument("--tables", nargs="*", default=TABLES)
    p.add_argument("--groups", nargs="*", default=list(GROUPS), choices=GROUPS)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--copies", type=int, default=600, help="copies per generator and fold")
    p.add_argument("--pool", type=int, default=2000, help="rows per neural generator")
    p.add_argument("--trees", type=int, default=200)
    p.add_argument("--no-boost", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, help="JSON file with the scores per pair")
    p.add_argument("--submission", type=Path, help="CSV file for Kaggle")
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        done = list(pool.map(run_table, args.tables, [args] * len(args.tables)))
    rows = [r for part, _ in done for r in part]
    if rows:
        d = np.mean([r["detection"] for r in rows])
        m = np.nanmean([r["naming"] for r in rows])
        print(f"{len(rows)} labelled pairs: detection {d:.4f}, naming {m:.4f}, mean {(d + m) / 2:.4f}")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rows, indent=1))
    if args.submission:
        pd.concat([s for _, s in done]).to_csv(args.submission, index=False)


if __name__ == "__main__":
    main()
