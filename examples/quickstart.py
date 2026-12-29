"""The whole idea on a made-up table, in about a minute and without any competition data.

    python examples/quickstart.py

1. Make a table with 2,400 real rows. 1,000 are known, 800 are hidden, 600 go into the test.
2. The "host" makes fakes from the hidden rows with six generators and mixes them into the test.
3. We only see the known real rows. We make our own copies, train on them, and score the test.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from tabturing.generators import CPU_GENERATORS, g2_splice, snap_to_grid
from tabturing.metric import competition_score, table_scores
from tabturing.model import fit_predict, split_scores
from tabturing.rules import find_count_rules
from tabturing.table import Schema, Table
from tabturing.toy import make_toy_table


def main(trees: int = 200, n_copies: int = 600) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(0)
    frame = make_toy_table(2400, seed=1)
    schema = Schema([frame], list(frame.columns))
    everything = schema.encode(frame)
    known, hidden = everything.take(np.arange(1000)), everything.take(np.arange(1000, 1800))
    test_real = everything.take(np.arange(1800, 2400))

    # G2 always cuts a table at the same columns. In the competition the cut could be read off the
    # data for most tables, so here we simply know it.
    cut = schema.mask(["a", "gross", "grade_sd", "region"])
    recipes = {**CPU_GENERATORS, "G2": partial(g2_splice, side=cut)}

    # The host's side: 60 fakes per generator, made from rows we never see.
    fakes = [snap_to_grid(make(hidden, 60, rng), hidden) for make in recipes.values()]
    test = Table.concat([test_real, *fakes])
    labels = np.r_[["real"] * len(test_real), np.repeat(list(recipes), 60)]

    # Our side: known real rows and our own copies of the recipes.
    logp = fit_predict(known, test, recipes, rng, n_copies=n_copies, trees=trees)
    synthetic, names = split_scores(logp)
    before = table_scores(labels, synthetic, names, list(recipes))

    # Exact arithmetic, found on the known real rows only.
    rules = find_count_rules(known.X, rng)
    for r in rules:
        print(
            f"rule: {schema.num[r.target]} is a {r.kind} of N = {schema.num[r.count]}"
            f"{f' {r.offset:+d}' if r.offset else ''} whole numbers "
            f"(real rows pass {r.real_pass:.1%}, shuffled {r.chance_pass:.1%})"
        )
        synthetic = synthetic + r.evidence(test.X)
    after = table_scores(labels, synthetic, names, list(recipes))

    print(f"\n{'':4}{'detection':>10}{'+ rules':>9}{'naming':>9}")
    for g in recipes:
        print(f"{g:4}{before[g][0]:10.3f}{after[g][0]:9.3f}{after[g][1]:9.3f}")
    print(
        f"\nscore without rules {competition_score(list(before.values())):.3f}, "
        f"with rules {competition_score(list(after.values())):.3f}"
    )
    return after


if __name__ == "__main__":
    main()
