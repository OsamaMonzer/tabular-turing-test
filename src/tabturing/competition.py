"""Load the competition tables. The data itself is not part of this repository."""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from .generators import CPU_GENERATORS, g2_splice
from .table import Schema, Table

GENERATORS = [f"G{i}" for i in range(1, 10)]
TABLES = [f"T{i:02d}" for i in range(1, 39)]


@dataclass
class Case:
    """One competition table."""

    name: str
    schema: Schema
    real: Table
    labelled: Table
    labels: np.ndarray
    test: Table
    test_ids: np.ndarray


def load_case(data: Path, name: str) -> Case:
    options = {"keep_default_na": False, "dtype": {"row_id": str}}
    train = pd.read_csv(data / "train" / f"{name}.csv", **options)
    test = pd.read_csv(data / "test" / f"{name}.csv", **options)
    schema = Schema([train, test], [c for c in test.columns if c != "row_id"])
    is_real = (train["label"] == "real").to_numpy()
    return Case(
        name,
        schema,
        schema.encode(train[is_real]),
        schema.encode(train[~is_real]),
        train.loc[~is_real, "label"].to_numpy(str),
        schema.encode(test),
        test["row_id"].to_numpy(str),
    )


def recipes_for(case: Case, g2_columns: Path | None) -> dict:
    """The CPU recipes, with G2's fixed column set where we know it."""
    recipes = dict(CPU_GENERATORS)
    if g2_columns is not None:
        known = json.loads(Path(g2_columns).read_text()).get(case.name)
        if known:
            recipes["G2"] = partial(g2_splice, side=case.schema.mask(known["columns"]))
    return recipes


def deep_pools(case: Case, cache: Path | None, n: int, max_rows: int = 3000) -> dict[str, Table]:
    """Copies from the three neural generators, made once per table and kept in ``cache``.

    Empty if PyTorch or ctgan is not installed: the model then knows six generators, not nine.
    """
    if cache is None:
        return {}
    pools = {}
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("G3", "G6", "G8"):
        file = cache / f"{case.name}_{name}.npz"
        if not file.exists():
            from .deep import DEEP_GENERATORS

            rng = np.random.default_rng(zlib.crc32(f"{case.name}{name}".encode()))
            rows = rng.permutation(len(case.real))[:max_rows]
            made = DEEP_GENERATORS[name](case.real.take(rows), n, rng)
            np.savez_compressed(file, X=made.X, C=made.C)
        with np.load(file) as f:
            pools[name] = Table(f["X"], f["C"])
    return pools
