"""A thin wrapper around a DataFrame that knows which columns are numbers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Table:
    """Rows split into a float matrix ``X`` and an integer-coded category matrix ``C``.

    Category codes come from a shared ``levels`` list, so rows encoded with the same
    schema are always comparable. A level the schema has never seen becomes -1.
    """

    X: np.ndarray
    C: np.ndarray

    def __len__(self) -> int:
        return len(self.X)

    def take(self, idx: np.ndarray) -> Table:
        return Table(self.X[idx], self.C[idx])

    @staticmethod
    def concat(parts: list[Table]) -> Table:
        return Table(np.vstack([p.X for p in parts]), np.vstack([p.C for p in parts]))


class Schema:
    """Column types and category levels, learned once per table."""

    def __init__(self, frames: list[pd.DataFrame], columns: list[str]):
        self.columns = list(columns)
        self.num = [c for c in columns if all(pd.api.types.is_numeric_dtype(f[c]) for f in frames)]
        self.cat = [c for c in columns if c not in self.num]
        self.levels = {c: sorted(set().union(*(f[c].astype(str).unique() for f in frames))) for c in self.cat}

    def encode(self, frame: pd.DataFrame) -> Table:
        X = frame[self.num].to_numpy(float) if self.num else np.zeros((len(frame), 0))
        codes = [pd.Categorical(frame[c].astype(str), categories=self.levels[c]).codes for c in self.cat]
        C = np.column_stack(codes).astype(int) if codes else np.zeros((len(frame), 0), int)
        return Table(X, C)

    def decode(self, table: Table) -> pd.DataFrame:
        out = {c: table.X[:, j] for j, c in enumerate(self.num)}
        for j, c in enumerate(self.cat):
            out[c] = np.asarray(self.levels[c], dtype=object)[table.C[:, j]]
        return pd.DataFrame(out)[self.columns]

    def mask(self, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Boolean masks over ``num`` and ``cat`` for a list of column names."""
        return np.isin(self.num, columns), np.isin(self.cat, columns)
