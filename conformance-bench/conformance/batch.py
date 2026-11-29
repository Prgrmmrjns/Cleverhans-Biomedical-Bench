"""Collect every what-if query of a probe into ONE predict call.

The TabPFN cloud API is metered per request (about 10k tokens per predict
call, independent of the number of rows up to at least 18k rows), so an
honest benchmark has to stack all ICE rows, interaction rows, extrapolation
rows and test rows into a single call per (patient, horizon, model).
"""
from __future__ import annotations

import numpy as np


class QueryBatch:
    def __init__(self):
        self._blocks: list[tuple[str, np.ndarray, tuple]] = []

    def add(self, key: str, rows: np.ndarray, shape: tuple | None = None) -> None:
        rows = np.asarray(rows, float)
        self._blocks.append((key, rows, shape or (len(rows),)))

    def add_delta_sweep(self, key: str, X, col: int, deltas, *, clip_min=None) -> None:
        """Rows for an additive ICE sweep; result reshapes to (n, len(deltas))."""
        X = np.asarray(X, float)
        d = np.asarray(deltas, float)
        rows = np.repeat(X, len(d), axis=0)
        rows[:, col] = rows[:, col] + np.tile(d, len(X))
        if clip_min is not None:
            rows[:, col] = np.maximum(rows[:, col], clip_min)
        self.add(key, rows, (len(X), len(d)))

    @property
    def n_rows(self) -> int:
        return sum(len(b[1]) for b in self._blocks)

    def run(self, predict, max_rows: int = 18000) -> dict[str, np.ndarray]:
        """One predict call (or as few as the row cap allows); returns blocks."""
        if not self._blocks:
            return {}
        X = np.concatenate([b[1] for b in self._blocks], axis=0)
        if len(X) <= max_rows:
            out = np.asarray(predict(X), float).ravel()
        else:
            out = np.concatenate([np.asarray(predict(X[i:i + max_rows]), float).ravel()
                                  for i in range(0, len(X), max_rows)])
        res, i = {}, 0
        for key, rows, shape in self._blocks:
            res[key] = out[i:i + len(rows)].reshape(shape)
            i += len(rows)
        return res


def baseline_relative(ice: np.ndarray) -> np.ndarray:
    """Express an (n, k) sweep as change from its first column."""
    return ice - ice[:, :1]
