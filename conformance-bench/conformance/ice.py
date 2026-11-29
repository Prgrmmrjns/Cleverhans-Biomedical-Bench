"""ICE (individual conditional expectation) sweeps over a probe feature."""
from __future__ import annotations

import numpy as np


def ice_sweep(predict, X, col: int, grid, *, batch: int | None = None,
              baseline_at_first: bool = True) -> np.ndarray:
    """Predict for every row x every probe value.

    predict: callable (n, d) -> (n,)
    X: (n, d) context rows, untouched except for column `col`
    grid: probe values in the feature's own units
    Returns (n, len(grid)); if baseline_at_first, each row is expressed as a
    change relative to its prediction at grid[0].
    """
    X = np.asarray(X, float)
    g = np.asarray(grid, float)
    n, k = len(X), len(g)
    rows = np.repeat(X, k, axis=0)
    rows[:, col] = np.tile(g, n)
    if batch is None:
        out = np.asarray(predict(rows), float)
    else:
        parts = [np.asarray(predict(rows[i:i + batch]), float) for i in range(0, len(rows), batch)]
        out = np.concatenate(parts)
    ice = out.reshape(n, k)
    return ice - ice[:, :1] if baseline_at_first else ice


def ice_delta_sweep(predict, X, col: int, deltas, *, batch: int | None = None,
                    clip_min: float | None = None) -> np.ndarray:
    """Like ice_sweep, but the probe is ADDED to each row's observed value.

    This is the right semantics for 'what if a bolus of u units were given
    now': the patient's existing insulin on board stays, the probe adds to it.
    deltas[0] should be 0 (the factual row), giving a per-row baseline.
    """
    X = np.asarray(X, float)
    d = np.asarray(deltas, float)
    n, k = len(X), len(d)
    rows = np.repeat(X, k, axis=0)
    rows[:, col] = rows[:, col] + np.tile(d, n)
    if clip_min is not None:
        rows[:, col] = np.maximum(rows[:, col], clip_min)
    if batch is None:
        out = np.asarray(predict(rows), float)
    else:
        out = np.concatenate([np.asarray(predict(rows[i:i + batch]), float)
                              for i in range(0, len(rows), batch)])
    ice = out.reshape(n, k)
    return ice - ice[:, :1]


def pin(X, col: int, value: float) -> np.ndarray:
    Z = np.asarray(X, float).copy()
    Z[:, col] = value
    return Z


def grid_linear(lo: float, hi: float, n: int = 11) -> np.ndarray:
    return np.linspace(float(lo), float(hi), int(n))


def grid_extrapolation(hi: float, mults=(1.0, 1.5, 2.0)) -> np.ndarray:
    return np.array([0.0, *[hi * m for m in mults]], float)
