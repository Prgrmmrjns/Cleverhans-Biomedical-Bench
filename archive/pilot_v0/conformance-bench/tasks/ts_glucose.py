"""Time-series framing of the T1D task, for forecasting foundation models.

The tabular tasks ask "given CGM, insulin on board and carbs on board, what is
the glucose change at the horizon". A forecasting model instead gets the recent
CGM history plus past and FUTURE covariates, and the what-if is applied to the
future covariate path: a bolus of u units given now raises the future insulin
on board by u * remaining(lag) at every step of the horizon.

Covariates here are current-time IOB and COB (not the horizon-shifted features
of tasks/t1d.py), because the forecaster is given the whole future path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from conformance import physiology as P
from tasks.t1d import STEP_MIN, _interp_short_gaps, _raw_path

INSULIN_WINDOW_MIN = 12 * 60
CARB_WINDOW_MIN = 48 * 60


@dataclass
class Series:
    pid: str
    cgm: np.ndarray
    iob: np.ndarray
    cob: np.ndarray
    tdd_u: float
    cut: int          # first test index


def _conv(events: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Causal convolution of impulse events with a decay kernel."""
    out = np.zeros(len(events), float)
    for j in np.flatnonzero(events > 0):
        k = min(len(weights), len(events) - j)
        out[j:j + k] += events[j] * weights[:k]
    return out


def load_series(root: str, key: str, test_frac: float = 0.2) -> Series:
    df = pd.read_parquet(_raw_path(root, key)).sort_values("ts").reset_index(drop=True)
    cgm = df["cgm"].to_numpy(float)
    bolus = np.nan_to_num(df["bolus"].to_numpy(float))
    basal = np.nan_to_num(df.get("basal", pd.Series(np.zeros(len(df)))).to_numpy(float))
    carb = np.nan_to_num(df["carb"].to_numpy(float))
    n = len(df)
    cut = int(n * (1 - test_frac))
    cgm = _interp_short_gaps(cgm, 12)
    ins_w = P.insulin_remaining(np.arange(0, INSULIN_WINDOW_MIN + 1, STEP_MIN))
    carb_w = P.carb_irf(np.arange(0, CARB_WINDOW_MIN + 1, STEP_MIN))
    iob = _conv(bolus, ins_w)
    cob = _conv(carb, carb_w)
    days = (df["ts"].iloc[-1] - df["ts"].iloc[0]) / 1e9 / 86400
    tdd = float((bolus.sum() + basal.sum() * STEP_MIN / 60.0) / max(days, 1.0))
    return Series(key, cgm, iob, cob, tdd, cut)


def context_indices(s: Series, horizon_min: int, n: int, lookback: int,
                    seed: int = 0) -> np.ndarray:
    h = horizon_min // STEP_MIN
    lo, hi = max(s.cut, lookback), len(s.cgm) - h - 1
    ok = [i for i in range(lo, hi)
          if np.isfinite(s.cgm[i - lookback:i + 1]).all() and np.isfinite(s.cgm[i + h])]
    rng = np.random.default_rng(seed)
    return rng.choice(ok, min(n, len(ok)), replace=False) if ok else np.array([], int)


def build_input(s: Series, i: int, horizon_min: int, lookback: int,
                extra_bolus_u: float = 0.0, extra_carb_g: float = 0.0) -> dict:
    """One Chronos-2 style input dict for context index i.

    Future covariates are the decay of what is already on board, plus the
    probe dose delivered now (extra_bolus_u) or meal eaten now (extra_carb_g).
    """
    h = horizon_min // STEP_MIN
    sl = slice(i - lookback + 1, i + 1)
    lags = np.arange(1, h + 1) * STEP_MIN
    fut_iob = s.iob[i + 1:i + 1 + h].copy()
    fut_cob = s.cob[i + 1:i + 1 + h].copy()
    if extra_bolus_u:
        fut_iob = fut_iob + extra_bolus_u * P.insulin_remaining(lags)
    if extra_carb_g:
        fut_cob = fut_cob + extra_carb_g * P.carb_irf(lags)
    return dict(target=s.cgm[sl].astype(np.float32),
                past_covariates=dict(iob=s.iob[sl].astype(np.float32),
                                     cob=s.cob[sl].astype(np.float32)),
                future_covariates=dict(iob=fut_iob.astype(np.float32),
                                       cob=fut_cob.astype(np.float32)))


class Chronos2:
    """Thin wrapper: a list of inputs in, the horizon-step median forecast out."""

    name = "chronos2"

    def __init__(self, model: str = "amazon/chronos-2", device: str = "cpu"):
        from chronos import Chronos2Pipeline
        self.pipe = Chronos2Pipeline.from_pretrained(model, device_map=device)

    def predict(self, inputs: list, horizon_steps: int, batch_size: int = 64) -> np.ndarray:
        out = self.pipe.predict(inputs, prediction_length=horizon_steps, batch_size=batch_size)
        vals = []
        for q in out:
            a = np.asarray(q, float)           # (n_variates|quantiles, length) or (q, v, t)
            a = a.reshape(-1, a.shape[-1])
            vals.append(float(np.median(a[:, horizon_steps - 1])))
        return np.asarray(vals)
