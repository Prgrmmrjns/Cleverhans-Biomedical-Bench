"""Task 1: real T1D glucose forecasting (MetaboNet full records).

Features at time t: CGM(t), bolus insulin on board at t+h, carbs on board at
t+h, both built only from events with time <= t (no leakage). Target:
CGM(t+h) - CGM(t) in mg/dL. Everything is in natural units.

Probes (interventions):
  insulin: a bolus of u units given at t  ->  IOB += u * remaining(h)
  carbs:   a meal of c grams eaten at t   ->  COB += c * irf(h)
Reference effects come from conformance.physiology (1800/500 rules + PK).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from conformance import physiology as P

STEP_MIN = 5
CARB_WINDOW_MIN = 48 * 60
INSULIN_WINDOW_MIN = 12 * 60
FEATURES = ("CGM", "IOB", "COB")
DOCAS_SOURCES = ("OhioT1DM", "AZT1D", "HUPA-UCM", "T1D-UOM")


@dataclass
class T1DPatient:
    pid: str
    horizon_min: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    tdd_u: float
    feature_names: tuple = FEATURES
    meta: dict = field(default_factory=dict)


def list_patients(root: str, sources=DOCAS_SOURCES) -> list[str]:
    idx = json.load(open(os.path.join(root, "index.json")))
    keys = [e["key"] for e in idx if (sources is None or e["source"] in sources)]
    return sorted(keys)


def _raw_path(root: str, key: str) -> str:
    src, sid = key.split("|", 1)
    return os.path.join(root, f"source={src}", f"sid={sid}", "raw.parquet")


def _iob_at_horizon(bolus: np.ndarray, h_steps: int) -> np.ndarray:
    """iob[i] = sum over boluses at j<=i of dose_j * remaining((i+h-j)*step)."""
    n = len(bolus)
    lags = np.arange(0, INSULIN_WINDOW_MIN // STEP_MIN + 1)
    w = P.insulin_remaining(lags * STEP_MIN)
    out = np.zeros(n, float)
    j_idx = np.flatnonzero(bolus > 0)
    for j in j_idx:
        age = np.arange(j, n) - j + h_steps          # steps between bolus and t+h
        m = age <= lags[-1]
        if not m.any():
            continue
        out[j:][m] += bolus[j] * w[age[m]]
    return out


def _cob_at_horizon(carb: np.ndarray, h_steps: int) -> np.ndarray:
    """cob[i] = sum over meals at j<=i of carbs_j * irf((i+h-j)*step)."""
    n = len(carb)
    lags = np.arange(0, CARB_WINDOW_MIN // STEP_MIN + 1)
    w = P.carb_irf(lags * STEP_MIN)
    out = np.zeros(n, float)
    for j in np.flatnonzero(carb > 0):
        age = np.arange(j, n) - j + h_steps
        m = age <= lags[-1]
        if not m.any():
            continue
        out[j:][m] += carb[j] * w[age[m]]
    return out


def _interp_short_gaps(x: np.ndarray, max_gap: int = 6) -> np.ndarray:
    x = x.copy()
    nan = np.isnan(x)
    i = 0
    while i < x.size:
        if not nan[i]:
            i += 1
            continue
        j = i
        while j < x.size and nan[j]:
            j += 1
        if j - i <= max_gap and i > 0 and j < x.size:
            x[i:j] = np.linspace(x[i - 1], x[j], j - i + 2)[1:-1]
        i = j
    return x


def load_patient(root: str, key: str, horizon_min: int = 60, test_frac: float = 0.2,
                 interp_train: bool = True) -> T1DPatient:
    df = pd.read_parquet(_raw_path(root, key)).sort_values("ts").reset_index(drop=True)
    h = horizon_min // STEP_MIN
    cgm = df["cgm"].to_numpy(float)
    bolus = np.nan_to_num(df["bolus"].to_numpy(float))
    basal = np.nan_to_num(df.get("basal", pd.Series(np.zeros(len(df)))).to_numpy(float))
    carb = np.nan_to_num(df["carb"].to_numpy(float))
    n = len(df)
    cut = int(n * (1.0 - test_frac))

    cgm_f = cgm.copy()
    if interp_train:
        cgm_f[:cut] = _interp_short_gaps(cgm_f[:cut])
    iob = _iob_at_horizon(bolus, h)
    cob = _cob_at_horizon(carb, h)

    fut = np.full(n, np.nan)
    fut[: n - h] = cgm_f[h:]
    y = fut - cgm_f
    X = np.column_stack([cgm_f, iob, cob])
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    tr = ok & (np.arange(n) < cut)
    te = ok & (np.arange(n) >= cut)

    days = (df["ts"].iloc[-1] - df["ts"].iloc[0]) / 1e9 / 86400
    tdd = float((bolus.sum() + basal.sum() * STEP_MIN / 60.0) / max(days, 1.0))
    return T1DPatient(
        pid=key, horizon_min=horizon_min,
        X_train=X[tr], y_train=y[tr], X_test=X[te], y_test=y[te], tdd_u=tdd,
        meta=dict(n_days=float(days), bolus_per_day=float(bolus.sum() / max(days, 1)),
                  basal_u_per_day=float(basal.sum() * STEP_MIN / 60.0 / max(days, 1)),
                  n_boluses=int((bolus > 0).sum()), n_meals=int((carb > 0).sum()),
                  cgm_missing_frac=float(np.isnan(cgm).mean())),
    )


# ---- probe definitions -------------------------------------------------

def insulin_probe(horizon_min: int, max_dose_u: float, n: int = 11):
    """Grid of bolus doses (U) and the matching IOB-feature values."""
    doses = np.linspace(0.0, float(max_dose_u), int(n))
    feat = doses * float(P.insulin_remaining(horizon_min))
    return doses, feat


def carb_probe(horizon_min: int, max_carb_g: float, n: int = 11):
    doses = np.linspace(0.0, float(max_carb_g), int(n))
    feat = doses * float(P.carb_irf(horizon_min))
    return doses, feat


def insulin_ref(doses_u, horizon_min: int, tdd_u: float) -> np.ndarray:
    return P.insulin_reference(doses_u, horizon_min, tdd_u)


def carb_ref(carbs_g, horizon_min: int) -> np.ndarray:
    return P.carb_reference(carbs_g, horizon_min)
