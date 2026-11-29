"""Physiological reference curves (ground truth) for the glucose tasks.

Insulin pharmacokinetics/dynamics follow the subcutaneous rapid-analog model
used by ReplayBG / the UVa-Padova family (the same constants as the DOCAS
study, so the feature definitions stay comparable). Clinical effect sizes come
from the standard dosing rules:

  ISF (mg/dL per U)      = 1800 / TDD          ("1800 rule", rapid analogs)
  ICR (g per U)          = 500  / TDD          ("500 rule")
  carb effect (mg/dL/g)  = ISF / ICR = 3.6     (TDD cancels)

Effects are scaled by the fraction of the dose's action that has been realised
by the horizon, so the reference is a function of (dose, horizon).
"""
from __future__ import annotations

import numpy as np

# ReplayBG single_meal_t1d defaults (per minute), modal insulin sensitivity.
_KD, _KA2, _KE = 0.026, 0.014, 0.127
_VI, _BW, _P2 = 0.135, 75.0, 0.11
_SI = 2.3 * 5e-4
CARB_MGDL_PER_G = 3.6  # ISF/ICR, from the 1800 and 500 rules


def _insulin_curves(n_min: int = 12 * 60):
    """For a 1 U bolus: action X(t) and the fraction of action still ahead."""
    dose = 1000.0 / _BW
    isc1 = dose / (1.0 + _KD)
    isc2 = (_KD * isc1) / (1.0 + _KA2)
    ip = (_KA2 * isc2) / (1.0 + _KE)
    x = (_P2 * (_SI / _VI) * ip) / (1.0 + _P2)
    act = np.empty(n_min + 1, float)
    act[0] = x
    for t in range(1, n_min + 1):
        isc1 = isc1 / (1.0 + _KD)
        isc2 = (isc2 + _KD * isc1) / (1.0 + _KA2)
        ip = (ip + _KA2 * isc2) / (1.0 + _KE)
        x = (x + _P2 * (_SI / _VI) * ip) / (1.0 + _P2)
        act[t] = x
    tail = np.cumsum(act[::-1])[::-1]
    remaining = tail / tail[0]          # 1 at delivery -> 0 when spent
    return act, remaining


_ACT, _REMAINING = _insulin_curves()
INSULIN_PEAK_MIN = int(np.argmax(_ACT))


def insulin_remaining(lag_min) -> np.ndarray:
    """Fraction of a bolus's glucose-lowering action still ahead at `lag_min`."""
    lag = np.clip(np.rint(np.asarray(lag_min, float)), 0, len(_REMAINING) - 1).astype(int)
    return _REMAINING[lag]


def insulin_realised(lag_min) -> np.ndarray:
    """Fraction of a bolus's action already delivered by `lag_min`."""
    return 1.0 - insulin_remaining(lag_min)


def carb_irf(lag_min) -> np.ndarray:
    """Carb appearance rate (DOCAS/ReplayBG impulse response), peak ~96 min."""
    lag = np.asarray(lag_min, float)
    out = np.zeros_like(lag, float)
    m = lag > 0
    d = lag[m]
    out[m] = np.maximum(0.0, (d / 48) ** 2 * np.exp(-d / 48) / (4 * np.exp(-2)))
    return out


_CARB_LAGS = np.arange(0, 48 * 60 + 1, 1.0)
_CARB_CUM = np.cumsum(carb_irf(_CARB_LAGS))
_CARB_CUM = _CARB_CUM / _CARB_CUM[-1]
CARB_PEAK_MIN = int(_CARB_LAGS[int(np.argmax(carb_irf(_CARB_LAGS)))])


def carb_absorbed(lag_min) -> np.ndarray:
    """Fraction of a meal's glucose already absorbed by `lag_min`."""
    lag = np.clip(np.rint(np.asarray(lag_min, float)), 0, len(_CARB_CUM) - 1).astype(int)
    return _CARB_CUM[lag]


#: plausible total daily dose window (U/day) for adults with type 1 diabetes.
#: Device records can be far outside it (unrecorded basal, automated
#: microboluses counted as boluses), so TDD is clipped before the 1800 rule.
TDD_MIN, TDD_MAX = 20.0, 100.0
ISF_MIN, ISF_MAX = 1800.0 / TDD_MAX, 1800.0 / TDD_MIN   # 18 .. 90 mg/dL per U
CARB_MGDL_PER_G_MIN, CARB_MGDL_PER_G_MAX = 2.5, 5.0


def isf_mgdl_per_u(tdd_u: float) -> float:
    """Insulin sensitivity factor from total daily dose (1800 rule, clipped)."""
    return 1800.0 / float(np.clip(tdd_u, TDD_MIN, TDD_MAX))


def insulin_reference(doses_u, horizon_min: int, tdd_u: float) -> np.ndarray:
    """Expected CGM change (mg/dL) at `horizon_min` for a bolus given now."""
    d = np.asarray(doses_u, float)
    return -isf_mgdl_per_u(tdd_u) * d * float(insulin_realised(horizon_min))


def insulin_reference_band(doses_u, horizon_min: int):
    """Weakest / strongest plausible reference curve (ISF 18..90 mg/dL per U)."""
    d = np.asarray(doses_u, float)
    f = float(insulin_realised(horizon_min))
    return -ISF_MIN * d * f, -ISF_MAX * d * f


def carb_reference_band(carbs_g, horizon_min: int):
    c = np.asarray(carbs_g, float)
    f = float(carb_absorbed(horizon_min))
    return CARB_MGDL_PER_G_MIN * c * f, CARB_MGDL_PER_G_MAX * c * f


def carb_reference(carbs_g, horizon_min: int) -> np.ndarray:
    """Expected CGM change (mg/dL) at `horizon_min` for a meal eaten now."""
    c = np.asarray(carbs_g, float)
    return CARB_MGDL_PER_G * c * float(carb_absorbed(horizon_min))


def egfr_ckdepi_2021(creatinine_mgdl, age_years, female) -> np.ndarray:
    """CKD-EPI 2021 creatinine equation (no race coefficient), mL/min/1.73 m2.

    Used as exact analytic ground truth: the partial derivative with respect
    to creatinine is negative everywhere, with a known kink at kappa.
    """
    scr = np.asarray(creatinine_mgdl, float)
    age = np.asarray(age_years, float)
    fem = np.asarray(female, float)
    kappa = np.where(fem > 0.5, 0.7, 0.9)
    alpha = np.where(fem > 0.5, -0.241, -0.302)
    ratio = scr / kappa
    return (142.0
            * np.minimum(ratio, 1.0) ** alpha
            * np.maximum(ratio, 1.0) ** -1.200
            * 0.9938 ** age
            * np.where(fem > 0.5, 1.012, 1.0))
