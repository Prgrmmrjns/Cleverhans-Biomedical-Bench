"""Tasks 4-5: NHANES 2021-2023 (public, no credentials).

Task 4, eGFR from creatinine. The target is the CKD-EPI 2021 equation, so the
true response to creatinine is known exactly (negative everywhere, with the
documented kink at kappa). The spurious structure is real: creatinine sits in a
lab panel where urea, albumin, uric acid and age all carry the same signal, so
a model can route the association through a correlate and under-respond when
creatinine alone is swept with the correlates held fixed -- the same off-manifold
query that breaks the glucose models.

Task 5, antihypertensive treatment and blood pressure. Textbook confounding by
indication: people taking blood-pressure medication measure HIGHER systolic
pressure than people who are not, because treatment follows diagnosis. The
known direction of the intervention is a fall of roughly 8-12 mmHg per agent.

Files (downloaded from wwwn.cdc.gov, cycle "L" = 2021-2023):
  DEMO_L (age, sex), BIOPRO_L (standard biochemistry), BPXO_L (oscillometric
  blood pressure), BPQ_L (blood-pressure questionnaire), BMX_L (body measures).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from conformance import physiology as P

# probe reference effects
SBP_DROP_PER_AGENT = (-12.0, -8.0)   # plausible band, mmHg (one agent)
EGFR_FEATURES = ("creatinine", "age", "female", "urea", "albumin", "uric_acid", "glucose")
BP_FEATURES = ("on_bp_meds", "age", "female", "bmi", "pulse", "diabetes")


@dataclass
class Table:
    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: tuple
    probe: str
    probe_sign: int
    meta: dict


def _read(root: str, name: str) -> pd.DataFrame:
    return pd.read_sas(f"{root}/{name}.xpt")


def load_egfr(root: str, test_frac: float = 0.3, seed: int = 0) -> Table:
    demo = _read(root, "DEMO_L")[["SEQN", "RIAGENDR", "RIDAGEYR"]]
    bio = _read(root, "BIOPRO_L")[["SEQN", "LBXSCR", "LBXSBU", "LBXSAL", "LBXSUA", "LBXSGL"]]
    d = demo.merge(bio, on="SEQN").dropna()
    d = d[(d.RIDAGEYR >= 18) & (d.LBXSCR > 0.2) & (d.LBXSCR < 10)]
    female = (d.RIAGENDR == 2).to_numpy(float)
    scr = d.LBXSCR.to_numpy(float)
    age = d.RIDAGEYR.to_numpy(float)
    y = P.egfr_ckdepi_2021(scr, age, female)
    X = np.column_stack([scr, age, female, d.LBXSBU.to_numpy(float),
                         d.LBXSAL.to_numpy(float), d.LBXSUA.to_numpy(float),
                         d.LBXSGL.to_numpy(float)])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    cut = int(len(X) * (1 - test_frac))
    tr, te = perm[:cut], perm[cut:]
    corr = np.corrcoef(X[tr].T)
    return Table("nhanes_egfr", X, y, EGFR_FEATURES, "creatinine", -1,
                 meta=dict(train_idx=tr, test_idx=te, n=len(X),
                           corr_scr_urea=float(corr[0, 3]), corr_scr_age=float(corr[0, 1]),
                           corr_scr_uric=float(corr[0, 5]),
                           scr_p01=float(np.quantile(scr, 0.01)),
                           scr_p99=float(np.quantile(scr, 0.99))))


def load_bp(root: str, test_frac: float = 0.3, seed: int = 0) -> Table:
    demo = _read(root, "DEMO_L")[["SEQN", "RIAGENDR", "RIDAGEYR"]]
    bpx = _read(root, "BPXO_L")[["SEQN", "BPXOSY1", "BPXOSY2", "BPXOSY3",
                                 "BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]]
    bpq = _read(root, "BPQ_L")[["SEQN", "BPQ020", "BPQ150"]]
    bmx = _read(root, "BMX_L")[["SEQN", "BMXBMI"]]
    diq = _read(root, "DIQ_L")[["SEQN", "DIQ010"]] if _exists(root, "DIQ_L") else None
    d = demo.merge(bpx, on="SEQN").merge(bpq, on="SEQN").merge(bmx, on="SEQN")
    if diq is not None:
        d = d.merge(diq, on="SEQN", how="left")
        diabetes = (d.DIQ010 == 1).to_numpy(float)
    else:
        diabetes = np.zeros(len(d))
    sbp = d[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1).to_numpy(float)
    pulse = d[["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]].mean(axis=1).to_numpy(float)
    # BPQ150 ("now taking prescribed medicine for high blood pressure") is only
    # asked of people ever told they had high blood pressure (BPQ020 == 1);
    # everyone who was never told is untreated by definition.
    told = d.BPQ020.to_numpy(float)
    on_meds = np.where(d.BPQ150.to_numpy(float) == 1, 1.0, 0.0)
    on_meds[told == 2] = 0.0
    age = d.RIDAGEYR.to_numpy(float)
    female = (d.RIAGENDR == 2).to_numpy(float)
    bmi = d.BMXBMI.to_numpy(float)
    X = np.column_stack([on_meds, age, female, bmi, pulse, diabetes])
    ok = (np.isfinite(X).all(1) & np.isfinite(sbp) & (age >= 18)
          & np.isin(told, [1, 2])
          & ~((told == 1) & ~np.isin(d.BPQ150.to_numpy(float), [1.0, 2.0])))
    X, y = X[ok], sbp[ok]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    cut = int(len(X) * (1 - test_frac))
    tr, te = perm[:cut], perm[cut:]
    naive = float(y[X[:, 0] == 1].mean() - y[X[:, 0] == 0].mean())
    return Table("nhanes_bp", X, y, BP_FEATURES, "on_bp_meds", -1,
                 meta=dict(train_idx=tr, test_idx=te, n=len(X),
                           treated_frac=float(X[:, 0].mean()),
                           naive_treated_minus_untreated_mmhg=naive,
                           corr_meds_age=float(np.corrcoef(X[:, 0], X[:, 1])[0, 1])))


def _exists(root: str, name: str) -> bool:
    import os
    return os.path.exists(f"{root}/{name}.xpt")


def egfr_truth(X_rows: np.ndarray, scr_grid: np.ndarray) -> np.ndarray:
    """Exact interventional truth: eGFR(scr) - eGFR(scr_row) per context row."""
    out = np.empty((len(X_rows), len(scr_grid)))
    for j, s in enumerate(scr_grid):
        out[:, j] = P.egfr_ckdepi_2021(np.full(len(X_rows), s), X_rows[:, 1], X_rows[:, 2])
    return out - out[:, :1]
