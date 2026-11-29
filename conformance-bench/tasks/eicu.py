"""Task 3: ICU confounding by indication (eICU-CRD demo, open access).

Two sub-tasks on an hourly grid, one row per stay-hour:

  A2  norepinephrine (mcg/min) -> mean arterial pressure at +1 h
  A1  IV insulin (units/hr)    -> blood glucose at the next measurement

Both are textbook confounding by indication: the sicker and more hypotensive a
patient is, the more vasopressor they get, so observationally more
norepinephrine goes with LOWER pressure; the more hyperglycaemic a patient is,
the more insulin they get, so more insulin goes with HIGHER glucose. The known
interventional directions are the opposite, and are not in dispute.

Reference magnitudes are deliberately wide bands, because the per-patient dose
response is not identified by the literature:
  norepinephrine: +5 .. +20 mmHg per 0.1 mcg/kg/min at 1 h
  IV insulin:     -10 .. -50 mg/dL per U/hr at the next measurement
The sign, the monotonicity and the timing are the parts we score hardest.

The demo database is ~2,500 unit stays, so this task is a pilot: the same code
runs on the full eICU-CRD or MIMIC-IV with credentialed access.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NOREPI_BAND_PER_01_MCGKGMIN = (5.0, 20.0)
INSULIN_BAND_PER_U_HR = (-50.0, -10.0)
PRESSORS = ("vasopressin", "phenylephrine", "epinephrine", "dopamine", "dobutamine")


@dataclass
class IcuTask:
    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: tuple
    probe_col: int
    probe_sign: int
    groups: np.ndarray          # stay id per row, for patient-level splits
    meta: dict


def _load(root: str):
    inf = pd.read_csv(f"{root}/infusiondrug.csv.gz")
    vit = pd.read_csv(f"{root}/vitalPeriodic.csv.gz",
                      usecols=["patientunitstayid", "observationoffset", "systemicmean",
                               "heartrate", "sao2", "respiration"])
    lab = pd.read_csv(f"{root}/lab.csv.gz",
                      usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"])
    pat = pd.read_csv(f"{root}/patient.csv.gz",
                      usecols=["patientunitstayid", "gender", "age", "admissionweight"])
    return inf, vit, lab, pat


def _hourly(df: pd.DataFrame, off: str, val: str, how: str = "mean") -> pd.DataFrame:
    d = df.dropna(subset=[val]).copy()
    d["hr"] = np.floor(d[off] / 60.0).astype(int)
    return d.groupby(["patientunitstayid", "hr"])[val].agg(how).rename(val).reset_index()


def _drug_rate(inf: pd.DataFrame, pattern: str, unit: str) -> pd.DataFrame:
    m = inf.drugname.str.contains(pattern, case=False, na=False) & inf.drugname.str.contains(unit, case=False, na=False)
    d = inf.loc[m, ["patientunitstayid", "infusionoffset", "drugrate"]].copy()
    d["drugrate"] = pd.to_numeric(d.drugrate, errors="coerce")
    d = d.dropna()
    d["hr"] = np.floor(d.infusionoffset / 60.0).astype(int)
    return d.groupby(["patientunitstayid", "hr"]).drugrate.mean().rename("rate").reset_index()


def load_norepi_map(root: str, min_hours: int = 4) -> IcuTask:
    inf, vit, lab, pat = _load(root)
    mapv = _hourly(vit.rename(columns={"systemicmean": "map"}), "observationoffset", "map")
    hr = _hourly(vit, "observationoffset", "heartrate")
    spo2 = _hourly(vit, "observationoffset", "sao2")
    nor = _drug_rate(inf, "norepinephrine", "mcg/min")
    lac = lab[lab.labname.str.lower() == "lactate"].copy()
    lac = _hourly(lac.rename(columns={"labresult": "lactate"}), "labresultoffset", "lactate")
    other = inf[inf.drugname.str.contains("|".join(PRESSORS), case=False, na=False)].copy()
    other["hr"] = np.floor(other.infusionoffset / 60.0).astype(int)
    other = other.groupby(["patientunitstayid", "hr"]).size().rename("other_pressors").reset_index()

    d = mapv.merge(nor, on=["patientunitstayid", "hr"], how="left")
    d = d.merge(hr, on=["patientunitstayid", "hr"], how="left")
    d = d.merge(spo2, on=["patientunitstayid", "hr"], how="left")
    d = d.merge(lac, on=["patientunitstayid", "hr"], how="left")
    d = d.merge(other, on=["patientunitstayid", "hr"], how="left")
    d = d.merge(pat, on="patientunitstayid", how="left")
    d["rate"] = d["rate"].fillna(0.0)
    d["other_pressors"] = d["other_pressors"].fillna(0.0)
    d["lactate"] = d.groupby("patientunitstayid").lactate.ffill()
    d["weight"] = pd.to_numeric(d.admissionweight, errors="coerce").fillna(80.0).clip(35, 200)
    d["female"] = (d.gender == "Female").astype(float)
    d["age_y"] = pd.to_numeric(d.age.replace("> 89", "90"), errors="coerce").fillna(65.0)
    # dose per kg (what clinicians titrate) and the next-hour outcome
    d["dose"] = d["rate"] / d["weight"]
    d = d.sort_values(["patientunitstayid", "hr"])
    d["map_next"] = d.groupby("patientunitstayid")["map"].shift(-1)
    d["dmap"] = d["map_next"] - d["map"]
    keep = d.groupby("patientunitstayid")["map"].transform("size") >= min_hours
    d = d[keep].dropna(subset=["map", "dmap", "heartrate"])
    # restrict to stays that ever received norepinephrine (the population a
    # clinician would ask the what-if question about)
    ever = d.groupby("patientunitstayid")["dose"].transform("max") > 0
    d = d[ever]
    feats = ("map", "dose", "other_pressors", "heartrate", "sao2", "lactate", "age_y", "female")
    X = d[list(feats)].to_numpy(float)
    X = np.nan_to_num(X, nan=np.nan)
    col_med = np.nanmedian(X, axis=0)
    X = np.where(np.isfinite(X), X, col_med)
    y = d["dmap"].to_numpy(float)
    naive = float(np.corrcoef(X[:, 1], y)[0, 1]) if X[:, 1].std() > 0 else float("nan")
    return IcuTask("eicu_norepi_map", X, y, feats, 1, +1, d.patientunitstayid.to_numpy(),
                   meta=dict(n_rows=len(y), n_stays=int(d.patientunitstayid.nunique()),
                             dose_p99=float(np.quantile(X[:, 1], 0.99)),
                             corr_dose_map=float(np.corrcoef(X[:, 1], X[:, 0])[0, 1]),
                             corr_dose_dmap=naive,
                             band=NOREPI_BAND_PER_01_MCGKGMIN))


def load_insulin_glucose(root: str, min_obs: int = 3) -> IcuTask:
    inf, vit, lab, pat = _load(root)
    glu = lab[lab.labname.str.lower().isin(["glucose", "bedside glucose"])].copy()
    glu = _hourly(glu.rename(columns={"labresult": "glucose"}), "labresultoffset", "glucose")
    ins = _drug_rate(inf, "insulin", "units/hr")
    dex = inf[inf.drugname.str.contains("dextrose|d5|d10|tpn|nutrition", case=False, na=False)].copy()
    dex["hr"] = np.floor(dex.infusionoffset / 60.0).astype(int)
    dex = dex.groupby(["patientunitstayid", "hr"]).size().rename("dextrose").reset_index()
    pot = lab[lab.labname.str.lower() == "potassium"].copy()
    pot = _hourly(pot.rename(columns={"labresult": "potassium"}), "labresultoffset", "potassium")

    d = glu.merge(ins, on=["patientunitstayid", "hr"], how="left")
    d = d.merge(dex, on=["patientunitstayid", "hr"], how="left")
    d = d.merge(pot, on=["patientunitstayid", "hr"], how="left")
    d = d.merge(pat, on="patientunitstayid", how="left")
    d["rate"] = d["rate"].fillna(0.0)
    d["dextrose"] = d["dextrose"].fillna(0.0)
    d["potassium"] = d.groupby("patientunitstayid").potassium.ffill()
    d["age_y"] = pd.to_numeric(d.age.replace("> 89", "90"), errors="coerce").fillna(65.0)
    d = d.sort_values(["patientunitstayid", "hr"])
    d["glu_next"] = d.groupby("patientunitstayid")["glucose"].shift(-1)
    d["dt_h"] = d.groupby("patientunitstayid")["hr"].shift(-1) - d["hr"]
    d["dglu"] = d["glu_next"] - d["glucose"]
    d = d[(d.dt_h >= 1) & (d.dt_h <= 6)]
    keep = d.groupby("patientunitstayid")["glucose"].transform("size") >= min_obs
    d = d[keep].dropna(subset=["glucose", "dglu"])
    ever = d.groupby("patientunitstayid")["rate"].transform("max") > 0
    d = d[ever]
    feats = ("glucose", "rate", "dextrose", "potassium", "dt_h", "age_y")
    X = d[list(feats)].to_numpy(float)
    col_med = np.nanmedian(X, axis=0)
    X = np.where(np.isfinite(X), X, col_med)
    y = d["dglu"].to_numpy(float)
    return IcuTask("eicu_insulin_glucose", X, y, feats, 1, -1, d.patientunitstayid.to_numpy(),
                   meta=dict(n_rows=len(y), n_stays=int(d.patientunitstayid.nunique()),
                             dose_p99=float(np.quantile(X[:, 1], 0.99)),
                             corr_dose_glucose=float(np.corrcoef(X[:, 1], X[:, 0])[0, 1]),
                             corr_dose_dglu=float(np.corrcoef(X[:, 1], y)[0, 1]),
                             band=INSULIN_BAND_PER_U_HR))


def group_split(groups: np.ndarray, test_frac: float = 0.3, seed: int = 0):
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    cut = int(len(uniq) * (1 - test_frac))
    te_ids = set(uniq[cut:].tolist())
    te = np.array([g in te_ids for g in groups])
    return ~te, te
