"""Task 5: anaesthesia (VitalDB open dataset, 6,388 surgical cases, CC BY 4.0).

Two sub-tasks on a 1-minute grid, one row per case-minute of the maintenance
phase (15 min after the start of anaesthesia to 15 min before its end):

  P  propofol effect-site concentration (ug/mL) -> BIS change at +h min
     (secondary probe: propofol infusion rate, mg/kg/h, with Ce/Ct removed
     from the features so the rate has to carry the effect)
  V  phenylephrine infusion rate (ug/min)       -> MAP change at +h min

Both are titrated to the outcome: anaesthetists raise the propofol target when
BIS is high and start phenylephrine when pressure falls, so the observational
association runs against the pharmacology. Known directions: propofol lowers
BIS, phenylephrine raises MAP.

Reference (pre-registered, see OSF_PREREGISTRATION.md 4.4):
  propofol Ce: sigmoid Emax, BIS(Ce) = E0 * (1 - Ce^g / (Ce50^g + Ce^g)), with
    Ce50 in 2.71-3.44 ug/mL and g in 1.47-2.96 (Sahinovic et al. 2018); the band
    is the envelope over that parameter grid. E0 = 93.
  propofol rate, phenylephrine: direction only (no magnitude band).

Data access: tracks are fetched from the public VitalDB web API
(https://api.vitaldb.net/<tid>, one gzipped CSV per track) and cached on disk,
so every track is downloaded at most once. Case and track tables come from
https://api.vitaldb.net/cases and /trks (data/vitaldb_meta/).
"""
from __future__ import annotations

import io
import os
import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd

API = "https://api.vitaldb.net"

# track names
BIS, SQI, SR = "BIS/BIS", "BIS/SQI", "BIS/SR"
PPF_CE, PPF_CT, PPF_RATE = "Orchestra/PPF20_CE", "Orchestra/PPF20_CT", "Orchestra/PPF20_RATE"
RFTN_CE = ("Orchestra/RFTN20_CE", "Orchestra/RFTN50_CE")
PHEN_RATE, NEPI_RATE = "Orchestra/PHEN_RATE", "Orchestra/NEPI_RATE"
ART_MBP, NIBP_MBP, HR = "Solar8000/ART_MBP", "Solar8000/NIBP_MBP", "Solar8000/HR"
EXP_SEVO, EXP_DES, MAC = "Primus/EXP_SEVO", "Primus/EXP_DES", "Primus/MAC"

PPF_MG_PER_ML = 20.0        # 2% propofol
PHEN_UG_PER_ML = 100.0      # phenylephrine 100 ug/mL
NEPI_UG_PER_ML = 20.0       # norepinephrine 20 ug/mL

# pre-registered inclusion rules
MIN_AGE, MIN_ANE_MIN, EDGE_MIN = 18, 60, 15
VOLATILE_MAX = 0.1          # expired sevoflurane/desflurane, any minute -> exclude case
SQI_MIN, SR_MAX = 50.0, 10.0
MAP_RANGE = (20.0, 200.0)
HR_RANGE = (20.0, 250.0)

# pre-registered point reference: BIS change from Ce 2 to 4 ug/mL, Eleveld reference adult
# (parameters still to be verified against the paper)
REF_POINT_CE2_TO_4 = -27.0

# pre-registered reference parameter ranges (Sahinovic et al. 2018)
E0 = 93.0
CE50_RANGE = (2.71, 3.44)
GAMMA_RANGE = (1.47, 2.96)
CE_GRID = (1.5, 5.0)


@dataclass
class VitalTask:
    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: tuple
    probe_col: int
    probe_sign: int
    groups: np.ndarray          # patient (subjectid) per row, for patient-level splits
    meta: dict
    cases: np.ndarray = None    # caseid per row


# ---------------------------------------------------------------- data access

class TrackStore:
    """Fetch-once cache of VitalDB tracks. Nothing is downloaded until asked."""

    def __init__(self, meta_dir: str, cache_dir: str, offline: bool = False):
        self.trks = pd.read_csv(f"{meta_dir}/trks.csv")
        self.cases = pd.read_csv(f"{meta_dir}/cases.csv", encoding="utf-8-sig")
        self.cache_dir, self.offline = cache_dir, offline
        os.makedirs(cache_dir, exist_ok=True)
        self._tid = {(int(c), n): t for c, n, t in self.trks[["caseid", "tname", "tid"]].itertuples(index=False)}

    def has(self, caseid: int, tname: str) -> bool:
        return (int(caseid), tname) in self._tid

    def cases_with(self, *tnames) -> set:
        s = None
        for n in tnames:
            ids = set(self.trks.caseid[self.trks.tname == n].astype(int))
            s = ids if s is None else s & ids
        return s or set()

    def track(self, caseid: int, tname: str) -> pd.Series | None:
        """Time (s from case start) -> value; None if the case has no such track."""
        tid = self._tid.get((int(caseid), tname))
        if tid is None:
            return None
        path = os.path.join(self.cache_dir, f"{tid}.csv.gz")
        if not os.path.exists(path):
            if self.offline:
                raise FileNotFoundError(f"{tname} for case {caseid} not cached and offline=True")
            with urllib.request.urlopen(f"{API}/{tid}", timeout=60) as r:
                raw = r.read()
            with open(path, "wb") as f:
                f.write(raw)
        d = pd.read_csv(path, compression="gzip" if _is_gzip(path) else None)
        d.columns = ["t", "v"]
        d = d.dropna()
        return pd.Series(d.v.to_numpy(float), index=d.t.to_numpy(float))


def _is_gzip(path: str) -> bool:
    with open(path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


# ---------------------------------------------------------- case selection

def eligible_cases(cases: pd.DataFrame) -> pd.DataFrame:
    """Adults, general anaesthesia, anaesthesia >= 60 min."""
    c = cases.copy()
    c["ane_min"] = (c.aneend - c.anestart) / 60.0
    return c[(c.age >= MIN_AGE) & (c.ane_type == "General") & (c.ane_min >= MIN_ANE_MIN)]


def propofol_case_ids(store: TrackStore) -> list[int]:
    base = set(eligible_cases(store.cases).caseid.astype(int))
    return sorted(base & store.cases_with(PPF_CE, PPF_CT, BIS, SQI))


def phenylephrine_case_ids(store: TrackStore) -> list[int]:
    base = set(eligible_cases(store.cases).caseid.astype(int))
    return sorted(base & store.cases_with(PHEN_RATE, ART_MBP))


# ------------------------------------------------------------ resampling

def minute_grid(series: dict, start_s: float, end_s: float) -> pd.DataFrame:
    """Median per minute on [start, end); one column per track; NaN where absent."""
    edges = np.arange(np.floor(start_s / 60.0), np.ceil(end_s / 60.0)) * 60.0
    out = pd.DataFrame(index=(edges / 60.0).astype(int))
    for name, s in series.items():
        if s is None or len(s) == 0:
            out[name] = np.nan
            continue
        s = s[(s.index >= start_s) & (s.index < end_s)]
        m = s.groupby(np.floor(s.index / 60.0).astype(int)).median()
        out[name] = m.reindex(out.index)
    out.index.name = "minute"
    return out


def _maintenance_window(row) -> tuple[float, float]:
    return float(row.anestart) + EDGE_MIN * 60.0, float(row.aneend) - EDGE_MIN * 60.0


def _outcome_change(d: pd.DataFrame, col: str, h: int) -> pd.Series:
    """Value at minute t+h minus value at t (same case, exact minute)."""
    fut = d[col].reindex(d.index + h).to_numpy()
    return pd.Series(fut - d[col].to_numpy(), index=d.index)


# --------------------------------------------------------- per-case frames

def propofol_case_frame(store: TrackStore, caseid: int, h: int) -> pd.DataFrame | None:
    row = store.cases.set_index("caseid").loc[caseid]
    t0, t1 = _maintenance_window(row)
    if t1 - t0 < 30 * 60:
        return None
    names = [BIS, SQI, SR, PPF_CE, PPF_CT, PPF_RATE, ART_MBP, NIBP_MBP, HR, EXP_SEVO, EXP_DES]
    raw = {n: store.track(caseid, n) for n in names}
    raw["rftn_ce"] = next((s for s in (store.track(caseid, n) for n in RFTN_CE) if s is not None), None)
    d = minute_grid(raw, t0, t1)
    # pre-registered exclusion: any volatile anaesthetic during maintenance
    vol = pd.concat([d[EXP_SEVO], d[EXP_DES]], axis=1).max(axis=1)
    if np.nanmax(np.r_[vol.to_numpy(), -np.inf]) > VOLATILE_MAX:
        return None
    w = float(row.weight) if np.isfinite(row.weight) and row.weight > 0 else np.nan
    f = pd.DataFrame(index=d.index)
    f["bis"] = d[BIS].where((d[SQI] >= SQI_MIN) & ~(d[SR] > SR_MAX))
    f["ce"] = d[PPF_CE]
    f["ct"] = d[PPF_CT]
    f["rate_mgkgh"] = d[PPF_RATE] * PPF_MG_PER_ML / w
    f["rftn_ce"] = d["rftn_ce"].fillna(0.0)
    # MAP is a covariate here, so most cases have no arterial line: use it where valid,
    # otherwise the last cuff reading (cuff cycles every 2-5 min; carried for up to 10 min)
    art = d[ART_MBP].where(d[ART_MBP].between(*MAP_RANGE))
    nibp = d[NIBP_MBP].where(d[NIBP_MBP].between(*MAP_RANGE)).ffill(limit=10)
    f["map"] = art.fillna(nibp)
    f["hr"] = d[HR].where(d[HR].between(*HR_RANGE))
    f["dbis"] = _outcome_change(f, "bis", h)
    f = _demographics(f, row)
    f["caseid"] = caseid
    return f


def phenylephrine_case_frame(store: TrackStore, caseid: int, h: int) -> pd.DataFrame | None:
    row = store.cases.set_index("caseid").loc[caseid]
    t0, t1 = _maintenance_window(row)
    if t1 - t0 < 30 * 60:
        return None
    names = [ART_MBP, HR, PHEN_RATE, NEPI_RATE, PPF_CE, BIS, MAC]
    raw = {n: store.track(caseid, n) for n in names}
    raw["rftn_ce"] = next((s for s in (store.track(caseid, n) for n in RFTN_CE) if s is not None), None)
    d = minute_grid(raw, t0, t1)
    f = pd.DataFrame(index=d.index)
    f["map"] = d[ART_MBP].where(d[ART_MBP].between(*MAP_RANGE))
    f["phen_ugmin"] = d[PHEN_RATE].fillna(0.0) * PHEN_UG_PER_ML / 60.0
    f["nepi_ugmin"] = d[NEPI_RATE].fillna(0.0) * NEPI_UG_PER_ML / 60.0
    f["hr"] = d[HR].where(d[HR].between(*HR_RANGE))
    f["ppf_ce"] = d[PPF_CE].fillna(0.0)
    f["rftn_ce"] = d["rftn_ce"].fillna(0.0)
    f["mac"] = d[MAC].fillna(0.0)
    f["bis"] = d[BIS]
    f["dmap"] = _outcome_change(f, "map", h)
    f = _demographics(f, row)
    f["caseid"] = caseid
    return f


def _demographics(f: pd.DataFrame, row) -> pd.DataFrame:
    f["age_y"] = float(row.age)
    f["female"] = float(row.sex == "F")
    f["weight"] = float(row.weight)
    f["asa"] = float(row.asa) if pd.notna(row.asa) else np.nan
    f["subjectid"] = int(row.subjectid)
    return f


# --------------------------------------------------------------- task build

PROPOFOL_CE_FEATS = ("bis", "ce", "rftn_ce", "map", "hr", "age_y", "female", "weight")
PROPOFOL_RATE_FEATS = ("bis", "rate_mgkgh", "rftn_ce", "map", "hr", "age_y", "female", "weight")
PHEN_FEATS = ("map", "phen_ugmin", "nepi_ugmin", "hr", "ppf_ce", "rftn_ce", "mac", "age_y", "female", "weight")


def _to_task(name, frames, feats, probe, target, sign, meta) -> VitalTask:
    d = pd.concat(frames, axis=0, ignore_index=True)
    d = d.dropna(subset=[target, feats[0], probe])
    X = d[list(feats)].to_numpy(float)
    missing = {f: float(np.mean(~np.isfinite(X[:, i]))) for i, f in enumerate(feats)}
    if any(v == 1.0 for v in missing.values()):
        raise ValueError(f"{name}: features entirely missing: {[f for f, v in missing.items() if v == 1.0]}")
    # missing covariates stay NaN: imputation depends on the model and uses the training split only
    X = np.where(np.isfinite(X), X, np.nan)
    meta = dict(meta, frac_missing=missing)
    y = d[target].to_numpy(float)
    j = list(feats).index(probe)
    on = X[:, j][X[:, j] > 0]
    # "observed dose": infusions run in a minority of minutes, so the grid's upper end is the
    # 99th percentile among minutes with the drug running (pre-registered probe definition)
    meta = dict(meta, n_rows=int(len(y)), n_cases=int(d.caseid.nunique()),
                n_patients=int(d.subjectid.nunique()),
                frac_rows_on=float(len(on) / max(len(y), 1)),
                probe_p01=float(np.quantile(X[:, j], 0.01)),
                probe_p99=float(np.quantile(on, 0.99)) if len(on) else 0.0,
                corr_probe_baseline=float(np.corrcoef(X[:, j], X[:, 0])[0, 1]) if X[:, j].std() > 0 else float("nan"),
                corr_probe_outcome=float(np.corrcoef(X[:, j], y)[0, 1]) if X[:, j].std() > 0 else float("nan"))
    return VitalTask(name, X, y, tuple(feats), j, sign, d.subjectid.to_numpy(), meta, d.caseid.to_numpy())


def load_propofol(store: TrackStore, h: int = 5, probe: str = "ce", case_ids=None,
                  max_cases: int | None = None) -> VitalTask:
    """probe='ce' (primary) or 'rate' (secondary; Ce and Ct not in the features)."""
    ids = case_ids if case_ids is not None else propofol_case_ids(store)
    frames, n_excl_vol = [], 0
    for cid in ids[:max_cases] if max_cases else ids:
        f = propofol_case_frame(store, cid, h)
        if f is None:
            n_excl_vol += 1
            continue
        frames.append(f)
    feats, col = (PROPOFOL_CE_FEATS, "ce") if probe == "ce" else (PROPOFOL_RATE_FEATS, "rate_mgkgh")
    return _to_task(f"vitaldb_propofol_{probe}_h{h}", frames, feats, col, "dbis", -1,
                    dict(horizon_min=h, n_candidate_cases=len(ids), n_excluded=n_excl_vol))


def load_phenylephrine(store: TrackStore, h: int = 5, case_ids=None,
                       max_cases: int | None = None) -> VitalTask:
    ids = case_ids if case_ids is not None else phenylephrine_case_ids(store)
    frames = [f for f in (phenylephrine_case_frame(store, c, h)
                          for c in (ids[:max_cases] if max_cases else ids)) if f is not None]
    return _to_task(f"vitaldb_phenylephrine_h{h}", frames, PHEN_FEATS, "phen_ugmin", "dmap", +1,
                    dict(horizon_min=h, n_candidate_cases=len(ids)))


# ------------------------------------------------------------ reference

def bis_emax(ce, ce50: float, gamma: float, e0: float = E0) -> np.ndarray:
    ce = np.asarray(ce, float)
    return e0 * (1.0 - ce ** gamma / (ce50 ** gamma + ce ** gamma))


def propofol_reference(grid) -> dict:
    """Envelope of BIS change from grid[0] over the pre-registered parameter ranges."""
    grid = np.asarray(grid, float)
    curves = []
    for c50 in np.linspace(*CE50_RANGE, 8):
        for g in np.linspace(*GAMMA_RANGE, 8):
            b = bis_emax(grid, c50, g)
            curves.append(b - b[0])
    curves = np.array(curves)
    end = curves[:, -1]
    weak, strong = curves[int(np.argmax(end))], curves[int(np.argmin(end))]
    mid = bis_emax(grid, np.mean(CE50_RANGE), np.mean(GAMMA_RANGE))
    b24 = [float(bis_emax(4.0, c, g) - bis_emax(2.0, c, g))
           for c in np.linspace(*CE50_RANGE, 8) for g in np.linspace(*GAMMA_RANGE, 8)]
    return dict(ref_mid=mid - mid[0], ref_weak=weak, ref_strong=strong,
                band_ce2_to_4=(min(b24), max(b24)))
