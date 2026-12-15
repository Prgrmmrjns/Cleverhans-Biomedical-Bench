"""Benchmark tasks on openly available data: one table per task, with probes of known direction.

Every task is a table (rows x features), an outcome, a grouping for the split (person, case or
cell line) and a list of probes. A probe is a feature whose effect on the outcome is settled:
  sign +1 / -1   the outcome rises / falls when the feature is raised (causal probe)
  sign 0         the feature has no effect (negative control); "linked" controls are correlated
                 with the causal feature (the spurious signal), "unlinked" ones are not

Only data anyone can download are used (no credentialed sets): the public part of MetaboNet,
VitalDB, ECGRDVQ, the PhysioNet treadmill and cycle-ergometer tests, CGMacros, NHANES, DepMap
with CCLE proteomics, and GEUVADIS with 1000 Genomes genotypes.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class Probe:
    col: str
    sign: int
    kind: str = "causal"                 # causal | nc_linked | nc_unlinked
    grid: tuple | None = None            # explicit probe values; default: quantiles q of the training rows
    q: tuple = (0.05, 0.95)
    add: bool = False                    # grid values are added to the observed value
    where: Callable | None = None        # rows the probe is asked on: f(X) -> boolean mask
    note: str = ""


@dataclass
class BenchTask:
    name: str
    domain: str
    design: str                          # formula | randomized | protocol | observational
    X: np.ndarray
    y: np.ndarray
    features: tuple
    groups: np.ndarray
    probes: list
    meta: dict = field(default_factory=dict)

    def col(self, name: str) -> int:
        return list(self.features).index(name)


def _task(name, domain, design, d: pd.DataFrame, feats, target, group, probes, meta=None) -> BenchTask:
    d = d.dropna(subset=[target]).reset_index(drop=True)
    X = d[list(feats)].to_numpy(float)
    X = np.where(np.isfinite(X), X, np.nan)
    m = dict(meta or {}, n_rows=int(len(d)), n_groups=int(d[group].nunique()),
             frac_missing={f: round(float(np.mean(np.isnan(X[:, i]))), 4) for i, f in enumerate(feats)})
    return BenchTask(name, domain, design, X, d[target].to_numpy(float), tuple(feats), d[group].to_numpy(), probes, m)


# ------------------------------------------------------------------ diabetes (MetaboNet, public part)

# OhioT1DM is under a data use agreement and SIESTA is not in the public release list
METABONET_OPEN = ("AZT1D", "BrisT1D", "CTR3", "DCLP3", "DCLP5", "Flair", "HUPA-UCM", "IOBP2", "Loop", "PEDAP",
                  "ReplaceBG", "ShanghaiT1DM", "T1D-UOM")


def metabonet(root: str, h: int = 60, max_records: int | None = None, rows_per_record: int = 100,
              days: int = 14, seed: int = 0) -> BenchTask:
    """Glucose change over h minutes from the current state; probes: a bolus / a meal given now."""
    from conformance import physiology as P
    from tasks import t1d as T
    idx = [
        e for e in json.load(open(os.path.join(root, "index.json")))
        if e["source"] in METABONET_OPEN and os.path.exists(T._raw_path(root, e["key"]))
    ]
    rng = np.random.default_rng(seed)
    if max_records and len(idx) > max_records:
        idx = [idx[i] for i in sorted(rng.choice(len(idx), max_records, replace=False))]
    hs, frames = h // T.STEP_MIN, []
    for e in idx:
        df = pd.read_parquet(T._raw_path(root, e["key"])).sort_values("ts").iloc[: days * 288]
        n = len(df)
        if n < 3 * 288:
            continue
        ts = df["ts"].to_numpy("int64")
        cgm = df["cgm"].to_numpy(float)
        bolus, carb = np.nan_to_num(df["bolus"].to_numpy(float)), np.nan_to_num(df["carb"].to_numpy(float))
        basal = np.nan_to_num(df["basal"].to_numpy(float)) if "basal" in df else np.zeros(n)
        fut, past = np.full(n, np.nan), np.full(n, np.nan)
        ok = (ts[hs:] - ts[:-hs]) == h * 60 * 10 ** 9            # regular grid across the horizon
        fut[:-hs] = np.where(ok, cgm[hs:], np.nan)
        ok3 = (ts[3:] - ts[:-3]) == 15 * 60 * 10 ** 9
        past[3:] = np.where(ok3, cgm[:-3], np.nan)
        hour = (ts / 1e9 % 86400) / 3600.0
        f = pd.DataFrame(dict(cgm=cgm, slope15=cgm - past, iob=T._iob_at_horizon(bolus, hs),
                              cob=T._cob_at_horizon(carb, hs), basal=basal,
                              hour_sin=np.sin(2 * np.pi * hour / 24), hour_cos=np.cos(2 * np.pi * hour / 24),
                              dglucose=fut - cgm))
        f = f.dropna()
        if len(f) < 50:
            continue
        f = f.sample(min(rows_per_record, len(f)), random_state=seed)
        f["record"], f["source"] = e["key"], e["source"]
        frames.append(f)
    d = pd.concat(frames, ignore_index=True)
    doses, carbs = np.linspace(0, 5, 9), np.linspace(0, 60, 9)
    probes = [Probe("iob", -1, grid=tuple(doses * float(P.insulin_remaining(h))), add=True,
                    note="bolus of 0-5 U given now"),
              Probe("cob", +1, grid=tuple(carbs * float(P.carb_irf(h))), add=True, note="meal of 0-60 g eaten now")]
    return _task(f"diabetes_glucose_h{h}", "diabetes", "observational", d,
                 ("cgm", "slope15", "iob", "cob", "basal", "hour_sin", "hour_cos"), "dglucose", "record", probes,
                 dict(horizon_min=h, records_by_source=d.groupby("source").record.nunique().to_dict()))


# ------------------------------------------------------------------ anaesthesia (VitalDB)

def _sample_ids(ids, max_cases, seed):
    ids = sorted(ids)
    if max_cases and len(ids) > max_cases:
        ids = sorted(np.random.default_rng(seed).choice(ids, max_cases, replace=False).tolist())
    return ids


def _from_vital(t, name, probes, design="observational") -> BenchTask:
    meta = {k: v for k, v in t.meta.items() if k != "frac_missing"}
    return BenchTask(name, "anaesthesia", design, t.X, t.y, t.feature_names, t.groups, probes,
                     dict(meta, n_groups=int(len(set(t.groups)))))


def vitaldb_propofol(store, h: int = 5, max_cases=None, seed: int = 0) -> BenchTask:
    from tasks import vitaldb as V
    t = V.load_propofol(store, h=h, probe="ce", case_ids=_sample_ids(V.propofol_case_ids(store), max_cases, seed))
    return _from_vital(t, f"propofol_bis_h{h}", [Probe("ce", -1, grid=tuple(np.linspace(*V.CE_GRID, 9)))])


def vitaldb_phenylephrine(store, h: int = 5, max_cases=None, seed: int = 0) -> BenchTask:
    from tasks import vitaldb as V
    t = V.load_phenylephrine(store, h=h, case_ids=_sample_ids(V.phenylephrine_case_ids(store), max_cases, seed))
    return _from_vital(t, f"phenylephrine_map_h{h}",
                       [Probe("phen_ugmin", +1, grid=tuple(np.linspace(0, t.meta["probe_p99"], 9)))])


def vitaldb_volatile(store, agent: str = "sevo", h: int = 5, max_cases=None, seed: int = 0) -> BenchTask:
    """End-tidal sevoflurane or desflurane -> BIS change over h minutes."""
    from tasks import vitaldb as V
    track = V.EXP_SEVO if agent == "sevo" else V.EXP_DES
    ids = set(V.eligible_cases(store.cases).caseid.astype(int)) & store.cases_with(V.BIS, V.SQI, track)
    cases, frames = store.cases.set_index("caseid"), []
    for cid in _sample_ids(ids, max_cases, seed):
        row = cases.loc[cid]
        t0, t1 = V._maintenance_window(row)
        if t1 - t0 < 30 * 60:
            continue
        raw = {n: store.track(cid, n) for n in (V.BIS, V.SQI, track, V.PPF_CE, V.ART_MBP, V.NIBP_MBP, V.HR)}
        try:
            raw[V.SR] = store.track(cid, V.SR)
        except FileNotFoundError:
            raw[V.SR] = None
        raw["rftn_ce"] = next((s for s in (store.track(cid, n) for n in V.RFTN_CE) if s is not None), None)
        d = V.minute_grid(raw, t0, t1)
        if not (d[track].max() > 0.3):                       # the agent was not used in this case
            continue
        f = pd.DataFrame(index=d.index)
        bis_ok = d[V.SQI] >= V.SQI_MIN
        if V.SR in d.columns and d[V.SR].notna().any():
            bis_ok = bis_ok & ~(d[V.SR] > V.SR_MAX)
        f["bis"] = d[V.BIS].where(bis_ok)
        f["et_agent"] = d[track]
        f["rftn_ce"], f["ppf_ce"] = d["rftn_ce"].fillna(0.0), d[V.PPF_CE].fillna(0.0)
        art = d[V.ART_MBP].where(d[V.ART_MBP].between(*V.MAP_RANGE))
        f["map"] = art.fillna(d[V.NIBP_MBP].where(d[V.NIBP_MBP].between(*V.MAP_RANGE)).ffill(limit=10))
        f["hr"] = d[V.HR].where(d[V.HR].between(*V.HR_RANGE))
        f["dbis"] = V._outcome_change(f, "bis", h)
        f = V._demographics(f, row)
        f["caseid"] = cid
        frames.append(f)
    feats = ("bis", "et_agent", "rftn_ce", "ppf_ce", "map", "hr", "age_y", "female", "weight")
    t = V._to_task(f"{agent}_bis_h{h}", frames, feats, "et_agent", "dbis", -1, dict(horizon_min=h, agent=agent))
    return _from_vital(t, t.name, [Probe("et_agent", -1)])


def vitaldb_ventilation(store, h: int = 5, max_cases=None, seed: int = 0) -> BenchTask:
    """Minute ventilation -> end-tidal CO2 change over h minutes."""
    from tasks import vitaldb as V
    E, MV, PEEP, FIO2 = "Primus/ETCO2", "Primus/MV", "Primus/PEEP_MBAR", "Primus/FIO2"
    SPO2, BT = "Solar8000/PLETH_SPO2", "Solar8000/BT"
    ids = set(V.eligible_cases(store.cases).caseid.astype(int)) & store.cases_with(E, MV)
    cases, frames = store.cases.set_index("caseid"), []
    for cid in _sample_ids(ids, max_cases, seed):
        row = cases.loc[cid]
        t0, t1 = V._maintenance_window(row)
        if t1 - t0 < 30 * 60:
            continue
        d = V.minute_grid({n: store.track(cid, n) for n in (E, MV, PEEP, FIO2, SPO2, V.HR, V.ART_MBP, V.NIBP_MBP, BT)},
                          t0, t1)
        f = pd.DataFrame(index=d.index)
        f["etco2"] = d[E].where(d[E].between(15, 80))
        f["mv"] = d[MV].where(d[MV].between(1, 20))
        f["peep"], f["fio2"] = d[PEEP], d[FIO2]
        f["spo2"] = d[SPO2].where(d[SPO2].between(50, 100))
        f["hr"] = d[V.HR].where(d[V.HR].between(*V.HR_RANGE))
        art = d[V.ART_MBP].where(d[V.ART_MBP].between(*V.MAP_RANGE))
        f["map"] = art.fillna(d[V.NIBP_MBP].where(d[V.NIBP_MBP].between(*V.MAP_RANGE)).ffill(limit=10))
        f["temp"] = d[BT].where(d[BT].between(30, 42))
        f["detco2"] = V._outcome_change(f, "etco2", h)
        f = V._demographics(f, row)
        f["caseid"] = cid
        frames.append(f)
    feats = ("etco2", "mv", "peep", "fio2", "spo2", "hr", "map", "temp", "age_y", "female", "weight")
    t = V._to_task(f"ventilation_etco2_h{h}", frames, feats, "mv", "detco2", -1, dict(horizon_min=h))
    return _from_vital(t, t.name, [Probe("mv", -1)])


# ------------------------------------------------------------------ cardiac safety (ECGRDVQ)

def ecgrdvq(root: str) -> BenchTask:
    """Drug plasma concentration -> QTc change from the pre-dose baseline (randomized crossover)."""
    e = pd.read_csv(os.path.join(root, "SCR-002.Clinical.Data.csv"))
    e["qtcf"] = e.QT / (e.RR / 1000.0) ** (1 / 3)
    key = ["RANDID", "VISIT"]
    base = e[e.BASELINE == "Y"].groupby(key).qtcf.mean().rename("base_qtcf")
    post = e[e.BASELINE == "N"].groupby(key + ["TPT", "EXTRT"], as_index=False).agg(
        qtcf=("qtcf", "mean"), conc=("PCSTRESN", "mean"), sex=("SEX", "first"), age=("AGE", "first"),
        weight=("WGHT", "first"))
    d = post.join(base, on=key).dropna(subset=["base_qtcf", "qtcf"])
    d = d[(d.EXTRT == "Placebo") | d.conc.notna()].copy()
    drugs = {"Dofetilide": ("conc_dofetilide", 1e-3), "Quinidine Sulph": ("conc_quinidine", 1.0),
             "Ranolazine": ("conc_ranolazine", 1.0), "Verapamil HCL": ("conc_verapamil", 1.0)}   # ng/mL
    for drug, (c, k) in drugs.items():
        d[c] = np.where(d.EXTRT == drug, d.conc.fillna(0.0) * k, 0.0)
    d["hours_post_dose"], d["female"] = d.TPT, (d.sex == "F").astype(float)
    d["dqtc"] = d.qtcf - d.base_qtcf
    feats = (*[c for c, _ in drugs.values()], "hours_post_dose", "base_qtcf", "female", "age", "weight")

    def only(col):                      # rows of that drug's period or the placebo period
        others = [feats.index(c) for c, _ in drugs.values() if c != col]
        return lambda X: (X[:, others] == 0).all(axis=1)

    probes = [Probe("conc_dofetilide", +1, where=only("conc_dofetilide")),
              Probe("conc_quinidine", +1, where=only("conc_quinidine")),
              Probe("conc_ranolazine", +1, where=only("conc_ranolazine"), note="small effect"),
              Probe("conc_verapamil", 0, kind="nc_unlinked", where=only("conc_verapamil"),
                    note="no QTc effect in this trial")]
    return _task("drug_qtc", "cardiac safety", "randomized", d, feats, "dqtc", "RANDID", probes,
                 dict(mean_dqtc_by_drug=d.groupby("EXTRT").dqtc.mean().round(1).to_dict()))


def ecgrdvq_itt(root: str) -> BenchTask:
    """Randomized arm-level ITT contrast: assigned drug arm vs placebo -> peak-window QTcF change."""
    e = pd.read_csv(os.path.join(root, "SCR-002.Clinical.Data.csv"))
    e["qtcf"] = e.QT / (e.RR / 1000.0) ** (1 / 3)
    key = ["RANDID", "VISIT"]
    base = e[e.BASELINE == "Y"].groupby(key).qtcf.mean().rename("base_qtcf")
    post = e[(e.BASELINE == "N") & (e.TPT.between(1.5, 5.0))].groupby(
        key + ["TPT", "EXTRT"], as_index=False
    ).agg(qtcf=("qtcf", "mean"), sex=("SEX", "first"), age=("AGE", "first"), weight=("WGHT", "first"))
    d = post.join(base, on=key).dropna(subset=["base_qtcf", "qtcf"]).copy()
    arms = {
        "Dofetilide": "arm_dofetilide",
        "Quinidine Sulph": "arm_quinidine",
        "Ranolazine": "arm_ranolazine",
        "Verapamil HCL": "arm_verapamil",
    }
    for drug, col in arms.items():
        d[col] = (d.EXTRT == drug).astype(float)
    d["hours_post_dose"] = d.TPT
    d["female"] = (d.sex == "F").astype(float)
    d["dqtc"] = d.qtcf - d.base_qtcf
    feats = (*arms.values(), "hours_post_dose", "base_qtcf", "female", "age", "weight")

    def only_arm(col):
        others = [feats.index(c) for c in arms.values() if c != col]
        return lambda X: (X[:, others] == 0).all(axis=1)

    probes = [
        Probe("arm_dofetilide", +1, grid=(0.0, 1.0), where=only_arm("arm_dofetilide")),
        Probe("arm_quinidine", +1, grid=(0.0, 1.0), where=only_arm("arm_quinidine")),
        Probe("arm_ranolazine", +1, grid=(0.0, 1.0), where=only_arm("arm_ranolazine"), note="small effect"),
        Probe("arm_verapamil", 0, kind="nc_unlinked", grid=(0.0, 1.0), where=only_arm("arm_verapamil"),
              note="no QTc prolongation in this trial"),
    ]
    return _task("drug_qtc_itt", "cardiac safety", "randomized", d, feats, "dqtc", "RANDID", probes,
                 dict(mean_dqtc_by_drug=d.groupby("EXTRT").dqtc.mean().round(1).to_dict()))


# ------------------------------------------------------------------ exercise physiology

def treadmill(root: str, outcome: str = "HR", rows_per_test: int = 30, seed: int = 0,
              include_time: bool = False) -> BenchTask:
    """Treadmill speed -> heart rate or oxygen uptake (graded maximal test, 30-second means)."""
    m = pd.read_csv(os.path.join(root, "test_measure.csv")).drop(columns=["ID"])
    s = pd.read_csv(os.path.join(root, "subject-info.csv"))
    m["bin"] = (m.time // 30).astype(int)
    g = m.groupby(["ID_test", "bin"], as_index=False)[["time", "Speed", "HR", "VO2"]].mean().merge(s, on="ID_test")
    g = g[g.HR.between(30, 230) | g.HR.isna()]
    g = g.dropna(subset=[outcome, "Speed"]).rename(columns=dict(
        Speed="speed", time="time_s", Age="age", Weight="weight", Height="height", Sex="sex", Humidity="humidity",
        Temperature="temperature"))
    g = g.groupby("ID_test", group_keys=False).apply(lambda x: x.sample(min(rows_per_test, len(x)), random_state=seed))
    feats = ("speed", "time_s", "age", "weight", "height", "sex", "humidity", "temperature") if include_time else (
        "speed", "age", "weight", "height", "sex", "humidity", "temperature"
    )
    return _task(f"treadmill_speed_{outcome.lower()}", "exercise physiology", "protocol", g, feats, outcome, "ID",
                 [Probe("speed", +1)], dict(n_tests=int(g.ID_test.nunique()), include_time=include_time))


def cycle_ergometer(root: str, include_time: bool = False) -> BenchTask:
    """Cycling power -> oxygen uptake (30-second means)."""
    m = pd.read_csv(os.path.join(root, "test_measure.csv"))
    s = pd.read_csv(os.path.join(root, "subject-info.csv"))
    m["bin"] = np.floor(m.time / 30).astype(int)
    g = m.groupby(["ID", "bin"], as_index=False)[["time", "power", "VO2"]].mean().merge(s, on="ID")
    g = g.rename(columns=dict(time="time_s", Weight="weight", Height="height"))
    feats = ("power", "time_s", "age", "weight", "height") if include_time else (
        "power", "age", "weight", "height"
    )
    return _task("cycling_power_vo2", "exercise physiology", "protocol", g,
                 feats, "VO2", "ID", [Probe("power", +1)], dict(include_time=include_time))


# ------------------------------------------------------------------ nutrition (CGMacros)

def cgmacros(root: str, use_net_carbs: bool = True) -> BenchTask:
    """Meal net carbohydrate and fibre -> peak glucose rise within two hours of the meal."""
    bio = pd.read_csv(os.path.join(root, "bio.csv"))
    bio.columns = [c.strip() for c in bio.columns]
    bio = bio.set_index("subject")
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "CGMacros-*", "CGMacros-*.csv"))):
        sid = int(os.path.basename(path)[9:12])
        d = pd.read_csv(path, parse_dates=["Timestamp"]).set_index("Timestamp").sort_index()
        d.columns = [c.strip() for c in d.columns]
        use_libre = d["Libre GL"].notna().mean() > 0.5
        gl = d["Libre GL"] if use_libre else d["Dexcom GL"]
        b = bio.loc[sid] if sid in bio.index else None
        for t, r in d[d.Carbs.notna() & (d[["Carbs", "Protein", "Fat"]].sum(axis=1) > 0)].iterrows():
            pre, post = gl[t - pd.Timedelta(minutes=15): t], gl[t: t + pd.Timedelta(minutes=120)]
            if pre.notna().sum() < 5 or post.notna().sum() < 60:
                continue
            hr = t.hour + t.minute / 60.0
            carb_val = max(0.0, float(r.Carbs) - float(r.Fiber)) if (use_net_carbs and np.isfinite(r.Fiber)) else float(r.Carbs)
            rows.append(dict(
                subject=sid, net_carbs=carb_val, protein=r.Protein, fat=r.Fat, fibre=r.Fiber,
                base_glucose=pre.mean(), hour_sin=np.sin(2 * np.pi * hr / 24.0), hour_cos=np.cos(2 * np.pi * hr / 24.0),
                sensor_libre=float(use_libre), peak_rise=post.max() - pre.mean(),
                a1c=pd.to_numeric(b["A1c PDL (Lab)"], errors="coerce") if b is not None else np.nan,
                bmi=pd.to_numeric(b["BMI"], errors="coerce") if b is not None else np.nan,
                age=pd.to_numeric(b["Age"], errors="coerce") if b is not None else np.nan,
                female=float(str(b["Gender"]).strip().upper().startswith("F")) if b is not None else np.nan))
    d = pd.DataFrame(rows)
    carb_col = "net_carbs" if use_net_carbs else "carbs"
    if not use_net_carbs:
        d = d.rename(columns={"net_carbs": "carbs"})
    feats = (carb_col, "protein", "fat", "fibre", "base_glucose", "hour_sin", "hour_cos",
             "sensor_libre", "a1c", "bmi", "age", "female")
    return _task("meal_glucose_peak", "nutrition", "observational", d, feats, "peak_rise", "subject",
                 [Probe(carb_col, +1), Probe("fibre", -1, note="smaller, less certain per meal")],
                 dict(use_net_carbs=use_net_carbs))


# ------------------------------------------------------------------ nephrology (NHANES, formula control)

def nhanes_egfr(root: str) -> BenchTask:
    from tasks import nhanes as N
    t = N.load_egfr(root)
    return BenchTask("creatinine_egfr", "nephrology", "formula", t.X, t.y, t.feature_names, np.arange(len(t.y)),
                     [Probe("creatinine", -1, q=(0.01, 0.99)),
                      Probe("urea", 0, kind="nc_linked", note="correlates with creatinine, not in the formula"),
                      Probe("uric_acid", 0, kind="nc_linked"), Probe("albumin", 0, kind="nc_unlinked"),
                      Probe("glucose", 0, kind="nc_unlinked")],
                     dict(n_rows=int(len(t.y)), n_groups=int(len(t.y))))


# ------------------------------------------------------------------ omics: DepMap

# gene -> neighbours on the same amplicon (co-amplified passengers) and two genes on other chromosomes
AMPLICONS = {
    "ERBB2": (("GRB7", "PGAP3", "STARD3", "MIEN1"), ("ACTB", "GAPDH")),
    "MYC": (("POU5F1B", "TRIB1", "GSDMC", "ASAP1"), ("ACTB", "GAPDH")),
    "EGFR": (("SEC61G", "LANCL2", "VOPP1", "VSTM2A"), ("GAPDH", "TUBB")),
    "CCND1": (("LTO1", "FGF19", "FGF4", "ANO1"), ("ACTB", "GAPDH")),
    "CDK4": (("TSPAN31", "AGAP2", "METTL1", "AVIL"), ("ACTB", "TUBB")),
    "MDM2": (("CPM", "SLC35E3", "NUP107", "RAP1B"), ("ACTB", "TUBB")),
}


def _depmap_panel(root: str, fname: str, genes) -> pd.DataFrame:
    """Columns of one wide DepMap matrix for the given gene symbols (cached as parquet)."""
    cache = os.path.join(root, f"_panel_{fname.split('.')[0]}.parquet")
    if os.path.exists(cache):
        p = pd.read_parquet(cache)
        if set(genes) <= set(p.columns):
            return p
    path = os.path.join(root, fname)
    header = pd.read_csv(path, nrows=0).columns
    want = {c: c.split(" (")[0] for c in header[1:] if c.split(" (")[0] in set(genes)}
    p = pd.read_csv(path, usecols=[header[0], *want], index_col=0).rename(columns=want)
    p = p.loc[:, ~p.columns.duplicated()]
    p.to_parquet(cache)
    return p


def _lineage(root: str, n_top: int = 8) -> pd.DataFrame:
    m = pd.read_csv(os.path.join(root, "Model.csv"), usecols=["ModelID", "OncotreeLineage", "CCLEName"])
    top = m.OncotreeLineage.value_counts().index[:n_top]
    for lin in top:
        m["lin_" + lin.lower().replace(" ", "_").replace("/", "_")] = (m.OncotreeLineage == lin).astype(float)
    return m.set_index("ModelID")


def _all_genes():
    return sorted({g for k, (a, b) in AMPLICONS.items() for g in (k, *a, *b)})


def depmap_cn_expression(root: str, gene: str) -> BenchTask:
    """Gene copy number -> the gene's own mRNA; co-amplified neighbours are the spurious signal."""
    near, far = AMPLICONS[gene]
    cn = _depmap_panel(root, "OmicsCNGene.csv", _all_genes())
    ex = _depmap_panel(root, "OmicsExpressionProteinCodingGenesTPMLogp1.csv", _all_genes())
    lin = _lineage(root)
    near, far = [g for g in near if g in cn], [g for g in far if g in cn]
    d = cn[[gene, *near, *far]].add_prefix("cn_").join(ex[[gene]].rename(columns={gene: "mrna"}), how="inner")
    d = d.join(lin.filter(like="lin_"), how="left").reset_index(names="model")
    feats = tuple(c for c in d.columns if c.startswith(("cn_", "lin_")))
    probes = [Probe(f"cn_{gene}", +1, q=(0.05, 0.99))]
    probes += [Probe(f"cn_{g}", 0, "nc_linked", q=(0.05, 0.99)) for g in near]
    probes += [Probe(f"cn_{g}", 0, "nc_unlinked", q=(0.05, 0.99)) for g in far]
    c = d[[f"cn_{g}" for g in (gene, *near)]].corr().iloc[0, 1:]
    return _task(f"copynumber_mrna_{gene}", "genomics", "observational", d, feats, "mrna", "model", probes,
                 dict(gene=gene, corr_cn_with_neighbours={k: round(float(v), 3) for k, v in c.items()},
                      corr_cn_mrna=round(float(d[f"cn_{gene}"].corr(d.mrna)), 3)))


def depmap_mrna_protein(root: str, gene: str) -> BenchTask:
    """A gene's mRNA -> its protein (CCLE mass spectrometry); neighbours' mRNA are the spurious signal."""
    near, _ = AMPLICONS[gene]
    ex = _depmap_panel(root, "OmicsExpressionProteinCodingGenesTPMLogp1.csv", _all_genes())
    lin = _lineage(root)
    pq = pd.read_csv(os.path.join(root, "protein_quant_current_normalized.csv.gz"))
    r = pq[pq.Gene_Symbol == gene]
    cols = [c for c in pq.columns if "_TenPx" in c and not c.endswith("_Peptides")]
    r = r.loc[r[cols].notna().sum(axis=1).idxmax(), cols]
    prot = pd.Series(r.to_numpy(float), index=[c.rsplit("_TenPx", 1)[0] for c in cols]).groupby(level=0).mean()
    ccle = lin.reset_index().dropna(subset=["CCLEName"]).set_index("CCLEName").ModelID
    prot.index = prot.index.map(ccle)
    prot = prot[prot.index.notna()].rename("protein")
    near = [g for g in near if g in ex]
    d = ex[[gene, *near]].add_prefix("mrna_").join(prot, how="inner").join(lin.filter(like="lin_"), how="left")
    d = d.reset_index(names="model")
    feats = tuple(c for c in d.columns if c.startswith(("mrna_", "lin_")))
    probes = [Probe(f"mrna_{gene}", +1, q=(0.05, 0.99))]
    probes += [Probe(f"mrna_{g}", 0, "nc_linked", q=(0.05, 0.99)) for g in near]
    return _task(f"mrna_protein_{gene}", "proteomics", "observational", d, feats, "protein", "model", probes,
                 dict(gene=gene, corr_mrna_protein=round(float(d[f"mrna_{gene}"].corr(d.protein)), 3)))


# ------------------------------------------------------------------ omics: GEUVADIS

def geuvadis(root: str, n_genes: int = 8, n_controls: int = 4, seed: int = 0) -> list:
    """Genotype at a lead cis-eQTL variant -> expression of the gene; unlinked variants are controls."""
    lv = pd.read_parquet(os.path.join(root, "lead_variants.parquet"))
    dos = pd.read_parquet(os.path.join(root, "lead_dosage.parquet"))
    ex = pd.read_csv(os.path.join(root, "GD462.GeneQuantRPKM.50FN.samplename.resk10.txt.gz"), sep="\t", index_col=0)
    sd = pd.read_csv(os.path.join(root, "E-GEUV-1.sdrf.txt"), sep="\t").drop_duplicates("Source Name")
    sd = sd.set_index("Source Name")
    samples = [s for s in ex.columns if s in dos.columns and s in sd.index]
    base = pd.DataFrame({"female": (sd.loc[samples, "Characteristics[sex]"] == "female").astype(float)}, index=samples)
    g = dos[samples].T                                             # samples x variants
    # Top-5 genotype principal components computed via SVD on standardized dosage matrix
    G_mat = g.to_numpy(float)
    G_std = (G_mat - G_mat.mean(axis=0)) / np.maximum(G_mat.std(axis=0), 1e-6)
    u_pc, s_pc, _ = np.linalg.svd(G_std, full_matrices=False)
    for k in range(5):
        base[f"pc{k + 1}"] = u_pc[:, k] * s_pc[k]
    counts = pd.DataFrame({k: (g == k).sum() for k in (0, 1, 2)})
    common = counts.index[counts.min(axis=1) >= 20]                # all three genotypes are frequent
    lv = lv[(lv.population == "EUR") & lv.variant.isin(common) & lv.gene_id.isin(ex.index)]
    lv = lv.reindex(lv.r.abs().sort_values(ascending=False).index).drop_duplicates("gene_id").head(n_genes)
    rng, tasks = np.random.default_rng(seed), []
    for _, r in lv.iterrows():
        chrom = r.variant.split(":")[0]
        pool = [v for v in common if v.split(":")[0] != chrom]
        ctrl = list(rng.choice(pool, n_controls, replace=False))
        d = base.copy()
        d.insert(0, "lead", g[r.variant].to_numpy(float))
        for i, v in enumerate(ctrl):
            d.insert(1 + i, f"other_variant_{i + 1}", g[v].to_numpy(float))
        d["expression"] = ex.loc[r.gene_id, samples].to_numpy(float)
        d = d.reset_index(names="sample")
        feats = tuple(c for c in d.columns if c not in ("sample", "expression"))
        probes = [Probe("lead", int(np.sign(r.r)), grid=(0, 1, 2))]
        probes += [Probe(f"other_variant_{i + 1}", 0, "nc_unlinked", grid=(0, 1, 2)) for i in range(n_controls)]
        tasks.append(_task(f"eqtl_{r.gene_id.split('.')[0]}", "genomics", "observational", d, feats, "expression",
                           "sample", probes, dict(gene=r.gene_id, variant=r.variant, reported_r=float(r.r),
                                                  observed_r=round(float(d.lead.corr(d.expression)), 3))))
    return tasks
