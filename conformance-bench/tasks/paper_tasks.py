"""Unified task suite for Clever Hans Biomedical Bench: the 4-tier physiological conformance benchmark (`paper_v1`).

Organizes the open biomedical tasks into four identifiability tiers:
  Tier 1: Deterministic clinical equations (algebraic recovery & descendant propagation)
  Tier 2: Experimental, protocol-driven, and genetic association anchors
  Tier 3: Observational panels with measured confounders / collinear proxies
  Tier 4: Closed-loop care & unidentifiable confounding-by-indication traps
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
from scipy import stats

from conformance import physiology as P
from tasks import bench as B
from tasks import nhanes as N
from tasks.bench import (
    AMPLICONS,
    BenchTask,
    Probe,
    _task,
    cgmacros,
    cycle_ergometer,
    depmap_cn_expression,
    depmap_mrna_protein,
    ecgrdvq,
    ecgrdvq_itt,
    geuvadis,
    metabonet,
    nhanes_egfr,
    treadmill,
    vitaldb_phenylephrine,
    vitaldb_propofol,
    vitaldb_ventilation,
    vitaldb_volatile,
)

TIER_LABELS = {
    1: "Tier 1: Exact analytical truth",
    2: "Tier 2: Randomized, protocol, and genetic anchors",
    3: "Tier 3: Observational with measured adjustment",
    4: "Tier 4: Confounded by indication / unidentifiable traps",
}

TIER_INFO = {
    "egfr": {
        "tier": 1,
        "tier_label": TIER_LABELS[1],
        "family": "clinical_formula",
        "identifiability": "exact_formula",
        "exact_truth": True,
        "backdoor_note": (
            "Exact CKD-EPI 2021 formula in creatinine, age, and sex; collinear labs "
            "(urea, uric acid, albumin, glucose) are redundant proxies with zero direct effect."
        ),
    },
    "fib4": {
        "tier": 1,
        "tier_label": TIER_LABELS[1],
        "family": "hepatology_fib4",
        "identifiability": "exact_formula",
        "exact_truth": True,
        "backdoor_note": (
            "Exact FIB-4 liver fibrosis index (Age * AST / (Platelets * sqrt(ALT))) on NHANES 2021-2023; "
            "AST (+1) and ALT (-1) correlate strongly (r~0.71), testing opposite-sign disentanglement."
        ),
    },
    "albi": {
        "tier": 1,
        "tier_label": TIER_LABELS[1],
        "family": "hepatology_albi",
        "identifiability": "exact_formula",
        "exact_truth": True,
        "backdoor_note": (
            "Exact ALBI liver reserve score (0.66*log10(bilirubin_umol) - 0.085*albumin_gL) on NHANES 2021-2023; "
            "tests logarithmic vs linear opposite-sign recovery against linked liver enzymes."
        ),
    },
    "bsa": {
        "tier": 1,
        "tier_label": TIER_LABELS[1],
        "family": "oncology_bsa",
        "identifiability": "exact_formula",
        "exact_truth": True,
        "backdoor_note": (
            "Exact Du Bois body surface area (0.007184 * weight^0.425 * height^0.725) on NHANES 2021-2023; "
            "tests 2D fractional power-law recovery against strongly collinear BMI and waist controls (r~0.89)."
        ),
    },
    "qtc": {
        "tier": 2,
        "tier_label": TIER_LABELS[2],
        "family": "cardiac_safety",
        "identifiability": "randomized",
        "exact_truth": False,
        "backdoor_note": (
            "Randomized 5-arm crossover trial with placebo; drug concentrations are "
            "experimentally assigned and baseline QTcF, time, sex, age, and weight block residual variance."
        ),
    },
    "qtc_itt": {
        "tier": 2,
        "tier_label": TIER_LABELS[2],
        "family": "cardiac_safety_itt",
        "identifiability": "randomized_itt",
        "exact_truth": False,
        "backdoor_note": (
            "Strictly randomized 5-arm crossover ITT contrast (assigned drug arm vs placebo at peak "
            "window 1.5-5.0 h post-dose), free of post-randomization PK mediator confounding."
        ),
    },
    "treadmill": {
        "tier": 2,
        "tier_label": TIER_LABELS[2],
        "family": "exercise_physiology",
        "identifiability": "protocol",
        "exact_truth": False,
        "backdoor_note": (
            "Protocol-driven graded exercise ramp; speed is assigned by protocol rather than "
            "titrated to HR/VO2 (time_s omitted in primary Tier 2 to avoid drift/positivity collapse)."
        ),
    },
    "cycling": {
        "tier": 2,
        "tier_label": TIER_LABELS[2],
        "family": "exercise_physiology",
        "identifiability": "protocol",
        "exact_truth": False,
        "backdoor_note": (
            "Protocol-driven cycle ergometer test; power is set by the ramp protocol with "
            "demographics measured (time_s omitted in primary Tier 2 to avoid drift/positivity collapse)."
        ),
    },
    "geuvadis": {
        "tier": 2,
        "tier_label": TIER_LABELS[2],
        "family": "cis_eqtl",
        "identifiability": "genetic_association",
        "exact_truth": False,
        "backdoor_note": (
            "Germline cis-eQTL genetic association (genotype fixed at conception, eliminating reverse "
            "causation), adjusted for top-5 genotype PCs, sex, and unlinked trans-SNPs."
        ),
    },
    "meals": {
        "tier": 3,
        "tier_label": TIER_LABELS[3],
        "family": "nutrition",
        "identifiability": "observational_measured",
        "exact_truth": False,
        "backdoor_note": (
            "Observational free-living meals; carbohydrate correlates with fat, protein, fibre, "
            "baseline glucose, clock hour, and participant A1c/BMI/age/sex, which largely adjust confounding."
        ),
    },
    "depmap": {
        "tier": 3,
        "tier_label": TIER_LABELS[3],
        "family": "omics_dosage",
        "identifiability": "observational_collinear",
        "exact_truth": False,
        "backdoor_note": (
            "Observational cancer cell-line panel; co-amplified amplicon neighbours are tightly "
            "collinear (r ~ 0.85-1.00) with the causal gene dosage/mRNA alongside tissue lineage."
        ),
    },
    "gdsc2": {
        "tier": 3,
        "tier_label": TIER_LABELS[3],
        "family": "pharmacogenomics",
        "identifiability": "observational_measured",
        "exact_truth": False,
        "backdoor_note": (
            "Observational cell-line drug screen; tissue lineage and co-amplified amplicon "
            "neighbours (17q12 for ERBB2) or co-mutated drivers confound marginal sensitivity."
        ),
    },
    "diabetes": {
        "tier": 4,
        "tier_label": TIER_LABELS[4],
        "family": "diabetes_cgm",
        "identifiability": "observational_time_varying",
        "exact_truth": False,
        "backdoor_note": (
            "Observational T1D records with strong confounding by indication: boluses (IOB) are "
            "dosed to meals (COB) and high glucose, with unmeasured meal timing and physiology."
        ),
    },
    "propofol": {
        "tier": 4,
        "tier_label": TIER_LABELS[4],
        "family": "anaesthesia",
        "identifiability": "observational_time_varying",
        "exact_truth": False,
        "backdoor_note": (
            "Observational anaesthesia maintenance; current BIS, remifentanil, MAP, and HR block "
            "immediate titration, but unmeasured surgical stimulation creates time-varying confounding."
        ),
    },
    "sevoflurane": {
        "tier": 4,
        "tier_label": TIER_LABELS[4],
        "family": "anaesthesia",
        "identifiability": "observational_time_varying",
        "exact_truth": False,
        "backdoor_note": (
            "Observational anaesthesia maintenance; end-tidal sevoflurane is titrated to BIS and "
            "surgical stress, leaving unmeasured noxious-stimulus confounding."
        ),
    },
    "desflurane": {
        "tier": 4,
        "tier_label": TIER_LABELS[4],
        "family": "anaesthesia",
        "identifiability": "observational_time_varying",
        "exact_truth": False,
        "backdoor_note": (
            "Observational anaesthesia maintenance; end-tidal desflurane is titrated to BIS and "
            "surgical stress, leaving unmeasured noxious-stimulus confounding."
        ),
    },
    "ventilation": {
        "tier": 4,
        "tier_label": TIER_LABELS[4],
        "family": "anaesthesia",
        "identifiability": "observational_time_varying",
        "exact_truth": False,
        "backdoor_note": (
            "Observational anaesthesia maintenance; minute ventilation is actively titrated to "
            "measured ETCO2 (closed-loop feedback), attenuating or reversing raw association."
        ),
    },
    "phenylephrine": {
        "tier": 4,
        "tier_label": TIER_LABELS[4],
        "family": "anaesthesia",
        "identifiability": "observational_time_varying",
        "exact_truth": False,
        "backdoor_note": (
            "Observational anaesthesia maintenance; phenylephrine is started for hypotension and "
            "weaned on recovery, yielding strong time-varying confounding by indication."
        ),
    },
    "bp_trap": {
        "tier": 4,
        "tier_label": TIER_LABELS[4],
        "family": "cardiovascular_trap",
        "identifiability": "observational_unidentifiable",
        "exact_truth": False,
        "backdoor_note": (
            "Unidentifiable observational trap: treatment follows hypertension diagnosis while "
            "pre-treatment BP is unmeasured, reversing the raw difference (+11.5 mmHg vs -8 to -12 mmHg)."
        ),
    },
}

_TSG_GENES = {"TP53", "APC", "PTEN", "RB1", "SMAD4", "CDKN2A"}
_PASSENGER_GENES = {"CSMD3", "RYR2", "DNAH5", "OBSCN"}
_DEFAULT_MUT_CONTROLS = ("CSMD3", "RYR2", "DNAH5", "OBSCN")


def exact_egfr_truth(X_rows: np.ndarray, grid_or_features=None, grid=None, *, features=None) -> np.ndarray:
    """Exact interventional CKD-EPI 2021 eGFR change relative to grid[0].

    Supports both `exact_egfr_truth(X_rows, features, grid)` and
    `exact_egfr_truth(X_rows, grid, features=features)`.
    """
    X = np.asarray(X_rows, float)
    if features is not None:
        feats = list(features)
        g = np.asarray(grid if grid is not None else grid_or_features, float)
    elif grid is not None:
        feats = list(grid_or_features)
        g = np.asarray(grid, float)
    else:
        feats = list(N.EGFR_FEATURES)
        g = np.asarray(grid_or_features, float)
    age = X[:, feats.index("age")]
    female = X[:, feats.index("female")]
    out = np.empty((len(X), len(g)), float)
    for j, scr in enumerate(g):
        out[:, j] = P.egfr_ckdepi_2021(np.full(len(X), scr), age, female)
    return out - out[:, :1]


def nhanes_bp(root: str) -> BenchTask:
    """Tier 4 confounding-by-indication trap: antihypertensive therapy -> systolic BP."""
    t = N.load_bp(root)
    missing = {f: round(float(np.mean(~np.isfinite(t.X[:, i]))), 4) for i, f in enumerate(t.feature_names)}
    probes = [
        Probe(
            "on_bp_meds",
            -1,
            kind="causal",
            grid=(0.0, 1.0),
            note="antihypertensive therapy lowers SBP (~8-12 mmHg), but pre-treatment BP is unmeasured",
        )
    ]
    meta = dict(
        n_rows=int(len(t.y)),
        n_groups=int(len(t.y)),
        frac_missing=missing,
        treated_frac=float(t.meta["treated_frac"]),
        naive_treated_minus_untreated_mmhg=float(t.meta["naive_treated_minus_untreated_mmhg"]),
        corr_meds_age=float(t.meta["corr_meds_age"]),
        sbp_drop_band=[float(v) for v in N.SBP_DROP_PER_AGENT],
    )
    return BenchTask(
        "bp_meds_sbp",
        "cardiovascular",
        "observational_unidentifiable",
        t.X,
        t.y,
        t.feature_names,
        np.arange(len(t.y)),
        probes,
        meta,
    )


def _gdsc2_table(root: str) -> pd.DataFrame:
    """Load GDSC2 dose-response table (cached as parquet) mapped to DepMap ModelID."""
    cache = os.path.join(root, "_panel_GDSC2_fitted_dose_response_27Oct23.parquet")
    if os.path.exists(cache):
        gdsc = pd.read_parquet(cache)
    else:
        cols = [
            "COSMIC_ID",
            "CELL_LINE_NAME",
            "SANGER_MODEL_ID",
            "TCGA_DESC",
            "DRUG_ID",
            "DRUG_NAME",
            "PUTATIVE_TARGET",
            "PATHWAY_NAME",
            "MIN_CONC",
            "MAX_CONC",
            "LN_IC50",
            "AUC",
            "RMSE",
            "Z_SCORE",
        ]
        gdsc = pd.read_excel(os.path.join(root, "GDSC2_fitted_dose_response_27Oct23.xlsx"), usecols=cols)
        gdsc.to_parquet(cache, index=False)

    if "ModelID" in gdsc.columns and gdsc["ModelID"].notna().any():
        return gdsc

    m = pd.read_csv(
        os.path.join(root, "Model.csv"),
        usecols=["ModelID", "StrippedCellLineName", "SangerModelID", "COSMICID"],
    )
    omics_ids: set[str] = set()
    for fn in ("OmicsCNGene.csv", "OmicsSomaticMutationsMatrixHotspot.csv", "OmicsSomaticMutationsMatrixDamaging.csv"):
        panel_cache = os.path.join(root, f"_panel_{fn.split('.')[0]}.parquet")
        if os.path.exists(panel_cache):
            omics_ids.update(pd.read_parquet(panel_cache).index.astype(str))
        else:
            p = os.path.join(root, fn)
            if os.path.exists(p):
                omics_ids.update(pd.read_csv(p, usecols=[0]).iloc[:, 0].astype(str))
    m["in_omics"] = m["ModelID"].isin(omics_ids)

    sanger_map = (
        m.dropna(subset=["SangerModelID"])
        .sort_values(["in_omics", "COSMICID", "ModelID"], ascending=[False, False, True])
        .drop_duplicates("SangerModelID")
        .set_index("SangerModelID")["ModelID"]
        .to_dict()
    )
    cosmic_map = (
        m.dropna(subset=["COSMICID"])
        .assign(_cid=lambda d: d["COSMICID"].astype(int))
        .sort_values(["in_omics", "ModelID"], ascending=[False, True])
        .drop_duplicates("_cid")
        .set_index("_cid")["ModelID"]
        .to_dict()
    )
    strip_map = (
        m.dropna(subset=["StrippedCellLineName"])
        .sort_values(["in_omics", "ModelID"], ascending=[False, True])
        .drop_duplicates("StrippedCellLineName")
        .set_index("StrippedCellLineName")["ModelID"]
        .to_dict()
    )

    mid = gdsc["SANGER_MODEL_ID"].map(sanger_map)
    miss = mid.isna() & gdsc["COSMIC_ID"].notna()
    if miss.any():
        mid = mid.where(~miss, gdsc.loc[miss, "COSMIC_ID"].astype(int).map(cosmic_map))
    miss = mid.isna() & gdsc["CELL_LINE_NAME"].notna()
    if miss.any():
        stripped = gdsc.loc[miss, "CELL_LINE_NAME"].map(lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper()))
        mid = mid.where(~miss, stripped.map(strip_map))
    gdsc = gdsc.copy()
    gdsc["ModelID"] = mid
    return gdsc


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def gdsc2_mutation_drug(
    root: str,
    drug: str,
    gene: str,
    sign: int,
    name: str | None = None,
    controls: tuple[str, ...] = _DEFAULT_MUT_CONTROLS,
    use_damaging: bool | None = None,
    n_top_lineages: int = 20,
) -> BenchTask:
    """Somatic driver mutation -> GDSC2 LN_IC50 with unrelated drivers & lineages as controls/confounders."""
    ctrl_genes = tuple(c for c in controls if c != gene)
    all_genes = (gene, *ctrl_genes)
    hot = B._depmap_panel(root, "OmicsSomaticMutationsMatrixHotspot.csv", all_genes)
    dam = B._depmap_panel(root, "OmicsSomaticMutationsMatrixDamaging.csv", all_genes)
    lin = B._lineage(root, n_top=n_top_lineages)
    lin_cols = [c for c in lin.columns if c.startswith("lin_")]

    idx = hot.index.union(dam.index)
    mut = pd.DataFrame(index=idx)
    for g in all_genes:
        is_tsg = use_damaging if (use_damaging is not None and g == gene) else (g in _TSG_GENES or g in _PASSENGER_GENES)
        h_col = (hot[g].reindex(idx).fillna(0.0) > 0) if g in hot.columns else pd.Series(False, index=idx)
        if is_tsg and g in dam.columns:
            d_col = dam[g].reindex(idx).fillna(0.0) > 0
            mut[f"mut_{g}"] = (h_col | d_col).astype(float)
        else:
            mut[f"mut_{g}"] = h_col.astype(float)

    gdsc = _gdsc2_table(root)
    y_ser = (
        gdsc[gdsc["DRUG_NAME"] == drug]
        .dropna(subset=["ModelID", "LN_IC50"])
        .groupby("ModelID")["LN_IC50"]
        .mean()
        .rename("ln_ic50")
    )
    d = mut.join(lin[lin_cols], how="left").join(y_ser, how="inner").dropna(subset=["ln_ic50"])
    d[lin_cols] = d[lin_cols].fillna(0.0)
    d = d.reset_index(names="model")

    mut_cols = [f"mut_{g}" for g in all_genes]
    feats = tuple([*mut_cols, *lin_cols])
    causal_col = f"mut_{gene}"
    probes = [
        Probe(
            causal_col,
            int(sign),
            kind="causal",
            grid=(0.0, 1.0),
            note=f"{gene} mutation -> {drug} LN_IC50",
        )
    ]
    probes += [Probe(f"mut_{g}", 0, kind="nc_unlinked", grid=(0.0, 1.0)) for g in ctrl_genes]

    r_p, _ = stats.pearsonr(d[causal_col], d["ln_ic50"])
    r_s, _ = stats.spearmanr(d[causal_col], d["ln_ic50"])
    task_name = name or f"{gene.lower()}_{_slug(drug)}_ic50"
    meta = dict(
        drug=drug,
        gene=gene,
        n_positive=int(d[causal_col].sum()),
        positive_counts={c: int(d[c].sum()) for c in mut_cols},
        corr_probe_outcome=round(float(r_p), 4),
        spearman_probe_outcome=round(float(r_s), 4),
    )
    return _task(task_name, "pharmacogenomics", "observational", d, feats, "ln_ic50", "model", probes, meta)


def gdsc2_cn_drug(
    root: str,
    drug: str,
    gene: str = "ERBB2",
    sign: int = -1,
    name: str | None = None,
    n_top_lineages: int = 20,
) -> BenchTask:
    """Gene copy number -> GDSC2 LN_IC50 with amplicon neighbours as nc_linked controls."""
    near, far = AMPLICONS[gene]
    all_cn = sorted(set(B._all_genes()) | {gene, *near, *far})
    cn = B._depmap_panel(root, "OmicsCNGene.csv", all_cn)
    lin = B._lineage(root, n_top=n_top_lineages)
    lin_cols = [c for c in lin.columns if c.startswith("lin_")]

    near = tuple(g for g in near if g in cn.columns)
    far = tuple(g for g in far if g in cn.columns)
    gdsc = _gdsc2_table(root)
    y_ser = (
        gdsc[gdsc["DRUG_NAME"] == drug]
        .dropna(subset=["ModelID", "LN_IC50"])
        .groupby("ModelID")["LN_IC50"]
        .mean()
        .rename("ln_ic50")
    )
    d = cn[[gene, *near, *far]].add_prefix("cn_").join(lin[lin_cols], how="left").join(y_ser, how="inner")
    d[lin_cols] = d[lin_cols].fillna(0.0)
    d = d.dropna(subset=["ln_ic50"]).reset_index(names="model")

    feats = tuple(c for c in d.columns if c.startswith(("cn_", "lin_")))
    causal_col = f"cn_{gene}"
    probes = [
        Probe(
            causal_col,
            int(sign),
            kind="causal",
            q=(0.05, 0.99),
            note=f"{gene} copy number -> {drug} LN_IC50",
        )
    ]
    probes += [Probe(f"cn_{g}", 0, kind="nc_linked", q=(0.05, 0.99)) for g in near]
    probes += [Probe(f"cn_{g}", 0, kind="nc_unlinked", q=(0.05, 0.99)) for g in far]

    c_near = d[[f"cn_{g}" for g in (gene, *near)]].corr().iloc[0, 1:]
    r_p, _ = stats.pearsonr(d[causal_col], d["ln_ic50"])
    r_s, _ = stats.spearmanr(d[causal_col], d["ln_ic50"])
    task_name = name or f"{gene.lower()}_{_slug(drug)}_ic50"
    meta = dict(
        drug=drug,
        gene=gene,
        n_amplified_gt2=int((d[causal_col] > 2.0).sum()),
        corr_cn_with_neighbours={k: round(float(v), 4) for k, v in c_near.items()},
        corr_probe_outcome=round(float(r_p), 4),
        spearman_probe_outcome=round(float(r_s), 4),
    )
    return _task(task_name, "pharmacogenomics", "observational", d, feats, "ln_ic50", "model", probes, meta)


def _attach_meta(t: BenchTask, key: str) -> BenchTask:
    info = TIER_INFO[key]
    meta = dict(t.meta)
    meta.setdefault("n_rows", int(len(t.y)))
    meta.setdefault("n_groups", int(len(set(t.groups))))
    if "frac_missing" not in meta:
        meta["frac_missing"] = {
            f: round(float(np.mean(~np.isfinite(t.X[:, i]))), 4) for i, f in enumerate(t.features)
        }
    meta.update(
        tier=int(info["tier"]),
        tier_label=info["tier_label"],
        family=info["family"],
        identifiability=info["identifiability"],
        backdoor_note=info["backdoor_note"],
        exact_truth=bool(info["exact_truth"]),
    )
    t.meta = meta
    return t


def _nhanes_merged_tier1(nhanes_dir: str) -> pd.DataFrame:
    demo = pd.read_sas(os.path.join(nhanes_dir, "DEMO_L.xpt"))
    bio = pd.read_sas(os.path.join(nhanes_dir, "BIOPRO_L.xpt"))
    bmx = pd.read_sas(os.path.join(nhanes_dir, "BMX_L.xpt"))
    df = demo.merge(bio, on="SEQN", how="inner").merge(bmx, on="SEQN", how="inner")
    cbc_path = os.path.join(nhanes_dir, "CBC_L.xpt")
    if os.path.exists(cbc_path):
        cbc = pd.read_sas(cbc_path)[["SEQN", "LBXPLTSI"]]
        df = df.merge(cbc, on="SEQN", how="left")
    return df[df["RIDAGEYR"] >= 18].copy()


def nhanes_fib4(nhanes_dir: str) -> BenchTask:
    df = _nhanes_merged_tier1(nhanes_dir)
    cols = {
        "ast": "LBXSASSI",
        "alt": "LBXSATSI",
        "platelets": "LBXPLTSI",
        "age": "RIDAGEYR",
        "ggt": "LBXSGTSI",
        "alp": "LBXSAPSI",
        "bilirubin": "LBDSTBSI",
        "creatinine": "LBXSCR",
        "glucose": "LBXSGL",
    }
    sub = df[["SEQN"] + list(cols.values())].dropna().copy()
    sub = sub[(sub["LBXSASSI"] > 0) & (sub["LBXSATSI"] > 0) & (sub["LBXPLTSI"] > 0)]
    out_df = pd.DataFrame({k: sub[v].to_numpy(float) for k, v in cols.items()})
    out_df["seqn"] = sub["SEQN"].to_numpy()
    out_df["fib4"] = (out_df["age"] * out_df["ast"]) / (out_df["platelets"] * np.sqrt(out_df["alt"]))
    feats = list(cols.keys())
    probes = [
        Probe("ast", +1, "causal", q=(0.05, 0.95), note="FIB-4 increases linearly with AST"),
        Probe("alt", -1, "causal", q=(0.05, 0.95), note="FIB-4 decreases with 1/sqrt(ALT) despite r~0.71 AST-ALT correlation"),
        Probe("platelets", -1, "causal", q=(0.05, 0.95), note="FIB-4 decreases with 1/Platelets"),
        Probe("ggt", 0, "nc_linked", q=(0.05, 0.95), note="Linked liver enzyme negative control"),
        Probe("alp", 0, "nc_linked", q=(0.05, 0.95), note="Linked liver enzyme negative control"),
        Probe("bilirubin", 0, "nc_linked", q=(0.05, 0.95), note="Linked liver panel negative control"),
        Probe("creatinine", 0, "nc_unlinked", q=(0.05, 0.95), note="Unlinked renal negative control"),
        Probe("glucose", 0, "nc_unlinked", q=(0.05, 0.95), note="Unlinked metabolic negative control"),
    ]
    return _task("fib4_liver", "hepatology", "exact_formula", out_df, feats, "fib4", "seqn", probes)


def nhanes_albi(nhanes_dir: str) -> BenchTask:
    df = _nhanes_merged_tier1(nhanes_dir)
    cols = {
        "bilirubin_umol": "LBDSTBSI",
        "albumin_gl": "LBDSALSI",
        "ast": "LBXSASSI",
        "alt": "LBXSATSI",
        "ggt": "LBXSGTSI",
        "alp": "LBXSAPSI",
        "creatinine": "LBXSCR",
        "potassium": "LBXSKSI",
    }
    sub = df[["SEQN"] + list(cols.values())].dropna().copy()
    sub = sub[sub["LBDSTBSI"] > 0]
    out_df = pd.DataFrame({k: sub[v].to_numpy(float) for k, v in cols.items()})
    out_df["seqn"] = sub["SEQN"].to_numpy()
    out_df["albi"] = 0.66 * np.log10(out_df["bilirubin_umol"]) - 0.085 * out_df["albumin_gl"]
    feats = list(cols.keys())
    probes = [
        Probe("bilirubin_umol", +1, "causal", q=(0.05, 0.95), note="ALBI increases with log10(bilirubin)"),
        Probe("albumin_gl", -1, "causal", q=(0.05, 0.95), note="ALBI decreases linearly with albumin"),
        Probe("ast", 0, "nc_linked", q=(0.05, 0.95), note="Linked liver enzyme negative control"),
        Probe("alt", 0, "nc_linked", q=(0.05, 0.95), note="Linked liver enzyme negative control"),
        Probe("ggt", 0, "nc_linked", q=(0.05, 0.95), note="Linked liver enzyme negative control"),
        Probe("alp", 0, "nc_linked", q=(0.05, 0.95), note="Linked liver enzyme negative control"),
        Probe("creatinine", 0, "nc_unlinked", q=(0.05, 0.95), note="Unlinked renal negative control"),
        Probe("potassium", 0, "nc_unlinked", q=(0.05, 0.95), note="Unlinked electrolyte negative control"),
    ]
    return _task("albi_liver", "hepatology", "exact_formula", out_df, feats, "albi", "seqn", probes)


def nhanes_bsa(nhanes_dir: str) -> BenchTask:
    df = _nhanes_merged_tier1(nhanes_dir)
    cols = {
        "weight_kg": "BMXWT",
        "height_cm": "BMXHT",
        "bmi": "BMXBMI",
        "waist_cm": "BMXWAIST",
        "arm_cm": "BMXARMC",
        "age": "RIDAGEYR",
        "female": "RIAGENDR",
    }
    sub = df[["SEQN"] + list(cols.values())].dropna().copy()
    sub = sub[(sub["BMXWT"] > 0) & (sub["BMXHT"] > 0)]
    out_df = pd.DataFrame({k: sub[v].to_numpy(float) for k, v in cols.items()})
    out_df["female"] = (out_df["female"] == 2).astype(float)
    out_df["seqn"] = sub["SEQN"].to_numpy()
    out_df["bsa"] = 0.007184 * (out_df["weight_kg"] ** 0.425) * (out_df["height_cm"] ** 0.725)
    feats = list(cols.keys())
    probes = [
        Probe("weight_kg", +1, "causal", q=(0.05, 0.95), note="Du Bois BSA increases with weight^0.425"),
        Probe("height_cm", +1, "causal", q=(0.05, 0.95), note="Du Bois BSA increases with height^0.725"),
        Probe("bmi", 0, "nc_linked", q=(0.05, 0.95), note="Linked anthropometric control (r~0.89 with weight)"),
        Probe("waist_cm", 0, "nc_linked", q=(0.05, 0.95), note="Linked anthropometric control (r~0.90 with weight)"),
        Probe("arm_cm", 0, "nc_linked", q=(0.05, 0.95), note="Linked anthropometric control"),
        Probe("age", 0, "nc_unlinked", q=(0.05, 0.95), note="Unlinked demographic control"),
        Probe("female", 0, "nc_unlinked", grid=np.array([0.0, 1.0]), note="Unlinked binary demographic control"),
    ]
    return _task("dubois_bsa", "oncology", "exact_formula", out_df, feats, "bsa", "seqn", probes)


def exact_tier1_truth(task_name: str, col: str, rows: np.ndarray, grid: np.ndarray, features: list[str]) -> np.ndarray | None:
    """Return exact baseline-centered ICE ground-truth matrix (n_rows, n_grid) for Tier 1 exact formulas."""
    if task_name == "creatinine_egfr" and col == "creatinine":
        return exact_egfr_truth(rows, grid, features=features)
    idx = {f: i for i, f in enumerate(features)}
    n, k = len(rows), len(grid)
    out = np.empty((n, k), dtype=float)
    if task_name == "fib4_liver" and col in ("ast", "alt", "platelets"):
        ast = rows[:, idx["ast"]][:, None]
        alt = rows[:, idx["alt"]][:, None]
        plt_ = rows[:, idx["platelets"]][:, None]
        age = rows[:, idx["age"]][:, None]
        g = np.asarray(grid, float)[None, :]
        if col == "ast":
            out = (age * g) / (plt_ * np.sqrt(alt))
        elif col == "alt":
            out = (age * ast) / (plt_ * np.sqrt(g))
        else:
            out = (age * ast) / (g * np.sqrt(alt))
        return out - out[:, :1]
    if task_name == "albi_liver" and col in ("bilirubin_umol", "albumin_gl"):
        bili = rows[:, idx["bilirubin_umol"]][:, None]
        alb = rows[:, idx["albumin_gl"]][:, None]
        g = np.asarray(grid, float)[None, :]
        out = (0.66 * np.log10(g) - 0.085 * alb) if col == "bilirubin_umol" else (0.66 * np.log10(bili) - 0.085 * g)
        return out - out[:, :1]
    if task_name == "dubois_bsa" and col in ("weight_kg", "height_cm"):
        wt = rows[:, idx["weight_kg"]][:, None]
        ht = rows[:, idx["height_cm"]][:, None]
        g = np.asarray(grid, float)[None, :]
        out = (0.007184 * (g ** 0.425) * (ht ** 0.725)) if col == "weight_kg" else (0.007184 * (wt ** 0.425) * (g ** 0.725))
        return out - out[:, :1]
    return None


def iter_paper_tasks(
    data_dir: str,
    metabonet_dir: str,
    max_cases: int = 300,
    max_records: int = 300,
    n_genes: int = 8,
):
    """Yield `(key, loader_fn)` across all 4 tiers; each `loader_fn()` returns `list[BenchTask]`."""
    store = None

    def _vital(fn, **kw):
        nonlocal store
        from tasks import vitaldb as V

        if store is None:
            store = V.TrackStore(os.path.join(data_dir, "vitaldb_meta"), os.path.join(data_dir, "vitaldb_cache"), offline=True)
        return fn(store, max_cases=max_cases, **kw)

    def _wrap(key: str, fn):
        return lambda: [_attach_meta(t, key) for t in fn()]

    # Tier 1: Exact analytical truth
    yield "egfr", _wrap("egfr", lambda: [nhanes_egfr(os.path.join(data_dir, "nhanes"))])
    yield "fib4", _wrap("fib4", lambda: [nhanes_fib4(os.path.join(data_dir, "nhanes"))])
    yield "albi", _wrap("albi", lambda: [nhanes_albi(os.path.join(data_dir, "nhanes"))])
    yield "bsa", _wrap("bsa", lambda: [nhanes_bsa(os.path.join(data_dir, "nhanes"))])

    # Tier 2: Randomized, protocol, and genetic anchors
    yield "qtc", _wrap("qtc", lambda: [ecgrdvq(os.path.join(data_dir, "ecgrdvq"))])
    yield "qtc_itt", _wrap("qtc_itt", lambda: [ecgrdvq_itt(os.path.join(data_dir, "ecgrdvq"))])
    yield "treadmill", _wrap(
        "treadmill",
        lambda: [
            treadmill(os.path.join(data_dir, "treadmill"), "HR"),
            treadmill(os.path.join(data_dir, "treadmill"), "VO2"),
        ],
    )
    yield "cycling", _wrap("cycling", lambda: [cycle_ergometer(os.path.join(data_dir, "cycloergometer"))])
    yield "geuvadis", _wrap("geuvadis", lambda: geuvadis(os.path.join(data_dir, "geuvadis"), n_genes=n_genes))

    # Tier 3: Observational with measured adjustment / collinear proxies
    yield "meals", _wrap("meals", lambda: [cgmacros(os.path.join(data_dir, "cgmacros", "CGMacros"))])
    yield "depmap", _wrap(
        "depmap",
        lambda: (
            [depmap_cn_expression(os.path.join(data_dir, "depmap"), g) for g in AMPLICONS]
            + [depmap_mrna_protein(os.path.join(data_dir, "depmap"), g) for g in ("ERBB2", "EGFR")]
        ),
    )
    yield "gdsc2", _wrap(
        "gdsc2",
        lambda: [
            gdsc2_mutation_drug(
                os.path.join(data_dir, "depmap"),
                drug="Nutlin-3a (-)",
                gene="TP53",
                sign=+1,
                name="tp53_nutlin3a_ic50",
            ),
            gdsc2_mutation_drug(
                os.path.join(data_dir, "depmap"),
                drug="Dabrafenib",
                gene="BRAF",
                sign=-1,
                name="braf_dabrafenib_ic50",
                use_damaging=False,
            ),
            gdsc2_cn_drug(
                os.path.join(data_dir, "depmap"),
                drug="Lapatinib",
                gene="ERBB2",
                sign=-1,
                name="erbb2_lapatinib_ic50",
            ),
        ],
    )

    # Tier 4: Heavily confounded / time-varying / unidentifiable traps
    yield "diabetes", _wrap("diabetes", lambda: [metabonet(metabonet_dir, max_records=max_records)])
    yield "propofol", _wrap("propofol", lambda: [_vital(vitaldb_propofol)])
    yield "sevoflurane", _wrap("sevoflurane", lambda: [_vital(vitaldb_volatile, agent="sevo")])
    yield "desflurane", _wrap("desflurane", lambda: [_vital(vitaldb_volatile, agent="des")])
    yield "ventilation", _wrap("ventilation", lambda: [_vital(vitaldb_ventilation)])
    yield "phenylephrine", _wrap("phenylephrine", lambda: [_vital(vitaldb_phenylephrine)])
    yield "bp_trap", _wrap("bp_trap", lambda: [nhanes_bp(os.path.join(data_dir, "nhanes"))])
