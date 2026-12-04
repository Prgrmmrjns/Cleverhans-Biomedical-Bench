"""Clever Hans Biomedical Bench statistical analysis, LaTeX table generation, and publication figure plotting for paper_v1.

Reads completed benchmark outputs in:
  conformance-bench/results/paper_v1/
Writes outputs to:
  manuscript_bench/tables/summary_stats.json
  manuscript_bench/tables/table1_tasks.tex
  manuscript_bench/tables/table2_tier_summary.tex
  manuscript_bench/tables/table3_controls_and_exact.tex
  manuscript_bench/tables/supp_all_tasks.tex
  manuscript_bench/figs/fig1_framework_and_curves.{pdf,png} ... fig6_tier1_exact_and_finetune.{pdf,png}
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
RESULTS_DIR = BENCH_DIR / "results" / "paper_v1"
CACHE_DIR = RESULTS_DIR / "_task_cache"
ICE_DIR = RESULTS_DIR / "ice"

OUT_ROOT = REPO_ROOT / "manuscript_bench"
TABLES_DIR = OUT_ROOT / "tables"
FIGS_DIR = OUT_ROOT / "figs"

SEEDS = [0, 1, 2]
N_BOOT = 2000
BOOT_SEED = 2026

MAIN_MODELS = [
    "linear",
    "ridge",
    "rf",
    "ebm",
    "xgboost",
    "xgb_tuned",
    "xgb_mono",
    "lightgbm",
    "catboost",
    "catboost_tuned",
    "tabm",
    "dowhy_gcm",
    "econml_dml",
    "econml_spline",
    "tabpfn3_local",
    "tabpfn4_api",
    "tabicl",
    "tabdpt",
    "ccpfn",
]
ALL_MODELS = MAIN_MODELS + ["tabicl_ft"]
FM_MODELS = ["tabpfn3_local", "tabpfn4_api", "tabicl", "tabdpt", "ccpfn"]
COMP_BASELINES = ["catboost", "catboost_tuned", "xgboost", "xgb_tuned", "ridge"]

MODEL_LABELS = {
    "linear": "Linear",
    "ridge": "Ridge",
    "rf": "Random Forest",
    "ebm": "EBM",
    "xgboost": "XGBoost",
    "xgb_tuned": "XGBoost (Tuned)",
    "xgb_mono": "XGB-Mono",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "catboost_tuned": "CatBoost (Tuned)",
    "tabm": "TabM",
    "dowhy_gcm": "DoWhy GCM",
    "econml_dml": "EconML LinearDML",
    "econml_spline": "EconML Spline-DML",
    "tabpfn3_local": "TabPFN-v3",
    "tabpfn4_api": "TabPFN-4",
    "tabicl": "TabICLv2",
    "tabicl_ft": "TabICLv2-FT",
    "tabdpt": "TabDPT",
    "ccpfn": "CCPFN",
}

MODEL_SHORT = {
    "linear": "Linear",
    "ridge": "Ridge",
    "rf": "RF",
    "ebm": "EBM",
    "xgboost": "XGB",
    "xgb_tuned": "XGB-T",
    "xgb_mono": "XGB-M",
    "lightgbm": "LGBM",
    "catboost": "CatB",
    "catboost_tuned": "CatB-T",
    "tabm": "TabM",
    "dowhy_gcm": "DoWhy",
    "econml_dml": "DML-Lin",
    "econml_spline": "DML-Spl",
    "tabpfn3_local": "PFN-v3",
    "tabpfn4_api": "PFN-4",
    "tabicl": "TabICL",
    "tabicl_ft": "TabICL-FT",
    "tabdpt": "TabDPT",
    "ccpfn": "CCPFN",
}

# Okabe-Ito + extended colorblind-safe palette assigned consistently per model
MODEL_COLORS = {
    "linear": "#6C757D",         # neutral grey
    "ridge": "#2B2D42",          # dark charcoal
    "rf": "#E69F00",             # orange
    "ebm": "#14B8A6",            # teal
    "xgboost": "#D55E00",        # vermilion
    "xgb_tuned": "#EA580C",      # burnt orange
    "xgb_mono": "#F43F5E",       # rose red
    "lightgbm": "#84CC16",       # lime green
    "catboost": "#CC79A7",       # reddish purple
    "catboost_tuned": "#9333EA", # rich purple
    "tabm": "#A16207",           # warm ochre
    "dowhy_gcm": "#06B6D4",      # cyan (explicit DAG SCM)
    "econml_dml": "#EC4899",     # magenta (Linear DML)
    "econml_spline": "#DB2777",  # deep pink (Spline-Forest DML)
    "tabpfn3_local": "#0072B2",  # blue
    "tabpfn4_api": "#1D4ED8",    # royal blue
    "tabicl": "#009E73",         # bluish green
    "tabicl_ft": "#56B4E9",      # sky blue
    "tabdpt": "#8B5CF6",         # distinct violet
    "ccpfn": "#991B1B",          # deep crimson (distinct from Ridge charcoal)
}

MODEL_MARKERS = {
    "linear": "s",
    "ridge": "D",
    "rf": "^",
    "ebm": "h",
    "xgboost": "v",
    "xgb_tuned": "v",
    "xgb_mono": "<",
    "lightgbm": ">",
    "catboost": "P",
    "catboost_tuned": "P",
    "tabm": "p",
    "dowhy_gcm": "8",
    "econml_dml": (4, 1, 45),
    "econml_spline": "X",
    "tabpfn3_local": "o",
    "tabpfn4_api": "H",
    "tabicl": "*",
    "tabdpt": "X",
    "ccpfn": "d",
}

# 17 distinct biomedical task families in canonical Tier order (4 Tier-1 + 3 Tier-2 + 4 Tier-3 + 6 Tier-4)
FAMILY_ORDER = [
    "clinical_formula",
    "hepatology_fib4",
    "hepatology_albi",
    "oncology_bsa",
    "cardiac_safety",
    "exercise_physiology",
    "cis_eqtl",
    "nutrition",
    "omics_cn_mrna",
    "omics_mrna_protein",
    "pharmacogenomics",
    "diabetes_t1d",
    "anaesthesia_propofol",
    "anaesthesia_volatile",
    "anaesthesia_ventilation",
    "anaesthesia_vasopressor",
    "cv_bp_trap",
]

FAMILY_LABELS = {
    "clinical_formula": "CKD-EPI 2021 (eGFR)",
    "hepatology_fib4": "FIB-4 Liver Fibrosis",
    "hepatology_albi": "ALBI Liver Reserve",
    "oncology_bsa": "Du Bois BSA",
    "cardiac_safety": "Cardiac Safety (QTc)",
    "exercise_physiology": "Exercise Physiology",
    "cis_eqtl": "Mendelian cis-eQTL",
    "nutrition": "Postprandial Nutrition",
    "omics_cn_mrna": "Amplicon CN -> mRNA",
    "omics_mrna_protein": "mRNA -> Protein",
    "pharmacogenomics": "Pharmacogenomics (IC50)",
    "diabetes_t1d": "T1D Closed-Loop (CGM)",
    "anaesthesia_propofol": "Propofol -> BIS",
    "anaesthesia_volatile": "Volatile -> BIS",
    "anaesthesia_ventilation": "Ventilation -> EtCO2",
    "anaesthesia_vasopressor": "Phenylephrine -> MAP",
    "cv_bp_trap": "Antihypertensive -> SBP",
}

FAMILY_SHORT = {
    "clinical_formula": "CKD-EPI eGFR",
    "hepatology_fib4": "FIB-4 Liver",
    "hepatology_albi": "ALBI Liver",
    "oncology_bsa": "Du Bois BSA",
    "cardiac_safety": "Drug QTc",
    "exercise_physiology": "Exercise",
    "cis_eqtl": "cis-eQTL",
    "nutrition": "Meal Glucose",
    "omics_cn_mrna": "CN -> mRNA",
    "omics_mrna_protein": "mRNA -> Prot",
    "pharmacogenomics": "Drug IC50",
    "diabetes_t1d": "T1D Glucose",
    "anaesthesia_propofol": "Propofol BIS",
    "anaesthesia_volatile": "Volatile BIS",
    "anaesthesia_ventilation": "Vent. EtCO2",
    "anaesthesia_vasopressor": "Phenyl. MAP",
    "cv_bp_trap": "BP Meds SBP",
}

TIER_NAMES = {
    1: "Tier 1: Exact Biophysical Law",
    2: "Tier 2: Experimental / Genetic",
    3: "Tier 3: Observational (Measured)",
    4: "Tier 4: Closed-Loop Clinical Traps",
}

KEY_BOOT_TASKS = [
    "creatinine_egfr",
    "drug_qtc",
    "cycling_power_vo2",
    "meal_glucose_peak",
    "copynumber_mrna_ERBB2",
    "erbb2_lapatinib_ic50",
    "diabetes_glucose_h60",
    "propofol_bis_h5",
    "bp_meds_sbp",
]


def map_task_to_tier_family(task_name: str) -> tuple[int, str]:
    """Map each of the 35 paper_v1 tasks to its (tier, family) pair."""
    if task_name == "creatinine_egfr":
        return 1, "clinical_formula"
    if task_name == "fib4_liver":
        return 1, "hepatology_fib4"
    if task_name == "albi_liver":
        return 1, "hepatology_albi"
    if task_name == "dubois_bsa":
        return 1, "oncology_bsa"
    if task_name == "drug_qtc":
        return 2, "cardiac_safety"
    if task_name in ("treadmill_speed_hr", "treadmill_speed_vo2", "cycling_power_vo2"):
        return 2, "exercise_physiology"
    if task_name.startswith("eqtl_ENSG"):
        return 2, "cis_eqtl"
    if task_name == "meal_glucose_peak":
        return 3, "nutrition"
    if task_name.startswith("copynumber_mrna_"):
        return 3, "omics_cn_mrna"
    if task_name in ("mrna_protein_ERBB2", "mrna_protein_EGFR"):
        return 3, "omics_mrna_protein"
    if task_name in ("tp53_nutlin3a_ic50", "braf_dabrafenib_ic50", "erbb2_lapatinib_ic50"):
        return 3, "pharmacogenomics"
    if task_name == "diabetes_glucose_h60":
        return 4, "diabetes_t1d"
    if task_name == "propofol_bis_h5":
        return 4, "anaesthesia_propofol"
    if task_name in ("sevo_bis_h5", "des_bis_h5"):
        return 4, "anaesthesia_volatile"
    if task_name == "ventilation_etco2_h5":
        return 4, "anaesthesia_ventilation"
    if task_name == "phenylephrine_map_h5":
        return 4, "anaesthesia_vasopressor"
    if task_name == "bp_meds_sbp":
        return 4, "cv_bp_trap"
    raise KeyError(f"Unmapped task: {task_name}")


def clean_json(obj: Any) -> Any:
    """Convert numpy/pandas scalars and NaNs into clean JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    return obj


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    if m == 0:
        return []
    arr = np.asarray(pvals, float)
    order = np.argsort(arr)
    adj = np.empty(m, float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * arr[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
def load_all_records() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load _task_inventory.json and all seed x task x model JSON metrics."""
    inv = json.loads((RESULTS_DIR / "_task_inventory.json").read_text(encoding="utf-8"))
    task_records = []
    probe_records = []
    tier1_exact_records = []

    for s in SEEDS:
        seed_dir = RESULTS_DIR / f"seed{s}"
        for tmeta in inv["tasks"]:
            tname = tmeta["name"]
            tier, fam = map_task_to_tier_family(tname)
            d = json.loads((seed_dir / f"{tname}.json").read_text(encoding="utf-8"))
            causal_probes_spec = {p: pv for p, pv in d["probes"].items() if pv["sign"] != 0}
            grid_lens = [len(pv["grid"]) for pv in causal_probes_spec.values()]
            is_multipoint = all(g >= 3 for g in grid_lens)
            n_grid_min = min(grid_lens)

            for mname, md in d["models"].items():
                causal_p = [pv for pv in md["probes"].values() if pv["sign"] != 0]
                ov_in_s = float(np.mean([pv["overlap"]["overlap_in_sign"] for pv in causal_p]))
                ov_out_s = float(np.mean([pv["overlap"]["overlap_out_sign"] for pv in causal_p]))
                ov_in_m = float(np.mean([pv["overlap"]["overlap_in_mono_viol"] for pv in causal_p]))
                ov_out_m = float(np.mean([pv["overlap"]["overlap_out_mono_viol"] for pv in causal_p]))
                ov_drop = float(np.mean([pv["overlap"]["overlap_sign_drop"] for pv in causal_p]))
                ov_dist_in = float(np.mean([pv["overlap"]["overlap_dist_in"] for pv in causal_p]))
                ov_dist_out = float(np.mean([pv["overlap"]["overlap_dist_out"] for pv in causal_p]))

                task_records.append(
                    dict(
                        seed=s,
                        tier=tier,
                        family=fam,
                        task=tname,
                        domain=d["domain"],
                        design=d["design"],
                        n_rows=tmeta["n_rows"],
                        n_groups=tmeta["n_groups"],
                        outcome_sd=float(d["outcome_sd"]),
                        tolerance=float(d["tolerance"]),
                        n_grid_min=n_grid_min,
                        is_multipoint=is_multipoint,
                        model=mname,
                        r2=float(md["r2"]),
                        rmse=float(md["rmse"]),
                        mae=float(md["mae"]),
                        seconds=float(md["seconds"]),
                        causal_sign_agreement=float(md["causal_sign_agreement"]),
                        causal_sign_agreement_conditional=float(md["causal_sign_agreement_conditional"]),
                        causal_flat_frac=float(md["causal_flat_frac"]),
                        causal_mono_row_viol=float(md["causal_mono_row_viol"]),
                        causal_mono_excursion_sd=float(md["causal_mono_excursion_sd"]),
                        causal_mono_tv_ratio=float(md["causal_mono_tv_ratio"]),
                        causal_pdp_mono_viol=float(md["causal_pdp_mono_viol"]),
                        causal_pdp_masking_gap=float(md["causal_pdp_masking_gap"]),
                        causal_abs_effect_sd=float(md["causal_abs_effect_sd"]),
                        control_abs_effect_sd=(
                            np.nan if md["control_abs_effect_sd"] is None else float(md["control_abs_effect_sd"])
                        ),
                        nc_linked_abs_effect_sd=(
                            np.nan if md["nc_linked_abs_effect_sd"] is None else float(md["nc_linked_abs_effect_sd"])
                        ),
                        nc_unlinked_abs_effect_sd=(
                            np.nan if md["nc_unlinked_abs_effect_sd"] is None else float(md["nc_unlinked_abs_effect_sd"])
                        ),
                        selectivity_index=(
                            np.nan if md["selectivity_index"] is None else float(md["selectivity_index"])
                        ),
                        overlap_in_sign=ov_in_s,
                        overlap_out_sign=ov_out_s,
                        overlap_in_mono_viol=ov_in_m,
                        overlap_out_mono_viol=ov_out_m,
                        overlap_sign_drop=ov_drop,
                        overlap_dist_in=ov_dist_in,
                        overlap_dist_out=ov_dist_out,
                    )
                )

                for pcol, pv in md["probes"].items():
                    pspec = d["probes"][pcol]
                    rec = dict(
                        seed=s,
                        tier=tier,
                        family=fam,
                        task=tname,
                        model=mname,
                        probe=pcol,
                        kind=pv["kind"],
                        sign=int(pv["sign"]),
                        n_grid=len(pspec["grid"]),
                        effect_sd=float(pv["effect_sd"]),
                        abs_effect_sd=float(pv["abs_effect_sd"]),
                        flat_frac=float(pv["flat_frac"]),
                    )
                    if pv["sign"] != 0:
                        rec.update(
                            sign_agreement=float(pv["sign_agreement"]),
                            sign_agreement_all=float(pv["sign_agreement_all"]),
                            mono_row_viol=float(pv["mono_row_viol"]),
                            mono_step_viol=float(pv["mono_step_viol"]),
                            mono_excursion_sd=float(pv["mono_excursion_sd"]),
                            pdp_mono_viol=float(pv["pdp_mono_viol"]),
                            pdp_excursion_sd=float(pv["pdp_excursion_sd"]),
                            pdp_masking_gap=float(pv["pdp_masking_gap"]),
                            overlap_in_sign=float(pv["overlap"]["overlap_in_sign"]),
                            overlap_out_sign=float(pv["overlap"]["overlap_out_sign"]),
                            overlap_in_mono_viol=float(pv["overlap"]["overlap_in_mono_viol"]),
                            overlap_out_mono_viol=float(pv["overlap"]["overlap_out_mono_viol"]),
                        )
                    else:
                        rec.update(
                            sign_agreement=np.nan,
                            sign_agreement_all=np.nan,
                            mono_row_viol=np.nan,
                            mono_step_viol=np.nan,
                            mono_excursion_sd=np.nan,
                            pdp_mono_viol=np.nan,
                            pdp_excursion_sd=np.nan,
                            pdp_masking_gap=np.nan,
                            overlap_in_sign=np.nan,
                            overlap_out_sign=np.nan,
                            overlap_in_mono_viol=np.nan,
                            overlap_out_mono_viol=np.nan,
                        )
                    probe_records.append(rec)

                if tname == "creatinine_egfr" and "exact" in md["probes"]["creatinine"]:
                    ex = md["probes"]["creatinine"]["exact"]
                    tier1_exact_records.append(
                        dict(
                            seed=s,
                            model=mname,
                            r2=float(md["r2"]),
                            rmse=float(md["rmse"]),
                            exact_ice_rmse=float(ex["exact_ice_rmse"]),
                            exact_ice_rmse_sd=float(ex["exact_ice_rmse_sd"]),
                            exact_pdp_rmse=float(ex["exact_pdp_rmse"]),
                            exact_pdp_shape_corr=float(ex["exact_pdp_shape_corr"]),
                            exact_row_sign_match=float(ex["exact_row_sign_match"]),
                        )
                    )

    df_task = pd.DataFrame(task_records)
    df_probe = pd.DataFrame(probe_records)
    df_t1 = pd.DataFrame(tier1_exact_records)
    return inv, df_task, df_probe, df_t1


# ---------------------------------------------------------------------------
# Vectorized 2,000-Resample Row Bootstrap on Seed 0 ICE & Test Predictions
# ---------------------------------------------------------------------------
def _boot_ci(arr: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(arr)),
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
    }


def compute_row_bootstrap(inv: dict, df_task: pd.DataFrame) -> dict[str, Any]:
    """Compute 2,000-resample vectorized row bootstrap CIs from seed0 ICE & test arrays.

    Returns:
      - per_task_key: CIs for the 9 signature tasks across MAIN_MODELS (and tabicl_ft)
      - family_boot: 2,000 bootstrap replicates aggregated to all 14 families (and 13 multipoint)
      - tier_boot: 2,000 bootstrap replicates aggregated to Tiers 1-4 macro-means
    """
    rng = np.random.default_rng(BOOT_SEED)
    seed0_dir = RESULTS_DIR / "seed0"
    cache0_dir = CACHE_DIR / "seed0"
    ice0_dir = ICE_DIR / "seed0"

    task_boot_reps: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    task_boot_summary: dict[str, dict[str, Any]] = {}

    for tmeta in inv["tasks"]:
        tname = tmeta["name"]
        d = json.loads((seed0_dir / f"{tname}.json").read_text(encoding="utf-8"))
        tol = float(d["tolerance"])
        sd_y = float(d["outcome_sd"])
        denom_sd = max(sd_y, 1e-9)

        with np.load(cache0_dir / f"{tname}.npz") as cache:
            yte = np.asarray(cache["yte"], float)
            exact_truth = np.asarray(cache["exact_truth_creatinine"], float) if "exact_truth_creatinine" in cache else None

        n_test = len(yte)
        idx_test = rng.integers(0, n_test, size=(N_BOOT, n_test))
        yte_b = yte[idx_test]  # (B, n_test)
        ss_tot_b = np.sum((yte_b - yte_b.mean(axis=1, keepdims=True)) ** 2, axis=1)

        # Pre-generate bootstrap row indices per probe (shared across models for identical paired comparison)
        probe_idx: dict[str, np.ndarray] = {}
        for pcol in d["probes"]:
            # All models share the exact same rows_{pcol}
            n_ice_rows = d["models"]["linear"]["probes"][pcol]["n_rows"]
            probe_idx[pcol] = rng.integers(0, n_ice_rows, size=(N_BOOT, n_ice_rows))

        is_key = tname in KEY_BOOT_TASKS
        if is_key:
            task_boot_summary[tname] = {}

        for mname in ALL_MODELS:
            ice_path = ice0_dir / f"{tname}__{mname}.npz"
            if not ice_path.exists():
                continue
            with np.load(ice_path) as z:
                pred = np.asarray(z["y_pred_test"], float).ravel()
                err_sq = (yte_b - pred[idx_test]) ** 2
                mse_b = err_sq.mean(axis=1)
                rmse_b = np.sqrt(mse_b)
                r2_b = 1.0 - err_sq.sum(axis=1) / np.maximum(ss_tot_b, 1e-9)

                causal_sa_list = []
                causal_mv_list = []
                causal_exc_list = []
                causal_pdpv_list = []
                causal_gap_list = []
                causal_abs_list = []
                nc_all_list = []
                nc_linked_list = []
                nc_unlinked_list = []
                exact_ice_rmse_b = None
                exact_pdp_rmse_b = None
                exact_pdp_corr_b = None

                for pcol, pspec in d["probes"].items():
                    ice = np.asarray(z[f"ice_{pcol}"], float)
                    ib = probe_idx[pcol]
                    ice_b = ice[ib]  # (B, n_rows, n_grid)
                    end_b = ice_b[:, :, -1] - ice_b[:, :, 0]
                    abs_eff_b = np.abs(end_b).mean(axis=1) / denom_sd

                    sign = int(pspec["sign"])
                    if sign != 0:
                        big_b = np.abs(end_b) > tol
                        sa_b = ((np.sign(end_b) == sign) & big_b).mean(axis=1)
                        diff_b = np.diff(ice_b, axis=2) * sign
                        mv_b = (diff_b < -tol).any(axis=2).mean(axis=1)
                        exc_b = np.maximum(0.0, -diff_b).sum(axis=2).mean(axis=1) / denom_sd

                        pdp_b = ice_b.mean(axis=1)  # (B, n_grid)
                        d_pdp_b = np.diff(pdp_b, axis=1) * sign
                        pdpv_b = (d_pdp_b < -tol).any(axis=1).astype(float)
                        gap_b = mv_b - pdpv_b

                        causal_sa_list.append(sa_b)
                        causal_mv_list.append(mv_b)
                        causal_exc_list.append(exc_b)
                        causal_pdpv_list.append(pdpv_b)
                        causal_gap_list.append(gap_b)
                        causal_abs_list.append(abs_eff_b)

                        if tname == "creatinine_egfr" and pcol == "creatinine" and exact_truth is not None:
                            tr_b = exact_truth[ib]
                            exact_ice_rmse_b = np.sqrt(np.mean((ice_b - tr_b) ** 2, axis=(1, 2)))
                            pdp_t_b = tr_b.mean(axis=1)
                            exact_pdp_rmse_b = np.sqrt(np.mean((pdp_b - pdp_t_b) ** 2, axis=1))
                            # Pearson correlation per bootstrap draw
                            pa_c = pdp_b - pdp_b.mean(axis=1, keepdims=True)
                            pt_c = pdp_t_b - pdp_t_b.mean(axis=1, keepdims=True)
                            denom = np.sqrt(np.sum(pa_c ** 2, axis=1) * np.sum(pt_c ** 2, axis=1))
                            exact_pdp_corr_b = np.sum(pa_c * pt_c, axis=1) / np.maximum(denom, 1e-12)
                    else:
                        nc_all_list.append(abs_eff_b)
                        if pspec["kind"] == "nc_linked":
                            nc_linked_list.append(abs_eff_b)
                        elif pspec["kind"] == "nc_unlinked":
                            nc_unlinked_list.append(abs_eff_b)

            causal_sa_b = np.mean(causal_sa_list, axis=0)
            causal_mv_b = np.mean(causal_mv_list, axis=0)
            causal_exc_b = np.mean(causal_exc_list, axis=0)
            causal_pdpv_b = np.mean(causal_pdpv_list, axis=0)
            causal_gap_b = np.mean(causal_gap_list, axis=0)
            causal_abs_b = np.mean(causal_abs_list, axis=0)

            reps = dict(
                r2=r2_b,
                rmse=rmse_b,
                causal_sign_agreement=causal_sa_b,
                causal_mono_row_viol=causal_mv_b,
                causal_mono_excursion_sd=causal_exc_b,
                causal_pdp_mono_viol=causal_pdpv_b,
                causal_pdp_masking_gap=causal_gap_b,
                causal_abs_effect_sd=causal_abs_b,
            )
            if nc_all_list:
                ctl_b = np.mean(nc_all_list, axis=0)
                sel_b = causal_abs_b / np.maximum(causal_abs_b + ctl_b, 1e-9)
                reps["control_abs_effect_sd"] = ctl_b
                reps["selectivity_index"] = sel_b
            if nc_linked_list:
                reps["nc_linked_abs_effect_sd"] = np.mean(nc_linked_list, axis=0)
            if nc_unlinked_list:
                reps["nc_unlinked_abs_effect_sd"] = np.mean(nc_unlinked_list, axis=0)
            if exact_ice_rmse_b is not None:
                reps["exact_ice_rmse"] = exact_ice_rmse_b
                reps["exact_pdp_rmse"] = exact_pdp_rmse_b
                reps["exact_pdp_shape_corr"] = exact_pdp_corr_b

            if mname in MAIN_MODELS:
                task_boot_reps[(tname, mname)] = reps

            if is_key:
                task_boot_summary[tname][mname] = {k: _boot_ci(v) for k, v in reps.items()}

    # Aggregate bootstrap replicates up to 14 families and 4 tiers (seed0 row-bootstrap)
    task_to_tf = {t["name"]: map_task_to_tier_family(t["name"]) for t in inv["tasks"]}
    task_is_multi = {
        row["task"]: bool(row["is_multipoint"])
        for _, row in df_task[df_task["seed"] == 0][["task", "is_multipoint"]].drop_duplicates().iterrows()
    }

    boot_metrics = [
        "r2",
        "causal_sign_agreement",
        "causal_mono_row_viol",
        "causal_mono_excursion_sd",
        "causal_pdp_mono_viol",
        "causal_pdp_masking_gap",
        "selectivity_index",
        "control_abs_effect_sd",
        "nc_linked_abs_effect_sd",
        "nc_unlinked_abs_effect_sd",
    ]

    family_boot: dict[str, dict[str, Any]] = {}
    family_boot_reps: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for fam in FAMILY_ORDER:
        fam_tasks = [t for t, (_, f) in task_to_tf.items() if f == fam]
        family_boot[fam] = {}
        for mname in MAIN_MODELS:
            family_boot[fam][mname] = {}
            family_boot_reps[(fam, mname)] = {}
            for met in boot_metrics:
                arrs = [task_boot_reps[(t, mname)][met] for t in fam_tasks if met in task_boot_reps[(t, mname)]]
                if arrs:
                    mean_rep = np.mean(arrs, axis=0)
                    family_boot[fam][mname][met] = _boot_ci(mean_rep)
                    family_boot_reps[(fam, mname)][met] = mean_rep

    # Tier macro-mean bootstrap CIs (all 14 families, and multipoint 13 families for mono)
    tier_boot: dict[str, dict[str, Any]] = {}
    tier_boot_multipoint: dict[str, dict[str, Any]] = {}
    for tier in [1, 2, 3, 4]:
        tier_fams = [f for f in FAMILY_ORDER if map_task_to_tier_family(next(t for t, (_, ff) in task_to_tf.items() if ff == f))[0] == tier]
        tier_boot[f"tier_{tier}"] = {}
        tier_boot_multipoint[f"tier_{tier}"] = {}
        for mname in MAIN_MODELS:
            tier_boot[f"tier_{tier}"][mname] = {}
            tier_boot_multipoint[f"tier_{tier}"][mname] = {}
            for met in boot_metrics:
                arrs = [family_boot_reps[(f, mname)][met] for f in tier_fams if met in family_boot_reps[(f, mname)]]
                if arrs:
                    tier_boot[f"tier_{tier}"][mname][met] = _boot_ci(np.mean(arrs, axis=0))
            # Multipoint subset
            mp_fams_arrs = []
            for f in tier_fams:
                mp_tasks = [t for t, (_, ff) in task_to_tf.items() if ff == f and task_is_multi[t]]
                if mp_tasks:
                    for met in ("causal_mono_row_viol", "causal_mono_excursion_sd", "causal_pdp_mono_viol", "causal_pdp_masking_gap"):
                        t_arrs = [task_boot_reps[(t, mname)][met] for t in mp_tasks]
                        mp_fams_arrs.append((met, np.mean(t_arrs, axis=0)))
            for met in ("causal_mono_row_viol", "causal_mono_excursion_sd", "causal_pdp_mono_viol", "causal_pdp_masking_gap"):
                sub = [a for k, a in mp_fams_arrs if k == met]
                if sub:
                    tier_boot_multipoint[f"tier_{tier}"][mname][met] = _boot_ci(np.mean(sub, axis=0))

    # Overall 14-family & 13-multipoint-family bootstrap CIs
    overall_boot: dict[str, Any] = {}
    overall_boot_mp: dict[str, Any] = {}
    for mname in MAIN_MODELS:
        overall_boot[mname] = {}
        overall_boot_mp[mname] = {}
        for met in boot_metrics:
            arrs = [family_boot_reps[(f, mname)][met] for f in FAMILY_ORDER if met in family_boot_reps[(f, mname)]]
            if arrs:
                overall_boot[mname][met] = _boot_ci(np.mean(arrs, axis=0))
        for met in ("causal_mono_row_viol", "causal_mono_excursion_sd", "causal_pdp_mono_viol", "causal_pdp_masking_gap"):
            mp_arrs = []
            for f in FAMILY_ORDER:
                mp_tasks = [t for t, (_, ff) in task_to_tf.items() if ff == f and task_is_multi[t]]
                if mp_tasks:
                    mp_arrs.append(np.mean([task_boot_reps[(t, mname)][met] for t in mp_tasks], axis=0))
            overall_boot_mp[mname][met] = _boot_ci(np.mean(mp_arrs, axis=0))

    return dict(
        n_resamples=N_BOOT,
        seed=0,
        per_task_95ci=task_boot_summary,
        family_95ci=family_boot,
        tier_95ci=tier_boot,
        tier_multipoint_95ci=tier_boot_multipoint,
        overall_95ci=overall_boot,
        overall_multipoint_95ci=overall_boot_mp,
    )


# ---------------------------------------------------------------------------
# Tier 1 CKD-EPI 2021 Exact Fidelity & Sex-Specific Kink Analysis
# ---------------------------------------------------------------------------
def analyze_tier1_exact(df_t1: pd.DataFrame) -> dict[str, Any]:
    """Compute 3-seed exact CKD-EPI metrics plus female (kappa=0.7) vs male (kappa=0.9) kink fidelity."""
    summary: dict[str, Any] = {}
    sex_records = []

    for s in SEEDS:
        d = json.loads((RESULTS_DIR / f"seed{s}" / "creatinine_egfr.json").read_text(encoding="utf-8"))
        feats = d["features"]
        fem_idx = feats.index("female")
        with np.load(CACHE_DIR / f"seed{s}" / "creatinine_egfr.npz") as c:
            rows = np.asarray(c["rows_creatinine"], float)
            grid = np.asarray(c["grid_creatinine"], float)
            truth = np.asarray(c["exact_truth_creatinine"], float)
        fem = rows[:, fem_idx] == 1.0
        male = ~fem

        for mname in ALL_MODELS:
            with np.load(ICE_DIR / f"seed{s}" / f"creatinine_egfr__{mname}.npz") as z:
                ice = np.asarray(z["ice_creatinine"], float)
            rmse_all = float(np.sqrt(np.mean((ice - truth) ** 2)))
            rmse_f = float(np.sqrt(np.mean((ice[fem] - truth[fem]) ** 2)))
            rmse_m = float(np.sqrt(np.mean((ice[male] - truth[male]) ** 2)))
            pdp_f = ice[fem].mean(axis=0)
            pdp_m = ice[male].mean(axis=0)
            tpdp_f = truth[fem].mean(axis=0)
            tpdp_m = truth[male].mean(axis=0)
            pdp_rmse_f = float(np.sqrt(np.mean((pdp_f - tpdp_f) ** 2)))
            pdp_rmse_m = float(np.sqrt(np.mean((pdp_m - tpdp_m) ** 2)))
            step_rmse_f = float(np.sqrt(np.mean((np.diff(ice[fem], axis=1) - np.diff(truth[fem], axis=1)) ** 2)))
            step_rmse_m = float(np.sqrt(np.mean((np.diff(ice[male], axis=1) - np.diff(truth[male], axis=1)) ** 2)))

            # Step-by-step mean slopes across the 8 grid intervals
            d_f = np.diff(pdp_f)
            d_m = np.diff(pdp_m)
            dt_f = np.diff(tpdp_f)
            dt_m = np.diff(tpdp_m)
            # Sex gap at low creatinine interval 0 (0.49->0.66: female is flatter than male) vs interval 1 (0.66->0.83: female crosses kappa=0.7!)
            # Ratio of step1/step0 captures the female kappa=0.7 inflection vs male flattening before kappa=0.9
            sex_records.append(
                dict(
                    seed=s,
                    model=mname,
                    ice_rmse_all=rmse_all,
                    ice_rmse_female=rmse_f,
                    ice_rmse_male=rmse_m,
                    pdp_rmse_female=pdp_rmse_f,
                    pdp_rmse_male=pdp_rmse_m,
                    step_rmse_female=step_rmse_f,
                    step_rmse_male=step_rmse_m,
                    pdp_female=pdp_f,
                    pdp_male=pdp_m,
                    truth_pdp_female=tpdp_f,
                    truth_pdp_male=tpdp_m,
                    step_diff_female=d_f,
                    step_diff_male=d_m,
                    truth_step_diff_female=dt_f,
                    truth_step_diff_male=dt_m,
                    grid=grid,
                )
            )

    df_sex = pd.DataFrame(sex_records)
    for mname in ALL_MODELS:
        sub_t1 = df_t1[df_t1["model"] == mname]
        sub_s = df_sex[df_sex["model"] == mname]
        summary[mname] = {
            "r2_mean": float(sub_t1["r2"].mean()),
            "r2_sd": float(sub_t1["r2"].std(ddof=1)),
            "exact_ice_rmse_mean": float(sub_t1["exact_ice_rmse"].mean()),
            "exact_ice_rmse_sd": float(sub_t1["exact_ice_rmse"].std(ddof=1)),
            "exact_pdp_rmse_mean": float(sub_t1["exact_pdp_rmse"].mean()),
            "exact_pdp_rmse_sd": float(sub_t1["exact_pdp_rmse"].std(ddof=1)),
            "exact_pdp_shape_corr_mean": float(sub_t1["exact_pdp_shape_corr"].mean()),
            "exact_pdp_shape_corr_sd": float(sub_t1["exact_pdp_shape_corr"].std(ddof=1)),
            "ice_rmse_female_mean": float(sub_s["ice_rmse_female"].mean()),
            "ice_rmse_female_sd": float(sub_s["ice_rmse_female"].std(ddof=1)),
            "ice_rmse_male_mean": float(sub_s["ice_rmse_male"].mean()),
            "ice_rmse_male_sd": float(sub_s["ice_rmse_male"].std(ddof=1)),
            "step_rmse_female_mean": float(sub_s["step_rmse_female"].mean()),
            "step_rmse_male_mean": float(sub_s["step_rmse_male"].mean()),
            "seed0_grid": sub_s[sub_s["seed"] == 0]["grid"].iloc[0].tolist(),
            "seed0_step_diff_female": sub_s[sub_s["seed"] == 0]["step_diff_female"].iloc[0].tolist(),
            "seed0_step_diff_male": sub_s[sub_s["seed"] == 0]["step_diff_male"].iloc[0].tolist(),
            "seed0_pdp_female": sub_s[sub_s["seed"] == 0]["pdp_female"].iloc[0].tolist(),
            "seed0_pdp_male": sub_s[sub_s["seed"] == 0]["pdp_male"].iloc[0].tolist(),
        }
    s0 = df_sex[(df_sex["seed"] == 0) & (df_sex["model"] == "tabpfn3_local")].iloc[0]
    summary["_truth_seed0"] = {
        "grid": s0["grid"].tolist(),
        "pdp_female": s0["truth_pdp_female"].tolist(),
        "pdp_male": s0["truth_pdp_male"].tolist(),
        "step_diff_female": s0["truth_step_diff_female"].tolist(),
        "step_diff_male": s0["truth_step_diff_male"].tolist(),
    }
    return summary


# ---------------------------------------------------------------------------
# Statistical Tests: Wilcoxon & Kendall's tau_b
# ---------------------------------------------------------------------------
def compute_wilcoxon_tests(df_task_main: pd.DataFrame) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank tests (Holm-Bonferroni adjusted) comparing local FMs vs baselines."""
    task_mean = df_task_main.groupby(["tier", "family", "task", "is_multipoint", "model"], as_index=False).mean(numeric_only=True)
    fam_mean = task_mean.groupby(["tier", "family", "model"], as_index=False).mean(numeric_only=True)

    task_mp = task_mean[task_mean["is_multipoint"]]
    fam_mp = task_mp.groupby(["tier", "family", "model"], as_index=False).mean(numeric_only=True)

    test_specs = [
        ("r2_all_14fam", fam_mean, "family", "r2"),
        ("r2_all_32tasks", task_mean, "task", "r2"),
        ("sign_all_14fam", fam_mean, "family", "causal_sign_agreement"),
        ("sign_all_32tasks", task_mean, "task", "causal_sign_agreement"),
        ("mono_viol_all_14fam", fam_mean, "family", "causal_mono_row_viol"),
        ("mono_viol_all_32tasks", task_mean, "task", "causal_mono_row_viol"),
        ("mono_viol_multipoint_13fam", fam_mp, "family", "causal_mono_row_viol"),
        ("mono_viol_multipoint_29tasks", task_mp, "task", "causal_mono_row_viol"),
        ("mono_excursion_all_14fam", fam_mean, "family", "causal_mono_excursion_sd"),
        ("mono_excursion_all_32tasks", task_mean, "task", "causal_mono_excursion_sd"),
        ("mono_excursion_multipoint_13fam", fam_mp, "family", "causal_mono_excursion_sd"),
        ("mono_excursion_multipoint_29tasks", task_mp, "task", "causal_mono_excursion_sd"),
        ("selectivity_6fam", fam_mean.dropna(subset=["selectivity_index"]), "family", "selectivity_index"),
        ("selectivity_21tasks", task_mean.dropna(subset=["selectivity_index"]), "task", "selectivity_index"),
    ]

    results: dict[str, Any] = {}
    for label, sub_df, unit_col, metric in test_specs:
        piv = sub_df.pivot(index=unit_col, columns="model", values=metric)
        raw_p = []
        rows_out = []
        for fm in FM_MODELS:
            for base in COMP_BASELINES:
                x = piv[fm].to_numpy(float)
                y = piv[base].to_numpy(float)
                diff = x - y
                nz = int(np.sum(np.abs(diff) > 1e-12))
                if nz == 0:
                    w_stat, p_val = 0.0, 1.0
                else:
                    res = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided", method="auto")
                    w_stat, p_val = float(res.statistic), float(res.pvalue)
                raw_p.append(p_val)
                rows_out.append(
                    dict(
                        fm=fm,
                        baseline=base,
                        n_units=int(len(piv)),
                        n_nonzero=nz,
                        mean_fm=float(np.mean(x)),
                        mean_baseline=float(np.mean(y)),
                        mean_diff=float(np.mean(diff)),
                        median_diff=float(np.median(diff)),
                        W_statistic=w_stat,
                        p_raw=p_val,
                    )
                )
        adj_p = holm_bonferroni(raw_p)
        for row, pa in zip(rows_out, adj_p):
            row["p_holm"] = pa
        results[label] = rows_out
    return results


def _corr_pair(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return dict(kendall_tau_b=None, kendall_p=None, spearman_rho=None, spearman_p=None, n=int(len(x)))
    kt = stats.kendalltau(x, y, variant="b")
    sp = stats.spearmanr(x, y)
    return dict(
        kendall_tau_b=float(kt.statistic),
        kendall_p=float(kt.pvalue),
        spearman_rho=float(sp.statistic),
        spearman_p=float(sp.pvalue),
        n=int(len(x)),
    )


def compute_accuracy_conformance_correlations(df_task_main: pd.DataFrame) -> dict[str, Any]:
    """Compute Kendall's tau_b & Spearman's rho correlating held-out R2 with conformance metrics."""
    task_mean = df_task_main.groupby(["tier", "family", "task", "is_multipoint", "model"], as_index=False).mean(numeric_only=True)
    fam_mean = task_mean.groupby(["tier", "family", "model"], as_index=False).mean(numeric_only=True)
    fam_mean["mono_ok"] = 1.0 - fam_mean["causal_mono_row_viol"]

    fam_mp = task_mean[task_mean["is_multipoint"]].groupby(["tier", "family", "model"], as_index=False).mean(numeric_only=True)
    fam_mp["mono_ok"] = 1.0 - fam_mp["causal_mono_row_viol"]

    per_family: dict[str, Any] = {}
    for fam in FAMILY_ORDER:
        g = fam_mean[fam_mean["family"] == fam]
        tier = int(g["tier"].iloc[0])
        entry = {
            "tier": tier,
            "r2_vs_sign_agreement": _corr_pair(g["r2"].values, g["causal_sign_agreement"].values),
            "r2_vs_one_minus_mono_viol": _corr_pair(g["r2"].values, g["mono_ok"].values),
        }
        if g["selectivity_index"].notna().all():
            entry["r2_vs_selectivity"] = _corr_pair(g["r2"].values, g["selectivity_index"].values)
        else:
            entry["r2_vs_selectivity"] = None
        per_family[fam] = entry

    # Tier macro-mean across the 8 models (n=8 per tier) AND pooled family-centered within tier
    centered = fam_mean.copy()
    for col in ("r2", "causal_sign_agreement", "mono_ok", "selectivity_index"):
        centered[col] = centered[col] - centered.groupby("family")[col].transform("mean")

    centered_mp = fam_mp.copy()
    for col in ("r2", "mono_ok"):
        centered_mp[col] = centered_mp[col] - centered_mp.groupby("family")[col].transform("mean")

    per_tier: dict[str, Any] = {}
    for tier in [1, 2, 3, 4]:
        t_macro = fam_mean[fam_mean["tier"] == tier].groupby("model", as_index=False).mean(numeric_only=True)
        t_cent = centered[centered["tier"] == tier]
        t_mp_macro = fam_mp[fam_mp["tier"] == tier].groupby("model", as_index=False).mean(numeric_only=True)
        t_mp_cent = centered_mp[centered_mp["tier"] == tier]

        t_entry: dict[str, Any] = {
            "tier_macro_mean_across_models": {
                "r2_vs_sign_agreement": _corr_pair(t_macro["r2"].values, t_macro["causal_sign_agreement"].values),
                "r2_vs_one_minus_mono_viol": _corr_pair(t_macro["r2"].values, t_macro["mono_ok"].values),
                "r2_vs_one_minus_mono_viol_multipoint": _corr_pair(t_mp_macro["r2"].values, t_mp_macro["mono_ok"].values),
                "r2_vs_selectivity": (
                    _corr_pair(t_macro["r2"].values, t_macro["selectivity_index"].values)
                    if t_macro["selectivity_index"].notna().all()
                    else None
                ),
            },
            "pooled_family_centered": {
                "r2_vs_sign_agreement": _corr_pair(t_cent["r2"].values, t_cent["causal_sign_agreement"].values),
                "r2_vs_one_minus_mono_viol": _corr_pair(t_cent["r2"].values, t_cent["mono_ok"].values),
                "r2_vs_one_minus_mono_viol_multipoint": _corr_pair(t_mp_cent["r2"].values, t_mp_cent["mono_ok"].values),
                "r2_vs_selectivity": (
                    _corr_pair(
                        t_cent.dropna(subset=["selectivity_index"])["r2"].values,
                        t_cent.dropna(subset=["selectivity_index"])["selectivity_index"].values,
                    )
                    if t_cent["selectivity_index"].notna().any()
                    else None
                ),
            },
        }
        per_tier[f"tier_{tier}"] = t_entry

    ov_macro = fam_mean.groupby("model", as_index=False).mean(numeric_only=True)
    ov_mp_macro = fam_mp.groupby("model", as_index=False).mean(numeric_only=True)
    ov_sel_macro = fam_mean.dropna(subset=["selectivity_index"]).groupby("model", as_index=False).mean(numeric_only=True)
    cent_sel = centered.dropna(subset=["selectivity_index"])

    overall = {
        "macro_mean_across_8_models": {
            "r2_vs_sign_agreement": _corr_pair(ov_macro["r2"].values, ov_macro["causal_sign_agreement"].values),
            "r2_vs_one_minus_mono_viol": _corr_pair(ov_macro["r2"].values, ov_macro["mono_ok"].values),
            "r2_vs_one_minus_mono_viol_multipoint": _corr_pair(ov_mp_macro["r2"].values, ov_mp_macro["mono_ok"].values),
            "r2_vs_selectivity": _corr_pair(ov_sel_macro["r2"].values, ov_sel_macro["selectivity_index"].values),
        },
        "pooled_family_centered": {
            "r2_vs_sign_agreement": _corr_pair(centered["r2"].values, centered["causal_sign_agreement"].values),
            "r2_vs_one_minus_mono_viol": _corr_pair(centered["r2"].values, centered["mono_ok"].values),
            "r2_vs_one_minus_mono_viol_multipoint": _corr_pair(centered_mp["r2"].values, centered_mp["mono_ok"].values),
            "r2_vs_selectivity": _corr_pair(cent_sel["r2"].values, cent_sel["selectivity_index"].values),
        },
    }

    return dict(per_family=per_family, per_tier=per_tier, overall=overall)


# ---------------------------------------------------------------------------
# Methodological Diagnostics: PDP Masking, Overlap, Multicollinearity, FT
# ---------------------------------------------------------------------------
def compute_pdp_masking_diagnostics(df_task_main: pd.DataFrame, df_probe: pd.DataFrame) -> dict[str, Any]:
    """Quantify PDP masking across multi-point probes (n_grid >= 3)."""
    mp_task = df_task_main[df_task_main["is_multipoint"]].copy()
    mp_probe = df_probe[(df_probe["sign"] != 0) & (df_probe["n_grid"] >= 3) & (df_probe["model"].isin(MAIN_MODELS))].copy()
    mp_probe_9pt = mp_probe[mp_probe["n_grid"] >= 9].copy()

    # Cell-level (seed x task x model) and (seed x probe x model) PDP masking counts
    by_model: dict[str, Any] = {}
    for mname in MAIN_MODELS:
        sub_t = mp_task[mp_task["model"] == mname]
        sub_p = mp_probe[mp_probe["model"] == mname]
        sub_p9 = mp_probe_9pt[mp_probe_9pt["model"] == mname]

        # Seed-averaged family macro-mean
        tmean = sub_t.groupby(["tier", "family", "task"], as_index=False).mean(numeric_only=True)
        fmean = tmean.groupby(["tier", "family"], as_index=False).mean(numeric_only=True)

        pdp_zero_t = sub_t["causal_pdp_mono_viol"] == 0.0
        masked_t = pdp_zero_t & (sub_t["causal_mono_row_viol"] > 0.0)
        pdp_zero_p = sub_p["pdp_mono_viol"] == 0.0
        masked_p = pdp_zero_p & (sub_p["mono_row_viol"] > 0.0)
        pdp_zero_p9 = sub_p9["pdp_mono_viol"] == 0.0
        masked_p9 = pdp_zero_p9 & (sub_p9["mono_row_viol"] > 0.0)

        by_model[mname] = {
            "fam_macro_ice_mono_viol": float(fmean["causal_mono_row_viol"].mean()),
            "fam_macro_pdp_mono_viol": float(fmean["causal_pdp_mono_viol"].mean()),
            "fam_macro_masking_gap": float(fmean["causal_pdp_masking_gap"].mean()),
            "task_mean_ice_mono_viol": float(tmean["causal_mono_row_viol"].mean()),
            "task_mean_pdp_mono_viol": float(tmean["causal_pdp_mono_viol"].mean()),
            "task_mean_masking_gap": float(tmean["causal_pdp_masking_gap"].mean()),
            "n_task_seed_cells": int(len(sub_t)),
            "frac_cells_pdp_zero_but_ice_gt0": float(masked_t.mean()),
            "frac_pdp_zero_cells_with_ice_gt0": float(masked_t.sum() / max(int(pdp_zero_t.sum()), 1)),
            "mean_ice_viol_when_pdp_zero": float(sub_t.loc[pdp_zero_t, "causal_mono_row_viol"].mean()) if pdp_zero_t.any() else 0.0,
            "n_probe_seed_cells_ge3": int(len(sub_p)),
            "frac_probes_ge3_pdp_zero_but_ice_gt0": float(masked_p.mean()),
            "frac_probes_ge9_pdp_zero_but_ice_gt0": float(masked_p9.mean()),
            "mean_ice_viol_when_pdp_zero_ge9": float(sub_p9.loc[pdp_zero_p9, "mono_row_viol"].mean()) if pdp_zero_p9.any() else 0.0,
        }

    # Overall across nonlinear models (RF, XGBoost, CatBoost, TabPFN-v3, TabICLv2, TabDPT)
    nonlin = mp_probe[mp_probe["model"].isin([m for m in MAIN_MODELS if m not in ("linear", "ridge")])]
    nonlin_9 = nonlin[nonlin["n_grid"] >= 9]
    pdp0_nl = nonlin["pdp_mono_viol"] == 0.0
    pdp0_nl9 = nonlin_9["pdp_mono_viol"] == 0.0
    masked_nl = pdp0_nl & (nonlin["mono_row_viol"] > 0.0)
    masked_nl9 = pdp0_nl9 & (nonlin_9["mono_row_viol"] > 0.0)

    # Also summarize per-tier masking gap across models
    tier_gap = {}
    for tier in [1, 2, 3, 4]:
        tier_gap[f"tier_{tier}"] = {}
        for mname in MAIN_MODELS:
            sub = mp_task[(mp_task["tier"] == tier) & (mp_task["model"] == mname)]
            fm = sub.groupby("family", as_index=False).mean(numeric_only=True)
            tier_gap[f"tier_{tier}"][mname] = {
                "ice_mono_viol": float(fm["causal_mono_row_viol"].mean()),
                "pdp_mono_viol": float(fm["causal_pdp_mono_viol"].mean()),
                "pdp_masking_gap": float(fm["causal_pdp_masking_gap"].mean()),
            }

    return {
        "n_multipoint_tasks": int(mp_task["task"].nunique()),
        "n_multipoint_families": int(mp_task["family"].nunique()),
        "by_model": by_model,
        "by_tier_model": tier_gap,
        "nonlinear_models_overall_ge3": {
            "n_probe_seed_cells": int(len(nonlin)),
            "n_pdp_zero": int(pdp0_nl.sum()),
            "n_masked_nonzero": int(masked_nl.sum()),
            "frac_pdp_zero_all": float(pdp0_nl.mean()),
            "frac_cells_pdp_zero_but_ice_gt0": float(masked_nl.mean()),
            "frac_pdp_zero_cells_with_ice_gt0": float(masked_nl.sum() / max(int(pdp0_nl.sum()), 1)),
            "mean_ice_viol_when_pdp_zero": float(nonlin.loc[pdp0_nl, "mono_row_viol"].mean()),
            "mean_ice_viol_masked_nonzero": float(nonlin.loc[masked_nl, "mono_row_viol"].mean()),
        },
        "nonlinear_models_9pt_continuous": {
            "n_probe_seed_cells": int(len(nonlin_9)),
            "n_pdp_zero": int(pdp0_nl9.sum()),
            "n_masked_nonzero": int(masked_nl9.sum()),
            "frac_pdp_zero_all": float(pdp0_nl9.mean()),
            "frac_cells_pdp_zero_but_ice_gt0": float(masked_nl9.mean()),
            "frac_pdp_zero_cells_with_ice_gt0": float(masked_nl9.sum() / max(int(pdp0_nl9.sum()), 1)),
            "mean_ice_viol_when_pdp_zero": float(nonlin_9.loc[pdp0_nl9, "mono_row_viol"].mean()),
            "mean_ice_viol_masked_nonzero": float(nonlin_9.loc[masked_nl9, "mono_row_viol"].mean()),
        },
    }


def compute_overlap_diagnostics(df_task_main: pd.DataFrame) -> dict[str, Any]:
    """Aggregate overlap_in vs overlap_out metrics across Tiers 1-4 and models."""
    out: dict[str, Any] = {}
    for scope_name, sub_df in [
        ("multipoint_13fam", df_task_main[df_task_main["is_multipoint"]]),
        ("all_14fam", df_task_main),
    ]:
        tmean = sub_df.groupby(["tier", "family", "task", "model"], as_index=False).mean(numeric_only=True)
        fmean = tmean.groupby(["tier", "family", "model"], as_index=False).mean(numeric_only=True)
        tier_macro = fmean.groupby(["tier", "model"], as_index=False).mean(numeric_only=True)
        ov_macro = fmean.groupby("model", as_index=False).mean(numeric_only=True)

        scope_dict: dict[str, Any] = {"by_tier_model": {}, "overall_by_model": {}}
        for tier in [1, 2, 3, 4]:
            scope_dict["by_tier_model"][f"tier_{tier}"] = {}
            for mname in MAIN_MODELS:
                r = tier_macro[(tier_macro["tier"] == tier) & (tier_macro["model"] == mname)].iloc[0]
                scope_dict["by_tier_model"][f"tier_{tier}"][mname] = {
                    "in_sign": float(r["overlap_in_sign"]),
                    "out_sign": float(r["overlap_out_sign"]),
                    "sign_drop": float(r["overlap_sign_drop"]),
                    "in_mono_viol": float(r["overlap_in_mono_viol"]),
                    "out_mono_viol": float(r["overlap_out_mono_viol"]),
                    "dist_in": float(r["overlap_dist_in"]),
                    "dist_out": float(r["overlap_dist_out"]),
                }
        for mname in MAIN_MODELS:
            r = ov_macro[ov_macro["model"] == mname].iloc[0]
            scope_dict["overall_by_model"][mname] = {
                "in_sign": float(r["overlap_in_sign"]),
                "out_sign": float(r["overlap_out_sign"]),
                "sign_drop": float(r["overlap_sign_drop"]),
                "in_mono_viol": float(r["overlap_in_mono_viol"]),
                "out_mono_viol": float(r["overlap_out_mono_viol"]),
            }
        out[scope_name] = scope_dict
    return out


def compute_multicollinearity_and_controls(df_task_main: pd.DataFrame) -> dict[str, Any]:
    """Quantify negative-control selectivity & linear multicollinearity collapse."""
    tmean = df_task_main.groupby(["tier", "family", "task", "model"], as_index=False).mean(numeric_only=True)
    ctrl_tasks = tmean[tmean["selectivity_index"].notna()].copy()
    fmean = ctrl_tasks.groupby(["tier", "family", "model"], as_index=False).mean(numeric_only=True)

    # Family-level table for control-equipped families
    ctrl_fams = [f for f in FAMILY_ORDER if f in set(fmean["family"])]
    by_family = {}
    for fam in ctrl_fams:
        by_family[fam] = {}
        for mname in MAIN_MODELS:
            r = fmean[(fmean["family"] == fam) & (fmean["model"] == mname)].iloc[0]
            by_family[fam][mname] = {
                "causal_abs_effect_sd": float(r["causal_abs_effect_sd"]),
                "control_abs_effect_sd": float(r["control_abs_effect_sd"]),
                "nc_linked_abs_effect_sd": None if np.isnan(r["nc_linked_abs_effect_sd"]) else float(r["nc_linked_abs_effect_sd"]),
                "nc_unlinked_abs_effect_sd": None if np.isnan(r["nc_unlinked_abs_effect_sd"]) else float(r["nc_unlinked_abs_effect_sd"]),
                "selectivity_index": float(r["selectivity_index"]),
            }

    overall_by_model = {}
    for mname in MAIN_MODELS:
        sub_f = fmean[fmean["model"] == mname]
        sub_t = ctrl_tasks[ctrl_tasks["model"] == mname]
        overall_by_model[mname] = {
            "family_macro_causal_abs_sd": float(sub_f["causal_abs_effect_sd"].mean()),
            "family_macro_control_abs_sd": float(sub_f["control_abs_effect_sd"].mean()),
            "family_macro_nc_linked_abs_sd": float(sub_f["nc_linked_abs_effect_sd"].dropna().mean()),
            "family_macro_nc_unlinked_abs_sd": float(sub_f["nc_unlinked_abs_effect_sd"].dropna().mean()),
            "family_macro_selectivity_index": float(sub_f["selectivity_index"].mean()),
            "task_mean_selectivity_index": float(sub_t["selectivity_index"].mean()),
        }

    # Explicit stress cases: copynumber_mrna_ERBB2 & erbb2_lapatinib_ic50 across seeds
    stress_tasks = {}
    for tname in ("copynumber_mrna_ERBB2", "erbb2_lapatinib_ic50"):
        stress_tasks[tname] = {}
        d0 = json.loads((RESULTS_DIR / "seed0" / f"{tname}.json").read_text(encoding="utf-8"))
        stress_tasks[tname]["meta_corr_cn_with_neighbours"] = d0["meta"].get("corr_cn_with_neighbours", {})
        for mname in MAIN_MODELS:
            sub = df_task_main[(df_task_main["task"] == tname) & (df_task_main["model"] == mname)]
            stress_tasks[tname][mname] = {
                "r2_seed_mean": float(sub["r2"].mean()),
                "r2_seed_sd": float(sub["r2"].std(ddof=1)),
                "r2_by_seed": [float(x) for x in sub.sort_values("seed")["r2"].tolist()],
                "causal_abs_effect_sd_mean": float(sub["causal_abs_effect_sd"].mean()),
                "causal_abs_effect_sd_by_seed": [float(x) for x in sub.sort_values("seed")["causal_abs_effect_sd"].tolist()],
                "nc_linked_abs_effect_sd_mean": float(sub["nc_linked_abs_effect_sd"].mean()),
                "nc_unlinked_abs_effect_sd_mean": float(sub["nc_unlinked_abs_effect_sd"].mean()),
                "selectivity_index_mean": float(sub["selectivity_index"].mean()),
                "sign_agreement_mean": float(sub["causal_sign_agreement"].mean()),
            }

    return dict(
        n_control_tasks=int(ctrl_tasks["task"].nunique()),
        n_control_families=len(ctrl_fams),
        control_families=ctrl_fams,
        by_family=by_family,
        overall_by_model=overall_by_model,
        collinearity_stress_cases=stress_tasks,
    )


def compute_finetune_comparison(df_task: pd.DataFrame) -> dict[str, Any]:
    """Compare TabICLv2 (tabicl) vs TabICLv2-FT (tabicl_ft) on seed0 (32 tasks) & seeds 0-2 (14 tasks)."""
    # 1. Seed 0 all 32 tasks
    s0 = df_task[df_task["seed"] == 0]
    b0 = s0[s0["model"] == "tabicl"].set_index("task")
    f0 = s0[s0["model"] == "tabicl_ft"].set_index("task")
    common32 = sorted(set(b0.index) & set(f0.index))
    per_task_s0 = {}
    for t in common32:
        per_task_s0[t] = {
            "tier": int(b0.loc[t, "tier"]),
            "family": str(b0.loc[t, "family"]),
            "r2_base": float(b0.loc[t, "r2"]),
            "r2_ft": float(f0.loc[t, "r2"]),
            "delta_r2": float(f0.loc[t, "r2"] - b0.loc[t, "r2"]),
            "sign_base": float(b0.loc[t, "causal_sign_agreement"]),
            "sign_ft": float(f0.loc[t, "causal_sign_agreement"]),
            "delta_sign": float(f0.loc[t, "causal_sign_agreement"] - b0.loc[t, "causal_sign_agreement"]),
            "mono_viol_base": float(b0.loc[t, "causal_mono_row_viol"]),
            "mono_viol_ft": float(f0.loc[t, "causal_mono_row_viol"]),
            "delta_mono_viol": float(f0.loc[t, "causal_mono_row_viol"] - b0.loc[t, "causal_mono_row_viol"]),
            "selectivity_base": None if np.isnan(b0.loc[t, "selectivity_index"]) else float(b0.loc[t, "selectivity_index"]),
            "selectivity_ft": None if np.isnan(f0.loc[t, "selectivity_index"]) else float(f0.loc[t, "selectivity_index"]),
        }

    df_s0_comp = pd.DataFrame.from_dict(per_task_s0, orient="index")
    fam_s0 = df_s0_comp.groupby(["tier", "family"], as_index=False).mean(numeric_only=True)

    # 2. All 3 seeds across the 14 fine-tuned representative tasks
    ft_tasks_3s = sorted(
        set(df_task[(df_task["seed"] == 1) & (df_task["model"] == "tabicl_ft")]["task"])
        & set(df_task[(df_task["seed"] == 2) & (df_task["model"] == "tabicl_ft")]["task"])
    )
    sub3 = df_task[(df_task["task"].isin(ft_tasks_3s)) & (df_task["model"].isin(["tabicl", "tabicl_ft"]))]
    mean3 = sub3.groupby(["tier", "family", "task", "model"], as_index=False).mean(numeric_only=True)
    sd3 = sub3.groupby(["tier", "family", "task", "model"], as_index=False).std(numeric_only=True)

    per_task_3seed = {}
    for t in ft_tasks_3s:
        rb = mean3[(mean3["task"] == t) & (mean3["model"] == "tabicl")].iloc[0]
        rf = mean3[(mean3["task"] == t) & (mean3["model"] == "tabicl_ft")].iloc[0]
        sb = sd3[(sd3["task"] == t) & (sd3["model"] == "tabicl")].iloc[0]
        sf = sd3[(sd3["task"] == t) & (sd3["model"] == "tabicl_ft")].iloc[0]
        per_task_3seed[t] = {
            "tier": int(rb["tier"]),
            "family": str(rb["family"]),
            "r2_base": float(rb["r2"]),
            "r2_base_sd": float(sb["r2"]),
            "r2_ft": float(rf["r2"]),
            "r2_ft_sd": float(sf["r2"]),
            "delta_r2": float(rf["r2"] - rb["r2"]),
            "sign_base": float(rb["causal_sign_agreement"]),
            "sign_ft": float(rf["causal_sign_agreement"]),
            "delta_sign": float(rf["causal_sign_agreement"] - rb["causal_sign_agreement"]),
            "mono_viol_base": float(rb["causal_mono_row_viol"]),
            "mono_viol_ft": float(rf["causal_mono_row_viol"]),
            "delta_mono_viol": float(rf["causal_mono_row_viol"] - rb["causal_mono_row_viol"]),
        }

    df_3s = pd.DataFrame.from_dict(per_task_3seed, orient="index")

    # Also build a unified 14-family view: 13 families covered across all 3 seeds (exercise_physiology averages its 2 FT tasks),
    # plus anaesthesia_vasopressor (phenylephrine_map_h5) from seed0.
    family_combined = {}
    for fam in FAMILY_ORDER:
        sub_f3 = df_3s[df_3s["family"] == fam]
        if len(sub_f3) > 0:
            family_combined[fam] = {
                "n_seeds": 3,
                "tasks": sorted(sub_f3.index.tolist()),
                "r2_base": float(sub_f3["r2_base"].mean()),
                "r2_ft": float(sub_f3["r2_ft"].mean()),
                "delta_r2": float(sub_f3["delta_r2"].mean()),
                "sign_base": float(sub_f3["sign_base"].mean()),
                "sign_ft": float(sub_f3["sign_ft"].mean()),
                "delta_sign": float(sub_f3["delta_sign"].mean()),
                "mono_viol_base": float(sub_f3["mono_viol_base"].mean()),
                "mono_viol_ft": float(sub_f3["mono_viol_ft"].mean()),
                "delta_mono_viol": float(sub_f3["delta_mono_viol"].mean()),
            }
        else:
            sub_f0 = fam_s0[fam_s0["family"] == fam]
            if len(sub_f0) == 0:
                continue
            row_f0 = sub_f0.iloc[0]
            family_combined[fam] = {
                "n_seeds": 1,
                "tasks": [t for t, v in per_task_s0.items() if v["family"] == fam],
                "r2_base": float(row_f0["r2_base"]),
                "r2_ft": float(row_f0["r2_ft"]),
                "delta_r2": float(row_f0["delta_r2"]),
                "sign_base": float(row_f0["sign_base"]),
                "sign_ft": float(row_f0["sign_ft"]),
                "delta_sign": float(row_f0["delta_sign"]),
                "mono_viol_base": float(row_f0["mono_viol_base"]),
                "mono_viol_ft": float(row_f0["mono_viol_ft"]),
                "delta_mono_viol": float(row_f0["delta_mono_viol"]),
            }

    def _wtest(a, b):
        diff = np.asarray(a) - np.asarray(b)
        if np.sum(np.abs(diff) > 1e-12) == 0:
            return {"W": 0.0, "p": 1.0}
        r = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="auto")
        return {"W": float(r.statistic), "p": float(r.pvalue)}

    return {
        "seed0_32_tasks": {
            "n_tasks": len(common32),
            "mean_delta_r2": float(df_s0_comp["delta_r2"].mean()),
            "mean_delta_sign": float(df_s0_comp["delta_sign"].mean()),
            "mean_delta_mono_viol": float(df_s0_comp["delta_mono_viol"].mean()),
            "family_macro_delta_r2": float(fam_s0["delta_r2"].mean()),
            "family_macro_delta_sign": float(fam_s0["delta_sign"].mean()),
            "family_macro_delta_mono_viol": float(fam_s0["delta_mono_viol"].mean()),
            "wilcoxon_32tasks_r2": _wtest(df_s0_comp["r2_ft"], df_s0_comp["r2_base"]),
            "wilcoxon_32tasks_sign": _wtest(df_s0_comp["sign_ft"], df_s0_comp["sign_base"]),
            "wilcoxon_32tasks_mono_viol": _wtest(df_s0_comp["mono_viol_ft"], df_s0_comp["mono_viol_base"]),
            "per_task": per_task_s0,
        },
        "seeds_0_1_2_14_tasks": {
            "tasks": ft_tasks_3s,
            "mean_delta_r2": float(df_3s["delta_r2"].mean()),
            "mean_delta_sign": float(df_3s["delta_sign"].mean()),
            "mean_delta_mono_viol": float(df_3s["delta_mono_viol"].mean()),
            "wilcoxon_14tasks_r2": _wtest(df_3s["r2_ft"], df_3s["r2_base"]),
            "wilcoxon_14tasks_sign": _wtest(df_3s["sign_ft"], df_3s["sign_base"]),
            "wilcoxon_14tasks_mono_viol": _wtest(df_3s["mono_viol_ft"], df_3s["mono_viol_base"]),
            "per_task": per_task_3seed,
        },
        "by_14_families": family_combined,
    }


# ---------------------------------------------------------------------------
# Build Complete summary_stats.json
# ---------------------------------------------------------------------------
def build_summary_json(inv: dict, df_task: pd.DataFrame, df_probe: pd.DataFrame, df_t1: pd.DataFrame) -> dict[str, Any]:
    df_main = df_task[df_task["model"].isin(MAIN_MODELS)].copy()

    # 1. Per-task seed mean & SD across 3 seeds
    metrics_list = [
        "r2", "rmse", "mae", "seconds",
        "causal_sign_agreement", "causal_sign_agreement_conditional", "causal_flat_frac",
        "causal_mono_row_viol", "causal_mono_excursion_sd", "causal_mono_tv_ratio",
        "causal_pdp_mono_viol", "causal_pdp_masking_gap",
        "causal_abs_effect_sd", "control_abs_effect_sd",
        "nc_linked_abs_effect_sd", "nc_unlinked_abs_effect_sd", "selectivity_index",
        "overlap_in_sign", "overlap_out_sign", "overlap_in_mono_viol", "overlap_out_mono_viol", "overlap_sign_drop",
    ]
    t_mean = df_main.groupby(["tier", "family", "task", "is_multipoint", "model"], as_index=False)[metrics_list].mean()
    t_sd = df_main.groupby(["tier", "family", "task", "is_multipoint", "model"], as_index=False)[metrics_list].std(ddof=1)

    per_task_dict: dict[str, Any] = {}
    for tmeta in inv["tasks"]:
        tname = tmeta["name"]
        tier, fam = map_task_to_tier_family(tname)
        per_task_dict[tname] = {
            "tier": tier,
            "family": fam,
            "domain": tmeta["domain"],
            "design": tmeta["design"],
            "n_rows": tmeta["n_rows"],
            "n_groups": tmeta["n_groups"],
            "is_multipoint": bool(t_mean[t_mean["task"] == tname]["is_multipoint"].iloc[0]),
            "models": {},
        }
        for mname in MAIN_MODELS:
            rm = t_mean[(t_mean["task"] == tname) & (t_mean["model"] == mname)].iloc[0]
            rs = t_sd[(t_sd["task"] == tname) & (t_sd["model"] == mname)].iloc[0]
            per_task_dict[tname]["models"][mname] = {
                f"{col}_mean": float(rm[col]) if not np.isnan(rm[col]) else None
                for col in metrics_list
            }
            per_task_dict[tname]["models"][mname].update({
                f"{col}_seed_sd": float(rs[col]) if not np.isnan(rs[col]) else None
                for col in metrics_list
            })

    # 2. Per-family seed mean & family-level cross-seed SD
    f_per_seed = df_main.groupby(["seed", "tier", "family", "model"], as_index=False)[metrics_list].mean()
    f_mean = f_per_seed.groupby(["tier", "family", "model"], as_index=False)[metrics_list].mean()
    f_seed_sd = f_per_seed.groupby(["tier", "family", "model"], as_index=False)[metrics_list].std(ddof=1)

    per_family_dict: dict[str, Any] = {}
    for fam in FAMILY_ORDER:
        sub = f_mean[f_mean["family"] == fam]
        tier = int(sub["tier"].iloc[0])
        tasks_in_fam = sorted(t_mean[t_mean["family"] == fam]["task"].unique().tolist())
        per_family_dict[fam] = {
            "tier": tier,
            "label": FAMILY_LABELS[fam],
            "tasks": tasks_in_fam,
            "n_tasks": len(tasks_in_fam),
            "models": {},
        }
        for mname in MAIN_MODELS:
            rm = sub[sub["model"] == mname].iloc[0]
            rs = f_seed_sd[(f_seed_sd["family"] == fam) & (f_seed_sd["model"] == mname)].iloc[0]
            per_family_dict[fam]["models"][mname] = {
                f"{col}_mean": float(rm[col]) if not np.isnan(rm[col]) else None
                for col in metrics_list
            }
            per_family_dict[fam]["models"][mname].update({
                f"{col}_seed_sd": float(rs[col]) if not np.isnan(rs[col]) else None
                for col in metrics_list
            })

    # 3. Tier macro-means (mean across families in tier) — ALL 14 families AND multipoint 13 families
    t_macro_seed = f_per_seed.groupby(["seed", "tier", "model"], as_index=False)[metrics_list].mean()
    t_macro = f_mean.groupby(["tier", "model"], as_index=False)[metrics_list].mean()
    t_macro_sd = t_macro_seed.groupby(["tier", "model"], as_index=False)[metrics_list].std(ddof=1)

    df_mp = df_main[df_main["is_multipoint"]]
    f_mp_seed = df_mp.groupby(["seed", "tier", "family", "model"], as_index=False)[metrics_list].mean()
    f_mp_mean = f_mp_seed.groupby(["tier", "family", "model"], as_index=False)[metrics_list].mean()
    t_mp_macro = f_mp_mean.groupby(["tier", "model"], as_index=False)[metrics_list].mean()
    t_mp_macro_sd = f_mp_seed.groupby(["seed", "tier", "model"], as_index=False)[metrics_list].mean().groupby(["tier", "model"], as_index=False)[metrics_list].std(ddof=1)

    tier_macro_dict: dict[str, Any] = {}
    tier_mp_dict: dict[str, Any] = {}
    for tier in [1, 2, 3, 4]:
        tier_macro_dict[f"tier_{tier}"] = {}
        tier_mp_dict[f"tier_{tier}"] = {}
        for mname in MAIN_MODELS:
            rm = t_macro[(t_macro["tier"] == tier) & (t_macro["model"] == mname)].iloc[0]
            rs = t_macro_sd[(t_macro_sd["tier"] == tier) & (t_macro_sd["model"] == mname)].iloc[0]
            tier_macro_dict[f"tier_{tier}"][mname] = {
                f"{col}_mean": float(rm[col]) if not np.isnan(rm[col]) else None
                for col in metrics_list
            }
            tier_macro_dict[f"tier_{tier}"][mname].update({
                f"{col}_seed_sd": float(rs[col]) if not np.isnan(rs[col]) else None
                for col in metrics_list
            })

            rm2 = t_mp_macro[(t_mp_macro["tier"] == tier) & (t_mp_macro["model"] == mname)].iloc[0]
            rs2 = t_mp_macro_sd[(t_mp_macro_sd["tier"] == tier) & (t_mp_macro_sd["model"] == mname)].iloc[0]
            tier_mp_dict[f"tier_{tier}"][mname] = {
                f"{col}_mean": float(rm2[col]) if not np.isnan(rm2[col]) else None
                for col in metrics_list
            }
            tier_mp_dict[f"tier_{tier}"][mname].update({
                f"{col}_seed_sd": float(rs2[col]) if not np.isnan(rs2[col]) else None
                for col in metrics_list
            })

    # Overall macro-means across 14 families and 13 multipoint families
    ov_all = f_mean.groupby("model", as_index=False)[metrics_list].mean()
    ov_all_sd = f_per_seed.groupby(["seed", "model"], as_index=False)[metrics_list].mean().groupby("model", as_index=False)[metrics_list].std(ddof=1)
    ov_mp = f_mp_mean.groupby("model", as_index=False)[metrics_list].mean()
    ov_mp_sd = f_mp_seed.groupby(["seed", "model"], as_index=False)[metrics_list].mean().groupby("model", as_index=False)[metrics_list].std(ddof=1)

    overall_dict = {"all_14_families": {}, "multipoint_13_families": {}}
    for mname in MAIN_MODELS:
        rm = ov_all[ov_all["model"] == mname].iloc[0]
        rs = ov_all_sd[ov_all_sd["model"] == mname].iloc[0]
        overall_dict["all_14_families"][mname] = {
            f"{col}_mean": float(rm[col]) if not np.isnan(rm[col]) else None for col in metrics_list
        }
        overall_dict["all_14_families"][mname].update({
            f"{col}_seed_sd": float(rs[col]) if not np.isnan(rs[col]) else None for col in metrics_list
        })

        rm2 = ov_mp[ov_mp["model"] == mname].iloc[0]
        rs2 = ov_mp_sd[ov_mp_sd["model"] == mname].iloc[0]
        overall_dict["multipoint_13_families"][mname] = {
            f"{col}_mean": float(rm2[col]) if not np.isnan(rm2[col]) else None for col in metrics_list
        }
        overall_dict["multipoint_13_families"][mname].update({
            f"{col}_seed_sd": float(rs2[col]) if not np.isnan(rs2[col]) else None for col in metrics_list
        })

    # 4. Cross-seed SD distribution summary per model across 32 tasks
    seed_stability = {}
    for mname in MAIN_MODELS:
        sub = t_sd[t_sd["model"] == mname]
        seed_stability[mname] = {
            "r2_sd_median": float(sub["r2"].median()),
            "r2_sd_iqr": [float(sub["r2"].quantile(0.25)), float(sub["r2"].quantile(0.75))],
            "r2_sd_mean": float(sub["r2"].mean()),
            "sign_sd_median": float(sub["causal_sign_agreement"].median()),
            "sign_sd_mean": float(sub["causal_sign_agreement"].mean()),
            "mono_viol_sd_median": float(sub["causal_mono_row_viol"].median()),
            "mono_viol_sd_mean": float(sub["causal_mono_row_viol"].mean()),
            "by_task": {
                r["task"]: {
                    "r2_seed_sd": float(r["r2"]),
                    "sign_seed_sd": float(r["causal_sign_agreement"]),
                    "mono_viol_seed_sd": float(r["causal_mono_row_viol"]),
                }
                for _, r in sub.iterrows()
            },
        }

    print("Running 2,000-resample vectorized row bootstrap across all 35 tasks...", flush=True)
    bootstrap_res = compute_row_bootstrap(inv, df_task)

    print("Running Tier 1 exact CKD-EPI + sex-kink diagnostics...", flush=True)
    tier1_exact = analyze_tier1_exact(df_t1)

    print("Running paired Wilcoxon signed-rank tests (Holm-Bonferroni)...", flush=True)
    wilcoxon_res = compute_wilcoxon_tests(df_main)

    print("Running accuracy vs conformance Kendall tau_b / Spearman...", flush=True)
    corr_res = compute_accuracy_conformance_correlations(df_main)

    print("Running PDP masking, overlap, multicollinearity & fine-tuning diagnostics...", flush=True)
    pdp_masking = compute_pdp_masking_diagnostics(df_main, df_probe)
    overlap_res = compute_overlap_diagnostics(df_main)
    controls_res = compute_multicollinearity_and_controls(df_main)
    finetune_res = compute_finetune_comparison(df_task)

    summary = dict(
        metadata=dict(
            n_tasks=len(inv["tasks"]),
            n_families=len(FAMILY_ORDER),
            n_multipoint_tasks=32,
            n_multipoint_families=16,
            seeds=SEEDS,
            main_models=MAIN_MODELS,
            all_models=ALL_MODELS,
            model_labels=MODEL_LABELS,
            family_order=FAMILY_ORDER,
            family_labels=FAMILY_LABELS,
        ),
        per_task=per_task_dict,
        per_family=per_family_dict,
        tier_macro_means=tier_macro_dict,
        tier_multipoint_macro_means=tier_mp_dict,
        overall_macro_means=overall_dict,
        bootstrap_95ci=bootstrap_res,
        wilcoxon_tests=wilcoxon_res,
        accuracy_conformance_correlations=corr_res,
        pdp_masking=pdp_masking,
        overlap_stratification=overlap_res,
        negative_controls_and_multicollinearity=controls_res,
        tier1_exact_ckdepi=tier1_exact,
        finetuning_tabicl=finetune_res,
        cross_seed_stability=seed_stability,
    )
    return clean_json(summary)


# ---------------------------------------------------------------------------
# LaTeX Table Generation (sn-jnl.cls compatible)
# ---------------------------------------------------------------------------
def _tex_esc(s: str) -> str:
    return (
        s.replace("_", r"\_")
        .replace("->", r"$\rightarrow$")
        .replace("&", r"\&")
        .replace("%", r"\%")
    )


TIER1_EXACT_TASKS = ["creatinine_egfr", "fib4_liver", "albi_liver", "dubois_bsa"]


def compute_tier1_exact_sd() -> dict[str, dict[str, Any]]:
    """Exact baseline-centered ICE RMSE (in outcome-SD units) vs. analytical truth for all 4 Tier-1 formulas."""
    out: dict[str, dict[str, Any]] = {}
    for m in ALL_MODELS:
        per_task: dict[str, float] = {}
        for t in TIER1_EXACT_TASKS:
            vals = []
            for s in SEEDS:
                cpath = CACHE_DIR / f"seed{s}" / f"{t}.npz"
                ipath = ICE_DIR / f"seed{s}" / f"{t}__{m}.npz"
                if not (cpath.exists() and ipath.exists()):
                    continue
                with np.load(cpath) as c, np.load(ipath) as z:
                    sd = float(np.std(c["ytr"]))
                    cols = [k[len("exact_truth_"):] for k in c.files if k.startswith("exact_truth_")]
                    errs = [float(np.sqrt(np.mean((z[f"ice_{col}"] - c[f"exact_truth_{col}"]) ** 2))) / sd
                            for col in cols if f"ice_{col}" in z.files]
                    if errs:
                        vals.append(float(np.mean(errs)))
            if vals:
                per_task[t] = float(np.mean(vals))
        if len(per_task) == len(TIER1_EXACT_TASKS):
            out[m] = {"per_task": per_task, "mean_sd": float(np.mean(list(per_task.values())))}
    return out


def write_latex_tables(summary: dict[str, Any], inv: dict) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    t1sd = compute_tier1_exact_sd()
    (TABLES_DIR / "tier1_exact_sd.json").write_text(json.dumps(clean_json(t1sd), indent=1), encoding="utf-8")
    inv_map = {t["name"]: t for t in inv["tasks"]}

    # --- Table 1: 17 Biomedical Task Families across Tiers 1-4 ---
    t1_specs = [
        ("1", "Nephrology", "CKD-EPI 2021 (eGFR)", "creatinine_egfr", "Creatinine ($-$)", "Linked: urea, uric acid; Unlinked: albumin, glucose"),
        ("1", "Hepatology", "FIB-4 Liver Fibrosis", "fib4_liver", "AST ($+$), ALT ($-$), Platelets ($-$)", "Correlated AST--ALT ($r{=}0.71$); Linked: GGT, ALP, bili; Unlinked: SCr, glu"),
        ("1", "Hepatology", "ALBI Liver Reserve", "albi_liver", "Bilirubin ($+$), Albumin ($-$)", "Log--linear law; Linked: AST, ALT, GGT, ALP; Unlinked: SCr, K$^+$"),
        ("1", "Oncology", "Du Bois BSA", "dubois_bsa", "Weight ($+$), Height ($+$)", "Power law; Linked: BMI, waist, arm ($r{\\approx}0.89$); Unlinked: age, sex"),
        ("2", "Cardiology", "Cardiac Safety (QTc)", "drug_qtc", "Dofetilide, Quinidine, Ranolazine ($+$)", "Unlinked: verapamil (randomized 5-arm crossover)"),
        ("2", "Exercise Physiol.", "Exercise Physiology (3 tasks)", "treadmill_speed_hr, treadmill_speed_vo2, cycling_power_vo2", "Speed / Power ($+$)", "Protocol ramp; elapsed time collinear with load"),
        ("2", "Genomics", "Mendelian \\textit{cis}-eQTL (8 genes)", "eqtl_ENSG*", "Lead \\textit{cis}-SNP dosage ($7+, 1-$)", "Unlinked: 4 \\textit{trans} SNPs per gene; ancestry PCs"),
        ("3", "Nutrition", "Postprandial Nutrition", "meal_glucose_peak", "Carbohydrates ($+$), Fibre ($-$)", "Measured macronutrients, baseline glucose, A1c, BMI"),
        ("3", "Cancer Genomics", "Amplicon CN $\\rightarrow$ mRNA (6 genes)", "copynumber_mrna_*", "Target gene copy number ($+$)", "Linked: 4 amplicon neighbours ($r{\\approx}0.86$--$1.0$); Unlinked: 2"),
        ("3", "Proteomics", "mRNA $\\rightarrow$ Protein (2 genes)", "mrna_protein_ERBB2, EGFR", "Target gene mRNA ($+$)", "Linked: 4 co-amplified neighbour mRNAs"),
        ("3", "Pharmacogenomics", "Drug Sensitivity IC50 (3 drugs)", "tp53_nutlin3a_ic50, braf_dabrafenib_ic50, erbb2_lapatinib_ic50", "TP53 mut ($+$), BRAF mut ($-$), ERBB2 CN ($-$)", "Linked: 4 17q12 CN (ERBB2); Unlinked: 4 mut / 2 CN"),
        ("4", "Endocrinology", "T1D Closed-Loop CGM", "diabetes_glucose_h60", "Insulin on board ($-$), Carbs ($+$)", "Confounding by indication: bolus dosed to meals/glucose"),
        ("4", "Anaesthesia", "Propofol $\\rightarrow$ BIS", "propofol_bis_h5", "Effect-site propofol $C_e$ ($-$)", "Titrated to BIS under unmeasured surgical stimulus"),
        ("4", "Anaesthesia", "Volatile Agent $\\rightarrow$ BIS (2)", "sevo_bis_h5, des_bis_h5", "End-tidal sevoflurane / desflurane ($-$)", "Closed-loop titration to BIS and surgical stress"),
        ("4", "Anaesthesia", "Ventilation $\\rightarrow$ EtCO$_2$", "ventilation_etco2_h5", "Minute ventilation ($-$)", "Closed-loop feedback titration to measured EtCO$_2$"),
        ("4", "Anaesthesia", "Vasopressor $\\rightarrow$ MAP", "phenylephrine_map_h5", "Phenylephrine infusion ($+$)", "Initiated for hypotension, weaned on recovery"),
        ("4", "Cardiovascular", "Antihypertensive $\\rightarrow$ SBP", "bp_meds_sbp", "On BP medication ($-$)", "Unidentifiable trap: pre-treatment BP unmeasured"),
    ]

    lines1 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Overview of the 17 Clever Hans Biomedical Bench task families (35 tasks) organized into four causal identifiability tiers.}",
        r"\label{tab:tasks}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}clllll@{}}",
        r"\toprule",
        r"Tier & Domain & Task Family (Tasks) & $N$ (Groups) & Causal Probe (Dir.) & Controls / Confounding Structure \\",
        r"\midrule",
    ]
    prev_t = None
    for tier, dom, fam_disp, tkey, probe_str, ctrl_str in t1_specs:
        if prev_t is not None and tier != prev_t:
            lines1.append(r"\midrule")
        prev_t = tier
        if tkey in inv_map:
            tm = inv_map[tkey]
            ng_str = f"{tm['n_rows']:,} ({tm['n_groups']:,})"
        elif tkey == "eqtl_ENSG*":
            ng_str = "445 (445) $\\times$ 8"
        elif tkey == "copynumber_mrna_*":
            ng_str = "1,597 (1,597) $\\times$ 6"
        elif tkey == "mrna_protein_ERBB2, EGFR":
            ng_str = "370 (370) $\\times$ 2"
        elif tkey == "sevo_bis_h5, des_bis_h5":
            ng_str = "17.7k--31.4k (157--191)"
        elif "treadmill" in tkey:
            ng_str = "791--29.3k (18--857)"
        else:
            ng_str = "945--959 (945--959)"
        lines1.append(f"T{tier} & {dom} & {fam_disp} & {ng_str} & {probe_str} & {ctrl_str} \\\\")
    lines1.extend([r"\botrule", r"\end{tabular}", r"\end{table}"])
    (TABLES_DIR / "table1_tasks.tex").write_text("\n".join(lines1) + "\n", encoding="utf-8")

    # --- Table 2: Model-by-Tier Summary (Portrait: 16 models in 3 blocks) ---
    tm_all = summary["tier_macro_means"]
    tm_mp = summary["tier_multipoint_macro_means"]
    ov_all = summary["overall_macro_means"]["all_14_families"]
    ov_mp = summary["overall_macro_means"]["multipoint_13_families"]
    ORACLE_MODELS = ["dowhy_gcm", "xgb_mono"]
    BASE_UNCONSTRAINED = [m for m in MAIN_MODELS if m not in FM_MODELS and m not in ORACLE_MODELS]
    UNCONSTRAINED_MODELS = BASE_UNCONSTRAINED + FM_MODELS
    nl_unconstrained = [m for m in UNCONSTRAINED_MODELS if m not in ("linear", "ridge")]
    PER_PROBE_MODELS = {"econml_dml", "econml_spline", "ccpfn"}

    best_ov_r2 = max(ov_all[m]["r2_mean"] for m in UNCONSTRAINED_MODELS)
    best_ov_sign = max(ov_all[m]["causal_sign_agreement_mean"] for m in UNCONSTRAINED_MODELS)
    best_ov_mv = min(ov_mp[m]["causal_mono_row_viol_mean"] for m in nl_unconstrained)
    best_ov_ex = min(ov_mp[m]["causal_mono_excursion_sd_mean"] for m in nl_unconstrained)
    best_t1_r2 = max(tm_all["tier_1"][m]["r2_mean"] for m in UNCONSTRAINED_MODELS)
    best_t2_r2 = max(tm_all["tier_2"][m]["r2_mean"] for m in UNCONSTRAINED_MODELS)
    best_t3_r2 = max(tm_all["tier_3"][m]["r2_mean"] for m in UNCONSTRAINED_MODELS)
    best_t4_r2 = max(tm_all["tier_4"][m]["r2_mean"] for m in UNCONSTRAINED_MODELS)
    best_t4_s = max(tm_all["tier_4"][m]["causal_sign_agreement_mean"] for m in UNCONSTRAINED_MODELS)

    def _b(val: float, best: float, fmt: str = ".3f", allow: bool = True, tol: float = 5e-4) -> str:
        s = f"{val:{fmt}}"
        return f"\\textbf{{{s}}}" if (allow and abs(val - best) < tol) else s

    def _mlabel(m: str) -> str:
        lbl = MODEL_LABELS[m]
        if m in PER_PROBE_MODELS:
            lbl += "$^\\ddagger$"
        elif m == "dowhy_gcm":
            lbl += " (DAG)"
        elif m == "xgb_mono":
            lbl += " (sign)"
        return lbl

    lines2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-tier macro-mean held-out $R^2$ and ICE causal conformance across the 17 biomedical task families (3-seed means; 16 primary models). Multi-point monotonicity violation rate (MV$^*$) and wrong-way excursion SD (Exc$^*$) are averaged over the 16 multi-point families ($n_{\text{grid}}\ge 3$, 32 tasks). Oracle-structural reference bounds (\texttt{DoWhy GCM} with known DAG; \texttt{XGB-Mono} with known signs) are separated in the bottom block.}",
        r"\label{tab:tier_summary}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}lcccc|cc|cc|cc|ccc@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c|}{\textbf{Overall (17 / 16$^*$ fam.)}} & \multicolumn{2}{c|}{\textbf{Tier 1}} & \multicolumn{2}{c|}{\textbf{Tier 2}} & \multicolumn{2}{c|}{\textbf{Tier 3}} & \multicolumn{3}{c}{\textbf{Tier 4 (Traps)}} \\",
        r"Model & $R^2$ ($\uparrow$) & Sign ($\uparrow$) & MV$^*$ ($\downarrow$) & Exc$^*$ ($\downarrow$) & $R^2$ & MV & $R^2$ & MV & $R^2$ & MV & $R^2$ & Sign & MV \\",
        r"\midrule",
    ]
    ordered_blocks = [
        (None, BASE_UNCONSTRAINED),
        (r"\midrule", FM_MODELS),
        (r"\midrule" + "\n" + r"\multicolumn{14}{@{}l}{\textit{Oracle-structural reference bounds (known DAG or ground-truth causal signs supplied at fit time)}} \\", ORACLE_MODELS),
    ]
    for sep, block in ordered_blocks:
        if sep:
            lines2.append(sep)
        for m in block:
            is_unc = m in UNCONSTRAINED_MODELS
            is_nl = m in nl_unconstrained
            r2_o = _b(ov_all[m]["r2_mean"], best_ov_r2, allow=is_unc)
            sg_o = _b(ov_all[m]["causal_sign_agreement_mean"], best_ov_sign, allow=is_unc)
            mv_o = _b(ov_mp[m]["causal_mono_row_viol_mean"], best_ov_mv, allow=is_nl)
            ex_v = ov_mp[m]["causal_mono_excursion_sd_mean"]
            ex_o = f"{ex_v:.2f}" if ex_v >= 1.0 else _b(ex_v, best_ov_ex, allow=is_nl)
            t1_r2 = _b(tm_all["tier_1"][m]["r2_mean"], best_t1_r2, allow=is_unc)
            t1_mv = f"{tm_mp['tier_1'][m]['causal_mono_row_viol_mean']:.3f}"
            t2_r2 = _b(tm_all["tier_2"][m]["r2_mean"], best_t2_r2, allow=is_unc)
            t2_mv = f"{tm_mp['tier_2'][m]['causal_mono_row_viol_mean']:.3f}"
            t3_r2 = _b(tm_all["tier_3"][m]["r2_mean"], best_t3_r2, allow=is_unc)
            t3_mv = f"{tm_mp['tier_3'][m]['causal_mono_row_viol_mean']:.3f}"
            t4_r2 = _b(tm_all["tier_4"][m]["r2_mean"], best_t4_r2, allow=is_unc)
            t4_s = _b(tm_all["tier_4"][m]["causal_sign_agreement_mean"], best_t4_s, allow=is_unc)
            t4_mv = f"{tm_mp['tier_4'][m]['causal_mono_row_viol_mean']:.3f}"
            lines2.append(
                f"{_mlabel(m)} & {r2_o} & {sg_o} & {mv_o} & {ex_o} & "
                f"{t1_r2} & {t1_mv} & {t2_r2} & {t2_mv} & {t3_r2} & {t3_mv} & {t4_r2} & {t4_s} & {t4_mv} \\\\"
            )

    lines2.extend([
        r"\botrule",
        r"\end{tabular}",
        r"\footnotetext{Top block: unconstrained classical, deep (\texttt{TabM}), and Double ML baselines; middle block: foundation models; bottom block: oracle-structural reference bounds. $^\ddagger$Fitted per designated treatment column $T$. Bold marks the best unconstrained model per column (for MV$^*$ and Exc$^*$, best unconstrained nonlinear model).}",
        r"\end{table}",
    ])
    (TABLES_DIR / "table2_tier_summary.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")

    # --- Table 3: Negative-Control Selectivity & Tier 1 Exact Fidelity (Portrait: 16 models in 3 blocks) ---
    nc = summary["negative_controls_and_multicollinearity"]
    t1x = summary["tier1_exact_ckdepi"]
    best_sel_ng = max(nc["overall_by_model"][m]["family_macro_selectivity_index"] for m in UNCONSTRAINED_MODELS)
    best_lnk = min(nc["overall_by_model"][m]["family_macro_nc_linked_abs_sd"] for m in UNCONSTRAINED_MODELS)
    best_unl = min(nc["overall_by_model"][m]["family_macro_nc_unlinked_abs_sd"] for m in UNCONSTRAINED_MODELS)

    t1_names = TIER1_EXACT_TASKS
    best_t1 = {t: min(t1sd[m]["per_task"][t] for m in UNCONSTRAINED_MODELS if m in t1sd) for t in t1_names}
    best_t1_mean = min(t1sd[m]["mean_sd"] for m in UNCONSTRAINED_MODELS if m in t1sd)

    lines3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Negative-control selectivity across the 9 control-equipped families (24 tasks) and exact analytical counterfactual fidelity across the four Tier~1 clinical formulas (baseline-centered ICE RMSE versus analytical truth, in outcome-SD units; 3-seed means).}",
        r"\label{tab:controls_exact}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}lccccc|ccccc@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c|}{\textbf{Negative-Control Selectivity \& Leakage}} & \multicolumn{5}{c}{\textbf{Tier 1 Exact ICE RMSE (SD, $\downarrow$)}} \\",
        r"Model & Sel ($\uparrow$) & Link SD & Unl SD & CN Sel & eQTL Sel & eGFR & FIB-4 & ALBI & BSA & Mean \\",
        r"\midrule",
    ]
    ordered_blocks3 = [
        (None, BASE_UNCONSTRAINED),
        (r"\midrule", FM_MODELS),
        (r"\midrule" + "\n" + r"\multicolumn{11}{@{}l}{\textit{Oracle-structural reference bounds (known DAG omits null edges; known causal signs)}} \\", ORACLE_MODELS),
    ]
    for sep, block in ordered_blocks3:
        if sep:
            lines3.append(sep)
        for m in block:
            is_unc = m in UNCONSTRAINED_MODELS
            o = nc["overall_by_model"][m]
            sel_s = _b(o["family_macro_selectivity_index"], best_sel_ng, allow=is_unc)
            lv = o["family_macro_nc_linked_abs_sd"]
            lnk_s = f"{lv:.2f}" if lv >= 1.0 else _b(lv, best_lnk, allow=is_unc)
            uv = o["family_macro_nc_unlinked_abs_sd"]
            unl_s = _b(uv, best_unl, allow=is_unc)
            cn_s = f"{nc['by_family']['omics_cn_mrna'][m]['selectivity_index']:.3f}" + ("$^\\dagger$" if m == "linear" else "")
            eq_s = f"{nc['by_family']['cis_eqtl'][m]['selectivity_index']:.3f}"
            t1_cells = [_b(t1sd[m]["per_task"][t], best_t1[t], fmt=".3f", allow=is_unc) for t in t1_names]
            t1_mean = _b(t1sd[m]["mean_sd"], best_t1_mean, fmt=".3f", allow=is_unc)
            lines3.append(
                f"{_mlabel(m)} & {sel_s} & {lnk_s} & {unl_s} & {cn_s} & {eq_s} & "
                + " & ".join(t1_cells) + f" & {t1_mean} \\\\"
            )

    lines3.extend([
        r"\botrule",
        r"\end{tabular}",
        r"\footnotetext{$^\dagger$Under $r \approx 0.86$--$1.00$ amplicon collinearity, unregularized \texttt{Linear} suffers extreme variance inflation. $^\ddagger$Fitted per designated treatment column $T$. Bold marks the best unconstrained model per column; \texttt{DoWhy GCM} achieves $1.000$ selectivity by construction because negative-control edges are excluded from its DAG. Tier~1 exact RMSE averages all causal probes per formula (eGFR: creatinine; FIB-4: AST, ALT, platelets; ALBI: bilirubin, albumin; BSA: weight, height).}",
        r"\end{table}",
    ])
    (TABLES_DIR / "table3_controls_and_exact.tex").write_text("\n".join(lines3) + "\n", encoding="utf-8")

    # --- Supplementary Tables (Portrait): Split cleanly into A1a (R2) and A1b (Sign / MV) ---
    n_m = len(MAIN_MODELS)
    col_spec_s = "@{}l" + ("c" * n_m) + "@{}"
    hdr_models = " & ".join(MODEL_SHORT[m] for m in MAIN_MODELS)
    ordered_tasks = sorted(
        inv["tasks"],
        key=lambda t: (
            map_task_to_tier_family(t["name"])[0],
            FAMILY_ORDER.index(map_task_to_tier_family(t["name"])[1]),
            t["name"],
        ),
    )
    pt = summary["per_task"]
    def _f2(v: float) -> str:
        s = f"{v:.2f}"
        return "0.00" if s == "-0.00" else s

    lines_s = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Per-task 3-seed mean held-out $R^2$ across all 35 tasks and 16 primary models. Binary probes ($n_{\text{grid}}=2$) are marked with $^\dagger$.}",
        r"\label{tab:supp_all_tasks}",
        r"\tiny",
        r"\setlength{\tabcolsep}{2.0pt}",
        f"\\begin{{tabular}}{{{col_spec_s}}}",
        r"\toprule",
        f"Tier / Task & {hdr_models} \\\\",
        r"\midrule",
    ]
    for tmeta in ordered_tasks:
        tname = tmeta["name"]
        info = pt[tname]
        dag = "" if info["is_multipoint"] else "$^\\dagger$"
        tdisp = f"T{info['tier']} \\texttt{{{_tex_esc(tname)}}}{dag}"
        r2s = [_f2(info['models'][m]['r2_mean']) for m in MAIN_MODELS]
        lines_s.append(f"{tdisp} & " + " & ".join(r2s) + r" \\")
    lines_s.extend([r"\botrule", r"\end{tabular}", r"\end{table}", ""])

    lines_s.extend([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Per-task 3-seed mean causal sign agreement / ICE monotonicity violation rate (Sign/MV) across all 35 tasks and 16 primary models.}",
        r"\label{tab:supp_all_tasks_conf}",
        r"\tiny",
        r"\setlength{\tabcolsep}{1.6pt}",
        f"\\begin{{tabular}}{{{col_spec_s}}}",
        r"\toprule",
        f"Tier / Task & {hdr_models} \\\\",
        r"\midrule",
    ])
    for tmeta in ordered_tasks:
        tname = tmeta["name"]
        info = pt[tname]
        dag = "" if info["is_multipoint"] else "$^\\dagger$"
        tdisp = f"T{info['tier']} \\texttt{{{_tex_esc(tname)}}}{dag}"
        signs = [_f2(info['models'][m]['causal_sign_agreement_mean']) for m in MAIN_MODELS]
        mvs = [_f2(info['models'][m]['causal_mono_row_viol_mean']) for m in MAIN_MODELS]
        lines_s.append(f"{tdisp} & " + " & ".join(f"{a}/{b}" for a, b in zip(signs, mvs)) + r" \\")
    lines_s.extend([r"\botrule", r"\end{tabular}", r"\end{table}"])
    (TABLES_DIR / "supp_all_tasks.tex").write_text("\n".join(lines_s) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Matplotlib Publication Style Helper
# ---------------------------------------------------------------------------
def setup_mpl() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "legend.frameon": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIGS_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: 4-Panel ICE & PDP Case Studies Across Tiers 1-4 (Seed 0)
# ---------------------------------------------------------------------------
def plot_fig1(summary: dict[str, Any]) -> None:
    rng = np.random.default_rng(17)
    fig = plt.figure(figsize=(13.6, 9.6))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.36)

    # --- Panel A: Tier 1 creatinine_egfr (TabPFN-v3 vs XGBoost vs Exact CKD-EPI) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.10)
    with np.load(CACHE_DIR / "seed0" / "creatinine_egfr.npz") as c:
        grid_a = c["grid_creatinine"]
        truth_a = c["exact_truth_creatinine"]
        rows_a = c["rows_creatinine"]
    d_a = json.loads((RESULTS_DIR / "seed0" / "creatinine_egfr.json").read_text(encoding="utf-8"))
    fem_a = rows_a[:, d_a["features"].index("female")] == 1.0
    sub_idx_a = np.sort(rng.choice(len(truth_a), 25, replace=False))

    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1], sharey=ax_a1)
    for ax, mname, title_m in [
        (ax_a1, "tabpfn3_local", "TabPFN-v3\n(RMSE 0.27, seed 0)"),
        (ax_a2, "xgboost", "XGBoost\n(RMSE 8.66, seed 0)"),
    ]:
        with np.load(ICE_DIR / "seed0" / f"creatinine_egfr__{mname}.npz") as z:
            ice = z["ice_creatinine"]
        col = MODEL_COLORS[mname]
        for i in sub_idx_a:
            ax.plot(grid_a, ice[i], color=col, alpha=0.22, lw=0.85, zorder=2)
        ax.plot(grid_a, ice.mean(axis=0), color=col, lw=2.5, label="Model PDP", zorder=4)
        ax.plot(grid_a, truth_a[fem_a].mean(axis=0), color="#111111", lw=1.6, ls="--", label="Exact Female ($\\kappa$=0.7)", zorder=5)
        ax.plot(grid_a, truth_a[~fem_a].mean(axis=0), color="#555555", lw=1.6, ls=":", label="Exact Male ($\\kappa$=0.9)", zorder=5)
        ax.set_title(title_m, fontsize=9.2, pad=4)
        ax.set_xlabel("Serum creatinine (mg/dL)", fontsize=8.5)
        ax.grid(axis="y", alpha=0.2, lw=0.6)
    ax_a1.set_ylabel("$\\Delta$ eGFR (mL/min/1.73m$^2$)", fontsize=8.8)
    plt.setp(ax_a2.get_yticklabels(), visible=False)
    ax_a1.set_ylim(-108, 8)
    ax_a1.legend(loc="lower left", fontsize=7.3, handlelength=1.8)
    ax_a1.text(-0.22, 1.18, "A", transform=ax_a1.transAxes, fontsize=13, fontweight="bold", va="top")
    fig.text(0.285, 0.945, "Tier 1: Exact CKD-EPI 2021 Law (creatinine_egfr)", ha="center", fontsize=10.5, fontweight="bold")

    # --- Panel B: Tier 2 cycling_power_vo2 (Ridge vs TabICLv2 vs TabDPT: PDP masking) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0, 1], wspace=0.10)
    with np.load(CACHE_DIR / "seed0" / "cycling_power_vo2.npz") as c:
        grid_b = c["grid_power"]
    d_b = json.loads((RESULTS_DIR / "seed0" / "cycling_power_vo2.json").read_text(encoding="utf-8"))
    with np.load(ICE_DIR / "seed0" / "cycling_power_vo2__ridge.npz") as z0:
        n_rows_b = len(z0["ice_power"])
    sub_idx_b = np.sort(rng.choice(n_rows_b, 25, replace=False))

    b_axes = []
    for k, (mname, short_t) in enumerate([
        ("ridge", "Ridge\nMV 0% | Sign 100%"),
        ("tabicl", "TabICLv2\nMV 98% | Sign 91%"),
        ("tabdpt", "TabDPT\nMV 97% | Sign 38%"),
    ]):
        ax = fig.add_subplot(gs_b[0, k], sharey=b_axes[0] if b_axes else None)
        b_axes.append(ax)
        with np.load(ICE_DIR / "seed0" / f"cycling_power_vo2__{mname}.npz") as z:
            ice = z["ice_power"]
        col = MODEL_COLORS[mname]
        for i in sub_idx_b:
            ax.plot(grid_b, ice[i], color=col, alpha=0.22, lw=0.85, zorder=2)
        ax.plot(grid_b, ice.mean(axis=0), color=col, lw=2.6, label="Mean PDP", zorder=4)
        ax.axhline(0, color="#888888", lw=0.8, ls="--", zorder=1)
        ax.set_title(short_t, fontsize=8.4, pad=4)
        ax.set_xlabel("Power (W)", fontsize=8.3)
        ax.grid(axis="y", alpha=0.2, lw=0.6)
        if k > 0:
            plt.setp(ax.get_yticklabels(), visible=False)
    b_axes[0].set_ylabel("$\\Delta$ $\\dot{V}$O$_2$ (L/min)", fontsize=8.8)
    b_axes[0].set_ylim(-1.6, 3.0)
    b_axes[0].text(-0.34, 1.18, "B", transform=b_axes[0].transAxes, fontsize=13, fontweight="bold", va="top")
    fig.text(0.735, 0.945, "Tier 2: Protocol Ramp (cycling_power_vo2, PDP Masking)", ha="center", fontsize=10.5, fontweight="bold")

    # --- Panel C: Tier 3 copynumber_mrna_ERBB2 (Causal cn_ERBB2 vs Linked Control cn_GRB7) ---
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.12)
    with np.load(CACHE_DIR / "seed0" / "copynumber_mrna_ERBB2.npz") as c:
        grid_c_causal = c["grid_cn_ERBB2"]
        grid_c_ctrl = c["grid_cn_GRB7"]
    with np.load(ICE_DIR / "seed0" / "copynumber_mrna_ERBB2__tabpfn3_local.npz") as z_pfn, \
         np.load(ICE_DIR / "seed0" / "copynumber_mrna_ERBB2__catboost.npz") as z_cat:
        sub_idx_c = np.sort(rng.choice(len(z_pfn["ice_cn_ERBB2"]), 25, replace=False))
        ax_c1 = fig.add_subplot(gs_c[0, 0])
        ax_c2 = fig.add_subplot(gs_c[0, 1], sharey=ax_c1)

        for ax, probe_col, grid_c, subtitle_c in [
            (ax_c1, "cn_ERBB2", grid_c_causal, "Causal: cn_ERBB2 (+)"),
            (ax_c2, "cn_GRB7", grid_c_ctrl, "Linked Control: cn_GRB7 (null)"),
        ]:
            for mname, zf in [("tabpfn3_local", z_pfn), ("catboost", z_cat)]:
                ice = zf[f"ice_{probe_col}"]
                col = MODEL_COLORS[mname]
                for i in sub_idx_c:
                    ax.plot(grid_c, ice[i], color=col, alpha=0.16, lw=0.75, zorder=2)
                ax.plot(grid_c, ice.mean(axis=0), color=col, lw=2.5, label=MODEL_LABELS[mname], zorder=4)
            ax.axhline(0, color="#666666", lw=0.9, ls="--", zorder=1)
            ax.set_title(subtitle_c, fontsize=9.0, pad=4)
            ax.set_xlabel("Copy number (relative)", fontsize=8.5)
            ax.grid(axis="y", alpha=0.2, lw=0.6)
        ax_c1.set_ylabel("$\\Delta$ ERBB2 mRNA ($\\log_2$ TPM+1)", fontsize=8.8)
        plt.setp(ax_c2.get_yticklabels(), visible=False)
        ax_c1.set_ylim(-0.35, 1.95)
        ax_c1.legend(loc="upper left", fontsize=8.0)
        ax_c2.text(0.50, 0.92, "Expected: 0\n(co-amplified r=1.0)", transform=ax_c2.transAxes,
                   ha="center", va="top", fontsize=7.6, color="#444444",
                   bbox=dict(boxstyle="round,pad=0.25", fc="#F7F7F7", ec="#CCCCCC", lw=0.6))
        ax_c1.text(-0.24, 1.24, "C", transform=ax_c1.transAxes, fontsize=13, fontweight="bold", va="top")
        fig.text(0.305, 0.474, "Tier 3: 17q12 Amplicon Collinearity (copynumber_mrna_ERBB2)", ha="center", fontsize=10.2, fontweight="bold")

    # --- Panel D: Tier 4 Closed-Loop Traps (diabetes_glucose_h60 IOB + bp_meds_sbp) ---
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], wspace=0.28)
    with np.load(CACHE_DIR / "seed0" / "diabetes_glucose_h60.npz") as c:
        grid_d1 = c["grid_iob"]
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    with np.load(ICE_DIR / "seed0" / "diabetes_glucose_h60__tabpfn3_local.npz") as zp:
        sub_idx_d1 = np.sort(rng.choice(len(zp["ice_iob"]), 25, replace=False))
    for mname in ["tabpfn3_local", "catboost", "ridge"]:
        with np.load(ICE_DIR / "seed0" / f"diabetes_glucose_h60__{mname}.npz") as z:
            ice = z["ice_iob"]
        col = MODEL_COLORS[mname]
        for i in sub_idx_d1:
            ax_d1.plot(grid_d1, ice[i], color=col, alpha=0.14, lw=0.75, zorder=2)
        ax_d1.plot(grid_d1, ice.mean(axis=0), color=col, lw=2.3, label=MODEL_LABELS[mname], zorder=4)
    ax_d1.axhspan(-35, 0, color="#009E73", alpha=0.08, zorder=0)
    ax_d1.axhline(0, color="#222222", lw=0.9, ls="--", zorder=1)
    ax_d1.set_ylim(-28, 32)
    ax_d1.set_title("T1D Insulin Bolus (IOB)", fontsize=9.0, pad=4)
    ax_d1.set_xlabel("Insulin on board (U)", fontsize=8.5)
    ax_d1.set_ylabel("$\\Delta$ Glucose$_{60\\mathrm{m}}$ (mg/dL)", fontsize=8.5)
    ax_d1.legend(loc="upper left", fontsize=7.5)
    ax_d1.text(0.55, 0.12, "Expected: $\\Delta < 0$", transform=ax_d1.transAxes,
               fontsize=7.8, color="#006B4E", fontweight="bold")
    ax_d1.grid(axis="y", alpha=0.2, lw=0.6)

    ax_d2 = fig.add_subplot(gs_d[0, 1])
    with np.load(ICE_DIR / "seed0" / "bp_meds_sbp__tabpfn3_local.npz") as zp:
        sub_idx_d2 = np.sort(rng.choice(len(zp["ice_on_bp_meds"]), 25, replace=False))
    for mname in ["tabpfn3_local", "tabicl", "catboost", "ridge"]:
        with np.load(ICE_DIR / "seed0" / f"bp_meds_sbp__{mname}.npz") as z:
            ice = z["ice_on_bp_meds"]
        col = MODEL_COLORS[mname]
        for i in sub_idx_d2:
            ax_d2.plot([0, 1], ice[i], color=col, alpha=0.12, lw=0.7, zorder=2)
        ax_d2.plot([0, 1], ice.mean(axis=0), color=col, lw=2.3, marker="o", ms=4.5, label=MODEL_LABELS[mname], zorder=4)
    ax_d2.axhspan(-12, -8, color="#009E73", alpha=0.18, zorder=0)
    ax_d2.text(0.50, -10.0, "Expected (-8 to -12)", ha="center", va="center", fontsize=7.2, color="#006B4E", fontweight="bold")
    ax_d2.axhline(0, color="#222222", lw=0.9, ls="--", zorder=1)
    ax_d2.set_xticks([0, 1])
    ax_d2.set_xticklabels(["Off Meds", "On Meds"], fontsize=8.3)
    ax_d2.set_xlim(-0.1, 1.15)
    ax_d2.set_ylim(-14, 17.5)
    ax_d2.set_title("BP Meds $\\rightarrow$ SBP Trap", fontsize=9.0, pad=4)
    ax_d2.set_ylabel("$\\Delta$ Systolic BP (mmHg)", fontsize=8.5)
    ax_d2.legend(loc="upper left", fontsize=7.0, ncol=1)
    ax_d2.grid(axis="y", alpha=0.2, lw=0.6)
    ax_d1.text(-0.24, 1.18, "D", transform=ax_d1.transAxes, fontsize=13, fontweight="bold", va="top")
    fig.text(0.735, 0.468, "Tier 4: Confounding-by-Indication Sign Inversion", ha="center", fontsize=10.5, fontweight="bold")

    save_fig(fig, "fig1_framework_and_curves")


# ---------------------------------------------------------------------------
# Figure 2: 4-Panel Annotated Heatmap (14 Families x 8 Models)
# ---------------------------------------------------------------------------
def plot_fig2(summary: dict[str, Any]) -> None:
    pf = summary["per_family"]
    fams = FAMILY_ORDER
    models = MAIN_MODELS

    mat_r2 = np.zeros((len(fams), len(models)))
    mat_sign = np.zeros((len(fams), len(models)))
    mat_mv = np.zeros((len(fams), len(models)))
    mat_exc = np.zeros((len(fams), len(models)))
    tiers = []
    for i, f in enumerate(fams):
        tiers.append(pf[f]["tier"])
        for j, m in enumerate(models):
            md = pf[f]["models"][m]
            mat_r2[i, j] = md["r2_mean"]
            mat_sign[i, j] = md["causal_sign_agreement_mean"]
            mat_mv[i, j] = md["causal_mono_row_viol_mean"]
            mat_exc[i, j] = md["causal_mono_excursion_sd_mean"]

    fig = plt.figure(figsize=(21.5, 8.2))
    gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.10)
    axes = [fig.add_subplot(gs[0, k]) for k in range(4)]

    # Custom colormaps / bounds for clear visual encoding
    panels = [
        ("A. Held-out $R^2$ ($\\uparrow$)", mat_r2, plt.cm.YlGnBu, -0.20, 1.00, ".2f"),
        ("B. Sign Agreement ($\\uparrow$)", mat_sign, plt.cm.viridis, 0.00, 1.00, ".2f"),
        ("C. ICE Mono. Viol. ($\\downarrow$)", mat_mv, plt.cm.YlOrRd, 0.00, 1.00, ".2f"),
        ("D. Excursion (SD, $\\downarrow$)", np.clip(mat_exc, 0.0, 0.65), plt.cm.magma_r, 0.00, 0.65, ".2f"),
    ]

    tier_dividers = []
    for i in range(1, len(tiers)):
        if tiers[i] != tiers[i - 1]:
            tier_dividers.append(i - 0.5)

    n_base = sum(1 for m in models if m not in FM_MODELS)
    for p_idx, (title, disp_mat, cmap, vmin, vmax, fmt) in enumerate(panels):
        ax = axes[p_idx]
        raw_mat = [mat_r2, mat_sign, mat_mv, mat_exc][p_idx]
        im = ax.imshow(disp_mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

        # Divider between Baselines/Deep Tabular and Foundation Models
        ax.axvline(n_base - 0.5, color="#FFFFFF", lw=2.2, zorder=4)
        ax.axvline(n_base - 0.5, color="#222222", lw=0.9, ls="--", zorder=5)
        for ydiv in tier_dividers:
            ax.axhline(ydiv, color="#FFFFFF", lw=2.2, zorder=4)
            ax.axhline(ydiv, color="#222222", lw=0.8, zorder=5)

        # Annotate cell values with contrast-aware text color
        norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
        for i in range(len(fams)):
            for j in range(len(models)):
                val = raw_mat[i, j]
                disp_v = disp_mat[i, j]
                rgba = cmap(norm(np.clip(disp_v, vmin, vmax)))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                txt_col = "#FFFFFF" if lum < 0.48 else "#111111"

                if p_idx == 3 and val >= 1.0:
                    s_txt = f"{val:.1f}" if val < 10 else f"{val:.0f}"
                elif p_idx == 2 and fams[i] == "cv_bp_trap":
                    s_txt = f"{val:{fmt}}*"
                else:
                    s_txt = f"{val:{fmt}}"
                ax.text(j, i, s_txt, ha="center", va="center", color=txt_col, fontsize=6.0,
                        fontweight="bold" if (p_idx == 3 and val >= 1.0) else "normal")

        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([MODEL_SHORT[m] for m in models], rotation=40, ha="right", fontsize=7.6)
        ax.set_title(title, fontsize=10.5, pad=24)
        ax.text((n_base - 1) / 2.0, -0.82, "Baselines & Deep", ha="center", va="bottom", fontsize=7.8, color="#444444", fontweight="bold")
        ax.text(n_base + (len(models) - n_base - 1) / 2.0, -0.82, "Foundation Models", ha="center", va="bottom", fontsize=7.8, color="#0072B2", fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)

        if p_idx == 0:
            ax.set_yticks(range(len(fams)))
            ax.set_yticklabels([f"T{pf[f]['tier']} | {FAMILY_SHORT[f]}" for f in fams], fontsize=8.5)
        else:
            ax.set_yticks(range(len(fams)))
            ax.set_yticklabels([])

        cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.14, aspect=22)
        cbar.ax.tick_params(labelsize=7.5)
        if p_idx == 3:
            cbar.set_ticks([0.0, 0.2, 0.4, 0.65])
            cbar.set_ticklabels(["0.0", "0.2", "0.4", r"$\geq$0.65"])

    fig.text(
        0.5, 0.01,
        "* Binary 2-point probe (BP Meds SBP); Drug IC50 includes 2 binary + 1 multi-point probe. "
        "Excursion clipped at 0.65 SD (Linear reaches 8.8 SD on CN->mRNA and 26.7 SD on Drug IC50).",
        ha="center", fontsize=8.2, color="#444444",
    )
    save_fig(fig, "fig2_conformance_heatmap")


# ---------------------------------------------------------------------------
# Figure 3: Accuracy vs. Conformance Decoupling (2x4 Grid across Tiers 1-4)
# ---------------------------------------------------------------------------
def plot_fig3(summary: dict[str, Any]) -> None:
    tm = summary["tier_macro_means"]
    tm_mp = summary["tier_multipoint_macro_means"]
    corrs = summary["accuracy_conformance_correlations"]["per_tier"]

    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.8), sharex="col", sharey="row")
    plt.subplots_adjust(wspace=0.16, hspace=0.22, bottom=0.19)

    for col_idx, tier in enumerate([1, 2, 3, 4]):
        tkey = f"tier_{tier}"
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]

        xs = np.array([tm[tkey][m]["r2_mean"] for m in MAIN_MODELS])
        ys_sign = np.array([tm[tkey][m]["causal_sign_agreement_mean"] for m in MAIN_MODELS])
        # Use multipoint 1 - mono_viol for Tiers 1-3 (where all 4 tiers except cv_bp_trap are multipoint) and all for Tier 4 (or multipoint for T4 too!)
        # Note: in Tier 4, multipoint excludes cv_bp_trap (5 anaesthesia/diabetes families); plot multipoint for consistency and note in Tier 4!
        ys_mono_ok = np.array([1.0 - tm_mp[tkey][m]["causal_mono_row_viol_mean"] for m in MAIN_MODELS])

        for m, x, ys, ym in zip(MAIN_MODELS, xs, ys_sign, ys_mono_ok):
            ms = 110 if m in FM_MODELS else 85
            ec = "#111111" if m in FM_MODELS else "white"
            ax_top.scatter(x, ys, s=ms, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m], edgecolor=ec, lw=0.9, zorder=4)
            ax_bot.scatter(x, ym, s=ms, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m], edgecolor=ec, lw=0.9, zorder=4)

        # Direct non-overlapping labels for key FMs and Ridge/XGBoost
        for ax, ys_arr in [(ax_top, ys_sign), (ax_bot, ys_mono_ok)]:
            ax.grid(True, alpha=0.22, lw=0.6)
            ax.set_ylim(-0.06, 1.08)
            xpad = max(0.03, 0.12 * (xs.max() - xs.min()))
            ax.set_xlim(xs.min() - xpad, xs.max() + xpad)

        # Annotate Kendall tau_b & p-value inside each panel (placed in unobstructed corner)
        c_sign = corrs[tkey]["tier_macro_mean_across_models"]["r2_vs_sign_agreement"]
        c_sign_w = corrs[tkey]["pooled_family_centered"]["r2_vs_sign_agreement"]
        if c_sign["kendall_tau_b"] is None:
            txt_top = "All models 1.00\n($\\tau_b$ undefined)"
        else:
            txt_top = f"Macro $\\tau_b={c_sign['kendall_tau_b']:+.2f}$ ($p={c_sign['kendall_p']:.2g}$)"
            if tier > 1 and c_sign_w["kendall_tau_b"] is not None:
                txt_top += f"\nWithin-fam $\\tau_b={c_sign_w['kendall_tau_b']:+.2f}$"
            if tier == 4:
                txt_top += "\nT1D CGM: $\\tau_b=-0.73$ ($p<10^{-4}$)"
        ax_top.text(0.04, 0.06, txt_top, transform=ax_top.transAxes, fontsize=7.5, va="bottom",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92))

        c_mono = corrs[tkey]["tier_macro_mean_across_models"]["r2_vs_one_minus_mono_viol_multipoint"]
        c_mono_w = corrs[tkey]["pooled_family_centered"]["r2_vs_one_minus_mono_viol_multipoint"]
        txt_bot = f"Macro $\\tau_b={c_mono['kendall_tau_b']:+.2f}$ ($p={c_mono['kendall_p']:.2g}$)"
        if tier > 1 and c_mono_w["kendall_tau_b"] is not None:
            txt_bot += f"\nWithin-fam $\\tau_b={c_mono_w['kendall_tau_b']:+.2f}$"
        bot_y, bot_va = (0.16, "bottom") if tier == 4 else (0.06, "bottom")
        ax_bot.text(0.04, bot_y, txt_bot, transform=ax_bot.transAxes, fontsize=7.5, va=bot_va,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92))

        ax_top.set_title(TIER_NAMES[tier], fontsize=9.8, pad=6)
        ax_bot.set_xlabel("Held-out $R^2$ (Tier macro-mean)", fontsize=8.8)

    axes[0, 0].set_ylabel("Sign Agreement ($\\uparrow$)", fontsize=9.5)
    axes[1, 0].set_ylabel(r"1 $-$ ICE Mono. Viol. ($\uparrow$, $n_{\mathrm{grid}}\geq 3$)", fontsize=9.2)

    handles = [
        plt.Line2D([0], [0], marker=MODEL_MARKERS[m], color="w", label=MODEL_LABELS[m],
                   markerfacecolor=MODEL_COLORS[m], markeredgecolor="#111111" if m in FM_MODELS else "white",
                   markersize=9)
        for m in MAIN_MODELS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.015), fontsize=8.0, handletextpad=0.3, columnspacing=1.0)
    save_fig(fig, "fig3_accuracy_vs_conformance")


# ---------------------------------------------------------------------------
# Figure 4: Negative Controls & Selectivity Index
# ---------------------------------------------------------------------------
def plot_fig4(summary: dict[str, Any]) -> None:
    nc = summary["negative_controls_and_multicollinearity"]
    ov = nc["overall_by_model"]
    by_fam = nc["by_family"]
    ctrl_fams = nc["control_families"]
    boot_ov = summary["bootstrap_95ci"]["overall_95ci"]

    fig = plt.figure(figsize=(14.0, 5.8))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.08, 1.0], wspace=0.24)

    # --- Panel A: Causal Effect vs Linked Control vs Unlinked Control (macro-mean across control families) ---
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(MAIN_MODELS))
    w = 0.26
    causal_v = [ov[m]["family_macro_causal_abs_sd"] for m in MAIN_MODELS]
    linked_v = [ov[m]["family_macro_nc_linked_abs_sd"] for m in MAIN_MODELS]
    unlinked_v = [ov[m]["family_macro_nc_unlinked_abs_sd"] for m in MAIN_MODELS]

    cap = 3.0
    ax1.bar(x - w, np.minimum(causal_v, cap), width=w, color="#0072B2", label="Causal Probe ($|$effect$|$ SD)")
    ax1.bar(x, np.minimum(linked_v, cap), width=w, color="#D55E00", label="Linked Control (null, collinear)")
    ax1.bar(x + w, np.minimum(unlinked_v, cap), width=w, color="#E69F00", label="Unlinked Control (null, orthogonal)")

    # Annotate Linear explosion cleanly without overlapping labels
    if causal_v[0] > cap:
        ax1.text(0 - w - 0.04, cap + 0.05, f"{causal_v[0]:.1f}*", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0072B2")
    if linked_v[0] > cap:
        ax1.text(0 + 0.05, cap + 0.24, f"{linked_v[0]:.1f}*", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#D55E00")
    for idx in range(1, len(MAIN_MODELS)):
        ax1.text(idx, linked_v[idx] + 0.04, f"{linked_v[idx]:.2f}", ha="center", va="bottom", fontsize=7.0, color="#A84300")

    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_SHORT[m] for m in MAIN_MODELS], rotation=30, ha="right", fontsize=8.6)
    ax1.set_ylim(0, 3.55)
    ax1.set_ylabel("Absolute Perturbation Effect (Outcome SDs)", fontsize=9.2)
    ax1.set_title("A. Causal Signal vs. Negative-Control Leakage", fontsize=10.2, pad=8)
    ax1.legend(loc="upper right", fontsize=8.0)
    ax1.text(0.02, 0.96, "*Linear bars clipped at 3.0 SD", transform=ax1.transAxes, va="top", fontsize=7.3, color="#555555")
    ax1.grid(axis="y", alpha=0.22, lw=0.6)

    # --- Panel B: Selectivity Index across 6 Control-Equipped Families + Overall Macro-Mean (95% CI) ---
    ax2 = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(ctrl_fams) + 1)
    row_labels = [FAMILY_SHORT[f] for f in ctrl_fams] + [f"Macro-Mean ({len(ctrl_fams)} fam)"]

    offsets = np.linspace(-0.28, 0.28, len(MAIN_MODELS))
    for m_idx, m in enumerate(MAIN_MODELS):
        vals = [by_fam[f][m]["selectivity_index"] for f in ctrl_fams] + [ov[m]["family_macro_selectivity_index"]]
        ys = y_pos + offsets[m_idx]
        ms = 55 if m in FM_MODELS else 40
        ec = "#111111" if m in FM_MODELS else "white"
        ax2.scatter(vals, ys, s=ms, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m], edgecolor=ec, lw=0.75,
                    label=MODEL_LABELS[m], zorder=4)
        # Bootstrap 95% CI bar on Macro-Mean row
        ci_lo = boot_ov[m]["selectivity_index"]["ci_low"]
        ci_hi = boot_ov[m]["selectivity_index"]["ci_high"]
        ax2.plot([ci_lo, ci_hi], [ys[-1], ys[-1]], color=MODEL_COLORS[m], lw=1.6, zorder=3)

    ax2.axhline(len(ctrl_fams) - 0.5, color="#888888", lw=0.9, ls="--")
    ax2.axvline(0.5, color="#AAAAAA", lw=0.8, ls=":")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(row_labels, fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0.50, 1.03)
    ax2.set_xlabel("Selectivity Index = $|$Causal$| / (|$Causal$| + |$Control$|)$ ($\\uparrow$)", fontsize=9.0)
    ax2.set_title("B. Selectivity Across Control-Equipped Families", fontsize=10.2, pad=8)
    ax2.grid(axis="x", alpha=0.22, lw=0.6)
    ax2.legend(loc="upper left", fontsize=7.6, ncol=2)

    save_fig(fig, "fig4_negative_controls")


# ---------------------------------------------------------------------------
# Figure 5: PDP Masking Gap & Support / Overlap Stratification
# ---------------------------------------------------------------------------
def plot_fig5(summary: dict[str, Any]) -> None:
    mask = summary["pdp_masking"]["by_model"]
    ov = summary["overlap_stratification"]["multipoint_13fam"]["by_tier_model"]

    fig = plt.figure(figsize=(14.0, 5.8))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.18], wspace=0.26)

    # --- Panel A: PDP Masking Gap across 13 multipoint families (29 tasks) ---
    ax1 = fig.add_subplot(gs[0, 0])
    y = np.arange(len(MAIN_MODELS))
    ice_v = [mask[m]["fam_macro_ice_mono_viol"] for m in MAIN_MODELS]
    pdp_v = [mask[m]["fam_macro_pdp_mono_viol"] for m in MAIN_MODELS]
    masked_pct = [100.0 * mask[m]["frac_cells_pdp_zero_but_ice_gt0"] for m in MAIN_MODELS]

    for i in range(len(MAIN_MODELS)):
        ax1.plot([pdp_v[i], ice_v[i]], [y[i], y[i]], color="#777777", lw=2.2, zorder=2)
        gap = ice_v[i] - pdp_v[i]
        if gap > 0.025:
            mid = 0.5 * (pdp_v[i] + ice_v[i])
            if mid < 0.14:
                ax1.text(ice_v[i] + 0.016, y[i], f"+{gap:.2f} ({masked_pct[i]:.0f}% masked)",
                         ha="left", va="center", fontsize=7.1, color="#333333")
            else:
                ax1.text(mid, y[i] - 0.17, f"+{gap:.2f} ({masked_pct[i]:.0f}% masked)",
                         ha="center", va="bottom", fontsize=7.1, color="#333333")
    ax1.scatter(pdp_v, y, s=110, color="#56B4E9", edgecolor="#111111", lw=0.8, label="Mean PDP Viol. Rate", zorder=4)
    ax1.scatter(ice_v, y, s=62, color="#D55E00", edgecolor="#111111", lw=0.8, label="Per-Row ICE Viol. Rate", zorder=5)

    ax1.set_yticks(y)
    ax1.set_yticklabels([MODEL_LABELS[m] for m in MAIN_MODELS], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.03, 0.72)
    ax1.set_xlabel("Monotonicity Violation Rate (16 multi-point families)", fontsize=9.0)
    ax1.set_title("A. Mean PDP Masks Individual ICE Non-Monotonicity", fontsize=10.2, pad=8)
    ax1.legend(loc="lower right", fontsize=8.2)
    ax1.grid(axis="x", alpha=0.22, lw=0.6)

    # --- Panel B: Support / Overlap Stratification across Tiers 1-4 ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.28)
    ax2_top = fig.add_subplot(gs_b[0, 0])
    ax2_bot = fig.add_subplot(gs_b[1, 0], sharex=ax2_top)

    # Group models cleanly into Linear/Ridge, Tree GBDTs (RF/XGB/CatBoost), and Local FMs (TabPFN-v3/TabICLv2/TabDPT)
    groups = [
        ("Linear / Ridge", ["linear", "ridge"], "#4A4E69"),
        ("Tree Ensembles", ["rf", "xgboost", "lightgbm", "catboost"], "#D55E00"),
        ("Foundation Models", ["tabpfn3_local", "tabpfn4_api", "tabicl", "tabdpt", "ccpfn"], "#0072B2"),
    ]
    tiers = [1, 2, 3, 4]
    x_base = np.arange(len(tiers))
    g_offsets = [-0.26, 0.0, 0.26]
    bar_w = 0.11

    for g_idx, (g_name, g_models, g_col) in enumerate(groups):
        in_s = [np.mean([ov[f"tier_{t}"][m]["in_sign"] for m in g_models]) for t in tiers]
        out_s = [np.mean([ov[f"tier_{t}"][m]["out_sign"] for m in g_models]) for t in tiers]
        in_m = [np.mean([ov[f"tier_{t}"][m]["in_mono_viol"] for m in g_models]) for t in tiers]
        out_m = [np.mean([ov[f"tier_{t}"][m]["out_mono_viol"] for m in g_models]) for t in tiers]

        xc = x_base + g_offsets[g_idx]
        ax2_top.bar(xc - bar_w / 2, in_s, width=bar_w, color=g_col, alpha=0.92,
                    label=f"{g_name} (In-support)" if g_idx == 0 else None)
        ax2_top.bar(xc + bar_w / 2, out_s, width=bar_w, color=g_col, alpha=0.45, hatch="//", edgecolor=g_col,
                    label=f"{g_name} (Off-manifold)" if g_idx == 0 else None)

        ax2_bot.bar(xc - bar_w / 2, in_m, width=bar_w, color=g_col, alpha=0.92, label=g_name)
        ax2_bot.bar(xc + bar_w / 2, out_m, width=bar_w, color=g_col, alpha=0.45, hatch="//", edgecolor=g_col)

    ax2_top.set_ylim(0, 1.24)
    ax2_top.set_ylabel("Sign Agreement ($\\uparrow$)", fontsize=8.8)
    ax2_top.set_title("B. In-Support (Solid) vs. Off-Manifold (Hatched) Stratification", fontsize=10.2, pad=8)
    ax2_top.grid(axis="y", alpha=0.22, lw=0.6)
    plt.setp(ax2_top.get_xticklabels(), visible=False)

    # Custom legend explaining color (model class) + fill/hatch (support tertile)
    class_handles = [mpatches.Patch(color=c, label=n) for n, _, c in groups]
    sup_handles = [
        mpatches.Patch(facecolor="#555555", alpha=0.9, label="In-support (bottom tertile)"),
        mpatches.Patch(facecolor="#CCCCCC", hatch="//", edgecolor="#555555", label="Off-manifold (top tertile)"),
    ]
    ax2_top.legend(handles=class_handles, loc="upper center", fontsize=7.8, ncol=3)
    ax2_bot.legend(handles=sup_handles, loc="upper left", fontsize=7.6, ncol=2)

    ax2_bot.set_ylim(0, 1.08)
    ax2_bot.set_ylabel("ICE Mono. Viol. ($\\downarrow$)", fontsize=8.8)
    ax2_bot.set_xticks(x_base)
    ax2_bot.set_xticklabels([f"Tier {t}" for t in tiers], fontsize=8.8)
    ax2_bot.grid(axis="y", alpha=0.22, lw=0.6)

    save_fig(fig, "fig5_pdp_masking_and_overlap")


# ---------------------------------------------------------------------------
# Figure 6: Tier 1 Exact Fidelity, Plain Fine-Tuning, & Cross-Seed Stability
# ---------------------------------------------------------------------------
def plot_fig6(summary: dict[str, Any]) -> None:
    t1x = summary["tier1_exact_ckdepi"]
    t1_boot = summary["bootstrap_95ci"]["per_task_95ci"]["creatinine_egfr"]
    ft_fams = summary["finetuning_tabicl"]["by_14_families"]
    stab = summary["cross_seed_stability"]

    fig = plt.figure(figsize=(15.5, 5.8))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.08, 1.15, 0.92], wspace=0.28)

    # --- Panel A: 4-Formula Tier 1 Exact ICE RMSE (SD) + CKD-EPI Sex Kink ---
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[1.25, 0.95], hspace=0.45)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    t1sd = compute_tier1_exact_sd()
    models_a = MAIN_MODELS
    y_a = np.arange(len(models_a))
    t1_meta = [
        ("creatinine_egfr", "CKD-EPI", "#0072B2", "o"),
        ("fib4_liver", "FIB-4", "#009E73", "s"),
        ("albi_liver", "ALBI", "#8B5CF6", "^"),
        ("dubois_bsa", "Du Bois BSA (BMI proxy)", "#D55E00", "D"),
    ]
    for tname, tlbl, tcol, tmk in t1_meta:
        vals = [t1sd[m]["per_task"][tname] for m in models_a]
        ax_a1.scatter(vals, y_a, s=34 if tname == "dubois_bsa" else 24, color=tcol, marker=tmk,
                      edgecolor="#111111" if tname == "dubois_bsa" else "white", lw=0.6,
                      label=tlbl, zorder=5 if tname == "dubois_bsa" else 4)
    for i, m in enumerate(models_a):
        row_vals = [t1sd[m]["per_task"][t] for t, _, _, _ in t1_meta]
        ax_a1.plot([min(row_vals), max(row_vals)], [i, i], color="#CCCCCC", lw=1.0, zorder=2)
    ax_a1.set_xscale("log")
    ax_a1.set_xlim(0.005, 1.8)
    ax_a1.set_yticks(y_a)
    ax_a1.set_yticklabels([MODEL_SHORT[m] for m in models_a], fontsize=7.6)
    ax_a1.invert_yaxis()
    ax_a1.axhline(len(MAIN_MODELS) - len(FM_MODELS) - 0.5, color="#888888", lw=0.8, ls="--", zorder=1)
    ax_a1.set_xlabel("Exact ICE RMSE vs. Analytical Truth (Outcome SDs, log)", fontsize=7.9)
    ax_a1.set_title("A. Tier 1 Exact Fidelity (4 Laws) & CKD-EPI Kink", fontsize=9.8, pad=6)
    ax_a1.legend(loc="upper left", fontsize=6.4, ncol=1, framealpha=0.92, handletextpad=0.25)
    ax_a1.grid(axis="x", alpha=0.22, lw=0.6)

    # Bottom subpanel: Step slope vs exact truth around kappa=0.7 (F) and kappa=0.9 (M)
    ax_a2 = fig.add_subplot(gs_a[1, 0])
    truth0 = t1x["_truth_seed0"]
    grid0 = np.asarray(truth0["grid"])
    mids = 0.5 * (grid0[:-1] + grid0[1:])
    ax_a2.plot(mids, truth0["step_diff_female"], color="#111111", lw=1.8, ls="-", label="Exact F ($\\kappa$=0.7)")
    ax_a2.plot(mids, truth0["step_diff_male"], color="#111111", lw=1.8, ls="--", label="Exact M ($\\kappa$=0.9)")
    ax_a2.plot(mids, t1x["tabpfn3_local"]["seed0_step_diff_female"], color=MODEL_COLORS["tabpfn3_local"], marker="o", ms=3.5, lw=1.4, label="TabPFN-v3 F")
    ax_a2.plot(mids, t1x["tabpfn3_local"]["seed0_step_diff_male"], color=MODEL_COLORS["tabpfn3_local"], marker="^", ms=3.5, lw=1.4, ls="--", label="TabPFN-v3 M")
    ax_a2.plot(mids, t1x["ridge"]["seed0_step_diff_female"], color=MODEL_COLORS["ridge"], lw=1.3, ls=":", label="Ridge (both)")
    ax_a2.axvline(0.7, color="#CC79A7", lw=0.9, ls="-.", alpha=0.7)
    ax_a2.axvline(0.9, color="#CC79A7", lw=0.9, ls="-.", alpha=0.7)
    ax_a2.set_xlabel("Creatinine interval midpoint (mg/dL)", fontsize=8.2)
    ax_a2.set_ylabel("Step $\\Delta$eGFR", fontsize=8.2)
    ax_a2.legend(loc="lower right", fontsize=6.5, ncol=2)
    ax_a2.grid(alpha=0.2, lw=0.6)

    # --- Panel B: TabICLv2 vs TabICLv2-FT (Delta R2 & Delta Mono Viol across 14 families) ---
    ax_b = fig.add_subplot(gs[0, 1])
    ft_order = [f for f in FAMILY_ORDER if f in ft_fams]
    y_f = np.arange(len(ft_order))
    dr2 = [ft_fams[f]["delta_r2"] for f in ft_order]
    dmv = [ft_fams[f]["delta_mono_viol"] for f in ft_order]
    h = 0.36
    ax_b.barh(y_f - h / 2, dr2, height=h, color="#0072B2", alpha=0.88, label="$\\Delta R^2$ (FT $-$ Base)")
    ax_b.barh(y_f + h / 2, dmv, height=h, color="#009E73", alpha=0.85, label="$\\Delta$ ICE Mono. Viol. ($\\downarrow$ better)")
    ax_b.axvline(0, color="#222222", lw=0.9)
    ax_b.set_yticks(y_f)
    lbls_b = [FAMILY_SHORT[f] + (" (s0)" if ft_fams[f]["n_seeds"] == 1 else "") for f in ft_order]
    ax_b.set_yticklabels(lbls_b, fontsize=7.8)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.18, 0.08)
    ax_b.set_xlabel("Fine-Tuning Change (TabICLv2-FT $-$ TabICLv2)", fontsize=8.8)
    ax_b.set_title("B. Plain Task Fine-Tuning Across 14 Families", fontsize=10.0, pad=6)
    ax_b.legend(loc="lower left", fontsize=7.6)
    fam_mean_dr2 = float(np.mean(dr2))
    fam_mean_dmv = float(np.mean(dmv))
    ax_b.text(
        0.03, 0.56,
        f"14-fam mean (bars):\n$\\Delta R^2={fam_mean_dr2:+.3f}$, $\\Delta$Mono$={fam_mean_dmv:+.3f}$\n"
        f"14-task 3-seed:\n$\\Delta R^2={summary['finetuning_tabicl']['seeds_0_1_2_14_tasks']['mean_delta_r2']:+.3f}$, "
        f"$\\Delta$Mono$={summary['finetuning_tabicl']['seeds_0_1_2_14_tasks']['mean_delta_mono_viol']:+.3f}$",
        transform=ax_b.transAxes, va="center", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
    )
    ax_b.grid(axis="x", alpha=0.22, lw=0.6)

    # --- Panel C: Cross-Seed SD Distribution Across 32 Tasks ---
    ax_c = fig.add_subplot(gs[0, 2])
    r2_sds = [list(v["r2_seed_sd"] for v in stab[m]["by_task"].values()) for m in MAIN_MODELS]
    mv_sds = [list(v["mono_viol_seed_sd"] for v in stab[m]["by_task"].values()) for m in MAIN_MODELS]
    pos = np.arange(len(MAIN_MODELS))
    bp1 = ax_c.boxplot(r2_sds, positions=pos - 0.16, widths=0.28, patch_artist=True, showfliers=False)
    bp2 = ax_c.boxplot(mv_sds, positions=pos + 0.16, widths=0.28, patch_artist=True, showfliers=False)
    for box in bp1["boxes"]:
        box.set_facecolor("#0072B2")
        box.set_alpha(0.7)
    for box in bp2["boxes"]:
        box.set_facecolor("#D55E00")
        box.set_alpha(0.7)
    for med in bp1["medians"] + bp2["medians"]:
        med.set_color("#111111")
        med.set_linewidth(1.3)

    ax_c.set_xticks(pos)
    ax_c.set_xticklabels([MODEL_SHORT[m] for m in MAIN_MODELS], rotation=35, ha="right", fontsize=8.0)
    ax_c.set_ylim(-0.005, 0.248)
    ax_c.set_ylabel("Cross-Seed SD (3 splits, 35 tasks)", fontsize=8.8)
    ax_c.set_title("C. Cross-Seed Stability", fontsize=10.0, pad=6)
    h_c = [
        mpatches.Patch(color="#0072B2", alpha=0.7, label="$R^2$ SD"),
        mpatches.Patch(color="#D55E00", alpha=0.7, label="ICE Mono. Viol. SD"),
    ]
    ax_c.legend(handles=h_c, loc="upper right", fontsize=7.8)
    ax_c.grid(axis="y", alpha=0.22, lw=0.6)

    save_fig(fig, "fig6_tier1_exact_and_finetune")


# ---------------------------------------------------------------------------
# Unified Identifiable Conformance Score (ICS, 0-100) + Streamlined Main Tables & Figs
# ---------------------------------------------------------------------------
def compute_ics_metrics(summary: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Compute Tier-Balanced Identifiable Conformance Score (ICS, 0-100) with 3-seed SDs,
    sign-invariant multi-point smoothness (K>=3, zero double-counting of sign inversions),
    Equal-Tier sensitivity score (33.3% T1 / 33.3% T2 / 33.3% T3), and Tier 4a/4b split.
    """
    TRAP_FAMS = {"diabetes_t1d", "cv_bp_trap"}
    TITR_FAMS = {"anaesthesia_propofol", "anaesthesia_volatile", "anaesthesia_ventilation", "anaesthesia_vasopressor"}

    recs = []
    for seed in SEEDS:
        for jpath in sorted((RESULTS_DIR / f"seed{seed}").glob("*.json")):
            d = json.loads(jpath.read_text(encoding="utf-8"))
            tname = d["task"]
            tier, fam = map_task_to_tier_family(tname)
            tol = float(d["tolerance"])
            sd_y = float(d["outcome_sd"])
            causal_probes = [col for col, pq in d["probes"].items() if int(pq["sign"]) != 0]
            mp_probes = [col for col in causal_probes if len(d["probes"][col]["grid"]) >= 3]
            for m in MAIN_MODELS:
                md = d["models"][m]
                osc_rates = []
                exact_sds = []
                with np.load(ICE_DIR / f"seed{seed}" / f"{tname}__{m}.npz") as z:
                    for col in mp_probes:
                        ice = z[f"ice_{col}"]
                        diffs = np.diff(ice, axis=1)
                        has_pos = (diffs > tol).any(axis=1)
                        has_neg = (diffs < -tol).any(axis=1)
                        osc_rates.append(float((has_pos & has_neg).mean()))
                if tier == 1:
                    with np.load(CACHE_DIR / f"seed{seed}" / f"{tname}.npz") as c, \
                         np.load(ICE_DIR / f"seed{seed}" / f"{tname}__{m}.npz") as z:
                        for col in causal_probes:
                            ice = z[f"ice_{col}"]
                            truth = c[f"exact_truth_{col}"]
                            a0 = ice - ice[:, :1]
                            t0 = truth - truth[:, :1]
                            exact_sds.append(float(np.sqrt(np.mean((a0 - t0) ** 2)) / sd_y))
                recs.append(dict(
                    seed=seed, task=tname, tier=tier, family=fam, model=m,
                    r2=float(md["r2"]),
                    sign=float(md["causal_sign_agreement"]),
                    smooth_shape=(1.0 - float(np.mean(osc_rates))) if osc_rates else np.nan,
                    sel=float(md["selectivity_index"]) if md["selectivity_index"] is not None else np.nan,
                    t1_sd=float(np.mean(exact_sds)) if exact_sds else np.nan,
                ))
    df = pd.DataFrame(recs)

    out: dict[str, dict[str, float]] = {}
    for m in MAIN_MODELS:
        dm = df[df["model"] == m]
        seed_ics, seed_eqtier, seed_r2 = [], [], []
        for s in SEEDS:
            dms = dm[dm["seed"] == s]
            fam_df = dms.groupby(["tier", "family"], as_index=False).mean(numeric_only=True)
            t1, t2, t3 = [fam_df[fam_df["tier"] == k] for k in (1, 2, 3)]
            s_t1, s_t2, s_t3 = float(t1["sign"].mean()), float(t2["sign"].mean()), float(t3["sign"].mean())
            sm_t1, sm_t2, sm_t3 = float(t1["smooth_shape"].mean()), float(t2["smooth_shape"].mean()), float(t3["smooth_shape"].mean())
            sel_t1, sel_t2, sel_t3 = float(t1["sel"].dropna().mean()), float(t2["sel"].dropna().mean()), float(t3["sel"].dropna().mean())
            fid_t1 = max(0.0, 1.0 - float(t1["t1_sd"].mean()))
            sign_b = (s_t1 + s_t2 + s_t3) / 3.0
            sm_b = (sm_t1 + sm_t2 + sm_t3) / 3.0
            sel_b = (sel_t1 + sel_t2 + sel_t3) / 3.0
            seed_ics.append(25.0 * (sign_b + sm_b + sel_b + fid_t1))
            sc1 = (s_t1 + sm_t1 + sel_t1 + fid_t1) / 4.0
            sc2 = (s_t2 + sm_t2 + sel_t2) / 3.0
            sc3 = (s_t3 + sm_t3 + sel_t3) / 3.0
            seed_eqtier.append(100.0 * (sc1 + sc2 + sc3) / 3.0)
            seed_r2.append(float(fam_df["r2"].mean()))

        fam_all = dm.groupby(["tier", "family"], as_index=False).mean(numeric_only=True)
        t1, t2, t3, t4 = [fam_all[fam_all["tier"] == k] for k in (1, 2, 3, 4)]
        sign_bal = float(np.mean([t1["sign"].mean(), t2["sign"].mean(), t3["sign"].mean()]))
        sm_bal = float(np.mean([t1["smooth_shape"].mean(), t2["smooth_shape"].mean(), t3["smooth_shape"].mean()]))
        sel_bal = float(np.mean([t1["sel"].dropna().mean(), t2["sel"].dropna().mean(), t3["sel"].dropna().mean()]))
        fid_t1 = float(max(0.0, 1.0 - t1["t1_sd"].mean()))
        t4a_sign = float(fam_all[fam_all["family"].isin(TITR_FAMS)]["sign"].mean())
        t4a_smooth = float(fam_all[fam_all["family"].isin(TITR_FAMS)]["smooth_shape"].mean())
        t4b_trap_sign = float(fam_all[fam_all["family"].isin(TRAP_FAMS)]["sign"].mean())

        out[m] = {
            "ics": float(np.mean(seed_ics)),
            "ics_sd": float(np.std(seed_ics, ddof=1)),
            "ics_eqtier": float(np.mean(seed_eqtier)),
            "ics_eqtier_sd": float(np.std(seed_eqtier, ddof=1)),
            "r2_all": float(np.mean(seed_r2)),
            "r2_sd": float(np.std(seed_r2, ddof=1)),
            "sign_13": sign_bal,
            "smooth_13": sm_bal,
            "sel_13": sel_bal,
            "t1_fid": fid_t1,
            "t1_rmse_sd": float(t1["t1_sd"].mean()),
            "t4_sign": float(t4["sign"].mean()),
            "t4a_sign": t4a_sign,
            "t4a_smooth": t4a_smooth,
            "t4b_trap_sign": t4b_trap_sign,
            "t4_bp_sign": float(fam_all[fam_all["family"] == "cv_bp_trap"]["sign"].mean()),
            "t4_t1d_sign": float(fam_all[fam_all["family"] == "diabetes_t1d"]["sign"].mean()),
        }
    return out


def write_main_leaderboard_table(summary: dict[str, Any]) -> dict[str, dict[str, float]]:
    ics_map = compute_ics_metrics(summary)
    (TABLES_DIR / "ics_leaderboard.json").write_text(json.dumps(clean_json(ics_map), indent=2), encoding="utf-8")

    PARADIGM = {
        "linear": "Linear",
        "ridge": "Linear",
        "rf": "Trees",
        "ebm": "GAM",
        "xgboost": "GBDT (default)",
        "xgb_tuned": "GBDT (tuned)",
        "xgb_mono": "Constrained GBDT",
        "lightgbm": "GBDT (default)",
        "catboost": "GBDT (default)",
        "catboost_tuned": "GBDT (tuned)",
        "tabm": "Deep Tabular",
        "dowhy_gcm": "DAG SCM",
        "econml_dml": "Linear DML",
        "econml_spline": "Spline-Forest DML",
        "tabpfn3_local": "Tabular FM",
        "tabpfn4_api": "Tabular FM (API)",
        "tabicl": "Tabular FM",
        "tabdpt": "Tabular FM",
        "ccpfn": "Causal FM",
    }
    ORACLE = ["xgb_mono", "dowhy_gcm"]
    UNC = sorted([m for m in MAIN_MODELS if m not in ORACLE], key=lambda m: ics_map[m]["ics"], reverse=True)
    PER_PROBE = {"econml_dml", "econml_spline", "ccpfn"}

    best = {
        "ics": max(ics_map[m]["ics"] for m in UNC),
        "r2_all": max(ics_map[m]["r2_all"] for m in UNC),
        "sign_13": max(ics_map[m]["sign_13"] for m in UNC),
        "smooth_13": max(ics_map[m]["smooth_13"] for m in UNC if m not in ("linear", "ridge", "econml_dml")),
        "sel_13": max(ics_map[m]["sel_13"] for m in UNC),
        "t1_fid": max(ics_map[m]["t1_fid"] for m in UNC),
        "t4a_smooth": max(ics_map[m]["t4a_smooth"] for m in UNC if m not in ("linear", "ridge", "econml_dml")),
        "t4b_trap_sign": max(ics_map[m]["t4b_trap_sign"] for m in UNC),
    }

    def _fmt(val: float, bval: float, fmt: str = ".3f", allow: bool = True, tol: float = 5e-4) -> str:
        s = f"{val:{fmt}}"
        return f"\\textbf{{{s}}}" if (allow and abs(val - bval) < tol) else s

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Headline leaderboard across 17 biomedical task families (35 tasks, 3 subject-grouped splits; mean $\pm$ cross-seed SD). Models are ranked by the \textbf{Identifiable Conformance Score (ICS, 0--100)}: $25 \cdot (\mathrm{Sign} + \mathrm{Smooth} + \mathrm{Select.} + \mathrm{T1\ Fid.})$, where Sign, sign-invariant Smoothness ($K \ge 3$), and Selectivity weight Tiers~1, 2, and~3 equally ($\frac{1}{3}$ each). Tier~4 is split into \textbf{T4a} closed-loop titration smoothness (VitalDB) and \textbf{T4b} unmeasured-indication sign traps (T1D CGM + BP meds).}",
        r"\label{tab:main_leaderboard}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.7pt}",
        r"\begin{tabular}{@{}llcc|cccc|cc@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c|}{\textbf{Headline (mean $\pm$ SD)}} & \multicolumn{4}{c|}{\textbf{ICS Pillars (Tier-Balanced T1--3)}} & \multicolumn{2}{c}{\textbf{Tier 4 Care}} \\",
        r"Model & Paradigm & \textbf{ICS} ($\uparrow$) & $R^2$ ($\uparrow$) & Sign & Smooth & Select. & T1 Fid. & T4a Smo. & T4b Trap \\",
        r"\midrule",
    ]
    for m in UNC:
        d = ics_map[m]
        lbl = MODEL_LABELS[m] + ("$^\\ddagger$" if m in PER_PROBE else "")
        is_nl = m not in ("linear", "ridge", "econml_dml")
        ics_cell = f"{_fmt(d['ics'], best['ics'], '.1f', tol=0.15)}$\\pm${d['ics_sd']:.1f}"
        r2_cell = f"{_fmt(d['r2_all'], best['r2_all'])}$\\pm${d['r2_sd']:.3f}"
        lines.append(
            f"{lbl} & {PARADIGM[m]} & {ics_cell} & {r2_cell} & "
            f"{_fmt(d['sign_13'], best['sign_13'])} & {_fmt(d['smooth_13'], best['smooth_13'], allow=is_nl)} & "
            f"{_fmt(d['sel_13'], best['sel_13'])} & {_fmt(d['t1_fid'], best['t1_fid'])} & "
            f"{_fmt(d['t4a_smooth'], best['t4a_smooth'], allow=is_nl)} & {_fmt(d['t4b_trap_sign'], best['t4b_trap_sign'])} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{10}{@{}l}{\textit{Oracle-structural reference bounds (ground-truth signs or causal DAG supplied at fit time)}} \\")
    for m in ORACLE:
        d = ics_map[m]
        lbl = MODEL_LABELS[m] + (" (signs)" if m == "xgb_mono" else " (DAG)")
        lines.append(
            f"{lbl} & {PARADIGM[m]} & {d['ics']:.1f}$\\pm${d['ics_sd']:.1f} & {d['r2_all']:.3f}$\\pm${d['r2_sd']:.3f} & "
            f"{d['sign_13']:.3f} & {d['smooth_13']:.3f} & {d['sel_13']:.3f} & {d['t1_fid']:.3f} & "
            f"{d['t4a_smooth']:.3f} & {d['t4b_trap_sign']:.3f} \\\\"
        )
    lines.extend([
        r"\botrule",
        r"\end{tabular}",
        r"\footnotetext{$^\ddagger$Fitted per designated probe column $T$. Smoothness measures fraction of rows without internal zig-zag reversals ($K \ge 3$; linear/partially linear models are $1.000$ by construction, so bold marks best nonlinear learner). Under an alternative Equal-Tier ICS ($\frac{1}{3}\mathrm{T1} + \frac{1}{3}\mathrm{T2} + \frac{1}{3}\mathrm{T3}$), the exact same six models (\texttt{TabPFN-4} $94.0$, \texttt{TabM} $93.5$, \texttt{CCPFN} $93.4$, \texttt{TabDPT} $93.3$, \texttt{TabPFN-v3} $92.7$, \texttt{TabICLv2} $92.6$) occupy ranks 1--6 ahead of tuned GBDTs ($90.6$--$90.8$) and all other baselines.}",
        r"\end{table}",
    ])
    (TABLES_DIR / "table_main_leaderboard.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ics_map


def plot_fig_main2_pareto(summary: dict[str, Any], ics_map: dict[str, dict[str, float]]) -> None:
    fig = plt.figure(figsize=(14.6, 6.4))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.28)

    # --- Panel A: Accuracy (R2) vs Identifiable Conformance Score (ICS 0-100) ---
    ax1 = fig.add_subplot(gs[0, 0])
    ORACLE = {"xgb_mono", "dowhy_gcm"}
    TUNED_GBDT = {"xgb_tuned", "catboost_tuned"}
    ax1.axhspan(91.0, 96.2, color="#0072B2", alpha=0.06, zorder=0)
    ax1.text(0.402, 95.5, "Foundation Model & Deep Tabular Zone (ICS > 91)", fontsize=7.8, color="#005B8E", fontweight="bold")

    offsets = {
        "tabpfn4_api": (-6, 8),
        "ccpfn": (7, 2),
        "tabdpt": (-8, 8),
        "tabicl": (7, -7),
        "tabpfn3_local": (-8, -9),
        "tabm": (-8, 7),
        "catboost_tuned": (7, -4),
        "xgb_tuned": (7, -6),
        "xgb_mono": (7, 4),
        "dowhy_gcm": (-9, 6),
        "lightgbm": (-9, 6),
        "ebm": (7, -3),
        "catboost": (7, -5),
        "rf": (-9, -9),
        "econml_dml": (7, 3),
        "econml_spline": (7, -5),
        "xgboost": (7, 3),
        "ridge": (7, -5),
        "linear": (-8, 6),
    }

    # Draw arrows from default -> tuned GBDTs!
    for raw_m, tun_m in [("xgboost", "xgb_tuned"), ("catboost", "catboost_tuned")]:
        ax1.annotate(
            "", xy=(ics_map[tun_m]["r2_all"], ics_map[tun_m]["ics"]),
            xytext=(ics_map[raw_m]["r2_all"], ics_map[raw_m]["ics"]),
            arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.1, ls=":"), zorder=2,
        )

    for m in MAIN_MODELS:
        d = ics_map[m]
        is_fm = m in FM_MODELS
        is_or = m in ORACLE
        is_tu = m in TUNED_GBDT
        ms = 135 if is_fm else (105 if (is_or or is_tu) else 78)
        ec = "#111111" if (is_fm or is_or or is_tu) else "white"
        lw = 1.2 if is_fm else 0.9
        ax1.scatter(d["r2_all"], d["ics"], s=ms, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
                    edgecolor=ec, lw=lw, zorder=5 if is_fm else 4)
        dx, dy = offsets.get(m, (6, 4))
        ha = "right" if dx < 0 else "left"
        lbl = MODEL_SHORT[m] + ("*" if is_or else "")
        ax1.annotate(
            lbl, (d["r2_all"], d["ics"]), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.7, fontweight="bold" if (is_fm or is_tu) else "normal",
            color="#0F172A" if is_fm else "#333333", ha=ha, va="center", zorder=6,
        )

    ax1.set_xlim(0.39, 0.59)
    ax1.set_ylim(75.5, 96.5)
    ax1.set_xlabel("Held-out Predictive Accuracy (17-Family Mean $R^2$, $\\uparrow$)", fontsize=9.2)
    ax1.set_ylabel("Identifiable Conformance Score (ICS, 0–100, $\\uparrow$)", fontsize=9.2)
    ax1.set_title("A. Accuracy vs. Identifiable Conformance (with Tuned GBDTs)", fontsize=10.2, pad=8)
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.text(0.02, 0.03, "*Oracle bounds; dotted arrows show Default $\\rightarrow$ Tuned GBDT gain",
             transform=ax1.transAxes, fontsize=7.2, color="#555555")

    # --- Panel B: Ranked ICS Bars (with ±SD error bars) + Separate Tier 4b Trap Sign ---
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], width_ratios=[1.68, 1.0], wspace=0.08)
    ax2 = fig.add_subplot(gs_b[0, 0])
    ax3 = fig.add_subplot(gs_b[0, 1], sharey=ax2)

    order = sorted([m for m in MAIN_MODELS if m not in ORACLE], key=lambda m: ics_map[m]["ics"], reverse=True) + ["xgb_mono", "dowhy_gcm"]
    y = np.arange(len(order))
    ics_vals = [ics_map[m]["ics"] for m in order]
    ics_sds = [ics_map[m]["ics_sd"] for m in order]
    t4b_vals = [ics_map[m]["t4b_trap_sign"] for m in order]

    bar_cols = [MODEL_COLORS[m] if m in FM_MODELS else ("#94A3B8" if m in ORACLE else ("#FB923C" if m in TUNED_GBDT else "#CBD5E1")) for m in order]
    ax2.barh(y, ics_vals, xerr=ics_sds, height=0.68, color=bar_cols, edgecolor="#334155", lw=0.55,
             error_kw=dict(ecolor="#1E293B", elinewidth=0.9, capsize=1.8))
    ax2.axhline(len(order) - 2.5, color="#475569", lw=0.9, ls="--")
    for i, (m, v, sdv) in enumerate(zip(order, ics_vals, ics_sds)):
        ax2.text(v + sdv + 0.4, i, f"{v:.1f}", va="center", ha="left", fontsize=7.2,
                 fontweight="bold" if m in FM_MODELS else "normal", color="#0F172A")
    ax2.set_xlim(72, 100.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels([MODEL_LABELS[m] + ("*" if m in ORACLE else "") for m in order], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("ICS (0–100, mean $\\pm$ SD)", fontsize=8.6)
    ax2.set_title("B. Unified ICS Score", fontsize=10.0, pad=8)
    ax2.grid(axis="x", alpha=0.22, lw=0.6)

    # Right strip: Tier 4b True Sign-Inversion Traps (T1D + BP Meds: 0.11-0.30 collapse!)
    ax3.axvspan(0.0, 0.35, color="#DC2626", alpha=0.07, zorder=0)
    t4_cols = ["#059669" if v > 0.45 else "#DC2626" for v in t4b_vals]
    ax3.barh(y, t4b_vals, height=0.62, color=t4_cols, alpha=0.82, edgecolor="#334155", lw=0.5)
    ax3.axhline(len(order) - 2.5, color="#475569", lw=0.9, ls="--")
    for i, v in enumerate(t4b_vals):
        ax3.text(v + 0.02, i, f"{v:.2f}", va="center", ha="left", fontsize=7.2, color="#1E293B")
    ax3.set_xlim(0.0, 0.72)
    ax3.set_xlabel("T4b Trap Sign (T1D+BP)", fontsize=8.4)
    ax3.set_title("C. Trap Inversion", fontsize=10.0, pad=8)
    ax3.grid(axis="x", alpha=0.22, lw=0.6)
    plt.setp(ax3.get_yticklabels(), visible=False)

    save_fig(fig, "fig_main2_pareto_and_ics")


def plot_fig_main3_failures(summary: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(15.2, 5.4))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.08, 1.0], wspace=0.30)

    # --- Panel A: PDP Masking Gap (including Tuned GBDTs) ---
    ax1 = fig.add_subplot(gs[0, 0])
    mask = summary["pdp_masking"]["by_model"]
    show_m = ["xgb_mono", "ccpfn", "econml_dml", "tabm", "tabpfn4_api", "tabdpt", "tabicl", "tabpfn3_local",
              "catboost_tuned", "xgb_tuned", "ebm", "catboost", "xgboost"]
    y = np.arange(len(show_m))
    pdp_v = [mask[m]["fam_macro_pdp_mono_viol"] for m in show_m]
    ice_v = [mask[m]["fam_macro_ice_mono_viol"] for m in show_m]
    pct_v = [100.0 * mask[m]["frac_cells_pdp_zero_but_ice_gt0"] for m in show_m]

    for i in range(len(show_m)):
        ax1.plot([pdp_v[i], ice_v[i]], [y[i], y[i]], color="#64748B", lw=1.9, zorder=2)
        gap = ice_v[i] - pdp_v[i]
        if gap > 0.025:
            ax1.text(ice_v[i] + 0.015, y[i], f"+{gap:.2f} ({pct_v[i]:.0f}%)",
                     ha="left", va="center", fontsize=6.8, color="#1E293B")
    ax1.scatter(pdp_v, y, s=75, color="#56B4E9", edgecolor="#111111", lw=0.8, label="Mean PDP", zorder=4)
    ax1.scatter(ice_v, y, s=48, color="#D55E00", edgecolor="#111111", lw=0.8, label="Per-Row ICE", zorder=5)
    ax1.set_yticks(y)
    ax1.set_yticklabels([MODEL_SHORT[m] for m in show_m], fontsize=7.9)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.03, 0.78)
    ax1.set_xlabel("Monotonicity Violation Rate ($\\downarrow$)", fontsize=8.8)
    ax1.set_title("A. Mean PDPs Mask Individual ICE Reversals", fontsize=9.8, pad=8)
    ax1.legend(loc="upper right", fontsize=7.4)
    ax1.grid(axis="x", alpha=0.22, lw=0.6)

    # --- Panel B: Tier 1 Derived-Column Proxy Trap + Closed-Loop Joint BMI Fix ---
    ax2 = fig.add_subplot(gs[0, 1])
    t1sd = compute_tier1_exact_sd()
    bsa_ab_path = TABLES_DIR / "dubois_bsa_ablation.json"
    bsa_ab = json.loads(bsa_ab_path.read_text()) if bsa_ab_path.exists() else {}
    models_b = ["ridge", "ebm", "xgboost", "xgb_tuned", "catboost", "catboost_tuned", "tabm", "dowhy_gcm",
                "tabpfn3_local", "tabpfn4_api", "tabicl", "tabdpt", "ccpfn"]
    yb = np.arange(len(models_b))
    t1_meta = [
        ("creatinine_egfr", "CKD-EPI", "#0072B2", "o"),
        ("fib4_liver", "FIB-4", "#009E73", "s"),
        ("albi_liver", "ALBI", "#8B5CF6", "^"),
        ("dubois_bsa", "BSA (marginal BMI clamped)", "#D55E00", "D"),
    ]
    for tname, tlbl, tcol, tmk in t1_meta:
        vals = [t1sd[m]["per_task"][tname] for m in models_b]
        ax2.scatter(vals, yb, s=40 if tname == "dubois_bsa" else 24, color=tcol, marker=tmk,
                    edgecolor="#111111" if tname == "dubois_bsa" else "white", lw=0.6,
                    label=tlbl, zorder=5 if tname == "dubois_bsa" else 4)
    # Overlay Joint Recomputed BMI fix (open green stars) for local FMs & EBM!
    joint_x, joint_y = [], []
    for i, m in enumerate(models_b):
        rv = [t1sd[m]["per_task"][t] for t, _, _, _ in t1_meta]
        ax2.plot([min(rv), max(rv)], [i, i], color="#CBD5E1", lw=1.0, zorder=2)
        if m in bsa_ab and m in ("ebm", "tabm", "tabpfn3_local", "tabicl", "tabdpt", "ccpfn"):
            jx = bsa_ab[m]["joint_recomputed_rmse_sd"]
            joint_x.append(jx)
            joint_y.append(i)
    if joint_x:
        ax2.scatter(joint_x, joint_y, s=52, facecolor="#10B981", edgecolor="#064E3B", marker="*", lw=0.7,
                    label="BSA (joint BMI=$W/H^2$ fix)", zorder=6)
    ax2.axhline(7.5, color="#64748B", lw=0.8, ls="--")
    ax2.set_xscale("log")
    ax2.set_xlim(0.0008, 1.8)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([MODEL_SHORT[m] for m in models_b], fontsize=7.9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Exact ICE RMSE vs. Formula (Outcome SDs, log)", fontsize=8.6)
    ax2.set_title("B. Derived Proxy Trap & Joint-ICE Fix", fontsize=9.8, pad=8)
    ax2.legend(loc="upper left", fontsize=6.0, framealpha=0.92, handletextpad=0.2)
    ax2.grid(axis="x", alpha=0.22, lw=0.6)

    # --- Panel C: Tier 4 Confounding Inverts Accuracy (T1D Closed-Loop Glucose) ---
    ax3 = fig.add_subplot(gs[0, 2])
    t1d = summary["per_task"]["diabetes_glucose_h60"]["models"]
    ORACLE = {"xgb_mono", "dowhy_gcm"}
    r2_arr = np.array([t1d[m]["r2_mean"] for m in MAIN_MODELS])
    sg_arr = np.array([t1d[m]["causal_sign_agreement_mean"] for m in MAIN_MODELS])
    tau_t1d, p_t1d = stats.kendalltau(r2_arr, sg_arr)
    for m in MAIN_MODELS:
        x_v = t1d[m]["r2_mean"]
        y_v = t1d[m]["causal_sign_agreement_mean"]
        is_fm = m in FM_MODELS
        ax3.scatter(x_v, y_v, s=110 if is_fm else 75, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
                    edgecolor="#111111" if (is_fm or m in ORACLE) else "white", lw=1.0, zorder=5 if is_fm else 4)
    ann = [
        ("xgb_mono", (2, -13), "left", "XGB-Mono* (0.75)"),
        ("xgboost", (8, 0), "left", "XGB (0.43)"),
        ("catboost_tuned", (-8, 8), "right", "Tuned GBDTs"),
        ("tabpfn4_api", (-8, -12), "right", "FMs (0.22-0.26)"),
    ]
    for m, (dx, dy), ha, txt in ann:
        ax3.annotate(txt, (t1d[m]["r2_mean"], t1d[m]["causal_sign_agreement_mean"]),
                     xytext=(dx, dy), textcoords="offset points", fontsize=7.4,
                     fontweight="bold" if m in ("xgb_mono", "tabpfn4_api") else "normal",
                     ha=ha, va="center", color="#0F172A")
    ax3.axhline(0.5, color="#94A3B8", lw=0.9, ls=":")
    ax3.text(0.96, 0.94, f"Higher $R^2$ $\\Rightarrow$ Worse Sign\nKendall $\\tau_b = {tau_t1d:+.2f}$ ($p = {p_t1d:.1e}$)\nBP Meds Trap: all unc. $\\leq 0.21$",
             transform=ax3.transAxes, ha="right", va="top", fontsize=7.3,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E1", alpha=0.94))
    ax3.set_xlim(-0.02, 0.26)
    ax3.set_ylim(0.15, 0.85)
    ax3.set_xlabel("Held-out $R^2$ (T1D Closed-Loop CGM)", fontsize=8.8)
    ax3.set_ylabel("Causal Sign Agreement ($\\uparrow$)", fontsize=8.8)
    ax3.set_title("C. Confounding Inverts Accuracy (Tier 4b)", fontsize=9.8, pad=8)
    ax3.grid(True, alpha=0.22, lw=0.6)

    save_fig(fig, "fig_main3_three_failures")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    setup_mpl()
    print("Loading benchmark records...", flush=True)
    inv, df_task, df_probe, df_t1 = load_all_records()
    summary = build_summary_json(inv, df_task, df_probe, df_t1)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = TABLES_DIR / "summary_stats.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}", flush=True)

    write_latex_tables(summary, inv)
    ics_map = write_main_leaderboard_table(summary)
    print(f"Wrote LaTeX tables in {TABLES_DIR}", flush=True)

    print("Generating publication figures...", flush=True)
    plot_fig1(summary)
    plot_fig_main2_pareto(summary, ics_map)
    plot_fig_main3_failures(summary)
    plot_fig2(summary)
    plot_fig3(summary)
    plot_fig4(summary)
    plot_fig5(summary)
    plot_fig6(summary)
    print(f"Done! Figures written to {FIGS_DIR}", flush=True)


if __name__ == "__main__":
    main()
