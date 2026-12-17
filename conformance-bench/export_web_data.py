#!/usr/bin/env python3
"""Export compact JSON payloads for the interactive GitHub Pages explorer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONFORMANCE_DIR = ROOT / "conformance-bench"
RESULTS_DIR = CONFORMANCE_DIR / "results" / "paper_v1"
TABLES_DIR = manuscript_tables = ROOT / "manuscript_bench" / "tables"
DOCS_DATA = ROOT / "docs" / "data"

MODELS_11 = [
    ("tabdpt", "TabDPT", "Foundation Models", "Tabular FM", "#7C3AED", "circle"),
    ("ccpfn", "CCPFN", "Foundation Models", "Causal FM", "#991B1B", "circle"),
    ("tabpfn3_local", "TabPFN-v3", "Foundation Models", "Tabular FM", "#0284C7", "circle"),
    ("tabpfn4_api", "TabPFN-4", "Foundation Models", "Tabular FM (API)", "#1D4ED8", "circle"),
    ("tabicl", "TabICLv2", "Foundation Models", "Tabular FM", "#059669", "circle"),
    ("kumo_tabular_api", "Kumo Tabular", "Foundation Models", "Tabular FM (API)", "#65A30D", "circle"),
    ("xgb_tuned", "XGBoost", "Group-CV Controls", "GBDT (Group-CV)", "#D97706", "square"),
    ("tabm", "TabM", "Group-CV Controls", "Deep Tabular", "#B45309", "square"),
    ("econml_dml", "LinearDML", "Group-CV Controls", "Linear DML", "#DB2777", "square"),
    ("xgb_mono", "XGB-Mono*", "Structural Bounds", "Constrained GBDT", "#E11D48", "triangle"),
    ("dowhy_gcm", "DoWhy GCM*", "Structural Bounds", "Causal DAG", "#0891B2", "triangle"),
]

CLEAN_11_FAMILIES = {
    "clinical_formula",
    "hepatology_fib4",
    "hepatology_albi",
    "cardiac_safety",
    "cardiac_safety_itt",
    "exercise_physiology",
    "cis_eqtl",
    "nutrition",
    "omics_cn_mrna",
    "omics_mrna_protein",
    "pharmacogenomics",
}

SHOWCASE_SPECS = [
    {
        "id": "cycling_power_vo2",
        "task": "cycling_power_vo2",
        "probe": "power",
        "bucket": "Identifiable",
        "title": "Cycling Power -> VO2",
        "xLabel": "Cycling Power (W)",
        "yLabel": "Delta VO2 (L/min)",
        "biology": "Aerobic physiology requires oxygen uptake (VO2) to rise smoothly and monotonically with mechanical power. Foundation models form non-physical dips at low workloads (34-69 W) despite matching XGBoost in R2 (0.75).",
        "corridor": {"type": "linear_band", "lo_slope": 0.0055, "hi_slope": 0.0095, "label": "Expected monotonic aerobic ramp"},
        "yRange": [-0.25, 2.65],
    },
    {
        "id": "erbb2_driver",
        "task": "copynumber_mrna_ERBB2",
        "probe": "cn_ERBB2",
        "bucket": "Identifiable",
        "title": "17q12 ERBB2 CN -> ERBB2 mRNA (True Driver)",
        "xLabel": "ERBB2 Copy Number (relative)",
        "yLabel": "Delta ERBB2 mRNA (log2 TPM+1)",
        "biology": "Somatic DNA copy-number amplification of ERBB2 directly drives ERBB2 mRNA transcription. Tuned XGBoost and XGB-Mono recover strong positive slopes, whereas TabPFN-4 damps the direct slope by spreading attention across the amplicon.",
        "corridor": {"type": "halfplane", "min": 0.15, "max": 3.85, "label": "Expected positive driver effect"},
        "yRange": [-0.35, 3.85],
    },
    {
        "id": "grb7_bystander",
        "task": "copynumber_mrna_ERBB2",
        "probe": "cn_GRB7",
        "bucket": "Identifiable",
        "title": "17q12 GRB7 CN -> ERBB2 mRNA (Linked Null)",
        "xLabel": "GRB7 Copy Number (relative)",
        "yLabel": "Delta ERBB2 mRNA (log2 TPM+1)",
        "biology": "Neighboring gene GRB7 sits next to ERBB2 on chromosome 17q12 and co-amplifies at r ~ 1.0 without causing ERBB2 transcription. Without a causal graph prior (DoWhy GCM = 0), models leak spurious positive credit onto GRB7.",
        "corridor": {"type": "band", "min": -0.18, "max": 0.18, "label": "Expected zero slope (null bystander)"},
        "yRange": [-0.35, 3.85],
    },
    {
        "id": "diabetes_glucose_h60",
        "task": "diabetes_glucose_h60",
        "probe": "iob",
        "bucket": "Confounded Trap",
        "title": "T1D Meal-Compensated: Insulin -> Glucose",
        "xLabel": "Insulin on Board (U)",
        "yLabel": "Delta Glucose 60m (mg/dL)",
        "biology": "Exogenous insulin lowers blood glucose. Yet because patients take mealtime boluses to compensate for eaten carbohydrates (often unlogged or imperfectly recorded), every unconstrained model inverts physiology (+5.2 to +5.9 mg/dL). Only sign-constrained XGB-Mono recovers a downward trend (-3.8 mg/dL).",
        "corridor": {"type": "halfplane", "min": -14.0, "max": 0.0, "label": "Biological truth: insulin lowers glucose"},
        "yRange": [-14.0, 24.0],
    },
    {
        "id": "ventilation_etco2_h5",
        "task": "ventilation_etco2_h5",
        "probe": "mv",
        "bucket": "Confounded Trap",
        "title": "OR Ventilation -> EtCO2 (VitalDB)",
        "xLabel": "Minute Ventilation (L/min)",
        "yLabel": "Delta EtCO2 (mmHg)",
        "biology": "Higher minute ventilation washes out alveolar CO2 (Delta < 0). Because anesthesiologists increase ventilation when EtCO2 climbs, closed-loop feedback compresses tree slopes nearly flat (-0.06 mmHg) and triggers FM oscillations.",
        "corridor": {"type": "halfplane", "min": -3.2, "max": 0.0, "label": "Expected CO2 washout (Delta < 0)"},
        "yRange": [-3.2, 1.2],
    },
    {
        "id": "bp_meds_sbp",
        "task": "bp_meds_sbp",
        "probe": "on_bp_meds",
        "bucket": "Confounded Trap",
        "title": "NHANES Antihypertensive Therapy -> SBP",
        "xLabel": "Antihypertensive Therapy (0=Off, 1=On)",
        "yLabel": "Delta Systolic BP (mmHg)",
        "biology": "Randomized trials show BP drugs lower systolic BP by 8-12 mmHg. Because unmeasured baseline hypertension triggers prescriptions, every unconstrained model inverts to +5.7 to +7.1 mmHg while XGB-Mono flattens to 0.00 mmHg.",
        "corridor": {"type": "band", "min": -12.0, "max": -8.0, "label": "RCT truth (-8 to -12 mmHg)"},
        "yRange": [-13.5, 13.0],
    },
]


def _round(v: Any, nd: int = 3) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), nd)
    return v


def main() -> None:
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    lb = json.loads((TABLES_DIR / "ics_leaderboard.json").read_text(encoding="utf-8"))
    ss = json.loads((TABLES_DIR / "summary_stats.json").read_text(encoding="utf-8"))

    models_out = []
    for mid, label, group, mtype, color, shape in MODELS_11:
        d = lb[mid]
        models_out.append({
            "id": mid,
            "label": label,
            "group": group,
            "type": mtype,
            "color": color,
            "shape": shape,
            "pcs": _round(d["geo3_pcs"], 1),
            "pcs_sd": _round(d["geo3_pcs_sd"], 1),
            "r2": _round(d["r2_all"], 3),
            "r2_sd": _round(d["r2_sd"], 3),
            "sign": _round(d["geo3_sign"], 3),
            "sign_cf": _round(d["geo3_sign_conf"], 3),
            "smooth": _round(d["geo3_smooth"], 3),
            "sel": _round(d["geo3_sel"], 3),
            "eq_fid": _round(d["t1_fid"], 3),
        })

    # Seed-0 curves for 6 flagship showcase tasks
    rng = np.random.default_rng(17)
    cache0 = RESULTS_DIR / "_task_cache" / "seed0"
    ice0 = RESULTS_DIR / "ice" / "seed0"
    seed0_json = RESULTS_DIR / "seed0"

    curves_out = []
    sample_idx_by_task: dict[str, np.ndarray] = {}
    for spec in SHOWCASE_SPECS:
        tname = spec["task"]
        pname = spec["probe"]
        if tname == "bp_meds_sbp":
            grid = [0.0, 1.0]
        else:
            with np.load(cache0 / f"{tname}.npz") as c:
                grid = [_round(x, 3) for x in c[f"grid_{pname}"].tolist()]

        s_raw = json.loads((seed0_json / f"{tname}.json").read_text(encoding="utf-8"))
        if tname not in sample_idx_by_task:
            with np.load(ice0 / f"{tname}__tabpfn4_api.npz") as z0:
                n_rows = len(z0[f"ice_{pname}"])
            sample_idx_by_task[tname] = np.sort(rng.choice(n_rows, min(15, n_rows), replace=False))
        sub = sample_idx_by_task[tname]

        m_curves: dict[str, Any] = {}
        for mid, *_ in MODELS_11:
            with np.load(ice0 / f"{tname}__{mid}.npz") as z:
                raw_ice = z[f"ice_{pname}"]
            centered = raw_ice - raw_ice[:, :1]
            pdp = [_round(x, 3) for x in centered.mean(axis=0).tolist()]
            ice_sub = [[_round(x, 3) for x in row] for row in centered[sub].tolist()]
            m_info = s_raw["models"][mid]
            p_info = m_info["probes"][pname]
            m_curves[mid] = {
                "r2": _round(m_info["r2"], 3),
                "sign": _round(p_info.get("sign_agreement_all", p_info.get("sign_agreement")), 3),
                "mv": _round(p_info.get("mono_row_viol"), 3),
                "pdp": pdp,
                "ice": ice_sub,
            }

        curves_out.append({
            **{k: v for k, v in spec.items() if k != "task"},
            "task": tname,
            "grid": grid,
            "models": m_curves,
        })

    # All 36 tasks from summary_stats
    tasks_out = []
    for tname, tinfo in ss["per_task"].items():
        s_raw = json.loads((seed0_json / f"{tname}.json").read_text(encoding="utf-8"))
        causal_probes = [
            f"{pn} ({'+' if pv['sign'] > 0 else '-'})"
            for pn, pv in s_raw.get("probes", {}).items()
            if isinstance(pv, dict) and pv.get("kind", "causal") == "causal" and pv.get("sign", 0) != 0
        ]
        m_stats = {}
        for mid, *_ in MODELS_11:
            md = tinfo["models"][mid]
            m_stats[mid] = {
                "r2": _round(md.get("r2_mean"), 3),
                "sign": _round(md.get("causal_sign_agreement_mean"), 3),
                "smooth": _round(md.get("smooth_shape_mean"), 3),
                "mv": _round(md.get("causal_mono_row_viol_mean"), 3),
            }
        fam = tinfo["family"]
        bucket = "Identifiable" if tinfo["tier"] in (1, 2, 3) else "Confounded Trap"
        tasks_out.append({
            "id": tname,
            "family": fam,
            "domain": tinfo["domain"],
            "bucket": bucket,
            "in_pcs": True,
            "n_rows": int(tinfo["n_rows"]),
            "n_groups": int(tinfo["n_groups"]),
            "probes": causal_probes,
            "models": m_stats,
        })

    (DOCS_DATA / "leaderboard.json").write_text(json.dumps(models_out, indent=2), encoding="utf-8")
    (DOCS_DATA / "explorer_data.json").write_text(
        json.dumps({"models": models_out, "curves": curves_out, "tasks": tasks_out}, separators=(",", ":")),
        encoding="utf-8",
    )
    print(f"Wrote {DOCS_DATA / 'leaderboard.json'} ({len(models_out)} models)")
    print(f"Wrote {DOCS_DATA / 'explorer_data.json'} ({(DOCS_DATA / 'explorer_data.json').stat().st_size / 1024:.1f} KB, {len(curves_out)} curves, {len(tasks_out)} tasks)")


if __name__ == "__main__":
    main()
