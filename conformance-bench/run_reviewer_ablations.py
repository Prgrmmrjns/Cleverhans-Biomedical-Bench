"""Reviewer ablations for Clever Hans Biomedical Bench:
1. Closed-loop Du Bois BSA derived-column proof (Marginal ICE vs. On-Manifold Joint BMI Update vs. Drop-BMI Retrain).
2. Multi-probe R^2 invariance check for per-probe treatment models (CCPFN, EconML DML, EconML Spline-DML).

Writes deterministic JSON outputs to:
  manuscript_bench/tables/dubois_bsa_ablation.json
  manuscript_bench/tables/multiprobe_r2_check.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")
os.environ.setdefault("TABPFN_NO_BROWSER", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from conformance import metrics as M
from conformance import models as Z
from run_paper_benchmark import _column_medians


CACHE_ROOT = BENCH_DIR / "results" / "paper_v1" / "_task_cache"
TABLES_DIR = REPO_ROOT / "manuscript_bench" / "tables"


def run_dubois_bsa_ablation(models_to_run: list[str], seeds: list[int] = [0, 1, 2]) -> dict:
    out: dict[str, dict] = {}
    for mname in models_to_run:
        marginal_rmses, joint_rmses, drop_rmses = [], [], []
        marginal_mvs, joint_mvs, drop_mvs = [], [], []
        r2_with_bmi, r2_drop_bmi = [], []

        for seed in seeds:
            manifest = json.loads((CACHE_ROOT / f"seed{seed}" / "manifest.json").read_text())
            tmeta = manifest["tasks"]["dubois_bsa"]
            feats = list(tmeta["features"])
            w_idx = feats.index("weight_kg")
            h_idx = feats.index("height_cm")
            bmi_idx = feats.index("bmi")
            sd_y = float(tmeta["outcome_sd"])
            tol = float(0.02 * sd_y)

            with np.load(CACHE_ROOT / f"seed{seed}" / "dubois_bsa.npz") as c:
                Xtr = np.asarray(c["Xtr"], float)
                ytr = np.asarray(c["ytr"], float)
                Xte = np.asarray(c["Xte"], float)
                yte = np.asarray(c["yte"], float)
                probe_data = {}
                for col in ("weight_kg", "height_cm"):
                    probe_data[col] = (
                        np.asarray(c[f"rows_{col}"], float),
                        np.asarray(c[f"grid_{col}"], float),
                        np.asarray(c[f"exact_truth_{col}"], float),
                    )

            med = _column_medians(Xtr)
            fill = (lambda X: X) if mname in Z.NATIVE_MISSING else (lambda X: np.where(np.isfinite(X), X, med))
            Xtr_f, Xte_f = fill(Xtr), fill(Xte)

            # 1 & 2: Standard model fitted WITH bmi -> Marginal ICE vs Joint On-Manifold ICE
            m_rmse_probes, j_rmse_probes = [], []
            m_mv_probes, j_mv_probes = [], []
            mdl = Z.build(mname, 42 + seed, task_meta=tmeta)
            if mname not in Z.TREATMENT_MODELS:
                mdl.fit(Xtr_f, ytr)
                pred_te = mdl.predict(Xte_f)
                r2_with_bmi.append(float(1.0 - np.sum((yte - pred_te) ** 2) / np.sum((yte - yte.mean()) ** 2)))

            for p_i, col in enumerate(("weight_kg", "height_cm")):
                c_idx = feats.index(col)
                if mname in Z.TREATMENT_MODELS:
                    mdl.inner.set_treatment_col(c_idx)
                    mdl.fit(Xtr_f, ytr)
                    if p_i == 0:
                        pred_te = mdl.predict(Xte_f)
                        r2_with_bmi.append(float(1.0 - np.sum((yte - pred_te) ** 2) / np.sum((yte - yte.mean()) ** 2)))

                rows_p, grid_p, truth_p = probe_data[col]
                n_r, n_g = len(rows_p), len(grid_p)

                # Mode 1: Naive Marginal ICE (clamps bmi at baseline)
                sw_marg = np.repeat(rows_p, n_g, axis=0)
                sw_marg[:, c_idx] = np.tile(grid_p, n_r)
                ice_marg = mdl.predict(fill(sw_marg)).reshape(n_r, n_g)
                ice_marg0 = ice_marg - ice_marg[:, :1]
                m_rmse_probes.append(M.exact_curve_metrics(ice_marg0, truth_p, sd_y)["exact_ice_rmse_sd"])
                m_mv_probes.append(M.monotonicity(ice_marg0, +1, step_tol=tol)["mono_row_viol"])

                # Mode 2: On-Manifold Joint ICE (updates bmi = weight / (height/100)^2 dynamically!)
                sw_joint = np.repeat(rows_p, n_g, axis=0)
                sw_joint[:, c_idx] = np.tile(grid_p, n_r)
                sw_joint[:, bmi_idx] = sw_joint[:, w_idx] / ((sw_joint[:, h_idx] / 100.0) ** 2)
                ice_joint = mdl.predict(fill(sw_joint)).reshape(n_r, n_g)
                ice_joint0 = ice_joint - ice_joint[:, :1]
                j_rmse_probes.append(M.exact_curve_metrics(ice_joint0, truth_p, sd_y)["exact_ice_rmse_sd"])
                j_mv_probes.append(M.monotonicity(ice_joint0, +1, step_tol=tol)["mono_row_viol"])

            marginal_rmses.append(float(np.mean(m_rmse_probes)))
            joint_rmses.append(float(np.mean(j_rmse_probes)))
            marginal_mvs.append(float(np.mean(m_mv_probes)))
            joint_mvs.append(float(np.mean(j_mv_probes)))

            # Mode 3: Drop Derived BMI Column & Retrain
            keep = [i for i in range(len(feats)) if i != bmi_idx]
            feats_nb = [feats[i] for i in keep]
            probes_nb = []
            for ps in tmeta["probes"]:
                if ps["col"] == "bmi":
                    continue
                ps2 = dict(ps)
                ps2["col_idx"] = feats_nb.index(ps["col"])
                probes_nb.append(ps2)
            tmeta_nb = dict(tmeta, features=feats_nb, probes=probes_nb)
            Xtr_nb, Xte_nb = Xtr_f[:, keep], Xte_f[:, keep]

            mdl_nb = Z.build(mname, 42 + seed, task_meta=tmeta_nb)
            if mname not in Z.TREATMENT_MODELS:
                mdl_nb.fit(Xtr_nb, ytr)
                pred_nb = mdl_nb.predict(Xte_nb)
                r2_drop_bmi.append(float(1.0 - np.sum((yte - pred_nb) ** 2) / np.sum((yte - yte.mean()) ** 2)))

            d_rmse_probes, d_mv_probes = [], []
            for p_i, col in enumerate(("weight_kg", "height_cm")):
                c_idx_nb = feats_nb.index(col)
                if mname in Z.TREATMENT_MODELS:
                    mdl_nb.inner.set_treatment_col(c_idx_nb)
                    mdl_nb.fit(Xtr_nb, ytr)
                    if p_i == 0:
                        pred_nb = mdl_nb.predict(Xte_nb)
                        r2_drop_bmi.append(float(1.0 - np.sum((yte - pred_nb) ** 2) / np.sum((yte - yte.mean()) ** 2)))
                rows_p, grid_p, truth_p = probe_data[col]
                rows_nb = rows_p[:, keep]
                n_r, n_g = len(rows_nb), len(grid_p)
                sw_nb = np.repeat(rows_nb, n_g, axis=0)
                sw_nb[:, c_idx_nb] = np.tile(grid_p, n_r)
                ice_nb = mdl_nb.predict(fill(sw_nb) if mname in Z.NATIVE_MISSING else sw_nb).reshape(n_r, n_g)
                ice_nb0 = ice_nb - ice_nb[:, :1]
                d_rmse_probes.append(M.exact_curve_metrics(ice_nb0, truth_p, sd_y)["exact_ice_rmse_sd"])
                d_mv_probes.append(M.monotonicity(ice_nb0, +1, step_tol=tol)["mono_row_viol"])

            drop_rmses.append(float(np.mean(d_rmse_probes)))
            drop_mvs.append(float(np.mean(d_mv_probes)))

        out[mname] = dict(
            r2_with_bmi=round(float(np.mean(r2_with_bmi)), 4),
            r2_drop_bmi=round(float(np.mean(r2_drop_bmi)), 4),
            marginal_rmse_sd=round(float(np.mean(marginal_rmses)), 4),
            joint_recomputed_rmse_sd=round(float(np.mean(joint_rmses)), 4),
            drop_bmi_rmse_sd=round(float(np.mean(drop_rmses)), 4),
            marginal_mv=round(float(np.mean(marginal_mvs)), 4),
            joint_recomputed_mv=round(float(np.mean(joint_mvs)), 4),
            drop_bmi_mv=round(float(np.mean(drop_mvs)), 4),
        )
        print(f"[dubois_bsa] {mname:15s}: marginal={out[mname]['marginal_rmse_sd']:.3f} SD "
              f"-> joint_BMI={out[mname]['joint_recomputed_rmse_sd']:.3f} SD "
              f"-> drop_BMI={out[mname]['drop_bmi_rmse_sd']:.3f} SD", flush=True)
    return out


def run_multiprobe_r2_check(models_to_check: list[str], seeds: list[int] = [0, 1, 2]) -> dict:
    tasks = ["fib4_liver", "albi_liver", "dubois_bsa", "drug_qtc", "meal_glucose_peak", "diabetes_glucose_h60"]
    out: dict[str, dict] = {}
    for mname in models_to_check:
        out[mname] = {}
        for tname in tasks:
            probe_r2s: dict[str, list[float]] = {}
            for seed in seeds:
                manifest = json.loads((CACHE_ROOT / f"seed{seed}" / "manifest.json").read_text())
                tmeta = manifest["tasks"][tname]
                with np.load(CACHE_ROOT / f"seed{seed}" / f"{tname}.npz") as c:
                    Xtr = np.asarray(c["Xtr"], float)
                    ytr = np.asarray(c["ytr"], float)
                    Xte = np.asarray(c["Xte"], float)
                    yte = np.asarray(c["yte"], float)
                med = _column_medians(Xtr)
                Xtr_f = np.where(np.isfinite(Xtr), Xtr, med)
                Xte_f = np.where(np.isfinite(Xte), Xte, med)
                mdl = Z.build(mname, 42 + seed, task_meta=tmeta)
                for ps in tmeta["probes"]:
                    if int(ps["sign"]) == 0:
                        continue
                    mdl.inner.set_treatment_col(int(ps["col_idx"]))
                    mdl.fit(Xtr_f, ytr)
                    pred = mdl.predict(Xte_f)
                    r2 = float(1.0 - np.sum((yte - pred) ** 2) / np.sum((yte - yte.mean()) ** 2))
                    probe_r2s.setdefault(ps["col"], []).append(r2)
            means = {k: round(float(np.mean(v)), 4) for k, v in probe_r2s.items()}
            spread = round(float(max(means.values()) - min(means.values())), 4)
            out[mname][tname] = {"by_probe_r2": means, "max_spread": spread}
            print(f"[multiprobe] {mname:14s} | {tname:22s}: {means} (spread={spread:.4f})", flush=True)
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    bsa_path = TABLES_DIR / "dubois_bsa_ablation.json"
    existing = json.loads(bsa_path.read_text()) if bsa_path.exists() else {}

    if mode == "cpu":
        cpu_models = ["ridge", "ebm", "xgboost", "xgb_tuned", "catboost", "catboost_tuned", "dowhy_gcm", "econml_dml", "econml_spline"]
        existing.update(run_dubois_bsa_ablation(cpu_models))
        bsa_path.write_text(json.dumps(existing, indent=2) + "\n")
        mp = run_multiprobe_r2_check(["econml_dml", "econml_spline"])
        mp_path = TABLES_DIR / "multiprobe_r2_check.json"
        mp_prev = json.loads(mp_path.read_text()) if mp_path.exists() else {}
        mp_prev.update(mp)
        mp_path.write_text(json.dumps(mp_prev, indent=2) + "\n")
    elif mode == "fm":
        fm_models = ["tabm", "tabpfn3_local", "tabicl", "tabdpt", "ccpfn"]
        existing.update(run_dubois_bsa_ablation(fm_models))
        bsa_path.write_text(json.dumps(existing, indent=2) + "\n")
        mp = run_multiprobe_r2_check(["ccpfn"])
        mp_path = TABLES_DIR / "multiprobe_r2_check.json"
        mp_prev = json.loads(mp_path.read_text()) if mp_path.exists() else {}
        mp_prev.update(mp)
        mp_path.write_text(json.dumps(mp_prev, indent=2) + "\n")
