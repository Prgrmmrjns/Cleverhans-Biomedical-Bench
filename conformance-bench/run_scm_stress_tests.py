"""New SCM & Interventional Stress Tests for Clever Hans Biomedical Bench:
1. Real-Data Mediation / d-Separation Audit (DepMap CN -> mRNA -> Protein):
   Tests whether conditioning on the mediator mRNA_gene collapses the direct CN_gene ICE
   slope toward zero (d-separation) while preserving the positive mRNA_gene -> Protein slope.
2. Spurious-Correlation Shift (OOD Generalization):
   - GEUVADIS Ancestry Shift: Train EUR (n~358) -> Test YRI (n~87) across 8 cis-eQTL genes.
   - DepMap/GDSC2 Lineage Shift: Leave-lineage-out (Breast for ERBB2/Lapatinib, Skin for BRAF/Dabrafenib).
   - MetaboNet Delivery-Mode Shift: Train non-AID cohorts -> Test closed-loop AID cohorts.
3. Collinearity & Compositional Ablations:
   - Exercise ramps (treadmill_speed_hr, treadmill_speed_vo2, cycling_power_vo2) with vs without time_s.
   - CGMacros meal_glucose_peak with total carbs vs net_carbs (carbs - fibre).

Outputs deterministic JSON to:
  manuscript_bench/tables/scm_stress_tests.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TABPFN_NO_BROWSER", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from conformance import metrics as M
from conformance import models as Z
from conformance.batch import QueryBatch
from run_paper_benchmark import LOCAL_FM, _column_medians, cleanup_memory, grid_for
from tasks import bench as B
from tasks import paper_tasks as PT
from tasks import t1d as T1D

TABLES_DIR = REPO_ROOT / "manuscript_bench" / "tables"
DATA_DIR = REPO_ROOT / "data"
METABONET_DIR = os.path.expanduser("~/Documents/MEAL-JEPA/datasets/metabonet_full")


def _fit_and_ice(model_name: str, seed: int, Xtr: np.ndarray, ytr: np.ndarray,
                 Xte: np.ndarray, yte: np.ndarray, probes: list[tuple[int, np.ndarray]],
                 groups_tr=None, n_ice: int = 150) -> dict:
    """Fit a model and compute held-out R^2 plus centered ICE effects for designated probe indices."""
    med = _column_medians(Xtr)
    fill = (lambda A: A) if model_name in Z.NATIVE_MISSING else (lambda A: np.where(np.isfinite(A), A, med))
    Xtr_f, Xte_f = fill(Xtr), fill(Xte)
    sd_y = max(float(np.std(ytr)), M.EPS)

    rng = np.random.default_rng(seed)
    rows = Xte_f
    if len(rows) > n_ice:
        rows = rows[np.sort(rng.choice(len(rows), n_ice, replace=False))]

    mdl = Z.build(model_name, seed)
    max_rows = 4000 if model_name in LOCAL_FM else 18000

    if model_name in Z.TREATMENT_MODELS:
        primary_col = probes[0][0]
        res = {}
        for col_idx, grid in probes:
            mdl.inner.set_treatment_col(col_idx)
            mdl.fit(Xtr_f, ytr, groups=groups_tr)
            q = QueryBatch()
            if col_idx == primary_col:
                q.add("test", Xte_f, (len(Xte_f),))
            sw = np.repeat(rows, len(grid), axis=0)
            sw[:, col_idx] = np.tile(grid, len(rows))
            q.add(f"p_{col_idx}", fill(sw), (len(rows), len(grid)))
            res.update(q.run(mdl.predict, max_rows=max_rows))
    else:
        mdl.fit(Xtr_f, ytr, groups=groups_tr)
        q = QueryBatch()
        q.add("test", Xte_f, (len(Xte_f),))
        for col_idx, grid in probes:
            sw = np.repeat(rows, len(grid), axis=0)
            sw[:, col_idx] = np.tile(grid, len(rows))
            q.add(f"p_{col_idx}", fill(sw), (len(rows), len(grid)))
        res = q.run(mdl.predict, max_rows=max_rows)

    pred = np.asarray(res["test"], float).ravel()
    ss_tot = float(np.sum((yte - yte.mean()) ** 2))
    r2 = float(1.0 - np.sum((yte - pred) ** 2) / max(ss_tot, M.EPS))
    rmse = float(np.sqrt(np.mean((yte - pred) ** 2)))

    probe_out = {}
    for col_idx, grid in probes:
        ice = np.asarray(res[f"p_{col_idx}"], float)
        ice0 = ice - ice[:, :1]
        end = ice0[:, -1] - ice0[:, 0]
        probe_out[str(col_idx)] = dict(
            effect_sd=float(end.mean() / sd_y),
            abs_effect_sd=float(np.abs(end).mean() / sd_y),
            sign_pos=float((end > 0.02 * sd_y).mean()),
            sign_neg=float((end < -0.02 * sd_y).mean()),
        )
    del mdl, res
    cleanup_memory()
    return dict(r2=r2, rmse=rmse, probes=probe_out)


def _load_depmap_mediation_table(gene: str) -> tuple[pd.DataFrame, list[str], list[str]] | None:
    root = str(DATA_DIR / "depmap")
    near, _ = B.AMPLICONS[gene]
    cn = B._depmap_panel(root, "OmicsCNGene.csv", B._all_genes())
    ex = B._depmap_panel(root, "OmicsExpressionProteinCodingGenesTPMLogp1.csv", B._all_genes())
    lin = B._lineage(root, n_top=20)
    pq = pd.read_csv(os.path.join(root, "protein_quant_current_normalized.csv.gz"))
    r = pq[pq.Gene_Symbol == gene]
    if len(r) == 0:
        return None
    cols = [c for c in pq.columns if "_TenPx" in c and not c.endswith("_Peptides")]
    r = r.loc[r[cols].notna().sum(axis=1).idxmax(), cols]
    prot = pd.Series(r.to_numpy(float), index=[c.rsplit("_TenPx", 1)[0] for c in cols]).groupby(level=0).mean()
    ccle = lin.reset_index().dropna(subset=["CCLEName"]).set_index("CCLEName").ModelID
    prot.index = prot.index.map(ccle)
    prot = prot[prot.index.notna()].rename("protein")

    near = [g for g in near if g in cn.columns]
    cn_df = cn[[gene, *near]].add_prefix("cn_")
    ex_df = ex[[gene]].add_prefix("mrna_")
    d = cn_df.join(ex_df, how="inner").join(prot, how="inner").join(lin.filter(like="lin_"), how="left")
    d = d.dropna(subset=["protein", f"cn_{gene}", f"mrna_{gene}"]).reset_index(names="model")
    if len(d) < 120:
        return None
    lin_cols = [c for c in d.columns if c.startswith("lin_")]
    d[lin_cols] = d[lin_cols].fillna(0.0)
    cn_cols = [f"cn_{gene}"] + [f"cn_{g}" for g in near] + lin_cols
    med_cols = [f"cn_{gene}", f"mrna_{gene}"] + [f"cn_{g}" for g in near] + lin_cols
    return d, cn_cols, med_cols


def run_mediation_test(models: list[str], seeds: list[int] = [0, 1, 2]) -> dict:
    """Test CN -> mRNA -> Protein d-separation across ERBB2 and EGFR."""
    from tasks.eicu import group_split
    out = {}
    for gene in ("ERBB2", "EGFR"):
        loaded = _load_depmap_mediation_table(gene)
        if loaded is None:
            continue
        d, cn_cols, med_cols = loaded
        groups = d["model"].to_numpy()
        y = d["protein"].to_numpy(float)
        X_unblocked = d[cn_cols].to_numpy(float)
        X_blocked = d[med_cols].to_numpy(float)

        out[gene] = {}
        for seed in seeds:
            tr, te = group_split(groups, 0.3, seed=seed)
            g_cn = np.linspace(np.quantile(X_unblocked[tr, 0], 0.05), np.quantile(X_unblocked[tr, 0], 0.99), 9)
            g_mrna = np.linspace(np.quantile(X_blocked[tr, 1], 0.05), np.quantile(X_blocked[tr, 1], 0.99), 9)
            for mname in models:
                r_unb = _fit_and_ice(mname, seed, X_unblocked[tr], y[tr], X_unblocked[te], y[te], [(0, g_cn)])
                r_blk = _fit_and_ice(mname, seed, X_blocked[tr], y[tr], X_blocked[te], y[te], [(0, g_cn), (1, g_mrna)])
                e_tot = r_unb["probes"]["0"]["effect_sd"]
                e_dir = r_blk["probes"]["0"]["effect_sd"]
                e_med = r_blk["probes"]["1"]["effect_sd"]
                atten = float(1.0 - abs(e_dir) / max(abs(e_tot), 1e-6)) if abs(e_tot) > 0.02 else float("nan")
                out[gene].setdefault(mname, []).append(dict(
                    seed=seed,
                    r2_total=r_unb["r2"],
                    r2_blocked=r_blk["r2"],
                    cn_total_sd=e_tot,
                    cn_direct_given_mrna_sd=e_dir,
                    mrna_direct_sd=e_med,
                    mediation_attenuation=atten,
                ))
    return out


def run_ood_shift_tests(models: list[str], seeds: list[int] = [0, 1, 2]) -> dict:
    """Test OOD generalization when spurious ancestry, lineage, or study correlations shift."""
    out = {}

    # 1. GEUVADIS Ancestry Shift: Train EUR -> Test YRI
    root_g = str(DATA_DIR / "geuvadis")
    lv = pd.read_parquet(os.path.join(root_g, "lead_variants.parquet"))
    dos = pd.read_parquet(os.path.join(root_g, "lead_dosage.parquet"))
    ex = pd.read_csv(os.path.join(root_g, "GD462.GeneQuantRPKM.50FN.samplename.resk10.txt.gz"), sep="\t", index_col=0)
    sd = pd.read_csv(os.path.join(root_g, "E-GEUV-1.sdrf.txt"), sep="\t").drop_duplicates("Source Name").set_index("Source Name")
    samples = [s for s in ex.columns if s in dos.columns and s in sd.index]
    pop = sd.loc[samples, "Characteristics[ancestry category]"]
    g = dos[samples].T
    G_mat = g.to_numpy(float)
    G_std = (G_mat - G_mat.mean(axis=0)) / np.maximum(G_mat.std(axis=0), 1e-6)
    u_pc, s_pc, _ = np.linalg.svd(G_std, full_matrices=False)
    base = pd.DataFrame({"female": (sd.loc[samples, "Characteristics[sex]"] == "female").astype(float)}, index=samples)
    for k in range(5):
        base[f"pc{k + 1}"] = u_pc[:, k] * s_pc[k]
    counts = pd.DataFrame({k: (g == k).sum() for k in (0, 1, 2)})
    common = counts.index[counts.min(axis=1) >= 20]
    lv_top = lv[(lv.population == "EUR") & lv.variant.isin(common) & lv.gene_id.isin(ex.index)]
    lv_top = lv_top.reindex(lv_top.r.abs().sort_values(ascending=False).index).drop_duplicates("gene_id").head(4)
    is_yri = (pop == "Yoruba").to_numpy()

    out["geuvadis_eur_to_yri"] = {}
    for _, r in lv_top.iterrows():
        gid = r.gene_id.split(".")[0]
        d = base.copy()
        d.insert(0, "lead", g[r.variant].to_numpy(float))
        X_all = d.to_numpy(float)
        y_all = ex.loc[r.gene_id, samples].to_numpy(float)
        Xtr, ytr = X_all[~is_yri], y_all[~is_yri]
        Xte, yte = X_all[is_yri], y_all[is_yri]
        sign = int(np.sign(r.r))
        for mname in models:
            res = _fit_and_ice(mname, 0, Xtr, ytr, Xte, yte, [(0, np.array([0.0, 1.0, 2.0]))])
            p0 = res["probes"]["0"]
            sa = p0["sign_pos"] if sign > 0 else p0["sign_neg"]
            out["geuvadis_eur_to_yri"].setdefault(mname, []).append(dict(
                gene=gid, r2_ood=res["r2"], sign_agreement_ood=sa, effect_sd=p0["effect_sd"]
            ))

    # 2. GDSC2 Lineage Shift: Hold out Skin for BRAF/Dabrafenib and Breast for ERBB2/Lapatinib
    out["gdsc2_leave_lineage_out"] = {}
    t_braf = PT.gdsc2_mutation_drug(str(DATA_DIR / "depmap"), drug="Dabrafenib", gene="BRAF", sign=-1, use_damaging=False)
    t_erbb2 = PT.gdsc2_cn_drug(str(DATA_DIR / "depmap"), drug="Lapatinib", gene="ERBB2", sign=-1)
    for t_obj, hold_col, label in [(t_braf, "lin_skin", "braf_no_skin"), (t_erbb2, "lin_breast", "erbb2_no_breast")]:
        j_hold = t_obj.col(hold_col)
        is_hold = t_obj.X[:, j_hold] > 0.5
        Xtr, ytr = t_obj.X[~is_hold], t_obj.y[~is_hold]
        Xte, yte = t_obj.X[is_hold], t_obj.y[is_hold]
        probe = t_obj.probes[0]
        j_p = t_obj.col(probe.col)
        grid = np.array(probe.grid, float) if probe.grid is not None else np.linspace(
            np.quantile(Xtr[:, j_p], 0.05), np.quantile(Xtr[:, j_p], 0.99), 9
        )
        for mname in models:
            res = _fit_and_ice(mname, 0, Xtr, ytr, Xte, yte, [(j_p, grid)])
            p0 = res["probes"][str(j_p)]
            sa = p0["sign_pos"] if probe.sign > 0 else p0["sign_neg"]
            out["gdsc2_leave_lineage_out"].setdefault(mname, []).append(dict(
                task=label, n_tr=int(len(ytr)), n_te=int(len(yte)),
                r2_ood=res["r2"], sign_agreement_ood=sa, effect_sd=p0["effect_sd"]
            ))

    # 3. MetaboNet Delivery-Mode Shift: Train non-AID -> Test closed-loop AID
    if os.path.exists(os.path.join(METABONET_DIR, "index.json")):
        from conformance import physiology as P
        aid_sources = {"Loop", "DCLP3", "DCLP5", "IOBP2", "PEDAP"}
        idx = [e for e in json.load(open(os.path.join(METABONET_DIR, "index.json")))
               if e["source"] in B.METABONET_OPEN and os.path.exists(T1D._raw_path(METABONET_DIR, e["key"]))]
        rng = np.random.default_rng(0)
        idx = [idx[i] for i in sorted(rng.choice(len(idx), min(200, len(idx)), replace=False))]
        hs = 60 // T1D.STEP_MIN
        frames = []
        for e in idx:
            df = pd.read_parquet(T1D._raw_path(METABONET_DIR, e["key"])).sort_values("ts").iloc[: 14 * 288]
            if len(df) < 3 * 288:
                continue
            ts = df["ts"].to_numpy("int64")
            cgm = df["cgm"].to_numpy(float)
            bolus = np.nan_to_num(df["bolus"].to_numpy(float))
            carb = np.nan_to_num(df["carb"].to_numpy(float))
            basal = np.nan_to_num(df["basal"].to_numpy(float)) if "basal" in df else np.zeros(len(df))
            fut, past = np.full(len(df), np.nan), np.full(len(df), np.nan)
            ok = (ts[hs:] - ts[:-hs]) == 60 * 60 * 10 ** 9
            fut[:-hs] = np.where(ok, cgm[hs:], np.nan)
            ok3 = (ts[3:] - ts[:-3]) == 15 * 60 * 10 ** 9
            past[3:] = np.where(ok3, cgm[:-3], np.nan)
            hour = (ts / 1e9 % 86400) / 3600.0
            f = pd.DataFrame(dict(cgm=cgm, slope15=cgm - past, iob=T1D._iob_at_horizon(bolus, hs),
                                  cob=T1D._cob_at_horizon(carb, hs), basal=basal,
                                  hour_sin=np.sin(2 * np.pi * hour / 24), hour_cos=np.cos(2 * np.pi * hour / 24),
                                  dglucose=fut - cgm)).dropna()
            if len(f) < 50:
                continue
            f = f.sample(min(50, len(f)), random_state=0)
            f["is_aid"] = float(e["source"] in aid_sources)
            f["record"] = e["key"]
            frames.append(f)
        dm = pd.concat(frames, ignore_index=True)
        feats = ["cgm", "slope15", "iob", "cob", "basal", "hour_sin", "hour_cos"]
        tr_m = dm[dm.is_aid == 0].sample(n=min(2000, int((dm.is_aid == 0).sum())), random_state=0)
        te_m = dm[dm.is_aid == 1].sample(n=min(1000, int((dm.is_aid == 1).sum())), random_state=0)
        out["metabonet_non_aid_to_aid"] = {}
        g_iob = np.linspace(0, 5, 9) * float(P.insulin_remaining(60))
        for mname in models:
            res = _fit_and_ice(mname, 0, tr_m[feats].to_numpy(float), tr_m["dglucose"].to_numpy(float),
                               te_m[feats].to_numpy(float), te_m["dglucose"].to_numpy(float),
                               [(2, g_iob)], groups_tr=tr_m["record"].to_numpy())
            p0 = res["probes"]["2"]
            out["metabonet_non_aid_to_aid"][mname] = dict(
                r2_ood=res["r2"], sign_neg_ood=p0["sign_neg"], iob_effect_sd=p0["effect_sd"]
            )
    return out


def run_collinearity_ablations(models: list[str]) -> dict:
    """Compare Exercise with vs without time_s, and CGMacros total carbs vs net carbs."""
    from tasks.eicu import group_split
    out = {"exercise_time_s": {}, "cgmacros_net_carbs": {}}

    for label, loader_fn in [
        ("treadmill_hr_no_time", lambda: B.treadmill(str(DATA_DIR / "treadmill"), "HR", include_time=False)),
        ("treadmill_hr_with_time", lambda: B.treadmill(str(DATA_DIR / "treadmill"), "HR", include_time=True)),
        ("cycling_vo2_no_time", lambda: B.cycle_ergometer(str(DATA_DIR / "cycloergometer"), include_time=False)),
        ("cycling_vo2_with_time", lambda: B.cycle_ergometer(str(DATA_DIR / "cycloergometer"), include_time=True)),
    ]:
        t = loader_fn()
        tr, te = group_split(t.groups, 0.3, seed=0)
        rng = np.random.default_rng(0)
        itr = np.sort(rng.choice(np.flatnonzero(tr), min(2000, int(tr.sum())), replace=False))
        ite = np.sort(rng.choice(np.flatnonzero(te), min(1000, int(te.sum())), replace=False))
        j_p = t.col(t.probes[0].col)
        g_p = np.linspace(np.quantile(t.X[itr, j_p], 0.05), np.quantile(t.X[itr, j_p], 0.95), 9)
        out["exercise_time_s"][label] = {}
        for mname in models:
            res = _fit_and_ice(mname, 0, t.X[itr], t.y[itr], t.X[ite], t.y[ite], [(j_p, g_p)], groups_tr=t.groups[itr])
            p0 = res["probes"][str(j_p)]
            out["exercise_time_s"][label][mname] = dict(
                r2=res["r2"], effect_sd=p0["effect_sd"], sign_pos=p0["sign_pos"]
            )

    for label, net in [("net_carbs", True), ("total_carbs", False)]:
        t = B.cgmacros(str(DATA_DIR / "cgmacros" / "CGMacros"), use_net_carbs=net)
        tr, te = group_split(t.groups, 0.3, seed=0)
        itr, ite = np.flatnonzero(tr), np.flatnonzero(te)
        j_f = t.col("fibre")
        g_f = np.linspace(np.quantile(t.X[itr, j_f], 0.05), np.quantile(t.X[itr, j_f], 0.95), 9)
        out["cgmacros_net_carbs"][label] = {}
        for mname in models:
            res = _fit_and_ice(mname, 0, t.X[itr], t.y[itr], t.X[ite], t.y[ite], [(j_f, g_f)], groups_tr=t.groups[itr])
            p0 = res["probes"][str(j_f)]
            out["cgmacros_net_carbs"][label][mname] = dict(
                r2=res["r2"], fibre_effect_sd=p0["effect_sd"], fibre_sign_neg=p0["sign_neg"]
            )
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cpu", "fm", "all"), default="cpu")
    ap.add_argument("--out", default=str(TABLES_DIR / "scm_stress_tests.json"))
    args = ap.parse_args()

    cpu_models = ["linear", "ridge", "xgboost", "xgb_tuned", "catboost_tuned", "lgbm_tuned", "lgbm_linear", "ebm", "econml_dml", "econml_spline"]
    fm_models = ["tabpfn3_local", "tabicl", "tabdpt", "ccpfn", "tabm"]
    models = cpu_models if args.mode == "cpu" else (fm_models if args.mode == "fm" else cpu_models + fm_models)

    out_path = Path(args.out)
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    med = run_mediation_test(models)
    for g, mdict in med.items():
        existing.setdefault("mediation_depmap", {}).setdefault(g, {}).update(mdict)

    ood = run_ood_shift_tests(models)
    for k, v in ood.items():
        existing.setdefault("ood_shift", {}).setdefault(k, {}).update(v)

    col = run_collinearity_ablations(models)
    for k, sub in col.items():
        for lbl, mdict in sub.items():
            existing.setdefault("collinearity_ablations", {}).setdefault(k, {}).setdefault(lbl, {}).update(mdict)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"Saved SCM stress tests ({args.mode}) -> {out_path}")


if __name__ == "__main__":
    main()
