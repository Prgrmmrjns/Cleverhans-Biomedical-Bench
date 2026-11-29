"""Run the NHANES tasks: eGFR from creatinine, and antihypertensive -> SBP.

  python run_nhanes.py --task egfr --models linear catboost xgboost tabpfn35_api
  python run_nhanes.py --task bp   --models ...
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from conformance import metrics as M
from conformance import models as Z
from conformance.batch import QueryBatch
from tasks import nhanes as N

ROOT = "/home/user/data/nhanes"


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def run_egfr(models, n_ice: int, seed: int) -> dict:
    t = N.load_egfr(ROOT)
    tr, te = t.meta["train_idx"], t.meta["test_idx"]
    Xtr, ytr, Xte, yte = t.X[tr], t.y[tr], t.X[te], t.y[te]
    rng = np.random.default_rng(0)
    sub = Xte[rng.choice(len(Xte), min(n_ice, len(Xte)), replace=False)]
    grid = np.linspace(t.meta["scr_p01"], t.meta["scr_p99"], 11)
    truth = N.egfr_truth(sub, grid)
    ref = truth.mean(axis=0)
    out = dict(task="nhanes_egfr", n=t.meta["n"], n_train=len(ytr), n_test=len(yte),
               features=list(t.feature_names), probe="creatinine",
               grid=[round(float(v), 3) for v in grid],
               ref_true=[round(float(v), 2) for v in ref],
               corr=dict(scr_urea=t.meta["corr_scr_urea"], scr_age=t.meta["corr_scr_age"],
                         scr_uric=t.meta["corr_scr_uric"]),
               models={})
    for name in models:
        mdl = Z.build(name, seed).fit(Xtr, ytr)
        # absolute-value sweep (creatinine is set, not added)
        rows = np.repeat(sub, len(grid), axis=0)
        rows[:, 0] = np.tile(grid, len(sub))
        q2 = QueryBatch()
        q2.add("test", Xte)
        q2.add("ice", rows, (len(sub), len(grid)))
        res = q2.run(mdl.predict)
        ice = res["ice"] - res["ice"][:, :1]
        r = dict(rmse=rmse(yte, res["test"]))
        r["probe"] = M.summarise(ice, ref, sign=-1, step_tol=0.5)
        r["probe"]["row_rmse_vs_truth"] = float(np.sqrt(np.mean((ice - truth) ** 2)))
        r["probe"]["row_sign_agreement"] = float(np.mean(np.sign(ice[:, -1]) == np.sign(truth[:, -1])))
        out["models"][name] = r
        print(f"  egfr {name:13s} RMSE {r['rmse']:6.2f} | eff {r['probe']['effect']:+7.1f} "
              f"(true {ref[-1]:+7.1f}) sign {r['probe']['sign_agreement']:.2f} "
              f"mono {r['probe']['mono_ok']:.2f} monoviol {r['probe']['mono_row_viol']:.2f}", flush=True)
    return out


def run_bp(models, n_ice: int, seed: int) -> dict:
    t = N.load_bp(ROOT)
    tr, te = t.meta["train_idx"], t.meta["test_idx"]
    Xtr, ytr, Xte, yte = t.X[tr], t.y[tr], t.X[te], t.y[te]
    rng = np.random.default_rng(0)
    sub = Xte[rng.choice(len(Xte), min(n_ice, len(Xte)), replace=False)]
    grid = np.array([0.0, 1.0])
    lo, hi = N.SBP_DROP_PER_AGENT
    ref = np.array([0.0, float(np.mean(N.SBP_DROP_PER_AGENT))])
    out = dict(task="nhanes_bp", n=t.meta["n"], n_train=len(ytr), n_test=len(yte),
               features=list(t.feature_names), probe="on_bp_meds",
               naive_treated_minus_untreated_mmhg=t.meta["naive_treated_minus_untreated_mmhg"],
               treated_frac=t.meta["treated_frac"], ref_band=[lo, hi],
               ref_true=[0.0, float(np.mean(N.SBP_DROP_PER_AGENT))], models={})
    for name in models:
        mdl = Z.build(name, seed).fit(Xtr, ytr)
        rows = np.repeat(sub, 2, axis=0)
        rows[:, 0] = np.tile(grid, len(sub))
        q = QueryBatch()
        q.add("test", Xte)
        q.add("ice", rows, (len(sub), 2))
        res = q.run(mdl.predict)
        ice = res["ice"] - res["ice"][:, :1]
        r = dict(rmse=rmse(yte, res["test"]))
        r["probe"] = M.summarise(ice, ref, sign=-1, step_tol=0.5)
        r["probe"].update(M.magnitude_band(ice, np.array([0.0, hi]), np.array([0.0, lo])))
        out["models"][name] = r
        print(f"  bp   {name:13s} RMSE {r['rmse']:6.2f} | eff {r['probe']['effect']:+6.1f} mmHg "
              f"(true {lo:.0f}..{hi:.0f}, naive {out['naive_treated_minus_untreated_mmhg']:+.1f}) "
              f"sign {r['probe']['sign_agreement']:.2f} in-band {r['probe']['mag_in_band']:.0f} "
              f"monoviol {r['probe']['mono_row_viol']:.2f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["egfr", "bp", "both"], default="both")
    ap.add_argument("--models", nargs="+", default=["linear", "catboost", "xgboost", "tabpfn35_api"])
    ap.add_argument("--n-ice", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/nhanes.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res = {}
    if a.task in ("egfr", "both"):
        res["egfr"] = run_egfr(a.models, a.n_ice, a.seed)
    if a.task in ("bp", "both"):
        res["bp"] = run_bp(a.models, a.n_ice, a.seed)
    res["api_usage"] = Z.usage_report()
    json.dump(res, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
