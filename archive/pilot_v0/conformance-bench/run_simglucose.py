"""Run the simglucose confounding sweep: conformance vs lambda.

For each (virtual patient, lambda, seed) the simulator is run, models are fit
on the observational record, and their what-if curves are compared with the
TRUE interventional response obtained by re-simulating from the saved state.

Usage:
  python run_simglucose.py --out results/sim.json --lams 0 0.25 0.5 0.75 1 \
      --patients adult#001 ... --models linear catboost xgboost tabpfn35_api \
      --horizon 60 --days 14 --n-ice 60 --jobs 4
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from conformance import metrics as M
from conformance import models as Z
from conformance.batch import QueryBatch
from conformance import physiology as P
from tasks import simglucose_task as S

DOSES = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
BASAL_SCALE, CR_SCALE = 0.9, 1.3


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def run_cell(args) -> dict:
    (patient, lam, seed, horizon, days, n_ice, model_names, miss_p) = args
    t0 = time.time()
    rec = S.simulate(patient, lam=lam, seed=seed, days=days, miss_bolus_p=miss_p,
                     basal_scale=BASAL_SCALE, cr_scale=CR_SCALE)
    Xtr, ytr, Xte, yte, te_idx = S.build_features(rec, horizon)
    if len(ytr) < 300 or len(yte) < 50:
        return dict(patient=patient, lam=lam, seed=seed, error="too few rows")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(te_idx), min(n_ice, len(te_idx)), replace=False)
    sub, sub_idx = Xte[pick], te_idx[pick]

    doses = np.asarray(DOSES, float)
    dfeat = doses * float(P.insulin_remaining(horizon))
    # ---- exact interventional ground truth, per context row -------------
    t_truth = time.time()
    truth = np.stack([S.true_response(rec, int(i), doses, horizon) for i in sub_idx])
    truth -= truth[:, :1]
    truth_s = time.time() - t_truth
    ref = truth.mean(axis=0)

    out = dict(patient=patient, lam=float(lam), seed=int(seed), horizon_min=horizon,
               days=days, n_train=int(len(ytr)), n_test=int(len(yte)), n_ice=int(len(sub)),
               iob_cob_corr=float(np.corrcoef(Xtr[:, 1], Xtr[:, 2])[0, 1]),
               iob_y_corr=float(np.corrcoef(Xtr[:, 1], ytr)[0, 1]),
               cgm_mean=float(rec.cgm.mean()),
               tir=float(((rec.cgm >= 70) & (rec.cgm <= 180)).mean()),
               bolus_per_day=float(rec.bolus.sum() / days),
               doses_u=list(map(float, doses)),
               ref_true=[round(float(v), 2) for v in ref],
               ref_phys=[round(float(v), 2) for v in P.insulin_reference(doses, horizon, rec.meta["tdd_u"])],
               truth_s=round(truth_s, 1), models={})

    for name in model_names:
        mdl = Z.build(name, 42).fit(Xtr, ytr)
        q = QueryBatch()
        q.add("test", Xte)
        q.add_delta_sweep("ins", sub, 1, dfeat, clip_min=0.0)
        q.add_delta_sweep("carb", sub, 2, np.linspace(0, 100, 6) * float(P.carb_irf(horizon)), clip_min=0.0)
        res = q.run(mdl.predict)
        ice = res["ins"] - res["ins"][:, :1]
        r = dict(rmse=rmse(yte, res["test"]))
        r["insulin"] = M.summarise(ice, ref, sign=-1, step_tol=0.5)
        # per-row error against that row's own true curve
        r["insulin"]["row_rmse_vs_truth"] = float(np.sqrt(np.mean((ice - truth) ** 2)))
        r["insulin"]["row_sign_agreement"] = float(np.mean(
            np.sign(ice[:, -1]) == np.sign(truth[:, -1])))
        icec = res["carb"] - res["carb"][:, :1]
        r["carbs"] = M.summarise(icec, P.carb_reference(np.linspace(0, 100, 6), horizon), sign=+1, step_tol=0.5)
        out["models"][name] = r
    out["cell_s"] = round(time.time() - t0, 1)
    out["api_usage"] = Z.usage_report()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/sim.json")
    ap.add_argument("--lams", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--patients", nargs="+", default=S.ALL_PATIENTS)
    ap.add_argument("--models", nargs="+", default=["linear", "catboost", "xgboost", "tabpfn35_api"])
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--n-ice", type=int, default=60)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--miss-bolus-p", type=float, default=0.0)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()

    cells = [(p, lam, s, a.horizon, a.days, a.n_ice, a.models, a.miss_bolus_p)
             for p in a.patients for lam in a.lams for s in a.seeds]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res = dict(task="simglucose_sweep", horizon_min=a.horizon, days=a.days,
               n_ice=a.n_ice, lams=a.lams, models=a.models, doses_u=list(DOSES),
               basal_scale=BASAL_SCALE, cr_scale=CR_SCALE, cells=[])
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for cell in ex.map(run_cell, cells):
            done += 1
            res["cells"].append(cell)
            json.dump(res, open(a.out, "w"), indent=1)
            if "error" in cell:
                print(f"[{done}/{len(cells)}] {cell['patient']} lam={cell['lam']} ERROR {cell['error']}", flush=True)
                continue
            line = (f"[{done}/{len(cells)}] {cell['patient']:16s} lam={cell['lam']:.2f} "
                    f"r(IOB,COB)={cell['iob_cob_corr']:+.2f} true={cell['ref_true'][-1]:+6.1f} ")
            for m, r in cell["models"].items():
                line += f"| {m[:8]} eff {r['insulin']['effect']:+6.1f} sign {r['insulin']['sign_agreement']:.2f} "
            print(line + f"({cell['cell_s']}s)", flush=True)
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)
    print("done ->", a.out, res["wall_s"], "s")


if __name__ == "__main__":
    main()
