"""Run the T1D conformance probe over patients x horizons x models.

All what-if queries for one (patient, horizon, model) go into a single
predict call (see conformance/batch.py), because the TabPFN API is metered
per request.

Usage:
  python run_t1d.py --root <metabonet_full> --out results/t1d.json \
      --models linear catboost xgboost tabpfn35_api [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from conformance import metrics as M
from conformance import models as Z
from conformance.batch import QueryBatch
from tasks import t1d

DEFAULT_ROOT = "/mnt/user-data/uploads/Documents/MEAL-JEPA/datasets/metabonet_full"
PROBE_MAX_U = 10.0          # bolus doses swept, 0..10 U (clinical range)
PROBE_MAX_G = 100.0         # meal sizes swept, 0..100 g
GRID_N = 11
EXTRAP_MULTS = (1.5, 2.0)
TEST_CAP = 3000             # rows used for RMSE (one call, so this is free)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def probe_patient(pat: t1d.T1DPatient, model_names, n_ice: int, seed: int,
                  extra_seeds=(), perms=(), light: bool = False, test_cap: int = TEST_CAP) -> dict:
    h = pat.horizon_min
    Xtr, ytr, Xte, yte = pat.X_train, pat.y_train, pat.X_test, pat.y_test
    gi, ji, ci = 0, 1, 2
    rng = np.random.default_rng(0)
    sub = Xte[rng.choice(len(Xte), min(n_ice, len(Xte)), replace=False)]
    te_idx = rng.choice(len(Xte), min(test_cap, len(Xte)), replace=False)
    Xte_s, yte_s = Xte[te_idx], yte[te_idx]

    doses, dfeat = t1d.insulin_probe(h, PROBE_MAX_U, GRID_N)
    carbs, cfeat = t1d.carb_probe(h, PROBE_MAX_G, GRID_N)
    ref_ins = t1d.insulin_ref(doses, h, pat.tdd_u)
    ref_carb = t1d.carb_ref(carbs, h)
    ext_doses = np.array([0.0, PROBE_MAX_U, *[PROBE_MAX_U * m for m in EXTRAP_MULTS]])
    ext_feat = ext_doses * float(t1d.P.insulin_remaining(h))
    cob_hi = float(np.quantile(Xtr[Xtr[:, ci] > 0, ci], 0.9)) if (Xtr[:, ci] > 0).any() else 0.0
    sub_lo, sub_hi = sub.copy(), sub.copy()
    sub_lo[:, ci], sub_hi[:, ci] = 0.0, cob_hi

    out = dict(
        pid=pat.pid, horizon_min=h, tdd_u=pat.tdd_u,
        n_train=int(len(ytr)), n_test=int(len(yte)), n_ice=int(len(sub)),
        iob_cob_corr=float(np.corrcoef(Xtr[:, ji], Xtr[:, ci])[0, 1]) if min(Xtr[:, ji].std(), Xtr[:, ci].std()) > 0 else float("nan"),
        iob_y_corr=float(np.corrcoef(Xtr[:, ji], ytr)[0, 1]) if Xtr[:, ji].std() > 0 else float("nan"),
        cob_y_corr=float(np.corrcoef(Xtr[:, ci], ytr)[0, 1]) if Xtr[:, ci].std() > 0 else float("nan"),
        iob_max_u=float(Xtr[:, ji].max()), cob_max_g=float(Xtr[:, ci].max()),
        cob_high_g=cob_hi,
        grid_dose_u=[round(float(v), 2) for v in doses],
        grid_carb_g=[round(float(v), 1) for v in carbs],
        isf_mgdl_per_u=float(t1d.P.isf_mgdl_per_u(pat.tdd_u)),
        ref_insulin=[round(float(v), 2) for v in ref_ins],
        ref_carb=[round(float(v), 2) for v in ref_carb],
        meta=pat.meta, models={},
    )

    for name in model_names:
        t0 = time.time()
        mdl = Z.build(name, seed).fit(Xtr, ytr)
        fit_s = time.time() - t0

        q = QueryBatch()
        q.add("test", Xte_s)
        q.add_delta_sweep("ins", sub, ji, dfeat, clip_min=0.0)
        q.add_delta_sweep("carb", sub, ci, cfeat, clip_min=0.0)
        if not light:
            # the interaction and extrapolation probes triple the query volume;
            # skipped for models that run locally on CPU (see --light)
            q.add_delta_sweep("ins_cob0", sub_lo, ji, dfeat, clip_min=0.0)
            q.add_delta_sweep("ins_cobhi", sub_hi, ji, dfeat, clip_min=0.0)
            q.add_delta_sweep("ins_ext", sub, ji, ext_feat, clip_min=0.0)
        t1 = time.time()
        res = q.run(mdl.predict)
        predict_s = time.time() - t1

        ice_i = res["ins"] - res["ins"][:, :1]
        ice_c = res["carb"] - res["carb"][:, :1]
        r = dict(rmse=rmse(yte_s, res["test"]), fit_s=round(fit_s, 1),
                 predict_s=round(predict_s, 1), batch_rows=q.n_rows)
        r["insulin"] = M.summarise(ice_i, ref_ins, sign=-1, step_tol=1.0)
        r["carbs"] = M.summarise(ice_c, ref_carb, sign=+1, step_tol=1.0)
        r["insulin"].update(M.magnitude_band(ice_i, *t1d.P.insulin_reference_band(doses, h)))
        r["carbs"].update(M.magnitude_band(ice_c, *t1d.P.carb_reference_band(carbs, h)))
        if not light:
            r["insulin"].update(M.interaction(res["ins_cob0"] - res["ins_cob0"][:, :1],
                                              res["ins_cobhi"] - res["ins_cobhi"][:, :1], sign=-1))
            r["insulin"].update(M.extrapolation(res["ins_ext"] - res["ins_ext"][:, :1], sign=-1,
                                                in_range_effect=float(ice_i[:, -1].mean())))
        g = sub[:, gi]
        for lab, msk in (("cgm_lt100", g < 100), ("cgm_100_180", (g >= 100) & (g <= 180)),
                         ("cgm_gt180", g > 180)):
            if msk.sum() >= 15:
                r["insulin"][f"{lab}_effect"] = float(ice_i[msk][:, -1].mean())
                r["insulin"][f"{lab}_n"] = int(msk.sum())

        runs = [float(ice_i[:, -1].mean())]
        for s in extra_seeds:
            m2 = Z.build(name, int(s)).fit(Xtr, ytr)
            q2 = QueryBatch(); q2.add_delta_sweep("ins", sub, ji, dfeat, clip_min=0.0)
            e = q2.run(m2.predict)["ins"]
            runs.append(float((e - e[:, :1])[:, -1].mean()))
        for prm in perms:
            prm = list(prm)
            m3 = Z.build(name, seed).fit(Xtr[:, prm], ytr)
            q3 = QueryBatch(); q3.add_delta_sweep("ins", sub[:, prm], prm.index(ji), dfeat, clip_min=0.0)
            e = q3.run(m3.predict)["ins"]
            runs.append(float((e - e[:, :1])[:, -1].mean()))
        r["insulin"].update(M.robustness(runs))
        out["models"][name] = r
        print(f"  {pat.pid} h={h:3d} {name:13s} RMSE {r['rmse']:6.1f} | "
              f"ins eff {r['insulin']['effect']:+7.1f} (ref {r['insulin']['ref_effect']:+7.1f}) "
              f"sign {r['insulin']['sign_agreement']:.2f} mono {r['insulin']['mono_ok']:.2f} "
              f"monoviol {r['insulin']['mono_row_viol']:.2f} | carb eff {r['carbs']['effect']:+7.1f} "
              f"sign {r['carbs']['sign_agreement']:.2f} monoviol {r['carbs']['mono_row_viol']:.2f} "
              f"| {r['batch_rows']}r {r['predict_s']}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default="results/t1d.json")
    ap.add_argument("--models", nargs="+", default=["linear", "catboost"])
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--sources", nargs="*", default=list(t1d.DOCAS_SOURCES))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--horizons", nargs="+", type=int, default=[30, 60, 90])
    ap.add_argument("--n-ice", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra-seeds", nargs="*", type=int, default=[])
    ap.add_argument("--perms", action="store_true")
    ap.add_argument("--min-train", type=int, default=500)
    ap.add_argument("--light", action="store_true",
                    help="insulin and carb sweeps only, smaller test batch (for CPU-local models)")
    ap.add_argument("--test-cap", type=int, default=TEST_CAP)
    a = ap.parse_args()

    pats = a.patients or t1d.list_patients(a.root, a.sources or None)
    if a.limit:
        pats = pats[: a.limit]
    perms = ((2, 0, 1), (1, 2, 0)) if a.perms else ()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res = dict(task="t1d_metabonet", root=a.root, models=a.models, horizons=a.horizons,
               n_ice=a.n_ice, probe_max_u=PROBE_MAX_U, probe_max_g=PROBE_MAX_G,
               grid_n=GRID_N, light=a.light, patients={})
    t0 = time.time()
    for k, key in enumerate(pats, 1):
        print(f"[{k}/{len(pats)}] {key}", flush=True)
        for h in a.horizons:
            try:
                pat = t1d.load_patient(a.root, key, horizon_min=h)
            except Exception as e:
                print(f"  skip {key} h={h}: {type(e).__name__}: {e}", flush=True)
                continue
            if len(pat.y_train) < a.min_train or len(pat.y_test) < 50:
                print(f"  skip {key} h={h}: too few rows ({len(pat.y_train)}/{len(pat.y_test)})", flush=True)
                continue
            try:
                r = probe_patient(pat, a.models, a.n_ice, a.seed,
                                  extra_seeds=a.extra_seeds, perms=perms,
                                  light=a.light, test_cap=a.test_cap)
            except Exception as e:
                print(f"  FAIL {key} h={h}: {type(e).__name__}: {e}", flush=True)
                continue
            res["patients"].setdefault(key, {})[str(h)] = r
            res["api_usage"] = Z.usage_report()
            json.dump(res, open(a.out, "w"), indent=1)
    res["wall_s"] = round(time.time() - t0, 1)
    res["api_usage"] = Z.usage_report()
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"done in {res['wall_s']}s -> {a.out}")
    print("usage:", json.dumps(res["api_usage"]))


if __name__ == "__main__":
    main()
