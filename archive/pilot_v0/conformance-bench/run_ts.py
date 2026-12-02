"""Conformance of forecasting foundation models on the T1D task (Chronos-2).

The model gets CGM history plus past and future covariates; the what-if is a
bolus (or meal) delivered now, which changes the future covariate path.

  python run_ts.py --patients OhioT1DM|570 ... --n-ice 60 --out results/ts.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from conformance import metrics as M
from tasks import t1d, ts_glucose as T

DEFAULT_ROOT = "/mnt/user-data/uploads/Documents/MEAL-JEPA/datasets/metabonet_full"
DOSES = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
CARBS = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default="results/ts.json")
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--lookback", type=int, default=96)     # 8 h of 5-min samples
    ap.add_argument("--n-ice", type=int, default=60)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--model", default="amazon/chronos-2")
    a = ap.parse_args()

    pats = a.patients or t1d.list_patients(a.root)[: a.limit]
    h_steps = a.horizon // t1d.STEP_MIN
    mdl = T.Chronos2(a.model)
    res = dict(task="t1d_timeseries", model=a.model, horizon_min=a.horizon,
               lookback=a.lookback, doses_u=list(DOSES), carbs_g=list(CARBS),
               patients={})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    for k, key in enumerate(pats, 1):
        t0 = time.time()
        try:
            s = T.load_series(a.root, key)
        except Exception as e:
            print(f"[{k}/{len(pats)}] skip {key}: {type(e).__name__}", flush=True)
            continue
        idx = T.context_indices(s, a.horizon, max(a.n_ice, a.n_test), a.lookback)
        if len(idx) < 20:
            print(f"[{k}/{len(pats)}] skip {key}: too few contexts", flush=True)
            continue
        te_idx = idx[: a.n_test]
        ice_idx = idx[: a.n_ice]

        # accuracy on the same horizon, as a change from the current CGM
        base_in = [T.build_input(s, int(i), a.horizon, a.lookback) for i in te_idx]
        base = mdl.predict(base_in, h_steps, a.batch_size)
        pred_d = base - s.cgm[te_idx]
        true_d = s.cgm[te_idx + h_steps] - s.cgm[te_idx]
        rmse = float(np.sqrt(np.mean((pred_d - true_d) ** 2)))

        # ICE sweeps
        ins_rows = [T.build_input(s, int(i), a.horizon, a.lookback, extra_bolus_u=float(u))
                    for i in ice_idx for u in DOSES]
        ins = mdl.predict(ins_rows, h_steps, a.batch_size).reshape(len(ice_idx), len(DOSES))
        ins = ins - ins[:, :1]
        carb_rows = [T.build_input(s, int(i), a.horizon, a.lookback, extra_carb_g=float(c))
                     for i in ice_idx for c in CARBS]
        carb = mdl.predict(carb_rows, h_steps, a.batch_size).reshape(len(ice_idx), len(CARBS))
        carb = carb - carb[:, :1]

        ref_i = t1d.insulin_ref(np.array(DOSES), a.horizon, s.tdd_u)
        ref_c = t1d.carb_ref(np.array(CARBS), a.horizon)
        r = dict(rmse=rmse, tdd_u=s.tdd_u, n_ice=len(ice_idx), n_test=len(te_idx),
                 insulin=M.summarise(ins, ref_i, sign=-1, step_tol=1.0),
                 carbs=M.summarise(carb, ref_c, sign=+1, step_tol=1.0))
        r["insulin"].update(M.magnitude_band(ins, *t1d.P.insulin_reference_band(np.array(DOSES), a.horizon)))
        r["carbs"].update(M.magnitude_band(carb, *t1d.P.carb_reference_band(np.array(CARBS), a.horizon)))
        r["wall_s"] = round(time.time() - t0, 1)
        res["patients"][key] = r
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"[{k}/{len(pats)}] {key:14s} RMSE {rmse:6.1f} | ins eff {r['insulin']['effect']:+6.1f} "
              f"(ref {r['insulin']['ref_effect']:+7.1f}) sign {r['insulin']['sign_agreement']:.2f} "
              f"mono {r['insulin']['mono_ok']:.2f} monoviol {r['insulin']['mono_row_viol']:.2f} | "
              f"carb eff {r['carbs']['effect']:+6.1f} sign {r['carbs']['sign_agreement']:.2f} "
              f"monoviol {r['carbs']['mono_row_viol']:.2f} ({r['wall_s']}s)", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
