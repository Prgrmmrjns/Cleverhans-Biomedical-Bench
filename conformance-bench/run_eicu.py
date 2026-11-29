"""Run the eICU demo ICU tasks (pilot scale)."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from conformance import metrics as M
from conformance import models as Z
from conformance.batch import QueryBatch
from tasks import eicu as E

ROOT = "/home/user/data/eicu"


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def run_one(t: E.IcuTask, models, n_ice: int, seed: int, grid_hi: float, per_kg: bool) -> dict:
    tr, te = E.group_split(t.groups, 0.3, seed=0)
    Xtr, ytr, Xte, yte = t.X[tr], t.y[tr], t.X[te], t.y[te]
    rng = np.random.default_rng(0)
    sub = Xte[rng.choice(len(Xte), min(n_ice, len(Xte)), replace=False)]
    grid = np.linspace(0.0, grid_hi, 11)
    lo, hi = t.meta["band"]
    # reference curves: linear in dose, per 0.1 mcg/kg/min (pressor) or per U/hr
    unit = 0.1 if per_kg else 1.0
    ref_lo = np.asarray(grid) / unit * lo
    ref_hi = np.asarray(grid) / unit * hi
    ref = (ref_lo + ref_hi) / 2.0
    out = dict(task=t.name, features=list(t.feature_names), meta={k: v for k, v in t.meta.items()},
               n_train=int(len(ytr)), n_test=int(len(yte)), n_ice=int(len(sub)),
               grid=[round(float(v), 3) for v in grid],
               ref_mid=[round(float(v), 1) for v in ref], models={})
    for name in models:
        mdl = Z.build(name, seed).fit(Xtr, ytr)
        rows = np.repeat(sub, len(grid), axis=0)
        rows[:, t.probe_col] = np.tile(grid, len(sub))
        q = QueryBatch()
        q.add("test", Xte)
        q.add("ice", rows, (len(sub), len(grid)))
        res = q.run(mdl.predict)
        ice = res["ice"] - res["ice"][:, :1]
        r = dict(rmse=rmse(yte, res["test"]))
        r["probe"] = M.summarise(ice, ref, sign=t.probe_sign, step_tol=0.5)
        r["probe"].update(M.magnitude_band(ice, ref_lo, ref_hi))
        out["models"][name] = r
        print(f"  {t.name:22s} {name:13s} RMSE {r['rmse']:6.1f} | eff {r['probe']['effect']:+7.1f} "
              f"(band {min(ref_lo[-1], ref_hi[-1]):+.0f}..{max(ref_lo[-1], ref_hi[-1]):+.0f}) "
              f"sign {r['probe']['sign_agreement']:.2f} mono {r['probe']['mono_ok']:.2f} "
              f"in-band {r['probe']['mag_in_band']:.0f} monoviol {r['probe']['mono_row_viol']:.2f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["linear", "catboost", "xgboost", "tabpfn35_api"])
    ap.add_argument("--n-ice", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/eicu.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res = {}
    t1 = E.load_norepi_map(ROOT)
    res["norepi_map"] = run_one(t1, a.models, a.n_ice, a.seed, grid_hi=float(t1.meta["dose_p99"]), per_kg=True)
    t2 = E.load_insulin_glucose(ROOT)
    res["insulin_glucose"] = run_one(t2, a.models, a.n_ice, a.seed, grid_hi=min(float(t2.meta["dose_p99"]), 6.0), per_kg=False)
    res["api_usage"] = Z.usage_report()
    json.dump(res, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
