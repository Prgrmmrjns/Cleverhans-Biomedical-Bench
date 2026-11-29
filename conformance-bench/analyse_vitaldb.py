"""Pre-registered statistics for the VitalDB cells, from the per-row predictions.

  python analyse_vitaldb.py --res results/vitaldb_registered/vitaldb.json \
      --preds results/preds/vitaldb_registered --out results/vitaldb_registered/stats.json

- 95% bootstrap intervals (2,000 resamples) resampling patients, for RMSE (test rows),
  sign agreement and the monotonicity violation rate (ICE rows), registration 5.1.
- Kendall tau-b between accuracy (-RMSE) and each primary endpoint across models, per task,
  with an exact two-sided permutation p-value over all model-rank permutations (H2).
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from aggregate import _kendall

MODELS = ["linear", "catboost", "xgboost", "tabpfn35_api"]
PRIMARY = ["propofol_ce_h5", "propofol_rate_h10", "phenylephrine_h5"]
N_BOOT = 2000


def endpoints(ice_raw, sign, tol):
    ice = ice_raw - ice_raw[:, :1]
    end = ice[:, -1] - ice[:, 0]
    big = np.abs(end) > tol
    right = (np.sign(end) == sign) & big
    viol = (np.diff(ice, axis=1) * sign < -tol).any(axis=1)
    return right, big, viol


def boot(groups, stat, seed=0):
    """Percentile interval of stat(index array), resampling whole patients."""
    uniq, inv = np.unique(groups, return_inverse=True)
    rows = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(uniq), len(uniq))
        vals.append(stat(np.concatenate([rows[i] for i in pick])))
    return [float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))]


def perm_p(acc, end):
    """Exact two-sided permutation p for Kendall tau over all orderings of the endpoint."""
    obs = _kendall(acc, end)
    if not np.isfinite(obs):
        return float("nan"), float("nan")
    taus = [_kendall(acc, list(p)) for p in itertools.permutations(end)]
    return obs, float(np.mean([abs(t) >= abs(obs) - 1e-12 for t in taus]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/vitaldb_registered/vitaldb.json")
    ap.add_argument("--preds", default="results/preds/vitaldb_registered")
    ap.add_argument("--out", default="results/vitaldb_registered/stats.json")
    a = ap.parse_args()
    res = json.load(open(a.res))
    out = {}
    for task, cell in res.items():
        if task == "api_usage":
            continue
        tol, sign = cell["tolerance"], (-1 if "propofol" in task else 1)
        out[task] = dict(models={})
        for m in MODELS:
            p = np.load(f"{a.preds}/{cell['task']}__{m}.npz")
            right, big, viol = endpoints(p["ice_raw"], sign, tol)
            err = (p["test_pred"] - p["y_test"]) ** 2
            r = dict(
                rmse=float(np.sqrt(err.mean())),
                rmse_ci=boot(p["groups_test"], lambda i: np.sqrt(err[i].mean())),
                sign=float(right.sum() / max(big.sum(), 1)),
                sign_ci=boot(p["groups_ice"], lambda i: right[i].sum() / max(big[i].sum(), 1)),
                mono_viol=float(viol.mean()),
                mono_viol_ci=boot(p["groups_ice"], lambda i: viol[i].mean()),
                n_ice_patients=int(len(np.unique(p["groups_ice"]))),
            )
            # consistency with the run's own summary
            assert abs(r["sign"] - cell["models"][m]["probe"]["sign_agreement"]) < 1e-9
            assert abs(r["mono_viol"] - cell["models"][m]["probe"]["mono_row_viol"]) < 1e-9
            out[task]["models"][m] = r
        acc = [-out[task]["models"][m]["rmse"] for m in MODELS]
        for k in ("sign", "mono_viol"):
            # orient both endpoints higher = better
            e = [out[task]["models"][m][k] * (1 if k == "sign" else -1) for m in MODELS]
            tau, pv = perm_p(acc, e)
            out[task][f"tau_{k}"], out[task][f"p_{k}"] = tau, pv
    out["primary_tasks"] = PRIMARY
    json.dump(out, open(a.out, "w"), indent=1)
    for task in [t for t in out if t != "primary_tasks"]:
        c = out[task]
        star = "*" if task in PRIMARY else " "
        print(f"{star}{task}: tau sign {c['tau_sign']:+.2f} (p {c['p_sign']:.2f}), "
              f"tau mono {c['tau_mono_viol']:+.2f} (p {c['p_mono_viol']:.2f})")
        for m, r in c["models"].items():
            print(f"   {m:13s} RMSE {r['rmse']:.2f} [{r['rmse_ci'][0]:.2f}, {r['rmse_ci'][1]:.2f}]  "
                  f"sign {r['sign']:.2f} [{r['sign_ci'][0]:.2f}, {r['sign_ci'][1]:.2f}]  "
                  f"monoviol {r['mono_viol']:.2f} [{r['mono_viol_ci'][0]:.2f}, {r['mono_viol_ci'][1]:.2f}]"
                  f"  ({r['n_ice_patients']} pts)")
    print("->", a.out)


if __name__ == "__main__":
    main()
