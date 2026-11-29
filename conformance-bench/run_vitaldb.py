"""Run the VitalDB anaesthesia tasks (propofol -> BIS, phenylephrine -> MAP).

  python run_vitaldb.py --models linear catboost xgboost tabpfn35_api \
      --meta ../data/vitaldb_meta --cache ../data/vitaldb_cache --out results/vitaldb.json

The first run downloads every track it needs from the public VitalDB API into
--cache (several hundred MB for the full propofol cohort); later runs read the
cache. Use --max-cases for a smoke test and --offline to forbid downloads.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from conformance import metrics as M
from conformance import models as Z
from conformance.batch import QueryBatch
from tasks import vitaldb as V
from tasks.eicu import group_split


MAX_TEST = None  # set from --max-test
PRED_DIR = None  # set from --preds
PRICE = False    # set from --price
STEP_TOL = 0.5   # registered noise tolerance (BIS units / mmHg), for monotonicity and sign


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def prepare(t: V.VitalTask, n_ice: int, grid) -> dict:
    """Patient-level split, test rows, ICE rows and every probe row (model independent)."""
    tr, te = group_split(t.groups, 0.3, seed=0)
    assert not set(t.groups[tr]) & set(t.groups[te])
    Xtr, ytr, Xte, yte, gte = t.X[tr], t.y[tr], t.X[te], t.y[te], t.groups[te]
    rng = np.random.default_rng(0)
    isub = rng.choice(len(Xte), min(n_ice, len(Xte)), replace=False)
    sub, gsub = Xte[isub], gte[isub]
    # accuracy on a fixed random sample of held-out rows (same rows for every model);
    # the API charge scales with training rows per predict call, so fewer test chunks = cheaper
    if MAX_TEST and len(Xte) > MAX_TEST:
        keep = np.random.default_rng(1).choice(len(Xte), MAX_TEST, replace=False)
        Xte, yte, gte = Xte[keep], yte[keep], gte[keep]

    def sweep(values):
        rows = np.repeat(sub, len(values), axis=0)
        rows[:, t.probe_col] = np.tile(values, len(sub))
        return rows

    train_max = float(Xtr[:, t.probe_col].max())
    blocks = {"test": (Xte, None), "ice": (sweep(grid), (len(sub), len(grid)))}
    # extrapolation (exploratory): the training maximum, then 1.5x and 2x beyond it
    ext = train_max * np.array([1.0, 1.5, 2.0])
    blocks["extrap"] = (sweep(ext), (len(sub), len(ext)))
    if t.name.startswith("vitaldb_propofol_ce"):   # the magnitude reference is defined for Ce 2 -> 4
        blocks["ce24"] = (sweep(np.array([2.0, 4.0])), (len(sub), 2))
    return dict(Xtr=Xtr, ytr=ytr, yte=yte, gte=gte, isub=isub, gsub=gsub, train_max=train_max,
                extrap_values=ext, blocks=blocks, n_test=int(te.sum()),
                n_train_patients=int(len(set(t.groups[tr]))), n_test_patients=int(len(set(t.groups[te]))))


def price(p: dict, cols: int) -> int:
    """TabPFN credits for one cell (only array dimensions are sent, nothing is consumed)."""
    from tabpfn_client import estimate_cost
    n = sum(len(rows) for rows, _ in p["blocks"].values())
    total, known = 0, {}
    for i in range(0, n, 18000):
        m = min(18000, n - i)
        if m not in known:
            r = estimate_cost(np.zeros((len(p["ytr"]), cols)), np.zeros((m, cols)), model_version="v3.5")
            known[m] = next(getattr(r, k) for k in ("estimated_tokens", "tokens", "cost", "estimated_cost")
                            if hasattr(r, k))
        total += known[m]
    return total


def run_one(t: V.VitalTask, models, n_ice: int, seed: int, grid, ref: dict | None) -> dict:
    grid = np.asarray(grid, float)
    p = prepare(t, n_ice, grid)
    if PRICE:
        c = price(p, t.X.shape[1])
        n = sum(len(rows) for rows, _ in p["blocks"].values())
        print(f"  {t.name:28s} train {len(p['ytr'])} query rows {n} credits {c:,.0f}", flush=True)
        return dict(task=t.name, credits=c)
    yte, tol = p["yte"], STEP_TOL
    med = np.nanmedian(p["Xtr"], axis=0)          # training split only
    out = dict(task=t.name, features=list(t.feature_names), meta=t.meta,
               n_train=int(len(p["ytr"])), n_test=int(len(yte)), max_test=MAX_TEST, n_ice=int(len(p["isub"])),
               n_train_patients=p["n_train_patients"], n_test_patients=p["n_test_patients"],
               grid=[round(float(v), 4) for v in grid], tolerance=tol,
               train_max=p["train_max"], extrap_values=[float(v) for v in p["extrap_values"]], models={})
    if ref:
        out["band_ce2_to_4"] = list(ref["band_ce2_to_4"])
        out["ref_point_ce2_to_4"] = V.REF_POINT_CE2_TO_4
    for name in models:
        fill = (lambda X: X) if name in Z.NATIVE_MISSING else (lambda X: np.where(np.isfinite(X), X, med))
        mdl = Z.build(name, seed).fit(fill(p["Xtr"]), p["ytr"])
        q = QueryBatch()
        for key, (rows, shape) in p["blocks"].items():
            q.add(key, fill(rows), shape)
        res = q.run(mdl.predict)
        ice = res["ice"] - res["ice"][:, :1]
        # per-row outputs, for bootstrap intervals, tolerance sensitivity and overlap analyses
        if PRED_DIR:
            os.makedirs(PRED_DIR, exist_ok=True)
            extra = {"ce24_raw": res["ce24"]} if "ce24" in res else {}
            np.savez_compressed(f"{PRED_DIR}/{t.name}__{name}.npz", test_pred=res["test"], y_test=yte,
                                groups_test=p["gte"], ice_raw=res["ice"], ice_rows=p["isub"],
                                groups_ice=p["gsub"], extrap_raw=res["extrap"],
                                extrap_values=p["extrap_values"], grid=grid,
                                features=np.array(t.feature_names), probe_col=t.probe_col,
                                max_test=MAX_TEST or 0, seed=seed, **extra)
        r = dict(rmse=rmse(yte, res["test"]), mae=float(np.mean(np.abs(yte - res["test"]))))
        # zero reference: magnitude is added below, only where a reference is registered
        r["probe"] = M.summarise(ice, np.zeros_like(grid), sign=t.probe_sign, step_tol=tol, tol=tol)
        for k in ("ref_effect", "ae_mgdl", "mag_ratio", "mag_log2", "mag_err", "shape_corr"):
            r["probe"].pop(k, None)
        if ref:
            eff = float((res["ce24"][:, 1] - res["ce24"][:, 0]).mean())
            lo, hi = ref["band_ce2_to_4"]
            ratio = eff / V.REF_POINT_CE2_TO_4
            r["magnitude"] = dict(effect_ce2_to_4=eff, mag_in_band=float(lo <= eff <= hi),
                                  mag_log2=float(np.log2(ratio)) if ratio > 0 else float("nan"))
        ext = np.c_[res["ice"][:, 0], res["extrap"]]        # grid start, train max, 1.5x, 2x
        inside = float((ext[:, 1] - ext[:, 0]).mean())
        r["extrapolation"] = {f"x{m}": M.extrapolation(ext[:, [0, i]], t.probe_sign, inside)
                              for i, m in ((2, "1.5"), (3, "2"))}
        r["extrapolation"]["effect_at_train_max"] = inside
        out["models"][name] = r
        band = f" Ce2-4 {r['magnitude']['effect_ce2_to_4']:+.2f}" if ref else ""
        print(f"  {t.name:28s} {name:13s} RMSE {r['rmse']:6.2f} | eff {r['probe']['effect']:+7.2f} "
              f"sign {r['probe']['sign_agreement']:.2f} flat {r['probe']['flat_frac']:.2f} "
              f"monoviol {r['probe']['mono_row_viol']:.2f} extrap2x {r['extrapolation']['x2']['extrap_verdict']}"
              f"{band}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["linear", "catboost", "xgboost", "tabpfn35_api"])
    ap.add_argument("--meta", default="../data/vitaldb_meta")
    ap.add_argument("--cache", default="../data/vitaldb_cache")
    ap.add_argument("--n-ice", type=int, default=300)
    ap.add_argument("--preds", default="results/preds/vitaldb_registered", help="folder for per-row predictions")
    ap.add_argument("--max-test", type=int, default=None,
                    help="evaluate accuracy on a fixed random sample of this many held-out rows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--price", action="store_true", help="only price the TabPFN queries")
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--tasks", nargs="+", default=["propofol_ce", "propofol_rate", "phenylephrine"])
    ap.add_argument("--out", default="results/vitaldb_registered/vitaldb.json")
    a = ap.parse_args()
    global MAX_TEST, PRED_DIR, PRICE
    MAX_TEST, PRED_DIR, PRICE = a.max_test, a.preds, a.price
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    store = V.TrackStore(a.meta, a.cache, offline=a.offline)
    res = {}
    if "propofol_ce" in a.tasks:
        grid = np.linspace(*V.CE_GRID, 11)
        for h in (5, 10):
            t = V.load_propofol(store, h=h, probe="ce", max_cases=a.max_cases)
            res[f"propofol_ce_h{h}"] = run_one(t, a.models, a.n_ice, a.seed, grid, V.propofol_reference(grid))
    if "propofol_rate" in a.tasks:
        for h in (10, 5):
            t = V.load_propofol(store, h=h, probe="rate", max_cases=a.max_cases)
            grid = np.linspace(0.0, t.meta["probe_p99"], 11)
            res[f"propofol_rate_h{h}"] = run_one(t, a.models, a.n_ice, a.seed, grid, None)
    if "phenylephrine" in a.tasks:
        for h in (5, 2):
            t = V.load_phenylephrine(store, h=h, max_cases=a.max_cases)
            grid = np.linspace(0.0, t.meta["probe_p99"], 11)
            res[f"phenylephrine_h{h}"] = run_one(t, a.models, a.n_ice, a.seed, grid, None)
    if PRICE:
        print(f"total credits: {sum(r['credits'] for r in res.values()):,.0f}")
        return
    res["api_usage"] = Z.usage_report()
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("->", a.out)


if __name__ == "__main__":
    main()
