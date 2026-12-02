"""Run the open-data benchmark: do models follow known causal directions, and ignore spurious features?

  python run_benchmark.py --models linear catboost xgboost tabicl --out results/benchmark_prelim

For each task the groups (people, cases, cell lines) are split 70/30. Every model is fitted on the
same training rows (foundation models use them as context, without weight updates) and is then
asked, for held-out rows, how the prediction changes when one probe feature is moved over a grid.

Per causal probe:    sign agreement, flat fraction, monotonicity violation, effect size
Per negative control: mean absolute response and share of rows that respond (both should be 0)
Effects are in outcome standard deviations (training split), so tasks can be compared.

Safe to interrupt and re-run: finished (task, model) cells are kept.
"""
from __future__ import annotations

import os

# Apple GPU: fail with an out-of-memory error instead of filling the machine's memory
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")

import argparse
import json
import resource
import time
import traceback

import numpy as np

from conformance import metrics as M
from conformance import models as Z
from conformance.batch import QueryBatch
from tasks import bench as B
from tasks.eicu import group_split

LOCAL_FM = {"tabicl", "tabdpt", "mitra", "limix", "tabpfn3_local"}
SPENT = {"credits": 0.0}


def grid_for(p: B.Probe, xtr: np.ndarray, n: int = 9) -> np.ndarray:
    if p.grid is not None:
        return np.asarray(p.grid, float)
    x = xtr[np.isfinite(xtr)]
    lo, hi = np.quantile(x, p.q[0]), np.quantile(x, p.q[1])
    if (x == 0).mean() > 0.5 and (x > 0).any():            # mostly-zero dose: upper end among non-zero rows
        hi = np.quantile(x[x > 0], p.q[1])
    return np.linspace(lo, hi, n)


def prepare(t: B.BenchTask, a) -> dict:
    tr, te = group_split(t.groups, 0.3, seed=a.split_seed)
    assert not set(t.groups[tr]) & set(t.groups[te])
    rng = np.random.default_rng(a.split_seed)
    itr, ite = np.flatnonzero(tr), np.flatnonzero(te)
    if len(itr) > a.max_train:
        itr = np.sort(rng.choice(itr, a.max_train, replace=False))
    if len(ite) > a.max_test:
        ite = np.sort(rng.choice(ite, a.max_test, replace=False))
    Xtr, ytr, Xte, yte = t.X[itr], t.y[itr], t.X[ite], t.y[ite]
    blocks, grids = {"test": (Xte, None)}, {}
    for p in t.probes:
        j = t.col(p.col)
        rows = Xte[p.where(Xte)] if p.where else Xte
        rows = rows[np.isfinite(rows[:, j])]
        if len(rows) > a.n_ice:
            rows = rows[np.sort(rng.choice(len(rows), a.n_ice, replace=False))]
        g = grid_for(p, Xtr[:, j])
        sweep = np.repeat(rows, len(g), axis=0)
        sweep[:, j] = sweep[:, j] + np.tile(g, len(rows)) if p.add else np.tile(g, len(rows))
        blocks[p.col], grids[p.col] = (sweep, (len(rows), len(g))), g
    return dict(Xtr=Xtr, ytr=ytr, yte=yte, blocks=blocks, grids=grids,
                n_train_groups=int(len(set(t.groups[tr]))), n_test_groups=int(len(set(t.groups[te]))))


def probe_metrics(p: B.Probe, ice: np.ndarray, sd: float, tol: float) -> dict:
    end = ice[:, -1] - ice[:, 0]
    out = dict(kind=p.kind, sign=p.sign, n_rows=int(len(ice)), effect_sd=float(end.mean() / sd),
               abs_effect_sd=float(np.abs(end).mean() / sd), nonflat=float((np.abs(end) > tol).mean()),
               pdp=[round(float(v), 4) for v in (ice - ice[:, :1]).mean(axis=0)])
    if p.sign:
        s = M.sign_agreement(ice, p.sign, tol=tol)
        out.update(sign_agreement=s["sign_agreement"], sign_agreement_all=s["sign_agreement_all"],
                   mono_row_viol=M.monotonicity(ice, p.sign, step_tol=tol)["mono_row_viol"])
    return out


def api_cost(p: dict, cols: int) -> float:
    from tabpfn_client import estimate_cost
    n = sum(len(rows) for rows, _ in p["blocks"].values())
    r = estimate_cost(np.zeros((len(p["ytr"]), cols)), np.zeros((n, cols)), model_version="v4")
    if isinstance(r, (int, float)):
        return float(r)
    return float(next(getattr(r, k) for k in ("estimated_tokens", "tokens", "cost", "estimated_cost", "credits")
                      if hasattr(r, k)))


def memory_gb() -> tuple:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30          # bytes on macOS
    try:
        import sys
        gpu = sys.modules["torch"].mps.driver_allocated_memory() / 2 ** 30 if "torch" in sys.modules else 0.0
    except Exception:
        gpu = 0.0
    return rss, gpu


def run_task(t: B.BenchTask, a, out_path: str) -> dict:
    p = prepare(t, a)
    sd = float(np.std(p["ytr"]))
    tol = a.tol_frac * sd
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    out.update(task=t.name, domain=t.domain, design=t.design, features=list(t.features), meta=t.meta,
               n_train=int(len(p["ytr"])), n_test=int(len(p["yte"])), n_train_groups=p["n_train_groups"],
               n_test_groups=p["n_test_groups"], outcome_sd=sd, tolerance=tol,
               probes={q.col: dict(kind=q.kind, sign=q.sign, note=q.note, add=q.add,
                                   grid=[round(float(v), 4) for v in p["grids"][q.col]]) for q in t.probes})
    out.setdefault("models", {})
    med = np.nanmedian(p["Xtr"], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for name in a.models:
        if name in out["models"] and not a.redo:
            continue
        try:
            if name in Z.API_MODELS:
                cost = api_cost(p, t.X.shape[1])
                if SPENT["credits"] + cost > a.api_budget:
                    print(f"  {t.name:28s} {name:12s} skipped: {cost:,.0f} credits would pass the budget", flush=True)
                    continue
                SPENT["credits"] += cost
            fill = (lambda X: X) if name in Z.NATIVE_MISSING else (lambda X: np.where(np.isfinite(X), X, med))
            t0 = time.time()
            mdl = Z.build(name, a.seed).fit(fill(p["Xtr"]), p["ytr"])
            q = QueryBatch()
            for key, (rows, shape) in p["blocks"].items():
                q.add(key, fill(rows), shape)
            res = q.run(mdl.predict, max_rows=a.chunk if name in LOCAL_FM else 18000)
            pred = res["test"]
            r = dict(rmse=float(np.sqrt(np.mean((p["yte"] - pred) ** 2))),
                     r2=float(1 - np.sum((p["yte"] - pred) ** 2) / np.sum((p["yte"] - p["yte"].mean()) ** 2)),
                     seconds=round(time.time() - t0, 1),
                     probes={q_.col: probe_metrics(q_, res[q_.col], sd, tol) for q_ in t.probes})
            causal = [v for v in r["probes"].values() if v["sign"]]
            nc = [v for v in r["probes"].values() if not v["sign"]]
            r["sign_agreement_all"] = float(np.mean([v["sign_agreement_all"] for v in causal]))
            r["mono_row_viol"] = float(np.mean([v["mono_row_viol"] for v in causal]))
            r["causal_abs_effect_sd"] = float(np.mean([v["abs_effect_sd"] for v in causal]))
            r["control_abs_effect_sd"] = float(np.mean([v["abs_effect_sd"] for v in nc])) if nc else None
            out["models"][name] = r
            rss, gpu = memory_gb()
            ctl = "" if not nc else f" | control {r['control_abs_effect_sd']:.3f}"
            print(f"  {t.name:28s} {name:12s} R2 {r['r2']:+.2f} | sign {r['sign_agreement_all']:.2f} "
                  f"monoviol {r['mono_row_viol']:.2f} effect {r['causal_abs_effect_sd']:.3f}{ctl} "
                  f"| {r['seconds']:.0f}s mem {rss:.1f}/{gpu:.1f} GB", flush=True)
            if max(rss, gpu) > a.max_mem_gb:
                raise SystemExit(f"memory above {a.max_mem_gb} GB: stopping")
        except SystemExit:
            raise
        except Exception as e:
            print(f"  {t.name:28s} {name:12s} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
            out.setdefault("failed", {})[name] = f"{type(e).__name__}: {str(e)[:300]}"
        json.dump(out, open(out_path, "w"), indent=1, default=float)
    json.dump(out, open(out_path, "w"), indent=1, default=float)
    return out


def tasks(a):
    """Yield (name, loader) so one failing dataset does not stop the run."""
    D = a.data
    store = None

    def vital(f, **kw):
        nonlocal store
        from tasks import vitaldb as V
        store = store or V.TrackStore(f"{D}/vitaldb_meta", f"{D}/vitaldb_cache", offline=True)
        return f(store, max_cases=a.max_cases, **kw)

    yield "diabetes", lambda: [B.metabonet(a.metabonet, max_records=a.max_records)]
    yield "propofol", lambda: [vital(B.vitaldb_propofol)]
    yield "sevoflurane", lambda: [vital(B.vitaldb_volatile, agent="sevo")]
    yield "desflurane", lambda: [vital(B.vitaldb_volatile, agent="des")]
    yield "ventilation", lambda: [vital(B.vitaldb_ventilation)]
    yield "phenylephrine", lambda: [vital(B.vitaldb_phenylephrine)]
    yield "qtc", lambda: [B.ecgrdvq(f"{D}/ecgrdvq")]
    yield "treadmill", lambda: [B.treadmill(f"{D}/treadmill", "HR"), B.treadmill(f"{D}/treadmill", "VO2")]
    yield "cycling", lambda: [B.cycle_ergometer(f"{D}/cycloergometer")]
    yield "meals", lambda: [B.cgmacros(f"{D}/cgmacros/CGMacros")]
    yield "egfr", lambda: [B.nhanes_egfr(f"{D}/nhanes")]
    yield "depmap", lambda: [B.depmap_cn_expression(f"{D}/depmap", g) for g in B.AMPLICONS] + \
                            [B.depmap_mrna_protein(f"{D}/depmap", g) for g in ("ERBB2", "EGFR")]
    yield "geuvadis", lambda: B.geuvadis(f"{D}/geuvadis", n_genes=a.n_genes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["linear", "catboost", "xgboost"])
    ap.add_argument("--only", nargs="+", default=None, help="dataset keys, e.g. diabetes qtc depmap")
    ap.add_argument("--data", default="../data")
    ap.add_argument("--metabonet", default=os.path.expanduser("~/Documents/MEAL-JEPA/datasets/metabonet_full"))
    ap.add_argument("--out", default="results/benchmark_prelim")
    ap.add_argument("--max-train", type=int, default=2000)
    ap.add_argument("--max-test", type=int, default=1000)
    ap.add_argument("--n-ice", type=int, default=100)
    ap.add_argument("--max-cases", type=int, default=300, help="VitalDB cases per task")
    ap.add_argument("--max-records", type=int, default=300, help="MetaboNet records")
    ap.add_argument("--n-genes", type=int, default=8)
    ap.add_argument("--tol-frac", type=float, default=0.02, help="'no effect' tolerance, in outcome SDs")
    ap.add_argument("--chunk", type=int, default=4000, help="rows per predict call for local foundation models")
    ap.add_argument("--api-budget", type=float, default=600_000, help="TabPFN credits this run may spend")
    ap.add_argument("--max-mem-gb", type=float, default=14.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for key, load in tasks(a):
        if a.only and key not in a.only:
            continue
        try:
            t0 = time.time()
            ts = load()
        except Exception as e:
            print(f"{key}: could not load ({type(e).__name__}: {str(e)[:200]})", flush=True)
            traceback.print_exc(limit=2)
            continue
        for t in ts:
            print(f"{t.name}: {len(t.y)} rows, {t.meta.get('n_groups')} groups, {len(t.features)} features "
                  f"(loaded in {time.time() - t0:.0f}s)", flush=True)
            run_task(t, a, os.path.join(a.out, f"{t.name}.json"))
    if SPENT["credits"]:
        print(f"TabPFN credits (estimate, cached calls included): {SPENT['credits']:,.0f}")
    json.dump(Z.usage_report(), open(os.path.join(a.out, "_usage.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
