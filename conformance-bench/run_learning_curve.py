"""Learning-curve experiment across n_train in {500, 2000, 10000} on large Tier 2 & Tier 4a datasets.

Modes:
  .venv/bin/python conformance-bench/run_learning_curve.py cpu
  .venv-fm/bin/python conformance-bench/run_learning_curve.py fm

Writes deterministic results to:
  manuscript_bench/tables/learning_curve.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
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
from conformance.batch import QueryBatch
from run_paper_benchmark import LOCAL_FM, _column_medians, cleanup_memory, grid_for, memory_gb
from tasks.eicu import group_split
from tasks.paper_tasks import iter_paper_tasks

TABLES_DIR = REPO_ROOT / "manuscript_bench" / "tables"
LC_TASKS = ["treadmill_speed_hr", "treadmill_speed_vo2", "propofol_bis_h5", "ventilation_etco2_h5"]
N_SIZES = [500, 2000, 10000]
SEEDS = [0, 1, 2]


def _load_large_tasks(data_dir: str, metabonet_dir: str) -> dict:
    loaded = {}
    want_keys = {"treadmill", "propofol", "ventilation"}
    for key, loader_fn in iter_paper_tasks(data_dir=data_dir, metabonet_dir=metabonet_dir):
        if key not in want_keys:
            continue
        for t in loader_fn():
            if t.name in LC_TASKS:
                loaded[t.name] = t
    missing = [n for n in LC_TASKS if n not in loaded]
    if missing:
        raise RuntimeError(f"Missing learning-curve tasks: {missing}")
    return loaded


def _prepare_nested_splits(t, seed: int, max_test: int = 1000, n_ice: int = 150, n_grid: int = 9) -> dict:
    tr, te = group_split(t.groups, 0.3, seed=seed)
    rng = np.random.default_rng(seed)
    itr = rng.permutation(np.flatnonzero(tr))
    ite = np.flatnonzero(te)
    if len(ite) > max_test:
        ite = np.sort(rng.choice(ite, max_test, replace=False))

    Xte, yte = np.asarray(t.X[ite], float), np.asarray(t.y[ite], float)
    Xtr_full = np.asarray(t.X[tr], float)

    probe = next(p for p in t.probes if int(p.sign) != 0)
    j = t.col(probe.col)
    rows = Xte[probe.where(Xte)] if probe.where else Xte
    rows = rows[np.isfinite(rows[:, j])]
    if len(rows) > n_ice:
        rows = rows[np.sort(rng.choice(len(rows), n_ice, replace=False))]
    grid = grid_for(probe, Xtr_full[:, j], n=n_grid)

    train_subsets = {}
    for n_sz in N_SIZES:
        idx_sub = np.sort(itr[: min(n_sz, len(itr))])
        train_subsets[n_sz] = (
            np.asarray(t.X[idx_sub], float),
            np.asarray(t.y[idx_sub], float),
            np.asarray(t.groups[idx_sub]),
        )

    return dict(
        probe=probe,
        col_idx=int(j),
        rows=np.asarray(rows, float),
        grid=np.asarray(grid, float),
        Xte=Xte,
        yte=yte,
        train_subsets=train_subsets,
    )


def run_learning_curves(models_to_run: list[str], out_path: Path, max_mem_gb: float = 16.0, lc_cache: Path | None = None) -> dict:
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    existing.setdefault("meta", {
        "tasks": LC_TASKS,
        "sizes": N_SIZES,
        "seeds": SEEDS,
    })
    existing.setdefault("per_cell", {})
    existing.setdefault("summary", {})

    if lc_cache is not None and lc_cache.exists():
        import pickle
        with open(lc_cache, "rb") as f:
            tasks_map = pickle.load(f)
    else:
        tasks_map = _load_large_tasks(
            data_dir=str(REPO_ROOT / "data"),
            metabonet_dir=os.path.expanduser("~/Documents/MEAL-JEPA/datasets/metabonet_full"),
        )
        if lc_cache is not None:
            import pickle
            lc_cache.parent.mkdir(parents=True, exist_ok=True)
            with open(lc_cache, "wb") as f:
                pickle.dump(tasks_map, f)

    for tname in LC_TASKS:
        t = tasks_map[tname]
        existing["per_cell"].setdefault(tname, {})
        for seed in SEEDS:
            sp = _prepare_nested_splits(t, seed=seed)
            probe = sp["probe"]
            col_idx = sp["col_idx"]
            rows = sp["rows"]
            grid = sp["grid"]
            Xte = sp["Xte"]
            yte = sp["yte"]
            n_r, n_g = len(rows), len(grid)

            sw_base = np.repeat(rows, n_g, axis=0)
            if probe.add:
                sw_base[:, col_idx] = sw_base[:, col_idx] + np.tile(grid, n_r)
            else:
                sw_base[:, col_idx] = np.tile(grid, n_r)

            for n_sz in N_SIZES:
                Xtr, ytr, groups_tr = sp["train_subsets"][n_sz]
                sd_y = float(np.std(ytr))
                tol = float(0.02 * sd_y)
                med = _column_medians(Xtr)

                for mname in models_to_run:
                    cell_key = f"seed{seed}_n{n_sz}_{mname}"
                    prev = existing["per_cell"][tname].get(cell_key, {})
                    if prev.get("status") == "ok" and not getattr(run_learning_curves, "_redo", False):
                        continue

                    fill = (lambda Zarr: Zarr) if mname in Z.NATIVE_MISSING else (lambda Zarr: np.where(np.isfinite(Zarr), Zarr, med))
                    Xtr_f = fill(Xtr)
                    Xte_f = fill(Xte)
                    sw_f = fill(sw_base)

                    t0 = time.time()
                    try:
                        mdl = Z.build(mname, 42 + seed)
                        if mname in Z.TREATMENT_MODELS:
                            mdl.inner.set_treatment_col(col_idx)
                        mdl.fit(Xtr_f, ytr, groups=groups_tr)
                        max_rows = 2000 if mname in LOCAL_FM else 18000
                        q = QueryBatch()
                        q.add("test", Xte_f, (len(Xte_f),))
                        q.add("ice", sw_f, (n_r, n_g))
                        res = q.run(mdl.predict, max_rows=max_rows)
                        secs = round(time.time() - t0, 2)

                        pred = np.asarray(res["test"], float).ravel()
                        ss_tot = float(np.sum((yte - yte.mean()) ** 2))
                        r2 = float(1.0 - np.sum((yte - pred) ** 2) / max(ss_tot, M.EPS))

                        ice_raw = np.asarray(res["ice"], float)
                        ice0 = ice_raw - ice_raw[:, :1]
                        sa = M.sign_agreement(ice0, int(probe.sign), tol=tol)["sign_agreement_all"]
                        mo = M.monotonicity(ice0, int(probe.sign), step_tol=tol)["mono_row_viol"]
                        diffs = np.diff(ice0, axis=1)
                        osc = float(((diffs > tol).any(axis=1) & (diffs < -tol).any(axis=1)).mean())
                        smooth_shape = float(1.0 - osc)

                        del mdl, q, res
                        cleanup_memory()
                        rss_gb, gpu_gb = memory_gb()

                        rec = dict(
                            status="ok",
                            task=tname,
                            seed=seed,
                            n_train=int(len(ytr)),
                            model=mname,
                            r2=r2,
                            sign_agreement=sa,
                            smooth_shape=smooth_shape,
                            mono_row_viol=mo,
                            seconds=secs,
                            rss_gb=round(rss_gb, 3),
                            gpu_gb=round(gpu_gb, 3),
                        )
                        print(
                            f"[LC] {tname:22s} n={n_sz:5d} s{seed} {mname:14s} | "
                            f"R2={r2:+.3f} sign={sa:.3f} smooth={smooth_shape:.3f} mv={mo:.3f} ({secs:.1f}s)",
                            flush=True,
                        )
                        if max(rss_gb, gpu_gb) > max_mem_gb:
                            print(f"  warning: memory {rss_gb:.1f}/{gpu_gb:.1f} GB exceeded {max_mem_gb} GB", flush=True)
                    except Exception as e:
                        cleanup_memory()
                        rec = dict(
                            status="error",
                            task=tname,
                            seed=seed,
                            n_train=int(len(ytr)),
                            model=mname,
                            error=f"{type(e).__name__}: {str(e)[:200]}",
                        )
                        print(f"[LC] {tname:22s} n={n_sz:5d} s{seed} {mname:14s} FAILED: {rec['error']}", flush=True)
                        traceback.print_exc(limit=1)

                    existing["per_cell"][tname][cell_key] = rec
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    # Recompute aggregated summary across all available models
    all_models_seen = sorted({
        rec["model"]
        for tdict in existing["per_cell"].values()
        for rec in tdict.values()
        if rec.get("status") == "ok"
    })
    summary = {}
    for mname in all_models_seen:
        summary[mname] = {}
        for n_sz in N_SIZES:
            per_task_vals = []
            per_task_dict = {}
            for tname in LC_TASKS:
                recs_t = [
                    r for r in existing["per_cell"].get(tname, {}).values()
                    if r.get("model") == mname and r.get("n_train") == n_sz and r.get("status") == "ok"
                ]
                if len(recs_t) == len(SEEDS):
                    t_agg = {
                        "r2_mean": float(np.mean([r["r2"] for r in recs_t])),
                        "r2_sd": float(np.std([r["r2"] for r in recs_t], ddof=1)),
                        "sign_mean": float(np.mean([r["sign_agreement"] for r in recs_t])),
                        "smooth_mean": float(np.mean([r["smooth_shape"] for r in recs_t])),
                        "smooth_sd": float(np.std([r["smooth_shape"] for r in recs_t], ddof=1)),
                        "mv_mean": float(np.mean([r["mono_row_viol"] for r in recs_t])),
                        "seconds_mean": float(np.mean([r["seconds"] for r in recs_t])),
                    }
                    per_task_dict[tname] = t_agg
                    per_task_vals.append(t_agg)
            if len(per_task_vals) == len(LC_TASKS):
                summary[mname][str(n_sz)] = {
                    "n_tasks": len(LC_TASKS),
                    "macro_r2": float(np.mean([v["r2_mean"] for v in per_task_vals])),
                    "macro_sign": float(np.mean([v["sign_mean"] for v in per_task_vals])),
                    "macro_smooth": float(np.mean([v["smooth_mean"] for v in per_task_vals])),
                    "macro_mv": float(np.mean([v["mv_mean"] for v in per_task_vals])),
                    "mean_seconds": float(np.mean([v["seconds_mean"] for v in per_task_vals])),
                    "by_task": per_task_dict,
                }
    existing["summary"] = summary
    out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return existing


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="cpu", choices=("cpu", "fm", "custom"))
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--out", default=str(TABLES_DIR / "learning_curve.json"))
    ap.add_argument("--lc-cache", default=None)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    run_learning_curves._redo = bool(args.redo)
    out_file = Path(args.out)
    lc_c = Path(args.lc_cache) if args.lc_cache else None
    if args.models:
        run_learning_curves(args.models, out_file, max_mem_gb=64.0, lc_cache=lc_c)
    elif args.mode == "cpu":
        run_learning_curves(["xgb_tuned", "catboost_tuned", "lgbm_tuned", "lgbm_linear"], out_file, lc_cache=lc_c)
    elif args.mode == "fm":
        run_learning_curves(["tabm", "tabicl", "tabdpt", "tabpfn3_local", "ccpfn"], out_file, max_mem_gb=64.0, lc_cache=lc_c)
