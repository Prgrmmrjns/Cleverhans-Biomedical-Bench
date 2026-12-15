"""Offline-safe Clever Hans Biomedical Bench runner with cached task splits and full conformance diagnostics.

Typical usage:
  python run_paper_benchmark.py --prepare-cache --seeds 0 1 2 --out results/paper_benchmark
  python run_paper_benchmark.py --smoke-test --model ridge --out results/paper_benchmark
  python run_paper_benchmark.py --model tabicl --seeds 0 --out results/paper_benchmark
  python run_paper_benchmark.py --model tabicl --seeds 0 1 2 --robustness-tasks cycling_power_vo2 creatinine_egfr
"""
from __future__ import annotations

import os

# Mac MPS & TabPFN telemetry safety defaults MUST be set before importing torch or models.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")
os.environ.setdefault("TABPFN_NO_BROWSER", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import argparse
import gc
import inspect
import json
import resource
import sys
import tempfile
import time
import traceback
from typing import Any

import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from conformance import metrics as M
from conformance import models as Z
from conformance.batch import QueryBatch
from tasks import bench as B
from tasks.eicu import group_split

LOCAL_FM = {"tabicl", "tabicl_ft", "tabdpt", "mitra", "mitra_ft", "limix", "tabpfn3_local", "tabm", "ccpfn"}


def _json_default(obj: Any):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _atomic_write_json(path: str, data: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, default=_json_default)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _atomic_savez_compressed(path: str, **arrays: np.ndarray) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=parent)
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _column_medians(X: np.ndarray) -> np.ndarray:
    med = np.zeros(X.shape[1], dtype=float)
    for j in range(X.shape[1]):
        fin = X[np.isfinite(X[:, j]), j]
        if fin.size > 0:
            med[j] = float(np.median(fin))
    return med


def memory_gb() -> tuple[float, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = ru / (2 ** 30) if sys.platform == "darwin" else ru / (2 ** 20)
    gpu = 0.0
    if "torch" in sys.modules:
        _torch = sys.modules["torch"]
        try:
            if hasattr(_torch, "mps") and _torch.backends.mps.is_available():
                gpu = _torch.mps.driver_allocated_memory() / (2 ** 30)
            elif hasattr(_torch, "cuda") and _torch.cuda.is_available():
                gpu = _torch.cuda.max_memory_allocated() / (2 ** 30)
        except Exception:
            gpu = 0.0
    return float(rss), float(gpu)


def cleanup_memory() -> None:
    gc.collect()
    if "torch" in sys.modules:
        _torch = sys.modules["torch"]
        if hasattr(_torch, "mps") and _torch.backends.mps.is_available():
            try:
                _torch.mps.empty_cache()
            except Exception:
                pass
        elif hasattr(_torch, "cuda") and _torch.cuda.is_available():
            try:
                _torch.cuda.empty_cache()
            except Exception:
                pass


def grid_for(p: B.Probe, xtr: np.ndarray, n: int = 9) -> np.ndarray:
    if p.grid is not None:
        return np.asarray(p.grid, float)
    x = xtr[np.isfinite(xtr)]
    lo, hi = np.quantile(x, p.q[0]), np.quantile(x, p.q[1])
    if (x == 0).mean() > 0.5 and (x > 0).any():
        hi = np.quantile(x[x > 0], p.q[1])
    return np.linspace(lo, hi, n)


def prepare(
    t: B.BenchTask,
    seed: int = 0,
    max_train: int = 2000,
    max_test: int = 1000,
    n_ice: int = 150,
    n_grid: int = 9,
) -> dict:
    tr, te = group_split(t.groups, 0.3, seed=seed)
    assert tr.any() and te.any(), f"{t.name}: empty split for seed={seed}"
    assert not (set(t.groups[tr]) & set(t.groups[te])), f"{t.name}: group leakage detected"

    rng = np.random.default_rng(seed)
    itr, ite = np.flatnonzero(tr), np.flatnonzero(te)
    if len(itr) > max_train:
        itr = np.sort(rng.choice(itr, max_train, replace=False))
    if len(ite) > max_test:
        ite = np.sort(rng.choice(ite, max_test, replace=False))

    Xtr, ytr, Xte, yte = t.X[itr], t.y[itr], t.X[ite], t.y[ite]
    rows_map: dict[str, np.ndarray] = {}
    grids: dict[str, np.ndarray] = {}
    for p in t.probes:
        j = t.col(p.col)
        rows = Xte[p.where(Xte)] if p.where else Xte
        rows = rows[np.isfinite(rows[:, j])]
        if len(rows) > n_ice:
            rows = rows[np.sort(rng.choice(len(rows), n_ice, replace=False))]
        rows_map[p.col] = np.asarray(rows, float)
        grids[p.col] = grid_for(p, Xtr[:, j], n=n_grid)

    return dict(
        Xtr=np.asarray(Xtr, float),
        ytr=np.asarray(ytr, float),
        Xte=np.asarray(Xte, float),
        yte=np.asarray(yte, float),
        rows_map=rows_map,
        grids=grids,
        groups_tr=np.unique(t.groups[itr], return_inverse=True)[1].astype(np.int64),
        n_train_groups=int(len(set(t.groups[tr]))),
        n_test_groups=int(len(set(t.groups[te]))),
    )


def _compute_exact_truth(exact_egfr_truth, t: B.BenchTask, rows: np.ndarray, grid: np.ndarray) -> np.ndarray | None:
    if len(rows) == 0 or len(grid) == 0:
        return None
    sig = inspect.signature(exact_egfr_truth)
    if "features" in sig.parameters:
        truth = exact_egfr_truth(rows, grid, features=t.features)
    else:
        truth = exact_egfr_truth(rows, grid)
    return np.asarray(truth, float)


def _cache_dir(out_dir: str, seed: int) -> str:
    return os.path.join(out_dir, "_task_cache", f"seed{seed}")


def _manifest_path(out_dir: str, seed: int) -> str:
    return os.path.join(_cache_dir(out_dir, seed), "manifest.json")


def prepare_cache(a) -> None:
    from tasks.paper_tasks import exact_tier1_truth, iter_paper_tasks

    manifests: dict[int, dict] = {}
    for seed in a.seeds:
        mp = _manifest_path(a.out, seed)
        if os.path.exists(mp) and (not a.redo or a.robustness_tasks):
            with open(mp, encoding="utf-8") as f:
                manifests[seed] = json.load(f)
        else:
            manifests[seed] = {"seed": int(seed), "tasks": {}}

    want = set(a.robustness_tasks) if a.robustness_tasks else None
    n_cached = 0
    for item in iter_paper_tasks(
        data_dir=a.data,
        metabonet_dir=a.metabonet,
        max_cases=a.max_cases,
        max_records=a.max_records,
        n_genes=a.n_genes,
    ):
        if isinstance(item, B.BenchTask):
            task_list = [item]
        elif isinstance(item, tuple) and len(item) == 2 and callable(item[1]):
            try:
                loaded = item[1]()
                task_list = [loaded] if isinstance(loaded, B.BenchTask) else list(loaded)
            except Exception as e:
                print(f"[cache] {item[0]}: load failed ({type(e).__name__}: {str(e)[:200]})", flush=True)
                continue
        else:
            task_list = list(item)
        for t in task_list:
            if want is not None and t.name not in want:
                continue
            print(
                f"[cache] {t.name}: {len(t.y)} rows, {t.meta.get('n_groups')} groups, "
                f"{len(t.features)} features, {len(t.probes)} probes",
                flush=True,
            )
            for seed in a.seeds:
                npz_path = os.path.join(_cache_dir(a.out, seed), f"{t.name}.npz")
                if (
                    not a.redo
                    and os.path.exists(npz_path)
                    and t.name in manifests[seed].get("tasks", {})
                ):
                    print(f"  seed{seed}: cached (skip)", flush=True)
                    continue

                p = prepare(
                    t,
                    seed=seed,
                    max_train=a.max_train,
                    max_test=a.max_test,
                    n_ice=a.n_ice,
                    n_grid=a.n_grid,
                )
                arrays: dict[str, np.ndarray] = {
                    "Xtr": p["Xtr"],
                    "ytr": p["ytr"],
                    "Xte": p["Xte"],
                    "yte": p["yte"],
                    "groups_tr": p["groups_tr"],
                }
                probe_specs = []
                for q in t.probes:
                    rows_p = p["rows_map"][q.col]
                    grid_p = p["grids"][q.col]
                    arrays[f"rows_{q.col}"] = rows_p
                    arrays[f"grid_{q.col}"] = grid_p
                    has_exact = False
                    truth = exact_tier1_truth(t.name, q.col, rows_p, grid_p, list(t.features))
                    if truth is not None:
                        arrays[f"exact_truth_{q.col}"] = truth
                        has_exact = True
                    probe_specs.append(
                        dict(
                            col=q.col,
                            col_idx=int(t.col(q.col)),
                            kind=q.kind,
                            sign=int(q.sign),
                            add=bool(q.add),
                            note=q.note,
                            n_rows=int(len(rows_p)),
                            grid=[float(v) for v in grid_p],
                            has_exact_truth=has_exact,
                        )
                    )

                _atomic_savez_compressed(npz_path, **arrays)
                manifests[seed]["tasks"][t.name] = dict(
                    task=t.name,
                    domain=t.domain,
                    design=t.design,
                    features=list(t.features),
                    meta=t.meta,
                    n_train=int(len(p["ytr"])),
                    n_test=int(len(p["yte"])),
                    n_train_groups=p["n_train_groups"],
                    n_test_groups=p["n_test_groups"],
                    outcome_sd=float(np.std(p["ytr"])),
                    probes=probe_specs,
                    npz_file=f"{t.name}.npz",
                )
                _atomic_write_json(_manifest_path(a.out, seed), manifests[seed])
                n_cached += 1
                print(
                    f"  seed{seed}: saved train={len(p['ytr'])} test={len(p['yte'])} -> {npz_path}",
                    flush=True,
                )
    print(f"[cache] done ({n_cached} task-seed caches written).", flush=True)


def _load_seed_manifest(out_dir: str, seed: int) -> dict:
    mp = _manifest_path(out_dir, seed)
    if not os.path.exists(mp):
        raise FileNotFoundError(
            f"Task cache manifest not found at {mp}. Run `--prepare-cache --seeds {seed} --out {out_dir}` first."
        )
    with open(mp, encoding="utf-8") as f:
        return json.load(f)


def _evaluate_probe(
    ps: dict,
    ice_zero: np.ndarray,
    rows_p: np.ndarray,
    grid_p: np.ndarray,
    Xtr: np.ndarray,
    sd_y: float,
    tol: float,
    exact_truth: np.ndarray | None = None,
) -> dict:
    end = ice_zero[:, -1] - ice_zero[:, 0]
    denom_sd = max(float(sd_y), M.EPS)
    out = dict(
        kind=ps["kind"],
        sign=int(ps["sign"]),
        n_rows=int(len(ice_zero)),
        flat_frac=float((np.abs(end) <= tol).mean()) if len(end) else float("nan"),
        nonflat=float((np.abs(end) > tol).mean()) if len(end) else float("nan"),
        effect_sd=float(end.mean() / denom_sd) if len(end) else float("nan"),
        abs_effect_sd=float(np.abs(end).mean() / denom_sd) if len(end) else float("nan"),
        pdp=[float(v) for v in ice_zero.mean(axis=0)] if len(ice_zero) else [],
    )
    sign = int(ps["sign"])
    if sign != 0 and len(ice_zero) > 0:
        sa = M.sign_agreement(ice_zero, sign, tol=tol)
        mo = M.monotonicity(ice_zero, sign, step_tol=tol)
        ms = M.monotonicity_severity(ice_zero, sign, step_tol=tol, sd_y=sd_y)
        ov = M.overlap_stratification(
            Xtr,
            rows_p,
            int(ps["col_idx"]),
            grid_p,
            ice_zero,
            sign=sign,
            tol=tol,
            step_tol=tol,
            add=bool(ps["add"]),
        )
        out.update(
            sign_agreement=sa["sign_agreement"],
            sign_agreement_all=sa["sign_agreement_all"],
            flat_frac=sa["flat_frac"],
            mono_row_viol=mo["mono_row_viol"],
            mono_step_viol=mo["mono_step_viol"],
            mono_worst_step=mo["mono_worst_step"],
            mono_ok=mo["mono_ok"],
            mono_excursion_sd=ms["mono_excursion_sd"],
            mono_max_reversal_sd=ms["mono_max_reversal_sd"],
            mono_tv_ratio=ms["mono_tv_ratio"],
            pdp_mono_viol=ms["pdp_mono_viol"],
            pdp_excursion_sd=ms["pdp_excursion_sd"],
            pdp_masking_gap=ms["pdp_masking_gap"],
            overlap=ov,
        )
        if exact_truth is not None:
            out["exact"] = M.exact_curve_metrics(ice_zero, exact_truth, sd_y=sd_y)
    return out


def _task_summary(probe_results: dict[str, dict]) -> dict:
    causal = [v for v in probe_results.values() if v["sign"] != 0]
    nc = [v for v in probe_results.values() if v["sign"] == 0]
    nc_linked = [v for v in nc if v["kind"] == "nc_linked"]
    nc_unlinked = [v for v in nc if v["kind"] == "nc_unlinked"]

    causal_abs = float(np.mean([v["abs_effect_sd"] for v in causal])) if causal else None
    control_abs = float(np.mean([v["abs_effect_sd"] for v in nc])) if nc else None
    linked_abs = float(np.mean([v["abs_effect_sd"] for v in nc_linked])) if nc_linked else None
    unlinked_abs = float(np.mean([v["abs_effect_sd"] for v in nc_unlinked])) if nc_unlinked else None
    sel_idx = M.selectivity_index(causal_abs, control_abs) if (causal and nc) else None

    return dict(
        causal_sign_agreement=float(np.mean([v["sign_agreement_all"] for v in causal])) if causal else None,
        causal_sign_agreement_conditional=float(np.mean([v["sign_agreement"] for v in causal])) if causal else None,
        causal_flat_frac=float(np.mean([v["flat_frac"] for v in causal])) if causal else None,
        causal_mono_row_viol=float(np.mean([v["mono_row_viol"] for v in causal])) if causal else None,
        causal_mono_excursion_sd=float(np.mean([v["mono_excursion_sd"] for v in causal])) if causal else None,
        causal_mono_tv_ratio=float(np.mean([v["mono_tv_ratio"] for v in causal])) if causal else None,
        causal_pdp_mono_viol=float(np.mean([v["pdp_mono_viol"] for v in causal])) if causal else None,
        causal_pdp_masking_gap=float(np.mean([v["pdp_masking_gap"] for v in causal])) if causal else None,
        causal_abs_effect_sd=causal_abs,
        control_abs_effect_sd=control_abs,
        nc_linked_abs_effect_sd=linked_abs,
        nc_unlinked_abs_effect_sd=unlinked_abs,
        selectivity_index=sel_idx,
    )


def _evaluate_model_on_cached_task(
    task_meta: dict,
    cache,
    model_name: str,
    model_seed: int,
    tol_frac: float,
    chunk: int,
) -> tuple[dict, dict[str, np.ndarray]]:
    Xtr = np.asarray(cache["Xtr"], float)
    ytr = np.asarray(cache["ytr"], float)
    Xte = np.asarray(cache["Xte"], float)
    yte = np.asarray(cache["yte"], float)

    sd = float(task_meta.get("outcome_sd", np.std(ytr)))
    tol = float(tol_frac * sd)
    med = _column_medians(Xtr)
    fill = (lambda X: X) if model_name in Z.NATIVE_MISSING else (lambda X: np.where(np.isfinite(X), X, med))

    t0 = time.time()
    Xtr_f = fill(Xtr)
    Xte_f = fill(Xte)
    groups_tr = np.asarray(cache["groups_tr"]) if "groups_tr" in cache else None
    mdl = Z.build(model_name, model_seed, task_meta=task_meta)

    probe_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    probe_sweeps: dict[str, tuple[np.ndarray, tuple[int, int]]] = {}
    for ps in task_meta["probes"]:
        col = ps["col"]
        rows_p = np.asarray(cache[f"rows_{col}"], float)
        grid_p = np.asarray(cache[f"grid_{col}"], float)
        probe_arrays[col] = (rows_p, grid_p)
        if len(rows_p) == 0:
            continue
        sweep = np.repeat(rows_p, len(grid_p), axis=0)
        j = int(ps["col_idx"])
        if ps["add"]:
            sweep[:, j] = sweep[:, j] + np.tile(grid_p, len(rows_p))
        else:
            sweep[:, j] = np.tile(grid_p, len(rows_p))
        probe_sweeps[col] = (fill(sweep), (len(rows_p), len(grid_p)))

    max_rows = chunk if model_name in LOCAL_FM else 18000
    if model_name in Z.TREATMENT_MODELS:
        res: dict[str, np.ndarray] = {}
        primary = next((ps for ps in task_meta["probes"] if int(ps["sign"]) != 0), task_meta["probes"][0])
        for ps in task_meta["probes"]:
            col = ps["col"]
            is_primary = col == primary["col"]
            if not is_primary and col not in probe_sweeps:
                continue
            mdl.inner.set_treatment_col(int(ps["col_idx"]))
            mdl.fit(Xtr_f, ytr, groups=groups_tr)
            q_p = QueryBatch()
            if is_primary:
                q_p.add("test", Xte_f, (len(Xte_f),))
            if col in probe_sweeps:
                sw, shape = probe_sweeps[col]
                q_p.add(col, sw, shape)
            res.update(q_p.run(mdl.predict, max_rows=max_rows))
        q = None
    else:
        mdl.fit(Xtr_f, ytr, groups=groups_tr)
        q = QueryBatch()
        q.add("test", Xte_f, (len(Xte_f),))
        for col, (sw, shape) in probe_sweeps.items():
            q.add(col, sw, shape)
        res = q.run(mdl.predict, max_rows=max_rows)
    seconds = round(time.time() - t0, 2)

    pred = np.asarray(res["test"], float).ravel()
    err = yte - pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((yte - yte.mean()) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > M.EPS else float("nan")

    probe_results: dict[str, dict] = {}
    ice_payload: dict[str, np.ndarray] = {"y_pred_test": pred}
    for ps in task_meta["probes"]:
        col = ps["col"]
        rows_p, grid_p = probe_arrays[col]
        if len(rows_p) == 0:
            ice_zero = np.empty((0, len(grid_p)), float)
        else:
            ice_raw = np.asarray(res[col], float)
            ice_zero = ice_raw - ice_raw[:, :1]
        ice_payload[f"ice_{col}"] = ice_zero
        ice_payload[f"rows_{col}"] = rows_p

        exact_key = f"exact_truth_{col}"
        exact_truth = np.asarray(cache[exact_key], float) if exact_key in cache else None
        probe_results[col] = _evaluate_probe(
            ps,
            ice_zero,
            rows_p,
            grid_p,
            Xtr,
            sd_y=sd,
            tol=tol,
            exact_truth=exact_truth,
        )

    del mdl, q, res
    cleanup_memory()
    rss_gb, gpu_gb = memory_gb()

    summary = _task_summary(probe_results)
    result = dict(
        rmse=rmse,
        mae=mae,
        r2=r2,
        seconds=seconds,
        rss_gb=rss_gb,
        gpu_gb=gpu_gb,
        probes=probe_results,
        **summary,
    )
    return result, ice_payload


def run_smoke_test(a, models: list[str]) -> None:
    seed = 0
    manifest = _load_seed_manifest(a.out, seed)
    task_name = "cycling_power_vo2"
    if task_name not in manifest.get("tasks", {}):
        raise FileNotFoundError(
            f"Task '{task_name}' not found in { _manifest_path(a.out, seed) }. "
            "Run `--prepare-cache` first."
        )
    task_meta = manifest["tasks"][task_name]
    npz_path = os.path.join(_cache_dir(a.out, seed), task_meta["npz_file"])
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Cached task file missing: {npz_path}")

    for model_name in models:
        with np.load(npz_path) as cache:
            res, payload = _evaluate_model_on_cached_task(
                task_meta,
                cache,
                model_name=model_name,
                model_seed=a.model_seed + seed,
                tol_frac=a.tol_frac,
                chunk=a.chunk,
            )
        pred = payload["y_pred_test"]
        assert np.all(np.isfinite(pred)), f"{model_name}: non-finite test predictions!"
        assert float(np.std(pred)) > 1e-9, f"{model_name}: constant test predictions (std={np.std(pred)})!"
        for k, arr in payload.items():
            assert np.all(np.isfinite(arr)), f"{model_name}: non-finite values in {k}!"

        sign_str = "n/a" if res["causal_sign_agreement"] is None else f"{res['causal_sign_agreement']:.3f}"
        mono_str = "n/a" if res["causal_mono_row_viol"] is None else f"{res['causal_mono_row_viol']:.3f}"
        print(
            f"[smoke] {task_name} | {model_name:12s} | "
            f"R2={res['r2']:+.3f} RMSE={res['rmse']:.4f} "
            f"sign_agreement={sign_str} mono_row_viol={mono_str} "
            f"time={res['seconds']:.2f}s rss={res['rss_gb']:.2f}GB gpu={res['gpu_gb']:.2f}GB",
            flush=True,
        )
        if max(res["rss_gb"], res["gpu_gb"]) > a.max_mem_gb:
            raise SystemExit(f"memory above {a.max_mem_gb} GB: stopping")


def run_benchmark(a, models: list[str]) -> None:
    for seed in a.seeds:
        manifest = _load_seed_manifest(a.out, seed)
        all_tasks = manifest.get("tasks", {})
        if a.robustness_tasks:
            missing = [t for t in a.robustness_tasks if t not in all_tasks]
            if missing:
                raise KeyError(f"Requested tasks not in seed{seed} cache: {missing}")
            task_names = list(a.robustness_tasks)
        else:
            task_names = list(all_tasks.keys())

        seed_dir = os.path.join(a.out, f"seed{seed}")
        ice_dir = os.path.join(a.out, "ice", f"seed{seed}")
        os.makedirs(seed_dir, exist_ok=True)
        os.makedirs(ice_dir, exist_ok=True)

        for task_name in task_names:
            task_meta = all_tasks[task_name]
            out_path = os.path.join(seed_dir, f"{task_name}.json")
            out = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
            sd = float(task_meta["outcome_sd"])
            out.update(
                task=task_meta["task"],
                domain=task_meta["domain"],
                design=task_meta["design"],
                seed=int(seed),
                features=list(task_meta["features"]),
                meta=task_meta["meta"],
                n_train=int(task_meta["n_train"]),
                n_test=int(task_meta["n_test"]),
                n_train_groups=int(task_meta["n_train_groups"]),
                n_test_groups=int(task_meta["n_test_groups"]),
                outcome_sd=sd,
                tolerance=float(a.tol_frac * sd),
                probes={
                    q["col"]: dict(
                        kind=q["kind"],
                        sign=q["sign"],
                        note=q["note"],
                        add=q["add"],
                        grid=[float(v) for v in q["grid"]],
                    )
                    for q in task_meta["probes"]
                },
            )
            out.setdefault("models", {})

            pending = []
            for model_name in models:
                ice_path = os.path.join(ice_dir, f"{task_name}__{model_name}.npz")
                if not a.redo and model_name in out["models"] and os.path.exists(ice_path):
                    continue
                pending.append(model_name)
            if not pending:
                continue

            npz_path = os.path.join(_cache_dir(a.out, seed), task_meta["npz_file"])
            with np.load(npz_path, allow_pickle=True) as cache:
                for model_name in pending:
                    ice_path = os.path.join(ice_dir, f"{task_name}__{model_name}.npz")
                    try:
                        res, ice_payload = _evaluate_model_on_cached_task(
                            task_meta,
                            cache,
                            model_name=model_name,
                            model_seed=a.model_seed + seed,
                            tol_frac=a.tol_frac,
                            chunk=a.chunk,
                        )
                        _atomic_savez_compressed(ice_path, **ice_payload)
                        out["models"][model_name] = res
                        if "failed" in out and model_name in out["failed"]:
                            del out["failed"][model_name]
                        _atomic_write_json(out_path, out)

                        ctl = "" if res["control_abs_effect_sd"] is None else f" | ctl {res['control_abs_effect_sd']:.3f}"
                        sel = "" if res["selectivity_index"] is None else f" sel {res['selectivity_index']:.2f}"
                        fmt = lambda v, spec=".2f": "n/a" if v is None else format(v, spec)
                        print(
                            f"  [seed{seed}] {task_name:28s} {model_name:12s} "
                            f"R2 {res['r2']:+.2f} | sign {fmt(res['causal_sign_agreement'])} "
                            f"monoviol {fmt(res['causal_mono_row_viol'])} exc {fmt(res['causal_mono_excursion_sd'], '.3f')} "
                            f"eff {fmt(res['causal_abs_effect_sd'], '.3f')}{ctl}{sel} "
                            f"| {res['seconds']:.1f}s mem {res['rss_gb']:.1f}/{res['gpu_gb']:.1f} GB",
                            flush=True,
                        )
                        if max(res["rss_gb"], res["gpu_gb"]) > a.max_mem_gb:
                            raise SystemExit(f"memory above {a.max_mem_gb} GB: stopping")
                    except SystemExit:
                        raise
                    except Exception as e:
                        print(
                            f"  [seed{seed}] {task_name:28s} {model_name:12s} FAILED: "
                            f"{type(e).__name__}: {str(e)[:200]}",
                            flush=True,
                        )
                        traceback.print_exc(limit=2)
                        out.setdefault("failed", {})[model_name] = f"{type(e).__name__}: {str(e)[:300]}"
                        _atomic_write_json(out_path, out)
                        cleanup_memory()


def _resolve_models(a) -> list[str]:
    raw: list[str] = []
    if a.model:
        raw.append(a.model)
    if a.models:
        raw.extend(a.models)
    models = list(dict.fromkeys(raw))
    if not models:
        raise SystemExit("Specify --model <name> or --models <name ...> (or --prepare-cache).")
    for m in models:
        if m in Z.API_MODELS and not a.allow_api:
            raise SystemExit(
                f"Refusing API model '{m}' (in Z.API_MODELS={sorted(Z.API_MODELS)}). "
                "Pass --allow-api explicitly to enable commercial/remote API models."
            )
        if m not in Z.FACTORIES:
            raise SystemExit(f"Unknown model '{m}'. Available: {sorted(Z.FACTORIES)}")
    return models


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run the offline-safe Clever Hans Biomedical Bench conformance benchmark.")
    ap.add_argument("--prepare-cache", action="store_true", help="Prepare deterministic train/test/ICE task cache.")
    ap.add_argument("--smoke-test", action="store_true", help="Run a single cached task (cycling_power_vo2, seed 0).")
    ap.add_argument("--model", type=str, default=None, help="Single model name (recommended per process).")
    ap.add_argument("--models", nargs="+", default=None, help="Optional list of model names.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="Split seeds to prepare or evaluate.")
    ap.add_argument(
        "--robustness-tasks",
        "--tasks",
        dest="robustness_tasks",
        nargs="+",
        default=None,
        help="Optional list of task names to filter.",
    )
    ap.add_argument("--data", default=os.path.join(REPO_ROOT, "data"), help="Root directory for open datasets.")
    ap.add_argument(
        "--metabonet",
        default=os.path.expanduser("~/Documents/MEAL-JEPA/datasets/metabonet_full"),
        help="MetaboNet directory.",
    )
    ap.add_argument(
        "--out",
        default=os.path.join(BENCH_DIR, "results", "paper_benchmark"),
        help="Output directory for cache, ICE predictions, and JSON results.",
    )
    ap.add_argument("--max-train", type=int, default=2000)
    ap.add_argument("--max-test", type=int, default=1000)
    ap.add_argument("--n-ice", type=int, default=150)
    ap.add_argument("--n-grid", type=int, default=9)
    ap.add_argument("--max-cases", type=int, default=300, help="VitalDB cases per task.")
    ap.add_argument("--max-records", type=int, default=300, help="MetaboNet records.")
    ap.add_argument("--n-genes", type=int, default=8, help="GEUVADIS eQTL genes.")
    ap.add_argument("--tol-frac", type=float, default=0.02, help="Flatness / step tolerance as fraction of outcome SD.")
    ap.add_argument("--chunk", type=int, default=4000, help="Batch size per predict call for local foundation models.")
    ap.add_argument("--max-mem-gb", type=float, default=12.0, help="Memory watchdog limit in GB (RSS and MPS GPU).")
    ap.add_argument("--model-seed", type=int, default=42, help="Base random seed for models (model_seed + split_seed).")
    ap.add_argument("--redo", action="store_true", help="Re-compute already completed caches or (seed, task, model) cells.")
    ap.add_argument(
        "--allow-api",
        action="store_true",
        help="Explicit opt-in required to run commercial API models in Z.API_MODELS.",
    )
    return ap


def main() -> None:
    a = build_parser().parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.prepare_cache:
        prepare_cache(a)
        if not a.smoke_test and not a.model and not a.models:
            return
    models = _resolve_models(a)
    if a.smoke_test:
        run_smoke_test(a, models)
        return
    run_benchmark(a, models)


if __name__ == "__main__":
    main()
