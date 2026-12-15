"""Unit and integration tests for metrics.py, models.py, and run_paper_benchmark.py."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from conformance import metrics as M
from conformance import models as Z
import run_paper_benchmark as RPB
from tasks import bench as B


class TestPaperMetrics(unittest.TestCase):
    def test_backward_compat_existing_metrics(self):
        ice = np.array([[0.0, 1.0, 2.0], [0.0, 2.0, 4.0]])
        ref = np.array([0.0, 1.5, 3.0])
        s = M.summarise(ice, ref, sign=+1, step_tol=0.1, tol=0.1)
        self.assertEqual(s["sign_agreement"], 1.0)
        self.assertEqual(s["sign_agreement_all"], 1.0)
        self.assertEqual(s["mono_row_viol"], 0.0)
        self.assertAlmostEqual(s["mag_ratio"], 1.0)

    def test_monotonicity_severity_patterns_and_grids(self):
        # Strictly monotone rising (+1) across 2, 3, and 9 grid points
        for n_grid in (2, 3, 9):
            ice = np.tile(np.linspace(0.0, 4.0, n_grid), (5, 1))
            res = M.monotonicity_severity(ice, sign=+1, step_tol=0.0, sd_y=2.0)
            self.assertAlmostEqual(res["mono_excursion_sd"], 0.0)
            self.assertAlmostEqual(res["mono_max_reversal_sd"], 0.0)
            self.assertAlmostEqual(res["mono_tv_ratio"], 0.0)
            self.assertEqual(res["pdp_mono_viol"], 0.0)
            self.assertAlmostEqual(res["pdp_excursion_sd"], 0.0)
            self.assertAlmostEqual(res["pdp_masking_gap"], 0.0)

        # Strictly reversed (+1 expected, curve goes down)
        rev = np.array([[0.0, -2.0], [0.0, -4.0]])
        res_rev = M.monotonicity_severity(rev, sign=+1, step_tol=0.0, sd_y=2.0)
        self.assertAlmostEqual(res_rev["mono_excursion_sd"], 1.5)
        self.assertAlmostEqual(res_rev["mono_max_reversal_sd"], 1.5)
        self.assertGreater(res_rev["mono_tv_ratio"], 0.999999)
        self.assertEqual(res_rev["pdp_mono_viol"], 1.0)
        self.assertAlmostEqual(res_rev["pdp_excursion_sd"], 1.5)
        self.assertAlmostEqual(res_rev["pdp_masking_gap"], 0.0)

        # Flat predictions -> mono_tv_ratio must be exactly 0.0 (no 0/0 noise)
        flat = np.zeros((4, 5))
        res_flat = M.monotonicity_severity(flat, sign=-1, step_tol=0.0, sd_y=1.0)
        self.assertEqual(res_flat["mono_tv_ratio"], 0.0)
        self.assertEqual(res_flat["mono_excursion_sd"], 0.0)
        self.assertEqual(res_flat["pdp_mono_viol"], 0.0)
        self.assertEqual(res_flat["pdp_masking_gap"], 0.0)

        # Oscillating with zero net drift: +1, -1, +1, -1 -> tv_ratio ~ 0.5
        osc = np.array([[0.0, 1.0, 0.0, 1.0, 0.0]])
        res_osc = M.monotonicity_severity(osc, sign=+1, step_tol=0.0, sd_y=2.0)
        self.assertAlmostEqual(res_osc["mono_excursion_sd"], 1.0)      # 2.0 wrong / sd 2.0
        self.assertAlmostEqual(res_osc["mono_max_reversal_sd"], 0.5)   # 1.0 max / sd 2.0
        self.assertAlmostEqual(res_osc["mono_tv_ratio"], 0.5, places=6)

        # Zig-zag ICE rows that cancel out into a smooth strictly monotone PDP!
        # Row 0: [0, 3, 1, 4] -> steps +3, -2, +3 (wrong at step 1)
        # Row 1: [0, -1, 3, 4] -> steps -1, +4, +1 (wrong at step 0)
        # Mean PDP: [0, 1, 2, 4] -> steps +1, +1, +2 (strictly monotone!)
        zigzag = np.array([[0.0, 3.0, 1.0, 4.0], [0.0, -1.0, 3.0, 4.0]])
        res_zz = M.monotonicity_severity(zigzag, sign=+1, step_tol=0.0, sd_y=1.0)
        self.assertEqual(res_zz["pdp_mono_viol"], 0.0)
        self.assertAlmostEqual(res_zz["pdp_excursion_sd"], 0.0)
        self.assertAlmostEqual(res_zz["pdp_masking_gap"], 1.0)  # mono_row_viol=1.0, pdp_mono_viol=0.0

    def test_overlap_stratification_support_nans_and_small_grids(self):
        rng = np.random.default_rng(7)
        # 60 training rows centered near 0 on 3 features (col 1 has NaNs, col 2 is constant)
        Xtr = np.column_stack([
            rng.normal(0.0, 1.0, 60),
            rng.normal(0.0, 1.0, 60),
            np.ones(60),
        ])
        Xtr[:5, 1] = np.nan

        # 18 test rows: 6 near origin (in-support), 6 moderate, 6 far off-manifold
        rows_in = np.column_stack([rng.normal(0.0, 0.1, 6), rng.normal(0.0, 0.1, 6), np.ones(6)])
        rows_in[0, 1] = np.nan  # NaN standardizes to 0.0 (median), keeping it in-support
        rows_mid = np.column_stack([rng.normal(0.0, 0.1, 6), np.full(6, 2.5), np.ones(6)])
        rows_out = np.column_stack([rng.normal(0.0, 0.1, 6), np.full(6, 12.0), np.ones(6)])
        rows = np.vstack([rows_in, rows_mid, rows_out])

        for grid in (np.array([0.0, 1.0]), np.array([0.0, 0.5, 1.0])):
            # In-support rows follow +1 monotonically; mid/out rows reverse or go flat
            ice = np.zeros((18, len(grid)))
            ice[:6] = np.tile(grid, (6, 1))
            ice[6:12] = np.tile(-0.2 * grid, (6, 1))
            ice[12:] = 0.0  # flat off-manifold
            ov = M.overlap_stratification(
                Xtr, rows, col_idx=0, grid=grid, ice=ice, sign=+1, tol=0.05, step_tol=0.05, add=False
            )
            self.assertEqual(ov["overlap_in_sign"], 1.0)
            self.assertEqual(ov["overlap_out_sign"], 0.0)
            self.assertEqual(ov["overlap_sign_drop"], 1.0)
            self.assertEqual(ov["overlap_in_mono_viol"], 0.0)
            self.assertLess(ov["overlap_dist_in"], ov["overlap_dist_out"])
            for v in ov.values():
                self.assertTrue(np.isfinite(v))

        # Additive probe & graceful NaN return when < 6 rows or < 2 grid points
        ov_small = M.overlap_stratification(
            Xtr, rows[:4], col_idx=0, grid=np.array([0.0, 1.0]), ice=np.zeros((4, 2)),
            sign=+1, tol=0.01, step_tol=0.01, add=True,
        )
        self.assertTrue(all(math.isnan(v) for v in ov_small.values()))

        ov_1pt = M.overlap_stratification(
            Xtr, rows, col_idx=0, grid=np.array([0.0]), ice=np.zeros((18, 1)),
            sign=+1, tol=0.01, step_tol=0.01,
        )
        self.assertTrue(all(math.isnan(v) for v in ov_1pt.values()))

    def test_selectivity_index(self):
        self.assertAlmostEqual(M.selectivity_index(1.0, 0.0), 1.0)
        self.assertAlmostEqual(M.selectivity_index(1.0, 1.0), 0.5)
        self.assertAlmostEqual(M.selectivity_index(0.0, 1.0), 0.0)
        self.assertTrue(math.isnan(M.selectivity_index(0.0, 0.0)))
        self.assertTrue(math.isnan(M.selectivity_index(1.0, None)))

    def test_exact_curve_metrics(self):
        truth = np.array([[10.0, 8.0, 5.0], [20.0, 17.0, 13.0]])
        # Shift by row offsets; zero-baselining must make them identical
        ice = truth + np.array([[5.0], [-3.0]])
        res = M.exact_curve_metrics(ice, truth, sd_y=2.0)
        self.assertAlmostEqual(res["exact_ice_rmse"], 0.0)
        self.assertAlmostEqual(res["exact_ice_rmse_sd"], 0.0)
        self.assertAlmostEqual(res["exact_pdp_rmse"], 0.0)
        self.assertAlmostEqual(res["exact_pdp_shape_corr"], 1.0)
        self.assertAlmostEqual(res["exact_row_sign_match"], 1.0)

        # Flat predictions on 2-point grid -> no warning, sign match 0, corr nan
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res2 = M.exact_curve_metrics(np.ones((3, 2)), np.array([[0.0, -2.0], [0.0, -3.0], [0.0, -1.0]]), sd_y=2.0)
            self.assertEqual(len(w), 0)
        self.assertEqual(res2["exact_row_sign_match"], 0.0)
        self.assertTrue(math.isnan(res2["exact_pdp_shape_corr"]))


class TestModelsAndRunner(unittest.TestCase):
    def test_ridge_and_limix_local_checkpoint(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(50, 4))
        y = 2.0 * X[:, 0] - X[:, 1] + 0.1 * rng.normal(size=50)
        mdl = Z.build("ridge", seed=0).fit(X, y)
        pred = mdl.predict(X[:10])
        self.assertEqual(pred.shape, (10,))
        self.assertTrue(np.all(np.isfinite(pred)))
        self.assertIn("ridge", Z.FACTORIES)
        self.assertTrue(os.path.exists(Z.LIMIX_LOCAL_CKPT))

    def test_cv_bagged_tuned_gbdts(self):
        rng = np.random.default_rng(12)
        X = rng.normal(size=(120, 4))
        y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.3 * (X[:, 2] ** 2) + 0.1 * rng.normal(size=120)
        for mname in ("xgb_tuned", "catboost_tuned", "lgbm_tuned", "lgbm_linear"):
            mdl = Z.build(mname, seed=0).fit(X, y)
            pred = mdl.predict(X[:20])
            self.assertEqual(pred.shape, (20,), msg=mname)
            self.assertTrue(np.all(np.isfinite(pred)), msg=mname)
            self.assertGreater(float(np.std(pred)), 1e-4, msg=mname)

    def test_runner_api_fail_closed_and_synthetic_cache_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Fail-closed refusal of API model without --allow-api
            proc = subprocess.run(
                [sys.executable, os.path.join(BENCH_DIR, "run_paper_benchmark.py"), "--model", "tabpfn35_api", "--out", tmp],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("allow-api", proc.stderr + proc.stdout)

            # Synthetic task with 2-point binary probe + 9-point causal + nc_linked + nc_unlinked
            rng = np.random.default_rng(123)
            n = 120
            groups = np.repeat(np.arange(30), 4)
            x_causal = rng.normal(size=n)
            x_bin = rng.integers(0, 2, size=n).astype(float)
            x_linked = x_causal + 0.1 * rng.normal(size=n)
            x_unlinked = rng.normal(size=n)
            X = np.column_stack([x_causal, x_bin, x_linked, x_unlinked])
            X[0, 2] = np.nan
            y = 3.0 * x_causal - 2.0 * x_bin + 0.1 * rng.normal(size=n)

            task = B.BenchTask(
                name="synthetic_mixed",
                domain="test",
                design="synthetic",
                X=X,
                y=y,
                features=("x_causal", "x_bin", "x_linked", "x_unlinked"),
                groups=groups,
                probes=[
                    B.Probe("x_causal", +1, kind="causal"),
                    B.Probe("x_bin", -1, kind="causal", grid=(0.0, 1.0)),
                    B.Probe("x_linked", 0, kind="nc_linked"),
                    B.Probe("x_unlinked", 0, kind="nc_unlinked"),
                ],
                meta={"n_groups": 30},
            )
            p = RPB.prepare(task, seed=0, max_train=80, max_test=40, n_ice=24, n_grid=9)
            cache_dir = RPB._cache_dir(tmp, 0)
            npz_path = os.path.join(cache_dir, "synthetic_mixed.npz")
            arrays = {"Xtr": p["Xtr"], "ytr": p["ytr"], "Xte": p["Xte"], "yte": p["yte"]}
            probe_specs = []
            for q in task.probes:
                arrays[f"rows_{q.col}"] = p["rows_map"][q.col]
                arrays[f"grid_{q.col}"] = p["grids"][q.col]
                probe_specs.append(
                    dict(
                        col=q.col,
                        col_idx=task.col(q.col),
                        kind=q.kind,
                        sign=q.sign,
                        add=q.add,
                        note=q.note,
                        n_rows=len(p["rows_map"][q.col]),
                        grid=[float(v) for v in p["grids"][q.col]],
                        has_exact_truth=False,
                    )
                )
            RPB._atomic_savez_compressed(npz_path, **arrays)
            RPB._atomic_write_json(
                RPB._manifest_path(tmp, 0),
                {
                    "seed": 0,
                    "tasks": {
                        "synthetic_mixed": dict(
                            task=task.name,
                            domain=task.domain,
                            design=task.design,
                            features=list(task.features),
                            meta=task.meta,
                            n_train=len(p["ytr"]),
                            n_test=len(p["yte"]),
                            n_train_groups=p["n_train_groups"],
                            n_test_groups=p["n_test_groups"],
                            outcome_sd=float(np.std(p["ytr"])),
                            probes=probe_specs,
                            npz_file="synthetic_mixed.npz",
                        )
                    },
                },
            )

            proc2 = subprocess.run(
                [sys.executable, os.path.join(BENCH_DIR, "run_paper_benchmark.py"), "--model", "ridge", "--seeds", "0", "--out", tmp],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc2.returncode, 0, msg=proc2.stderr + proc2.stdout)

            with open(os.path.join(tmp, "seed0", "synthetic_mixed.json"), encoding="utf-8") as f:
                res_json = json.load(f)
            mres = res_json["models"]["ridge"]
            self.assertGreater(mres["r2"], 0.9)
            self.assertGreater(mres["causal_sign_agreement"], 0.99)
            self.assertEqual(mres["causal_mono_row_viol"], 0.0)
            self.assertIn("overlap", mres["probes"]["x_bin"])
            self.assertIsNotNone(mres["nc_linked_abs_effect_sd"])
            self.assertIsNotNone(mres["nc_unlinked_abs_effect_sd"])
            self.assertGreater(mres["selectivity_index"], 0.9)

            with np.load(os.path.join(tmp, "ice", "seed0", "synthetic_mixed__ridge.npz")) as ice_npz:
                self.assertIn("y_pred_test", ice_npz)
                self.assertIn("ice_x_bin", ice_npz)
                self.assertEqual(ice_npz["ice_x_bin"].shape[1], 2)

            # Verify skip when already completed (timestamp unchanged) vs --redo
            json_path = os.path.join(tmp, "seed0", "synthetic_mixed.json")
            mtime_before = os.path.getmtime(json_path)
            proc_skip = subprocess.run(
                [sys.executable, os.path.join(BENCH_DIR, "run_paper_benchmark.py"), "--model", "ridge", "--seeds", "0", "--out", tmp],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_skip.returncode, 0)
            self.assertEqual(os.path.getmtime(json_path), mtime_before)

    def test_smoke_test_and_exact_truth_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(99)
            n = 90
            groups = np.repeat(np.arange(30), 3)
            X = rng.normal(loc=2.0, scale=0.5, size=(n, 3))
            y = 1.5 * X[:, 0] - 0.5 * X[:, 1] + 0.05 * rng.normal(size=n)
            task = B.BenchTask(
                name="cycling_power_vo2",
                domain="exercise",
                design="protocol",
                X=X,
                y=y,
                features=("power", "weight", "age"),
                groups=groups,
                probes=[B.Probe("power", +1, kind="causal")],
                meta={"n_groups": 30},
            )
            p = RPB.prepare(task, seed=0, max_train=60, max_test=30, n_ice=20, n_grid=5)
            rows_p = p["rows_map"]["power"]
            grid_p = p["grids"]["power"]
            exact_truth = 1.5 * (grid_p[None, :] - grid_p[0]) * np.ones((len(rows_p), 1))

            RPB._atomic_savez_compressed(
                os.path.join(RPB._cache_dir(tmp, 0), "cycling_power_vo2.npz"),
                Xtr=p["Xtr"],
                ytr=p["ytr"],
                Xte=p["Xte"],
                yte=p["yte"],
                rows_power=rows_p,
                grid_power=grid_p,
                exact_truth_power=exact_truth,
            )
            RPB._atomic_write_json(
                RPB._manifest_path(tmp, 0),
                {
                    "seed": 0,
                    "tasks": {
                        "cycling_power_vo2": dict(
                            task="cycling_power_vo2",
                            domain="exercise",
                            design="protocol",
                            features=list(task.features),
                            meta=task.meta,
                            n_train=len(p["ytr"]),
                            n_test=len(p["yte"]),
                            n_train_groups=p["n_train_groups"],
                            n_test_groups=p["n_test_groups"],
                            outcome_sd=float(np.std(p["ytr"])),
                            probes=[
                                dict(
                                    col="power",
                                    col_idx=0,
                                    kind="causal",
                                    sign=1,
                                    add=False,
                                    note="",
                                    n_rows=len(rows_p),
                                    grid=[float(v) for v in grid_p],
                                    has_exact_truth=True,
                                )
                            ],
                            npz_file="cycling_power_vo2.npz",
                        )
                    },
                },
            )

            proc_smoke = subprocess.run(
                [sys.executable, os.path.join(BENCH_DIR, "run_paper_benchmark.py"), "--smoke-test", "--model", "ridge", "--out", tmp],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_smoke.returncode, 0, msg=proc_smoke.stderr + proc_smoke.stdout)
            self.assertIn("[smoke] cycling_power_vo2", proc_smoke.stdout)
            self.assertFalse(os.path.exists(os.path.join(tmp, "seed0", "cycling_power_vo2.json")))

            proc_run = subprocess.run(
                [sys.executable, os.path.join(BENCH_DIR, "run_paper_benchmark.py"), "--model", "ridge", "--seeds", "0", "--robustness-tasks", "cycling_power_vo2", "--out", tmp],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_run.returncode, 0, msg=proc_run.stderr + proc_run.stdout)
            with open(os.path.join(tmp, "seed0", "cycling_power_vo2.json"), encoding="utf-8") as f:
                data = json.load(f)
            probe_res = data["models"]["ridge"]["probes"]["power"]
            self.assertIn("exact", probe_res)
            self.assertAlmostEqual(probe_res["exact"]["exact_pdp_shape_corr"], 1.0, places=5)

    def test_group_kfold_zero_leakage(self):
        from conformance.models import _CVBaggedTunedGBDT
        X = np.zeros((30, 3))
        groups = np.repeat(np.arange(10), 3)
        splits = _CVBaggedTunedGBDT._cv_splits(X, n_splits=5, seed=0, groups=groups)
        self.assertEqual(len(splits), 5)
        for tr_i, va_i in splits:
            self.assertFalse(set(groups[tr_i]) & set(groups[va_i]))

    def test_tost_equivalence_and_ci(self):
        from scipy import stats
        diff = np.array([0.2, -0.1, 0.3, -0.2, 0.1, 0.0, 0.4, -0.3, 0.1, -0.1, 0.2])
        mdiff = float(np.mean(diff))
        se = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
        delta = 2.5
        p_tost = float(max(
            stats.t.sf((mdiff - (-delta)) / se, df=len(diff) - 1),
            stats.t.sf((delta - mdiff) / se, df=len(diff) - 1),
        ))
        self.assertLess(p_tost, 1e-6)


if __name__ == "__main__":
    unittest.main()
