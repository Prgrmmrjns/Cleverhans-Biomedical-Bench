"""Aggregate result JSONs into the paper's tables and figures.

  python aggregate.py --t1d results/t1d_main.json --sim results/sim_main.json \
      --nhanes results/nhanes.json --eicu results/eicu.json --outdir results/figs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None

MODEL_ORDER = ["linear", "catboost", "xgboost", "tabpfn35_api", "tabicl", "tabdpt"]


def _mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def _boot_ci(xs, n=2000, seed=0):
    xs = np.asarray([x for x in xs if np.isfinite(x)], float)
    if len(xs) < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = rng.choice(xs, (n, len(xs)), replace=True).mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def summarise_t1d(path: str) -> dict:
    d = json.load(open(path))
    rows = {}
    for pid, hs in d["patients"].items():
        for h, cell in hs.items():
            for m, r in cell["models"].items():
                k = (m, h)
                rows.setdefault(k, []).append(dict(
                    pid=pid, rmse=r["rmse"],
                    ins_sign=r["insulin"]["sign_agreement"], ins_mono=r["insulin"]["mono_ok"],
                    ins_mono_viol=r["insulin"]["mono_row_viol"], ins_eff=r["insulin"]["effect"],
                    ins_band=r["insulin"].get("mag_in_band", float("nan")),
                    carb_sign=r["carbs"]["sign_agreement"], carb_mono=r["carbs"]["mono_ok"],
                    carb_mono_viol=r["carbs"]["mono_row_viol"],
                    inter_ok=r["insulin"].get("inter_sign_ok", float("nan")),
                    extrap=r["insulin"].get("extrap_verdict", "?"),
                    corr=cell["iob_cob_corr"]))
    out = {}
    for (m, h), rs in sorted(rows.items()):
        out[f"{m}@{h}"] = dict(
            n=len(rs),
            rmse=_mean([r["rmse"] for r in rs]),
            ins_sign=_mean([r["ins_sign"] for r in rs]),
            ins_sign_ci=_boot_ci([r["ins_sign"] for r in rs]),
            ins_mono=_mean([r["ins_mono"] for r in rs]),
            ins_mono_viol=_mean([r["ins_mono_viol"] for r in rs]),
            ins_in_band=_mean([r["ins_band"] for r in rs]),
            carb_sign=_mean([r["carb_sign"] for r in rs]),
            carb_mono=_mean([r["carb_mono"] for r in rs]),
            carb_mono_viol=_mean([r["carb_mono_viol"] for r in rs]),
            inter_ok=_mean([r["inter_ok"] for r in rs]),
            frac_patients_carb_wrong=float(np.mean([r["carb_sign"] < 0.5 for r in rs])),
            iob_cob_corr=_mean([r["corr"] for r in rs]),
        )
    return out


def summarise_sim(path: str) -> dict:
    d = json.load(open(path))
    by = {}
    for c in d["cells"]:
        if "models" not in c:
            continue
        for m, r in c["models"].items():
            by.setdefault((m, c["lam"]), []).append(dict(
                sign=r["insulin"]["sign_agreement"], mono=r["insulin"]["mono_ok"],
                eff=r["insulin"]["effect"], true=c["ref_true"][-1], rmse=r["rmse"],
                rowrmse=r["insulin"].get("row_rmse_vs_truth", float("nan")),
                corr=c["iob_cob_corr"]))
    out = {}
    for (m, lam), rs in sorted(by.items()):
        out[f"{m}@lam{lam:g}"] = dict(
            n=len(rs), sign=_mean([r["sign"] for r in rs]), sign_ci=_boot_ci([r["sign"] for r in rs]),
            mono=_mean([r["mono"] for r in rs]), rmse=_mean([r["rmse"] for r in rs]),
            effect=_mean([r["eff"] for r in rs]), true_effect=_mean([r["true"] for r in rs]),
            row_rmse_vs_truth=_mean([r["rowrmse"] for r in rs]),
            iob_cob_corr=_mean([r["corr"] for r in rs]))
    return out


# Tasks entering the accuracy-vs-plausibility analysis. The simulator is excluded
# (dropped from the study). Each value: model -> (rmse, sign_agreement, mono_ok).
PRIMARY_TASKS = ["t1d_insulin@60", "t1d_carbs@60", "eicu_norepi_map", "eicu_insulin_glucose",
                 "nhanes_egfr", "nhanes_bp", "vitaldb_propofol_ce_h5", "vitaldb_propofol_rate_h10",
                 "vitaldb_phenylephrine_h5"]


def collect_points(t1d: dict, nhanes: dict, eicu: dict) -> dict:
    pts: dict = {}
    for k, v in t1d.items():
        m, h = k.split("@")
        pts.setdefault(f"t1d_insulin@{h}", {})[m] = (v["rmse"], v["ins_sign"], v["ins_mono"])
        pts.setdefault(f"t1d_carbs@{h}", {})[m] = (v["rmse"], v["carb_sign"], v["carb_mono"])
    for key in ("egfr", "bp"):
        if key in nhanes:
            for m, r in nhanes[key]["models"].items():
                pts.setdefault(f"nhanes_{key}", {})[m] = (
                    r["rmse"], r["probe"]["sign_agreement"], r["probe"]["mono_ok"])
    for key in ("norepi_map", "insulin_glucose"):
        if key in eicu:
            for m, r in eicu[key]["models"].items():
                pts.setdefault(f"eicu_{key}", {})[m] = (
                    r["rmse"], r["probe"]["sign_agreement"], r["probe"]["mono_ok"])
    return pts


def _kendall(x, y) -> float:
    """Kendall tau-b (ties handled), NaN if either variable is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    try:
        from scipy.stats import kendalltau
        return float(kendalltau(x, y).statistic)
    except Exception:
        n = len(x)
        s = sum(np.sign(x[j] - x[i]) * np.sign(y[j] - y[i])
                for i in range(n) for j in range(i + 1, n))
        return float(s / (n * (n - 1) / 2))


def accuracy_vs_plausibility(pts: dict) -> dict:
    """Kendall tau per task between accuracy and each primary endpoint.

    Sign convention: accuracy = -RMSE, so tau > 0 means the more accurate models
    are also the more plausible ones. Both endpoints are oriented higher = better
    (sign_agreement; mono_ok = 1 - monotonicity violation rate). Only models present
    in every primary task enter, so the comparison is like-for-like across tasks.
    """
    common = set.intersection(*[set(pts[t]) for t in PRIMARY_TASKS if t in pts])
    models = sorted(common, key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)
    out = dict(models=models, tasks={})
    for t, d in sorted(pts.items()):
        ms = [m for m in models if m in d]
        acc = [-d[m][0] for m in ms]
        out["tasks"][t] = dict(
            n_models=len(ms),
            tau_sign=_kendall(acc, [d[m][1] for m in ms]),
            tau_mono=_kendall(acc, [d[m][2] for m in ms]),
            most_accurate=ms[int(np.argmax(acc))] if ms else None,
            values={m: dict(rmse=d[m][0], sign=d[m][1], mono_ok=d[m][2]) for m in ms})
    prim = [out["tasks"][t] for t in PRIMARY_TASKS if t in out["tasks"]]
    out["mean_over_primary"] = dict(
        tau_sign=_mean([p["tau_sign"] for p in prim]),
        tau_mono=_mean([p["tau_mono"] for p in prim]),
        n_tasks_sign=int(sum(np.isfinite(p["tau_sign"]) for p in prim)),
        n_tasks_mono=int(sum(np.isfinite(p["tau_mono"]) for p in prim)))
    return out


def fig_accuracy_vs_sign(pts: dict, outdir: str):
    """Accuracy against sign agreement, one panel per primary task."""
    if plt is None:
        return
    tasks = [t for t in PRIMARY_TASKS if t in pts]
    nc = min(3, len(tasks)); nr = int(np.ceil(len(tasks) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc, 3.0 * nr), squeeze=False)
    for ax in axes.ravel()[len(tasks):]:
        ax.set_visible(False)
    for ax, task in zip(axes.ravel(), tasks):
        colours = {"linear": "#555555", "catboost": "#d95f02", "xgboost": "#7570b3", "tabpfn35_api": "#1b6ac9"}
        for m, (rmse, sign, _) in pts[task].items():
            ax.scatter(rmse, sign, s=46, color=colours.get(m), label=MODEL_LABEL.get(m, m))
        ax.set_title(dict((k, l.replace("\n", " ")) for k, l, _ in HEAT_COLS).get(task, task), fontsize=9)
        ax.set_xlabel("RMSE (lower = better)", fontsize=8)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
    for row in axes:
        row[0].set_ylabel("sign agreement (higher = better)", fontsize=8)
    axes.ravel()[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(f"{outdir}/accuracy_vs_sign.png", dpi=160)
    plt.close(fig)


def fig_lambda(sim: dict, t1d: dict, outdir: str):
    if plt is None or not sim:
        return
    models, lams = [], []
    for k in sim:
        m, lam = k.split("@lam")
        models.append(m); lams.append(float(lam))
    models, lams = sorted(set(models)), sorted(set(lams))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for m in models:
        xs = [sim[f"{m}@lam{l:g}"]["iob_cob_corr"] for l in lams if f"{m}@lam{l:g}" in sim]
        ys = [sim[f"{m}@lam{l:g}"]["sign"] for l in lams if f"{m}@lam{l:g}" in sim]
        es = [sim[f"{m}@lam{l:g}"]["effect"] for l in lams if f"{m}@lam{l:g}" in sim]
        axes[0].plot(xs, ys, marker="o", label=m.replace("_api", ""))
        axes[1].plot(xs, es, marker="o", label=m.replace("_api", ""))
    tr = [v["iob_cob_corr"] for k, v in t1d.items() if k.endswith("@60")]
    if tr:
        for ax in axes:
            ax.axvline(float(np.nanmean(tr)), ls="--", c="k", lw=1)
            ax.annotate("real cohorts", (float(np.nanmean(tr)), ax.get_ylim()[0]), fontsize=7,
                        rotation=90, va="bottom", ha="right")
    axes[0].set_ylabel("sign agreement"); axes[1].set_ylabel("insulin effect (mg/dL)")
    for ax in axes:
        ax.set_xlabel("corr(insulin on board, carbs on board)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    xs_t = [sim[f"{models[0]}@lam{l:g}"]["iob_cob_corr"] for l in lams if f"{models[0]}@lam{l:g}" in sim]
    ys_t = [sim[f"{models[0]}@lam{l:g}"]["true_effect"] for l in lams if f"{models[0]}@lam{l:g}" in sim]
    axes[1].plot(xs_t, ys_t, ls=":", c="k", lw=2, label="true effect")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(f"{outdir}/conformance_vs_confounding.png", dpi=160)
    plt.close(fig)


# Figure 2 columns: (key, label, confirmatory?)
HEAT_COLS = [("nhanes_egfr", "eGFR\n(positive control)", False),
             ("t1d_insulin@60", "T1D\ninsulin", False), ("t1d_carbs@60", "T1D\ncarbohydrate", False),
             ("nhanes_bp", "Antihypertensive\n-> SBP", False),
             ("eicu_norepi_map", "ICU\nnorepinephrine", False), ("eicu_insulin_glucose", "ICU\nIV insulin", False),
             ("vitaldb_propofol_ce_h5", "Propofol Ce\n-> BIS", True),
             ("vitaldb_propofol_rate_h10", "Propofol rate\n-> BIS", True),
             ("vitaldb_phenylephrine_h5", "Phenylephrine\n-> MAP", True)]
MODEL_LABEL = {"linear": "Linear regression", "catboost": "CatBoost", "xgboost": "XGBoost",
               "tabpfn35_api": "TabPFN 3.5"}


def add_vitaldb(pts: dict, stats: dict) -> dict:
    for t in stats.get("primary_tasks", []):
        for m, r in stats[t]["models"].items():
            pts.setdefault(f"vitaldb_{t}", {})[m] = (r["rmse"], r["sign"], 1.0 - r["mono_viol"])
    return pts


def fig_heatmap(pts: dict, outdir: str, models=("linear", "catboost", "xgboost", "tabpfn35_api")):
    """Figure 2: sign agreement and monotonicity violation, models x tasks."""
    if plt is None:
        return
    cols = [c for c in HEAT_COLS if c[0] in pts]
    S = np.array([[pts[c[0]].get(m, (np.nan,) * 3)[1] for c in cols] for m in models])
    V = np.array([[1.0 - pts[c[0]].get(m, (np.nan,) * 3)[2] for c in cols] for m in models])
    fig, axes = plt.subplots(2, 1, figsize=(1.05 * len(cols) + 2.2, 5.6), sharex=True)
    for ax, A, title, cmap in ((axes[0], S, "Sign agreement (higher = better)", "RdBu"),
                               (axes[1], V, "Monotonicity violation (lower = better)", "RdBu_r")):
        im = ax.imshow(A, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                if np.isfinite(A[i, j]):
                    ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if abs(A[i, j] - 0.5) > 0.35 else "black")
        ax.set_yticks(range(len(models)), [MODEL_LABEL.get(m, m) for m in models], fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        n_pilot = sum(not c[2] for c in cols)
        if 0 < n_pilot < len(cols):
            ax.axvline(n_pilot - 0.5, color="k", lw=1.2)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    axes[1].set_xticks(range(len(cols)), [c[1] for c in cols], fontsize=7.5)
    n_pilot = sum(not c[2] for c in cols)
    axes[0].text((n_pilot - 1) / 2, -0.9, "exploratory (pilot)", ha="center", fontsize=8, style="italic")
    axes[0].text(n_pilot + (len(cols) - n_pilot - 1) / 2, -0.9, "confirmatory (VitalDB)", ha="center",
                 fontsize=8, style="italic")
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(f"{outdir}/fig2_heatmap.png", dpi=200)
    fig.savefig(f"{outdir}/fig2_heatmap.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1d", default="results/t1d_main.json")
    # The simulator was dropped from the study; pass --sim explicitly to summarise old runs.
    ap.add_argument("--sim", default="")
    ap.add_argument("--nhanes", default="results/nhanes.json")
    ap.add_argument("--eicu", default="results/eicu.json")
    ap.add_argument("--vitaldb", default="results/vitaldb_registered/stats.json")
    ap.add_argument("--outdir", default="results/figs")
    a = ap.parse_args()
    t1d = summarise_t1d(a.t1d) if os.path.exists(a.t1d) else {}
    sim = summarise_sim(a.sim) if a.sim and os.path.exists(a.sim) else {}
    nh = json.load(open(a.nhanes)) if os.path.exists(a.nhanes) else {}
    ei = json.load(open(a.eicu)) if os.path.exists(a.eicu) else {}
    pts = collect_points(t1d, nh, ei)
    if os.path.exists(a.vitaldb):
        pts = add_vitaldb(pts, json.load(open(a.vitaldb)))
    avp = accuracy_vs_plausibility(pts)
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(dict(t1d=t1d, sim=sim, accuracy_vs_plausibility=avp),
              open(f"{a.outdir}/summary.json", "w"), indent=1)

    if t1d:
        print("== T1D (per-participant means) ==")
        print(f"{'model@h':22s} {'n':>3s} {'RMSE':>6s} {'insSign':>8s} {'insMonoV':>9s} "
              f"{'inBand':>7s} {'carbSign':>9s} {'carbMonoV':>10s} {'interOK':>8s}")
        for k, v in t1d.items():
            print(f"{k:22s} {v['n']:3d} {v['rmse']:6.1f} {v['ins_sign']:8.2f} {v['ins_mono_viol']:9.2f} "
                  f"{v['ins_in_band']:7.2f} {v['carb_sign']:9.2f} {v['carb_mono_viol']:10.2f} "
                  f"{v['inter_ok']:8.2f}")
    if sim:
        print("\n== simglucose sweep (legacy, not in the study) ==")
        print(f"{'model@lambda':24s} {'n':>3s} {'r(IOB,COB)':>11s} {'effect':>8s} {'true':>7s} "
              f"{'sign':>6s} {'mono':>6s} {'RMSE':>6s}")
        for k, v in sim.items():
            print(f"{k:24s} {v['n']:3d} {v['iob_cob_corr']:11.2f} {v['effect']:8.1f} "
                  f"{v['true_effect']:7.1f} {v['sign']:6.2f} {v['mono']:6.2f} {v['rmse']:6.1f}")

    print("\n== Accuracy vs plausibility: Kendall tau-b, accuracy = -RMSE (tau > 0: more "
          "accurate models are more plausible) ==")
    print("models:", ", ".join(avp["models"]))
    print(f"{'task':24s} {'tau_sign':>9s} {'tau_mono':>9s}  most accurate")
    for t, r in avp["tasks"].items():
        star = "*" if t in PRIMARY_TASKS else " "
        print(f"{star}{t:23s} {r['tau_sign']:9.2f} {r['tau_mono']:9.2f}  {r['most_accurate']}")
    mp = avp["mean_over_primary"]
    print(f"mean over primary (*) tasks: tau_sign {mp['tau_sign']:+.2f} (n={mp['n_tasks_sign']}), "
          f"tau_mono {mp['tau_mono']:+.2f} (n={mp['n_tasks_mono']})")

    fig_accuracy_vs_sign(pts, a.outdir)
    fig_heatmap(pts, a.outdir)
    if sim:
        fig_lambda(sim, t1d, a.outdir)
    print("\nfigures ->", a.outdir)


if __name__ == "__main__":
    main()
