"""Figure 1 (anaesthesia panels): probe curves for linear regression, CatBoost and TabPFN 3.5.

  python fig1_vitaldb.py --preds results/preds/vitaldb_registered --out results/figs/fig1_vitaldb
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tasks import vitaldb as V

PANELS = [("vitaldb_propofol_ce_h5", "Propofol Ce (µg/mL)", "BIS change at +5 min"),
          ("vitaldb_propofol_rate_h10", "Propofol rate (mg/kg/h)", "BIS change at +10 min"),
          ("vitaldb_phenylephrine_h5", "Phenylephrine (µg/min)", "MAP change at +5 min (mmHg)")]
MODELS = [("linear", "Linear regression", "#555555"), ("catboost", "CatBoost", "#d95f02"),
          ("tabpfn35_api", "TabPFN 3.5", "#1b6ac9")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/preds/vitaldb_registered")
    ap.add_argument("--out", default="results/figs/fig1_vitaldb")
    ap.add_argument("--n-curves", type=int, default=25)
    a = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    rng = np.random.default_rng(0)
    for ax, (task, xl, yl) in zip(axes, PANELS):
        for m, label, col in MODELS:
            p = np.load(f"{a.preds}/{task}__{m}.npz")
            g, ice = p["grid"], p["ice_raw"] - p["ice_raw"][:, :1]
            for i in rng.choice(len(ice), a.n_curves, replace=False):
                ax.plot(g, ice[i], color=col, lw=0.5, alpha=0.25)
            ax.plot(g, ice.mean(axis=0), color=col, lw=2.2, label=label)
        if "propofol_ce" in task:
            ref = V.propofol_reference(g)
            ax.fill_between(g, ref["ref_weak"], ref["ref_strong"], color="#2ca02c", alpha=0.15,
                            label="Pharmacological reference")
            ax.plot(g, ref["ref_mid"], color="#2ca02c", lw=1.5, ls="--")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel(xl, fontsize=9); ax.set_ylabel(yl, fontsize=9)
        ax.grid(alpha=0.3); ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=200)
    print("->", a.out)


if __name__ == "__main__":
    main()
