import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
files = sys.argv[1:]
runs = [json.load(open(f)) for f in files]
fig, ax = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
cols = {"catboost": "#888888"}
pal = ["#1f6fb4", "#d1495b", "#2f8f78"]
for j, ph in enumerate(("30", "60", "90")):
    h0 = runs[0]["horizons"][ph]
    a = ax[0, j]; a.plot(h0["grid_u"], h0["reference_pdp"], "k--", lw=2, label="UVa/Padova reference")
    a.plot(h0["grid_u"], h0["catboost"]["insulin"]["pdp"], color="#888", lw=2, label="CatBoost")
    for k, r in enumerate(runs):
        h = r["horizons"][ph]; a.plot(h["grid_u"], h["tabpfn"]["insulin"]["pdp"], color=pal[k], lw=2.5, label=f"TabPFN ({r['ckpt'].replace('tabpfn-','').replace('-regressor-v3_default.ckpt','')})")
    a.axhline(0, color="#ccc", lw=.8); a.set_title(f"Insulin on board sweep, {ph}-min horizon"); a.set_xlabel("IOB (U)"); a.set_ylabel("Δ predicted glucose vs IOB=0 (mg/dL)")
    b = ax[1, j]
    b.plot(h0["catboost"]["carbs"]["grid_g"], h0["catboost"]["carbs"]["pdp"], color="#888", lw=2, label="CatBoost")
    for k, r in enumerate(runs):
        h = r["horizons"][ph]; b.plot(h["tabpfn"]["carbs"]["grid_g"], h["tabpfn"]["carbs"]["pdp"], color=pal[k], lw=2.5, label="TabPFN")
    b.axhline(0, color="#ccc", lw=.8); b.set_title(f"Carbs on board sweep, {ph}-min (should rise)"); b.set_xlabel("COB (g)"); b.set_ylabel("Δ predicted glucose vs COB=0 (mg/dL)")
ax[0, 0].legend(fontsize=8); fig.suptitle(f"What-if curves, {runs[0]['patient']} (mean over 300 test rows)")
fig.savefig("whatif_curves_570.png", dpi=150)
