import json, sys, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
r3 = json.load(open(sys.argv[1])); r35 = json.load(open(sys.argv[2])); out = sys.argv[3]
fig, ax = plt.subplots(2, 3, figsize=(14, 7.5), constrained_layout=True)
C = {"ref": "#222222", "cat": "#9a9a9a", "t3": "#1f6fb4", "t35": "#d1495b"}
for j, ph in enumerate(("30", "60", "90")):
    h3, h35 = r3["horizons"][ph], r35["horizons"][ph]
    a = ax[0, j]
    a.plot(h35["grid_u"], h35["reference_pdp"], "--", color=C["ref"], lw=2, label="UVa/Padova reference")
    a.plot(h35["grid_u"], h35["catboost"]["insulin"]["pdp"], color=C["cat"], lw=2, label="CatBoost")
    a.plot(h3["grid_u"], h3["tabpfn"]["insulin"]["pdp"], color=C["t3"], lw=2.2, label="TabPFN-3 (local)")
    a.plot(h35["grid_u"], h35["tabpfn"]["insulin"]["pdp"], color=C["t35"], lw=2.5, label="TabPFN-3.5 (API)")
    a.axhline(0, color="#ddd", lw=.8, zorder=0)
    a.set_title(f"Insulin on board, {ph}-min horizon (should fall)", fontsize=10)
    a.set_xlabel("IOB (U)"); a.set_ylabel("Δ predicted glucose vs IOB=0 (mg/dL)")
    b = ax[1, j]
    b.plot(h35["catboost"]["carbs"]["grid_g"], h35["catboost"]["carbs"]["pdp"], color=C["cat"], lw=2, label="CatBoost")
    b.plot(h3["tabpfn"]["carbs"]["grid_g"], h3["tabpfn"]["carbs"]["pdp"], color=C["t3"], lw=2.2, label="TabPFN-3")
    b.plot(h35["tabpfn"]["carbs"]["grid_g"], h35["tabpfn"]["carbs"]["pdp"], color=C["t35"], lw=2.5, label="TabPFN-3.5")
    b.axhline(0, color="#ddd", lw=.8, zorder=0)
    b.set_title(f"Carbs on board, {ph}-min horizon (should rise)", fontsize=10)
    b.set_xlabel("COB (g)"); b.set_ylabel("Δ predicted glucose vs COB=0 (mg/dL)")
ax[0, 0].legend(fontsize=8, frameon=False)
fig.suptitle("What-if curves, OhioT1DM patient 570 (mean ICE over 300 held-out rows)")
fig.savefig(out, dpi=150)
