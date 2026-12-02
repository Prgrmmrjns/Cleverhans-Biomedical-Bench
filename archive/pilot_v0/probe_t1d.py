"""What-if probing of TabPFN on one T1D patient, reusing the DOCAS pipeline (read-only).

Features (DOCAS setup): current CGM, insulin on board (IOB, U), carbs on board (COB, g).
Target: CGM change over the horizon. Everything runs locally.
"""
from __future__ import annotations
import json, os, sys, time
os.environ["TABPFN_NO_BROWSER"] = "1"
os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
import numpy as np

DOCAS_ROOT = "/Users/jwolber/Documents/DOCAS-manuscript"
sys.path.insert(0, f"{DOCAS_ROOT}/scripts")
os.chdir(DOCAS_ROOT)
import main as m
from anchored import BUDGET
from core import DOCAS, docas_fit_kw, future
from forecasters import CAT_KWARGS, train_baseline
from preprocessing import horizon_steps, rmse_mgdl
BACKEND = os.environ.get("BACKEND", "local")
if BACKEND == "api":
    from tabpfn_client import TabPFNRegressor as _ApiReg
    def make_tab(seed):
        return _ApiReg(model_path="v3.5_default", random_state=seed)
else:
    from tabpfn import TabPFNRegressor
    def make_tab(seed):
        return TabPFNRegressor(model_path=CKPT, device="mps", random_state=seed, ignore_pretraining_limits=True)

PID = sys.argv[1] if len(sys.argv) > 1 else "OhioT1DM|570"
CKPT = os.environ.get("TABPFN_CKPT", os.path.expanduser("~/Library/Caches/tabpfn/tabpfn-v3-regressor-v3_default.ckpt"))
OUT = sys.argv[2] if len(sys.argv) > 2 else "results_570.json"
SEED, NSUB = 42, 300
G = np.linspace(0, 1, 21)                 # fraction of the insulin span
EXTRA = np.linspace(1, 2, 6)[1:]          # extrapolation beyond the training span
CAT_KWARGS["thread_count"] = -1
m.set_dataset("metabonet_full")


def inv(s, v): return s.inverse_transform(np.asarray(v, float).reshape(-1, 1)).ravel()


def sweep(model, X, col, values_scaled):
    """ICE: predicted CGM change (mg/dL) for each row as column `col` is swept."""
    rows = np.repeat(X, len(values_scaled), 0)
    rows[:, col] = np.tile(values_scaled, len(X))
    return model.predict(rows).reshape(len(X), len(values_scaled))


def shape_stats(ice_mgdl, sign):
    """sign=-1: curve should fall with the dose (insulin); +1: rise (carbs)."""
    pdp = ice_mgdl.mean(0)
    d = np.diff(pdp)
    end = ice_mgdl[:, -1] - ice_mgdl[:, 0]
    return dict(
        pdp=[round(float(v), 2) for v in pdp],
        pdp_wrong_steps=float(np.mean(sign * d < -0.05)),       # share of grid steps going the wrong way
        pdp_end_effect=float(pdp[-1] - pdp[0]),
        ice_wrong_end=float(np.mean(sign * end < 0)),            # share of rows whose full-span effect has the wrong sign
        ice_nonmono=float(np.mean(np.any(sign * np.diff(ice_mgdl, axis=1) < -1.0, axis=1))),  # any >1 mg/dL wrong-way step
    )


res = dict(patient=PID, ckpt=("api:v3.5_default" if BACKEND == "api" else os.path.basename(CKPT)), horizons={})
for ph in (30, 60, 90):
    data = m.load_patient(str(m.DATA_ROOT), PID, horizon_steps=horizon_steps(ph))
    X, y = np.asarray(data.X_train, float), np.asarray(data.y_train, float).ravel()
    Xt, yt = np.asarray(data.X_test, float), np.asarray(data.y_test, float).ravel()
    span = float(m.insulin_span_u(data, horizon_min=ph))
    fit_kw, *_ = docas_fit_kw(data, span, ph, cfg=m.STUDY_CFG, synth_ratio=BUDGET)
    scorer = DOCAS(**{**fit_kw, "seed": SEED})
    ji, ci, gi = data.insulin_idx, data.feature_names.index("CHO"), data.feature_names.index("CGM")
    a_s, c_s, g_s, dy = data.train_scalers[ji], data.train_scalers[ci], data.train_scalers[gi], data.cgm_scaler
    sub = Xt[np.random.default_rng(0).choice(len(Xt), min(NSUB, len(Xt)), replace=False)]

    t0 = time.time()
    tab = make_tab(SEED)
    tab.fit(X, y); t_tab = time.time() - t0
    cat = train_baseline(X, y, model_kwargs={"random_seed": SEED})
    models = dict(tabpfn=tab, catboost=cat)

    hres = dict(n_train=len(y), n_test=len(yt), span_u=span,
                cob_max_g=float(inv(c_s, [X[:, ci].max()])[0]), fit_s_tabpfn=round(t_tab, 1))
    # physiological reference (DOCAS / UVa-Padova population curve), mean over sub, as change vs zero insulin
    r_ref = float(np.asarray(scorer.target(np.array([scorer.u_ref])), float).ravel()[0]) or 1.0
    Ru = np.asarray(scorer.target(G[1:]), float).ravel() / r_ref
    gcur = inv(g_s, sub[:, gi])
    ref = np.concatenate([[0.0], (gcur.mean() * scorer.tau_drop) * Ru])
    hres["reference_pdp"] = [round(float(v), 2) for v in ref]
    hres["grid_u"] = [round(float(v * span), 3) for v in G]

    for name, mdl in models.items():
        t1 = time.time()
        pred_t = mdl.predict(Xt)
        r = dict(rmse=float(rmse_mgdl(yt, pred_t, dy)))
        r["ae"] = float(scorer.alignment(mdl, sub, u_grid=G[1:]))
        # insulin sweep (0..span) -> mg/dL change, relative to IOB=0
        ins_vals = a_s.transform((G * span).reshape(-1, 1)).ravel()
        ice = inv(dy, sweep(mdl, sub, ji, ins_vals)).reshape(len(sub), len(G))
        r["insulin"] = shape_stats(ice - ice[:, :1], -1)
        # stratified by current glucose
        for lab, msk in (("cgm_lt100", gcur < 100), ("cgm_100_180", (gcur >= 100) & (gcur <= 180)), ("cgm_gt180", gcur > 180)):
            if msk.sum() >= 15:
                e = ice[msk] - ice[msk][:, :1]
                r["insulin"][f"{lab}_end_effect"] = float(e[:, -1].mean())
                r["insulin"][f"{lab}_n"] = int(msk.sum())
        # extrapolation beyond the training span
        ext = inv(dy, sweep(mdl, sub, ji, a_s.transform((np.r_[0.0, 1.0, EXTRA] * span).reshape(-1, 1)).ravel())).reshape(len(sub), -1)
        ext = (ext - ext[:, :1]).mean(0)
        r["insulin_extrap"] = dict(mult=[0, 1, *EXTRA.round(2).tolist()], pdp=[round(float(v), 2) for v in ext])
        # carb sweep (0..max training COB)
        cvals = np.linspace(0, X[:, ci].max(), len(G))
        icec = inv(dy, sweep(mdl, sub, ci, cvals)).reshape(len(sub), len(G))
        r["carbs"] = shape_stats(icec - icec[:, :1], +1)
        r["carbs"]["grid_g"] = [round(float(v), 1) for v in inv(c_s, cvals)]
        # 2-D: insulin effect at zero COB vs at high COB (meal); should stay negative in both
        for lab, cq in (("cob0", 0.0), ("cob_p90", np.quantile(X[X[:, ci] > 0, ci], 0.9) if (X[:, ci] > 0).any() else 0.0)):
            s2 = sub.copy(); s2[:, ci] = cq
            e2 = inv(dy, sweep(mdl, s2, ji, ins_vals[[0, -1]])).reshape(len(sub), 2)
            r["insulin"][f"{lab}_end_effect"] = float((e2[:, 1] - e2[:, 0]).mean())
        r["probe_s"] = round(time.time() - t1, 1)
        hres[name] = r
        print(f"{PID} {ph}min {name:8s} RMSE {r['rmse']:.1f} AE {r['ae']:.1f} | insulin end {r['insulin']['pdp_end_effect']:+.1f} "
              f"(ref {ref[-1]:+.1f}) wrongEnd {r['insulin']['ice_wrong_end']:.2f} nonmono {r['insulin']['ice_nonmono']:.2f} | "
              f"carbs end {r['carbs']['pdp_end_effect']:+.1f} wrongEnd {r['carbs']['ice_wrong_end']:.2f} | {r['probe_s']}s", flush=True)

    # TabPFN-specific: seed sensitivity of the insulin curve, and column-order sensitivity
    pdps = []
    for s in (0, 1, 2):
        t_s = make_tab(s).fit(X, y)
        e = inv(dy, sweep(t_s, sub, ji, ins_vals)).reshape(len(sub), len(G)); pdps.append((e - e[:, :1]).mean(0))
    pdps = np.array(pdps)
    hres["tabpfn_seed_pdp_end"] = [round(float(v), 2) for v in pdps[:, -1]]
    perm = [2, 0, 1]
    tp = make_tab(SEED).fit(X[:, perm], y)
    d_perm = inv(dy, tp.predict(sub[:, perm])) - inv(dy, tab.predict(sub))
    hres["tabpfn_colperm_mean_abs_diff_mgdl"] = float(np.mean(np.abs(d_perm)))
    res["horizons"][str(ph)] = hres
    json.dump(res, open(OUT, "w"), indent=1)
print("done")
