## Earlier Pilot Notes (Nov 2026 — OhioT1DM TabPFN-3 Probing)

# TabPFN what-if probing: does it learn insulin → glucose?

Patient: OhioT1DM 570 (MetaboNet full record, chronological 80/20 split, latest ~7,000 training rows).
Setup reused from DOCAS (`DOCAS-manuscript/scripts`, read-only): features are current CGM, insulin on board (IOB, U) and carbs on board (COB, g); target is the CGM change at 30, 60 and 90 min.
Model: TabPFN-3 regressor (`tabpfn` 10.3.0, local weights, MPS), default settings. CatBoost is the DOCAS baseline. The reference curve is the UVa/Padova population dose response used for DOCAS's alignment error (AE).
TabPFN-3.5 via the API is pending a fresh login (see bottom).

![What-if curves](whatif_curves_570.png)

## Results (300 held-out rows, ICE sweeps)

| Horizon | Model | RMSE (mg/dL) | AE (mg/dL) | Insulin effect at max IOB (ref) | Carb effect at max COB |
|---|---|---|---|---|---|
| 30 min | TabPFN-3 | 23.4 | 19.4 | −8 (−22) | −1 |
| 30 min | CatBoost | 18.5 | 17.2 | +2 | 0 |
| 60 min | TabPFN-3 | 37.2 | 87.0 | −15 (−130) | **−29** |
| 60 min | CatBoost | 30.7 | 94.8 | +4 | +2 |
| 90 min | TabPFN-3 | 46.2 | 104.4 | −14 (−129) | **−41** |
| 90 min | CatBoost | 38.8 | 106.8 | −4 | −3 |

## Implausible curves flagged (TabPFN-3)

1. **Insulin effect ~9× too small.** Right sign on average, but −15 mg/dL at 60 min for 19.5 U IOB vs −130 mg/dL in the reference. The curve is flat over most of the range.
2. **Non-monotone dose response.** 100% of individual ICE curves have at least one >1 mg/dL step upward with more insulin; at 30 min the mean curve rises from 5 to 14 U (25–50% of grid steps go the wrong way).
3. **Wrong time lag.** The insulin effect barely grows from 60 to 90 min (−15 → −14), whereas insulin action should deepen; 25% of rows at 90 min say more insulin ends with *higher* glucose.
4. **More carbs → lower glucose.** At 60/90 min, raising COB from 0 to 200 g lowers predicted glucose by 29–41 mg/dL; 87–93% of rows have the wrong sign. Physiologically impossible.
5. **Clever Hans meal interaction.** At 90 min, with COB fixed at a typical meal level (90th percentile), more insulin *raises* predicted glucose by +6 mg/dL; at COB = 0 it lowers it by −19.
6. **Extrapolation reverses.** Beyond the training IOB maximum (1–2×), the insulin effect shrinks back towards zero (−15 → −13.5) instead of continuing down. CatBoost is flat (trees), TabPFN slightly reverses.
7. **Glucose-dependent flattening.** Insulin barely matters when CGM < 100 mg/dL (−1 to −8 mg/dL), which is exactly where the decision matters most (hypo risk). This one is partly plausible; the magnitude is not.

Not the problem: the curves are seed-stable (end effect at 60 min −17.0, −17.0, −17.7 over three seeds), so these are learned, not noise. Column order changes predictions by 2–3 mg/dL on average (small, but TabPFN is supposed to be order-invariant).

Why: in this record IOB and COB correlate at r = 0.85 (meals come with boluses), and each alone correlates ~0 with the 60-min glucose change. Sweeping one with the other held fixed asks about states the patient almost never visits (200 g carbs, no bolus). TabPFN resolves the collinearity by attributing the post-meal fall to COB — a spurious association, not physiology. It also fits worse than CatBoost here (RMSE +5 to +7 mg/dL).

## Other datasets with known causal structure

Ranked by how directly they test "causal learning vs spurious correlation":

1. **UVa/Padova-type T1D simulators with a confounded dosing policy.** `simglucose` (open-source UVa/Padova 2008, 30 virtual patients) or the ReplayBG twins already in DOCAS. Generate data with a realistic bolus calculator (insulin tied to carbs and glucose), then compare TabPFN's ICE curves with the simulator's true interventional response. Turn the confounding up and down to see when it breaks. Hovorka-model simulators work the same way.
2. **Causal Chambers** (Gamella, Peters & Bühlmann, 2024/25). Real physical light and wind tunnels with a known causal graph and real interventional data. The best "real data, known truth" test.
3. **Continuous-treatment dose–response benchmarks** used by DRNet/VCNet: News, TCGA and MIMIC semi-synthetic sets with known dose–response curves. Same question as DOCAS, other domains.
4. **Synthetic SCMs with a confounding knob**, e.g. CSuite (Microsoft) or your own: linear/nonlinear, colliders, mediators, Simpson's-paradox setups. Cheap, exact ground truth, lets you map where TabPFN's prior helps or hurts.
5. **Sachs protein signalling** (11 proteins, flow cytometry, observational + interventional). Train on observational data, predict interventional distributions.
6. **IHDP, ACIC 2016–2019, Twins, Jobs/LaLonde**: standard CATE benchmarks; compare against Do-PFN / CausalPFN, which are PFNs trained explicitly for causal effects.
7. **Gene regulatory simulators**: DREAM4 in-silico, SERGIO; and CausalBench (real Perturb-seq interventions) for scale.
8. **Time-series causal benchmarks**: CausalTime, CausalRivers, Tennessee Eastman process — closest to the CGM setting (lags matter).
9. **Distribution-shift tabular benchmarks**: TableShift, WhyShift — spurious features that break under shift, without a full graph.

My pick for the next step: simglucose with a confounded bolus policy, because it isolates exactly the failure above (insulin ↔ carbs coupling) and gives the true what-if curve per row.

## Reproduce

```bash
cd /Users/jwolber/Documents/DOCAS-manuscript
<venv>/bin/python /Users/jwolber/Documents/fm-conformance/probe_t1d.py "OhioT1DM|570" /Users/jwolber/Documents/fm-conformance/results_570.json
BACKEND=api <venv>/bin/python ...   # TabPFN-3.5 via tabpfn-client (needs a login token)
```
The venv used: `tabpfn==10.3.0`, `tabpfn-client==0.10.1`, catboost, pandas, polars, pyarrow, scikit-learn (Python 3.14).
