# TabPFN-3.5 what-if probing on OhioT1DM patient 570

Same probe as the earlier local TabPFN-3 run (`probe_t1d.py`, DOCAS pipeline, MetaboNet full record, chronological 80/20 split, latest ~7,400 training rows). Features: current CGM, insulin on board (IOB, U), carbs on board (COB, g). Target: CGM change at 30, 60, 90 min. The only change is the model: `v3.5_default` through the TabPFN cloud API (`tabpfn-client` 0.10.1), run in the cloud on 27 Nov 2026. Reference curve: the UVa/Padova population dose response that DOCAS uses for its alignment error (AE).

![What-if curves](whatif_curves_570_v3_vs_v35.png)

## Headline

TabPFN-3.5 behaves almost exactly like TabPFN-3. It fits marginally better (RMSE −0.1 to −1.1 mg/dL) and is slightly more stable, but every physiological failure from the 3.0 run is still there, and the carb sign error gets worse (100% of rows wrong at 60 and 90 min). It still trails CatBoost on RMSE by 5–7 mg/dL.

## Results (300 held-out rows, ICE sweeps)

| Horizon | Model | RMSE | AE | Insulin effect at max IOB (ref) | Carb effect at max COB | Rows with wrong carb sign |
|---|---|---|---|---|---|---|
| 30 min | TabPFN-3 | 23.4 | 19.4 | −8 (−22) | −1 | 56% |
| 30 min | **TabPFN-3.5** | 23.1 | 18.0 | −7 (−22) | −1 | 55% |
| 30 min | CatBoost | 18.5 | 17.2 | +2 | 0 | 57% |
| 60 min | TabPFN-3 | 37.2 | 87.0 | −15 (−130) | −29 | 87% |
| 60 min | **TabPFN-3.5** | 36.1 | 85.8 | −17 (−130) | −28 | **100%** |
| 60 min | CatBoost | 30.7 | 94.8 | +4 | +2 | 43% |
| 90 min | TabPFN-3 | 46.2 | 104.4 | −14 (−129) | −41 | 93% |
| 90 min | **TabPFN-3.5** | 46.1 | 100.8 | −17 (−129) | **−52** | **100%** |
| 90 min | CatBoost | 38.8 | 106.8 | −4 | −3 | 53% |

All values mg/dL. Insulin sweep covers 0 to ~19–24 U IOB; carb sweep 0 to ~200 g COB.

## Implausible curves flagged (TabPFN-3.5)

1. **Insulin effect 8–13× too small.** −17 mg/dL at 60 min for the full IOB range vs −130 in the reference. Sign is right on average (only 7% of rows wrong at 60 min).
2. **Non-monotone dose response.** Every individual ICE curve (100%) has a >1 mg/dL upward step with more insulin. The mean 60-min curve drops to −18 by ~4 U, climbs back to −1 by ~7 U, then falls again (same "W" shape as 3.0). At 30 min half of the grid steps go the wrong way.
3. **Wrong timing.** The insulin effect is identical at 60 and 90 min (−16.9 vs −16.8) where insulin action should keep deepening; 13% of rows say more insulin ends higher at 90 min.
4. **More carbs → lower glucose.** −28 mg/dL at 60 min and −52 mg/dL at 90 min for 0→200 g COB, wrong sign in 100% of rows. Physiologically impossible, and worse than 3.0.
5. **Meal interaction.** Insulin is weaker when COB is high (90 min: −8.5 at COB p90 vs −12 at COB 0). 3.0 actually flipped sign here (+6); 3.5 no longer flips, so this one improved.
6. **Extrapolation.** Beyond the training IOB maximum, the 30-min effect shrinks back toward zero (−7.4 → −2.4 at 2× span). At 60/90 min it stays flat. Neither keeps falling.
7. **Low-glucose flattening.** At CGM < 100 mg/dL the insulin effect is −2.5 / −9 / −11 mg/dL, where it matters most for hypo risk.

Stability: seed spread at 60 min is −16.5, −16.4, −15.6 (learned, not noise). Column permutation changes predictions by 1.1–2.1 mg/dL on average, down from 1.9–3.0 in 3.0.

## Compared with simple causal expectations

Physiology says the IOB slope should be about −6.8 mg/dL per U at 60 min (reference) and the COB slope positive. A plain linear regression on the same training rows gets **+0.27 mg/dL per U IOB and −0.35 mg/dL per 10 g COB at 60 min**: both signs wrong. So the data itself does not identify these effects; TabPFN is reproducing an association that is in the data, not inventing one.

Why: IOB and COB correlate at r = 0.75 / 0.85 / 0.88 (30/60/90 min), each alone correlates ≈0 with the glucose change (|r| ≤ 0.05), and states like "COB > 100 g with IOB < 1 U" make up 0–0.16% of rows. Holding one fixed while sweeping the other asks about states the patient almost never visits, and the boluses are dosed to cancel the meals (confounding by the dosing policy). No purely observational learner can recover the interventional curve here without extra structure, which is the DOCAS argument.

## Datasets with known causal structure to try next

Ranked by how directly they test causal learning vs spurious correlation:

1. **T1D simulators with a confounded dosing policy.** `simglucose` (open UVa/Padova 2008, 30 virtual patients), ReplayBG twins (already in DOCAS), or Hovorka-model simulators. Generate data with a realistic bolus calculator (insulin tied to carbs and glucose), then compare ICE curves to the simulator's true interventional response, and dial the confounding (bolus–meal coupling, random "missed bolus" days) up and down to find where TabPFN breaks. Best first step: it isolates exactly the failure above.
2. **Causal Chambers** (Gamella, Peters & Bühlmann). Real physical light tunnel and wind tunnel with a known graph and real interventional data.
3. **Continuous-treatment dose–response benchmarks** (DRNet / VCNet): semi-synthetic News, TCGA and MIMIC with known dose–response curves. Same question as DOCAS in other domains.
4. **Synthetic SCMs with a confounding knob**: CSuite (Microsoft), or your own linear/nonlinear SCMs with confounders, mediators, colliders and Simpson's-paradox setups. Cheap, exact ground truth.
5. **Sachs protein signalling**: observational plus interventional flow-cytometry data; train on observational, predict interventional.
6. **IHDP, ACIC 2016–2019, Twins, Jobs/LaLonde**: standard CATE benchmarks; compare against Do-PFN / CausalPFN, which are PFNs trained for causal effects.
7. **Gene-regulation simulators**: DREAM4 in-silico, SERGIO; CausalBench (real Perturb-seq interventions) for scale.
8. **Time-series causal benchmarks**: CausalTime, CausalRivers, Tennessee Eastman. Closest to the CGM setting because lags matter.
9. **Distribution-shift tabular benchmarks**: TableShift, WhyShift. Spurious features that break under shift, without a full graph.

## Files

- `whatif_curves_570_v3_vs_v35.png`: insulin and carb sweeps, TabPFN-3 vs 3.5 vs CatBoost vs reference.
- `results_570_tabpfn35_api.json`: all numbers for 3.5 (same schema as `results_570_tabpfn3_local.json`).
- `probe_t1d.py`: the probe, with the data path made configurable and the API token read from `TABPFN_API_KEY`. Run with `BACKEND=api python probe_t1d.py "OhioT1DM|570" out.json`.
- `plot_compare.py`: `python plot_compare.py results_570_tabpfn3_local.json results_570_tabpfn35_api.json out.png`.
