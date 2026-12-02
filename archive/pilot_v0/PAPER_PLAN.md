# Paper plan: physiological conformance of foundation models, out of the box

Revision 2, 27 Nov 2026. Supersedes revision 1 (which assumed credentialed MIMIC-IV).

> **Superseded in part by `CHAPTER_PLAN.md` (28 Nov 2026):** venue BMC Medical Research Methodology; simglucose dropped; VitalDB added; no composite conformance score (sign agreement and monotonicity violation are primary); the Kendall tau values below were corrected (their signs were inverted).
Five biomedical datasets, all accessible today. Pilot runs for three of them are already done; see section 6.

Working title: **Accurate but unphysiological: a benchmark of what-if conformance for tabular and time-series foundation models**

## 1. Scope and the one-sentence claim

Held-out accuracy does not tell you whether a model's what-if curves follow known physiology. We evaluate tabular and time-series foundation models (FMs) plus standard baselines, unchanged and at default settings, on five biomedical datasets where the direction of an effect is known and the observational data is confounded in a documented way.

**Out of scope: any repair.** No DOCAS, no monotonicity constraints, no synthetic augmentation, no causal fine-tuning, no feature engineering aimed at fixing curves. This is the line separating the paper from DOCAS; here we only measure. Where a design choice could look like a repair, it is reported as one of two pre-registered evaluation settings, never as a fix.

## 2. Research questions

- **RQ1 (conformance).** Out of the box, do FMs produce what-if curves with the right sign, monotonicity, magnitude and timing for effects whose physiology is known?
- **RQ2 (accuracy vs conformance).** Does better accuracy go with better plausibility (sign agreement, monotonicity)? Left open; tested two-sided. See the corrected values in section 6.
- **RQ3 (confounding sweep).** How does conformance degrade as confounding goes from none to a realistic dosing policy, and where does each model break?
- **RQ4 (data vs model).** Which failures come from the data (every observational learner fails, including OLS) and which are added by the model? The unconfounded simulator control, the exact-truth eGFR task and the linear reference separate these.
- **RQ5 (robustness).** Are the curves stable across seeds, feature order and context size?

Pre-registration before the full runs (OSF or a frozen commit):
H1 FMs fail carb sign agreement in real T1D data for at least half of participants.
H2 (revised: two-sided) accuracy rank and plausibility rank across models are associated, tested separately for sign agreement and monotonicity; no direction stated in advance.
H3 at zero confounding in simglucose, every model reaches sign agreement >= 0.8.
H4 FM sign agreement falls below 0.5 before the confounding reaches the bolus-calculator level.
H5 on the exact-truth eGFR task every model is conformant, so the metrics do not simply penalise FMs.

## 3. The five datasets

| # | Dataset | Probe (intervention) | Known truth | Documented spurious structure | Size | Access |
|---|---|---|---|---|---|---|
| D1 | MetaboNet v1.0 T1D records (OhioT1DM, AZT1D, HUPA-UCM, T1D-UOM) | bolus insulin (U), meal carbohydrate (g) | insulin lowers glucose, carbs raise it; insulin action deepens 30 -> 90 min | dosing policy: boluses sized to meals, corr(IOB, COB) ~ 0.85 | 71 participants, ~7k-13k rows each | local, already in the DOCAS study |
| D2 | simglucose (open UVa/Padova 2008) | bolus insulin (U) | **exact**: re-simulate from the saved state with the dose replaced | confounding knob lambda: random dosing -> full bolus calculator, corr(IOB, COB) 0.00 -> 0.92 | 30 virtual patients x 5 lambda x 14 days | pip install |
| D3 | eICU-CRD **demo** | norepinephrine (mcg/kg/min), IV insulin (U/hr) | vasopressor raises MAP; IV insulin lowers glucose | confounding by indication: the sicker the patient, the bigger the dose | 34 stays / 2.0k rows (pressor), 54 stays / 2.3k rows (insulin) | open, no credentials |
| D4 | NHANES 2021-2023 biochemistry + demographics | serum creatinine (mg/dL) | **exact**: CKD-EPI 2021 equation, negative everywhere with a known kink | collinear lab panel: urea (r = 0.52), uric acid (r = 0.33), age (r = 0.21) all carry the same signal | 5,650 adults | open |
| D5 | NHANES 2021-2023 blood pressure + questionnaire | antihypertensive treatment (0/1) | treatment lowers systolic pressure by about 8-12 mmHg | confounding by indication: treated people measure 11.5 mmHg **higher** | 6,054 adults, 30% treated | open |

Why these five: D1 is the motivating failure, D2 is the controlled experiment with exact ground truth, D4 is the positive control that proves the metrics are not rigged against FMs, D5 is a second organ system with the same confounding mechanism and a fully public cohort, and D3 is the critical-care generalisation. D2 and D4 have exact truth, D1/D3/D5 have certain directions and approximate magnitudes, so magnitude is scored against a band.

Deliberately excluded, with reasons for the paper: credentialed MIMIC-IV and the full eICU-CRD (no PhysioNet credentialing yet; the code is written so both drop in later and D3 becomes the strongest external task); the PhysioNet 2019 sepsis challenge (documented shortcut, but no interventional ground truth, and it is distributed as 20k single-patient files); standard CATE benchmarks such as IHDP and ACIC (synthetic outcomes, no physiology); Causal Chambers (real interventions, not physiological; a good appendix if a reviewer asks for non-clinical breadth); pharmacogenetic dosing cohorts (the known confounding is entangled with demographic variables we would rather not build a benchmark metric on).

**Recommended action:** apply for PhysioNet credentialing now (CITI training plus a DUA per database, typically one to two weeks). It does not block anything, and it upgrades D3 from a pilot to a full task before submission.

## 4. Models

All out of the box, defaults, unchanged. Tuning only for tree baselines, reported as such.

- **Tabular FMs:** TabPFN v3.5 (`v3.5_default`, cloud API), TabPFN v3 (local weights), TabICL, TabDPT, Mitra.
- **Causal-aware references:** Do-PFN and/or CausalPFN. If they also fail, the problem is the data; if they pass where TabPFN fails, the problem is the prior.
- **Time-series FMs with covariates:** Chronos-2, TimesFM 2.5, TabPFN-TS (so the same prior appears in two framings).
- **Baselines:** CatBoost (the DOCAS baseline), XGBoost, random forest, and linear/logistic regression as the identifiability probe.
- **Reference curves:** the simulator itself (D2), CKD-EPI (D4), insulin PK with the 1800/500 dosing rules (D1), literature bands (D3, D5).

Currently wired and run: linear, CatBoost, XGBoost, random forest, TabPFN 3.5. The rest need weights or a GPU box and are next.

**API cost, measured.** The TabPFN cloud API meters per request (about 10k tokens per predict call, independent of rows up to at least 18k rows), with a 20M monthly and 15M daily budget on this account. The benchmark therefore batches every what-if query for a (patient, horizon, model) cell into one call: 17k rows in one request, about 3 s. The whole 71-participant x 3-horizon run is about 213 calls, roughly 2.1M tokens, which is about 11% of the monthly budget. Pricing before launching is part of the protocol.

## 5. Conformance metrics

From per-row ICE curves over a probe grid, other features held at observed values. All implemented in `conformance/metrics.py`.

1. **Sign agreement** - fraction of rows moving in the known direction. The headline, because direction is the part of the truth we are certain of.
2. **Monotonicity violation** - wrong-way steps beyond a tolerance, per step and per row.
3. **Magnitude** - log2 ratio of the model effect to the reference effect, plus an in-band indicator when the truth is a band rather than a point. DOCAS-style alignment error is reported too, for continuity.
4. **Timing error** - peak-effect horizon versus the reference, and whether the effect deepens between horizons where it should.
5. **Interaction conformance** - the insulin effect with carbs pinned low versus high (where clever-Hans behaviour shows up).
6. **Extrapolation** - continues, flattens, shrinks or reverses beyond the training range.
7. **Robustness** - spread of the effect over seeds and feature permutations.
8. **Row-level error against truth** - only where the truth is exact (D2, D4): RMSE between the model's ICE curve and that row's true curve.

**No composite score** (removed 28 Nov 2026; the earlier weighted score is gone from the code). Sign agreement and monotonicity violation are the primary endpoints; every other component is reported separately. The accuracy-versus-plausibility analysis is run per primary endpoint.

Accuracy axis: RMSE and MAE on the same splits (all five tasks are regression as currently specified).

## 6. What the runs already show

Full numbers, with the per-model tables, are in `conformance-bench/RESULTS.md`. Headlines:

- **D1, 68 participants.** TabPFN 3.5 gets the insulin direction right in 45% of rows at
  60 min (CatBoost 46%, XGBoost 44%, linear 56%), 97% of its ICE curves have a wrong-way
  step, and its effect is inside the plausible magnitude band for 3% of participants. It is
  also the *least* accurate of the four (RMSE 40.8 vs CatBoost 37.6). The carbohydrate
  direction is wrong for the majority of rows in 21-32% of participants, so patient 570 was
  extreme in degree but representative in kind.
- **D2, 30 virtual patients x 5 confounding levels.** With random dosing every model
  recovers the truth (true -15.6 mg/dL; TabPFN -21.5, CatBoost -14.6, XGBoost -15.3). With a
  bolus calculator every model says insulin *raises* glucose (true -26.8; TabPFN +25.1,
  CatBoost +14.0, XGBoost +11.7, linear +64.7) while RMSE *improves*. TabPFN: RMSE 8.5 -> 6.5,
  sign agreement 0.67 -> 0.16. (D2 is now dropped from the study.) The real cohorts sit at corr(IOB, COB) = 0.66 on average, inside
  the range where the collapse happens.
- **D4, eGFR (positive control).** TabPFN is best on both axes: RMSE 0.11, sign agreement
  1.00 and no monotonicity violations. The metrics do not simply penalise foundation models.
- **D5, blood pressure.** Truth -8 to -12 mmHg, naive association +11.5 mmHg, and every model
  says treatment raises pressure by 6 to 7 mmHg. TabPFN has the best RMSE (15.59) and the
  right sign in 1% of rows.
- **D3, eICU demo (pilot).** The vasopressor dose response is flat in every model; the insulin
  direction is right but 5-20x too small. Underpowered at 34 and 54 stays.
- **RQ2, accuracy vs plausibility (corrected 28 Nov 2026).** The earlier values had inverted
  signs (raw RMSE was ranked against conformance). Kendall tau-b between accuracy (-RMSE) and
  sign agreement: +0.67 (D1 insulin, 60 min), +0.33 (D1 carbs), +0.33 and +1.00 (D3),
  undefined (D4, all models at 1.00), -0.67 (D5); mean +0.33. Against no monotonicity
  violation: +1.00, +0.67, +0.67, +0.91, -0.24, -0.67; mean +0.39. In most tasks the more
  accurate models were also the more plausible ones, but with four models no tau is
  significant, linear regression is the most accurate model in D1 and D3, and D5 runs the
  other way. Interpretation left open until the full model set is run; tested two-sided.

## 7. Protocol

1. **Splits.** Chronological 80/20 per participant for D1 and D2. Patient-level (grouped) splits for D3. Random splits for D4 and D5. No tuning on test.
2. **Probe grids.** Fixed per task: insulin 0-10 U, carbohydrate 0-100 g, creatinine 1st-99th percentile, norepinephrine 0 to the 99th percentile, treatment 0/1; 11 points plus extrapolation at 1.5x and 2x the training maximum.
3. **ICE sampling.** 300 held-out rows per cell (60 in the simulator sweep, where every row needs its own re-simulation), with glucose/pressure strata reported separately because the low-value region is where decisions matter.
4. **Repeats.** 3 seeds x 3 feature permutations per cell for the robustness subsample; single seed for the full grid.
5. **Simulator ground truth.** For each ICE row, restore the simulator state and re-run with the bolus replaced by each probe dose, keeping meals and basal identical. The model sees noisy CGM; the truth uses noiseless subcutaneous glucose.
6. **Statistics.** Participant-level bootstrap CIs; Wilcoxon signed-rank for paired model comparisons; Holm correction within each task family; Kendall tau-b between accuracy (-RMSE) and each primary endpoint for RQ2.
7. **Negative controls.** lambda = 0 in the simulator (effect identifiable), permuted treatment (no effect should be found), linear regression as the identifiability probe, and the eGFR task as the positive control.
8. **Reproducibility.** One repository, pinned versions, fixed seeds, cached API responses so the paper's numbers can be recomputed without re-spending quota. Datasets are not redistributed; access steps documented as in DOCAS.

## 8. Figures and tables

- F1 the failure in one picture: insulin and carb ICE curves for the best FM against the reference and CatBoost, one participant.
- F2 **accuracy versus conformance**, one panel per task, one point per model. The expected result: no upward trend.
- F3 conformance versus confounding strength in the simulator, with the real cohorts' measured correlation marked on the same axis.
- F4 per-metric heatmap, models x tasks.
- F5 effect size by horizon against the reference (timing).
- T1 dataset table (section 3). T2 main results, accuracy and conformance side by side. T3 robustness.

## 9. Positioning

- Emerson et al. 2023 (arXiv 2310.14743): RNN insulin/carb confusion on OpenAPS via attribution. One model family, no FMs, no benchmark.
- Namazi & Shakeri 2026 (arXiv 2605.00645): counterfactual evaluation on UVa/Padova with sign agreement for GRU/iTransformer. No FMs, no carbs, no confounding sweep.
- Hong et al. Nov 2026 (arXiv 2611.15009): time-series and tabular FMs against causal price response under confounding, in retail. The closest FM-side competitor; we are the physiological, multi-dataset, out-of-the-box counterpart with exact simulator ground truth and a controlled sweep.
- Driver-blindness 2025 (arXiv 2511.20601): deep glucose models ignore insulin and carbs.
- Weckstein et al. 2026 (2611.11381), Li et al. 2026 (2611.09400): TabPFN used *for* causal estimation; we test the opposite direction, plain predictive use.
- Do-PFN (2506.06039), CausalPFN: causal PFN variants, included here as reference models.
- Caruana et al. 2015: the intelligible-models pneumonia paradox, the canonical demonstration that a policy artefact can invert a risk factor. Our D5 is the same mechanism in a public cohort with a known interventional direction.

Contribution: the first multi-dataset, out-of-the-box audit of physiological conformance for current tabular foundation models, with a controlled confounding sweep that separates data-side non-identifiability from model-side failure, a positive control showing the metrics are sound, and evidence that accuracy and conformance come apart - inside a single task as the confounding grows.

## 10. Venue and sequence

Candidates: CHIL / ML4H / MLHC for the full benchmark; a short version to a NeurIPS or ICLR datasets-and-benchmarks track; TMLR if we want no page pressure. Still open.

Order of work, each stage gated on the previous:
1. **Done** - metrics module, physiology references, batched API probing, five task loaders, four pilot runs.
2. **Done** - D1 at 68 participants x 3 horizons, D2 at 30 virtual patients x 5 lambda (150 cells).
3. Add the remaining models (TabICL, TabDPT, Mitra, Chronos-2, TimesFM, Do-PFN) across D1, D2, D4, D5. Needs a GPU box or local weights.
4. Robustness grid (seeds x permutations) on a 10-participant subsample.
5. Upgrade D3 if credentialing arrives.
6. Writing, with F2 and F3 as the spine.

## 11. Open questions

1. Target venue, since it decides how much of the benchmark has to be packaged as a reusable artefact.
2. Do you want the remaining FMs run locally on your machine (TabPFN v3 weights are already there) or should I keep to API and CPU models?
3. Should DOCAS be mentioned as an existence proof that these failures are repairable (one sentence in the discussion), or kept out entirely?
4. Shall I start the PhysioNet credentialing paperwork list for you, so D3 can be upgraded before submission?
