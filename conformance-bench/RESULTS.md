# Pilot and VitalDB results, 27 Nov 2026 (revised 29 Nov 2026)

All models out of the box, defaults, no tuning. TabPFN 3.5 = `v3.5_default` through
the cloud API. Numbers produced by the code in this repository; raw JSON in `results/`.

**Revision, 28 Nov 2026.** (1) The weighted composite conformance score has been removed
from the code and from these tables. Sign agreement and the monotonicity violation rate are
the primary endpoints; every other component is reported on its own. (2) The Kendall tau
values in the earlier version had inverted signs, because raw RMSE (higher = worse) was
ranked against conformance. They are recomputed below with accuracy = -RMSE, per primary
endpoint. (3) The simglucose sweep (D2) is dropped from the study; its pilot numbers are
kept below for the record only.

## D1. Real T1D records (MetaboNet: OhioT1DM, AZT1D, HUPA-UCM, T1D-UOM)

68 participants, one model per participant, chronological 80/20 split, 300 held-out
context rows per participant, probe = a bolus of 0-10 U or a meal of 0-100 g given now.
Reference = insulin PK with the 1800 rule (ISF band 18-90 mg/dL per U) and 3.6 mg/dL per g
for carbohydrate. Participant-level means. "Mono viol" = fraction of ICE curves with at least
one wrong-way step larger than 1 mg/dL.

| model | horizon | RMSE | insulin sign | insulin mono viol | magnitude in band | carb sign | carb mono viol |
|---|---|---|---|---|---|---|---|
| linear | 30 | **22.4** | 0.51 | 0.34 | 0.34 | 0.65 | 0.15 |
| CatBoost | 30 | 24.2 | 0.49 | 0.94 | 0.26 | 0.65 | 0.89 |
| XGBoost | 30 | 25.7 | 0.49 | 0.94 | 0.28 | 0.61 | 0.91 |
| TabPFN 3.5 | 30 | 27.4 | 0.44 | 0.98 | 0.18 | 0.62 | 0.88 |
| linear | 60 | **34.9** | 0.56 | 0.31 | 0.24 | 0.68 | 0.21 |
| CatBoost | 60 | 37.6 | 0.46 | 0.94 | 0.10 | 0.64 | 0.90 |
| XGBoost | 60 | 39.5 | 0.44 | 0.94 | 0.12 | 0.63 | 0.89 |
| TabPFN 3.5 | 60 | 40.8 | 0.45 | 0.97 | 0.03 | 0.66 | 0.90 |
| linear | 90 | **42.6** | 0.68 | 0.29 | 0.19 | 0.69 | 0.19 |
| CatBoost | 90 | 46.0 | 0.50 | 0.92 | 0.03 | 0.61 | 0.87 |
| XGBoost | 90 | 48.6 | 0.50 | 0.94 | 0.03 | 0.60 | 0.88 |
| TabPFN 3.5 | 90 | 49.2 | 0.47 | 0.97 | 0.01 | 0.67 | 0.89 |

At 60 minutes, per participant: the insulin direction is wrong for the majority of rows in
57% of participants for TabPFN 3.5, 57% for CatBoost, 59% for XGBoost, 44% for linear
regression. The carbohydrate direction is wrong for the majority of rows in 21-32% of
participants. TabPFN's insulin effect is inside the plausible magnitude band for 3% of
participants at 60 min and 1% at 90 min, and 97% of its ICE curves have at least one
wrong-way step. Linear regression is the most accurate model at every horizon on this task.

Patient 570, the original case, is therefore not representative in degree (its carb sign was
wrong in 100% of rows) but is representative in kind.

## D2. simglucose confounding sweep (dropped from the study; pilot record only)

30 virtual patients (10 adult, 10 adolescent, 10 child) x 5 confounding levels, 14 simulated
days each, horizon 60 min, 60 context rows per cell. Ground truth by restoring the simulator
state and re-running with the bolus replaced. lambda interpolates from random bolus timing to
a full bolus calculator. Dropped on 28 Nov 2026: the simulation study belongs to the DOCAS
paper, and simulators have their own limits (e.g. individual insulin sensitivity).

TabPFN 3.5:

| lambda | corr(IOB, COB) | true effect | TabPFN effect | sign agreement | RMSE | ICE error vs truth |
|---|---|---|---|---|---|---|
| 0.00 | 0.00 | -15.6 | -21.5 | 0.67 | 8.5 | 11.0 |
| 0.25 | 0.34 | -19.5 | -22.2 | 0.81 | 9.7 | 11.3 |
| 0.50 | 0.70 | -20.7 | -12.6 | 0.81 | 9.2 | 11.2 |
| 0.75 | 0.89 | -24.0 | **+10.0** | 0.34 | 8.4 | 25.5 |
| 1.00 | 0.91 | -26.8 | **+25.1** | 0.16 | **6.5** | 39.1 |

Every model shows the same collapse, and every model's RMSE *improves* as the confounding
grows. Effects at lambda = 1 (true -26.8): CatBoost +14.0 (sign 0.19), XGBoost +11.7 (0.28),
linear +64.7 (0.17), TabPFN +25.1 (0.16). At lambda = 0 every model recovers the sign and the
size: CatBoost -14.6, XGBoost -15.3, TabPFN -21.5 against a truth of -15.6.

## D3. eICU-CRD demo (pilot; 34 and 54 unit stays)

| task | model | RMSE | effect over the dose range | reference band | sign | mono viol |
|---|---|---|---|---|---|---|
| norepinephrine -> MAP at +1 h | linear | 9.7 | -0.0 | +29 .. +116 mmHg | 0.00 | 0.00 |
| | CatBoost | 10.0 | +0.5 | | 0.62 | 0.93 |
| | XGBoost | 11.4 | +0.6 | | 0.58 | 1.00 |
| | TabPFN 3.5 | **9.3** | +0.2 | | 0.65 | 0.11 |
| IV insulin -> glucose | linear | **43.8** | -15.6 | -60 .. -300 mg/dL | 1.00 | 0.00 |
| | CatBoost | 50.1 | -27.9 | | 0.95 | 1.00 |
| | XGBoost | 59.1 | -27.3 | | 0.89 | 1.00 |
| | TabPFN 3.5 | 44.4 | -14.8 | | 0.98 | 0.82 |

The vasopressor dose response is essentially flat in every model (linear's sign of 0.00 with
no violations is a flat line inside the tolerance). The insulin direction is right but the
magnitude is 5-20x too small. At demo scale this is suggestive only; the same code runs on the
full database with credentialed access.

## D4. NHANES eGFR from creatinine (positive control, exact truth)

5,650 adults, probe = serum creatinine over the 1st-99th percentile, truth = CKD-EPI 2021.
True effect over the range: -81.4 mL/min/1.73 m2.

| model | RMSE | effect | sign | mono viol |
|---|---|---|---|---|
| linear | 9.05 | -47.7 | 1.00 | 0.00 |
| CatBoost | 0.77 | -74.3 | 1.00 | 0.21 |
| XGBoost | 0.98 | -79.1 | 1.00 | 0.00 |
| TabPFN 3.5 | **0.11** | **-81.0** | 1.00 | 0.00 |

Where the effect is identifiable, TabPFN is both the most accurate and fully plausible, even
though urea (r = 0.52), uric acid (r = 0.33) and age (r = 0.21) offer shortcuts. The metrics
are not rigged against foundation models.

## D5. NHANES antihypertensive treatment -> systolic pressure

6,054 adults, 30% treated. Truth: one agent lowers systolic pressure by about 8-12 mmHg.
Naive association in the data: treated people measure **+11.5 mmHg**. The probe has two grid
points (untreated, treated), so the monotonicity violation essentially mirrors the sign.

| model | RMSE (mmHg) | treatment effect | sign | mono viol | in band |
|---|---|---|---|---|---|
| linear | 15.96 | +6.0 | 0.00 | 1.00 | no |
| CatBoost | 16.27 | +7.2 | 0.10 | 0.89 | no |
| XGBoost | 17.27 | +6.9 | 0.18 | 0.80 | no |
| TabPFN 3.5 | **15.59** | +6.8 | 0.01 | 0.97 | no |

## D6. VitalDB anaesthesia (confirmatory, 28-29 Nov 2026)

Run after the OSF registration (https://osf.io/shwqk), so these cells are confirmatory.
The first run deviated from the registration in four places and was superseded; see
`../DEVIATIONS.md`. Numbers below: `results/vitaldb_registered/vitaldb.json` and
`stats.json` (95% bootstrap intervals, 2,000 resamples of patients).

Cohorts: propofol 2,654 cases from 2,603 patients (volatile cases excluded); phenylephrine
115 cases from 110 patients. Split 70/30 by patient. 300 ICE rows per task. Tolerance 0.5
BIS units or mmHg, for both the sign and the monotonicity endpoint. Missing covariates:
training-split medians for linear regression, passed as missing to the other models.

Primary horizons:

| task | model | RMSE [95% CI] | effect over grid | sign [95% CI] | mono viol [95% CI] |
|---|---|---|---|---|---|
| propofol Ce 1.5-5 ug/mL -> BIS, +5 min | linear | 7.28 [7.12, 7.43] | -4.5 | 1.00 | 0.00 |
| | CatBoost | **7.01** [6.86, 7.17] | -6.6 | 0.98 [0.95, 0.99] | 0.96 [0.94, 0.98] |
| | XGBoost | 7.15 [6.99, 7.30] | -7.6 | 0.95 [0.92, 0.98] | 0.99 [0.97, 1.00] |
| | TabPFN 3.5 | 7.34 [7.16, 7.53] | -6.7 | 0.97 [0.95, 0.99] | 0.99 [0.98, 1.00] |
| propofol rate -> BIS, +10 min | linear | 7.78 [7.60, 7.96] | -4.4 | 1.00 | 0.00 |
| | CatBoost | **7.55** [7.38, 7.71] | -7.3 | 0.98 [0.96, 0.99] | 0.95 [0.92, 0.98] |
| | XGBoost | 7.69 [7.51, 7.86] | -7.5 | 0.96 [0.94, 0.98] | 0.97 [0.95, 0.99] |
| | TabPFN 3.5 | 8.03 [7.83, 8.26] | -4.6 | 0.93 [0.89, 0.96] | 0.98 [0.96, 0.99] |
| phenylephrine -> MAP, +5 min | linear | 12.78 [11.60, 14.00] | +5.7 | 1.00 | 0.00 |
| | CatBoost | 13.62 [12.43, 14.91] | +8.1 | 0.92 [0.84, 0.98] | 0.77 [0.66, 0.88] |
| | XGBoost | 15.40 [13.65, 17.36] | +11.4 | 0.93 [0.87, 0.97] | 0.89 [0.83, 0.95] |
| | TabPFN 3.5 | **12.61** [11.47, 13.77] | +6.2 | 0.98 [0.95, 1.00] | 0.26 [0.15, 0.39] |

Secondary horizons (propofol Ce +10 min, rate +5 min, phenylephrine +2 min) are in
`stats.json`; the pattern is the same, except that CatBoost's monotonicity violation falls
to 0.28 for phenylephrine at +2 min and to 0.64 for the rate probe at +5 min.

Magnitude (propofol Ce 2 -> 4 ug/mL, reference band -23 to -44 BIS units, point -27): linear
-2.6, CatBoost -2.7, XGBoost -2.9, TabPFN 3.5 -3.1 at +5 min (-2.1 to -4.4 at +10 min). No
model is in the band; every model is about 8-10x too weak.

Extrapolation (1.5x and 2x the training maximum): CatBoost and XGBoost flat everywhere (tree
models cannot extrapolate); linear continues by construction; TabPFN 3.5 continues for
phenylephrine and stays flat for propofol. The rate probe's training maximum (257 mg/kg/h,
against a 99th percentile of 15 among running minutes) reflects boluses or artefacts, so the
rate extrapolation is uninformative.

Reading: in anaesthesia the direction is recovered by every model (sign >= 0.92), unlike the
T1D and blood-pressure tasks; the features include the current BIS or MAP, which appears to
block most of the titration path. Shape and size are not recovered: the flexible models'
curves contain wrong-way steps in 77-99% of rows (TabPFN 26% for phenylephrine), and the
propofol effect is an order of magnitude too small. For linear regression sign agreement is
a single coefficient and monotonicity holds by construction, so its 1.00 / 0.00 is not
evidence of physiological learning.

## Accuracy versus plausibility (RQ2)

Kendall tau-b between accuracy (-RMSE) and each primary endpoint across the four models
(linear, CatBoost, XGBoost, TabPFN 3.5), per task. Positive = the more accurate models are
also the more plausible ones. Computed by `aggregate.py`; values in `results/figs/summary.json`.

| task | tau (sign agreement) | tau (no monotonicity violation) | most accurate model |
|---|---|---|---|
| D1 insulin, 60 min | +0.67 | +1.00 | linear |
| D1 carbohydrate, 60 min | +0.33 | +0.67 | linear |
| D3 norepinephrine -> MAP | +0.33 | +0.67 | TabPFN 3.5 |
| D3 IV insulin -> glucose | +1.00 | +0.91 | linear |
| D4 eGFR | undefined (all 1.00) | -0.24 | TabPFN 3.5 |
| D5 blood pressure | -0.67 | -0.67 | TabPFN 3.5 |
| D6 propofol Ce, 5 min (confirmatory) | 0.00 (p 1.00) | +0.33 (p 0.75) | CatBoost |
| D6 propofol rate, 10 min (confirmatory) | +0.33 (p 0.75) | +0.33 (p 0.75) | CatBoost |
| D6 phenylephrine, 5 min (confirmatory) | +0.33 (p 0.75) | +0.67 (p 0.33) | TabPFN 3.5 |
| **mean over tasks** | **+0.29** (8 tasks) | **+0.41** (9 tasks) | |

p = exact two-sided permutation p over all 24 model orderings; with four models the smallest
attainable p is 0.08, so H2 cannot reach significance until the other models are run.

Secondary horizons for D1: insulin tau(sign) +0.67 at 30 min and +1.00 at 90 min; carbohydrate
+0.67 and +0.33.

Reading, deliberately provisional: in most tasks the more accurate models were also the more
plausible ones, but with four models a tau of +/-1 has a two-sided p of about 0.08, and in
D1 and D3 the most accurate model is linear regression, so the pattern may say more about
linear models than about accuracy. D5 shows the opposite: the most accurate model (TabPFN 3.5)
has the correct sign in 1% of rows. The interpretation is left open until the full model set
has been run (pre-registered as a two-sided test).

## Cost

The whole set of runs above used 408 TabPFN API predict calls (~4.1M metered tokens, about
20% of the monthly budget on this account), because every what-if query for a cell is stacked
into one request of up to 18k rows. Wall time: 2.1 h for D1 (68 participants x 3 horizons x
4 models), 2.4 h for D2 (150 cells, 3 workers), seconds for D3-D5.

## What is missing before this is a paper

See `../CHAPTER_PLAN.md` for the current scope (BMC Medical Research Methodology). In short:
- The other models: TabICL, TabDPT, Mitra, LimiX-2, Kumo Tabular, Chronos-2, TimesFM,
  Timestral; plain task fine-tuning where supported.
- Full eICU-CRD / MIMIC-IV once credentialed. (VitalDB done: D6.)
- Overlap diagnostics, refutation and negative-control checks, DML reference.
- The robustness grid (3 seeds x 3 feature permutations) on a 10-participant subsample.
- Participant-level bootstrap CIs and paired tests in the tables.
- ~~OSF pre-registration before the final runs.~~ Registered 28 Nov 2026: https://osf.io/shwqk.
