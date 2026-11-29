# Foundation models forecast physiology accurately while learning the wrong causal direction

**Draft v0.1, 27 November 2026. Prepared for npj Digital Medicine (Article).**
Numbers in Table 2 cover the model subset that has finished; the remaining cells are marked [pending].

---

## Author list (to confirm)

J. C. Wolber^1^, [co-authors to confirm], A. Schuppert^1^

^1^ [Institute, City, Country]

Corresponding author: J. C. Wolber ([email])

---

## Abstract

Clinical prediction models are selected on held-out error, which says nothing about whether a model has learned how a treatment acts. We audited current tabular and time-series foundation models, out of the box, on five biomedical datasets in which the direction of an effect is known: type 1 diabetes records, a glucose simulator with exact interventional ground truth, intensive-care infusions, kidney function, and antihypertensive treatment. We scored each model's what-if curves for sign, monotonicity, magnitude and timing. Where effects were identifiable, foundation models were accurate and physiologically faithful. Where treatment followed indication, every model reproduced the confounded association: insulin appeared to raise glucose, antihypertensives to raise blood pressure. In simulation, as confounding rose, held-out error improved while conformance collapsed. Accuracy and physiological conformance are separate properties, and conformance should be reported before such models support clinical what-if reasoning.

**Keywords:** foundation models, clinical prediction, confounding by indication, model evaluation, type 1 diabetes, what-if reasoning

---

## Introduction

Tabular foundation models now match or beat tuned gradient boosting on small and medium clinical tables with no tuning at all, and time-series foundation models forecast physiological signals zero-shot. Both families are being proposed for clinical use, and both are being asked questions that look predictive but are causal: what happens to this patient's glucose if I give four units now, what happens to this patient's blood pressure if I start treatment. The model answers, because any regressor can be queried off the observed data manifold, and the answer looks like a dose response.

Nothing in the training objective of these models, and nothing in how they are benchmarked, makes that answer physiologically meaningful. Clinical records are written by clinicians acting on the patient's state: boluses are sized to meals, vasopressors are titrated to hypotension, antihypertensives are prescribed to people with high blood pressure. Treatment and indication are therefore entangled, and the observational association between a treatment and its outcome can carry the opposite sign to the treatment's effect. A model that reproduces that association faithfully is a good forecaster and a dangerous advisor.

Individual failures of this kind have been documented: a recurrent network that confused the roles of insulin and carbohydrate in open-source artificial pancreas data[^emerson]; deep glucose forecasters that ignore insulin and meals altogether[^blind]; deep models whose counterfactual responses on a diabetes simulator disagree in sign with the simulator[^namazi]; and the canonical pneumonia example, in which a history of asthma appeared protective because those patients were triaged aggressively[^caruana]. Recent work has begun to ask the same question of foundation models outside medicine, using retail price response under confounding[^hong]. What is missing is a systematic, clinical, multi-dataset audit of the models that are actually being proposed for deployment, evaluated out of the box, with ground truth strong enough to say when the model is wrong and a control strong enough to say when the metric is wrong.

We report such an audit. We define physiological conformance as agreement between a model's what-if curve and a known physiological response in sign, monotonicity, magnitude and timing, and we measure it on five biomedical datasets chosen so that each has both a known effect direction and a documented source of spurious association. Two of the five have exact ground truth: a glucose simulator in which the counterfactual can be computed by re-simulation, and a kidney-function task whose target is a published equation. The simulator also provides a knob: we vary the dependence of the insulin dose on the meal and on the current glucose from zero to a full bolus calculator, so that the same physiology is observed under increasing confounding.

We make no attempt to repair the models. Methods exist for aligning a forecaster with a stated dose-response curve, including our own[^docas], and constraints, causal fine-tuning and augmentation are all plausible remedies. This study measures what current models do unmodified, because that is what a clinician or a product team gets when they install them.

---

## Results

### Conformance metrics and the benchmark

For every task we define a probe: a clinically meaningful intervention applied to a held-out context row (a bolus of *u* units given now, a meal of *c* grams, a creatinine value, starting antihypertensive treatment). Sweeping the probe over a grid with all other features at their observed values produces an individual conditional expectation (ICE) curve per row, which we compare with the known physiological response. We report sign agreement (the fraction of rows whose effect runs in the known direction), monotonicity (the fraction of rows with no wrong-way step), magnitude (the log-ratio to the reference effect, and whether the effect falls inside a plausible band), timing (whether the effect deepens across horizons as it should), interaction conformance (whether the effect survives when the confounded partner feature is pinned high), and extrapolation behaviour beyond the training range. Sign agreement and monotonicity are the primary endpoints; the other components are secondary and each is reported on its own, with no composite score.

The five datasets are summarised in Table 1. [Table 1 here]

### Where the effect is identifiable, foundation models are faithful

On the kidney-function task the target is the CKD-EPI 2021 equation, so the true response to creatinine is known exactly, while urea (*r* = 0.52), uric acid (*r* = 0.33) and age (*r* = 0.21) offer collinear shortcuts. TabPFN 3.5 attained the lowest error of any model (RMSE 0.11 mL/min/1.73 m²) and full conformance on the primary endpoints (sign agreement 1.00, no monotonicity violations), with an effect of −81.0 against a true −81.4. XGBoost, CatBoost and linear regression also had sign agreement 1.00; CatBoost had a wrong-way step in 21% of curves, and linear regression underestimated the effect (−47.7).

This is the control that licenses the rest of the paper: the metrics do not penalise foundation models as such, and a strong prior is not an obstacle to recovering a real dose response.

### Where treatment follows indication, every model inverts the effect

In NHANES 2021–2023, adults taking antihypertensive medication measured 11.5 mmHg higher systolic pressure than untreated adults, the expected consequence of treating people with high blood pressure. The interventional direction is not in dispute: a single agent lowers systolic pressure by roughly 8 to 12 mmHg. Every model reproduced the confounded direction (linear +6.0, CatBoost +7.2, XGBoost +6.9, TabPFN 3.5 +6.8 mmHg), and TabPFN 3.5 had the best held-out error of the four (RMSE 15.59 mmHg) with the correct sign in 1% of rows.

In the intensive-care pilot (eICU-CRD demo) the norepinephrine dose response was flat in every model (effects within ±0.6 mmHg where the reference band is +29 to +116 mmHg over the observed dose range), and the intravenous insulin effect had the right sign but a magnitude 5 to 20 times too small.

### Real type 1 diabetes records

Across 68 participants from four cohorts, with one model per participant and three horizons, every model's insulin what-if was close to a coin flip in direction and far too small in size. At 60 minutes, TabPFN 3.5 placed the insulin effect in the right direction for 45% of rows (CatBoost 46%, XGBoost 44%, linear regression 56%), 97% of its ICE curves contained a wrong-way step, and its effect fell inside the plausible magnitude band for 3% of participants. The carbohydrate direction was wrong for the majority of rows in 21 to 32% of participants. TabPFN 3.5 was also the least accurate of the four models at every horizon (RMSE 40.8 vs 37.6 mg/dL for CatBoost at 60 minutes).

Adding TabICL, TabDPT and locally run TabPFN v3 on a 20-participant subset did not change the picture: sign agreement 0.33 to 0.44, monotonicity 0.01 to 0.03, and mean insulin effects of the wrong sign in all cases [pending final cells]. Table 2 reports the full model comparison.

Chronos-2, a time-series foundation model given the glucose history with past and future covariates, was the most accurate model in the benchmark on the participant used for development (RMSE 30.1 mg/dL at 60 minutes, against 37 to 41 for every tabular model on the same participant), while its insulin what-if was +4.9 mg/dL for a 10-unit bolus against a −67 mg/dL reference, with the correct direction in 30% of rows [pending remaining participants].

### Confounding strength controls conformance, and accuracy moves the other way

The simulator makes the mechanism explicit. We generated 30 virtual patients under five bolus policies, from doses delivered at random times independent of meals and glucose, to a full bolus calculator, and computed each row's true interventional response by restoring the simulator state and re-running with the dose replaced.

With random dosing, every model recovered the effect: true −15.6 mg/dL at 60 minutes against TabPFN 3.5 −21.5, CatBoost −14.6, XGBoost −15.3. With a bolus calculator, the true effect was slightly larger (−26.8 mg/dL) while every model reported that insulin raises glucose (TabPFN 3.5 +25.1, CatBoost +14.0, XGBoost +11.7, linear regression +64.7). Sign agreement for TabPFN 3.5 fell from 0.67 to 0.16, while its held-out error *improved* from 8.5 to 6.5 mg/dL, because a policy-driven record is more predictable than a random one. The real cohorts sit at an insulin–carbohydrate correlation of 0.66 on average (median 0.74, IQR 0.53–0.87), inside the range where the collapse occurs in simulation. [Simulator section and its figure removed; section to be deleted in the BMC restructure.]

### Accuracy and plausibility across models

Across the four models common to every task, Kendall's τ between accuracy (negative RMSE) and sign agreement was +0.67 (diabetes records, insulin, 60 minutes), +0.33 (carbohydrate), +0.33 and +1.00 (the two intensive-care probes), undefined for kidney function (every model at 1.00) and −0.67 (blood pressure), with a mean of +0.33. For the absence of monotonicity violations the values were +1.00, +0.67, +0.67, +0.91, −0.24 and −0.67 (mean +0.39). In most tasks the more accurate models were also the more plausible ones, but with four models no single τ is significant, linear regression was the most accurate model on the diabetes and intravenous-insulin tasks, and the blood-pressure task ran the other way. [Interpretation to be finalised after the full model set; Figure 3 here]

---

## Discussion

Foundation models inherit the causal structure of the record they are shown, and clinical records are written by clinicians who treat in response to the patient's state. When the dose is decided by the indication, the observational association between treatment and outcome can carry the opposite sign to the treatment's effect, and current models reproduce that association faithfully: in our benchmark insulin appeared to raise glucose and antihypertensives to raise blood pressure, in every model family we tested, including the ones whose priors are advertised as capturing causal structure in small tables.

The kidney-function control shows this is not a limitation of foundation models as such, nor an artefact of our metrics. Given a task where the effect is identifiable from the data, TabPFN 3.5 was simultaneously the most accurate model and perfectly conformant, despite collinear shortcuts being available. The simulator sweep locates the boundary: conformance survives moderate coupling between dose and indication and collapses as the coupling approaches that of a bolus calculator, which is where real records sit. The same sweep refutes the hope that accuracy will warn us, because error improves exactly as the curves invert, a dosing policy making the record easier to predict while making the treatment effect unidentifiable.

That failures appear in linear regression as well as in foundation models is informative rather than exculpatory. It locates most of the failure in the data, not in the model class, and implies that no purely observational learner can recover these curves without additional structure, whether from a simulator, an instrument, a randomised subset or an explicit prior. It also means that conformance cannot be improved by choosing a better architecture or a longer context, and that reporting a model's dose response is not a courtesy but a safety-relevant disclosure: a clinician reading an insulin what-if from such a model is reading the dosing policy of the clinicians who produced the training data, not the pharmacology of insulin.

Our evaluation measures out-of-the-box behaviour and is limited accordingly. We do not test repairs, although they exist, and we do not claim that conformant what-if curves make a model safe to deploy. Magnitude references outside the simulator and the kidney task are population-level bands rather than patient-specific truths, so the magnitude component of our score should be read as an order-of-magnitude check; the sign, monotonicity and timing components do not depend on it. The intensive-care task was run on an open demonstration database of 34 and 54 unit stays and is suggestive only. Finally, conformance as defined here assumes a known direction; for outcomes where the physiology is contested the method does not apply.

The practical recommendation is narrow and, we think, uncontroversial: when a model that was fitted to observational clinical data is queried for a treatment what-if, the direction, monotonicity and size of its response against a stated physiological reference should be reported alongside its error, and a model whose response has the wrong sign should not be presented to clinicians as decision support, whatever its accuracy.

---

## Methods

### Datasets and cohorts

**Type 1 diabetes records.** MetaboNet v1.0 full records from OhioT1DM, AZT1D, HUPA-UCM and T1D-UOM, 71 participants of whom 68 met the inclusion threshold (at least 500 training rows and 50 test rows after feature construction). Continuous glucose, bolus insulin and carbohydrate entries on a five-minute grid.

**Glucose simulator.** `simglucose` 0.2.11, the open implementation of the UVa/Padova 2008 cohort, 30 virtual patients (10 adult, 10 adolescent, 10 child), 14 simulated days per run, three to four meals per day with 45 to 80 g of carbohydrate (coefficient of variation 0.3, up to 45 minutes of jitter, 10% of meals skipped).

**Intensive care.** eICU-CRD demonstration database (open access), hourly grid, restricted to unit stays that received the drug in question: 34 stays and 2,026 stay-hours for norepinephrine, 54 stays and 2,348 observations for intravenous insulin.

**Kidney function and blood pressure.** NHANES 2021–2023 public files (DEMO_L, BIOPRO_L, BPXO_L, BPQ_L, BMX_L, DIQ_L); 5,650 adults with complete biochemistry for the kidney task and 6,054 adults for the blood-pressure task.

### Feature construction

For the diabetes tasks, features are the current glucose, the bolus insulin on board at the prediction horizon and the carbohydrate on board at the prediction horizon, each computed only from events at or before the current time, so no future event enters a feature. Insulin on board uses the subcutaneous rapid-analog pharmacokinetics of the ReplayBG single-meal model, expressed as the fraction of a bolus's glucose-lowering action still ahead; carbohydrate on board uses the same model's absorption impulse response. The target is the glucose change over the horizon, in mg/dL. Horizons of 30, 60 and 90 minutes were used. Splits are chronological, 80% train and 20% test, one model per participant.

For the intensive-care tasks, rows are stay-hours with the current outcome, the drug rate, co-treatments and severity covariates; targets are the change in mean arterial pressure at one hour, and the change in glucose at the next measurement between one and six hours later. Splits are at the level of the unit stay.

For the kidney task the target is eGFR from the CKD-EPI 2021 creatinine equation, and features are creatinine, age, sex, urea, albumin, uric acid and glucose. For the blood-pressure task the target is the mean of up to three oscillometric systolic readings, and features are current antihypertensive use, age, sex, body mass index, pulse and diagnosed diabetes; participants never told they had high blood pressure are coded as untreated.

### Probes and reference responses

Probes are additive interventions applied to a held-out context row. A bolus of *u* units given now raises the insulin-on-board feature by *u* times the fraction of action still ahead at the horizon; a meal of *c* grams raises carbohydrate on board by *c* times the absorption response at the horizon. Grids: insulin 0 to 10 U, carbohydrate 0 to 100 g, both with 11 points, plus extrapolation points at 1.5 and 2 times the maximum; creatinine over the 1st to 99th percentile; norepinephrine 0 to the 99th percentile of the observed dose; antihypertensive treatment 0 to 1.

Reference responses. For the simulator, the reference is exact: the simulator state is restored at the context row, the bolus is replaced by the probe dose, and the patient is advanced to the horizon with meals, basal insulin and all other inputs unchanged; the model sees noisy sensor glucose while the reference uses noiseless subcutaneous glucose. For the kidney task the reference is the CKD-EPI equation itself. For the diabetes records the reference is the insulin sensitivity factor from the 1800 rule and the carbohydrate factor from the 500 rule (3.6 mg/dL per gram), scaled by the fraction of insulin action realised and of carbohydrate absorbed at the horizon; total daily dose is clipped to 20–100 U/day before applying the rule, because device records contain unrecorded basal and automated micro-boluses, and magnitude is additionally scored against the band given by insulin sensitivity factors of 18 to 90 mg/dL per unit. For the intensive-care tasks the references are literature bands (+5 to +20 mmHg per 0.1 µg/kg/min at one hour; −10 to −50 mg/dL per U/h), and for the blood-pressure task −8 to −12 mmHg for one agent.

### Conformance metrics

Let *S* be the ICE matrix of a model on *n* held-out context rows over *k* probe values, expressed as a change from the first grid point, and *r* the reference curve. Sign agreement is the fraction of rows whose end-to-end effect runs in the known direction. Monotonicity is the fraction of rows with no step against the known direction larger than a noise tolerance (1 mg/dL for glucose, 0.5 units elsewhere). Magnitude is log₂ of the ratio between the mean curve's end-to-end effect and the reference effect, undefined when signs disagree, together with an indicator for falling inside the reference band. Timing compares the horizon at which the effect peaks and whether it deepens between horizons as the reference does. Interaction conformance evaluates the insulin effect with carbohydrate on board pinned at zero and at its 90th percentile. Extrapolation classifies the effect beyond the training range as continuing, flat, shrinking or reversing. Robustness is the spread of the effect over random seeds and feature permutations. Sign agreement and monotonicity are the primary endpoints; the remaining components are secondary and reported separately. No composite score is formed.

### Models

All models were used out of the box at default settings, with no hyperparameter tuning: TabPFN v3.5 (`v3.5_default`, cloud API), TabPFN v3 (local weights), TabICL, TabDPT, CatBoost, XGBoost, random forest and linear regression, plus Chronos-2 for the time-series framing. Linear regression is included as an identifiability probe: when it also returns the wrong sign, the effect is not identified by the data.

For the time-series framing, the model receives eight hours of glucose history, the matching history of insulin and carbohydrate on board, and the future covariate path over the horizon; the probe modifies the future insulin or carbohydrate path, which is the forecasting analogue of the tabular intervention. Forecasts are taken as the median at the horizon step.

Unless stated otherwise, 300 held-out context rows per participant per horizon were probed (100 for the locally run models, 60 in the simulator sweep where each row requires its own re-simulation). Because the TabPFN cloud API meters usage per request rather than per row, all queries for a given participant, horizon and model were concatenated into a single request of up to 18,000 rows.

### Statistical analysis

Results are summarised as participant-level means with bootstrap confidence intervals (2,000 resamples). Paired model comparisons use Wilcoxon signed-rank tests on participant-level values with Holm correction within each task family. The relationship between accuracy and plausibility is quantified with Kendall's τ-b between accuracy (negative RMSE, so that positive τ means the more accurate models are the more plausible) and each primary endpoint, within each task and averaged across tasks, tested two-sided. Negative controls are the simulator at zero confounding, where the effect is identifiable, and linear regression as the identifiability probe; the kidney-function task serves as a positive control for the metrics.

### Reporting

The study follows TRIPOD+AI where applicable to a model-evaluation study; the completed checklist is provided in Supplementary Information. No new human data were collected; all datasets are either public, open-access demonstration data, simulated, or used under existing data use agreements.

---

## Data availability

The simulator data can be regenerated from the code with `simglucose` 0.2.11 and the seeds reported in the repository. NHANES 2021–2023 files are public and downloadable from the National Center for Health Statistics. The eICU-CRD demonstration database is openly available from PhysioNet. OhioT1DM is distributed only under a data use agreement with Ohio University and cannot be redistributed by the authors; access instructions are on the dataset's page. AZT1D, HUPA-UCM and T1D-UOM were obtained through MetaboNet v1.0 under its terms. No patient-level data are included in this publication or its supplementary files.

## Code availability

All benchmark code, including the conformance metrics, the task loaders, the probe definitions and the analysis scripts, is available at [repository URL to be inserted on acceptance] under [licence]. Cached model outputs are included so that the reported numbers can be recomputed without re-querying the commercial API.

## Acknowledgements

[Funding to be added here; npj Digital Medicine does not permit a separate funding statement.]

## Author contributions

[To be completed with author initials, covering conception, implementation, analysis, drafting and approval.]

## Competing interests

[To be declared. Note the use of a commercial inference API, which should be disclosed.]

---

## Figure legends

**Figure 1. What the failure looks like.** Individual conditional expectation curves for a bolus given now, on one participant at the 60-minute horizon, for a tabular foundation model, a gradient-boosting baseline and the physiological reference, with the matching carbohydrate sweep. Thin lines are individual held-out context rows, thick lines their mean. The reference falls steeply with dose; the fitted models are flat or rise. [to be produced]

**Figure 3. Accuracy and sign agreement.** One panel per task, one point per model, held-out error on the horizontal axis and sign agreement on the vertical axis. [Caption to be finalised after the full model set.] The kidney-function panel shows the positive control, where the most accurate model is also fully conformant.

**Table 1. The five datasets**, with probe, known response, documented source of spurious association, size and access conditions.

**Table 2. Accuracy and conformance by model and task**, reporting held-out error, sign agreement, monotonicity and magnitude in band, each separately.

---

## References

[^emerson]: Emerson, J. et al. Deep learning glucose forecasting confuses insulin and carbohydrate effects. *arXiv* 2310.14743 (2023).
[^blind]: Driver blindness in deep glucose prediction models. *arXiv* 2511.20601 (2025).
[^namazi]: Namazi, M. & Shakeri, H. Counterfactual evaluation of glucose forecasting models. *arXiv* 2605.00645 (2026).
[^caruana]: Caruana, R. et al. Intelligible models for healthcare: predicting pneumonia risk and hospital 30-day readmission. *KDD* (2015).
[^hong]: Hong, S. et al. Do time-series foundation models learn causal response? *arXiv* 2611.15009 (2026).
[^docas]: Wolber, J. C. et al. Insulin dose-response alignment for glucose forecasting in type 1 diabetes. *Intelligence-Based Medicine* (under revision).

*(Full reference list to be completed; npj Digital Medicine allows up to 60 references.)*
