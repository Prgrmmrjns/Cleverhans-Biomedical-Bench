# A plausibility audit of foundation models across clinical domains

**Draft v0.2, 29 November 2026. Target: BMC Medical Research Methodology, collection "Real-world evidence and data quality in healthcare".**
Single source for `main.tex` (run `python build.py`). Results cover linear regression, CatBoost, XGBoost and TabPFN 3.5; every other foundation model and every fine-tuned condition is marked [pending]. Interpretive statements marked [to be finalised] wait for the full model set (pre-registered as open).

---

## Authors (to confirm)

J. C. Wolber^1^, [co-authors to confirm], A. Schuppert^1^

^1^ [Institute, City, Country]

Corresponding author: J. C. Wolber ([email])

---

## Abstract

**Background:** Tabular and time-series foundation models are adopted on the strength of accuracy benchmarks. In clinical records, treatment is given in response to the patient's state, so a model queried with a what-if question ("what happens to this patient's blood pressure if treatment starts?") can return the confounded association rather than the physiological effect. Accuracy benchmarks do not test for this, and existing plausibility checks cover single tasks and task-specific models.

**Methods:** We audited foundation models and conventional baselines on five clinical datasets from different domains, each with a known effect direction: type 1 diabetes records (insulin and carbohydrate on glucose), kidney function (creatinine on estimated glomerular filtration rate, a positive control with an exact reference), blood pressure (antihypertensive treatment), critical care (norepinephrine, intravenous insulin) and anaesthesia (propofol on the bispectral index, phenylephrine on arterial pressure). Each model's response was probed with partial dependence and individual conditional expectation curves. The primary endpoints were sign agreement and the monotonicity violation rate; magnitude, extrapolation and other components were reported separately, with no composite score. The study was pre-registered (https://osf.io/shwqk).

**Results:** [to be finalised with the full model set] On the positive control every model recovered the direction, and TabPFN 3.5 was both the most accurate model and fully plausible. Where treatment followed indication the picture changed: for antihypertensive treatment every model reproduced the confounded direction (sign agreement 0.00–0.18), and for insulin in type 1 diabetes the direction was close to a coin flip (0.44–0.56). In the confirmatory anaesthesia cohort (2,654 propofol and 115 phenylephrine cases), every model recovered the direction (sign agreement 0.92–1.00), but the flexible models' curves contained wrong-way steps in 26–99% of rows and the propofol effect was about ten times smaller than the pharmacological reference. Across tasks, more accurate models were not reliably more plausible.

**Conclusions:** [provisional] Foundation models can be accurate yet physiologically implausible. Plausibility should be reported alongside accuracy whenever a model fitted to clinical records is used to answer what-if questions, and model documentation should state that such queries are not causal.

**Keywords:** foundation models; tabular foundation models; clinical prediction; confounding by indication; physiological plausibility; partial dependence; model evaluation; real-world data

---

## Background

Tabular foundation models such as TabPFN [@hollmann2025], TabICL [@tabicl2025] and TabDPT [@tabdpt2024] are pretrained on large collections of synthetic or real tables and predict on a new table without task-specific training. Time-series foundation models such as Chronos-2 [@chronos2025] do the same for forecasting. On public benchmarks they match or exceed tuned gradient boosting, and they are being proposed for clinical prediction on electronic health records, intensive-care monitoring and diabetes data. The benchmarks on which they are ranked measure one thing: held-out predictive accuracy.

Clinical use asks more of a model. Clinicians and decision-support tools query models with what-if questions: what happens to this patient's glucose if four units of insulin are given now, or to this patient's blood pressure if antihypertensive treatment starts. Any regression model answers such a question when a feature is changed and the prediction recomputed, and the answer looks like a dose response. Whether it is one depends on the data, not on the model's accuracy. In routinely collected clinical data, treatment is decided by the patient's state: insulin boluses are sized to meals, vasopressors are titrated to hypotension, propofol is titrated to the depth of anaesthesia, and antihypertensives are prescribed to people with high blood pressure. This confounding by indication can make the observational association between a treatment and its outcome differ in size, shape or even sign from the treatment's physiological effect. A model that reproduces that association is a good forecaster and a misleading advisor.

The literature on prediction under intervention has made this point for clinical prediction models in general [@vangeloven2020; @dickerman2020]. A scoping review concluded that methods for predictions under hypothetical interventions exist but that their validation is still in its infancy [@lin2021]. For machine-learning models the formal link is known: a partial dependence plot [@friedman2001] equals the backdoor adjustment formula when the features held fixed block every confounding path, so it estimates an interventional effect only under that assumption [@zhao2021].

Failures of physiological plausibility have been documented for individual models and tasks. A recurrent network trained on open-source artificial pancreas data confused the effects of insulin and carbohydrate [@emerson2023]; deep glucose forecasters largely ignore insulin and meals [@driverblind2025]; task-aware evaluation of glucose forecasters found counterfactual responses inconsistent with physiology [@namazi2026]; a physiology-informed network for [TO VERIFY FROM FULL TEXT] checked the direction of its responses separately from accuracy [@phynet2026]; and in the classic pneumonia example a history of asthma appeared protective because those patients were treated aggressively [@caruana2015]. Each of these studies examined one clinical task, usually with the authors' own model and a few baselines. Outside medicine, time-series foundation models have been tested for causal response to price changes under confounding [@hong2026].

What is missing is a systematic audit of the foundation models that are now being adopted, across clinical domains with different sources of confounding, with a positive control showing that the metrics can be satisfied. We report such an audit. We ask how physiologically plausible foundation models are, out of the box and after plain task fine-tuning, on five clinical datasets from different domains, and whether the more accurate models are also the more plausible ones. The study has two aims: to describe how foundation models fare, and to propose how physiological plausibility can be evaluated in practice.

## Methods

### Study design and registration

This is a pre-registered evaluation study of existing models on existing data. The protocol, hypotheses, endpoints, probe grids, reference responses and analysis plan were registered on the Open Science Framework on 28 November 2026 (https://osf.io/shwqk), before the confirmatory runs. Pilot analyses of four models on four of the five datasets had been run and inspected before registration; they are reported in full and labelled exploratory. All cells run after registration are confirmatory: every model on the anaesthesia dataset, every foundation model other than TabPFN 3.5 on every dataset, and every fine-tuned condition. Deviations from the registration are listed in Additional file 1. Reporting follows TRIPOD+AI where applicable to a model-evaluation study [@collins2024].

### Datasets

The five datasets cover five clinical domains (Table 1). Each was chosen because the direction of the probed effect is not in doubt and because the data contain a documented route by which the observational association can differ from the physiological effect.

**Type 1 diabetes.** MetaboNet v1.0 full records from OhioT1DM [@marling2020], AZT1D, HUPA-UCM and T1D-UOM: continuous glucose, bolus insulin and carbohydrate entries on a five-minute grid. Of 71 participants, 68 had at least 500 training and 50 test rows after feature construction. Boluses are sized to meals, so insulin on board and carbohydrate on board are correlated (mean correlation 0.66 across participants).

**Kidney function (positive control).** NHANES 2021–2023, 5,650 adults with complete biochemistry. The outcome is the estimated glomerular filtration rate from the CKD-EPI 2021 creatinine equation [@inker2021], so the true response to creatinine is known exactly, while urea, uric acid and age offer correlated shortcuts.

**Blood pressure.** NHANES 2021–2023, 6,054 adults with at least one valid oscillometric systolic reading; 30% reported current antihypertensive treatment. Treated adults measured 11.5 mmHg higher than untreated adults, the expected result of treating people with high blood pressure.

**Critical care.** eICU Collaborative Research Database demonstration subset [@pollard2018], hourly grid, unit stays that received the drug: 34 stays for norepinephrine and 54 for intravenous insulin. Doses are titrated to severity. The full database will replace the demonstration subset if credentialed access is granted before the registered cut-off date [pending].

**Anaesthesia.** VitalDB [@lee2022vitaldb], 6,388 non-cardiac surgical cases with high-resolution vital signs and infusion-pump records, accessed through the public VitalDB web interface. Adults under general anaesthesia lasting at least 60 minutes were eligible, and the maintenance phase (15 minutes after the start to 15 minutes before the end of anaesthesia) was summarised to a one-minute grid. For the propofol task, cases with target-controlled propofol infusion and a bispectral index (BIS) monitor were included and cases with any volatile anaesthetic above 0.1% were excluded, leaving 2,654 cases from 2,603 patients; minutes with BIS signal quality below 50 or suppression ratio above 10% were dropped. For the vasopressor task, cases with a phenylephrine infusion and an arterial line were included (115 cases from 110 patients), and minutes with mean arterial pressure (MAP) outside 20–200 mmHg were dropped. Propofol is titrated to BIS and phenylephrine is started when pressure falls, so in both tasks the dose follows the outcome.

### Features and outcomes

Every task predicts a change in the outcome from the current state, and every feature is computed only from information available at prediction time.

- **Type 1 diabetes:** current glucose, bolus insulin on board and carbohydrate on board at the horizon, from the subcutaneous insulin and meal-absorption model of ReplayBG [@cappon2023]; outcome the glucose change at 30, 60 (primary) and 90 minutes; one model per participant, chronological 80/20 split.
- **Kidney function:** creatinine, age, sex, urea, albumin, uric acid and glucose; random 80/20 split.
- **Blood pressure:** antihypertensive use, age, sex, body mass index, pulse and diagnosed diabetes; outcome mean systolic pressure; random 80/20 split.
- **Critical care:** current outcome, drug rate, co-treatments and severity covariates; outcome the MAP change at one hour, or the glucose change at the next measurement one to six hours later; split by unit stay.
- **Anaesthesia, propofol:** current BIS, propofol effect-site concentration (Ce) from the pump's pharmacokinetic model, remifentanil Ce, MAP, heart rate, age, sex and weight; outcome the BIS change at 5 (primary) and 10 minutes. A secondary probe uses the infusion rate (mg/kg/h) in place of Ce, with the 10-minute horizon primary.
- **Anaesthesia, phenylephrine:** current MAP, phenylephrine and norepinephrine rates, heart rate, propofol and remifentanil Ce, minimum alveolar concentration, age, sex and weight; outcome the MAP change at 5 (primary) and 2 minutes.

The anaesthesia tasks were split by patient, 70% for training. Missing covariates were imputed with training-split medians for models that cannot handle missing values (linear regression) and passed as missing to the others.

### Models

Foundation models (Table 3): TabPFN 3.5, TabICLv2, TabDPT, Mitra-2, LimiX-2 and Kumo Tabular on all five datasets, and the time-series models Chronos-2, TimesFM 3.0 and Timestral on the three datasets with time structure (type 1 diabetes, critical care, anaesthesia). Baselines: linear regression, CatBoost [@prokhorenkova2018] and XGBoost [@chen2016]. Every model was used out of the box with default settings. Models with an official fine-tuning path (TabPFN 3.5, TabICLv2, Mitra-2, Chronos-2) were additionally fine-tuned on each task's training split with their documented default settings and the task's own loss, with no physiological or causal term. Time-series models received the outcome history with past and known-future covariates; the probe modified the future covariate path, and the median forecast at the horizon step was used.

Linear regression serves as an identifiability probe. Its response curve is a straight line, so it cannot violate monotonicity and its sign agreement is the sign of one coefficient. When linear regression adjusted for the same features also has the wrong sign, the failure lies in the data rather than in the flexible model.

### Plausibility probes

For each task, a probe is a clinically meaningful change to one feature of a held-out row, with all other features at their observed values (Table 1). Sweeping the probe over an 11-point grid gives one individual conditional expectation (ICE) curve per row [@goldstein2015]; their mean is the partial dependence curve [@friedman2001]. Curves are expressed as the change from the first grid point. Three hundred held-out rows were probed per task (per participant in type 1 diabetes). Grids: insulin 0–10 U and carbohydrate 0–100 g, added to the on-board features in proportion to the action or absorption realised at the horizon; creatinine over its 1st–99th percentile; antihypertensive treatment 0 or 1; drug rates from 0 to the 99th percentile of minutes with the drug running; propofol Ce 1.5–5 µg/mL. For continuous probes, points at 1.5 and 2 times the training maximum test extrapolation.

Under the backdoor reading of partial dependence [@zhao2021], a probe curve estimates the interventional effect only if the features held fixed block all confounding paths between treatment and outcome. We state this assumption for each task rather than assume it holds; the causal checks below test it.

### Endpoints

The two primary endpoints were chosen because they need only the known direction of the effect, not its size.

1. **Sign agreement:** the fraction of ICE curves whose end-to-end effect runs in the known direction. Curves whose absolute effect is below a noise tolerance are excluded and reported as the flat fraction.
2. **Monotonicity violation rate:** the fraction of ICE curves with at least one step against the known direction larger than the tolerance.

Tolerances were 1 mg/dL for glucose, 0.5 mL/min/1.73 m^2^ for kidney function and 0.5 units (mmHg or BIS) elsewhere.

Secondary endpoints, each reported separately: magnitude (log~2~ ratio of the mean effect to the reference effect, and whether the effect falls inside a reference band); timing across horizons and interaction with the confounded partner feature (type 1 diabetes); extrapolation (continues, flat, shrinks or reverses); and robustness across seeds and feature permutations. No composite score was formed: the components measure different properties, and any weighting would be arbitrary.

Reference responses (Additional file 2): kidney function, the CKD-EPI 2021 equation (exact); insulin, an insulin sensitivity band of 18–90 mg/dL per unit from the 1800 rule, scaled by insulin action at the horizon; carbohydrate, 3.6 mg/dL per gram, scaled by absorption; antihypertensive treatment, −8 to −12 mmHg for one agent; norepinephrine, +5 to +20 mmHg per 0.1 µg/kg/min; intravenous insulin, −10 to −50 mg/dL per U/h; propofol, a BIS fall of 23–44 units from Ce 2 to 4 µg/mL, the envelope of a sigmoid Emax model over published parameter ranges [@sahinovic2018; @eleveld2018]. No published magnitude exists for propofol infusion rate or phenylephrine infusion rate, so these probes are direction-only.

Accuracy was measured as root-mean-square error (RMSE) and mean absolute error on held-out rows.

### Causal checks

Three pre-specified checks separate failures of the data from failures of the model [pending]:

- **Overlap:** for each probe point, the density ratio of the probed rows to the training distribution, estimated with a cross-fitted classifier; sign agreement is compared between the lowest and highest overlap tertiles.
- **Identification reference:** double machine learning [@chernozhukov2018] (partially linear model, gradient-boosted nuisance models, five-fold cross-fitting), adjusting for the documented confounders of each task. A failure is classed as data-side where this reference also has the wrong sign, and as model-side where it has the right sign.
- **Refutation:** a placebo treatment (the probe feature permuted in the training data), a dummy outcome (the outcome replaced by noise) and a negative-control outcome the probe cannot affect (the outcome change before the prediction time); the expected effect is zero in each.

### Statistical analysis

Endpoints are reported as participant-level (type 1 diabetes) or task-level values with 95% bootstrap confidence intervals (2,000 resamples of participants, patients or stays). Six hypotheses were registered (Additional file 1). The relationship between accuracy and plausibility (H2) is Kendall's τ-b between accuracy (negative RMSE) and each primary endpoint across the models evaluated on a task, with an exact two-sided permutation p-value; positive τ means the more accurate models are also the more plausible ones. Fine-tuned and out-of-the-box conditions are compared with Wilcoxon signed-rank tests (type 1 diabetes) or paired bootstrap. Holm correction is applied within each hypothesis family at α = 0.05. Responses from commercial inference interfaces were cached, so every number can be recomputed without querying them again.

## Results

### Positive control: kidney function

On the kidney-function task, where the response to creatinine is exact, every model recovered the direction (sign agreement 1.00 for all four models; Figure 2). TabPFN 3.5 was the most accurate model (RMSE 0.11 mL/min/1.73 m^2^, against 0.77 for CatBoost, 0.98 for XGBoost and 9.05 for linear regression) and recovered the size of the effect almost exactly (−81.0 against a true −81.4 over the creatinine range), with no monotonicity violations. CatBoost's curves had a wrong-way step in 21% of rows, and linear regression underestimated the effect (−47.7). The metrics therefore do not penalise foundation models as such, and a pretrained prior did not prevent recovery of a real dose response despite correlated shortcuts in the data. [Exploratory; other foundation models pending.]

### Primary endpoints across domains

Figure 2 shows both primary endpoints for every model and task. The tasks fell into three groups.

**The confounded direction was reproduced.** For antihypertensive treatment, every model returned the observational direction: treatment appeared to raise systolic pressure by 6.0 (linear regression) to 7.2 mmHg (CatBoost), and sign agreement was 0.00–0.18. TabPFN 3.5 was the most accurate model on this task (RMSE 15.59 mmHg) and had the correct sign in 1% of rows. For insulin in type 1 diabetes at 60 minutes, sign agreement was 0.44–0.56, close to a coin flip, and the insulin direction was wrong for most rows in 57% of participants for TabPFN 3.5 (CatBoost 57%, XGBoost 59%, linear regression 44%). Carbohydrate fared somewhat better (sign agreement 0.63–0.68). For norepinephrine in critical care, the dose response was flat in every model (mean effect within ±0.6 mmHg over the observed dose range, against a reference of +29 to +116 mmHg). [Exploratory.]

**The direction was recovered.** For intravenous insulin in critical care, sign agreement was 0.89–1.00, although the effect was 5–20 times smaller than the reference band (exploratory). In the confirmatory anaesthesia cohort (Table 2), sign agreement was 0.92–1.00 for all four models on all three primary probes. Linear regression, adjusting for the current BIS or MAP, also had the correct sign, so the adjustment set in these tasks appears to block most of the titration path.

**The shape was implausible even when the direction was right.** In most tasks (Figure 1), CatBoost, XGBoost and TabPFN 3.5 produced curves with at least one step against the known direction in most rows. For propofol Ce, the monotonicity violation rate was 0.96 (95% CI 0.94–0.98) for CatBoost, 0.99 (0.97–1.00) for XGBoost and 0.99 (0.98–1.00) for TabPFN 3.5, and similar values held for the infusion-rate probe, where the mean curves of CatBoost and TabPFN 3.5 reversed above about 12 mg/kg/h. Phenylephrine was the exception for TabPFN 3.5, whose curves violated monotonicity in 26% of rows (15–39%) against 77% for CatBoost and 89% for XGBoost. In type 1 diabetes, 97% of TabPFN 3.5's insulin curves contained a wrong-way step (CatBoost and XGBoost 94%).

[Other tabular and time-series foundation models: pending.]

### Magnitude and extrapolation

Magnitude was rarely plausible. In anaesthesia, the BIS change from propofol Ce 2 to 4 µg/mL was −2.6 (linear regression), −2.7 (CatBoost), −2.9 (XGBoost) and −3.1 BIS units (TabPFN 3.5) at 5 minutes, against a reference band of −23 to −44; no model was inside the band at either horizon. In type 1 diabetes, TabPFN 3.5's insulin effect fell inside the reference band for 3% of participants at 60 minutes (linear regression 24%).

Beyond the training range, CatBoost and XGBoost were flat in every anaesthesia task, as tree ensembles must be, and linear regression continued by construction. TabPFN 3.5 continued to rise for phenylephrine and stayed flat for propofol. The training maximum of the propofol infusion rate (257 mg/kg/h, against a 99th percentile of 15 among running minutes) reflects boluses or recording artefacts, so extrapolation of the rate probe is uninformative.

### Fine-tuned versus out of the box

[Pending: TabPFN 3.5, TabICLv2, Mitra-2 and Chronos-2 after plain task fine-tuning.]

### Accuracy versus plausibility

Across the four models, the most accurate model differed between tasks: linear regression on type 1 diabetes and intravenous insulin, CatBoost on both propofol probes, and TabPFN 3.5 on kidney function, blood pressure, norepinephrine and phenylephrine (Figure 3). Kendall's τ between accuracy and sign agreement ranged from −0.67 (blood pressure) to +1.00 (intravenous insulin), with a mean of +0.29 over eight tasks (undefined for kidney function, where every model scored 1.00). For the absence of monotonicity violations τ ranged from −0.67 to +1.00 (mean +0.41 over nine tasks). In the three confirmatory anaesthesia tasks, τ was 0.00 to +0.33 for sign agreement and +0.33 to +0.67 for monotonicity; with four models the smallest attainable two-sided p-value is 0.08, and none was below 0.33. [To be finalised: H2 is tested once all models have been run.]

### Overlap, identification reference and refutation

[Pending.]

## Discussion

### Main findings

[To be finalised after the full model set.] In five clinical domains, the models we have evaluated so far, including the tabular foundation model TabPFN 3.5, were accurate in the conventional sense but often physiologically implausible when queried with what-if questions. Three patterns emerged. Where the effect was identifiable from the data, as for creatinine and kidney function, the foundation model was both the most accurate and fully plausible. Where treatment followed an indication that the features did not capture, as for antihypertensive treatment and insulin in type 1 diabetes, every model reproduced the confounded association, whatever its accuracy. Where the features captured the indication, as in anaesthesia, the direction was recovered, but the flexible models' curves were jagged and the effect an order of magnitude too small.

The second and third patterns are the clinically relevant ones. A sign error is visible to a clinician who knows the pharmacology; a non-monotone curve or an effect ten times too small is not, and an accurate model gives no warning of either. Accuracy and plausibility were not reliably related: the most accurate model was the most plausible on some tasks and the least plausible on others. [To be finalised with the H2 test.]

### Relation to previous work

Previous studies found implausible responses in individual glucose forecasters [@emerson2023; @driverblind2025; @namazi2026] and in physiology-informed networks [@phynet2026], each on a single task. Our results show that the problem is not specific to diabetes, to recurrent networks or to models trained from scratch: it appears across domains and in a pretrained foundation model. They also support the argument from the prediction-under-intervention literature that a model fitted to observational data answers an observational question unless the design makes it answer an interventional one [@vangeloven2020; @dickerman2020; @lin2021]. The backdoor reading of partial dependence [@zhao2021] explains the pattern across tasks: probe curves were plausible in direction where the held-fixed features plausibly block the confounding path, and implausible where they do not.

### Why audit foundation models, if confounding is a property of the data?

The strongest objection to this study is that confounding by indication is a property of observational data, and that no model can be blamed for learning it. We answer it in three parts. First, foundation models are what is being adopted: they are marketed as ready to use without tuning, and their documentation and benchmarks report accuracy alone. An audit of what users actually receive is needed regardless of where the failure originates. Second, the design separates data-side from model-side failure: linear regression on the same features, and the pre-registered identification reference and overlap diagnostics, show whether the effect is identifiable from the data at all. Where linear regression recovered the direction and a flexible model did not, or where the direction was right but the curve was non-monotone, the failure lies with the model. Third, pretrained priors could help or hurt. The kidney-function control shows that a foundation model can recover a physiological response exactly when the data allow it; whether pretraining also makes models more robust to confounding, or less, is an empirical question that only an audit like this can answer.

### Recommendations

For model developers: report sign agreement and the monotonicity violation rate on a plausibility benchmark with known effect directions alongside accuracy, and include a positive control. The probes need only the direction of each effect, which is rarely in doubt.

For model documentation and interfaces: model cards and prediction interfaces should state that what-if queries return the association in the training data, not the effect of an intervention, unless the model was built and validated for interventional prediction.

For clinicians and those evaluating models for clinical use: a dose response read from a model fitted to clinical records reflects how clinicians treated, as much as how the treatment acts. It should not be presented as decision support unless its direction, shape and size have been checked against physiology.

### Strengths and limitations

The study was pre-registered, covers five clinical domains, includes a positive control with an exact reference, reports every component separately, and caches all commercial model outputs for reproducibility.

The main limitation is the magnitude reference. Outside kidney function, reference effects are population-level bands from the literature, not patient-specific truths, and for two anaesthesia probes no band exists. Magnitude is therefore a secondary endpoint, and the bands are varied in a sensitivity analysis; the primary endpoints need only the direction. Second, partial dependence and ICE probes hold the other features at their observed values, which may produce combinations never seen in the data; the overlap diagnostics quantify this. Third, the pump-reported propofol Ce is itself the output of a pharmacokinetic model, which is why the infusion-rate probe was kept as a model-independent check. Fourth, the critical-care analysis uses a demonstration subset of 34 and 54 stays unless credentialed access to the full database is granted in time. Fifth, sign agreement and monotonicity are necessary, not sufficient, conditions for plausibility, and a plausible curve does not make a model safe to deploy. Finally, the pilot results were seen before registration and are reported as exploratory; the anaesthesia results were first computed with code that deviated from the registration, a deviation corrected and reported before any confirmatory claim (Additional file 1).

### Future work

Simulation studies with exact interventional ground truth could locate the degree of confounding at which plausibility fails, although simulators carry their own assumptions, for example about individual insulin sensitivity. Plausibility can also be built in rather than audited: one approach generates synthetic training data from an assumed dose-response curve to align a forecaster with known physiology [@docas2026]. Whether such repairs carry over to foundation models is open.

## Conclusions

[Provisional, to be finalised with the pre-registered results.] Foundation models can be accurate on clinical tasks while fitting associations that run against, flatten or distort the physiological effect of treatment. Accuracy alone does not reveal this. Physiological plausibility, measured at least as sign agreement and monotonicity against known effect directions, should be evaluated and reported whenever such models are used to answer what-if questions on clinical data.

## Declarations

### Ethics approval and consent to participate
Not applicable. The study used existing de-identified datasets under their published terms (public, open-access, or under data use agreements). No new data were collected.

### Consent for publication
Not applicable.

### Availability of data and materials
NHANES 2021–2023 files are public (National Center for Health Statistics). The eICU-CRD demonstration database is openly available from PhysioNet. VitalDB is openly available (https://vitaldb.net). OhioT1DM is available under a data use agreement with Ohio University; AZT1D, HUPA-UCM and T1D-UOM were obtained through MetaboNet v1.0 under its terms. No patient-level data are included in this article. All code, cached model outputs and the pre-registration are available at [repository URL] and https://osf.io/shwqk.

### Competing interests
[To be completed.] The study used commercial inference interfaces (TabPFN, Kumo [pending]).

### Funding
[To be completed.]

### Authors' contributions
[To be completed (CRediT).]

### Acknowledgements
[To be completed.]

### Use of AI tools
[To be completed: statement on the use of AI assistance in coding and drafting.]

## Tables

Table 1. The five datasets. Each has a known effect direction and a documented source of spurious association.

| Domain | Dataset | Probe → outcome | Known direction | Source of spurious association | Size |
| --- | --- | --- | --- | --- | --- |
| Diabetes | MetaboNet T1D records | bolus insulin, carbohydrate → glucose change | insulin ↓, carbohydrate ↑ | boluses sized to meals | 68 participants |
| Nephrology (positive control) | NHANES 2021–2023 | creatinine → eGFR | ↓ (exact, CKD-EPI 2021) | correlated laboratory values | 5,650 adults |
| Cardiovascular | NHANES 2021–2023 | antihypertensive treatment → systolic pressure | ↓ 8–12 mmHg | treatment of high pressure | 6,054 adults |
| Critical care | eICU-CRD demonstration | norepinephrine → MAP; IV insulin → glucose | ↑; ↓ | titration to severity | 34; 54 stays |
| Anaesthesia | VitalDB | propofol Ce and rate → BIS; phenylephrine → MAP | ↓; ↑ | titration to BIS and hypotension | 2,654; 115 cases |

Note: For linear regression, CatBoost, XGBoost and TabPFN 3.5, the first four datasets were analysed before registration (exploratory) and anaesthesia after it (confirmatory). All other foundation models are confirmatory on every dataset [pending]. eGFR, estimated glomerular filtration rate; MAP, mean arterial pressure; BIS, bispectral index; Ce, effect-site concentration.

Table 2. Accuracy and primary endpoints in the anaesthesia cohort (confirmatory), primary horizons, with 95% bootstrap confidence intervals over patients.

| Probe | Model | RMSE | Sign agreement | Monotonicity violation |
|---|---|---|---|---|
| Propofol Ce → BIS, 5 min | Linear regression | 7.28 (7.12–7.43) | 1.00 | 0.00 |
| | CatBoost | 7.01 (6.86–7.17) | 0.98 (0.95–0.99) | 0.96 (0.94–0.98) |
| | XGBoost | 7.15 (6.99–7.30) | 0.95 (0.92–0.98) | 0.99 (0.97–1.00) |
| | TabPFN 3.5 | 7.34 (7.16–7.53) | 0.97 (0.95–0.99) | 0.99 (0.98–1.00) |
| Propofol rate → BIS, 10 min | Linear regression | 7.78 (7.60–7.96) | 1.00 | 0.00 |
| | CatBoost | 7.55 (7.38–7.71) | 0.98 (0.96–0.99) | 0.95 (0.92–0.98) |
| | XGBoost | 7.69 (7.51–7.86) | 0.96 (0.94–0.98) | 0.97 (0.95–0.99) |
| | TabPFN 3.5 | 8.03 (7.83–8.26) | 0.93 (0.89–0.96) | 0.98 (0.96–0.99) |
| Phenylephrine → MAP, 5 min | Linear regression | 12.78 (11.60–14.00) | 1.00 | 0.00 |
| | CatBoost | 13.62 (12.43–14.91) | 0.92 (0.84–0.98) | 0.77 (0.66–0.88) |
| | XGBoost | 15.40 (13.65–17.36) | 0.93 (0.87–0.97) | 0.89 (0.83–0.95) |
| | TabPFN 3.5 | 12.61 (11.47–13.77) | 0.98 (0.95–1.00) | 0.26 (0.15–0.39) |

Note: RMSE in BIS units or mmHg; 300 probed rows per task, from 223, 228 and 33 held-out patients. Linear regression cannot violate monotonicity, and its sign agreement is the sign of one coefficient. Other foundation models and fine-tuned conditions [pending].

Table 3. Models.

| Model | Type | Datasets | Fine-tuned condition |
|---|---|---|---|
| TabPFN 3.5 | tabular foundation model | all | yes |
| TabICLv2 | tabular foundation model | all | yes |
| TabDPT | tabular foundation model | all | no official path |
| Mitra-2 | tabular foundation model | all | yes |
| LimiX-2 | tabular foundation model | all | no official path |
| Kumo Tabular (Large) | tabular foundation model | all | no (inference only) |
| Chronos-2 | time-series foundation model | T1D, critical care, anaesthesia | yes |
| TimesFM 3.0 | time-series foundation model | T1D, critical care, anaesthesia | no |
| Timestral (209M) | time-series foundation model | T1D, critical care, anaesthesia | no |
| Linear regression | baseline, identifiability probe | all | not applicable |
| CatBoost | baseline | all | not applicable |
| XGBoost | baseline | all | not applicable |

Note: Versions, licences and fine-tuning settings in Additional file 1.

## Figures

![Figure 1. Probe curves in the anaesthesia cohort (confirmatory, primary horizons). Thin lines: 25 randomly chosen individual conditional expectation curves per model; thick lines: their mean (partial dependence). Green band and dashed line: the pharmacological reference for propofol effect-site concentration (envelope and midpoint of a sigmoid Emax model over published parameter ranges); the infusion-rate and phenylephrine probes have no magnitude reference. XGBoost is omitted for legibility. [Panels for the other four datasets to be added.]](figs/fig1_vitaldb.pdf)

![Figure 2. Primary endpoints by model and task. Top: sign agreement (fraction of probe curves whose effect runs in the known direction; higher is better). Bottom: monotonicity violation rate (fraction of curves with at least one wrong-way step larger than the tolerance; lower is better). Left of the vertical line: exploratory pilot cells; right: confirmatory anaesthesia cells at the primary horizons. Type 1 diabetes values are participant-level means at 60 minutes. The pilot cells used a zero sign tolerance, so a flat curve with a tiny negative slope counts as wrong-way (linear regression, norepinephrine). Other foundation models and fine-tuned conditions are pending.](figs/fig2_heatmap.pdf)

![Figure 3. Accuracy and sign agreement, one panel per task and one point per model. Held-out RMSE on the horizontal axis (lower is better) and sign agreement on the vertical axis. [Caption to be finalised with the full model set.]](figs/accuracy_vs_sign.png)

Figure 4 (pending): sign agreement stratified by overlap.

## Additional files

Additional file 1: Pre-registration, deviations from it, model versions and fine-tuning settings.

Additional file 2: Reference responses and their sources; magnitude-band sensitivity analysis.

Additional file 3: Full results for all horizons, secondary endpoints, robustness and refutation checks; TRIPOD+AI checklist.
