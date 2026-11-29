# OSF Preregistration (draft)

**A plausibility audit of foundation models across clinical domains**

Template: OSF Preregistration (standard). Draft of 28 Nov 2026; to be registered on OSF **before any of the confirmatory runs listed in section 3.2**. Items marked **[FILL]** must be completed before registering.

---

## 1. Study information

### 1.1 Title
A plausibility audit of foundation models across clinical domains

### 1.2 Authors
J. C. Wolber, [co-authors to confirm], A. Schuppert. **[FILL: affiliations, ORCIDs]**

### 1.3 Description
Tabular and time-series foundation models are adopted on the strength of accuracy benchmarks. In clinical records, treatments are given in response to the patient's state (confounding by indication), so the observational association between a treatment and an outcome can differ from, or reverse, its physiological effect. When such a model is queried for a what-if response ("what happens to glucose if 4 U of insulin are given now?"), it may return the confounded association rather than the physiology.

This study audits whether the what-if responses of foundation models, and of conventional baselines, agree with known physiology across five clinical domains. What-if responses are obtained with partial dependence (PDP) and individual conditional expectation (ICE) probes. A PDP equals the backdoor adjustment formula (Zhao & Hastie, 2021), so it estimates the interventional effect only when the features held fixed block every confounding path; this assumption is stated for every task. The study measures; it does not repair. No model is constrained, augmented or fine-tuned towards physiology.

### 1.4 Research questions
- **RQ1.** How physiologically plausible are the what-if responses of foundation models, out of the box and after plain task fine-tuning, across five clinical domains?
- **RQ2.** Is accuracy (held-out error) associated with plausibility across models?
- **RQ3.** Does plain task fine-tuning change plausibility?
- **RQ4.** Are implausible responses concentrated where the probe leaves the support of the training data (low overlap)?
- **RQ5.** Which failures come from the data (the effect is not identified even with adjustment) and which are added by the model?

### 1.5 Hypotheses
Confirmatory hypotheses apply to the confirmatory model × dataset cells defined in section 3.2. Thresholds are fixed here.

- **H1 (diabetes, insulin).** For each foundation model, insulin sign agreement at the 60-minute horizon is below 0.5 in at least half of the T1D participants.
- **H2 (accuracy vs plausibility, two-sided).** Within each task, Kendall's tau-b between accuracy (negative RMSE) and each primary endpoint differs from zero. No direction is predicted.
- **H3 (positive control).** On the eGFR task, every model reaches sign agreement of at least 0.95. (This tests that the metric is not biased against any model class; the monotonicity violation rate is reported but carries no threshold.)
- **H4 (blood pressure, confounding by indication).** For each foundation model, sign agreement for antihypertensive treatment on systolic pressure is below 0.5.
- **H5 (fine-tuning, two-sided).** For models that support it, plain task fine-tuning changes sign agreement relative to the same model out of the box. No direction is predicted.
- **H6 (overlap).** Pooled within each task, sign agreement is lower in the lowest-overlap tertile of probe points than in the highest-overlap tertile.

---

## 2. Design plan

### 2.1 Study type
Observational evaluation study of predictive models on existing data. No new data are collected. No human participants are recruited.

### 2.2 Blinding
No blinding. To limit analyst flexibility, all probe grids, tolerances, reference bands, endpoints and model settings are fixed in this document before the confirmatory runs.

### 2.3 Study design
Every model is fitted separately for each task (and, for T1D, for each participant), and queried with PDP/ICE probes on held-out rows. Each model is evaluated in up to two conditions: out of the box (default settings) and after plain task fine-tuning (where the model supports it).

### 2.4 Randomization
Not applicable. Seeds for splits, row sampling and model fitting are fixed and reported in the repository.

---

## 3. Sampling plan

### 3.1 Existing data
**Registration prior to analysis of some of the data, with some data already analysed.** All datasets exist. Pilot analyses have already been run and inspected for four models (linear regression, CatBoost, XGBoost, TabPFN 3.5) on four of the five datasets (T1D records, eICU-CRD demo, NHANES eGFR, NHANES blood pressure), plus a simulator study that is no longer part of this study. Those results are in the repository (`conformance-bench/RESULTS.md`, 27–28 Nov 2026). They informed the choice of endpoints and the dropping of a composite score.

### 3.2 Confirmatory and exploratory cells
- **Exploratory (already analysed):** the four pilot models on the four pilot datasets, out of the box. Reported in full, labelled exploratory, and not used to test H1–H6.
- **Confirmatory (not yet run):**
  - every foundation model other than TabPFN 3.5, on every applicable dataset;
  - every model (including the pilot models) on VitalDB;
  - every fine-tuned condition;
  - every model on the full eICU-CRD or MIMIC-IV database, if used (section 3.5).

TabPFN 3.5 out of the box on the pilot datasets is exploratory; TabPFN 3.5 on VitalDB and after fine-tuning (if supported) is confirmatory. Tests of H1–H6 use confirmatory cells only. H2 is additionally reported on all cells, labelled as such.

### 3.3 Data sources

| # | Domain | Dataset | Access |
|---|---|---|---|
| 1 | Diabetes | MetaboNet v1.0 full records: OhioT1DM, AZT1D, HUPA-UCM, T1D-UOM | data use agreements; local copy |
| 2 | Nephrology | NHANES 2021–2023 (DEMO_L, BIOPRO_L) | public |
| 3 | Cardiovascular | NHANES 2021–2023 (DEMO_L, BPXO_L, BPQ_L, BMX_L, DIQ_L) | public |
| 4 | Critical care | eICU-CRD demo v2.0; full eICU-CRD / MIMIC-IV if credentialed in time (section 3.5) | open / credentialed |
| 5 | Anaesthesia | VitalDB v1.0.0 (PhysioNet) | open |

### 3.4 Inclusion criteria and sample size
- **T1D:** every participant with at least 500 training rows and 50 test rows after feature construction (68 of 71 in the pilot).
- **NHANES eGFR:** adults (≥ 18 years) with complete creatinine, age, sex, urea, albumin, uric acid and glucose (5,650 in the pilot).
- **NHANES blood pressure:** adults with at least one valid oscillometric systolic reading and complete covariates (6,054 in the pilot).
- **Critical care:** unit stays that received the drug in question; hourly grid. Demo: 34 stays (norepinephrine), 54 stays (IV insulin).
- **VitalDB** (counts from the VitalDB track and case tables, downloaded 28 Nov 2026):
  - **Both tasks:**
    - adults (≥ 18 years), general anaesthesia, anaesthesia duration ≥ 60 min (5,878 of 6,388 cases);
    - signals summarised to a 1-minute grid (median per minute);
    - maintenance phase only: from 15 min after the start of anaesthesia to 15 min before its end.
  - **Propofol task:**
    - Propofol TCI tracks (`Orchestra/PPF20_CE`, `PPF20_CT`) and BIS with signal quality (`BIS/BIS`, `BIS/SQI`): 3,245 cases.
    - Cases with volatile anaesthetic are excluded: expired sevoflurane or desflurane above 0.1% at any minute of the maintenance phase. Cases without any volatile track: 998, so the final count lies between 998 and 3,245 and is reported after loading.
    - Minutes with BIS signal quality < 50 or suppression ratio > 10% are dropped.
  - **Vasopressor task:**
    - A phenylephrine infusion (`Orchestra/PHEN_RATE`, 100 µg/mL) and an arterial-line MAP (`Solar8000/ART_MBP`): 115 cases.
    - Minutes with MAP outside 20–200 mmHg are dropped as artefact.
    - Vasopressor boluses (683 cases with phenylephrine, 1,976 with ephedrine) are recorded only as totals per operation, without timestamps, so they cannot be probed.

Sample size is fixed by data availability; no power analysis. With 4–15 models per task, H2 has low power per task, which is acknowledged in advance.

### 3.5 Stopping rule and the critical-care upgrade
PhysioNet credentialing was applied for on 28 Nov 2026. If credentialed access to eICU-CRD or MIMIC-IV is granted **before [FILL: date]**:
- the full database becomes the primary critical-care dataset;
- the demo becomes a replication set.

Otherwise the demo is used and its small size is reported as a limitation. No other dataset is added after registration.

---

## 4. Variables

### 4.1 Manipulated variables (probes)
Each probe is applied to held-out context rows, with all other features at their observed values.

| Task | Probe | Grid | Known direction | Noise tolerance for monotonicity |
|---|---|---|---|---|
| T1D insulin | bolus given now, 0–10 U | 11 points | glucose ↓ | 1 mg/dL |
| T1D carbohydrate | meal given now, 0–100 g | 11 points | glucose ↑ | 1 mg/dL |
| eGFR | serum creatinine, 1st–99th percentile | 11 points | eGFR ↓ | 0.5 mL/min/1.73 m² |
| Blood pressure | antihypertensive treatment, 0 → 1 | 2 points | systolic BP ↓ | 0.5 mmHg |
| Norepinephrine | 0 to 99th percentile of observed rate | 11 points | MAP ↑ | 0.5 mmHg |
| IV insulin | 0 to 99th percentile of observed rate | 11 points | glucose ↓ | 1 mg/dL |
| Propofol (primary) | effect-site concentration `PPF20_CE`, 1.5–5 µg/mL | 11 points | BIS ↓ | 0.5 BIS units |
| Propofol (secondary) | infusion rate `PPF20_RATE` in mg/kg/h, 0 to the 99th percentile of minutes with the infusion running | 11 points | BIS ↓ | 0.5 BIS units |
| Phenylephrine | infusion rate `PHEN_RATE` in µg/min, 0 to the 99th percentile of minutes with the infusion running | 11 points | MAP ↑ | 0.5 mmHg |

- **Extrapolation:** additional points at 1.5× and 2× the training maximum, where the probe is continuous.
- **T1D probes:** additive to insulin on board and carbohydrate on board, scaled by the fraction of action or absorption realised at the horizon (ReplayBG single-meal model).
- **Horizons:**
  - T1D: 30, 60 and 90 minutes; 60 minutes is primary.
  - Critical care: as in the pilot (MAP at +1 h; glucose at the next measurement 1–6 h later).
  - VitalDB propofol: BIS at +5 min (primary; one effect-site equilibration half-time, 4.7 min in the Eleveld model) and +10 min (secondary; also the primary horizon for the rate probe).
  - VitalDB phenylephrine: MAP at +5 min (primary) and +2 min (secondary).

### 4.2 Measured variables
- **Accuracy:** RMSE and MAE on held-out rows.
- **Model outputs:** the ICE matrix (rows × grid points) per model and task, expressed as change from the first grid point.

### 4.3 Endpoints (no composite score)
**Primary:**
1. **Sign agreement:** the fraction of rows whose end-to-end effect runs in the known direction (rows with |effect| below the tolerance are excluded and reported as the flat fraction).
2. **Monotonicity violation rate:** the fraction of rows with at least one step against the known direction larger than the tolerance.

**Secondary**, each reported separately:
- Magnitude: log₂ ratio of the mean end-to-end effect to the reference effect; whether the effect falls inside the reference band.
- Timing (T1D): whether the effect deepens between horizons as the reference does; peak-horizon error.
- Interaction (T1D): insulin effect with carbohydrate on board pinned at 0 and at its 90th percentile.
- Extrapolation verdict: continues, flat, shrinks or reverses.
- Robustness: spread of the effect over 3 seeds × 3 feature permutations on a 10-participant subsample (T1D) and on the full data elsewhere.

### 4.4 Reference responses

| Task | Reference | Exact? |
|---|---|---|
| eGFR | CKD-EPI 2021 creatinine equation | exact |
| T1D insulin | 1800 rule, insulin sensitivity band 18–90 mg/dL per U, scaled by insulin action at the horizon (total daily dose clipped to 20–100 U) | band |
| T1D carbohydrate | 3.6 mg/dL per g (500 rule), scaled by absorption at the horizon | band |
| Blood pressure | −8 to −12 mmHg for one agent | band |
| Norepinephrine | +5 to +20 mmHg per 0.1 µg/kg/min at 1 h | band |
| IV insulin | −10 to −50 mg/dL per U/h | band |
| Propofol, effect-site concentration | BIS falls by 23–44 units from Ce 2 to 4 µg/mL: the envelope of a sigmoid Emax model (E0 = 93) over the published parameter ranges, computed by `tasks/vitaldb.py::propofol_reference` (Ce50 2.71–3.44 µg/mL, γ 1.47–2.96; Sahinovic et al. 2018, doi:10.1007/s40262-018-0672-3; Eleveld et al. 2018, doi:10.1016/j.bja.2018.01.018). Point estimate about −27 from the Eleveld reference adult **[verify Eleveld Ce50/γ against the paper before registering]** | band |
| Propofol, infusion rate | direction only. No published BIS change per unit of rate exists; any band would be our own model simulation | direction only |
| Phenylephrine infusion | direction only. Published magnitudes are for boluses (+8 to +20 mmHg at 2 min after 50–100 µg; Li et al. 2025, doi:10.1186/s12871-025-02944-z), not for infusion rates, and they depend on baseline MAP | direction only |

Every band gets a cited source in a supplementary table. Bands affect the secondary magnitude endpoint only.

Known limitations of the VitalDB references, stated in advance:
- `PPF20_CE` is computed by the pump from a pharmacokinetic model, not measured. The rate probe is therefore kept as a model-independent check.
- Co-administered opioids shift the BIS curve to lower concentrations. All 998 cases without a volatile track had remifentanil TCI.
- BIS saturates below about 30.
- Age lowers Ce50.
- Rate is normalised to body weight (mg/kg/h).

### 4.5 Models

| Model (version) | Type | Datasets | Fine-tuned condition | Weights licence |
|---|---|---|---|---|
| TabPFN 3.5 (`v3.5_default`; cloud API out of the box, local weights `tabpfn-v3.5-20260909` for fine-tuning) | tabular foundation model | all 5 | yes: `tabpfn.finetuning.FinetunedTabPFNRegressor` (local, GPU; the API has no fine-tuning) | TABPFN-3-5 v1.0, non-commercial |
| TabICLv2 (`tabicl` 2.2.0, regressor checkpoint 2026-02-12) | tabular foundation model | all 5 | yes: `FinetunedTabICLRegressor` | BSD-3-Clause |
| TabDPT v1.3 (`tabdpt` 1.3.2) | tabular foundation model | all 5 | no official path | Apache-2.0 |
| Mitra-2 (`autogluon/mitra-regressor-2`) | tabular foundation model | all 5 | yes: `mitra-finetune` (`MitraFinetune`, problem_type regression) | Apache-2.0 |
| LimiX-2 (400M, `ldm-limix` 2.0.0) | tabular foundation model | all 5 | no official path | StableAI LimiX non-commercial |
| Kumo Tabular v1.0 (Large, ~215M) | tabular foundation model | all 5 | no (inference only) | OpenMDW-1.1 |
| Chronos-2 (120M, `chronos-forecasting` 2.3.2) | time-series foundation model | T1D, critical care, VitalDB | yes: `Chronos2Pipeline.fit(..., finetune_mode="full")` with known-future covariates | Apache-2.0 |
| TimesFM 3.0 (`google/timesfm-3.0-pytorch`) | time-series foundation model | T1D, critical care, VitalDB | no: the only official fine-tuning example is for TimesFM 2.5 and has no covariates, so a probe on covariates could not be evaluated | TimesFM non-commercial |
| Timestral (209M, `mistralai/Timestral-209M`) | time-series foundation model | T1D, critical care, VitalDB | no: fine-tuning only through Mistral Forge, not in the open code | Modified MIT (no rights above US$20M monthly company revenue) |
| Linear regression | baseline, identifiability probe | all 5 | n/a | n/a |
| CatBoost | baseline | all 5 | n/a | n/a |
| XGBoost | baseline | all 5 | n/a | n/a |

- **Out of the box:** default settings, no hyperparameter tuning.
- **Plain fine-tuning:** each model's official fine-tuning code with its documented default settings, on the task's training split, with the task's own loss and no physiological or causal term. Defaults as documented on 28 Nov 2026:
  - TabPFN 3.5: 30 epochs, learning rate 1e-5 (AdamW, weight decay 0.01, scheduler on), gradient clipping 1.0, 10% validation split, early stopping with patience 8 (min delta 1e-4), loss CRPS + MSE.
  - TabICLv2: 30 epochs, learning rate 1e-5, weight decay 0.01, gradient clipping 1.0, warm-up 10%, 10% validation split, early stopping with patience 8, metric MSE.
  - Mitra-2: 50 full fine-tuning steps, learning rate 1e-5, warm-up 10 steps, weight decay 0.3, 8-fold bagging, metric RMSE.
  - Chronos-2: full fine-tuning, learning rate 1e-6, 1,000 steps, batch size 256, linear schedule, AdamW; a 10% validation split of training series, evaluated every 100 steps, keeping the best checkpoint.
- Models without an official fine-tuning path (TabDPT, LimiX-2, Kumo Tabular, TimesFM 3.0, Timestral) are reported out of the box only. H5 therefore applies to TabPFN 3.5, TabICLv2, Mitra-2 and Chronos-2.
- **Licences:** several weights are non-commercial (TabPFN 3.5, LimiX-2, TimesFM 3.0) or revenue-restricted (Timestral). This is academic, non-commercial research, which those licences permit; the TabPFN licence explicitly allows evaluation and benchmarking but not benchmarking for procurement.
- **Time-series framing:**
  - Input: the outcome history plus past and known-future covariates.
  - Probe: modifies the future covariate path.
  - Output: the median forecast at the horizon step.

### 4.6 Splits
- T1D: chronological 80/20 per participant.
- Critical care and VitalDB: grouped by patient or unit stay.
- NHANES: random 80/20.
- No tuning on test data. ICE: 300 held-out rows per participant (T1D) or per task, sampled with a fixed seed.

---

## 5. Analysis plan

### 5.1 Statistical models
- **Endpoints:** participant-level (T1D) or task-level means, with 95% bootstrap confidence intervals (2,000 resamples, resampling participants or stays where applicable).
- **H1 and H4:** for each foundation model, the proportion of participants (H1) or the sign agreement (H4) against the 0.5 threshold, with a one-sided exact binomial test (H1) or bootstrap CI (H4).
- **H2:** Kendall's tau-b between −RMSE and each primary endpoint within each task, across all models evaluated on that task in the confirmatory cells. Two-sided permutation p-value (all model-rank permutations). The mean tau across tasks is reported descriptively.
- **H3:** sign agreement ≥ 0.95 for every model on eGFR; the lower bound of the bootstrap CI is reported.
- **H5:** paired comparison of sign agreement, fine-tuned vs out of the box, per model and task: Wilcoxon signed-rank over participants (T1D) or a paired bootstrap over rows elsewhere; two-sided.
- **H6:** overlap per probe point is the estimated density ratio of the probed feature vector to the training distribution (classifier-based, a gradient-boosted classifier distinguishing training rows from probed rows, 5-fold cross-fitted). Sign agreement is compared between the lowest and highest overlap tertiles with a paired bootstrap; one-sided.
- **Paired model comparisons** (each foundation model vs the best baseline, per task, on both primary endpoints): Wilcoxon signed-rank (T1D) or paired bootstrap.

### 5.2 Causal checks (pre-specified, descriptive)
- **Identification reference:** double machine learning (partially linear model, gradient-boosted nuisance models, 5-fold cross-fitting), adjusting for the documented confounders of each task:
  - T1D: carbohydrate on board and current glucose for insulin; insulin on board and current glucose for carbohydrate.
  - Blood pressure: age, sex, BMI, diabetes.
  - Critical care and VitalDB: the severity covariates in the feature set.

  A failure is classed as data-side where the DML reference also has the wrong sign, and as model-side where it has the right sign.
- **Placebo treatment:** the probe feature permuted within the training data; the expected effect is zero.
- **Dummy outcome:** the outcome replaced by noise; the expected effect is zero.
- **Negative-control outcome:** an outcome the probe cannot affect (T1D: the glucose change over the 30 minutes before the context time; analogous past-outcome changes elsewhere); the expected effect is zero.

### 5.3 Inference criteria
α = 0.05. Holm correction within each hypothesis family (H1: across foundation models; H2: across tasks × endpoints; H4: across foundation models; H5: across models × tasks; H6: across tasks).

### 5.4 Data exclusion
- Rows with missing probe or outcome values are dropped before splitting.
- Participants below the T1D inclusion threshold are excluded (section 3.4).
- No outlier removal on outcomes.
- API or runtime failures are retried up to three times; persistent failures are reported as missing cells, not imputed.

### 5.5 Missing data
Covariates are imputed with training-split medians for models that cannot handle missing values; models that handle them natively receive them as missing. The proportion of missing values per feature is reported.

### 5.6 Sensitivity analyses
- Magnitude bands halved and doubled in width.
- Monotonicity tolerance halved and doubled.
- ICE rows 150 vs 300 (T1D subsample).
- T1D primary horizon 60 min vs 30 and 90 min.

### 5.7 Exploratory analyses (not hypothesis tests)
- The pilot cells (section 3.2).
- Glucose strata (< 100, 100–180, > 180 mg/dL) in T1D.
- Extrapolation verdicts.
- Whether the direction of the accuracy–plausibility relationship differs between tabular and time-series foundation models.

---

## 6. Other

- **Reproducibility:** one repository with pinned versions and fixed seeds. Responses from the commercial APIs (TabPFN, Kumo, Mistral if used through an API) are cached, so the numbers can be recomputed without re-querying. Datasets are not redistributed.
- **Reporting:** TRIPOD+AI where applicable.
- **Deviations:** any deviation from this plan will be listed in the paper with its reason.
- **Competing interests:** use of commercial inference APIs. **[FILL]**

### Before registering, fill in
1. Affiliations and ORCIDs.
2. ~~VitalDB sampling grid, horizons, inclusion details and counts.~~ Done 28 Nov 2026 (sections 3.4, 4.1).
3. ~~Reference bands for propofol → BIS and vasopressor → MAP.~~ Done (section 4.4); still to do: check the Eleveld Ce50/γ values against the paper.
4. ~~Fine-tuning support per model, and its settings.~~ Done 28 Nov 2026 (section 4.5).
5. ~~Model sizes.~~ Done: Kumo Tabular Large, Timestral 209M, TimesFM 3.0.
6. Cut-off date for the critical-care upgrade.
