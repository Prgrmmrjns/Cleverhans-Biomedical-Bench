# Chapter Plan: A plausibility audit of foundation models across clinical domains

Plan-mode output, 28 Nov 2026. Supersedes the scope in `PAPER_PLAN.md` (revision 2) where they differ.
Target: **BMC Medical Research Methodology**, collection "Real-world evidence and data quality in healthcare" (submission deadline 25 June 2027).
BMC structure: structured Abstract → Background → Methods → Results → Discussion → Conclusions.

## Changes from PAPER_PLAN.md revision 2

| Item | Before | Now |
|---|---|---|
| Venue | open / npj Digital Medicine draft | BMC Medical Research Methodology |
| Simulation (simglucose, D2) | confounding sweep, exact truth | **dropped**; simulation belongs to DOCAS; mentioned as future work |
| Composite conformance score | weighted 0.40/0.20/0.25/0.15 | **dropped**; every component reported separately |
| Primary endpoints | composite score | **sign agreement and monotonicity violation** |
| Fifth dataset | simglucose | **VitalDB** (anaesthesia) |
| Models | TabPFN v3 and v3.5 | TabPFN 3.5 only; add LimiX-2, Kumo Tabular, Timestral |
| Fine-tuning | none | plain task fine-tuning where supported (no repair) |
| Accuracy vs conformance | "carries no information" (tau signs were inverted) | left open; tested two-sided after re-analysis |
| Causal framing | none | backdoor-adjustment reading of PDP/ICE, overlap diagnostics, refutation tests, DML reference |

## INSIGHT Collection

- **thesis_statement** (user's words): Foundation models can be precise but physiologically implausible. When foundation models are used on clinical data, physiological plausibility needs to be evaluated, and model developers should take it into account. Two parts: (1) how foundation models fare; (2) how to evaluate physiological plausibility.
- **research_question**: How physiologically plausible are foundation models, out of the box and after fine-tuning, across a diverse range of biomedical tasks?
- **timeliness**: Tabular foundation models are rising and are trained and ranked on accuracy benchmarks; clinical use also requires explainability and physiological conformance.
- **gap** (user's words): Existing work measured plausibility in individual models (their own plus baselines) for a single task such as glucose prediction; we do it for foundation models and conventional models across five diverse biomedical setups.
- **contribution_claim** (user's words): "a plausibility audit of foundation models across clinical domains".
- **decision_makers**: model developers and clinicians.
- **conclusion_sentence** (user's words, provisional until the analyses are run): "Foundation models are accurate but for clinical tasks they often fit on spurious correlations and are not fully physiologically plausible."
- **why_foundation_models** (answer to the main objection): (a) they are what is being adopted and marketed now; (b) the DML reference and overlap diagnostics separate data-side from model-side failure; (c) their pretrained priors may or may not help with physiology, and the eGFR positive control shows they can.
- **methods_limitation**: magnitude bands are approximate outside eGFR.
- **recommendations**: (a) report sign agreement and monotonicity on a plausibility benchmark alongside accuracy; (c) model cards and APIs warn that what-if queries are not causal.
- **docas**: one short citation in the Discussion as a way to achieve conformance (synthetic data generated from an assumed dose-response curve).
- **open**: direction of the accuracy–plausibility relationship, to be stated after the runs.

## Chapter plan

### Abstract (structured, ≤ 350 words)
Background / Methods / Results / Conclusions. Written last.

### 1. Background (~700 words)
- **Purpose**: explain why accuracy-ranked foundation models need a plausibility check before clinical what-if use.
- **Core argument**: tabular foundation models are adopted on accuracy benchmarks (TabArena, TALENT); clinical records are confounded by indication, so a what-if query to a predictive model can return the confounded association instead of the physiological effect; prior work checked plausibility on one task with task-specific models; no audit of foundation models across clinical domains exists.
- **Weighting**: foundation models and confounding by indication get equal weight.
- **Evidence and citations**: PhyNet (Calzavara et al., IEEE TBME 2026); Namazi & Shakeri 2026; Emerson et al. 2023; driver-blindness 2025; Caruana et al. 2015; prediction under intervention (van Geloven et al. 2020; Dickerman & Hernán 2020; Lin et al. 2021, "validation of causal prediction models still in its infancy"); Hong et al. 2026 (foundation models and causal response in retail).
- **Likely challenge**: "this is just confounding by indication, already known." Answer: never measured systematically for foundation models; PDP/ICE plausibility is not part of how these models are evaluated.
- **Strength**: Strong.

### 2. Methods (~2,000 words)
- **Design**: evaluation study, pre-registered on OSF before the new runs (hypotheses, endpoints, probe grids); existing pilot results declared exploratory.
- **Datasets** (five clinical categories):

| # | Category | Dataset | Probe → outcome | Known direction | Spurious structure | Access |
|---|---|---|---|---|---|---|
| 1 | Diabetes | MetaboNet T1D (OhioT1DM, AZT1D, HUPA-UCM, T1D-UOM) | bolus insulin, carbohydrate → glucose change | insulin ↓, carbs ↑ | boluses sized to meals | DUA, local |
| 2 | Nephrology | NHANES 2021–23 | creatinine → eGFR | ↓, exact (CKD-EPI 2021) | collinear labs (positive control) | open |
| 3 | Cardiovascular | NHANES 2021–23 | antihypertensive use → systolic BP | ↓ 8–12 mmHg | confounding by indication | open |
| 4 | Critical care | eICU-CRD demo → full eICU-CRD / MIMIC-IV when credentialed | norepinephrine → MAP; IV insulin → glucose | ↑; ↓ | titration to severity | open now; credentialed later |
| 5 | Anaesthesia | VitalDB (6,388 cases) | propofol → BIS; phenylephrine/ephedrine → MAP | ↓; ↑ | titration to BIS and hypotension | open |

- **Models**: tabular foundation models TabPFN 3.5 (API), TabICL, TabDPT, Mitra, LimiX-2, Kumo Tabular (all five datasets); time-series foundation models Chronos-2, TimesFM, Timestral (datasets 1, 4, 5 only); baselines linear regression (identifiability probe), CatBoost, XGBoost. Out of the box at defaults, plus plain task fine-tuning for every model that supports it (to be confirmed per model; Kumo Tabular cannot be trained).
- **Splits**: chronological 80/20 per participant (T1D); by patient (ICU, VitalDB); random (NHANES). No tuning on test.
- **Probe**: PDP/ICE over a fixed grid, other features at observed values. A PDP equals backdoor adjustment (Zhao & Hastie 2021), so it estimates the interventional effect only if the held-fixed features block every confounding path; this assumption is stated per task.
- **Endpoints**: primary = sign agreement, monotonicity violation. Secondary, each reported separately = magnitude vs reference band, timing, interaction, extrapolation, robustness (seeds × feature permutations).
- **Causal checks**: positivity/overlap distance of each probe point, with endpoints stratified by it; placebo treatment, dummy outcome, negative-control outcome; DML or g-computation adjusting for the documented confounders as an identification reference (comparator, not a model under test).
- **Statistics**: participant-level bootstrap CIs (2,000 resamples); Wilcoxon signed-rank with Holm correction for paired comparisons; accuracy vs plausibility tested two-sided (Kendall tau with lower error = better, per task).
- **Limitation handling (magnitude bands)**: secondary endpoint only; sensitivity analysis halving and doubling each band; sourced bands in a supplementary table.
- **Reporting**: TRIPOD+AI where applicable.
- **Strength**: Moderate (magnitude bands, PDP assumption).

### 3. Results (~1,500 words)
Order:
1. Positive control (eGFR): the metrics recover an exact, identifiable effect.
2. Primary endpoints across all tasks (**Figure 2, the key figure**).
3. Fine-tuned vs out of the box.
4. Accuracy vs plausibility.
5. Overlap diagnostics and DML reference: data-side vs model-side failure.

Figures and tables:
- Table 1: the five datasets.
- Figure 1: ICE curves for one foundation model, one baseline and the reference, one panel per dataset.
- **Figure 2: heatmap of sign agreement and monotonicity, models × tasks, out of the box vs fine-tuned; cells marked where the DML reference also fails.**
- Figure 3: accuracy vs sign agreement, one panel per task.
- Figure 4: sign agreement stratified by overlap.
- Table 2: error, primary and secondary endpoints, DML reference.
- Supplement: magnitude-band sensitivity, refutation/negative controls, robustness, band sources.
- **Strength**: pending the runs.

### 4. Discussion (~1,300 words)
1. Main findings (written after the runs).
2. Relation to PhyNet, Namazi & Shakeri, Emerson, and the prediction-under-intervention literature.
3. Implication for evaluating foundation models: accuracy benchmarks do not test plausibility.
4. Recommendations for model developers and clinicians: (a) report sign agreement and monotonicity on a plausibility benchmark alongside accuracy; (c) model cards and APIs warn that what-if queries are not causal.
5. Limitations: magnitude bands; PDP/ICE backdoor assumption; ICU demo size if credentialing is late; no simulation with exact interventional truth.
6. Future work: simulation with exact ground truth; repair. One sentence citing DOCAS as a way to achieve conformance via synthetic data generated from an assumed dose-response curve.
- **Main objection and answer**: "this is a property of observational data, not of foundation models" → (a) foundation models are what is being adopted now; (b) DML reference and overlap diagnostics separate data-side from model-side failure; (c) the eGFR control shows pretrained priors can recover physiology when the data allow it.
- **Strength**: Moderate (depends on the runs).

### 5. Conclusions (~150 words)
Provisional sentence (user's words): "Foundation models are accurate but for clinical tasks they often fit on spurious correlations and are not fully physiologically plausible." Finalised after the analyses, consistent with the pre-registered result.

### Back matter
Data availability, code availability (cached API outputs), competing interests (commercial APIs: TabPFN, Kumo, Mistral), funding, author contributions (CRediT), AI-use statement, TRIPOD+AI checklist.

## To do before writing

1. Correct the Kendall tau values (signs inverted; lower RMSE must count as better) in `conformance-bench/RESULTS.md`, `PAPER_PLAN.md`, `manuscript/main.md` and `main.tex`; recompute per component, not on the dropped composite.
2. Remove the composite score from `conformance/metrics.py` outputs and the manuscript.
3. OSF pre-registration: hypotheses (H2 two-sided), endpoints, probe grids, magnitude bands.
4. ~~Write the VitalDB task loader.~~ Done 28 Nov 2026: `conformance-bench/tasks/vitaldb.py` + `run_vitaldb.py`, smoke-tested on synthetic data; real-data run pending (downloads tracks on first run).
5. Confirm fine-tuning support per model (TabPFN 3.5 API, TabICL, TabDPT, Mitra, LimiX-2, Chronos-2, TimesFM, Timestral via Mistral Forge).
6. Implement overlap diagnostics, refutation/negative-control checks and the DML reference.
7. PhysioNet: credentialing submitted 28 Nov 2026; upload the CITI "Data or Specimens Only Research" report if not done; sign the eICU-CRD and MIMIC-IV DUAs once approved.
8. Read the PhyNet full text (save the PDF into this folder) and position against it.
9. ~~Restructure `manuscript/` from the npj layout to BMC.~~ Done 29 Nov 2026: `manuscript/main.md` is the single source, `python build.py` writes `main.tex` and the PDF; the npj draft is kept as `main_npj_v0.1.*`.
10. Verify every reference; several are 2026 preprints seen only as search snippets.
