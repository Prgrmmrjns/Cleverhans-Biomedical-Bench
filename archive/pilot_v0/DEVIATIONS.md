# Deviations from the registration (https://osf.io/shwqk)

## VitalDB: first run superseded (28 Nov 2026)
The first VitalDB run (linear, CatBoost, XGBoost, TabPFN 3.5) did not follow the registration in four places. **Its results were inspected before the code was corrected.** They are kept in `conformance-bench/results/vitaldb.json` and are not used for confirmatory analysis.

| Registered | First run | Corrected run |
|---|---|---|
| Training-split medians only for models that cannot handle missing values (5.5) | all-row medians for every model | linear: training-split medians; CatBoost, XGBoost, TabPFN: missing values passed through |
| Split grouped by patient (4.6) | grouped by case | grouped by `subjectid` |
| Sign agreement excludes effects below the tolerance (4.3) | tolerance 0 | 0.5 BIS units / 0.5 mmHg |
| Extrapolation at 1.5× and 2× the training maximum (4.1) | not run | run |

Also corrected in the same step: MAE added (4.2); API failures retried up to three times (5.4); magnitude evaluated on Ce 2 → 4 µg/mL against the 23–44 unit band and the −27 point estimate (4.4), where the first run used the whole 1.5–5 grid.

## VitalDB: choices the registration does not specify
- Data were fetched from the public VitalDB web API, not the PhysioNet v1.0.0 archive.
- A missing pump or gas-monitor signal for a drug used as a covariate (remifentanil, and for phenylephrine also norepinephrine, propofol, MAC) is coded 0 (not given). For phenylephrine the probe itself is also coded 0 when the pump reports nothing, so those rows are not dropped under 5.4.
- Propofol task, MAP covariate: arterial line where valid, otherwise the last cuff reading carried up to 10 minutes.
- Heart rate outside 20–250 /min is treated as missing.
- Held-out fraction: 30% of patients.

## Not yet run
- Robustness (3 seeds × 3 feature permutations), bootstrap intervals and tests (5.1), causal checks (5.2), sensitivity analyses (5.6).

## Open
- Eleveld Ce50 and γ behind the −27 point estimate are still to be checked against the paper.
- The pilot datasets' scripts also use a sign tolerance of 0.
