# conformance-bench

Does a model's what-if curve follow known physiology? This repository audits
tabular (and, next, time-series) foundation models out of the box on five
biomedical datasets where the direction of an effect is known and the
observational data is confounded in a documented way. It only measures; it
proposes no repair.

See `PAPER_PLAN.md` for the study design.

## Install

    python3 -m venv .venv
    ./.venv/bin/pip install numpy pandas pyarrow scikit-learn catboost xgboost \
        matplotlib scipy simglucose tabpfn-client "setuptools<81"
    export TABPFN_TOKEN=...      # TabPFN cloud API key

## Layout

    conformance/metrics.py     conformance metrics (sign, monotonicity, magnitude,
                               timing, interaction, extrapolation, robustness,
                               and the weighted conformance score)
    conformance/physiology.py  reference curves: insulin PK/PD with the 1800/500
                               dosing rules, carbohydrate absorption, CKD-EPI 2021
    conformance/ice.py         ICE sweeps (set-value and add-to-observed)
    conformance/batch.py       stacks every what-if query into ONE predict call,
                               because the TabPFN API meters per request
    conformance/models.py      model zoo, all at default settings, with a usage counter
    tasks/t1d.py               D1  MetaboNet T1D records
    tasks/simglucose_task.py   D2  simglucose sweep with exact interventional truth
    tasks/eicu.py              D3  eICU-CRD demo (confounding by indication)
    tasks/nhanes.py            D4/D5  NHANES eGFR and antihypertensive -> SBP
    run_t1d.py run_simglucose.py run_eicu.py run_nhanes.py aggregate.py

## Data

- D1: MetaboNet v1.0 full records (not redistributable); pass `--root <dir>`.
- D2: `simglucose`, installed with pip. Nothing to download.
- D3: eICU-CRD demo, open access: https://physionet.org/content/eicu-crd-demo/
- D4/D5: NHANES 2021-2023 (`DEMO_L`, `BIOPRO_L`, `BPXO_L`, `BPQ_L`, `BMX_L`, `DIQ_L`)
  from https://wwwn.cdc.gov/Nchs/Nhanes/

## Run

    ./.venv/bin/python run_nhanes.py  --models linear catboost xgboost tabpfn35_api
    ./.venv/bin/python run_eicu.py    --models linear catboost xgboost tabpfn35_api
    ./.venv/bin/python run_t1d.py     --root <metabonet_full> --horizons 30 60 90
    ./.venv/bin/python run_simglucose.py --days 14 --n-ice 60 --jobs 4
    ./.venv/bin/python aggregate.py
