# conformance-bench (Clever Hans Biomedical Bench)

Benchmark code, dataset downloaders, evaluation harness, and figure/table generation for **Clever Hans Biomedical Bench**: *auditing spurious correlations and physiological conformance in tabular foundation models across 36 biomedical tasks and 18 task families organized into Identifiable Tasks and Confounded Clinical Traps*.

All benchmark tasks rely exclusively on **open-access** biomedical data (no DUA/credentialed MIMIC-IV or OhioT1DM cohorts). Raw third-party datasets, cached split rows (`results/paper_v1/_task_cache/`), and large binary ICE `.npz` arrays (`results/paper_v1/ice/`) are excluded from git; only lightweight per-seed aggregate metric JSONs (`results/paper_v1/seed{0,1,2}/`) and task inventory metadata are tracked.

## Environment Setup

Verified local environments (`Python 3.12`):
- **`.venv`** (classical/glassbox/causal baselines + paper analysis): `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `interpret` (`ebm`), `dowhy`, `econml`, `matplotlib`, `pyarrow`, `openpyxl`
- **`.venv-fm`** (pretrained tabular/causal FMs + deep tabular): `torch`, `tabpfn`, `tabpfn-client`, `tabicl`, `tabdpt`, `pytabkit` (`tabm`), `ccpfn`, `python-dotenv`

For `fetch_geuvadis_genotypes.py`, `uv` fetches `pysam` on demand without polluting the main environment. Note that `run_paper_benchmark.py` runs **strictly offline** by default (`TABPFN_NO_BROWSER=1`, `TABPFN_DISABLE_TELEMETRY=1`) and refuses commercial/remote API models unless `--allow-api` is explicitly passed (API keys are read from `TABPFN_TOKEN` / `TABPFN_API_KEY` in the environment or repo-root `.env`).

## Layout

```text
tasks/paper_tasks.py           Unified 36-task, 18-family benchmark suite (Identifiable & Confounded)
tasks/bench.py                 Dataset-specific task constructors and probe definitions
tasks/nhanes.py, vitaldb.py,   Underlying domain loaders (with T1D MetaboNet IOB/COB
  eicu.py, t1d.py                kernel alignment)
conformance/metrics.py         Sign agreement, per-row ICE monotonicity & excursion severity,
                                 5-NN support overlap stratification, negative-control selectivity,
                                 PDP-vs-ICE masking, and Tier-1 exact curve error
conformance/models.py          16 primary model wrappers (linear, ridge, rf, ebm, xgboost,
                                 xgb_mono, lightgbm, catboost, tabm, dowhy_gcm, econml_dml,
                                 tabpfn3_local, tabpfn4_api, tabicl, tabdpt, ccpfn) + tabicl_ft
conformance/batch.py           Batched what-if query stacker
run_paper_benchmark.py         Offline-safe cache builder & per-model evaluation runner
analyze_paper.py               Reads results/paper_v1/ and builds manuscript_bench/{tables,figs}
test_paper_metrics.py          Unit tests for paper metrics, controls, and exact curves
fetch_omics.py                 Downloader for DepMap 24Q4, CCLE proteomics, GDSC2, and GEUVADIS
fetch_geuvadis_genotypes.py    Variant-by-variant 1000 Genomes Phase 3 dosage fetcher (GEUVADIS)
prefetch_vitaldb.py            VitalDB track downloader (--set registered / --set benchmark)
```

## Dataset Acquisition & Upstream Licenses

No raw third-party datasets are redistributed in this repository. Download each source directly from its upstream host into `../data/` (or pass `--metabonet <dir>` for MetaboNet):

| # | Source & Tier | Target Path | How to Acquire | Upstream License / Terms |
|---|---|---|---|---|
| 1 | **NHANES 2021–2023** (`DEMO_L`, `BIOPRO_L`, `CBC_L`, `BPXO_L`, `BPQ_L`, `BMX_L`, `DIQ_L`) — T1 (CKD-EPI eGFR, FIB-4, ALBI, Du Bois BSA) & T4 trap | `../data/nhanes/*.xpt` | Download Cycle `L` XPT files from https://wwwn.cdc.gov/nchs/nhanes/ | Public domain (CDC / NCHS) |
| 2 | **ECGRDVQ** — T2 cardiac safety | `../data/ecgrdvq/` (`SCR-002.Clinical.Data.csv`) | PhysioNet open download: https://doi.org/10.13026/C2HP45 | ODC-By v1.0 |
| 3 | **Treadmill Exercise** — T2 protocol | `../data/treadmill/` (`test_measure.csv`, `subject-info.csv`) | PhysioNet open download: https://doi.org/10.13026/7ezk-j442 | CC BY-NC-SA |
| 4 | **ActES Cycle Ergometer** — T2 protocol | `../data/cycloergometer/` (`test_measure.csv`, `subject-info.csv`) | PhysioNet open download: https://doi.org/10.13026/2qs3-kh43 | ODC-By v1.0 |
| 5 | **CGMacros** — T3 nutrition | `../data/cgmacros/CGMacros/` (`bio.csv`, `CGMacros-*/`) | PhysioNet open download: https://doi.org/10.13026/3z8q-x658 (unpack tables to `../data/cgmacros/CGMacros`) | PhysioNet open (project-page terms) |
| 6 | **VitalDB** — T4 intraoperative | `../data/vitaldb_cache/` & `../data/vitaldb_meta/` | Run `python prefetch_vitaldb.py --set registered` and `python prefetch_vitaldb.py --set benchmark` | Open, CC BY-NC-SA |
| 7 | **MetaboNet (open cohorts)** — Confounded T1D | `--metabonet <dir>` (`../data/metabonet/`) | Register/login at https://metabo-net.org/ (https://doi.org/10.1177/19322968261441637); `METABONET_OPEN` loader automatically excludes DUA cohorts such as `OhioT1DM` | Open research cohorts via MetaboNet portal |
| 8 | **DepMap 24Q4 Public** — T3 amplicon & GDSC2 cell lines | `../data/depmap/` | Run `python fetch_omics.py --out ../data --only depmap` (fetches Figshare DOI `10.25452/figshare.plus.27993248.v1` with MD5 check) | CC BY 4.0 |
| 9 | **CCLE Proteomics & GDSC2 rel. 8.5** — T3 mRNA→protein & drug IC50 | `../data/depmap/` (`protein_quant_current_normalized.csv.gz`, `GDSC2_fitted_dose_response_27Oct23.xlsx`) | Automatically fetched alongside DepMap by `python fetch_omics.py --out ../data --only depmap` | CCLE proteomics: **do not redistribute**; GDSC2: **academic, non-commercial terms** |
| 10 | **GEUVADIS + 1000 Genomes Phase 3** — T2 *cis*-eQTL | `../data/geuvadis/` | Run `python fetch_omics.py --out ../data --only geuvadis` then `uv run --no-project --python 3.12 --with pysam --with pandas --with pyarrow python fetch_geuvadis_genotypes.py --out ../data/geuvadis` | Open (ArrayExpress `E-GEUV-1` & 1000 Genomes) |

## Reproducing Clever Hans Biomedical Bench (`paper_v1`)

Run commands from `conformance-bench/`:

```bash
# 1. Verify conformance metric implementations (unit tests)
../.venv/bin/python test_paper_metrics.py

# 2. Build deterministic subject-grouped splits and ICE query caches (seeds 0, 1, 2)
../.venv/bin/python run_paper_benchmark.py \
  --prepare-cache --seeds 0 1 2 --out results/paper_v1

# 3. Quick smoke check on a single task (seed 0)
../.venv/bin/python run_paper_benchmark.py \
  --smoke-test --model ridge --out results/paper_v1

# 4. Evaluate CPU/causal baselines locally
for m in linear ridge rf ebm xgboost xgb_mono lightgbm catboost dowhy_gcm econml_dml; do
  ../.venv/bin/python run_paper_benchmark.py \
    --model "$m" --seeds 0 1 2 --out results/paper_v1
done

# 5. Evaluate foundation & deep tabular models locally
for m in tabm tabpfn3_local tabicl tabdpt ccpfn; do
  ../.venv-fm/bin/python run_paper_benchmark.py \
    --model "$m" --seeds 0 1 2 --out results/paper_v1
done

# Optional: TabPFN-4 via Prior Labs Cloud API (requires TABPFN_TOKEN / TABPFN_API_KEY)
../.venv-fm/bin/python run_paper_benchmark.py \
  --model tabpfn4_api --seeds 0 1 2 --out results/paper_v1 --allow-api

# 6. Generate summary statistics, LaTeX tables, and 6 manuscript figures
../.venv/bin/python analyze_paper.py

# 7. Compile the BMC Medical Research Methodology manuscript
cd ../manuscript_bench
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
