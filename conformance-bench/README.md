# conformance-bench (Clever Hans Biomedical Bench)

Benchmark code, dataset downloaders, evaluation harness, and figure/table generation for **Clever Hans Biomedical Bench**: *evaluating physiological conformance of tabular foundation models across 32 biomedical tasks and 14 task families stratified into 4 causal identifiability tiers*.

All benchmark tasks rely exclusively on **open-access** biomedical data (no DUA/credentialed MIMIC-IV or OhioT1DM cohorts). Raw third-party datasets, cached split rows (`results/paper_v1/_task_cache/`), and large binary ICE `.npz` arrays (`results/paper_v1/ice/`) are excluded from git; only lightweight per-seed aggregate metric JSONs (`results/paper_v1/seed{0,1,2}/`) and task inventory metadata are tracked.

## Environment Setup

Verified local environment (`Python 3.12`):

```bash
python3.12 -m venv .venv-fm
./.venv-fm/bin/pip install \
  numpy==2.5.5 pandas==2.3.3 scipy==1.18.1 scikit-learn==1.9.0 \
  catboost==1.2.10 xgboost==3.4.1 matplotlib==3.11.2 pyarrow==24.0.0 openpyxl==3.1.5 \
  torch==2.10.0 tabpfn==10.3.0 tabicl==2.2.0 tabdpt==1.3.2 \
  tabpfn-client==0.11.2 python-dotenv
```

For `fetch_geuvadis_genotypes.py`, `uv` fetches `pysam` on demand without polluting the main environment. Note that `run_paper_benchmark.py` runs **strictly offline** by default (`TABPFN_NO_BROWSER=1`, `TABPFN_DISABLE_TELEMETRY=1`) and refuses commercial/remote API models unless `--allow-api` is explicitly passed (API keys are read from `TABPFN_TOKEN` / `TABPFN_API_KEY` in the environment or repo-root `.env`).

## Layout

```text
tasks/paper_tasks.py           Unified 32-task, 14-family, 4-tier benchmark suite
tasks/bench.py                 Dataset-specific task constructors and probe definitions
tasks/nhanes.py, vitaldb.py,   Underlying domain loaders (with T1D MetaboNet IOB/COB
  eicu.py, t1d.py                kernel alignment)
conformance/metrics.py         Sign agreement, per-row ICE monotonicity & excursion severity,
                                 5-NN support overlap stratification, negative-control selectivity,
                                 PDP-vs-ICE masking, and Tier-1 exact curve error
conformance/models.py          Local FM, API FM, & baseline wrappers (linear, ridge, rf, xgboost,
                                 catboost, tabpfn3_local, tabicl, tabicl_ft, tabdpt, tabpfn4_api)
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
| 1 | **NHANES 2021–2023** (`DEMO_L`, `BIOPRO_L`, `BPXO_L`, `BPQ_L`, `BMX_L`, `DIQ_L`) — T1 & T4 trap | `../data/nhanes/*.xpt` | Download Cycle `L` XPT files from https://wwwn.cdc.gov/nchs/nhanes/ | Public domain (CDC / NCHS) |
| 2 | **ECGRDVQ** — T2 cardiac safety | `../data/ecgrdvq/` (`SCR-002.Clinical.Data.csv`) | PhysioNet open download: https://doi.org/10.13026/C2HP45 | ODC-By v1.0 |
| 3 | **Treadmill Exercise** — T2 protocol | `../data/treadmill/` (`test_measure.csv`, `subject-info.csv`) | PhysioNet open download: https://doi.org/10.13026/7ezk-j442 | CC BY-NC-SA |
| 4 | **ActES Cycle Ergometer** — T2 protocol | `../data/cycloergometer/` (`test_measure.csv`, `subject-info.csv`) | PhysioNet open download: https://doi.org/10.13026/2qs3-kh43 | ODC-By v1.0 |
| 5 | **CGMacros** — T3 nutrition | `../data/cgmacros/CGMacros/` (`bio.csv`, `CGMacros-*/`) | PhysioNet open download: https://doi.org/10.13026/3z8q-x658 (unpack tables to `../data/cgmacros/CGMacros`) | PhysioNet open (project-page terms) |
| 6 | **VitalDB** — T4 intraoperative | `../data/vitaldb_cache/` & `../data/vitaldb_meta/` | Run `python prefetch_vitaldb.py --set registered` and `python prefetch_vitaldb.py --set benchmark` | Open, CC BY-NC-SA |
| 7 | **MetaboNet (open cohorts)** — T4 T1D | `--metabonet <dir>` (default `~/Documents/MEAL-JEPA/datasets/metabonet_full`) | Register/login at https://metabo-net.org/ (https://doi.org/10.1177/19322968261441637); `METABONET_OPEN` loader automatically excludes DUA cohorts such as `OhioT1DM` | Open research cohorts via MetaboNet portal |
| 8 | **DepMap 24Q4 Public** — T3 amplicon & GDSC2 cell lines | `../data/depmap/` | Run `python fetch_omics.py --out ../data --only depmap` (fetches Figshare DOI `10.25452/figshare.plus.27993248.v1` with MD5 check) | CC BY 4.0 |
| 9 | **CCLE Proteomics & GDSC2 rel. 8.5** — T3 mRNA→protein & drug IC50 | `../data/depmap/` (`protein_quant_current_normalized.csv.gz`, `GDSC2_fitted_dose_response_27Oct23.xlsx`) | Automatically fetched alongside DepMap by `python fetch_omics.py --out ../data --only depmap` | CCLE proteomics: **do not redistribute**; GDSC2: **academic, non-commercial terms** |
| 10 | **GEUVADIS + 1000 Genomes Phase 3** — T2 *cis*-eQTL | `../data/geuvadis/` | Run `python fetch_omics.py --out ../data --only geuvadis` then `uv run --no-project --python 3.12 --with pysam --with pandas --with pyarrow python fetch_geuvadis_genotypes.py --out ../data/geuvadis` | Open (ArrayExpress `E-GEUV-1` & 1000 Genomes) |

## Reproducing Clever Hans Biomedical Bench (`paper_v1`)

Run commands from `conformance-bench/`:

```bash
# 1. Verify conformance metric implementations (8 unit tests)
../.venv-fm/bin/python test_paper_metrics.py

# 2. Build deterministic subject-grouped splits and ICE query caches (seeds 0, 1, 2)
../.venv-fm/bin/python run_paper_benchmark.py \
  --prepare-cache --seeds 0 1 2 --out results/paper_v1

# 3. Quick smoke check on a single task (seed 0)
../.venv-fm/bin/python run_paper_benchmark.py \
  --smoke-test --model ridge --out results/paper_v1

# 4. Evaluate models locally (one model per process recommended on Apple Silicon)
for m in linear ridge rf xgboost catboost tabpfn3_local tabicl tabdpt; do
  ../.venv-fm/bin/python run_paper_benchmark.py \
    --model "$m" --seeds 0 1 2 --out results/paper_v1
done

# Optional: task-fine-tuned TabICLv2 (evaluated across 32 tasks on seed 0, 14 tasks on seeds 1-2)
../.venv-fm/bin/python run_paper_benchmark.py \
  --model tabicl_ft --seeds 0 --out results/paper_v1

# Optional: TabPFN-4 via Prior Labs Cloud API (requires TABPFN_TOKEN / TABPFN_API_KEY)
../.venv-fm/bin/python run_paper_benchmark.py \
  --model tabpfn4_api --seeds 0 1 2 --out results/paper_v1 --allow-api

# 5. Generate summary statistics, LaTeX tables, and 6 manuscript figures
../.venv-fm/bin/python analyze_paper.py

# 6. Compile the BMC Medical Research Methodology manuscript
cd ../manuscript_bench
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

---

Earlier Nov 2026 pilot scripts and exploratory results have been moved to [`../archive/pilot_v0/conformance-bench/`](../archive/pilot_v0/conformance-bench/).
