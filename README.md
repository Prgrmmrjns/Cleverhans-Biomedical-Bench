# Clever Hans Biomedical Bench

**Clever Hans Biomedical Bench** is an open-access, four-tier causal identifiability benchmark for evaluating whether tabular foundation models (FMs) and conventional ML baselines produce physiologically conformant counterfactual ("what-if") predictions across 32 biomedical tasks in 14 task families.

Instead of scoring models against a single textbook slope or collapsing performance into a composite score, Clever Hans Biomedical Bench separates tasks by backdoor identifiability and evaluates per-row individual conditional expectation (ICE) curves alongside held-out $R^2$:

- **Tier 1 (`exact_formula`):** Exact analytical ground truth (CKD-EPI 2021 serum creatinine $\to$ eGFR on NHANES 2021--2023).
- **Tier 2 (`randomized` / `protocol` / `genetic_randomization`):** Randomized cardiac safety (ECGRDVQ drug concentration $\to$ QTc), protocol-driven graded exercise (treadmill speed & cycle power $\to$ HR / $\dot{V}\mathrm{O}_2$), and Mendelian *cis*-eQTLs (GEUVADIS / 1000 Genomes).
- **Tier 3 (`observational_measured` / `observational_collinear`):** Observational nutrition (CGMacros meal carbohydrates/fibre $\to$ peak glucose), DepMap 24Q4 amplicon copy-number $\to$ mRNA, CCLE mRNA $\to$ proteomics, and GDSC2 pharmacogenomic dose--response with linked (co-amplified neighbour) and unlinked negative controls.
- **Tier 4 (`observational_confounded` / `observational_unidentifiable`):** Closed-loop T1D insulin/carb titration (MetaboNet open cohorts), VitalDB intraoperative anaesthesia/ventilation/vasopressor tracking, and the unidentifiable NHANES antihypertensive blood-pressure trap.

## Repository Layout

- `conformance-bench/` — Task loaders (`tasks/paper_tasks.py`, `tasks/bench.py`), ICE conformance & curve metrics (`conformance/metrics.py`), local/API model wrappers (`conformance/models.py`), offline benchmark runner (`run_paper_benchmark.py`), statistical/figure pipeline (`analyze_paper.py`), unit tests (`test_paper_metrics.py`), dataset fetchers (`fetch_omics.py`, `fetch_geuvadis_genotypes.py`, `prefetch_vitaldb.py`), and aggregated per-seed JSON summaries (`results/paper_v1/seed{0,1,2}/`).
- `manuscript_bench/` — Target *BMC Medical Research Methodology* manuscript (`main.tex`, `main.pdf`), verified BibTeX (`references.bib`), LaTeX tables & summary JSON (`tables/`), and figures (`figs/`).
- `BENCHMARK_DATASETS.md` — Dataset catalogue, checksums, and upstream licensing notes.
- `LICENSE` & `CITATION.cff` — MIT License for the benchmark codebase and machine-readable citation metadata.
- `archive/pilot_v0/` — Earlier Nov 2026 pilot scripts, initial drafts, and exploratory OhioT1DM/VitalDB outputs ([`archive/pilot_v0/README_pilot.md`](archive/pilot_v0/README_pilot.md)).

## Data Licensing & Quickstart

No raw third-party biomedical datasets, derived `_task_cache/` splits, binary ICE prediction arrays, or credentials are stored in git, because upstream datasets carry mixed terms (including CC BY-NC-SA and no-redistribution proteomics files). Users reproduce all tasks directly from upstream open sources using the deterministic scripts and URLs documented in [`conformance-bench/README.md`](conformance-bench/README.md) and [`BENCHMARK_DATASETS.md`](BENCHMARK_DATASETS.md).

```bash
cd conformance-bench
python test_paper_metrics.py
python run_paper_benchmark.py --prepare-cache --seeds 0 1 2 --out results/paper_v1
python run_paper_benchmark.py --model tabpfn3_local --seeds 0 1 2 --out results/paper_v1
python analyze_paper.py
```

