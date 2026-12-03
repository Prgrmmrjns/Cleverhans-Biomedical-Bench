<p align="center">
  <img src="docs/assets/banner.png" alt="Clever Hans Biomedical Bench" width="100%" />
</p>

<p align="center">
  <a href="https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/"><img src="https://img.shields.io/badge/Website%20%26%20Leaderboard-GitHub%20Pages-0284c7?style=for-the-badge" alt="Website & Leaderboard" /></a>
  <img src="https://img.shields.io/badge/Tasks-35%20(17%20Families)-0d9488?style=for-the-badge" alt="35 Tasks" />
  <img src="https://img.shields.io/badge/Models-16%20Evaluated-6366f1?style=for-the-badge" alt="16 Models" />
  <img src="https://img.shields.io/badge/Data-100%25%20Open%20Access-10b981?style=for-the-badge" alt="Zero DUA" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-slate?style=for-the-badge" alt="MIT License" /></a>
</p>

---

**High held-out $R^2$ does not guarantee that a tabular foundation model obeys physiology.**

**Clever Hans Biomedical Bench** is an open-access, four-tier causal identifiability benchmark for auditing whether tabular foundation models, causal inference frameworks, deep tabular networks, and GBDTs produce **physiologically conformant counterfactual ("what-if") predictions** across **35 biomedical tasks in 17 families** — with **zero credentialed database barriers**.

- 🌐 **Interactive Leaderboard & Quickstart:** [`https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/`](https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/)
- 📄 **Manuscript:** [`manuscript_bench/main.pdf`](manuscript_bench/main.pdf) *(submitted to BMC Medical Research Methodology — Real-World Evidence & Data Quality Collection)*

---

## Key Visual: 16-Model × 17-Family Conformance Matrix

<p align="center">
  <img src="docs/assets/fig2_conformance_heatmap.png" alt="16-model conformance heatmap across 17 biomedical task families" width="100%" />
</p>

---

## 16-Model Headline Leaderboard (17-Family Macro-Means, 3 Grouped Splits)

| Model | Paradigm | Mean $R^2$ ↑ | Sign Agr ↑ | ICE Mono Viol ↓ | Excursion SD ↓ | Selectivity ↑ | T1 Exact RMSE (SD) ↓ | T4 Sign ↑ |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **TabPFN-4** | In-context Tabular FM (API) | **0.568** | 0.879 | 0.152 | 0.021 | 0.922 | 0.093 | 0.700 |
| **CCPFN** | Continuous-treatment Causal PFN | 0.538 | 0.860 | 0.073 | 0.011 | 0.902 | 0.126 | 0.655 |
| **TabICLv2** | In-context Tabular FM | 0.532 | 0.882 | 0.257 | 0.058 | 0.927 | 0.111 | 0.676 |
| **EBM** | Glassbox additive GAM | 0.531 | 0.887 | 0.406 | 0.064 | 0.902 | 0.202 | 0.702 |
| **TabDPT** | In-context Tabular FM | 0.528 | 0.873 | 0.218 | 0.040 | 0.926 | **0.073** | 0.674 |
| **TabPFN-v3** | In-context Tabular FM | 0.513 | 0.871 | 0.262 | 0.055 | 0.939 | 0.153 | 0.654 |
| **CatBoost** | GBDT | 0.502 | 0.868 | 0.429 | 0.107 | 0.879 | 0.201 | 0.666 |
| **Ridge** | L2-regularized linear | 0.495 | 0.853 | 0.010 | 0.005 | 0.890 | 0.653 | 0.667 |
| **Linear** | Linear OLS | 0.491 | 0.827 | 0.101 | 5.57 | 0.914 | 0.603 | 0.667 |
| **Random Forest** | Bagged trees | 0.490 | 0.871 | 0.438 | 0.088 | 0.901 | 0.287 | 0.666 |
| **DoWhy GCM** | Explicit DAG SCM | 0.486 | 0.871 | 0.430 | 0.120 | **1.000** | 0.207 | 0.658 |
| **TabM** | BatchEnsemble MLP | 0.485 | 0.858 | 0.131 | 0.028 | 0.906 | 0.178 | 0.632 |
| **LightGBM** | GBDT | 0.479 | 0.874 | 0.420 | 0.120 | 0.932 | 0.226 | 0.673 |
| **EconML DML** | Cross-fitted Double ML | 0.434 | 0.823 | 0.074 | 0.172 | 0.839 | 0.400 | 0.623 |
| **XGBoost** | GBDT | 0.412 | 0.857 | 0.555 | 0.235 | 0.909 | 0.220 | 0.644 |
| **XGB-Mono** | Monotonic GBDT | 0.405 | **0.941** | **0.000** | **0.000** | 0.923 | 0.220 | **0.833** |

<sub>*Multi-point ICE monotonicity violation rate and excursion SD are averaged across the 16 multi-point families ($n_{\text{grid}} \ge 3$); Tier 1 exact RMSE is the baseline-centered ICE error versus analytical truth in outcome-SD units, averaged over CKD-EPI 2021, FIB-4, ALBI, and Du Bois BSA.*</sub>

---

## Four-Tier Causal Identifiability Ladder

| Tier | Design | Families / Tasks | What It Tests |
| :-: | :--- | :--- | :--- |
| **T1** | **Exact Clinical Laws** | 4 families / 4 tasks (`NHANES` CKD-EPI 2021, FIB-4, ALBI, Du Bois BSA) | Exact counterfactual ICE RMSE vs. analytical truth; correlated AST–ALT and algebraic BMI proxies |
| **T2** | **Experimental / Genetic** | 3 families / 12 tasks (`ECGRDVQ`, Treadmill/Cycling, `GEUVADIS` *cis*-eQTL) | Unconfounded physiological direction, smoothness, and protocol collinearity |
| **T3** | **Observational (Measured)** | 4 families / 12 tasks (`CGMacros`, `DepMap` CN→mRNA, `CCLE` proteomics, `GDSC2`) | Linked (co-amplified neighbour) vs. unlinked negative-control selectivity |
| **T4** | **Closed-Loop Clinical Traps** | 6 families / 7 tasks (`MetaboNet` T1D, `VitalDB` anaesthesia, `NHANES` BP meds) | Confounding by indication stress test — verifies no observational learner escapes unmeasured triggers |

---

## 5-Minute Quickstart

```bash
git clone https://github.com/Prgrmmrjns/Cleverhans-Biomedical-Bench.git
cd Cleverhans-Biomedical-Bench
uv venv --python 3.12 && source .venv/bin/activate
uv pip install numpy scipy pandas scikit-learn xgboost lightgbm catboost interpret dowhy econml

cd conformance-bench
python test_paper_metrics.py
python run_paper_benchmark.py --prepare-cache --seeds 0 1 2 --out results/paper_v1
python run_paper_benchmark.py --model tabpfn3_local --seeds 0 1 2 --out results/paper_v1
python analyze_paper.py
```

### Benchmark Your Own Model in 5 Lines

Add any scikit-learn–compatible regressor to `conformance-bench/conformance/models.py`:

```python
def _my_model(seed: int):
    from my_pkg import MyTabularRegressor
    return MyTabularRegressor(random_state=seed)

FACTORIES["my_model"] = _my_model
```

Then run across all 35 tasks × 3 subject-grouped splits:

```bash
python run_paper_benchmark.py --model my_model --seeds 0 1 2 --out results/paper_v1
```

---

## Repository Layout

- `docs/` — Static GitHub Pages site & interactive 16-model leaderboard (`index.html`, `app.js`, `styles.css`, `data/leaderboard.json`, `assets/`).
- `conformance-bench/` — Task loaders (`tasks/`), ICE conformance metrics (`conformance/metrics.py`), 16+ model wrappers (`conformance/models.py`), deterministic benchmark runner (`run_paper_benchmark.py`), statistical/figure pipeline (`analyze_paper.py`), unit tests (`test_paper_metrics.py`), and per-seed JSON results (`results/paper_v1/`).
- `manuscript_bench/` — Target *BMC Medical Research Methodology* manuscript (`main.tex`, `main.pdf`, `references.bib`, `tables/`, `figs/`).
- `BENCHMARK_DATASETS.md` — Dataset catalogue, checksums, and upstream open-access download instructions (no raw third-party datasets are redistributed in git).

---

## Citation

```bibtex
@article{wolber2026cleverhans,
  author  = {Wolber, Jonas C. and Schuppert, Andreas},
  title   = {Clever Hans Biomedical Bench: a multi-tier causal identifiability benchmark
             for evaluating physiological conformance of tabular foundation models},
  journal = {BMC Medical Research Methodology (submitted)},
  year    = {2026},
  url     = {https://github.com/Prgrmmrjns/Cleverhans-Biomedical-Bench}
}
```
