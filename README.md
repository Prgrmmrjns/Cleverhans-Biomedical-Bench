<p align="center">
  <img src="docs/assets/banner.png" alt="Clever Hans Biomedical Bench" width="100%" />
</p>

<p align="center">
  <a href="https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/"><img src="https://img.shields.io/badge/Website%20%26%20Leaderboard-GitHub%20Pages-0284c7?style=for-the-badge" alt="Website & Leaderboard" /></a>
  <img src="https://img.shields.io/badge/Tasks-32%20(14%20Families)-0d9488?style=for-the-badge" alt="32 Tasks" />
  <img src="https://img.shields.io/badge/Models-16%20Evaluated-6366f1?style=for-the-badge" alt="16 Models" />
  <img src="https://img.shields.io/badge/Data-100%25%20Open%20Access-10b981?style=for-the-badge" alt="Zero DUA" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-slate?style=for-the-badge" alt="MIT License" /></a>
</p>

---

**High held-out $R^2$ does not guarantee that a tabular foundation model obeys physiology.**

**Clever Hans Biomedical Bench** is an open-access, four-tier causal identifiability benchmark for auditing whether tabular foundation models, causal inference frameworks, deep tabular networks, and GBDTs produce **physiologically conformant counterfactual ("what-if") predictions** across **32 biomedical tasks in 14 families** — with **zero credentialed database barriers**.

- 🌐 **Interactive Leaderboard & Quickstart:** [`https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/`](https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/) *(enable GitHub Pages from `main` → `/docs`)*
- 📄 **Manuscript:** [`manuscript_bench/main.pdf`](manuscript_bench/main.pdf) *(submitted to BMC Medical Research Methodology — Real-World Evidence & Data Quality Collection)*

---

## Key Visual: 16-Model × 14-Family Conformance Matrix

<p align="center">
  <img src="docs/assets/fig2_conformance_heatmap.png" alt="16-model conformance heatmap across 14 biomedical task families" width="100%" />
</p>

---

## 16-Model Headline Leaderboard (14-Family Macro-Means, 3 Grouped Splits)

| Model | Paradigm | Mean $R^2$ ↑ | Sign Agr ↑ | ICE Mono Viol ↓ | Excursion SD ↓ | Selectivity ↑ | T1 ICE RMSE ↓ | T4 Sign ↑ |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **TabPFN-4** | Tabular FM | **0.476** | 0.853 | 0.182 | 0.025 | 0.891 | **0.18** | 0.700 |
| **CCPFN** | Causal PFN | 0.442 | 0.830 | **0.089** | **0.014** | 0.870 | 1.06 | 0.655 |
| **EBM** | Additive GAM | 0.434 | 0.863 | 0.498 | 0.079 | 0.873 | 1.86 | 0.702 |
| **TabICLv2** | Tabular FM | 0.434 | 0.856 | 0.316 | 0.072 | 0.901 | 0.65 | 0.676 |
| **TabDPT** | Tabular FM | 0.428 | 0.846 | 0.269 | 0.049 | 0.893 | 0.50 | 0.674 |
| **TabPFN-v3** | Tabular FM | 0.411 | 0.843 | 0.300 | 0.062 | 0.916 | 0.24 | 0.654 |
| **Ridge** | Linear | 0.410 | 0.821 | 0.013 | 0.007 | 0.869 | 26.78 | 0.667 |
| **Linear** | Linear | 0.405 | 0.790 | 0.124 | 6.850 | 0.901 | 24.54 | 0.667 |
| **CatBoost** | GBDT | 0.401 | 0.840 | 0.528 | 0.132 | 0.828 | 5.75 | 0.666 |
| **Random Forest** | Trees | 0.390 | 0.844 | 0.539 | 0.109 | 0.858 | 7.05 | 0.666 |
| **DoWhy GCM** | Explicit DAG SCM | 0.385 | 0.843 | 0.526 | 0.148 | **1.000** | 5.19 | 0.658 |
| **TabM** | Deep Tabular | 0.379 | 0.827 | 0.161 | 0.035 | 0.872 | 4.72 | 0.632 |
| **LightGBM** | GBDT | 0.376 | 0.847 | 0.513 | 0.147 | 0.902 | 5.87 | 0.673 |
| **EconML DML** | Double ML | 0.328 | 0.788 | **0.090** | 0.211 | 0.798 | 11.68 | 0.623 |
| **XGBoost** | GBDT | 0.292 | 0.826 | 0.676 | 0.288 | 0.870 | 5.68 | 0.644 |
| **XGB-Mono** | Monotonic GBDT | 0.284 | **0.928** | **0.000** | **0.000** | 0.893 | 6.12 | **0.833** |

<sub>*Multi-point ICE monotonicity violation rate and excursion SD are averaged across the 13 multi-point families ($n_{\text{grid}} \ge 3$); Tier 1 exact CKD-EPI ICE RMSE is in mL/min/1.73 m$^2$.*</sub>

---

## Four-Tier Causal Identifiability Ladder

| Tier | Design | Families / Tasks | What It Tests |
| :-: | :--- | :--- | :--- |
| **T1** | **Exact Biophysical Law** | 1 family / 1 task (`NHANES` CKD-EPI 2021) | Exact counterfactual ICE RMSE & female/male ($\kappa=0.7/0.9$) kinks |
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

Then run across all 32 tasks × 3 subject-grouped splits:

```bash
python run_paper_benchmark.py --model my_model --seeds 0 1 2 --out results/paper_v1
```

---

## Repository Layout

- `docs/` — Static GitHub Pages site & interactive 16-model leaderboard (`index.html`, `app.js`, `styles.css`, `data/leaderboard.json`, `assets/`).
- `conformance-bench/` — Task loaders (`tasks/`), ICE conformance metrics (`conformance/metrics.py`), 16+ model wrappers (`conformance/models.py`), deterministic benchmark runner (`run_paper_benchmark.py`), statistical/figure pipeline (`analyze_paper.py`), unit tests (`test_paper_metrics.py`), and per-seed JSON results (`results/paper_v1/`).
- `manuscript_bench/` — Target *BMC Medical Research Methodology* manuscript (`main.tex`, `main.pdf`, `cover_letter.md`, `references.bib`, `tables/`, `figs/`).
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
