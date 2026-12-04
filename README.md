<p align="center">
  <img src="docs/assets/banner.png" alt="Clever Hans Biomedical Bench" width="100%" />
</p>

<p align="center">
  <a href="https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/"><img src="https://img.shields.io/badge/Website%20%26%20Leaderboard-GitHub%20Pages-0284c7?style=for-the-badge" alt="Website & Leaderboard" /></a>
  <img src="https://img.shields.io/badge/Tasks-35%20(17%20Families)-0d9488?style=for-the-badge" alt="35 Tasks" />
  <img src="https://img.shields.io/badge/Models-19%20Evaluated-6366f1?style=for-the-badge" alt="19 Models" />
  <img src="https://img.shields.io/badge/Data-100%25%20Open%20Access-10b981?style=for-the-badge" alt="Zero DUA" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-slate?style=for-the-badge" alt="MIT License" /></a>
</p>

---

**High held-out $R^2$ does not guarantee that a tabular foundation model obeys physiology.**

**Clever Hans Biomedical Bench** is an open-access, four-tier causal identifiability benchmark for auditing whether tabular foundation models, causal inference frameworks, deep tabular networks, and GBDTs produce **physiologically conformant counterfactual ("what-if") predictions** across **35 biomedical tasks in 17 families** — with **zero credentialed database barriers**.

- 🌐 **Interactive Leaderboard & Quickstart:** [`https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/`](https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/)
- 📄 **Manuscript:** [`manuscript_bench/main.pdf`](manuscript_bench/main.pdf) *(submitted to BMC Medical Research Methodology — Real-World Evidence & Data Quality Collection)*

---

## Key Visual: Accuracy ($R^2$) vs. Identifiable Conformance Score (`ICS`, 0–100)

<p align="center">
  <img src="docs/assets/fig_main2_pareto_and_ics.png" alt="Accuracy vs Identifiable Conformance Score (ICS 0-100) and Tier 4 Confounding Collapse" width="100%" />
</p>

---

## 19-Model Headline Leaderboard (Ranked by Tier-Balanced ICS, 0–100)

**Identifiable Conformance Score (`ICS`, 0–100)** = $25 \cdot (\mathrm{Sign}_{1\text{--}3} + \mathrm{Smooth}_{1\text{--}3} + \mathrm{Sel}_{1\text{--}3} + \mathrm{Fid}_{\mathrm{T1}})$, weighting Tiers 1, 2, and 3 equally within each pillar and using sign-invariant multi-point smoothness ($K \ge 3$). **Tier 4a Smoothness** (VitalDB titration) and **Tier 4b Trap Sign** (T1D CGM + BP meds) are reported separately.

| Model | Paradigm | **ICS (±SD)** ↑ | Mean $R^2$ (±SD) ↑ | Sign | Smooth | Select. | T1 Fid. | T4a Smooth | T4b Trap Sign ↑ |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **TabPFN-4** | Tabular FM (API) | **93.7 ± 0.7** | **0.568 ± 0.007** | 0.979 | 0.944 | 0.919 | 0.907 | 0.731 | 0.136 |
| **TabDPT** | Tabular FM | **93.6 ± 0.5** | 0.528 ± 0.006 | 0.979 | 0.916 | 0.922 | **0.927** | 0.555 | 0.112 |
| **CCPFN**‡ | Causal FM | 92.6 ± 0.8 | 0.538 ± 0.007 | 0.974 | 0.960 | 0.897 | 0.874 | **0.916** | 0.124 |
| **TabICLv2** | Tabular FM | 92.3 ± 0.4 | 0.532 ± 0.009 | 0.994 | 0.884 | 0.926 | 0.889 | 0.435 | 0.131 |
| **TabM** | Deep Tabular | 91.8 ± 0.4 | 0.485 ± 0.027 | 0.982 | **0.965** | 0.901 | 0.822 | 0.772 | 0.123 |
| **TabPFN-v3** | Tabular FM | 91.4 ± 0.6 | 0.513 ± 0.022 | 0.990 | 0.886 | **0.935** | 0.847 | 0.398 | 0.126 |
| **CatBoost (Tuned)** | GBDT (3-fold CV) | 90.1 ± 0.4 | 0.534 ± 0.008 | 0.992 | 0.878 | 0.890 | 0.845 | 0.473 | 0.164 |
| **XGBoost (Tuned)** | GBDT (3-fold CV) | 89.0 ± 1.3 | 0.524 ± 0.006 | **0.997** | 0.842 | 0.931 | 0.790 | 0.297 | 0.124 |
| **LightGBM** | GBDT (default) | 87.5 ± 1.9 | 0.479 ± 0.017 | 0.985 | 0.817 | 0.926 | 0.774 | 0.059 | 0.258 |
| **EBM** | Glassbox GAM | 87.1 ± 0.6 | 0.531 ± 0.013 | 0.990 | 0.799 | 0.898 | 0.798 | 0.133 | 0.173 |
| **CatBoost** | GBDT (default) | 86.4 ± 0.8 | 0.502 ± 0.010 | 0.980 | 0.807 | 0.870 | 0.799 | 0.066 | 0.214 |
| **EconML LinearDML**‡ | Linear DML | 84.2 ± 0.6 | 0.434 ± 0.002 | 0.935 | 1.000 | 0.834 | 0.600 | 1.000 | 0.194 |
| **Random Forest** | Bagged Trees | 84.0 ± 0.9 | 0.490 ± 0.016 | 0.984 | 0.771 | 0.892 | 0.713 | 0.087 | 0.276 |
| **XGBoost** | GBDT (default) | 81.8 ± 1.6 | 0.412 ± 0.011 | 0.974 | 0.622 | 0.897 | 0.780 | 0.031 | **0.303** |
| **Linear** | Linear (OLS) | 80.8 ± 1.0 | 0.491 ± 0.011 | 0.921 | 1.000 | 0.915 | 0.397 | 1.000 | 0.167 |
| **Ridge** | Linear (L2) | 79.9 ± 0.8 | 0.495 ± 0.007 | 0.958 | 1.000 | 0.892 | 0.347 | 1.000 | 0.167 |
| **EconML Spline-DML**‡ | Spline-Forest DML | 77.7 ± 1.3 | 0.461 ± 0.012 | 0.951 | 0.763 | 0.853 | 0.540 | 0.346 | 0.184 |
| *XGB-Mono (known signs)* | *Oracle Bound* | *92.3 ± 0.5* | *0.405 ± 0.015* | *0.999* | *1.000* | *0.912* | *0.780* | *1.000* | ***0.501*** |
| *DoWhy GCM (known DAG)* | *Oracle Bound* | *89.5 ± 1.2* | *0.486 ± 0.015* | *0.988* | *0.800* | *1.000* | *0.793* | *0.049* | *0.238* |

<sub>*‡ Fitted per designated probe column $T$. Oracle-structural reference bounds receive ground-truth signs (`XGB-Mono`) or domain DAG (`DoWhy GCM`) at fit time.*</sub>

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
