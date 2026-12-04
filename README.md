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

## Key Visual: Accuracy ($R^2$) vs. Identifiable Conformance Score (`ICS`, 0–100)

<p align="center">
  <img src="docs/assets/fig_main2_pareto_and_ics.png" alt="Accuracy vs Identifiable Conformance Score (ICS 0-100) and Tier 4 Confounding Collapse" width="100%" />
</p>

---

## 16-Model Headline Leaderboard (Ranked by ICS, 0–100)

**Identifiable Conformance Score (`ICS`, 0–100)** = equal-weighted mean of 4 bounded $[0,1]$ pillars on identifiable Tiers 1–3 (**Sign Agreement**, **ICE Smoothness**, **Negative-Control Selectivity**, and **Tier 1 Exact Fidelity**; weight-sensitivity $\rho = 0.952$–$0.987$). **Tier 4 Trap Sign** is reported separately to expose unmeasured clinical confounding.

| Model | Paradigm | **ICS (0–100)** ↑ | Mean $R^2$ ↑ | Sign (T1–3) | Smooth (T1–3) | Selectivity | T1 Fidelity | Tier 4 Trap Sign ↑ |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **TabDPT** | Tabular FM | **94.3** | 0.528 | 0.982 | 0.935 | 0.926 | **0.927** | 0.674 |
| **TabPFN-4** | Tabular FM (API) | 93.6 | **0.568** | 0.977 | 0.936 | 0.922 | 0.907 | 0.700 |
| **CCPFN**‡ | Causal FM | 93.0 | 0.538 | 0.972 | **0.973** | 0.902 | 0.874 | 0.655 |
| **TabICLv2** | Tabular FM | 92.5 | 0.532 | **0.994** | 0.890 | 0.927 | 0.889 | 0.676 |
| **TabM** | Deep Tabular | 91.7 | 0.485 | 0.981 | 0.959 | 0.906 | 0.822 | 0.632 |
| **TabPFN-v3** | Tabular FM | 91.5 | 0.513 | 0.989 | 0.885 | **0.939** | 0.847 | 0.654 |
| **LightGBM** | GBDT | 87.8 | 0.479 | 0.984 | 0.821 | 0.932 | 0.774 | 0.673 |
| **EBM** | Glassbox GAM | 87.4 | 0.531 | 0.989 | 0.808 | 0.902 | 0.798 | **0.702** |
| **CatBoost** | GBDT | 86.9 | 0.502 | 0.979 | 0.818 | 0.879 | 0.799 | 0.666 |
| **Random Forest** | Bagged Trees | 85.0 | 0.490 | 0.983 | 0.804 | 0.901 | 0.713 | 0.666 |
| **EconML DML**‡ | Double ML | 83.6 | 0.434 | 0.932 | 0.972 | 0.839 | 0.600 | 0.623 |
| **XGBoost** | GBDT | 82.8 | 0.412 | 0.973 | 0.649 | 0.909 | 0.780 | 0.644 |
| **Ridge** | Linear (L2) | 79.8 | 0.495 | 0.955 | 1.000 | 0.890 | 0.347 | 0.667 |
| **Linear** | Linear (OLS) | 79.6 | 0.491 | 0.914 | 0.960 | 0.914 | 0.397 | 0.667 |
| *XGB-Mono (known signs)* | *Oracle Bound* | *92.6* | *0.405* | *0.999* | *1.000* | *0.923* | *0.780* | *0.833* |
| *DoWhy GCM (known DAG)* | *Oracle Bound* | *90.0* | *0.486* | *0.987* | *0.819* | *1.000* | *0.793* | *0.658* |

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
