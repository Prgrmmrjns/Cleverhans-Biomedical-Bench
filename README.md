<p align="center">
  <img src="docs/assets/banner.png" alt="Clever Hans Biomedical Bench" width="100%" />
</p>

<p align="center">
  <a href="https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/"><img src="https://img.shields.io/badge/Website%20%26%20Leaderboard-GitHub%20Pages-0284c7?style=for-the-badge" alt="Website & Leaderboard" /></a>
  <img src="https://img.shields.io/badge/Tasks-36%20(18%20Families)-0d9488?style=for-the-badge" alt="36 Tasks" />
  <img src="https://img.shields.io/badge/Models-12%20Core%20Audited-6366f1?style=for-the-badge" alt="12 Models" />
  <img src="https://img.shields.io/badge/Data-100%25%20Open%20Access-10b981?style=for-the-badge" alt="Zero DUA" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-slate?style=for-the-badge" alt="MIT License" /></a>
</p>

---

**High held-out $R^2$ does not mean a model obeys biology — synthetic-SCM pre-training does not immunize tabular foundation models against spurious correlations on real patient data.**

**Clever Hans Biomedical Bench** is an open-access diagnostic benchmark for auditing **spurious correlations and physiological conformance** in tabular foundation models and fair clinical baselines across **36 real-patient and biomedical tasks (18 families)** and **12 core models** (6 foundation models, 4 Group-CV-tuned controls, 2 structural bounds) across 3 subject-disjoint splits with **zero credentialed database barriers**.

- 🌐 **Interactive Leaderboard & Quickstart:** [`https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/`](https://prgrmmrjns.github.io/Cleverhans-Biomedical-Bench/)
- 📄 **Manuscript:** [`manuscript_bench/main.pdf`](manuscript_bench/main.pdf) *(submitted to BMC Medical Research Methodology — Real-World Evidence & Data Quality Collection)*

---

## Framework Overview & Key Visuals

<p align="center">
  <img src="docs/assets/fig_intro_spurious.png" alt="Why High Accuracy Hides Clever Hans Shortcuts in Real Patient Data" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/fig_main1_overview.png" alt="Clever Hans Biomedical Bench: 36 Tasks, 2 Buckets, and PCS Evaluation Protocol" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/fig_main2_pareto_and_ics.png" alt="Accuracy vs Physiological Conformance Score (PCS) and Real-Data PCS" width="100%" />
</p>

---

## 12-Model Core Leaderboard (Physiological Conformance Score, 0–100)

**Physiological Conformance Score (`PCS`, 0–100)** aggregates causal sign agreement (`Sign`), shape smoothness (`Smooth`), unlinked negative-control selectivity (`Unl. Sel.`), and exact-law fidelity (`Eq. Fid.`) across the **27 Identifiable Tasks** (11 clean families weighted equally across clinical equations, experimental/genetic anchors, and observational panels). **Real-Data PCS** excludes exact analytical formulas (21 non-equation tasks). **Conf. Trap** reports the unweighted two-family mean sign agreement on unmeasured-indication traps (Type 1 diabetes CGM and NHANES antihypertensive therapy).

| Model | Paradigm | **PCS (±SD)** ↑ | **Real-Data** ↑ | $R^2$ (±SD) ↑ | Sign ↑ | Smooth ↑ | Unl. Sel. ↑ | Eq. Fid. ↑ | Conf. Trap |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| *Pretrained Tabular & Causal Foundation Models (zero-shot)* | | | | | | | | | |
| **TabDPT** | Tabular FM | **94.7 ± 0.3** | 92.5 | 0.536 ± 0.007 | **0.996** | 0.923 | 0.931 | 0.969 | 0.112 |
| **CCPFN**‡ | Causal FM | 93.6 ± 0.6 | 91.3 | 0.547 ± 0.005 | 0.957 | **0.976** | 0.892 | 0.936 | 0.124 |
| **TabPFN-v3** | Tabular FM | 93.5 ± 1.0 | 90.6 | 0.555 ± 0.009 | 0.991 | 0.885 | 0.934 | 0.971 | 0.126 |
| **TabPFN-4** | Tabular FM (API) | 91.6 ± 0.4 | 87.6 | **0.581 ± 0.003** | 0.976 | 0.886 | 0.891 | 0.986 | 0.136 |
| **TabICLv2** | Tabular FM | 91.3 ± 1.1 | 87.5 | 0.540 ± 0.001 | 0.982 | 0.844 | 0.923 | 0.955 | 0.131 |
| **Kumo Tabular** | Tabular FM (API) | 90.5 ± 0.9 | 85.9 | 0.565 ± 0.005 | 0.983 | 0.802 | 0.932 | **0.988** | 0.128 |
| *Fair Reference Controls (50-trial Group-CV)* | | | | | | | | | |
| **CatBoost** | GBDT (Group-CV) | 94.3 ± 0.7 | 93.2 | 0.566 ± 0.000 | 0.990 | 0.933 | 0.940 | 0.856 | 0.138 |
| **XGBoost** | GBDT (Group-CV) | 94.2 ± 1.7 | **94.0** | 0.559 ± 0.003 | 0.996 | 0.928 | **0.954** | 0.793 | 0.147 |
| **TabM** | Deep Tabular | 92.3 ± 0.5 | 90.7 | 0.511 ± 0.018 | 0.978 | 0.943 | 0.889 | 0.838 | 0.123 |
| **LinearDML**‡ | Linear DML | 88.8 ± 0.9 | 89.1 | 0.421 ± 0.047 | 0.936 | 1.000 | 0.825 | 0.588 | **0.176** |
| *Structural Bounds (ground-truth signs or causal DAG at fit time)* | | | | | | | | | |
| *XGB-Mono (signs)* | *Constrained GBDT* | *96.9 ± 0.4* | *97.9* | *0.557 ± 0.005* | *1.000* | *1.000* | *0.956* | *0.797* | *0.299* |
| *DoWhy GCM (DAG)* | *Causal DAG* | *95.9 ± 0.7* | *97.1* | *0.546 ± 0.005* | *0.993* | *0.949* | *1.000* | *0.743* | *0.117* |

<sub>*‡ Fitted per designated exposure column. Bold marks the best unconstrained model per column. While FMs lead held-out $R^2$ (`TabPFN-4` `0.581`, Holm $p \le 0.035$) and exact clinical equations (`Eq. Fid.` `0.936`–`0.988`), every FM trails Group-CV tree controls on Real-Data PCS (`85.9`–`92.5` vs. `93.2`–`94.0`). Only explicit structural bounds break 97 on Real-Data PCS without losing predictive accuracy.*</sub>

---

## Two-Bucket Benchmark Design (36 Tasks, 18 Families)

| Bucket | Scope | Families / Tasks | What It Audits |
| :--- | :--- | :--- | :--- |
| **Identifiable Tasks** | Exact clinical equations, randomized/protocolized trials, genetic anchors, and controlled observational panels | 11 families / 27 tasks (`NHANES` CKD-EPI, FIB-4, ALBI, Du Bois BSA; `FDA ECG-RDVQ` ITT & PK/PD; PhysioNet exercise ramps; `GEUVADIS` *cis*-eQTL; `CGMacros`; `DepMap`/`CCLE`; `GDSC2`) | Patient-level sign agreement, shape smoothness, paired negative-control selectivity (collinear & orthogonal), exact-law fidelity, PDP masking, joint-BMI counterfactuals, mediation, and OOD transfer |
| **Confounded Clinical Traps** | Closed-loop clinical titration and unmeasured confounding by indication | 7 families / 9 tasks (`VitalDB` propofol/sevoflurane/desflurane/ventilation/phenylephrine; `MetaboNet` T1D CGM across 13 open cohorts; `NHANES` antihypertensive therapy) | Exposes slope inversion and curve oscillation when reactive treatment decisions depend on unmeasured disease severity |

---

## 5-Minute Quickstart

```bash
git clone https://github.com/Prgrmmrjns/Cleverhans-Biomedical-Bench.git
cd Cleverhans-Biomedical-Bench
uv venv --python 3.12 && source .venv/bin/activate
uv pip install numpy scipy pandas scikit-learn xgboost lightgbm catboost dowhy econml

cd conformance-bench
python -m unittest test_paper_metrics.py -v
python run_paper_benchmark.py --prepare-cache --seeds 0 1 2 --out results/paper_v1
python run_paper_benchmark.py --model catboost_tuned --seeds 0 1 2 --out results/paper_v1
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

Then run across all 36 tasks × 3 subject-grouped splits:

```bash
python run_paper_benchmark.py --model my_model --seeds 0 1 2 --out results/paper_v1
```

---

## Repository Layout

- `manuscript_bench/` — *BMC Medical Research Methodology* manuscript (`main.tex`, `main.pdf`, `cover_letter.md`, `references.bib`, `tables/`, `figs/`).
- `conformance-bench/` — Task loaders (`tasks/`), ICE conformance metrics (`conformance/metrics.py`), model wrappers (`conformance/models.py`), deterministic benchmark runner (`run_paper_benchmark.py`), causal mediation & OOD stress tests (`run_scm_stress_tests.py`), vector schematic generators (`schematics.py`, `lucide_icons.py`), statistical/figure pipeline (`analyze_paper.py`), unit tests (`test_paper_metrics.py`), and per-seed JSON results (`results/paper_v1/`).
- `docs/` — Static GitHub Pages site & interactive leaderboard (`index.html`, `app.js`, `styles.css`, `data/leaderboard.json`, `assets/`).
- `BENCHMARK_DATASETS.md` — Dataset catalogue, checksums, and upstream open-access download instructions (no raw third-party datasets are redistributed in git).

## Acknowledgements

Computations were performed with computing resources granted by RWTH Aachen University under project `rwth1951`.
