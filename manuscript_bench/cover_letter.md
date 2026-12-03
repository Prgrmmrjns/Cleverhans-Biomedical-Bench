**To:** Editorial Board and Guest Editors, *BMC Medical Research Methodology*  
**Collection:** *Real-world evidence and data quality in healthcare*  
**Date:** December 3, 2026  

Dear Editors,

We are pleased to submit our Research Article, **"Clever Hans Biomedical Bench: a multi-tier causal identifiability benchmark for evaluating physiological conformance of tabular foundation models,"** for consideration in *BMC Medical Research Methodology* as part of the Collection **"Real-world evidence and data quality in healthcare."**

Pretrained tabular foundation models (such as TabPFN-v3, TabPFN-4, TabICLv2, TabDPT, and continuous-treatment causal prior-fitted networks such as CCPFN) increasingly match or surpass gradient-boosted decision trees on observational prediction benchmarks. Yet when machine learning models trained on real-world healthcare data are interrogated for "what-if" clinical guidance, standard held-out accuracy metrics (e.g., $R^2$ or RMSE) fail to detect non-monotonic dose–response reversals, spurious proxy leakage, or confounding by indication. Crucially, without stratifying tasks by causal identifiability, benchmark audits conflate algorithmic inductive bias with unidentifiable observational confounding.

Our manuscript makes three methodological contributions directly aligned with the scope of the *Real-world evidence and data quality in healthcare* Collection:

1. **A four-tier causal identifiability benchmark across 32 open-access biomedical tasks (14 families):** Spanning exact biophysical laws (Tier 1: CKD-EPI 2021 eGFR), randomized/protocol/genetic anchors (Tier 2: FDA ECGRDVQ cardiac safety, graded exercise physiology, Mendelian *cis*-eQTLs), measured observational panels with linked and unlinked negative controls (Tier 3: CGMacros nutrition, DepMap/CCLE multi-omics, GDSC2 pharmacogenomics), and closed-loop real-world clinical traps (Tier 4: MetaboNet type 1 diabetes CGM, VitalDB intraoperative anaesthesia, and NHANES antihypertensive treatment). All datasets are openly accessible without credentialed data-use barriers.
2. **A 16-model cross-paradigm audit (1,536 task–seed–model cells, 0 failures):** Comparing five tabular/causal foundation models (`TabPFN-v3`, `TabPFN-4`, `TabICLv2` + `TabICLv2-FT`, `TabDPT`, `CCPFN`), two explicit causal inference frameworks (DAG-based `DoWhy GCM` and cross-fitted `EconML DML`), modern deep tabular (`TabM`), glassbox additive (`EBM`), monotonicity-constrained GBDT (`XGB-Mono`), and six classical baselines (`Linear`, `Ridge`, `Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`) across three subject-grouped splits using multi-metric individual conditional expectation (ICE) diagnostics rather than an arbitrary composite score.
3. **Actionable RWE methodological findings:** We show that (i) tabular foundation models and causal PFNs cut ICE monotonicity violations two- to seven-fold relative to unconstrained tree ensembles and recover exact Tier 1 analytical curves to sub-unit precision (`0.18`–`0.24` mL/min/1.73 m$^2$); (ii) supplying an explicit domain DAG (`DoWhy GCM`) eliminates negative-control proxy leakage (`1.000` selectivity) and partially linear Double ML (`EconML DML`) suppresses continuous zig-zags (`0.090` violation rate), yet held-out $R^2$ decouples from monotonicity within identifiable Tiers 2–3 and correlates *negatively* with directional conformance in closed-loop type 1 diabetes ($\tau_b = -0.728, p = 8.8 \times 10^{-5}$); (iii) population-average partial dependence plots mask patient-level ICE violations in $44.7\%$ of seemingly monotone nonlinear evaluations ($58.1\%$ on 9-point continuous grids); and (iv) unmeasured confounding in real-world Tier 4 tables defeats every unconstrained learner and observational causal framework—including `TabPFN-4`, `CCPFN`, `DoWhy GCM`, and `EconML DML`—unless explicit structural constraints such as monotonicity (`XGB-Mono`) are enforced.

We confirm that this manuscript is original, has not been published previously, and is not under consideration by any other journal. All authors have reviewed and approved the final manuscript and declare no competing interests. All analyses rely exclusively on publicly available, de-identified datasets (ethics approval not applicable), and reporting follows TRIPOD+AI principles. Open-access publication is covered under RWTH Aachen University's institutional Springer Nature / DEAL agreement.

Thank you for your time and consideration. We look forward to your editorial assessment.

Sincerely,

**Jonas C. Wolber** (Corresponding Author)  
Joint Research Center for Computational Biomedicine  
RWTH Aachen University, Aachen, Germany  
Email: jwolber@ukaachen.de  

**Prof. Dr. Andreas Schuppert**  
Joint Research Center for Computational Biomedicine  
RWTH Aachen University, Aachen, Germany
