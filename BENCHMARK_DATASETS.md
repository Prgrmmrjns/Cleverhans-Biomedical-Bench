# Benchmark Dataset Catalogue

Clever Hans Biomedical Bench comprises **36 open-access biomedical regression tasks across 18 task families** (46 causal probes and 112 negative-control probes), organized into **Identifiable Tasks** (29 tasks, 12 families) and **Confounded Clinical Traps** (7 tasks, 6 families). Every task uses strictly open-access datasets with zero Data Use Agreement (DUA) barriers; no raw third-party patient data are redistributed in git.

## 1. Identifiable Tasks (29 Tasks, 12 Families)

| Family | Domain | Source Dataset | $N$ (Groups) | Causal Probes (Direction) | Negative Controls & Covariate Structure |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CKD-EPI 2021 (eGFR)** | Nephrology | NHANES 2021–2023 (`DEMO_L`, `BIOPRO_L`) | 5,650 (5,650) | Serum creatinine (`-`) | Exact formula; Linked: urea, uric acid; Unlinked: albumin, glucose |
| **FIB-4 Liver Fibrosis** | Hepatology | NHANES 2021–2023 (`BIOPRO_L`, `CBC_L`) | 5,498 (5,498) | AST (`+`), ALT (`-`), Platelets (`-`) | Exact formula; correlated AST–ALT ($r=0.71$); Linked: GGT, ALP, bilirubin; Unlinked: SCr, glucose |
| **ALBI Liver Reserve** | Hepatology | NHANES 2021–2023 (`BIOPRO_L`) | 5,471 (5,471) | Bilirubin (`+`), Albumin (`-`) | Exact formula; Linked: AST, ALT, GGT, ALP; Unlinked: SCr, potassium |
| **Du Bois BSA** | Oncology | NHANES 2021–2023 (`BMX_L`) | 5,982 (5,982) | Weight (`+`), Height (`+`) | Exact formula (BMI updated jointly with weight); Linked: BMI, waist, arm; Unlinked: age, sex |
| **Cardiac Safety (PK/PD QTc)** | Cardiology | FDA ECG-RDVQ (PhysioNet) | 1,632 (22) | Dofetilide, Quinidine, Ranolazine (`+`) | 5-arm randomized crossover; Unlinked null: verapamil plasma concentration |
| **Cardiac Safety (ITT Arm)** | Cardiology | FDA ECG-RDVQ (PhysioNet) | 763 (22) | Randomized arm vs. placebo (`+`) | Peak 1.5–5.0 h post-dose; Unlinked null: verapamil arm |
| **Exercise Physiology (3 tasks)** | Exercise Physiol. | PhysioNet Treadmill & ActES Cycle Ergometer | 791–29,332 (18–857) | Speed / Power (`+`) $\to$ HR, $\dot{V}\mathrm{O}_2$ | Protocol-driven ramp; elapsed time omitted |
| ***cis*-eQTL (8 tasks)** | Genomics | GEUVADIS + 1000 Genomes Phase 3 | 445 (445) $\times$ 8 | Lead *cis*-SNP dosage (`7+, 1-`) | Germline Mendelian anchor; Unlinked: 4 *trans*-SNPs/gene; top-5 ancestry PCs |
| **Postprandial Nutrition** | Nutrition | CGMacros (PhysioNet) | 1,641 (45) | Net carbs (`+`), Fiber (`-`) | Controlled for fat, protein, baseline glucose, HbA1c, BMI, cyclic hour, sensor |
| **Amplicon CN $\to$ mRNA (6 tasks)** | Cancer Genomics | Broad DepMap 24Q4 Public | 1,597 (1,597) $\times$ 6 | Target copy number (`+`) | Linked: 4 co-amplified neighbor genes ($r \approx 0.86\text{--}1.0$); Unlinked: 2 |
| **mRNA $\to$ Protein (2 tasks)** | Proteomics | CCLE Quantitative Proteomics + DepMap | 370 (370) $\times$ 2 | Target mRNA (`+`) | Linked: 4 co-amplified neighbor mRNAs |
| **Drug Sensitivity IC50 (3 tasks)** | Pharmacogenomics | GDSC2 rel. 8.5 + DepMap 24Q4 | 945–959 (945–959) | TP53 mut (`+`), BRAF mut (`-`), ERBB2 CN (`-`) | Linked: 4 17q12 CN; Unlinked: 4 passenger mutations / 2 CN; top-20 lineages |

## 2. Confounded Clinical Traps (7 Tasks, 6 Families)

| Family | Domain | Source Dataset | $N$ (Groups) | Causal Probes (Trial / Drug Truth) | Real-World Confounding Mechanism |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **T1D Meal-Dosed CGM** | Endocrinology | MetaboNet (13 open cohorts; excludes DUA cohorts) | 24,273 (244) | Insulin on board (`-`), Carbs (`+`) | Patients take mealtime insulin boluses to compensate for eaten carbs (often unlogged) |
| **Propofol $\to$ BIS** | Anesthesia | VitalDB | 36,096 (247) | Effect-site propofol $C_e$ (`-`) | Intraoperative titration to BIS under unmeasured surgical stimulation |
| **Volatile Agent $\to$ BIS (2 tasks)** | Anesthesia | VitalDB | 17,679–31,379 (157–191) | End-tidal sevoflurane / desflurane (`-`) | Intraoperative closed-loop titration; quality-filtered ($\mathrm{SR} \le 10$) |
| **Ventilation $\to$ $\mathrm{EtCO}_2$** | Anesthesia | VitalDB | 48,865 (295) | Minute ventilation (`-`) | Closed-loop feedback titration when exhaled $\mathrm{EtCO}_2$ rises |
| **Vasopressor $\to$ MAP** | Anesthesia | VitalDB | 32,497 (110) | Phenylephrine infusion (`+`) | Initiated during intraoperative hypotension and weaned upon recovery |
| **Antihypertensive $\to$ SBP** | Cardiovascular | NHANES 2021–2023 (`BPXO_L`, `BPQ_L`) | 6,054 (6,054) | On BP medication (`-`) | Confounding by indication: pre-treatment baseline hypertension is unmeasured |

## 3. Upstream Data Sources & Download Scripts

See [`conformance-bench/README.md`](conformance-bench/README.md) for automated fetch commands (`fetch_omics.py`, `fetch_geuvadis_genotypes.py`, `prefetch_vitaldb.py`):

- **NHANES 2021–2023:** https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2021-2023 (Public Domain)
- **FDA ECG-RDVQ:** https://doi.org/10.13026/C2HP45 (ODC-By v1.0)
- **Treadmill Maximal Exercise Tests:** https://doi.org/10.13026/7ezk-j442 (CC BY-NC-SA)
- **ActES Cycle Ergometer Tests:** https://doi.org/10.13026/2qs3-kh43 (ODC-By v1.0)
- **CGMacros:** https://doi.org/10.13026/3z8q-x658 (PhysioNet Open Access)
- **GEUVADIS & 1000 Genomes Phase 3:** https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-GEUV-1 & https://doi.org/10.1038/nature15393
- **Broad DepMap 24Q4 Public:** https://doi.org/10.25452/figshare.plus.27993248.v1 (CC BY 4.0)
- **CCLE Proteomics & GDSC2 rel. 8.5:** Nusinow et al. (*Cell*, 2020) & Iorio et al. (*Cell*, 2016; academic/non-commercial)
- **VitalDB:** https://vitaldb.net/ (CC BY-NC-SA;Lee et al., *Scientific Data*, 2022)
- **MetaboNet:** https://metabo-net.org/ (Open T1D cohorts; Wolff et al., *J Diabetes Sci Technol*, 2026)
