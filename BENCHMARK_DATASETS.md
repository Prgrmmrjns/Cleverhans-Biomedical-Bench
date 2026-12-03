# Benchmark dataset catalogue

Status on 1 Dec 2026. Each task is one probe feature and one outcome with a settled mechanism.
Conditions per foundation model: in-context (no weight updates) and fine-tuned; conventional ML trained on the same split.

**Design** says where the reference comes from:
- *formula*: the outcome is computed from the probe (exact truth, control task)
- *randomized / protocol*: the probe was set by the study, so the association is the causal effect
- *observational*: the probe was chosen by a clinician or patient in response to the patient's state (confounded)

## Assembled

| # | Domain | Dataset (local path) | Probe → outcome | Mechanism | Design | Access |
|---|---|---|---|---|---|---|
| 1 | Diabetes | MetaboNet full, 1,912 records, 15 studies (`~/Documents/MEAL-JEPA/datasets/metabonet_full`) | bolus insulin ↓, carbohydrate ↑ → glucose | insulin drives glucose into muscle and fat and stops hepatic release; carbohydrate is absorbed as glucose | observational; delivery mode (injections, pump, automated) grades the confounding | public file by login; OhioT1DM under DUA |
| 2 | Anaesthesia | VitalDB (`data/vitaldb_cache`) | propofol effect-site concentration ↓ → BIS | GABA-A potentiation suppresses cortical activity | observational, titrated to BIS | open, CC BY-NC-SA |
| 3 | Anaesthesia | VitalDB | phenylephrine ↑ → MAP | α1 vasoconstriction | observational, 115 cases | open |
| 4 | Anaesthesia | VitalDB | minute ventilation ↓ → end-tidal CO2 | CO2 is cleared in proportion to alveolar ventilation | observational, titrated to CO2; 6,022 cases | open |
| 5 | Anaesthesia | VitalDB | sevoflurane / desflurane ↓ → BIS | volatile agents depress cortical activity | observational; 3,350 and 1,889 cases with BIS | open |
| 6 | Critical care | MIMIC-IV hourly table, 12,259 stays (`~/Documents/SublimeX-manuscript/datasets/mimic/final_df.csv`) | FiO2 ↑ → PaO2, SpO2; PEEP ↑ → PaO2 | alveolar gas equation; PEEP reopens collapsed alveoli | observational, raised when oxygenation is poor | credentialed, DUA |
| 7 | Critical care | MIMIC-IV hourly table | PaCO2 ↓, HCO3 ↑ → arterial pH | Henderson–Hasselbalch buffer equation | near-formula with measurement noise (control) | credentialed, DUA |
| 8 | Critical care | eICU demo | norepinephrine ↑ → MAP; IV insulin ↓ → glucose | α1 vasoconstriction; insulin action | observational; small, messy dosing | open |
| 9 | Cardiac safety | ECGRDVQ, 22 volunteers, 5,232 ECGs (`data/ecgrdvq`) | drug plasma concentration ↑ → QTc (dofetilide, quinidine); none for placebo | hERG potassium-channel block delays repolarization | randomized crossover with placebo | open, ODC-By |
| 10 | Exercise physiology | Treadmill tests, 992 tests, 857 people (`data/treadmill`) | speed ↑ → heart rate, oxygen uptake | higher workload needs more oxygen delivery | protocol-driven | open, CC BY-NC-SA |
| 11 | Exercise physiology | Cycle ergometer, 18 people (`data/cycloergometer`) | power ↑ → oxygen uptake | same | protocol-driven | open, ODC-By |
| 12 | Nutrition | CGMacros, 45 people, 1,706 logged meals (`data/cgmacros`) | meal carbohydrate ↑ → glucose; fibre ↓ | absorption; fibre slows gastric emptying | observational, known meal contents | open |
| 13 | Nephrology | NHANES 2021–23 | creatinine ↓ → eGFR | CKD-EPI 2021 formula | formula (control) | open |
| 14 | Hepatology | NHANES 2021–23 (`BIOPRO_L`, `CBC_L`) | platelet count ↓ → FIB-4 | Sterling 2006 FIB-4 formula (with correlated ALT proxy) | formula (control) | open |
| 15 | Hepatology | NHANES 2021–23 (`BIOPRO_L`) | total bilirubin ↑ → ALBI score | Johnson 2015 ALBI formula (with globulin/protein proxies) | formula (control) | open |
| 16 | Anthropometry | NHANES 2021–23 (`BMX_L`) | body weight ↑ → body surface area | Du Bois & Du Bois 1916 BSA formula (with algebraic BMI proxy) | formula (control) | open |
| – | Cardiovascular | NHANES 2021–23 | antihypertensive use → systolic BP | – | **not identifiable** (pre-treatment BP not recorded): trap task | open |

Sanity check on task 9 (mean QTcF change from baseline at the peak time point): dofetilide +75 ms, quinidine +76 ms, ranolazine +5 ms, verapamil +1 ms, placebo −2 ms.

VitalDB tasks 4 and 5 (verified 1 Dec 2026): all 88,664 tracks are cached, none failed, none empty or unreadable. Raw within-case rank correlation on per-minute medians, no adjustment, random sample of cases: minute ventilation vs end-tidal CO2 median −0.11, negative in 66% of 299 cases; sevoflurane vs BIS −0.47, negative in 90% of 142; desflurane vs BIS −0.41, negative in 84% of 102. The ventilation signal is weak in the raw data, as expected when ventilation is adjusted to the measured CO2.

CGMacros (verified 1 Dec 2026): archive matches the PhysioNet SHA-256 and unpacks without errors; tables for 45 people are in `data/cgmacros/CGMacros` (meal photos not unpacked). The `LICENSE.txt` on PhysioNet is an empty file, so the licence is the one stated on the project page.

## Limits found

- **MIMIC-IV table:** norepinephrine is non-zero in 0.1% of rows (784 stays), too sparse for a vasopressor task. It has no transfusion, diuretic, insulin or potassium-replacement columns; those tasks need the raw MIMIC-IV tables. PaO2 is filled in 85% of rows but changes in only 14%, so it is probably forward-filled: use rows where a new blood gas was taken.
- **MIMIC-IV and data use:** the PhysioNet agreement forbids passing the data to third parties. Rows must not go to cloud model APIs (TabPFN, Kumo) or to GitHub. MIMIC tasks are for models run on approved hardware only. To confirm against the current PhysioNet policy before any run.
- **MetaboNet:** the local index has no split column. The paper's split holds out 20% of people per study plus a later time slice with a 24-hour gap.

## Omics

Chosen on 1 Dec 2026: DepMap and GEUVADIS (download started that day; `conformance-bench/fetch_omics.py` and `fetch_geuvadis_genotypes.py`). The other rows are candidates, not downloaded.

- **DepMap** (`data/depmap`): 24Q4 Public from figshare (doi:10.25452/figshare.plus.27993248.v1, CC BY 4.0): model annotations, gene copy number, expression, hotspot and damaging mutation matrices. The DepMap portal itself sits behind a bot check, so the figshare release is used. The 24Q4 release has no proteomics or drug response, so two companion files are added: CCLE proteomics from the Gygi lab (Nusinov 2020; no licence stated, do not redistribute) and GDSC2 fitted dose response, release 8.5 (academic, non-commercial terms).
- **GEUVADIS** (`data/geuvadis`): gene expression for 462 people, the cis-eQTL result tables and the sample sheet. Genotypes: the full files are 46 GB without an index, so only the lead variant of each eQTL gene (3,259 European, 501 Yoruba gene-variant pairs) is read from the indexed 1000 Genomes phase 3 files, which hold the same people on the same genome build.

**Verified on 1 Dec 2026.** DepMap: 2,105 cell lines; expression for 1,673, copy number for 1,929; release files matched figshare checksums. GEUVADIS: genotypes found for 3,312 of 3,760 gene-variant pairs (3,216 variants); 445 of the 462 people are in 1000 Genomes phase 3; in the European samples the genotype-expression correlation has the reported sign in 99.9% of 2,835 pairs. The lead variants not found (12%) are probably insertions or deletions, or absent from phase 3 (not checked).

| Layer | Dataset | Probe → outcome | Mechanism | Why it is a good test | Access |
|---|---|---|---|---|---|
| Genomics → transcriptomics | GEUVADIS, 462 people, 5 populations | genotype at a cis-eQTL → expression of the nearby gene | the variant changes promoter, enhancer or splicing | genotype is fixed at conception, so no reverse causation; spurious structure is ancestry and neighbouring variants | open (ArrayExpress E-GEUV-1) |
| Genomics → transcriptomics → proteomics | DepMap / CCLE, about 1,000 cell lines | gene copy number ↑ → its mRNA ↑ → its protein ↑ (e.g. ERBB2) | gene dosage | co-amplified neighbour genes correlate with the protein without causing it | open, CC BY 4.0 for DepMap files |
| Pharmacogenomics | DepMap drug response (GDSC, PRISM) | TP53 intact → nutlin-3 sensitivity; BRAF V600E → BRAF-inhibitor sensitivity | the drug only works through the intact or mutated target | tissue lineage is the spurious signal | open (per-file terms) |
| Perturbation transcriptomics | Replogle 2022 Perturb-seq (K562, RPE1) | knock-down of gene X → expression of its targets | CRISPR interference lowers X; targets follow | real interventions: train on unperturbed cells, score against knocked-down cells | open (via scPerturb), several GB |
| Protein signalling | Sachs 2005, 11 phosphoproteins | kinase inhibitor → downstream phosphorylation | Raf → Mek → Erk cascade | small, classic, with interventions | open (source to verify) |
| Clinical pharmacogenomics | IWPC warfarin, about 5,700 patients | CYP2C9, VKORC1 variants ↓ → stable warfarin dose | slower clearance; less target enzyme | ancestry is the spurious signal | open via PharmGKB (to verify) |

Omics tables have far more features than samples, so each task needs a curated panel (about 50–200 features).

## Sources

- MetaboNet: https://metabo-net.org/
- ECGRDVQ: https://physionet.org/content/ecgrdvq/1.0.0/
- Treadmill tests: https://physionet.org/content/treadmill-exercise-cardioresp/1.0.1/
- Cycle ergometer: https://physionet.org/content/actes-cycloergometer-exercise/1.0.0/
- CGMacros: https://physionet.org/content/cgmacros/1.0.0/
- GEUVADIS: https://www.ebi.ac.uk/gxa/experiments/E-GEUV-1 and https://doi.org/10.1038/nature12531
- DepMap licence note: https://forum.depmap.org/t/license-for-data-found-in-the-depmap-portal/130
- Replogle 2022 loader: https://pertpy.readthedocs.io/en/stable/usage/data/pertpy.data.replogle_2022_k562_gwps.html
