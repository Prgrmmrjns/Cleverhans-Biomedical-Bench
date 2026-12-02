# Literature Verification & BibTeX Notes (`manuscript_bench`)

Verified on **2026-12-02** for **BMC Medical Research Methodology** (`sn-vancouver-num.bst`).
All 59 entries in [references.bib](file:///Users/jwolber/Documents/fm-conformance/manuscript_bench/references.bib) were verified against primary sources (CrossRef/DOI records, PubMed, arXiv, NeurIPS/PMLR/ACM proceedings, PhysioNet, Figshare+, and CDC/NCHS) via web search and compiled cleanly with `bibtex` against `sn-vancouver-num.bst` (`0` errors; `2` expected `empty pages` warnings for NeurIPS 2025 papers without finalized global proceedings pagination).

---

## 1. Corrections & Caveats vs. Earlier Drafts (`manuscript/references.bib` & `CHAPTER_PLAN.md`)

1. **`phynet2026` placeholder resolved:** Confirmed as Calzavara et al., *"PhyNet: A Physiology-Constrained Monotonic Neural Network for Safe and Explainable Blood Glucose Forecasting"*, *IEEE Transactions on Biomedical Engineering*, 2026, `doi:10.1109/TBME.2026.3730324` (published online ahead of print in September 2026; evaluated on T1DEXI and MetaboNet). Volume/issue/pages are not yet assigned.
2. **2025–2026 preprints verified real (no fabricated keys):**
   - `emerson2023` (`arXiv:2310.14743`): Harry Emerson, Ryan McConville, Matthew Guy (2023).
   - `driverblind2025` (`arXiv:2511.20601`): Heman Shakeri (2025).
   - `namazi2026` (`arXiv:2605.00645`): Alireza Namazi, Heman Shakeri (2026).
   - `hong2026` (`arXiv:2611.15009`): Juwon Hong, Minha Hwang, Venkatesh Shankar (2026; also presented at NeurIPS Workshop on Foundation Models for Temporal Systems).
3. **`tabdpt2024` $\rightarrow$ `tabdpt2025`:** Published at NeurIPS 2025 (*Advances in Neural Information Processing Systems 38*), `arXiv:2410.18164`. Note an author-list discrepancy between `arXiv:2410.18164` (lists 10 authors including Hamidreza Kamkari, with `Maksims Volkovs`) and the NeurIPS 2025 proceedings record (lists 9 authors, omitting Kamkari and spelling `Maks Volkovs`). `references.bib` uses the NeurIPS 2025 proceedings roster and retains `arXiv:2410.18164` in `note`. Camera-ready global page numbers were not yet indexed.
4. **`chronos2025` author list expanded:** Earlier bib had only the first 8 authors; updated to all 23 authors on `arXiv:2510.15821`.
5. **`prokhorenkova2018` (CatBoost) pages fixed:** Corrected from `6638--6648` to `6639--6649` (NeurIPS 2018 Vol. 31 proceedings).
6. **`docas2026` author list completed:** Updated from single author (`Wolber, Jonas C.`) to all four authors (`Wolber, Jonas C.; Samadi, Moein E.; Sellin, Julia; Schuppert, Andreas`), *Intelligence-Based Medicine*, under revision.
7. **Prediction-under-intervention journal checks:**
   - `vangeloven2020`: Confirmed as *European Journal of Epidemiology* 2020;35(7):619–630 (`10.1007/s10654-020-00636-1`) — **not** *Statistics in Medicine*.
   - `dickerman2020`: Confirmed as *European Journal of Epidemiology* 2020;35(7):615–617 (`10.1007/s10654-020-00659-8`).
   - `lin2021`: Confirmed as *Diagnostic and Prognostic Research* 2021;5:3 (`10.1186/s41512-021-00092-9`) — **not** *JAMA Network Open* or *BMC Medical Research Methodology* (though it is a BMC/Springer Nature sister journal).
8. **`zhao2021` year clarification:** Published online July 2019 (`10.1080/07350015.2019.1624293`), assigned to print volume 39, issue 1, pages 272–281 in **2021**.
9. **Model-version alignment with `conformance-bench/conformance/models.py`:**
   - **TabPFN:** `hollmann2025` (*Nature* 2025, TabPFN v2); `grinsztajn2025tabpfn25` (`arXiv:2511.08667`, TabPFN-2.5); `grinsztajn2026tabpfn3` (`arXiv:2605.13986`, TabPFN-3); `jager2026tabpfn35` (`arXiv:2609.17895`, TabPFN-3.5); `priorlabs2026tabpfn4` (Prior Labs release blog post, Nov/Dec 2026—no arXiv technical report exists for TabPFN-4 as of 2026-12-02).
   - **TabICL:** `tabicl2025` (ICML 2025, PMLR 267:50817–50847) and `tabiclv22026` (`arXiv:2602.11139`, TabICLv2—exact checkpoint `tabicl-regressor-v2-20260212` used in `models.py`).
   - **Mitra:** `mitra2025` (NeurIPS 2025, pp. 17831–17876) and `mitrav22026` (`arXiv:2609.04540`, Mitra-v2—exact checkpoint `autogluon/mitra-regressor-2` used in `models.py`).
   - **LimiX:** `limix2025` (`arXiv:2509.03505`, LimiX) and `limix22026` (`arXiv:2609.17488`, LimiX-2—exact checkpoint `stable-ai/LimiX-2` used in `models.py`).
   - **KumoRFM:** `kumorfm2026` (`arXiv:2604.12596`, KumoRFM-2).
10. **Source-code typo noted (not edited):** `conformance-bench/fetch_omics.py` mentions `Nusinov et al., Cell 2020`; verified spelling is **Nusinow** (`nusinow2020`, `10.1016/j.cell.2019.12.023`).
11. **`sn-vancouver-num.bst` formatting rules verified by test compilation:**
    - `sn-vancouver-num.bst` runs `remove.dots` on `@article` `journal` fields (turning `arXiv:2511.08667` into `arXiv:251108667` if placed in `journal`), so arXiv entries use `journal = {arXiv}` with `eprint` / `archivePrefix` / `primaryClass`, which renders the clickable `\href{https://arxiv.org/abs/...}` link cleanly.
    - `@webpage` requires a `type` field (`database on the Internet`, `dataset on the Internet`, `Internet`) to avoid stack errors; `@misc` in `sn-vancouver-num.bst` omits `year` and emits empty-editor/publisher warnings, so online datasets (NHANES, PhysioNet datasets, DepMap 24Q4) use `@webpage` with `lastchecked = {2026-12-02}`.
    - `@article` truncates >6 authors to `et al.` automatically (`sn-vancouver-num.bst` line 743). For `lappalainen2013` (57 named authors + GEUVADIS Consortium), the first 6 authors + `others` with `organization = {GEUVADIS Consortium}` renders identically to the full masthead in Vancouver style (`Lappalainen T, ..., Rivas MA, et al.; GEUVADIS Consortium.`). `auton2015` uses corporate author `{1000 Genomes Project Consortium}`.
    - `@inproceedings` entries in `sn-vancouver-num.bst` suppress `doi` (`adddoiresolver = #0`), so `url = {https://doi.org/...}` is included alongside `doi` where a DOI exists (`chen2016`, `caruana2015`, `tabarena2025`).

---

## 2. Verified Key Inventory

### A. Tabular & Time-Series Foundation Models and Benchmarks

| Key | Type | Citation Summary | Key Verification / Caveats |
|---|---|---|---|
| `hollmann2025` | `@article` | Hollmann N et al. *Nature* 2025;637(8045):319–326 | DOI `10.1038/s41586-024-08328-6` (TabPFN v2) |
| `grinsztajn2025tabpfn25` | `@article` | Grinsztajn L et al. *arXiv* 2025; `2511.08667` | All 26 authors verified on arXiv |
| `grinsztajn2026tabpfn3` | `@article` | Grinsztajn L et al. *arXiv* 2026; `2605.13986` | All 42 authors verified; May 2026 report |
| `jager2026tabpfn35` | `@article` | Jäger B et al. *arXiv* 2026; `2609.17895` | All 47 authors verified via arXiv/DBLP; Sept 2026 report |
| `priorlabs2026tabpfn4` | `@webpage` | Prior Labs. *TabPFN-4: The next step for predictive intelligence*. 2026 | Blog release (`https://priorlabs.ai/blog/tabpfn-4`); no arXiv report |
| `tabicl2025` | `@inproceedings` | Qu J et al. *ICML 2025*, PMLR 267:50817–50847 | Also `arXiv:2502.05564` |
| `tabiclv22026` | `@article` | Qu J, Holzmüller D, Varoquaux G, Le Morvan M. *arXiv* 2026; `2602.11139` | TabICLv2; model used in `conformance-bench` |
| `tabdpt2025` | `@inproceedings` | Ma J et al. *NeurIPS 2025* (Vol. 38); `arXiv:2410.18164` | Camera-ready pages not indexed; see arXiv vs NeurIPS author caveat above |
| `limix2025` | `@article` | Zhang X et al. *arXiv* 2025; `2509.03505` | All 38 authors verified |
| `limix22026` | `@article` | Zhang X et al. *arXiv* 2026; `2609.17488` | All 60 authors verified; LimiX-2 used in `conformance-bench` |
| `mitra2025` | `@inproceedings` | Zhang X et al. *NeurIPS 2025* (Vol. 38):17831–17876 | Also `arXiv:2510.21204` |
| `mitrav22026` | `@article` | Tao Y et al. *arXiv* 2026; `2609.04540` | All 15 authors verified; Mitra-v2 used in `conformance-bench` |
| `tabarena2025` | `@inproceedings` | Erickson N et al. *NeurIPS 2025* Datasets & Benchmarks Track | Spotlight; DOI `10.48550/arXiv.2506.16791`; global pages unfinalized |
| `talent2025` | `@article` | Liu SY et al. *J Mach Learn Res* 2025;26(226):1–16 | TALENT toolbox paper (7 authors verified) |
| `ye2024talent` | `@article` | Ye HJ et al. *arXiv* 2024; `2407.00956` | TALENT companion DL benchmark paper |
| `chronos2025` | `@article` | Ansari AF et al. *arXiv* 2025; `2510.15821` | All 23 authors verified; DOI `10.48550/arXiv.2510.15821` |
| `timesfm2024` | `@inproceedings` | Das A et al. *ICML 2024*, PMLR 235:10148–10167 | Verified |
| `kumorfm2026` | `@article` | Hudovernik V et al. *arXiv* 2026; `2604.12596` | KumoRFM-2 relational foundation model |

### B. Classical Baselines, Explainability, Causal Prediction & Reporting

| Key | Type | Citation Summary | Key Verification / Caveats |
|---|---|---|---|
| `chen2016` | `@inproceedings` | Chen T, Guestrin C. *KDD '16* 2016:785–794 | DOI `10.1145/2939672.2939785` |
| `prokhorenkova2018` | `@inproceedings` | Prokhorenkova L et al. *NeurIPS 2018* (Vol. 31):6639–6649 | Pages corrected from `6638--6648` |
| `ke2017lightgbm` | `@inproceedings` | Ke G et al. *NIPS 2017* (Vol. 30):3149–3157 | LightGBM |
| `breiman2001` | `@article` | Breiman L. *Mach Learn* 2001;45(1):5–32 | DOI `10.1023/A:1010933404324` |
| `pedregosa2011` | `@article` | Pedregosa F et al. *J Mach Learn Res* 2011;12:2825–2830 | Scikit-learn (`LinearRegression`, `RandomForestRegressor`) |
| `friedman2001` | `@article` | Friedman JH. *Ann Stat* 2001;29(5):1189–1232 | DOI `10.1214/aos/1013203451` (PDP & GBM) |
| `goldstein2015` | `@article` | Goldstein A et al. *J Comput Graph Stat* 2015;24(1):44–65 | DOI `10.1080/10618600.2014.907095` (ICE plots) |
| `zhao2021` | `@article` | Zhao Q, Hastie T. *J Bus Econ Stat* 2021;39(1):272–281 | DOI `10.1080/07350015.2019.1624293` (Epub 2019, print 2021) |
| `vangeloven2020` | `@article` | van Geloven N et al. *Eur J Epidemiol* 2020;35(7):619–630 | DOI `10.1007/s10654-020-00636-1` |
| `dickerman2020` | `@article` | Dickerman BA, Hernán MA. *Eur J Epidemiol* 2020;35(7):615–617 | DOI `10.1007/s10654-020-00659-8` |
| `lin2021` | `@article` | Lin L et al. *Diagn Progn Res* 2021;5:3 | DOI `10.1186/s41512-021-00092-9` |
| `caruana2015` | `@inproceedings` | Caruana R et al. *KDD '15* 2015:1721–1730 | DOI `10.1145/2783258.2788613` |
| `collins2024` | `@article` | Collins GS et al. *BMJ* 2024;385:e078378 | DOI `10.1136/bmj-2023-078378` (TRIPOD+AI) |
| `sill1998` | `@inproceedings` | Sill J. *NIPS 1997* (Vol. 10), MIT Press 1998:661–667 | Monotonic Networks |
| `gupta2016` | `@article` | Gupta M et al. *J Mach Learn Res* 2016;17(109):1–47 | Monotonic Calibrated Interpolated Look-Up Tables |
| `chernozhukov2018` | `@article` | Chernozhukov V et al. *Econom J* 2018;21(1):C1–C68 | DOI `10.1111/ectj.12097` (DML) |
| `holm1979` | `@article` | Holm S. *Scand J Stat* 1979;6(2):65–70 | Holm–Bonferroni multiple testing correction |

### C. Prior Physiological Plausibility Audits, Conformance Repair & MetaboNet

| Key | Type | Citation Summary | Key Verification / Caveats |
|---|---|---|---|
| `emerson2023` | `@article` | Emerson H, McConville R, Guy M. *arXiv* 2023; `2310.14743` | DOI `10.48550/arXiv.2310.14743` |
| `driverblind2025` | `@article` | Shakeri H. *arXiv* 2025; `2511.20601` | DOI `10.48550/arXiv.2511.20601` |
| `namazi2026` | `@article` | Namazi A, Shakeri H. *arXiv* 2026; `2605.00645` | DOI `10.48550/arXiv.2605.00645` |
| `hong2026` | `@article` | Hong J, Hwang M, Shankar V. *arXiv* 2026; `2611.15009` | DOI `10.48550/arXiv.2611.15009` |
| `phynet2026` | `@article` | Calzavara A et al. *IEEE Trans Biomed Eng* 2026 | DOI `10.1109/TBME.2026.3730324` (ahead of print) |
| `docas2026` | `@article` | Wolber JC, Samadi ME, Sellin J, Schuppert A. *Intell-Based Med* 2026 | Under revision (IBMED-D-26-00789) |
| `metabonet2026` | `@article` | Wolff MK, Calhoun P, Aiello EM, Qin Y, Royston SF. *J Diabetes Sci Technol* 2026 | DOI `10.1177/19322968261441637` (ahead of print); `arXiv:2601.11505` |

### D. Clinical, Physiological & Pharmacological Benchmark Datasets and Reference Models

| Key | Type | Citation Summary | Key Verification / Caveats |
|---|---|---|---|
| `nhanes2024` | `@webpage` | CDC / NCHS. *NHANES Data, Aug 2021–Aug 2023 Cycle*. 2024 | Official CDC citation format; overview released Sept 2024 |
| `inker2021` | `@article` | Inker LA et al. *N Engl J Med* 2021;385(19):1737–1749 | DOI `10.1056/NEJMoa2102953` (CKD-EPI 2021) |
| `johannesen2014` | `@article` | Johannesen L et al. *Clin Pharmacol Ther* 2014;96(5):549–558 | DOI `10.1038/clpt.2014.155` (ECGRDVQ clinical study) |
| `ecgrdvq2016` | `@webpage` | Johannesen L et al. *ECGRDVQ v1.0.0*. PhysioNet; 2016 | DOI `10.13026/C2HP45` |
| `mongin2021treadmill` | `@webpage` | Mongin D, García Romero J, Alvero Cruz JR. *PhysioNet*; 2021 | Version 1.0.1; DOI `10.13026/7ezk-j442` |
| `chabert2022cycling` | `@webpage` | Chabert C, Mongin D, Hermand E, Collado A, Hue O. *PhysioNet*; 2022 | ActES cycle ergometer v1.0.0; DOI `10.13026/2qs3-kh43` |
| `mongin2022cycling` | `@article` | Mongin D et al. *PLOS ONE* 2022;17(9):e0273981 | Companion paper for ActES; DOI `10.1371/journal.pone.0273981` |
| `das2025cgmacros` | `@article` | Das A et al. *Sci Data* 2025;12:1557 | CGMacros data descriptor; DOI `10.1038/s41597-025-05851-7` |
| `cgmacros2025data` | `@webpage` | Gutierrez-Osuna R, Kerr D, Mortazavi B, Das A. *PhysioNet*; 2025 | Version 1.0.0; DOI `10.13026/3z8q-x658` |
| `lee2022vitaldb` | `@article` | Lee HC et al. *Sci Data* 2022;9:279 | DOI `10.1038/s41597-022-01411-5` (PhysioNet DOI `10.13026/czw8-9p62`) |
| `eleveld2018` | `@article` | Eleveld DJ et al. *Br J Anaesth* 2018;120(5):942–959 | DOI `10.1016/j.bja.2018.01.018` |
| `sahinovic2018` | `@article` | Sahinovic MM, Struys MMRF, Absalom AR. *Clin Pharmacokinet* 2018;57(12):1539–1558 | DOI `10.1007/s40262-018-0672-3` |
| `li2025phenylephrine` | `@article` | Li X, Zheng Y, Zhang J. *BMC Anesthesiol* 2025;25:87 | DOI `10.1186/s12871-025-02944-z` |
| `pollard2018` | `@article` | Pollard TJ et al. *Sci Data* 2018;5:180178 | DOI `10.1038/sdata.2018.178` (eICU-CRD) |
| `marling2020` | `@inproceedings` | Marling C, Bunescu R. *CEUR Workshop Proc* 2020;2675:71–74 | OhioT1DM 2020 update |
| `cappon2023` | `@article` | Cappon G et al. *IEEE Trans Biomed Eng* 2023;70(11):3227–3238 | DOI `10.1109/TBME.2023.3286856` (ReplayBG) |
| `manvirtual2014` | `@article` | Dalla Man C et al. *J Diabetes Sci Technol* 2014;8(1):26–34 | DOI `10.1177/1932296813514502` (UVA/PADOVA) |

### E. Omics Benchmark Datasets (DepMap, CCLE, GDSC, GEUVADIS, 1000 Genomes)

| Key | Type | Citation Summary | Key Verification / Caveats |
|---|---|---|---|
| `broaddepmap2024` | `@webpage` | Broad DepMap. *DepMap 24Q4 Public*. Figshare+; 2024 | DOI `10.25452/figshare.plus.27993248.v1` (posted Dec 2024) |
| `tsherniak2017` | `@article` | Tsherniak A et al. *Cell* 2017;170(3):564–576.e16 | DOI `10.1016/j.cell.2017.06.010` (DepMap foundational paper) |
| `nusinow2020` | `@article` | Nusinow DP et al. *Cell* 2020;180(2):387–402.e16 | DOI `10.1016/j.cell.2019.12.023` (CCLE proteomics) |
| `iorio2016` | `@article` | Iorio F et al. *Cell* 2016;166(3):740–754 | DOI `10.1016/j.cell.2016.06.017` (GDSC2 / pharmacogenomics) |
| `yang2013` | `@article` | Yang W et al. *Nucleic Acids Res* 2013;41(D1):D955–D961 | DOI `10.1093/nar/gks1111` (GDSC resource paper) |
| `lappalainen2013` | `@article` | Lappalainen T et al.; GEUVADIS Consortium. *Nature* 2013;501(7468):506–511 | DOI `10.1038/nature12531` |
| `auton2015` | `@article` | 1000 Genomes Project Consortium. *Nature* 2015;526(7571):68–74 | DOI `10.1038/nature15393` (Phase 3) |

> **Optional CCLE companion papers (verified metadata, omitted from `references.bib` to avoid incomplete >60-author mastheads unless needed):** Ghandi et al. *Nature* 2019;569(7757):503–508 (`10.1038/s41586-019-1186-3`); Barretina et al. *Nature* 2012;483(7391):603–607 (`10.1038/nature11003`).
