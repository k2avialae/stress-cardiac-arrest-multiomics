# Execution Audit Log (`progress.md`)

**Project:** Chronic Stress to Cardiac Arrest — Multi-Omics, snRNA-seq, Supervised ML/ANN, SHAP & AlphaFold Pipeline  
**Environment:** Remote Linux VM (Ubuntu 24.04), Python 3.12.16 (`.venv`), 7.8 GiB RAM, 85 GB free disk  
**Start Timestamp:** 2026-12-05

---

### Stage Status Tracker
- [x] Stage 0: Environment Setup & Data Ingestion (`src/00_download_data.py`)
- [x] Stage 1: Bulk Transcriptomics Preprocessing & EDA (`src/01_bulk_eda.py`)
- [x] Stage 2: Single-Nucleus RNA-seq, K-Means/Leiden & Pseudobulk PyDESeq2 (`src/02_snrna_stress.py`)
- [x] Stage 3: Formal Hypothesis Testing & Pathway Enrichment (`src/03_hypothesis_gsea.py`)
- [x] Stage 4: Leak-Free Supervised ML, ANN, Permutation Control & SHAP (`src/04_ml_predict_shap.py`)
- [x] Stage 5: AlphaFold Structural Biology & Responsible AI Audit (`src/05_alphafold_audit.py`)
- [x] Stage 6: Notebooks, Decoding Guide & Presentation Pack

---

## Stage 0: Environment Setup & Data Ingestion — VERIFIED
- **Python & `.venv`:** Python 3.12.16 in `/home/antigravity/.venv`; Jupyter kernel `stress-cardiac-venv` registered; dependencies frozen to `requirements.txt`; `.vscode/settings.json` configured to `${workspaceFolder}/.venv/bin/python`.
- **Datasets Downloaded & Inspected (NO synthetic data):**
  1. **GSE116250** (`data/raw/GSE116250_rpkm.txt.gz`, 7.49 MB): Human LV bulk RNA-seq RPKM, raw shape `(57,974 genes x 64 samples)` + 2 ID columns (`Gene`, `Common_name`). Conditions from column prefixes & GEO metadata: 14 Non-Failing (`NF`), 37 Dilated Cardiomyopathy (`DCM`), 13 Ischemic Cardiomyopathy (`ICM`). **CRITICAL DATA-CLEANING CATCH:** 656 cells across 65 genes contain exact overflow sentinel `999999999.0` (including `MYH7`, `TNNT2`, `HSPA8`); will be set to `NaN` prior to `log2(RPKM + 1)` transformation and documented transparently.
  2. **GSE29540** (`data/raw/GSE29540_family.soft.gz`, GPL13218): Human peripheral blood post-cardiac arrest two-color microarray, `26,520 probes x 140 arrays`. `VALUE` is already `Lowess-normalized, log2 ratio (Patient/Ref)` (min=-7.062, median=0.035, max=8.833; dye-swap replicate correlation r = +0.94 to +0.99, confirming no sign flip needed). **CRITICAL LEAKAGE CATCH:** The 140 arrays come from **35 unique patients** with **4 technical dye-swap replicate arrays per patient** (21 Good outcome CPC 1–2 [11 CPC1, 10 CPC2 -> 84 arrays] vs 14 Poor outcome CPC 3–5 [5 CPC3, 3 CPC4, 6 CPC5 -> 56 arrays]). To prevent pseudoreplication and catastrophic patient-level leakage:
     - Stage 1 DE & Stage 3 Hypothesis Tests collapse to **35 independent biological patients** (mean across each patient's 4 technical slides).
     - Stage 4 Supervised ML/ANN uses **`StratifiedGroupKFold(n_splits=5)` grouped strictly by `patient_id`** (so all 4 slides of a patient stay together in train or validation, ZERO leakage) AND reports both slide-level (`n=140`) and patient-aggregated (`n=35`) validation metrics!
  3. **GSE263648** (`data/raw/GSE263648_RAW.tar`, 223.85 MB): Mouse LV chronic stress snRNA-seq, extracted 8 Cell Ranger `.h5` files into `data/raw/GSE263648/`:
     - Control (`n=4`): `GSM8195986_CON1` (28.59 MB), `GSM8195987_CON2` (24.99 MB), `GSM8195988_CON3` (28.22 MB), `GSM8195989_CON4` (31.84 MB)
     - Chronic Stress 28-day (`n=4`): `GSM8195990_CS1` (40.07 MB), `GSM8195991_CS2` (16.02 MB), `GSM8195992_CS3` (24.20 MB), `GSM8195993_CS4` (29.91 MB)
  4. **GSE92696** (`data/raw/GSE92696_family.soft.gz`, GPL10558): External validation post-cardiac arrest human peripheral blood microarray, `47,231 probes x 22 patients`, `0 NaNs`, log2 scale (4.79 to 14.32). Outcomes: 10 Good (`CPC1`) vs 12 Poor (`4 CPC4 + 8 CPC5`).

---

## Stage 1: Bulk Transcriptomics Preprocessing & EDA (`src/01_bulk_eda.py`) — VERIFIED (Exit 0)
- **GSE116250 (Human LV, n=64: 14 NF, 37 DCM, 13 ICM):**
  - Replaced `656` invalid `>= 1e8` sentinel values (`999999999.0`) with `NaN`; collapsed `125` duplicate Ensembl IDs (`57,849` unique Ensembl IDs); mapped `34,933 / 57,849` (60.4%) to clean HGNC symbols; retained `34,870` finite genes (dropped `63` genes containing `>= 1e8` sentinels); filtered `mean RPKM >= 1.0` and deduplicated -> **`15,280` unique HGNC genes** transformed via `log2(RPKM + 1)`.
  - Welch's t-test + BH-FDR: **ICM vs NF = 3,580 DEGs** (`padj < 0.05 & |log2FC| > 0.5`; `6,154` at `padj < 0.05`); **DCM vs NF = 2,073 DEGs** (`padj < 0.05 & |log2FC| > 0.5`; `5,837` at `padj < 0.05`).
- **GSE29540 (Human Post-Cardiac Arrest Blood, GPL13218, 140 arrays -> 35 unique patients):**
  - Programmatic scale check: `p99 = 3.09 <= 50` (already Lowess log2 ratio; no extra log transform).
  - Filtered probes with `<= 20%` missing (`13,936 / 26,520`), mapped to clean HGNC (`12,550` probes; dropped `1,386` accession/unmapped probes), collapsed duplicates by max variance -> **`11,154` unique HGNC genes**.
  - Collapsed 4 dye-swap slides per patient -> **`35` independent patients** (`21` Good CPC 1–2 vs `14` Poor CPC 3–5; missingness dropped from `3.64%` to `0.11%`).
  - Welch's t-test + BH-FDR on `n=35` independent patients: **`162` DEGs at BH-FDR `padj < 0.05`** (`2,154` nominal `p < 0.05`; top genes: `DFFB`, `ATP5G1`, `SAMM50`, `HSD17B10`, `EIF3K`).
- **GSE92696 (External Validation, GPL10558, n=22 patients):**
  - Programmatic scale check: `p99 = 12.14 <= 50` (already log2-scale); mapped to **`31,297` unique HGNC genes** x `22` patients (`10` Good CPC 1 vs `12` Poor CPC 4–5).
- **Verified 300-DPI Figures:** `01_pca_bulk_cohorts.png`, `02_volcano_gse116250.png`, `03_volcano_gse29540.png`, `04_heatmap_top30_bulk.png`.

---

## Stage 2: Single-Nucleus RNA-seq, K-Means/Leiden & Pseudobulk PyDESeq2 (`src/02_snrna_stress.py`) — VERIFIED (Exit 0)
- **GSE263648 QC (8 mouse LV samples: 4 CON vs 4 CS):**
  - Raw nuclei: `99,154` -> After QC (`min_genes >= 200`, `total_counts <= 17,205` [99th pct], `pct_counts_mt < 10%`): **`97,553` nuclei (98.4% retained)** x `24,888` genes (`min_cells >= 10`); top `2,500` HVGs; PCA (30 comps = `22.8%` variance).
- **Primary K-Means Clustering (Top 20 PCs, `k=4..10`) vs. Leiden Benchmark:**
  - Silhouette peaked cleanly at **`k = 9` (`Silhouette = 0.4800`)** (`k=4`: 0.3685, `k=5`: 0.4013, `k=6`: 0.4414, `k=7`: 0.4510, `k=8`: 0.4626, `k=9`: **0.4800**, `k=10`: 0.4466).
  - Leiden comparison benchmark (`resolution=0.3`, 16 clusters) vs K-Means (`k=9`): **Adjusted Rand Index (ARI) = `0.7489`**.
  - Annotated 5 canonical cardiac lineages: **Endothelial** (`33,339`), **Cardiomyocytes** (`26,020`), **Fibroblasts** (`21,383`), **Macrophages/Immune** (`11,584`), **Smooth Muscle/Pericytes** (`5,227`).
- **Pseudobulk Raw Integer (`int64`) `PyDESeq2` (`Stress` vs `Control`, 4v4 in all 6 groups):**
  - `Overall_Heart`: **529** strict DEGs (252 Up, 277 Down)
  - `Cardiomyocytes`: **566** strict DEGs (210 Up, 356 Down) — most remodeled lineage!
  - `Fibroblasts`: **355** strict DEGs (255 Up, 100 Down)
  - `Endothelial`: **228** strict DEGs (117 Up, 111 Down)
  - `Macrophages/Immune`: **172** strict DEGs (53 Up, 119 Down)
  - `Smooth Muscle/Pericytes`: **20** strict DEGs (7 Up, 13 Down)
  - Total unique strict mouse DEGs (`padj < 0.05 & |log2FC| > 0.5`): **`1,210`** (no exploratory fallback required).
- **1-to-1 Mouse-to-Human Orthology (`mygene` homologene):**
  - Mapped **`958 / 1,210` (79.2%)** -> `data/processed/stress_signature_human.csv` (**958** strict human stress genes: `512` Up, `446` Down).
- **Verified 300-DPI Figures:** `05a_kmeans_elbow_silhouette.png`, `05b_umap_kmeans_stress_heart.png`, `06_dotplot_cardiac_markers.png`, `07_celltype_stress_deg_counts.png`.

---

## Stage 3: Formal Hypothesis Testing & Pathway Enrichment (`src/03_hypothesis_gsea.py`) — VERIFIED (Exit 0)
- **Statistical Verdict on $H_0$ (Nuanced Partial Rejection — Tissue-Specific):**
  - **Myocardial Bridge (`GSE116250` Human LV) — REJECT $H_0$ on Gene-Set Overlap:**
    - `ICM vs NF`: Overlap = `198 / 694` stress genes in universe (`15,237`), **Odds Ratio = `1.317`, $p = 9.77 \times 10^{-4}$** -> **Reject $H_0$**.
    - `DCM vs NF`: Overlap = `151 / 694` stress genes in universe (`15,237`), **Odds Ratio = `1.832`, $p = 1.03 \times 10^{-9}$** -> **Reject $H_0$**.
    - *Caveat (Directional Concordance & Composite Score):* Naive directional log2FC Spearman ($\rho = 0.029, p = 0.440$ for ICM) and directional Up–Down composite stress score (`ICM vs NF MWU p = 0.275`, `Severity Spearman rho = 0.118, p = 0.355`) did **not** reach significance (reflecting mixed cell-type directions & subacute murine adaptation vs. end-stage human failing LV).
  - **Peripheral Blood (`GSE29540`, `n=35` independent patients):**
    - Fisher overlap vs blood DEGs (`162` at FDR < 0.05): Overlap = `4 / 450`, `OR = 0.599`, $p = 0.897$ -> **Fail to Reject $H_0$** (blood vs myocardium tissue discordance).
    - Composite Chronic Stress Score vs ordinal CPC (1–5): **Spearman $\rho = -0.336, p = 0.0485$** -> **Marginally Rejects $H_0$** (inverted sign; Poor vs Good MWU $r_{rb} = -0.395, p = 0.0529$).
- **Pathway Enrichment (`GSEApy Enrichr`):**
  - Chronic Stress Signature: `5` KEGG pathways at FDR < 0.05 (top: `Protein processing in endoplasmic reticulum`, `Axon guidance`) and `167` GO-BP terms at FDR < 0.05 (`Regulation Of Cell Migration`, `Regulation Of Angiogenesis`).
  - Stress $\cap$ Human ICM Overlap (`198` genes): Top KEGG terms = `Fluid shear stress and atherosclerosis`, `TGF-beta signaling pathway`, `Glycosphingolipid biosynthesis`; Top GO-BP = `Regulation Of Neutrophil Chemotaxis`, `Angiogenesis Involved In Wound Healing`.
- **Verified Outputs:** `results/metrics/hypothesis_test_summary.csv`, `results/metrics/pathway_enrichment_results.csv`, `08_stress_score_boxplots.png`, `09_pathway_enrichment.png`.

---

## Stage 4: Leak-Free Supervised ML, Regularized ANN, Permutation Control & SHAP (`src/04_ml_predict_shap.py`) — VERIFIED (Exit 0)
- **Feature Matrix:** `140` slides (`35` unique patients, 4 dye-swap replicates/patient; 21 Good CPC 1–2 vs 14 Poor CPC 3–5) x **`450`** externally derived mouse-stress human orthologs present in `GSE29540`.
- **Patient-Leakage Audit:** Naive ungrouped `StratifiedKFold` falsely inflated LogReg ROC-AUC to **`0.9649`**. Enforcing **`StratifiedGroupKFold(n_splits=5)` grouped by `patient_id`** with in-fold `SimpleImputer(median) + StandardScaler` yielded honest, leak-free performance:
  - **Artificial Neural Network (ANN)** (`32 -> 16`, `Dropout(0.4)`, `weight_decay=1e-2`, `batch_size=16`, `max_epochs=50`, `patience=10` on internal 15% patient-grouped split): **Train AUC = `0.985 ± 0.011` | Val AUC = `0.790 ± 0.066` | Gap = `+0.195`** | Val BAcc = `0.681` | Patient OOF AUC = `0.714`. Stopped epochs/fold: `[17, 18, 34, 31, 20]`; total iterations/fold: `[102, 108, 204, 186, 120]`.
  - **Random Forest (`max_depth=3, min_samples_leaf=5`):** Train AUC = `1.000 ± 0.000` | **Val AUC = `0.790 ± 0.117` | Gap = `+0.210`** | Val BAcc = `0.646` | Patient OOF AUC = `0.762`.
  - **Logistic Regression (`L2, C=0.1`):** Train AUC = `1.000 ± 0.000` | **Val AUC = `0.699 ± 0.163` | Gap = `+0.301`** | Val BAcc = `0.627` | Patient OOF AUC = `0.680`.
  - **Linear SVM (`C=0.1`):** Train AUC = `1.000 ± 0.000` | **Val AUC = `0.636 ± 0.200` | Gap = `+0.364`** | Val BAcc = `0.607` | Patient OOF AUC = `0.650`.
- **100 Permutation Trials (Random Gene-Set Negative Control, `p=450`, ANN):** Random mean Val ROC-AUC = **`0.8079 ± 0.0377`** vs Observed Stress Panel = **`0.7904`** (**Empirical $p = 0.7228$**) — **HONEST NEGATIVE SPECIFICITY FINDING:** Systemic post-arrest blood shock perturbs ~20% of the transcriptome, so random 450-gene blood sets match the cardiac stress panel's predictive accuracy (transparently documented; no metric chasing).
- **External Validation (`GSE92696`, untouched `n=22` patients, `GPL10558`, `450` shared stress genes):** Frozen `GSE29540` ANN achieved **External ROC-AUC = `0.6167`, PR-AUC = `0.6644`, Balanced Acc = `0.6500`, F1 = `0.6000`**.
- **Top 10 Exact DeepSHAP Genes (`shap.DeepExplainer` on properly scaled ANN inputs, `n=35` patients):** #1 **`SDF2L1`** (`0.01913`), #2 **`SNRPD2`** (`0.01478`), #3 **`RPL39`** (`0.01456`), #4 **`TRIB2`** (`0.01383`), #5 **`CCR2`** (`0.01322`), #6 **`MIF`** (`0.01289`), #7 **`TGFBI`** (`0.01281`), #8 **`EFHD1`** (`0.01232`), #9 **`SNRPF`** (`0.01219`), #10 **`FGL2`** (`0.01188`). (Upgraded from under-sampled KernelSHAP after visual inspection of `13_shap_beeswarm.png`.)
- **Verified Outputs:** `ml_benchmark.csv`, `top_shap_genes.csv`, `10_roc_pr_comparison.png`, `11_confusion_matrices.png`, `11b_learning_curves_overfitting_check.png`, `12_permutation_control.png`, `13_shap_beeswarm.png`.

---

## Stage 5: AlphaFold Structural Biology & Responsible AI Audit (`src/05_alphafold_audit.py`) — VERIFIED (Exit 0)
- **#1 SHAP Target (`SDF2L1` / `Q9HCN8` — Stromal cell-derived factor 2-like protein 1, ER lumen):**
  - Downloaded AlphaFold DB v6 structure `results/metrics/AF-Q9HCN8-SDF2L1.pdb` (`221` residues, **Mean pLDDT = `88.39`**: `76.5%` Very High `>90`, `4.1%` Confident `70–90`, `14.5%` Low `50–70`, `5.0%` Very Low `<50`).
  - **Experimental PDBs = `0`** — AlphaFold resolves a previously unsolved ER-stress/UPR chaperone structure directly linked to Stage 3's #1 KEGG pathway (`Protein processing in endoplasmic reticulum`)!
- **Top 3 Runners-Up Verified via UniProt + AlphaFold DB v6:**
  - #2 `SNRPD2` (`P62316`, `118` aa, pLDDT `90.62`, `81` PDBs, `CHEMBL5725105`, `DB11638`)
  - #3 `RPL39` (`P62891`, `51` aa, pLDDT `94.00`, `164` PDBs)
  - #4 `TRIB2` (`Q92519`, `343` aa, pLDDT `80.44`, `1` PDB, `CHEMBL4523417`)
- **Verified Outputs:** `results/metrics/AF-Q9HCN8-SDF2L1.pdb`, `results/metrics/alphafold_targets.csv`, `results/figures/14_alphafold_top_target.png`, `results/responsible_ai_audit.md`.

---

## Stage 6: VS Code Notebooks, Decoding Guide & Presentation Pack — VERIFIED (Exit 0)
- **Executed Jupyter Notebooks (`stress-cardiac-venv` kernel, all verified via `nbconvert --execute --inplace`):**
  - `notebooks/01_Bulk_EDA.ipynb`
  - `notebooks/02_snRNA_Stress_PyDESeq2.ipynb`
  - `notebooks/03_Hypothesis_Testing_GSEA.ipynb`
  - `notebooks/04_ML_ANN_Permutation_SHAP.ipynb`
  - `notebooks/05_AlphaFold_and_Audit.ipynb`
- **Documentation & Presentation Deliverables:**
  - `docs/DECODING_AND_RECTIFICATION_GUIDE.md` (Plain-English Decoder, Verified Results Dashboard, Rectification Checklist, VS Code Replication Walkthrough, 10-question Viva Defense Bank)
  - `docs/PRESENTATION_OUTLINE_DEC23.md` (14-slide storyboard mapped to all 16 verified 300-DPI figures and syllabus modules)

---
