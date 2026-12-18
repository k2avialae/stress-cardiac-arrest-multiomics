# Results Report: How Can Stress Cause Cardiac Arrest?

**Pipeline Executed:** `Stress_Cardiac_Arrest_Complete_Pipeline.ipynb` (Python 3.14.7, deterministic `SEED = 42`, zero synthetic data)  
**Datasets Verified:** `GSE263648` (*Mus musculus* LV snRNA-seq, $n=8$), `GSE116250` (*Homo sapiens* LV Bulk RNA-seq, $n=64$), `GSE29540` (*Homo sapiens* Post-Cardiac Arrest Blood Microarray, 140 dye-swap slides = 35 unique patients), `GSE92696` (*Homo sapiens* Post-Cardiac Arrest Blood External Test, $n=22$).

---

## 1. Dataset Hygiene & Preprocessing Audit

| Dataset | Tissue & Species | Raw Dimensions | Hygiene Guards Applied | Final Clean Dimensions |
| :--- | :--- | :--- | :--- | :--- |
| **GSE263648** | Mouse Left Ventricle (snRNA-seq) | 99,154 nuclei $\times$ 32,285 genes (8 `.h5` files) | `var_names_make_unique()`, raw `int64` counts preserved in `layers["counts"]`, `min_genes >= 200`, `pct_counts_mt < 10%`, `total_counts <= 17,205` (99th pct) | **97,553 nuclei** (98.4% retained; 4 Control vs. 4 28-Day Chronic Stress) |
| **GSE116250** | Human Left Ventricle (Bulk RPKM) | 57,974 rows $\times$ 64 samples | Replaced **656** sentinel values ($\ge 10^8$, max `999999999`) with `NaN`; collapsed 125 duplicate Ensembl IDs; filtered `mean RPKM >= 1` (18,268 genes); mapped 90.4% to HGNC via `mygene`; applied $\log_2(\text{RPKM}+1)$ | **64 samples $\times$ 16,442 HGNC genes** (14 NF, 37 DCM, 13 ICM) |
| **GSE29540** | Human Post-CA Blood (2-Color Microarray, `GPL13218`) | 140 slides $\times$ ~16k probes | Confirmed already $\log_2$-ratio (`p99 = 3.179`); verified dye-swap channel alignment ($r = +0.9594$); collapsed 4 technical replicates per patient to **1 consensus profile per unique patient**; filtered $\ge 70\%$ presence | **35 unique patients $\times$ 16,810 HGNC genes** (21 Good CPC 1–2, 14 Poor CPC 3–5) |
| **GSE92696** | Human Post-CA Blood External Test (`GPL10558`) | 22 samples $\times$ 47k probes | Confirmed already $\log_2$ scale (`p99 = 12.144`); mapped `Symbol` column; per-cohort z-scaling for cross-platform external testing | **22 patients $\times$ 31,332 HGNC genes** (10 Good CPC 1, 12 Poor CPC 4–5) |

---

## 2. Single-Nucleus Cardiac Remodeling & Pseudobulk `PyDESeq2` (`GSE263648`)

K-Means clustering on the top 20 PCs (`k = 8`, Silhouette Score = `0.4945`) resolved all canonical cardiac lineages. Summing raw `int64` counts per `(mouse, compartment)` yielded **529 strict overall-heart mouse DEGs** (`padj < 0.05`, `|log2FC| > 0.5`), of which **381 mapped 1-to-1 to human HGNC symbols (72.0% yield: 201 Up, 180 Down)** — saved as `data/processed/stress_signature_human.csv`.

| Cardiac Compartment | Genes Tested | Strict DEGs (`padj < 0.05`, `\|log2FC\| > 0.5`) | Upregulated in Stress | Downregulated in Stress |
| :--- | ---: | ---: | ---: | ---: |
| **Cardiomyocytes** | 15,124 | **551** | 209 | 342 |
| **Overall Heart** | 18,157 | **529** | 252 | 277 |
| **Endothelial** (Capillary + Endocardial) | 13,664 | **221** | 112 | 109 |
| **Macrophages / Immune** | 13,431 | **169** | 54 | 115 |
| **Fibroblasts** | 14,000 | **146** | 67 | 79 |
| **Smooth Muscle / Pericytes** | 3,633 | **13** | 4 | 9 |
| **Epicardial** | 13,147 | **9** | 6 | 3 |

---

## 3. Formal Hypothesis Testing ($H_0$ vs. $H_1$) Summary (`results/metrics/hypothesis_test_summary.csv`)

| Statistical Test | Cohort | Metric / Overlap | Effect Size | $p$-value | Verdict ($\alpha = 0.05$) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Fisher's Exact Test:** Stress vs. Human DCM DEGs | GSE116250 (Heart) | 62 / 260 (BG = 11,032) | **OR = 2.266** | **$2.02 \times 10^{-7}$** | **REJECT $H_0$ (Significant)** |
| **Fisher's Exact Test:** Stress vs. Failing Heart Union (`ICM\|DCM`) | GSE116250 (Heart) | 80 / 260 (BG = 11,032) | **OR = 1.340** | **0.0202** | **REJECT $H_0$ (Significant)** |
| **Fisher's Exact Test:** Stress vs. Human ICM DEGs alone | GSE116250 (Heart) | 66 / 260 (BG = 11,032) | OR = 1.123 | 0.2303 | Fail to Reject $H_0$ |
| **Linear Regression:** Myocardial Injury PC1 ~ Stress Score | GSE116250 (Heart, $n=64$) | $\text{slope} = 59.61$, $\text{int} = 0.00$ | **$R^2 = 0.0719$ ($r = 0.268$)** | **0.0322** | **REJECT $H_0$ (Significant)** |
| **Mann–Whitney U:** Stress Score (Failing `ICM+DCM` vs. `NF`) | GSE116250 (Heart, $n=64$) | $U = 478.0$ | $\Delta\text{Median} = +0.108$ | **0.0384** | **REJECT $H_0$ (Significant)** |
| **Mann–Whitney U:** Stress Score (`ICM` vs. `NF`) | GSE116250 (Heart, $n=27$) | $U = 142.0$ | $\Delta\text{Median} = +0.155$ | **0.0143** | **REJECT $H_0$ (Significant)** |
| **Fisher's Exact Test:** Stress vs. Blood Nominal DEGs ($p < 0.05$) | GSE29540 (Blood) | 22 / 239 (BG = 8,475) | OR = 1.049 | 0.4508 | Fail to Reject $H_0$ |
| **Mann–Whitney U:** Blood Stress Score (Poor vs. Good CPC) | GSE29540 (Blood, $n=35$) | $U = 128.0$ | $\Delta\text{Median} = -0.068$ | 0.5333 | Fail to Reject $H_0$ |

**Core Pathway Enrichment (`GSEApy`, 80 Stress $\cap$ Failing Human Heart Genes):**
Significant GO Biological Process terms passing BH-FDR $< 0.05$:
1. *Peptidyl-Cysteine Modification* (`GO:0018198`, overlap 3/9, **FDR = 0.0040**)
2. *Regulation Of Cell-Cell Adhesion* (`GO:0022407`, overlap 4/43, **FDR = 0.0102**)
3. *Autocrine Signaling* (`GO:0035425`, overlap 2/5, **FDR = 0.0391**)
4. *Regulation Of Type I Interferon-Mediated Signaling Pathway* (overlap 3/33, **FDR = 0.0391**)
5. *Defense Response To Symbiont* (`GO:0140546`, overlap 5/148, **FDR = 0.0391**)

*(Note: Top KEGG hits — IL-17 signaling pathway, Nicotinate/nicotinamide metabolism, and BCAA degradation — reached nominal $p < 0.016$ but did not pass KEGG BH-FDR $< 0.05$ at $n=80$ genes, with `padj = 0.330`.)*

---

## 4. Machine Learning & Artificial Neural Network (ANN) Benchmarks

### Task A — Human Heart Tissue (`GSE116250`, $n = 64$, 260 External Stress Orthologs, 5-Fold Stratified CV)
*(Source: `results/metrics/ml_benchmark_heart_gse116250.csv`)*

| Model | Train ROC-AUC | Val ROC-AUC (Mean ± SD) | Gap ($\Delta$) | Val Bal. Acc | OOF Sens / Spec | OOF F1 | OOF CM (`TN/FP/FN/TP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (L2, C=0.1)** | 1.000 ± 0.000 | **1.000 ± 0.000** | +0.000 | **1.000 ± 0.000** | **100.0% / 100.0%** | **1.000** | `14/0/0/50` |
| **Artificial Neural Network (ANN)** | 1.000 ± 0.000 | **1.000 ± 0.000** | +0.000 | **0.980 ± 0.024** | 96.0% / 100.0% | 0.980 | `14/0/2/48` |
| **Random Forest (`max_depth=3`)** | 1.000 ± 0.000 | **1.000 ± 0.000** | +0.000 | 0.933 ± 0.133 | 100.0% / 85.7% | 0.980 | `12/2/0/50` |
| **K-Nearest Neighbors (K-NN, $k=7$)** | 1.000 ± 0.000 | **1.000 ± 0.000** | +0.000 | 0.800 ± 0.194 | 100.0% / 64.3% | 0.952 | `9/5/0/50` |
| **Decision Tree (`max_depth=3`)** | 0.995 ± 0.003 | 0.893 ± 0.127 | +0.102 | 0.867 ± 0.105 | 90.0% / 85.7% | 0.928 | `12/2/5/45` |

### Task B — Human Post-Cardiac Arrest Blood (`GSE29540`, $n = 35$ Unique Patients, 239 External Stress Orthologs, 5-Fold `StratifiedGroupKFold`) + Independent External Validation (`GSE92696`, $n = 22$)
*(Sources: `results/metrics/ml_benchmark_blood_gse29540.csv`, `results/metrics/ml_external_validation_gse92696.csv`)*

| Model | Task B Train → Val AUC | Gap ($\Delta$) | Task B OOF Sens / Spec (F1) | Ext. `GSE92696` AUC | Ext. Bal. Acc | Ext. Sens / Spec (F1) | Ext. CM (`TN/FP/FN/TP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (L2, C=0.1)** | 1.000 → **0.850 ± 0.111** | +0.150 | **71.4% / 76.2% (0.690)** | **0.733** | 0.658 | 41.7% / 90.0% (0.556) | `9/1/7/5` |
| **Artificial Neural Network (ANN)** | 0.935 → **0.833 ± 0.149** | **+0.102** | 78.6% / 38.1% (0.579) | **0.700** | **0.725** | **75.0% / 70.0% (0.750)** | `7/3/3/9` |
| **K-Nearest Neighbors (K-NN, $k=5$)** | 1.000 → 0.792 ± 0.171 | +0.208 | 28.6% / 90.5% (0.400) | 0.525 | 0.450 | 0.0% / 90.0% (0.000) | `9/1/12/0` |
| **Random Forest (`max_depth=3`)** | 1.000 → 0.710 ± 0.183 | +0.290 | 64.3% / 76.2% (0.643) | **0.733** | 0.650 | 50.0% / 80.0% (0.600) | `8/2/6/6` |
| **Decision Tree (`max_depth=3`)** | 0.968 → 0.645 ± 0.140 | +0.323 | 50.0% / 61.9% (0.483) | 0.542 | 0.550 | 50.0% / 60.0% (0.545) | `6/4/6/6` |

### 100-Trial Random Gene-Set Permutation Control (`results/metrics/permutation_control_summary.csv`)

| Task | Classifier | Panel Size | Stress Signature CV AUC | Random-Panel Mean ± SD (100 Trials) | Empirical $p$-value | Honest Interpretation |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Task A: Heart Tissue (`GSE116250`)** | Logistic Regression | 260 | 1.0000 | 0.9991 ± 0.0069 | 0.9802 | **Ceiling effect:** End-stage failing hearts remodel >25% of the transcriptome, so nearly any 260-gene subset reaches ~1.0 AUC. Specificity is therefore established by Fisher's Exact Test ($p=2.02 \times 10^{-7}$ in DCM) and Linear Regression ($p=0.0322$), NOT classification AUC alone. |
| **Task B: CA Blood (`GSE29540`)** | Logistic Regression | 239 | **0.8500** | 0.7772 ± 0.0530 | **0.0693** | **Borderline trend above chance:** The stress signature outperforms the random-panel baseline by +0.073 ROC-AUC ($p = 0.0693$, suggestive but just above $\alpha = 0.05$) and generalizes externally to `GSE92696` (0.733 AUC). |

---

## 5. Top 10 SHAP Stress-Hub Genes & #1 AlphaFold 3D Structural Target

*(Sources: `results/metrics/top_shap_genes.csv`, `results/metrics/alphafold_target_summary.csv`)*

| Rank | Human Gene | Mean \|SHAP\| | Mouse Stress $\log_2\text{FC}$ | Human ICM $\log_2\text{FC}$ | Human DCM $\log_2\text{FC}$ | Biological Role in Stress–Cardiac Remodeling |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **`NDN`** *(Necdin)* | **0.0963** | +0.76 | +0.63 | +0.50 | MAGE-family p53/E2F1 stress-survival & autonomic-neural regulator (**concordantly UP** across species) |
| **2** | **`PI16`** | **0.0871** | +0.80 | **+3.10** | **+2.90** | Cardiac hypertrophy/fibroblast stress biomarker (**strongly UP** across species) |
| **3** | **`AK9`** | **0.0864** | -0.84 | -1.03 | -0.89 | Adenylate kinase 9 — cellular ATP/ADP nucleotide energy homeostasis (**concordantly DOWN**) |
| **4** | **`ART3`** | **0.0846** | -0.62 | -1.33 | -0.90 | NAD$^+$-dependent ADP-ribosyltransferase (**concordantly DOWN**) |
| **5** | **`DNAJB11`** | **0.0806** | +0.61 | -0.56 | -0.50 | ERdj3/HSP40 ER-stress co-chaperone (adaptive UP in 28-day stress, exhausted DOWN in end-stage failure) |
| 6 | `G0S2` | 0.0803 | +0.51 | -1.43 | -1.69 | Mitochondrial ATP-synthase / lipid-droplet metabolic switch |
| 7 | `APLP1` | 0.0794 | +0.88 | +1.15 | +0.92 | Cell-cell adhesion & neural-cardiac signaling glycoprotein (**concordantly UP**) |
| 8 | `OGDHL` | 0.0699 | -0.79 | +0.99 | +1.30 | Mitochondrial TCA-cycle oxoglutarate dehydrogenase-like enzyme |
| 9 | `NCAM1` | 0.0686 | +0.67 | -0.42 | -0.47 | Cardiac intercalated-disc / cell-adhesion molecule |
| 10 | `DPT` | 0.0677 | +0.55 | +1.20 | +1.23 | Dermatopontin — extracellular matrix collagen fibrillogenesis (**concordantly UP**) |

**#1 AlphaFold 3D Target Summary (`NDN` / Necdin):**
* **UniProt ID:** `Q99608` | **PDB File:** [`AF-Q99608-F1-model_v6.pdb`](metrics/AF-Q99608-F1-model_v6.pdb)
* **Length:** 321 amino acids | **Mean pLDDT:** **66.86**
* **Confidence Breakdown:** 2.8% Very High ($\ge 90$), 49.5% Confident ($70–90$, **52.3% total $\ge 70$** forming the structured C-terminal MAGE homology domain), 18.4% Low ($50–70$), and 29.3% Intrinsically Disordered ($< 50$, N-terminal regulatory tail).

---

## 6. Visual Gallery — All 15 Publication-Quality Figures Explained in Plain English

### Figure 00 — End-to-End Computational Pipeline & Data Preparation Overview
![Pipeline Workflow Overview](figures/00_pipeline_workflow_overview.png)  
**What this picture shows:** A bird's-eye architectural roadmap of all six stages connecting our four public NCBI GEO cohorts—starting from raw data acquisition and strict data-hygiene auditing, through single-nucleus unsupervised clustering and pseudobulk feature engineering, to formal $H_0$ hypothesis testing, leakage-free 5-model AI/ML + ANN cross-validation/external testing, and finally SHAP + AlphaFold 3D structural interpretation.

### Figure 01 — Bulk Transcriptomics PCA with Eigenvalues (`GSE116250` & `GSE29540`)
![PCA with Eigenvalues for Bulk Cohorts](figures/01_pca_eigenvalues_bulk.png)  
**What this picture shows:** The left scree plots display the exact PCA eigenvalues (how much biological variance each principal axis captures) for human heart tissue (`GSE116250`, PC1 = 17.1%) and post-cardiac arrest blood (`GSE29540`, PC1 = 34.6%). On the right, human Non-Failing Donor hearts (teal) separate cleanly from failing DCM and ICM hearts along PC1, whereas post-cardiac arrest blood patients overlap much more heavily because peripheral blood reflects noisy systemic post-resuscitation inflammation rather than isolated heart muscle.

### Figure 02 — Differential Expression Volcano Plots in Human Heart Tissue (`GSE116250`)
![Volcano Plots GSE116250](figures/02_volcano_gse116250.png)  
**What this picture shows:** Each dot represents one human gene plotted by its fold-change magnitude (horizontal axis) against statistical certainty (vertical axis, $-\log_{10}\text{BH-FDR}$). Failing human hearts undergo massive transcriptional reprogramming compared to healthy donors, with **3,917 significant DEGs** in Ischemic Cardiomyopathy (ICM) and **2,322 DEGs** in Dilated Cardiomyopathy (DCM), including classical stress and fibrosis markers (`NPPA`, `NPPB`, `POSTN`, `COL1A1`, `PI16`).

### Figure 03 — Differential Expression Volcano Plot in Post-Cardiac Arrest Blood (`GSE29540`)
![Volcano Plot GSE29540](figures/03_volcano_gse29540.png)  
**What this picture shows:** Comparing poor neurological outcome (`CPC 3–5`) against good outcome (`CPC 1–2`) across the 35 unique post-cardiac arrest patients reveals a far more subtle blood signal (**51 genes** pass strict BH-FDR $< 0.05$ with `|log2FC| > 0.25`; 1,157 pass nominal $p < 0.05$). This stark contrast against Figure 02 illustrates why biomarkers measured directly in injured myocardium are dramatically sharper than peripheral blood readouts.

### Figure 04 — Top 30 Bulk DEGs Heatmap Across Human Heart Clinical Groups (`GSE116250`)
![Heatmap Top 30 Bulk DEGs](figures/04_heatmap_top30_bulk.png)  
**What this picture shows:** Each row is one of the 30 most statistically altered genes in human heart failure, and each column is an individual patient ordered by diagnosis (`NF`, `DCM`, `ICM`), colored by standardized expression (red = high, blue = low). A clean vertical boundary separates Non-Failing donors on the left from both Dilated and Ischemic failing hearts on the right, showing a shared core molecular injury signature across heart failure etiologies.

### Figure 05 — K-Means Clustering Selection (Elbow & Silhouette, `GSE263648`)
![K-Means Elbow and Silhouette](figures/05_kmeans_elbow_silhouette.png)  
**What this picture shows:** To group 97,553 individual mouse heart nuclei into distinct cell types without guesswork, we tested K-Means clustering from $k = 4$ to $k = 10$ on the top 20 PCs. Within-cluster inertia bends smoothly while the Silhouette Score peaks cleanly around $k = 8$ (`0.4945`) before dropping at $k = 10$, giving an objective mathematical justification for selecting 8 cardiac cell clusters.

### Figure 06 — 2D UMAP of 97,553 Mouse Cardiac Nuclei by Lineage & Stress Condition (`GSE263648`)
![UMAP Cardiac Cells](figures/06_umap_kmeans_cardiac_cells.png)  
**What this picture shows:** Panel A maps all 97,553 mouse left-ventricle nuclei onto a 2D nonlinear UMAP landscape, separating cleanly into 6 canonical cardiac lineages: **Cardiomyocytes** (25,957), **Endothelial cells** (33,398), **Fibroblasts** (20,614), **Macrophages/Immune** (11,570), **Smooth Muscle/Pericytes** (5,233), and **Epicardial cells** (781). Panel B overlays Control (blue) and 28-day Chronic Stress (red) nuclei, confirming that chronic stress shifts transcriptional states *inside* resident heart cell types rather than creating artifactual batch islands.

### Figure 07 — Canonical Cardiac Lineage Marker Dotplot (`GSE263648`)
![Cardiac Marker Dotplot](figures/07_cardiac_marker_dotplot.png)  
**What this picture shows:** Dot size indicates the percentage of nuclei expressing each canonical marker gene, and dot color indicates relative expression intensity. Every annotated lineage lights up its textbook markers unambiguously — `Tnnt2`/`Myh6`/`Ryr2` in Cardiomyocytes, `Col1a1`/`Dcn` in Fibroblasts, `Pecam1`/`Cdh5`/`Vwf` in Endothelial cells, `Ptprc`/`Adgre1` in Macrophages/Immune cells, `Pdgfrb`/`Myh11` in Smooth Muscle/Pericytes, and `Msln` in Epicardial cells.

### Figure 08 — Cell-Type & Overall Heart Pseudobulk `PyDESeq2` Stress DEGs (`GSE263648`)
![Pseudobulk Stress DEGs](figures/08_celltype_stress_degs.png)  
**What this picture shows:** After aggregating raw integer counts per mouse ($n = 4$ Control vs. $n = 4$ Chronic Stress) to eliminate single-cell pseudoreplication, **Cardiomyocytes** emerge as the #1 most stress-reprogrammed cell type (**551 DEGs**), followed by **Endothelial cells** (221), **Macrophages/Immune** (169), and **Fibroblasts** (146). Panel B shows the overall-heart pseudobulk volcano plot highlighting strongly altered stress genes (`Aox1`, `Pdia6`, `Igfbp5`, `Sema3c`, `Hivep3`) that define our 381-gene human ortholog stress panel.

### Figure 09 — Linear Regression & Per-Patient Chronic Stress Scores (`GSE116250` & `GSE29540`)
![Linear Regression and Stress Scores](figures/09_linear_regression_and_stress_scores.png)  
**What this picture shows:** Panel A fits a syllabus Linear Regression predicting each human heart's myocardial injury axis (PC1) from its Chronic Stress Score, revealing a statistically significant positive relationship ($y = 59.6x$, $R^2 = 0.072$, $p = 0.0322$). Panel B confirms significantly elevated Chronic Stress Scores in failing human hearts (`MWU p = 0.0384`, `ICM vs NF p = 0.0143`), while Panel C honestly shows no univariate stress-score separation in post-cardiac arrest blood (`MWU p = 0.533`).

### Figure 10 — Biological Pathway Enrichment (`GSEApy` KEGG & GO Biological Process)
![Pathway Enrichment](figures/10_pathway_enrichment.png)  
**What this picture shows:** Testing the **80 chronic-stress genes directly overlapping failing human heart DEGs** reveals five GO Biological Process pathways passing strict BH-FDR $< 0.05$ (red dashed line in Panel B): *Peptidyl-Cysteine Modification*, *Regulation of Cell-Cell Adhesion*, *Autocrine Signaling*, *Type I Interferon Signaling*, and *Innate Defense Response*. Biologically, these connect chronic neurohormonal stress to oxidative protein modification, weakened cardiomyocyte cell–cell junctions (arrhythmia substrate), and chronic sterile inflammation.

### Figure 11 — ROC Curve Comparison Across All 5 Models (Task A & Task B)
![ROC Comparison Models](figures/11_roc_comparison_models.png)  
**What this picture shows:** Panel A compares 5-fold cross-validated ROC curves on human heart tissue (`GSE116250`), where Logistic Regression, Random Forest, K-NN, and the PyTorch Artificial Neural Network (ANN) all reach `1.000` ROC-AUC (with Decision Tree at `0.893`). Panel B shows the harder, more realistic clinical challenge of predicting post-cardiac arrest neurological outcome from blood (`GSE29540`), where regularized **Logistic Regression (`0.850 ± 0.111`)** and the **PyTorch ANN (`0.833 ± 0.149`)** lead all models cleanly above the 0.50 chance diagonal.

### Figure 12 — Overfitting Audit (Train vs. Validation ROC-AUC) & PyTorch ANN Loss Curves
![Overfitting Audit and ANN Loss](figures/12_overfitting_audit_train_vs_val_and_ann_loss.png)  
**What this picture shows:** Panels A and B explicitly compare training versus held-out validation ROC-AUC across every model to expose memorization in small-$n$ genomics. On blood (`GSE29540`, $n=35$), tree-based models show substantial overfitting gaps (`Δ = +0.29` to `+0.32`), whereas our heavily regularized **PyTorch ANN** (`Dropout=0.4`, `weight_decay=1e-2`, early stopping) achieves the **smallest overfitting gap (`Δ = +0.10`)**, and Panel C confirms smooth convergence of both training and internal-validation loss across all 5 folds.

### Figure 13 — SHAP Explainability of Top 15 Stress-Hub Genes (`GSE116250`)
![SHAP Top Stress Genes](figures/13_shap_top_stress_genes.png)  
**What this picture shows:** Computed strictly on standardized features matching the winning L2 Logistic Regression pipeline, Panel A ranks the top 15 mouse-derived stress genes driving human myocardial injury predictions (`NDN`, `PI16`, `AK9`, `ART3`, `DNAJB11` leading the list). Panel B displays per-patient SHAP contributions colored by scaled expression: high expression (red) of `NDN`, `PI16`, `APLP1`, and `DPT` pushes risk sharply upward toward failing myocardium, whereas loss (blue) of bioenergetic/NAD+ enzymes `AK9` and `ART3` pushes risk upward.

### Figure 14 — AlphaFold 3D C-Alpha Structure & pLDDT Confidence of #1 Target `NDN` (Necdin)
![AlphaFold Top Target NDN](figures/14_alphafold_top_target.png)  
**What this picture shows:** Panel A renders the AlphaFold DB 3D C-alpha protein backbone of our #1 SHAP stress-hub protein, **Necdin (`NDN`, UniProt `Q99608`, 321 aa)**, colored by per-residue pLDDT confidence. Panel B traces pLDDT across the sequence, revealing a striking two-part architecture: an intrinsically disordered N-terminal tail (residues ~1–90, orange, pLDDT $< 50$) coupled to a well-folded, confident C-terminal **MAGE homology domain** (residues ~95–310, cyan/dark blue, pLDDT $70–92$) that represents the primary structured region for future mechanistic or binding-pocket studies.
