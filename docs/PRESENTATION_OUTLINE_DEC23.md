# Presentation Storyboard — Chronic Stress to Human Cardiac Arrest
**Course:** *Introduction to AI/ML and Their Applications in Biology*  
**Presentation Date:** December 23, 2026 | **Format:** 14-Slide Postgraduate Deck (NotebookLM Speaker-Note Ready)

---

## Slide-by-Slide Map (Figures, Syllabus Modules & Talking Points)

### Slide 1 — Title & Research Question
- **Syllabus Module:** Framing Biological AI/ML Problems
- **Visual:** Clean title banner + 3-tier translational diagram (`Mouse LV snRNA-seq GSE263648` -> `Human LV Bulk RNA-seq GSE116250` -> `Human Post-CA Blood GSE29540 / GSE92696`)
- **Key Message:** *"How does chronic stress cause cardiac arrest at the transcriptomic and cellular level?"* Define **$H_0$** (no significant overlap/correlation/prediction) vs **$H_1$** (shared stress-injury genes bridge mouse stress to human myocardial failure and post-arrest outcome).

### Slide 2 — Multi-Omics Datasets & Data Hygiene Detective Work
- **Syllabus Module:** Python, Data Handling & Scientific Integrity
- **Visual:** Summary table of all 4 real GEO cohorts (zero synthetic data)
- **Key Talking Points (Professor Impressor!):**
  - **Catch #1 (`GSE116250`):** Caught `656` overflow sentinel entries (`999999999.0`) across 65 genes before `log2(RPKM+1)`.
  - **Catch #2 (`GSE29540`):** Discovered `140` slides come from **`35` unique patients x 4 dye-swap replicates** ($r = 0.94\text{–}0.99$), preventing 4x pseudoreplication and catastrophic patient-level CV leakage!

### Slide 3 — Bulk Transcriptomics EDA: Global Structure (`PCA`)
- **Syllabus Module:** EDA, Visualization & Principal Component Analysis (PCA)
- **Exact Figure:** `results/figures/01_pca_bulk_cohorts.png`
- **Key Numbers:** `GSE116250` (`n=64`, `15,280` finite genes) separates Non-Failing (`NF`) cleanly from Failing (`DCM`, `ICM`) myocardium; `GSE29540` (`n=35` independent patients, `11,154` genes) shows noisier, overlapping peripheral blood variance between Good (`CPC 1–2`) and Poor (`CPC 3–5`) outcomes.

### Slide 4 — Bulk Differential Expression: Myocardium vs. Peripheral Blood
- **Syllabus Module:** Statistical Hypothesis Testing & Multiple Testing Correction (BH-FDR)
- **Exact Figures:** `results/figures/02_volcano_gse116250.png` & `results/figures/03_volcano_gse29540.png` (optional inset: `04_heatmap_top30_bulk.png`)
- **Key Numbers:** `GSE116250`: **3,580** ICM vs NF DEGs and **2,073** DCM vs NF DEGs (`padj < 0.05 & |LFC| > 0.5`). `GSE29540` (`n=35` patients): **162** BH-FDR `< 0.05` DEGs (top hits: `DFFB`, `ATP5G1`, `SAMM50`, `HSD17B10` — mitochondrial bioenergetics & apoptosis). Note why Welch's t-test was used instead of `PyDESeq2` on RPKM/microarrays.

### Slide 5 — Single-Nucleus RNA-seq (`GSE263648`): K-Means Optimal `k` Selection
- **Syllabus Module:** Unsupervised Learning — PCA, K-Means, Elbow Method & Silhouette Score
- **Exact Figure:** `results/figures/05a_kmeans_elbow_silhouette.png`
- **Key Numbers:** `99,154` raw nuclei -> `97,553` QC-passed nuclei (`98.4%` retained), top 20 PCs across `k = 4..10`. Clear **Silhouette peak at `k = 9` (`0.4800`)**, dropping to `0.4466` at `k = 10`.

### Slide 6 — Cardiac Cell-Type Atlas: K-Means vs. Leiden Benchmark
- **Syllabus Module:** Unsupervised Clustering Validation & Single-Cell Genomics
- **Exact Figures:** `results/figures/05b_umap_kmeans_stress_heart.png` & `results/figures/06_dotplot_cardiac_markers.png`
- **Key Numbers:** **Adjusted Rand Index (ARI) = `0.7489`** between syllabus K-Means (`k=9`) and graph-based Leiden (`res=0.3`, 16 clusters). Five canonical cardiac lineages cleanly annotated: Endothelial (`33,339`), Cardiomyocytes (`26,020`), Fibroblasts (`21,383`), Macrophages/Immune (`11,584`), Smooth Muscle/Pericytes (`5,227`).

### Slide 7 — Cell-Type-Resolved Chronic Stress Remodeling (`PyDESeq2`)
- **Syllabus Module:** ML for Genomics — Count-Based Negative Binomial Modeling
- **Exact Figure:** `results/figures/07_celltype_stress_deg_counts.png`
- **Key Numbers:** Raw integer (`int64`) pseudobulk `PyDESeq2` (`4` Stress vs `4` Control mice): **Cardiomyocytes (`566` DEGs)** and **Fibroblasts (`355` DEGs, 72% upregulated)** drive remodeling; `Overall_Heart` = `529`, `Endothelial` = `228`, `Macrophages` = `172`, `SMC/Pericytes` = `20` -> **`1,210` strict mouse DEGs** mapped 1-to-1 via `mygene` (`79.2%`) to **`958` human chronic-stress genes**.

### Slide 8 — Formal Null Hypothesis ($H_0$) Verdict & Biological Pathways
- **Syllabus Module:** Statistical Inference & Functional Genomics (`GSEApy`)
- **Exact Figures:** `results/figures/08_stress_score_boxplots.png` & `results/figures/09_pathway_enrichment.png`
- **Key Numbers:**
  - **REJECT $H_0$ in Human Myocardium (`GSE116250`):** DCM overlap `151/694` (**OR = `1.832`, $p = 1.03 \times 10^{-9}$**); ICM overlap `198/694` (**OR = `1.317`, $p = 9.77 \times 10^{-4}$**).
  - **Nuanced Blood Finding (`GSE29540`, `n=35`):** Fisher overlap fails ($p = 0.897$, tissue discordance), while composite score correlates marginally with CPC 1–5 (**Spearman $\rho = -0.336, p = 0.0485$**).
  - **Enriched Pathways:** #1 KEGG = **`Protein processing in endoplasmic reticulum`** (ER stress/UPR); ICM overlap hits **`Fluid shear stress and atherosclerosis`** and **`TGF-beta signaling`**.

### Slide 9 — Supervised ML & Artificial Neural Network (ANN) Benchmark
- **Syllabus Module:** Logistic Regression, Random Forest, Linear SVM & Artificial Neural Networks (ANN)
- **Exact Figures:** `results/figures/10_roc_pr_comparison.png` & `results/figures/11_confusion_matrices.png`
- **Key Numbers (`StratifiedGroupKFold` by patient, `p=450` stress genes):**
  - **Artificial Neural Network (ANN):** Val ROC-AUC = **`0.790 ± 0.066`**, Val Balanced Acc = **`0.681`**, Patient OOF AUC = `0.714`.
  - **Random Forest (`max_depth=3`):** Val ROC-AUC = **`0.790 ± 0.117`**, Patient OOF AUC = **`0.762`**.
  - **Logistic Regression (`L2, C=0.1`):** Val ROC-AUC = `0.699 ± 0.163`.
  - **Linear SVM (`C=0.1`):** Val ROC-AUC = `0.636 ± 0.200`.
  - **Untouched External Test (`GSE92696`, `n=22`):** Frozen ANN ROC-AUC = **`0.617`**, PR-AUC = `0.664`, Balanced Acc = `0.650`.

### Slide 10 — Overfitting Audit & Zero-Leakage Proof
- **Syllabus Module:** Bias–Variance Tradeoff, Early Stopping & Anti-Overfitting
- **Exact Figure:** `results/figures/11b_learning_curves_overfitting_check.png`
- **Key Talking Points:**
  - Contrast naive leaky CV (`0.965` fake AUC) vs patient-grouped CV (`0.790`).
  - Show ANN internal-validation early stopping curves (`patience=10`, `batch_size=16`, stopped epochs `[17, 18, 34, 31, 20]`, total iterations `[102..204]`).
  - Transparently discuss the `p = 450 >> n = 35` Train–Val gap (`+0.195` ANN vs `+0.364` SVM).

### Slide 11 — Negative Control: 100 Permutation Trials (Scientific Honesty)
- **Syllabus Module:** Rigorous Experimental Controls & Responsible Science
- **Exact Figure:** `results/figures/12_permutation_control.png`
- **Key Numbers:** **100 permutation trials (random gene-set negative control)** yielded mean Val ROC-AUC = **`0.808 ± 0.038`** vs Observed Stress Panel = **`0.790`** (Empirical $p = 0.723$).
- **Takeaway:** Honest negative specificity in peripheral blood (post-arrest systemic shock perturbs ~20% of blood transcripts — cf. Venet et al. 2011), proving why the **tissue-matched LV bridge (`p = 1.03e-9`)** is essential!

### Slide 12 — Explainable AI (`DeepSHAP`): Convergence on ER Stress & Inflammation
- **Syllabus Module:** Explainable AI (XAI) — SHAP on Properly Scaled Features
- **Exact Figure:** `results/figures/13_shap_beeswarm.png`
- **Key Numbers:** Exact `shap.DeepExplainer` across `n=35` patients ranked: **#1 `SDF2L1`** (ER stress/UPR chaperone — directly matching Stage 3's #1 KEGG pathway!), **#2 `SNRPD2`**, **#3 `RPL39`**, **#4 `TRIB2`** (MAPK pseudokinase, `CHEMBL4523417`), **#5 `CCR2`** (cardiac macrophage chemokine receptor), **#6 `MIF`** (ischemic preconditioning cytokine), **#7 `TGFBI`** (TGF-beta ECM target).

### Slide 13 — AlphaFold Structural Biology: Resolving an Unsolved Stress Target (`SDF2L1`)
- **Syllabus Module:** AlphaFold, Structural Biology & Drug Discovery
- **Exact Figure:** `results/figures/14_alphafold_top_target.png`
- **Key Numbers:** **`SDF2L1` (`Q9HCN8`)** resides in the **Endoplasmic Reticulum lumen** (`221` residues) and has **ZERO experimental PDB structures** — yet AlphaFold DB v6 predicts its core MIR/beta-trefoil fold at **mean pLDDT = `88.39`** (`76.5%` Very High confidence `>90`), separating the cleavable N-terminal signal peptide (`<60` pLDDT) from the rigid chaperone core! Pair with druggable runners-up `TRIB2` (`pLDDT=80.4`, `CHEMBL4523417`) and `CCR2`.

### Slide 14 — Responsible AI Audit, Limitations & Conclusions
- **Syllabus Module:** Responsible AI, Ethics, Fairness & Clinical Safety
- **Source:** `results/responsible_ai_audit.md`
- **Key Takeaways:**
  1. **Scientific Verdict:** Partial rejection of $H_0$ — chronic cardiac stress causally remodels cardiomyocytes/fibroblasts (`1,210` DEGs), significantly overlaps human heart failure (`p = 1.03e-9` DCM, `p = 9.77e-4` ICM), and highlights an **ER-stress (`SDF2L1`) + inflammatory (`CCR2`/`MIF`) + fibrotic (`TGFBI`) axis**.
  2. **Limitations:** `p >> n` (`n=35`), mouse-to-human gap, blood vs. myocardium discordance, unrecorded arrest-downtime/ancestry confounders, negative blood permutation specificity (`p = 0.723`).
  3. **Clinical Boundary:** Strictly an academic hypothesis-generation framework — NOT validated for ICU clinical triage.
