---
name: stress-cardiac-pipeline
description: Reusable end-to-end multi-omics, single-nucleus RNA-seq, hypothesis testing, regularized ML/ANN, SHAP explainability, and AlphaFold structural biology pipeline linking chronic stress to human cardiac arrest.
---

# Stress-to-Cardiac-Arrest Multi-Omics & AI/ML Pipeline

## Purpose
Executes a reproducible, leak-free computational biology pipeline testing whether chronic stress-induced cardiac gene expression changes (`GSE263648`, mouse LV snRNA-seq) overlap with human ischemic/dilated myocardial injury (`GSE116250`, human LV bulk RNA-seq) and predict post-cardiac arrest neurological/clinical outcomes (`GSE29540`, human peripheral blood microarray; optional external validation `GSE92696`).

## Pipeline Stages
1. **Stage 0 (`src/00_download_data.py`):** Download and verify raw GEO datasets (`GSE116250`, `GSE29540`, `GSE263648_RAW.tar`, `GSE92696`), inspect headers, metadata, and file sizes.
2. **Stage 1 (`src/01_bulk_eda.py`):** Bulk RNA-seq & microarray preprocessing (`log2(RPKM+1)` for `GSE116250`, GPL13218 probe-to-HGNC mapping for `GSE29540`), PCA, Welch's t-test + BH-FDR differential expression, and 300-DPI EDA figures (`01`–`04`).
3. **Stage 2 (`src/02_snrna_stress.py`):** Sparse `Scanpy` QC, normalization, HVG selection, PCA, K-Means clustering (Elbow + Silhouette, compared via ARI to Leiden benchmark), canonical cardiac cell-type annotation, pseudobulk raw-integer aggregation, `PyDESeq2` (`Stress` vs `Control`), and 1-to-1 mouse-to-human orthology mapping via `mygene` (figures `05`–`07`).
4. **Stage 3 (`src/03_hypothesis_gsea.py`):** Formal $H_0$ testing via Fisher's Exact Test, patient-level composite Chronic Stress Score (Mann–Whitney U & Spearman correlation), and `GSEApy` KEGG/GO-BP pathway enrichment (figures `08`–`09`).
5. **Stage 4 (`src/04_ml_predict_shap.py`):** Leak-free 5-fold Stratified CV benchmarking deliberately regularized Logistic Regression (L2 `C=0.1` & `C=1.0`), Random Forest (`max_depth=3, min_samples_leaf=5`), Linear SVM (`C=0.1`), and PyTorch Artificial Neural Network (ANN; `batch_size=16, max_epochs=50, patience=10` on internal 15% train-fold validation split). Includes Train-vs-Validation overfitting audit, 100 permutation trials (random gene-set negative control), external validation on `GSE92696` if available, and `SHAP` explainability (figures `10`–`13`, including `11b`).
6. **Stage 5 (`src/05_alphafold_audit.py`):** UniProt & AlphaFold DB REST API structural query for top SHAP hub genes, `.pdb` retrieval, CA-backbone 3D pLDDT visualization (`14`), and Responsible AI audit (`results/responsible_ai_audit.md`).
7. **Stage 6 (`notebooks/`, `docs/`):** Executable Jupyter notebooks (`01`–`05`), `docs/DECODING_AND_RECTIFICATION_GUIDE.md`, and `docs/PRESENTATION_OUTLINE_DEC23.md`.

## Invariants
- Never synthesize or mock data; always inspect headers/metadata first.
- Run `PyDESeq2` exclusively on raw integer pseudobulk counts (`GSE263648`).
- Maintain strict zero-leakage preprocessing inside CV pipelines and avoid metric chasing.
- Log all exact verified metrics and caveats to `progress.md`.
