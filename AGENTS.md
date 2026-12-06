# AGENTS.md — Stress-Induced Cardiac Arrest Multi-Omics & AI/ML Pipeline

## 1. Research Objective & Hypotheses
- **Research Question:** How does chronic/acute stress cause cardiac arrest at the transcriptomic and cellular level?
- **Null Hypothesis ($H_0$):** Stress-induced cardiac gene expression changes are NOT significantly correlated with human cardiac arrest / ischemic myocardial injury transcriptomic signatures.
- **Alternative Hypothesis ($H_1$):** Stress-induced cardiac gene signatures significantly overlap with, correlate with, and predict human cardiac arrest severity and myocardial injury.
- **Course Context:** Postgraduate course *"Introduction to AI/ML and Their Applications in Biology"* (Presentation: Dec 23, 2026).

## 2. Verified Public Datasets (Strict — Never Fabricate or Substitute Synthetic Data)
1. **GSE263648** (*Mus musculus*, Left Ventricle, snRNA-seq, n=8: 4 Control vs 4 28-day Chronic Stress)
   - URL: `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE263nnn/GSE263648/suppl/GSE263648_RAW.tar`
   - Role: Causal stress gene signature across cardiac cell types + raw integer pseudobulk counts for `PyDESeq2`.
2. **GSE116250** (*Homo sapiens*, Left Ventricle, Bulk RNA-seq RPKM, n=64: Non-Failing, Dilated, Ischemic Cardiomyopathy)
   - URL: `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116250/suppl/GSE116250_rpkm.txt.gz`
   - Role: Human myocardial tissue bridge (Bulk RNA-seq).
3. **GSE29540** (*Homo sapiens*, Peripheral Blood, Microarray GPL13218, n=140 post-cardiac arrest patients stratified by CPC 1–2 vs CPC 3–5)
   - Fetch via `GEOparse.get_GEO("GSE29540", destdir="data/raw")`.
   - Role: Primary human cardiac arrest supervised ML/DL prediction cohort.
4. **GSE92696** (*Homo sapiens*, Peripheral Blood, Microarray GPL10558, n=22 post-cardiac arrest patients — optional untouched external validation set)
   - Fetch via `GEOparse.get_GEO("GSE92696", destdir="data/raw")` if reachable.

## 3. Non-Negotiable Scientific & Engineering Invariants
1. **NO SYNTHETIC DATA:** Never fabricate or substitute synthetic matrices. Debug actual headers, metadata keys, or URLs if parsing fails.
2. **Inspect Before Parsing:** Programmatically inspect exact column names, sample titles, `characteristics_ch1` fields, extracted filenames, and value distributions before writing parsing logic.
3. **Environment Stability:** Use local `.venv` (Python 3.12). Never install packages globally.
4. **Counts vs. Normalized Data:**
   - Run `PyDESeq2` **ONLY** on raw integer pseudobulk counts from `GSE263648`.
   - Never run `PyDESeq2` on RPKM (`GSE116250`) or microarray intensities (`GSE29540`).
   - Use `log2(RPKM + 1)` for `GSE116250` and log2-scale expression for `GSE29540`.
5. **Zero Data Leakage:** Put `StandardScaler` and any preprocessing strictly inside `scikit-learn` `Pipeline`s evaluated via 5-fold Stratified CV. Feature selection comes strictly from the external mouse chronic-stress signature (`GSE263648`).
6. **Memory Discipline:** Keep snRNA-seq count matrices sparse (`scipy.sparse`) in `Scanpy`; filter low-quality nuclei early.
7. **Reproducibility & Figures:** Fix `random_state=42` / `torch.manual_seed(42)` everywhere. Export every figure at 300 DPI to `results/figures/`.
8. **Verify Every Stage:** Run every script inside `.venv`, confirm exit code 0, inspect generated CSV/PNG artifacts, and log exact verified metrics and caveats to `progress.md`.

## 4. Terminology, Clustering & Anti-Overfitting Overrides
- **ANN Naming & Hyperparameters:** Label the PyTorch neural network strictly as **Artificial Neural Network (ANN)** across all code, tables, and figures (never "MLP"). Train with `batch_size = 16`, `max_epochs = 50`, `lr = 1e-3`, `weight_decay = 1e-2`, `Dropout(0.4)`, and early stopping (`patience = 10`) on an internal 15% validation split carved *from the training fold only*. Log exact stopped epoch and total iterations per fold in `results/metrics/ml_benchmark.csv`.
- **Clustering Alignment (Stage 2):** Use **K-Means clustering** (optimal `k` selected via Elbow Method & Silhouette Score on top 20–30 PCs) as the primary syllabus-aligned clustering method. Run Leiden clustering alongside it strictly as a comparison benchmark and report Adjusted Rand Index (ARI) between K-Means and Leiden.
- **Permutation Clarity (Stage 4):** Label the 100 random-gene-set runs explicitly as **"100 permutation trials (random gene-set negative control)"**.
- **Anti-Overfitting & Scientific Honesty:**
  - No metric chasing (do not iteratively tweak thresholds, hyperparameters, or seeds to inflate metrics).
  - Always report `train_roc_auc`, `val_roc_auc`, `train_balanced_acc`, `val_balanced_acc`, and `overfitting_gap = train_roc_auc - val_roc_auc`.
  - Deliberately regularized models for `n=140`:
    - Logistic Regression: L2 (`C=0.1` and `C=1.0`, `class_weight="balanced"`).
    - Random Forest: `n_estimators=100`, `max_depth=3`, `min_samples_leaf=5`, `class_weight="balanced"`.
    - SVM: Linear kernel (`C=0.1`, `class_weight="balanced"`).
    - ANN: Compact (1 hidden layer of 32 units or 2 layers `32 -> 16`), `Dropout(0.4)`, Adam `weight_decay=1e-2`, `batch_size=16`, `max_epochs=50`, `patience=10`.
  - Save `results/figures/11b_learning_curves_overfitting_check.png`.
  - Report modest or negative findings transparently.
