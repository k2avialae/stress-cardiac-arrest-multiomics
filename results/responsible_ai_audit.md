# Responsible AI & Translational Scientific Audit

**Project:** Chronic Stress to Human Cardiac Arrest — Multi-Omics, snRNA-seq, Supervised ML/ANN, SHAP & AlphaFold Pipeline  
**Date:** December 2026 | **Course:** *Introduction to AI/ML and Their Applications in Biology*

---

## 1. High-Dimensional (`p >> n`) Overfitting Risk & Leakage Prevention Audit

### 1.1 Discovery & Prevention of Patient-Level Technical-Replicate Leakage in `GSE29540`
Programmatic inspection of `GSE29540` (`GPL13218`) prior to modeling revealed a critical real-world bioinformatics pitfall: although the GEO series contains **140 microarray slides**, they originate from **35 unique post-cardiac arrest patients** profiled with **4 dye-swap technical replicate arrays per patient** (pairwise within-patient Pearson $r = 0.94\text{–}0.99$).
- **What naive CV would have done:** Standard ungrouped 5-fold `StratifiedKFold` across 140 slides leaks 3 slides of a patient into training while evaluating the 4th slide in validation, artificially inflating Logistic Regression ROC-AUC to **`0.9649`** (a completely spurious memorization of patient identity).
- **Our zero-leakage remediation:**
  1. Differential expression (Stage 1) and Mann–Whitney/Spearman hypothesis tests (Stage 3) were run strictly on **35 collapsed independent biological patients** (never 140 pseudoreplicated slides).
  2. Supervised ML and Artificial Neural Network (ANN) evaluation (Stage 4) enforced **`StratifiedGroupKFold(n_splits=5)` grouped strictly by `patient_id`**, guaranteeing zero patient overlap across train and validation folds, with `SimpleImputer(strategy="median")` and `StandardScaler()` nested strictly inside each training fold.
  3. The ANN carved its ~15% early-stopping internal validation split **strictly by patient group from the training fold alone**, never touching the outer validation fold.
  4. Feature selection (`p = 450` genes) was derived **externally** from mouse chronic stress snRNA-seq (`GSE263648`), preventing target-label selection bias from `GSE29540`.

### 1.2 Train vs. Validation Overfitting Audit (Honest Performance)
Even with external feature selection and deliberate regularization (L2 `C=0.1`, Random Forest `max_depth=3, min_samples_leaf=5`, Linear SVM `C=0.1`, compact ANN `32 -> 16` with `Dropout(0.4)` and `weight_decay=1e-2`), working with `n = 35` unique patients (`140` technical slides) and `p = 450` genes creates unavoidable `p > n_patients` variance:

| model | train_roc_auc_mean | val_roc_auc_mean | overfitting_gap | val_balanced_acc_mean | patient_oof_roc_auc | ann_stopped_epochs_per_fold |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression (L2, C=0.1) | 1.0 | 0.6994 | 0.3006 | 0.6271 | 0.6803 | nan |
| Random Forest (max_depth=3) | 1.0 | 0.7896 | 0.2104 | 0.6458 | 0.7619 | nan |
| Linear SVM (C=0.1) | 1.0 | 0.6362 | 0.3638 | 0.6067 | 0.6497 | nan |
| Artificial Neural Network (ANN) | 0.9854 | 0.7904 | 0.195 | 0.6813 | 0.7143 | [17, 18, 34, 31, 20] |

- **Honest Assessment of Specificity Control (`100 permutation trials (random gene-set negative control)`):** The winning model (`Artificial Neural Network (ANN)`) achieved honest patient-grouped 5-fold CV Validation ROC-AUC = **`0.7904`** compared against random gene-set mean ROC-AUC = **`0.8079 ± 0.0377`** (empirical permutation $p =$ **`0.7228`**).
- **External Generalization (`GSE92696`, untouched `n=22` cohort, `GPL10558`):** Over `450` shared stress genes with per-cohort z-scaling, the frozen `GSE29540` model achieved external ROC-AUC = **`0.6167`**, PR-AUC = **`0.6644`**, Balanced Accuracy = **`0.65`**. Any drop or variance between internal CV and external test highlights cross-platform (two-color Agilent/custom oligo `GPL13218` vs. Illumina BeadChip `GPL10558`) and small-sample domain shift.

---

## 2. Cross-Species Translational Gap (*Mus musculus* → *Homo sapiens*)
- Our causal chronic stress signature comes from **28-day chronic stress in inbred laboratory mice (`GSE263648`, `n = 4` Control vs `n = 4` Stress)**.
- With `n = 4` biological replicates per arm in pseudobulk `PyDESeq2`, statistical power for FDR-adjusted single-gene calls is bounded (`1210` strict mouse DEGs at `padj < 0.05 & |log2FC| > 0.5`; exploratory tier used: `False`).
- **Orthology attrition:** Only 1-to-1 mouse-to-human orthologs were retained (`79.17%` mapping rate via `mygene_homologene`), omitting lineage-specific paralogs, non-coding RNAs, and human-specific adrenergic/immune isoforms.
- Murine heart rate (~500–600 bpm), ion-channel kinetics, and uniform genetic background do not replicate human polygenic cardiovascular heterogeneity, comorbidities (hypertension, diabetes, coronary atherosclerosis), or medications (beta-blockers, ACE inhibitors, statins).

---

## 3. Tissue & Temporal Discordance: Myocardium vs. Peripheral Blood
- **Myocardial cohorts (`GSE263648` mouse LV & `GSE116250` human LV):** Directly sample ventricular cardiomyocytes, fibroblasts, endothelial cells, and resident macrophages undergoing chronic remodeling and ischemia.
- **Post-cardiac arrest cohorts (`GSE29540` & `GSE92696`):** Sample **peripheral whole blood** drawn after resuscitation (ROSC), where transcriptional variance is heavily dominated by leukocyte composition shifts (neutrophilia, lymphopenia), systemic ischemia-reperfusion inflammation, and therapeutic hypothermia—not direct myocardial biopsy.
- Consequently, stronger stress-signature overlap and correlation in human LV tissue (`GSE116250`) than in peripheral blood (`GSE29540`) is **biologically expected**, and blood-based classifiers capture systemic neuro-immune/stress-axis spillover rather than a direct readout of ventricular electrophysiology.

---

## 4. Cohort Bias, Missing Covariates & Fairness Risks
- **Small Sample Sizes & Class Imbalance:** `GSE29540` has only 35 unique patients (21 Good CPC 1–2 vs 14 Poor CPC 3–5), and `GSE92696` has 22 patients (10 CPC 1 vs 12 CPC 4–5). Small cohorts yield wide confidence intervals and unstable subgroup calibration.
- **Unrecorded Demographic & Clinical Confounders:** Neither `GSE29540` nor `GSE92696` exposes complete patient-level ancestry, socioeconomic status, chronic psychological stress history, arrest downtime (no-flow/low-flow duration), shockable vs. non-shockable initial rhythm, or bystander CPR timing in GEO SOFT metadata.
- **Ancestry & Geographic Bias:** Public GEO European/North American ICU cohorts underrepresent South Asian, African, Indigenous, and low-resource emergency settings. Deploying an uncalibrated blood transcriptomic classifier across underrepresented populations risks systematic miscalibration and inequitable triage.

---

## 5. Correlation vs. Causation & Clinical Safety Guardrails
- **Not a Causal Proof of Sudden Cardiac Arrest:** Overlapping transcriptional signatures between chronic murine stress, human ischemic cardiomyopathy, and post-arrest blood outcomes support **biological plausibility and shared stress-injury pathways**, NOT proof that chronic stress alone causes cardiac arrest in individual patients.
- **Structural Target Caveat (`SDF2L1`, `Q9HCN8`):** AlphaFold 3D prediction (`mean pLDDT = 88.4`) provides a high-value structural hypothesis for target characterization, but AlphaFold predicts static monomeric conformations without post-translational modifications, binding partners, or physiological conformational ensembles. Experimental validation (wet-lab knockdown/overexpression, crystallography/cryo-EM, and prospective clinical validation) is mandatory before therapeutic translation.
- **Clinical Non-Deployment Statement:** This pipeline is strictly an **exploratory academic research and hypothesis-generation tool**. It is **NOT** validated for ICU prognostication, withdrawal-of-life-sustaining-therapy decisions, or clinical risk stratification after cardiac arrest.

---

*Audit generated automatically from verified Stage 0–5 artifacts by `src/05_alphafold_audit.py`.*
