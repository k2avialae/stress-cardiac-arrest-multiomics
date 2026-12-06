# Chronic Stress to Human Cardiac Arrest: Multi-Omics, snRNA-seq, Leak-Free ML/ANN, DeepSHAP & AlphaFold Pipeline

A reproducible computational biology and AI/ML research pipeline for the postgraduate course *"Introduction to AI/ML and Their Applications in Biology"* (Presentation: December 23, 2026).

## Research Question & Hypotheses
- **Research Question:** How does chronic/acute stress cause cardiac arrest at the transcriptomic and cellular level?
- **$H_0$ (Null Hypothesis):** Stress-induced cardiac gene expression changes are NOT significantly correlated with human cardiac arrest / ischemic myocardial injury transcriptomic signatures.
- **$H_1$ (Alternative Hypothesis):** Stress-induced cardiac gene signatures (`GSE263648`) significantly overlap with human ischemic/failing myocardium (`GSE116250`) and predict severe/poor post-cardiac arrest neurological outcomes (CPC 3–5 vs. CPC 1–2) in human peripheral blood (`GSE29540`, externally validated on `GSE92696`).

## Verified Highlights (Zero Synthetic Data, Zero Patient Leakage)
- **Single-Nucleus RNA-seq (`GSE263648`, 8 mouse LV samples):** `97,553` QC-passed nuclei clustered via syllabus-aligned **K-Means on top 20 PCs** (optimal `k = 9`, Silhouette = `0.4800`; Leiden benchmark **ARI = `0.7489`**) across 5 canonical cardiac cell types. Raw `int64` pseudobulk `PyDESeq2` identified **`1,210` strict mouse stress DEGs** (`padj < 0.05 & |log2FC| > 0.5`), mapped 1-to-1 (`79.2%`) via `mygene` to **`958` human chronic-stress genes**.
- **Hypothesis Verdict (Partial, Tissue-Specific Rejection of $H_0$):**
  - **Human LV Myocardium (`GSE116250`, `n = 64`):** Strongly rejects $H_0$ on Fisher gene-set overlap — **DCM vs. NF: OR = `1.832`, $p = 1.03 \times 10^{-9}$** (`151/694` overlap); **ICM vs. NF: OR = `1.317`, $p = 9.77 \times 10^{-4}$** (`198/694` overlap).
  - **Human Post-Cardiac Arrest Blood (`GSE29540`, `n = 35` unique patients collapsed from `140` dye-swap slides):** Marginal composite-score Spearman trend vs. CPC 1–5 ($\rho = -0.336, p = 0.0485$); Fisher overlap fails ($p = 0.897$, tissue discordance).
  - **Top KEGG Pathways (`GSEApy Enrichr`):** `Protein processing in endoplasmic reticulum` (Chronic Stress #1, FDR < 0.05); `Fluid shear stress and atherosclerosis` & `TGF-beta signaling pathway` (Stress $\cap$ ICM overlap).
- **Leak-Free Supervised ML & Artificial Neural Network (ANN):** Caught 4 technical dye-swap slides/patient in `GSE29540` (naive ungrouped CV falsely gave `0.9649` AUC) and enforced **5-fold `StratifiedGroupKFold` by `patient_id`** (`p = 450` external stress genes):
  - **Artificial Neural Network (ANN):** Train AUC `0.985`, **Val AUC `0.790 ± 0.066`**, Gap `+0.195`, Val BAcc `0.681`, Patient OOF AUC `0.714`; untouched external **`GSE92696` (`n = 22`) ROC-AUC = `0.6167`**.
  - **Random Forest (`max_depth=3`):** Val AUC `0.790 ± 0.117`, Patient OOF AUC `0.762`.
  - **Logistic Regression (`L2, C=0.1`):** Val AUC `0.699 ± 0.163`; **Linear SVM (`C=0.1`):** Val AUC `0.636 ± 0.200`.
  - **100 Permutation Trials (Random Gene-Set Negative Control):** Random mean Val AUC `0.808 ± 0.038` vs. observed `0.790` ($p = 0.723$) — transparently reported as an honest negative blood-specificity control.
- **Exact DeepSHAP & AlphaFold Target:** #1 DeepSHAP hub gene **`SDF2L1`** (`Q9HCN8`, ER-lumen UPR chaperone, **0 experimental PDB structures**) resolved via AlphaFold DB v6 at **mean pLDDT = `88.39`** (`76.5%` Very High `>90`), alongside `SNRPD2`, `RPL39`, `TRIB2` (`CHEMBL4523417`), and `CCR2`.

## Quick Start on Your Mac / VS Code
```bash
git clone https://github.com/k2avialae/stress-cardiac-arrest-multiomics.git /Users/kj/Desktop/Stress_cardiac_arrest
cd /Users/kj/Desktop/Stress_cardiac_arrest
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name=stress-cardiac-venv --display-name="Python (stress-cardiac-venv)"
```

## Key Deliverables
- `notebooks/00_Complete_End_to_End_Pipeline.ipynb`: **Single master notebook containing ALL pipeline code (Stages 0–5), verified tables, and all 16 figures in one place.**
- `src/00_download_data.py` – `src/05_alphafold_audit.py`: Complete reproducible pipeline scripts.
- `notebooks/01_Bulk_EDA.ipynb` – `notebooks/05_AlphaFold_and_Audit.ipynb`: Per-stage executed VS Code notebooks (`stress-cardiac-venv`).
- `results/figures/`: All 16 publication-grade 300-DPI PNG figures (`01`–`14`, including `05a`, `05b`, `11b`).
- `results/responsible_ai_audit.md`: Responsible AI, overfitting, tissue-discordance, and clinical-safety audit.
- `docs/DECODING_AND_RECTIFICATION_GUIDE.md`: Plain-English decoder, results dashboard, rectification checklist, and 10-question viva bank.
- `docs/PRESENTATION_OUTLINE_DEC23.md`: 14-slide presentation storyboard mapped to figures and syllabus modules.
