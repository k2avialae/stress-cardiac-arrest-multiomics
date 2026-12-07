# How Can Stress Cause Cardiac Arrest?
### Syllabus-Aligned Bulk RNA-seq + Single-Nucleus RNA-seq + Machine Learning & Artificial Neural Network (ANN) Research Pipeline

---

## 1. Plain-English Biological Answer: How Does Stress Cause Cardiac Arrest?

Using **four independent, verified public NCBI GEO datasets** spanning 97,553 single mouse heart nuclei and 121 human cardiac/resuscitation patients (zero synthetic data), our pipeline reveals a clear, multi-scale biological answer:

1. **Chronic Stress Directly Reprograms Heart Muscle Cells First (`GSE263648`):** Inside the left ventricle after 28 days of chronic stress, **cardiomyocytes** suffer the largest transcriptional disruption of any cardiac lineage (**551 pseudobulk `PyDESeq2` DEGs**), accompanied by **endothelial cells (221 DEGs)**, **cardiac macrophages/immune cells (169 DEGs)**, and **fibroblasts (146 DEGs)**. Overall, 529 mouse heart stress DEGs map cleanly to **381 1-to-1 human orthologs (72.0% yield)**.
2. **Mouse Stress Signatures Statistically Overlap Failing Human Hearts (`GSE116250`, Reject $H_0$):** That external mouse stress signature is **2.27× enriched** among genes altered in human Dilated Cardiomyopathy (**Fisher's Exact Test $p = 2.02 \times 10^{-7}$**) and **1.34× enriched** across failing human myocardium overall ($p = 0.0202$). Moreover, a patient's single **Chronic Stress Score** linearly predicts the human myocardial injury axis (PC1) (**Linear Regression $R^2 = 0.072, r = 0.268, p = 0.0322$**) and is significantly higher in failing human hearts (**Mann–Whitney U $p = 0.0384$**, ICM vs. NF $p = 0.0143$).
3. **Mechanisms Linking Chronic Stress to Arrhythmogenic Arrest (`GSEApy` & `SHAP`):** The **80 genes** shared between chronic stress and human failing myocardium are significantly enriched (BH-FDR $< 0.05$) for **peptidyl-cysteine oxidative modification**, **regulation of cell–cell adhesion** (destabilizing cardiomyocyte electrical coupling), and **Type I interferon / innate immune signaling**. SHAP explainability pinpoints stress-hub drivers including **`NDN`** (Necdin — autonomic/cardiomyocyte stress-survival regulator, concordantly upregulated across mouse stress and human ICM/DCM), **`PI16`** (hypertrophy/fibrosis stress marker, $+3.1\ \log_2\text{FC}$ in human ICM), **`AK9`** and **`ART3`** (ATP/NAD$^+$ bioenergetic depletion, concordantly downregulated), and **`DNAJB11`** (ER unfolded-protein stress chaperone).
4. **Heart Tissue vs. Post-Cardiac Arrest Blood Honesty (`GSE29540` & `GSE92696`):** In peripheral blood collected after human cardiac arrest, simple univariate stress scores and DEG overlap do **not** reject $H_0$ ($p = 0.451$ and $p = 0.533$), reflecting biological dilution between heart tissue and circulating leukocytes. However, **multivariate classifiers** using the external stress signature achieve honest cross-validated discrimination (**Logistic Regression ROC-AUC = `0.850 ± 0.111`**, **PyTorch ANN = `0.833 ± 0.149`** with the lowest overfitting gap `+0.102`, permutation trend $p = 0.0693$) and generalize across microarray platforms to an independent 22-patient cardiac arrest validation cohort (**`GSE92696` ROC-AUC = `0.733`** for Logistic Regression/Random Forest; **`0.700` AUC / `0.725` Balanced Accuracy** for the PyTorch ANN).

> **Takeaway:** Chronic stress does not trigger cardiac arrest through a single "broken switch." Instead, sustained neurohormonal stress progressively remodels cardiomyocytes, cell–cell junctions, bioenergetic enzymes (`AK9`, `ART3`), oxidative cysteine pathways, and fibrotic/survival hubs (`NDN`, `PI16`) — pushing the myocardium along the same molecular trajectory seen in human cardiomyopathy, where electrical instability culminates in sudden cardiac arrest.

---

## 2. Syllabus-to-Project Map

| Course / Syllabus Topic | Reference Class Concept | Exact Location in `Stress_Cardiac_Arrest_Complete_Pipeline.ipynb` |
| :--- | :--- | :--- |
| **PCA with Eigenvalues** | `PCA_With_Eigen_Values.py` | **Section 1** (Bulk `GSE116250` & `GSE29540` eigenvalue scree plots + PC1/PC2, `Fig 01`) & **Section 2** (snRNA-seq top 30 PCs & eigenvalues) |
| **K-Means Clustering** | `Breast_Cancer_Clustering.py` | **Section 2** (K-Means $k=4 \dots 10$ on top 20 snRNA-seq PCs, Elbow Inertia + Silhouette Score, `Fig 05`) |
| **Nonlinear Mapping / UMAP** | `Breast_Cancer_Clustering_With_UMAP.py` | **Section 2** (2D UMAP of 97,553 mouse cardiac nuclei colored by K-Means lineages & stress condition, `Fig 06`) |
| **Linear Regression** | `LinearRegression.py` | **Section 3** (Predicting human myocardial injury axis PC1 from per-patient Chronic Stress Score: slope, intercept, $R^2$, $p$-value, `Fig 09`) |
| **Logistic Regression** | L2 Regularized Linear Classifier | **Section 4** (L2 `C=0.1`, `class_weight="balanced"` inside `Pipeline` on Task A Heart & Task B Blood + External `GSE92696`, `Figs 11–12`) |
| **K-Nearest Neighbors (K-NN)** | Distance-Weighted Instance Classifier | **Section 4** (`k=7` on Heart $n=64$; `k=5` on Blood $n=35$, distance-weighted inside `Pipeline`, `Figs 11–12`) |
| **Decision Trees** | Interpretable Rule-Based Tree | **Section 4** (Regularized shallow tree `max_depth=3, min_samples_leaf=5`, `Figs 11–12`) |
| **Random Forests** | Bagged Ensemble of Trees | **Section 4** (`n_estimators=100, max_depth=3, min_samples_leaf=5`, `Figs 11–12`) |
| **Artificial Neural Network (ANN)** | Multi-Layer Feed-Forward PyTorch Network | **Section 4** (`Input → Linear(32) → ReLU → Dropout(0.4) → Linear(16) → ReLU → Dropout(0.4) → Linear(1)`, weighted BCE, Adam + weight decay, 15% internal early stopping, `Figs 11–12`) |
| **CNNs & Transformers (Conceptual)** | `CNNs.pptx` / `Transformers.pptx` | **Section 6** (Dedicated conceptual outlook bridging 1D/2D CNNs for ECG/cardiac MRI & Transformers/scGPT/Evoformer for cardiac multi-omics) |

---

## 3. Plain-English Glossary of `[EXTRA — EXPLAINED SIMPLY]` Methods

* **Transcriptomics Normalization (`log2(RPKM+1)` & `normalize_total` + `log1p`):** Gene expression counts span five orders of magnitude (from 0 to 100,000). Scaling each sample/nucleus to a common library size and taking a logarithm prevents a handful of hyper-abundant genes from dominating PCA, clustering, and ML distances.
* **Pseudobulk Aggregation:** Individual nuclei from the same mouse are not independent biological replicates. Summing raw integer counts across all nuclei of the same cell type inside each mouse turns 97,553 nuclei back into 8 honest biological replicates (4 Control vs. 4 Stress), eliminating massive false-positive inflation.
* **`PyDESeq2`:** A statistical model built specifically for raw integer RNA-seq counts (Negative Binomial distribution + empirical Bayes variance shrinkage) that accurately tests differential expression even with $n = 4$ mice per group.
* **Fisher's Exact Test:** A hypergeometric "marble-jar" probability test asking whether the overlap between two gene lists (e.g., mouse stress genes and human heart failure genes) is significantly larger than random drawing over the exact shared gene background.
* **GSEA / Pathway Enrichment (`GSEApy`):** Tests whether biological pathways (from KEGG and Gene Ontology) appear far more often inside our gene list than expected by chance, translating raw gene symbols into biological mechanisms.
* **SHAP (SHapley Additive exPlanations):** A game-theoretic method that assigns each gene a signed credit score per patient, explaining *which exact genes* pushed a model's prediction toward disease vs. healthy control.
* **AlphaFold & pLDDT:** DeepMind's AI system that predicts 3D atomic protein structures from amino acid sequences. **pLDDT (0–100)** scores per-residue structural confidence: $> 90$ = very high accuracy, $70–90$ = confident fold, $50–70$ = flexible/low confidence, $< 50$ = likely intrinsically disordered region.

---

## 4. Folder Layout & Exact VS Code Replication Steps

```text
Stress_cardiac_AI_ML_class/
├── Stress_Cardiac_Arrest_Complete_Pipeline.ipynb   # Single master executable notebook (Sections 0–7)
├── README.md                                       # This guide
├── requirements.txt                                # Frozen Python >= 3.12 dependencies
├── .vscode/settings.json                           # VS Code interpreter pointing to .venv
├── data/
│   ├── raw/                                        # Public NCBI GEO downloads (excluded from zip)
│   └── processed/                                  # Clean DEG tables, ortholog maps, stress_signature_human.csv
└── results/
    ├── RESULTS_REPORT.md                           # Full metric tables + all 14 figures explained
    ├── figures/                                    # 14 publication-quality 300-DPI PNGs (01_ to 14_)
    └── metrics/                                    # Benchmark CSVs, SHAP rankings, AF-Q99608-F1-model_v6.pdb
```

### How to Replicate in VS Code
1. Open the project folder in **VS Code** (`File → Open Folder`).
2. Create and activate a **Python $\ge$ 3.12** virtual environment in the VS Code terminal:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   python -m ipykernel install --user --name stress-cardiac-venv --display-name "Python (stress-cardiac-venv)"
   ```
3. Open `Stress_Cardiac_Arrest_Complete_Pipeline.ipynb`.
4. Click **Select Kernel** (top-right of the notebook editor) $\rightarrow$ **Jupyter Kernel** $\rightarrow$ choose **`Python (stress-cardiac-venv)`**.
5. Click **Run All** (or execute from terminal via `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Stress_Cardiac_Arrest_Complete_Pipeline.ipynb`).

---

## 5. Ten Viva / Presentation Q&A Questions (Grounded in Verified Results)

1. **Q: Why did you discover the stress signature in mice (`GSE263648`) instead of selecting features directly on the human cohorts?**  
   **A:** Selecting features on the same human cohort you classify causes severe *feature-selection data leakage* and artificially inflates ROC-AUC. Discovering the 381-gene signature externally in mouse chronic stress guarantees zero target leakage into human heart (`GSE116250`) and cardiac arrest blood (`GSE29540`/`GSE92696`).
2. **Q: Why did you collapse `GSE29540` from 140 slides down to 35 patients?**  
   **A:** Our Section 0 metadata audit proved `GSE29540` uses a 4-slide dye-swap technical replicate design per patient ($35 \times 4 = 140$, Pearson $r = +0.96$ between channels). Splitting 140 slides randomly would put the same patient in both train and test folds (severe data leakage); collapsing to 35 unique patient profiles and using `StratifiedGroupKFold` guarantees 100% patient-level independence.
3. **Q: Why run `PyDESeq2` on pseudobulk counts rather than running Wilcoxon/t-tests across all 97,553 nuclei?**  
   **A:** Treating 97,553 nuclei from 8 mice as 97,553 independent samples causes massive pseudoreplication false positives. Summing raw `int64` counts per mouse restores the true biological sample size ($n = 4$ vs. $n = 4$), and `PyDESeq2` models raw count overdispersion properly.
4. **Q: Why did Logistic Regression, Random Forest, K-NN, and ANN all get 1.000 ROC-AUC on Heart Tissue (`GSE116250`), yet your permutation control gave $p = 0.9802$?**  
   **A:** Because end-stage failing myocardium (`ICM+DCM`) alters >25% of the entire expressed genome (3,917 ICM DEGs; 2,322 DCM DEGs), *almost any* random 260-gene panel reaches ~0.999 AUC. Reporting the permutation control transparently proves scientific honesty — and shows why **Fisher's Exact Test ($p = 2.02 \times 10^{-7}$ in DCM)** and **Linear Regression ($p = 0.0322$)** are essential to prove stress-specific biological enrichment beyond global remodeling.
5. **Q: Why does the stress signature reject $H_0$ in human heart tissue (`GSE116250`) but fail to reject $H_0$ univariately in cardiac arrest blood (`GSE29540`)?**  
   **A:** Chronic stress directly remodels cardiomyocytes (551 DEGs), which are sampled directly in `GSE116250` left-ventricle biopsies. Peripheral blood drawn after resuscitation (`GSE29540`) mainly captures circulating white blood cells and acute hypoxic-reperfusion shock, diluting cardiac-specific signals.
6. **Q: Did the multivariate models still extract useful signal from cardiac arrest blood (`GSE29540`), and did it generalize externally?**  
   **A:** Yes — regularized Logistic Regression reached `0.850 ± 0.111` CV ROC-AUC (trending above random 239-gene panels at `0.777`, permutation $p = 0.0693$), and when tested blind on an independent 22-patient blood cohort (`GSE92696`, different Illumina platform), Logistic Regression/Random Forest achieved **`0.733` ROC-AUC** and the PyTorch ANN achieved **`0.700` ROC-AUC (`0.725` Balanced Accuracy)**.
7. **Q: Which model had the smallest overfitting gap on the challenging blood task, and why?**  
   **A:** Our compact **PyTorch Artificial Neural Network (ANN)** had the smallest overfitting gap (`Δ = +0.102`: Train `0.935` vs. Val `0.833`), beating Decision Tree (`+0.323`) and Random Forest (`+0.290`), because we deliberately combined compact hidden layers (`32 → 16`), heavy `Dropout(0.4)`, L2 `weight_decay=1e-2`, and internal early stopping.
8. **Q: Why did you put `SimpleImputer` and `StandardScaler` strictly inside `Pipeline`s inside Cross-Validation?**  
   **A:** Computing medians or z-score means/SDs across the full dataset before splitting leaks test-fold distribution statistics into the training fold. Fitting them strictly inside each CV training fold prevents preprocessing leakage.
9. **Q: What did SHAP reveal about the biology connecting stress to human heart failure?**  
   **A:** Using properly scaled features matching the winning L2 Logistic Regression pipeline, SHAP ranked **`NDN`** (Necdin, stress-survival/autonomic regulator), **`PI16`** (hypertrophy/fibrosis marker), **`AK9`** & **`ART3`** (ATP/NAD$^+$ bioenergetic loss), and **`DNAJB11`** (ER unfolded-protein chaperone) as the top 5 stress-hub drivers — four of which shift in the exact same direction in mouse stress and human failing hearts.
10. **Q: How do you interpret Necdin's (`NDN`, `Q99608`) AlphaFold mean pLDDT of `66.86`?**  
    **A:** Mean pLDDT alone can be misleading if a protein is multi-domain: Necdin has an intrinsically disordered N-terminal tail (29.3% residues $< 50$ pLDDT, typical for flexible signaling regulation) paired with a well-folded C-terminal **MAGE homology domain** (52.3% residues $\ge 70$ pLDDT, peaking above 90), which is the structurally tractable region for binding or therapeutic research.

---

## 6. Rectification & Personal Review Checklist

Please review the following transparent caveats and engineering notes before presenting or submitting:

- [ ] **Task A (`GSE116250`) 1.000 ROC-AUC & Permutation Ceiling (`p = 0.9802`):** Verify that you are comfortable explaining this key teaching insight during viva — *high AUC in end-stage heart failure vs. healthy donor tissue is easy even for random 260-gene panels; true stress specificity comes from Fisher's Exact Test ($p = 2.02 \times 10^{-7}$ in DCM) and Linear Regression ($p = 0.0322$)*.
- [ ] **Task B (`GSE29540`) Borderline Permutation Trend (`p = 0.0693`) & Blood Univariate Null ($p = 0.533$):** Confirm we keep the honest, non-inflated framing (*Fail to Reject $H_0$ on univariate blood score; suggestive multivariate predictive trend $p = 0.0693$ backed by external `GSE92696` generalization at 0.733 AUC*).
- [ ] **KEGG vs. GO Biological Process FDR:** On the 80 overlapping stress–heart genes, 5 GO Biological Process pathways pass strict BH-FDR $< 0.05$, while KEGG terms are nominal only (`padj = 0.330`). Mention GO BP as the FDR-significant pathway result and KEGG as exploratory.
- [ ] **#1 AlphaFold Target (`NDN`, Mean pLDDT = 66.86):** Note that `NDN` (Necdin) has a disordered N-terminal tail pulling the global mean pLDDT to `66.86`, while its structured C-terminal MAGE domain sits confidently at `70–92` pLDDT (`AF-Q99608-F1-model_v6.pdb`).
- [ ] **Python 3.14 Environment (`requirements.txt`):** The local `.venv` runs **Python 3.14.7** (satisfying `>= 3.12` for `pydeseq2`, with `scikit-learn 1.9.1`, `torch 2.15.0`, `shap 0.54.1`). If replicating on a lab machine running Python 3.12 or 3.13, install the unpinned package list if a wheel version differs.
- [ ] **Clinical Disclaimer:** Reiterate in slides that small-$n$ public GEO cohorts ($n = 35$–$64$) demonstrate biological hypotheses and translational feasibility, NOT clinical diagnostic readiness.
