# Abstract — How Can Stress Cause Cardiac Arrest?

**Course:** AI/ML Presentation | M.Sc. Biotechnology and Bioinformatics  
**Author:** Krishna Joshi  

---

Chronic stress elevates sudden cardiac arrest risk, yet the cell-type-specific molecular bridge linking sustained stress to human myocardial failure and post-arrest outcomes remains unclear. Integrating four public NCBI GEO datasets without synthetic data, we analyzed 97,553 mouse left-ventricle single nuclei (GSE263648; 4 Control vs. 4 chronic stress), human failing myocardium (GSE116250, n=64), and post-cardiac arrest peripheral blood (GSE29540, n=35 unique patients; external validation GSE92696, n=22). Using PCA, K-Means (k=8), UMAP, and pseudobulk PyDESeq2, cardiomyocytes showed the strongest stress remodeling (551 DEGs), yielding 381 human orthologs significantly enriched in human dilated cardiomyopathy (OR=2.27, p=2.02e-7) and linearly predicting myocardial injury PC1 (p=0.032). Regularized Logistic Regression and a PyTorch Artificial Neural Network achieved 0.850 and 0.833 cross-validated blood ROC-AUC (0.733 and 0.700 external AUC), while SHAP and AlphaFold prioritized stress hubs (NDN, PI16, AK9).
