#!/usr/bin/env python3
"""
Stage 6 Helper: Builds 5 clean, VS Code-ready Jupyter notebooks in notebooks/
bound strictly to the `stress-cardiac-venv` kernel, mirroring Stages 1-5.
"""

from pathlib import Path
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
NB_DIR = BASE_DIR / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)

KERNELSPEC = {
    "display_name": "Python (stress-cardiac-venv)",
    "language": "python",
    "name": "stress-cardiac-venv",
}


def make_nb(cells: list) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": KERNELSPEC,
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def build_all():
    # 01_Bulk_EDA.ipynb
    nb1 = make_nb([
        md("""# Stage 1: Bulk Transcriptomics Preprocessing & Exploratory Data Analysis (EDA)
**Datasets:**
- **GSE116250** (*Homo sapiens*, Left Ventricle Bulk RNA-seq RPKM, n=64: 14 NF, 37 DCM, 13 ICM)
- **GSE29540** (*Homo sapiens*, Peripheral Blood Post-Cardiac Arrest Microarray GPL13218: 140 dye-swap arrays from 35 unique patients stratified by CPC 1–2 vs CPC 3–5)
- **GSE92696** (*Homo sapiens*, Peripheral Blood External Validation Microarray GPL10558: n=22 patients)

**Scientific Invariants:**
- Replace invalid `>= 1e8` (`999999999.0`) RPKM overflow sentinels with `NaN`, keep finite genes, and apply `log2(RPKM + 1)` (never `PyDESeq2` on RPKM/microarray).
- Collapse `GSE29540`'s 4 technical dye-swap slides per patient into 35 independent biological patients for differential expression to avoid 4x pseudoreplication."""),
        code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display

BASE_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROC = BASE_DIR / "data" / "processed"
FIGS = BASE_DIR / "results" / "figures"
METS = BASE_DIR / "results" / "metrics"

s1 = json.loads((METS / "stage1_bulk_summary.json").read_text())
print(json.dumps(s1, indent=2))"""),
        md("## 1.1 Inspect Cleaned Bulk Expression Matrices & Top Differential Expression Hits"),
        code("""deg_icm = pd.read_csv(PROC / "gse116250_deg_icm_vs_nf.csv")
deg_dcm = pd.read_csv(PROC / "gse116250_deg_dcm_vs_nf.csv")
deg_295 = pd.read_csv(PROC / "gse29540_deg_poor_vs_good.csv")

print("Top 10 GSE116250 ICM vs NF DEGs (Welch's t-test + BH-FDR):")
display(deg_icm.head(10)[["gene", "log2FC", "t_stat", "pval", "padj"]])

print("\\nTop 10 GSE29540 Poor (CPC 3-5) vs Good (CPC 1-2) DEGs (n=35 independent patients):")
display(deg_295.head(10)[["gene", "log2FC", "t_stat", "pval", "padj"]])"""),
        md("## 1.2 Verified 300-DPI EDA Figures (PCA, Volcano Plots, Top-30 Heatmaps)"),
        code("""for fname in [
    "01_pca_bulk_cohorts.png",
    "02_volcano_gse116250.png",
    "03_volcano_gse29540.png",
    "04_heatmap_top30_bulk.png",
]:
    print(f"--- {fname} ---")
    display(Image(filename=str(FIGS / fname), width=850))"""),
        md("## 1.3 Full Script Reproduction Command\nTo recompute Stage 1 from raw GEO files in VS Code:\n```bash\n.venv/bin/python src/01_bulk_eda.py\n```"),
    ])

    # 02_snRNA_Stress_PyDESeq2.ipynb
    nb2 = make_nb([
        md("""# Stage 2: Single-Nucleus RNA-seq (GSE263648), K-Means Clustering & Pseudobulk PyDESeq2
**Dataset:** **GSE263648** (*Mus musculus*, Left Ventricle snRNA-seq, n=8: 4 Control `CON1–4` vs 4 28-day Chronic Stress `CS1–4`, 99,154 raw nuclei).

**Syllabus Alignment & Scientific Invariants:**
- **Primary Clustering:** K-Means clustering on the top 20 Principal Components (`k = 4..10`), selecting optimal `k` via Elbow Method & Silhouette Score.
- **Comparison Benchmark:** Graph-based Leiden clustering compared against K-Means via Adjusted Rand Index (ARI).
- **Differential Expression:** Raw integer (`int64`) pseudobulk counts aggregated per `(sample_id, cell_type)` and analyzed strictly with `PyDESeq2` (`Stress` vs `Control`).
- **Orthology:** Strict 1-to-1 mouse-to-human HGNC ortholog mapping via `mygene`."""),
        code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display

BASE_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROC = BASE_DIR / "data" / "processed"
FIGS = BASE_DIR / "results" / "figures"
METS = BASE_DIR / "results" / "metrics"

s2 = json.loads((METS / "stage2_snrna_summary.json").read_text())
print(json.dumps(s2, indent=2))"""),
        md("## 2.1 Inspect Pseudobulk `PyDESeq2` DEGs & Human-Mapped Chronic Stress Signature"),
        code("""pb_degs = pd.read_csv(PROC / "snrna_pseudobulk_degs.csv")
sig_h = pd.read_csv(PROC / "stress_signature_human.csv")

print(f"Total pseudobulk PyDESeq2 gene-celltype tests: {len(pb_degs):,}")
print(f"Human 1-to-1 chronic stress signature: {len(sig_h)} genes (Up={(sig_h['direction']=='Up').sum()}, Down={(sig_h['direction']=='Down').sum()})")
display(sig_h.head(15))"""),
        md("## 2.2 Verified 300-DPI snRNA-seq Figures (Elbow/Silhouette, Annotated UMAP, Marker Dotplot, DEG Counts)"),
        code("""for fname in [
    "05a_kmeans_elbow_silhouette.png",
    "05b_umap_kmeans_stress_heart.png",
    "06_dotplot_cardiac_markers.png",
    "07_celltype_stress_deg_counts.png",
]:
    print(f"--- {fname} ---")
    display(Image(filename=str(FIGS / fname), width=850))"""),
        md("## 2.3 Full Script Reproduction Command\n```bash\n.venv/bin/python -u src/02_snrna_stress.py --phase embed\n.venv/bin/python -u src/02_snrna_stress.py --phase de\n```"),
    ])

    # 03_Hypothesis_Testing_GSEA.ipynb
    nb3 = make_nb([
        md("""# Stage 3: Formal Null Hypothesis ($H_0$) Testing & Pathway Enrichment
**Hypotheses:**
- **$H_0$:** Stress-induced cardiac gene expression changes are NOT significantly correlated with human cardiac arrest / ischemic myocardial injury transcriptomic signatures.
- **$H_1$:** Stress-induced cardiac gene signatures significantly overlap with, correlate with, and predict human cardiac arrest severity and myocardial injury.

Tests include exact 2x2 Fisher's Exact overlap tests over shared gene universes, directional log2FC concordance, patient-level Composite Chronic Stress Score (Mann–Whitney U & Spearman rank correlation), and `GSEApy` Enrichr KEGG/GO-BP pathway enrichment."""),
        code("""from pathlib import Path
import pandas as pd
from IPython.display import Image, display

BASE_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIGS = BASE_DIR / "results" / "figures"
METS = BASE_DIR / "results" / "metrics"

hyp = pd.read_csv(METS / "hypothesis_test_summary.csv")
display(hyp[["test_name", "method", "n_universe_or_samples", "statistic_or_effect", "effect_metric", "p_value", "verdict_alpha_005"]])"""),
        md("## 3.1 Top Enriched KEGG & GO Biological Process Pathways (`GSEApy Enrichr`)"),
        code("""enr = pd.read_csv(METS / "pathway_enrichment_results.csv")
for (qset, lib), grp in enr.groupby(["query_set", "library"]):
    print(f"\\n=== {qset} | {lib} (Top 5) ===")
    display(grp.sort_values("P-value").head(5)[["Term", "Overlap", "P-value", "Adjusted P-value"]])"""),
        md("## 3.2 Verified 300-DPI Hypothesis Testing & Pathway Figures"),
        code("""for fname in ["08_stress_score_boxplots.png", "09_pathway_enrichment.png"]:
    print(f"--- {fname} ---")
    display(Image(filename=str(FIGS / fname), width=880))"""),
        md("## 3.3 Full Script Reproduction Command\n```bash\n.venv/bin/python src/03_hypothesis_gsea.py\n```"),
    ])

    # 04_ML_ANN_Permutation_SHAP.ipynb
    nb4 = make_nb([
        md("""# Stage 4: Leak-Free Supervised ML, Regularized Artificial Neural Network (ANN), 100 Permutation Trials & SHAP
**Task:** Predict Poor (CPC 3–5, `y=1`) vs. Good (CPC 1–2, `y=0`) post-cardiac arrest neurological outcome in human peripheral blood (`GSE29540`: 140 arrays from 35 unique patients; external validation on untouched `GSE92696`: 22 patients).

**Anti-Overfitting & Zero-Leakage Safeguards:**
1. External feature selection exclusively from mouse chronic stress DEGs (`GSE263648` -> human orthologs present in `GSE29540`).
2. `StratifiedGroupKFold(n_splits=5)` grouped strictly by `patient_id` so all 4 dye-swap technical slides of a patient stay strictly together in train or validation.
3. `SimpleImputer(strategy="median")` + `StandardScaler()` strictly inside CV pipelines.
4. Deliberately regularized models + compact PyTorch **Artificial Neural Network (ANN)** (`32 -> 16`, `Dropout(0.4)`, `weight_decay=1e-2`, `batch_size=16`, `max_epochs=50`, `patience=10` on a 15% patient-grouped internal validation split).
5. **100 permutation trials (random gene-set negative control)** + Train-vs-Validation overfitting gap audit + exact scaled-input SHAP explainability."""),
        code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display

BASE_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIGS = BASE_DIR / "results" / "figures"
METS = BASE_DIR / "results" / "metrics"

bench = pd.read_csv(METS / "ml_benchmark.csv")
display(bench)

s4 = json.loads((METS / "stage4_ml_summary.json").read_text())
print("\\nLeakage Audit (Naive ungrouped StratifiedKFold LogReg AUC):", s4["naive_leaky_logreg_auc_audit"])
print("Permutation Control:", json.dumps(s4["permutation_control"], indent=2))
print("External Validation (GSE92696):", json.dumps(s4["external_validation"], indent=2))"""),
        md("## 4.1 Top 15 SHAP-Ranked Chronic Stress Hub Predictors (Scaled Inputs)"),
        code("""shap_df = pd.read_csv(METS / "top_shap_genes.csv")
display(shap_df.head(15))"""),
        md("## 4.2 Verified 300-DPI ML, Overfitting Audit, Permutation Control & SHAP Figures"),
        code("""for fname in [
    "10_roc_pr_comparison.png",
    "11_confusion_matrices.png",
    "11b_learning_curves_overfitting_check.png",
    "12_permutation_control.png",
    "13_shap_beeswarm.png",
]:
    print(f"--- {fname} ---")
    display(Image(filename=str(FIGS / fname), width=850))"""),
        md("## 4.3 Full Script Reproduction Command\n```bash\n.venv/bin/python src/04_ml_predict_shap.py\n```"),
    ])

    # 05_AlphaFold_and_Audit.ipynb
    nb5 = make_nb([
        md("""# Stage 5: AlphaFold Structural Biology & Responsible AI Audit
Queries reviewed human UniProt entries and AlphaFold DB predictions for the top SHAP-ranked chronic stress hub genes, renders the 3D C-alpha backbone colored by per-residue pLDDT confidence, and audits translational, overfitting, tissue-discordance, and fairness risks."""),
        code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, Markdown, display

BASE_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIGS = BASE_DIR / "results" / "figures"
METS = BASE_DIR / "results" / "metrics"
RES = BASE_DIR / "results"

af_df = pd.read_csv(METS / "alphafold_targets.csv")
display(af_df[["shap_rank", "gene", "uniprot_id", "protein_name", "seq_length", "af_global_plddt", "n_experimental_pdbs", "chembl_ids", "drugbank_ids"]])"""),
        md("## 5.1 AlphaFold 3D Structure & Per-Residue pLDDT Confidence Profile"),
        code("""display(Image(filename=str(FIGS / "14_alphafold_top_target.png"), width=900))"""),
        md("## 5.2 Responsible AI & Translational Audit (`results/responsible_ai_audit.md`)"),
        code("""display(Markdown((RES / "responsible_ai_audit.md").read_text()))"""),
        md("## 5.3 Full Script Reproduction Command\n```bash\n.venv/bin/python src/05_alphafold_audit.py\n```"),
    ])

    notebooks = {
        "01_Bulk_EDA.ipynb": nb1,
        "02_snRNA_Stress_PyDESeq2.ipynb": nb2,
        "03_Hypothesis_Testing_GSEA.ipynb": nb3,
        "04_ML_ANN_Permutation_SHAP.ipynb": nb4,
        "05_AlphaFold_and_Audit.ipynb": nb5,
    }
    for name, nb in notebooks.items():
        path = NB_DIR / name
        with open(path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
        print(f"[CREATED] {path}")


if __name__ == "__main__":
    build_all()
