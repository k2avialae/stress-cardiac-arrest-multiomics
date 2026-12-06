#!/usr/bin/env python3
"""
Builds a single master Jupyter notebook (`notebooks/00_Complete_End_to_End_Pipeline.ipynb`)
containing ALL pipeline code from Stages 0–5 in one place, bound to `stress-cardiac-venv`.
"""

from pathlib import Path
import re
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
NB_PATH = BASE_DIR / "notebooks" / "00_Complete_End_to_End_Pipeline.ipynb"

KERNELSPEC = {
    "display_name": "Python (stress-cardiac-venv)",
    "language": "python",
    "name": "stress-cardiac-venv",
}


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def clean_script_for_notebook(script_path: Path, stage_fn_name: str) -> str:
    """
    Read a standalone Stage script verbatim, adjust `__file__` BASE_DIR for notebook context,
    and rename `def main():` -> `def {stage_fn_name}():` while guarding automatic execution
    behind `if RUN_FULL_RECOMPUTATION:`.
    """
    text = script_path.read_text(encoding="utf-8")
    # Remove shebang
    text = re.sub(r"^#!/usr/bin/env python3\n", "", text)
    # Replace Path(__file__).resolve().parent.parent with notebook-safe BASE_DIR
    text = text.replace(
        "BASE_DIR = Path(__file__).resolve().parent.parent",
        'BASE_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()',
    )
    # Ensure Stage 2 argparse works cleanly inside Jupyter when RUN_FULL_RECOMPUTATION=True
    text = text.replace("args = parser.parse_args()", "args = parser.parse_args([])")
    # Rename def main(): to stage-specific entrypoint
    text = re.sub(r"^def main\(\):", f"def {stage_fn_name}():", text, flags=re.MULTILINE)
    # Replace if __name__ == "__main__": main() block with RUN_FULL_RECOMPUTATION guard
    text = re.sub(
        r'if __name__ == "__main__":\s*\n\s*main\(\)\s*$',
        f'if RUN_FULL_RECOMPUTATION:\n    {stage_fn_name}()\nelse:\n    print("[READY] {stage_fn_name}() loaded and syntax-verified (set RUN_FULL_RECOMPUTATION = True to re-execute).")',
        text,
        flags=re.MULTILINE,
    )
    return text.strip()


def main():
    cells = []

    # Header
    cells.append(md("""# Complete End-to-End Pipeline: Chronic Stress to Human Cardiac Arrest
**Course:** *Introduction to AI/ML and Their Applications in Biology* (Presentation: December 23, 2026)  
**Kernel:** `Python (stress-cardiac-venv)` (Python 3.12.16)

This single master notebook consolidates **all source code from Stages 0–5** (`src/00_download_data.py` through `src/05_alphafold_audit.py`) in one reproducible document:
- **Stage 0:** Public GEO Data Ingestion & Programmatic Inspection (`GSE116250`, `GSE29540`, `GSE263648`, `GSE92696`)
- **Stage 1:** Bulk Transcriptomics Preprocessing, Sentinel Cleaning, Dye-Swap Patient Collapse & EDA (`01`–`04`)
- **Stage 2:** Single-Nucleus RNA-seq (`GSE263648`), K-Means Clustering (Elbow & Silhouette) vs. Leiden Benchmark (ARI), Raw `int64` Pseudobulk `PyDESeq2` & 1-to-1 Orthology (`05a`, `05b`, `06`, `07`)
- **Stage 3:** Formal Null Hypothesis ($H_0$) Testing (Fisher's Exact, Mann–Whitney U, Spearman, ssGSEA) & `GSEApy Enrichr` Pathway Enrichment (`08`–`09`)
- **Stage 4:** Leak-Free 5-Fold Patient-Grouped CV (`StratifiedGroupKFold`), Logistic Regression (L2), Random Forest, Linear SVM, PyTorch **Artificial Neural Network (ANN)**, Overfitting Audit, **100 Permutation Trials (Random Gene-Set Negative Control)**, Untouched External Validation (`GSE92696`), and Exact Scaled-Input `DeepSHAP` (`10`, `11`, `11b`, `12`, `13`)
- **Stage 5:** UniProt & AlphaFold DB v6 3D Structural Analysis (`SDF2L1`, `Q9HCN8`) & Responsible AI Audit (`14`)

> **Execution Toggle:** By default, `RUN_FULL_RECOMPUTATION = False` validates every import, class, and function definition in this notebook and displays all verified tables and 16 300-DPI figures immediately (~5 seconds). Set `RUN_FULL_RECOMPUTATION = True` below to re-execute every single stage from raw data end-to-end inside this notebook."""))

    # Global configuration cell
    cells.append(code("""import sys
from pathlib import Path

# Set to True to re-run all heavy stages (downloads, 97k-cell snRNA-seq UMAP/PyDESeq2, 100 ANN permutation trials)
RUN_FULL_RECOMPUTATION = False

BASE_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
print(f"Python version : {sys.version.split()[0]}")
print(f"Workspace root : {BASE_DIR}")
print(f"Recompute mode : {RUN_FULL_RECOMPUTATION}")"""))

    stages = [
        (
            "Stage 0: Data Ingestion & Programmatic Inspection (`src/00_download_data.py`)",
            "Downloads `GSE116250_rpkm.txt.gz`, `GSE29540`, `GSE263648_RAW.tar` (extracted to 8 10x `.h5` files), and `GSE92696`, and inspects exact dimensions, headers, metadata keys, and value distributions prior to downstream parsing.",
            SRC_DIR / "00_download_data.py",
            "run_stage0_download_and_inspect",
        ),
        (
            "Stage 1: Bulk Transcriptomics Preprocessing & EDA (`src/01_bulk_eda.py`)",
            "Cleans `GSE116250` (replaces 656 `>= 1e8` overflow sentinels, collapses Ensembl IDs, retains finite genes, applies `log2(RPKM + 1)`), parses `GSE29540` (maps `GPL13218` to HGNC, collapses 4 technical dye-swap slides per patient into 35 independent biological patients), preprocesses `GSE92696`, and exports PCA, volcano plots, and top-30 heatmaps (`01`–`04`).",
            SRC_DIR / "01_bulk_eda.py",
            "run_stage1_bulk_eda",
        ),
        (
            "Stage 2: Single-Nucleus RNA-seq, K-Means/Leiden & Pseudobulk PyDESeq2 (`src/02_snrna_stress.py`)",
            "Loads all 8 `GSE263648` `.h5` files into sparse `AnnData` (`99,154` raw -> `97,553` QC nuclei), performs PCA + syllabus-aligned **K-Means clustering** (`k=4..10`, Elbow & Silhouette peak at `k=9`) compared via ARI (`0.7489`) against Leiden, annotates 5 canonical cardiac cell types, aggregates raw `int64` pseudobulk counts for `PyDESeq2`, and maps 1-to-1 mouse-to-human orthologs via `mygene` (`05a`, `05b`, `06`, `07`).",
            SRC_DIR / "02_snrna_stress.py",
            "run_stage2_snrna_pydeseq2",
        ),
        (
            "Stage 3: Formal Null Hypothesis ($H_0$) Testing & Pathway Enrichment (`src/03_hypothesis_gsea.py`)",
            "Runs exact 2x2 Fisher's Exact overlap tests, directional log2FC Spearman concordance, patient-level Composite Chronic Stress Score (Mann–Whitney U, Spearman, ssGSEA), and `GSEApy Enrichr` KEGG & GO Biological Process pathway enrichment (`08`, `09`).",
            SRC_DIR / "03_hypothesis_gsea.py",
            "run_stage3_hypothesis_gsea",
        ),
        (
            "Stage 4: Leak-Free Supervised ML, Regularized Artificial Neural Network (ANN), 100 Permutation Trials & DeepSHAP (`src/04_ml_predict_shap.py`)",
            "Evaluates 4 deliberately regularized models under **5-fold `StratifiedGroupKFold` grouped strictly by `patient_id`** (eliminating technical-slide leakage), logs Train vs. Validation ROC-AUC and overfitting gaps, runs **100 permutation trials (random gene-set negative control)**, tests the frozen winning model on untouched `GSE92696`, and computes exact scaled-input `shap.DeepExplainer` explanations (`10`, `11`, `11b`, `12`, `13`).",
            SRC_DIR / "04_ml_predict_shap.py",
            "run_stage4_ml_ann_shap",
        ),
        (
            "Stage 5: AlphaFold Structural Biology & Responsible AI Audit (`src/05_alphafold_audit.py`)",
            "Queries reviewed human UniProt entries and AlphaFold DB v6 for the top SHAP hub genes (`SDF2L1`, `SNRPD2`, `RPL39`, `TRIB2`), downloads `AF-Q9HCN8-SDF2L1.pdb`, renders the 3D C-alpha backbone + per-residue pLDDT confidence profile (`14`), and writes `results/responsible_ai_audit.md`.",
            SRC_DIR / "05_alphafold_audit.py",
            "run_stage5_alphafold_audit",
        ),
    ]

    for title, desc, script_path, fn_name in stages:
        cells.append(md(f"## {title}\n{desc}"))
        cells.append(code(clean_script_for_notebook(script_path, fn_name)))

    # Final Verification Dashboard & Inline Figures
    cells.append(md("""## Stage 6: Verified Results Dashboard & Complete 300-DPI Figure Gallery
Loads the verified CSV/JSON outputs from `results/metrics/` and displays all 16 publication-grade figures inline."""))

    cells.append(code("""import json
import pandas as pd
from IPython.display import Image, Markdown, display

METS = BASE_DIR / "results" / "metrics"
FIGS = BASE_DIR / "results" / "figures"

print("=== 1. Formal Hypothesis Testing Summary (Stage 3) ===")
hyp_df = pd.read_csv(METS / "hypothesis_test_summary.csv")
display(hyp_df[["test_name", "method", "n_universe_or_samples", "statistic_or_effect", "effect_metric", "p_value", "verdict_alpha_005"]])

print("\\n=== 2. Leak-Free 5-Fold Patient-Grouped ML & ANN Benchmark (Stage 4) ===")
bench_df = pd.read_csv(METS / "ml_benchmark.csv")
display(bench_df)

print("\\n=== 3. Top 10 Exact DeepSHAP Stress Hub Predictors (Stage 4) ===")
shap_df = pd.read_csv(METS / "top_shap_genes.csv")
display(shap_df.head(10))

print("\\n=== 4. AlphaFold DB v6 Structural Biology Targets (Stage 5) ===")
af_df = pd.read_csv(METS / "alphafold_targets.csv")
display(af_df[["shap_rank", "gene", "uniprot_id", "protein_name", "seq_length", "af_global_plddt", "n_experimental_pdbs", "chembl_ids", "drugbank_ids"]])"""))

    cells.append(code("""figure_files = [
    "01_pca_bulk_cohorts.png",
    "02_volcano_gse116250.png",
    "03_volcano_gse29540.png",
    "04_heatmap_top30_bulk.png",
    "05a_kmeans_elbow_silhouette.png",
    "05b_umap_kmeans_stress_heart.png",
    "06_dotplot_cardiac_markers.png",
    "07_celltype_stress_deg_counts.png",
    "08_stress_score_boxplots.png",
    "09_pathway_enrichment.png",
    "10_roc_pr_comparison.png",
    "11_confusion_matrices.png",
    "11b_learning_curves_overfitting_check.png",
    "12_permutation_control.png",
    "13_shap_beeswarm.png",
    "14_alphafold_top_target.png",
]
for fname in figure_files:
    print(f"\\n--- {fname} ---")
    display(Image(filename=str(FIGS / fname), width=880))"""))

    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": KERNELSPEC,
        "language_info": {"name": "python", "version": "3.12"},
    }
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[CREATED] {NB_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
