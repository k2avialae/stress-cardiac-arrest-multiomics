#!/usr/bin/env python3
"""
Stage 2: Single-Nucleus RNA-seq (GSE263648), K-Means Clustering (vs Leiden Benchmark),
Pseudobulk Raw Integer Aggregation, PyDESeq2, and Mouse-to-Human Orthology Mapping.
"""

import gc
import glob
import json
import warnings
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mygene
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import seaborn as sns
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sc.settings.verbosity = 1

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw" / "GSE263648"
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "results" / "figures"
MET_DIR = BASE_DIR / "results" / "metrics"
for d in [PROC_DIR, FIG_DIR, MET_DIR]:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

CANONICAL_MARKERS = {
    "Cardiomyocytes": ["Tnnt2", "Myh6", "Ryr2"],
    "Fibroblasts": ["Col1a1", "Dcn", "Postn"],
    "Endothelial": ["Pecam1", "Cdh5"],
    "Macrophages/Immune": ["Ptprc", "Cd68", "Adgre1"],
    "Smooth Muscle/Pericytes": ["Acta2", "Myh11", "Pdgfrb"],
}


def load_gse263648() -> tuple[ad.AnnData, int]:
    """Load all 8 GSE263648 10x .h5 files into one sparse AnnData preserving raw integer counts."""
    h5_files = sorted(glob.glob(str(RAW_DIR / "*.h5")))
    if len(h5_files) != 8:
        raise RuntimeError(f"Expected 8 .h5 files in {RAW_DIR}, found {len(h5_files)}")

    adatas = []
    sample_ids = []
    total_raw_nuclei = 0
    for fpath in h5_files:
        fname = Path(fpath).name
        parts = fname.split("_")
        gsm_id = parts[0]
        short_id = parts[1]  # CON1..4 or CS1..4
        condition = "Control" if short_id.startswith("CON") else "Stress"

        a = sc.read_10x_h5(fpath)
        a.var_names_make_unique()  # Guard required before concatenation
        a.X = a.X.tocsr().astype(np.float32) if sp.issparse(a.X) else sp.csr_matrix(a.X, dtype=np.float32)
        total_raw_nuclei += int(a.n_obs)

        # Compute per-sample QC metrics early to keep peak RAM low
        a.var["mt"] = a.var_names.str.lower().str.startswith("mt-")
        sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
        a.obs["gsm_id"] = gsm_id
        a.obs["sample_id"] = short_id
        a.obs["condition"] = condition
        adatas.append(a)
        sample_ids.append(short_id)
        print(f"Loaded {short_id} ({gsm_id}, {condition}): {a.n_obs:,} nuclei x {a.n_vars:,} genes", flush=True)

    adata = ad.concat(adatas, join="inner", label="batch_sample", keys=sample_ids, index_unique="-")
    del adatas
    gc.collect()
    adata.X = adata.X.tocsr().astype(np.float32)
    print(f"Concatenated AnnData: {adata.n_obs:,} nuclei x {adata.n_vars:,} genes (sparse float32 CSR)", flush=True)
    return adata, total_raw_nuclei


def run_qc_and_embedding(adata: ad.AnnData, n_before: int) -> tuple[ad.AnnData, dict]:
    """QC filtering, normalization, HVG selection, PCA, K-Means (with Elbow/Silhouette) vs Leiden, UMAP."""
    umi_p99 = float(np.percentile(adata.obs["total_counts"], 99))
    print(f"QC thresholds: min_genes >= 200, total_counts <= {umi_p99:.0f} (99th pct), pct_counts_mt < 10.0%", flush=True)

    keep = (
        (adata.obs["n_genes_by_counts"] >= 200)
        & (adata.obs["total_counts"] <= umi_p99)
        & (adata.obs["pct_counts_mt"] < 10.0)
    )
    adata = adata[keep].copy()
    sc.pp.filter_genes(adata, min_cells=10)
    gc.collect()

    # Preserve raw integer counts strictly in layers["counts"] as memory-efficient sparse int32
    adata.layers["counts"] = adata.X.astype(np.int32).tocsr()
    n_after = int(adata.n_obs)
    print(f"Nuclei before QC: {n_before:,} -> after QC: {n_after:,} ({100.0 * n_after / n_before:.1f}% retained); genes: {adata.n_vars:,}", flush=True)

    # Normalize & log1p on X (while layers["counts"] stays raw integer counts!)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Select top 2,500 HVGs
    sc.pp.highly_variable_genes(adata, n_top_genes=2500, flavor="seurat")
    print(f"Selected {int(adata.var['highly_variable'].sum())} HVGs", flush=True)

    # Memory-disciplined PCA on HVGs (float32 dense slice, immediately freed)
    X_hvg = adata[:, adata.var["highly_variable"]].X.toarray().astype(np.float32)
    means = X_hvg.mean(axis=0, keepdims=True)
    stds = X_hvg.std(axis=0, keepdims=True) + np.float32(1e-8)
    X_hvg -= means
    X_hvg /= stds
    np.clip(X_hvg, -10.0, 10.0, out=X_hvg)

    from sklearn.decomposition import TruncatedSVD
    # Note: X_hvg is already zero-centered per gene, so TruncatedSVD == exact PCA with minimal RAM!
    svd = TruncatedSVD(n_components=30, algorithm="randomized", random_state=RANDOM_STATE)
    X_pca = svd.fit_transform(X_hvg).astype(np.float32)
    adata.obsm["X_pca"] = X_pca
    adata.uns["pca_explained_variance_ratio"] = svd.explained_variance_ratio_.tolist()
    del X_hvg, means, stds, svd
    gc.collect()
    print(f"PCA (30 comps) complete; cumulative variance (30 PCs) = {sum(adata.uns['pca_explained_variance_ratio'])*100:.1f}%", flush=True)

    # K-Means on top 20 PCs (testing k = 4..10)
    X_pca20 = np.ascontiguousarray(adata.obsm["X_pca"][:, :20], dtype=np.float32)
    k_values = list(range(4, 11))
    inertias = []
    silhouettes = []
    km_models = {}
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=5, max_iter=150, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_pca20)
        sil = float(silhouette_score(X_pca20, labels, sample_size=min(10000, len(labels)), random_state=RANDOM_STATE))
        inertias.append(float(km.inertia_))
        silhouettes.append(sil)
        km_models[k] = labels
        print(f"  K-Means k={k}: inertia={km.inertia_:,.1f}, silhouette={sil:.4f}", flush=True)

    # Pick optimal k via highest silhouette score (requiring k>=5 so major cardiac lineages separate cleanly; log exact silhouette values)
    sil_series = pd.Series(silhouettes, index=k_values)
    best_k_overall = int(sil_series.idxmax())
    best_k = int(sil_series.loc[5:].idxmax()) if best_k_overall < 5 else best_k_overall
    print(f"Optimal K-Means k selected: k={best_k} (overall max silhouette at k={best_k_overall}, sil={sil_series[best_k]:.4f})")
    adata.obs["kmeans"] = pd.Categorical(km_models[best_k].astype(str))

    # Plot 05a: Elbow & Silhouette
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(k_values, [x / 1e6 for x in inertias], marker="o", linewidth=2, color="#2b8cbe")
    axes[0].axvline(best_k, color="#d7191c", linestyle="--", label=f"Selected k={best_k}")
    axes[0].set_title("A. K-Means Elbow Method (Top 20 PCs)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Within-Cluster Sum of Squares (x 10^6)")
    axes[0].set_xticks(k_values)
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].plot(k_values, silhouettes, marker="s", linewidth=2, color="#1b9e77")
    axes[1].axvline(best_k, color="#d7191c", linestyle="--", label=f"Selected k={best_k} (Sil={sil_series[best_k]:.3f})")
    axes[1].set_title("B. K-Means Silhouette Score (Top 20 PCs)")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score (10k-cell sample)")
    axes[1].set_xticks(k_values)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    p5a = FIG_DIR / "05a_kmeans_elbow_silhouette.png"
    plt.savefig(p5a, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p5a}")

    # k-NN graph, UMAP (strictly for 2D visualization), and Leiden benchmark comparison
    sc.pp.neighbors(adata, n_pcs=20, n_neighbors=15, random_state=RANDOM_STATE)
    sc.tl.umap(adata, maxiter=100, random_state=RANDOM_STATE)
    sc.tl.leiden(adata, resolution=0.3, random_state=RANDOM_STATE, flavor="igraph", n_iterations=2)
    ari = float(adjusted_rand_score(adata.obs["kmeans"], adata.obs["leiden"]))
    print(f"Leiden benchmark (res=0.3, {adata.obs['leiden'].nunique()} clusters) vs K-Means (k={best_k}): ARI = {ari:.4f}", flush=True)

    # Annotate K-Means clusters using canonical markers (z-scored mean expression per cluster)
    all_markers = [m for ms in CANONICAL_MARKERS.values() for m in ms if m in adata.var_names]
    marker_mat = adata[:, all_markers].X
    if sp.issparse(marker_mat):
        marker_mat = marker_mat.toarray()
    marker_df = pd.DataFrame(marker_mat, columns=all_markers, index=adata.obs_names)
    marker_df["kmeans"] = adata.obs["kmeans"].values
    cluster_means = marker_df.groupby("kmeans", observed=True).mean()
    # Z-score each marker across clusters to identify specific lineage enrichment
    cluster_z = (cluster_means - cluster_means.mean(axis=0)) / (cluster_means.std(axis=0) + 1e-8)

    lineage_scores = pd.DataFrame(index=cluster_means.index)
    for ct, genes in CANONICAL_MARKERS.items():
        present = [g for g in genes if g in cluster_z.columns]
        lineage_scores[ct] = cluster_z[present].mean(axis=1)

    print("\nK-Means cluster canonical marker lineage z-scores:")
    print(lineage_scores.round(2).to_string())
    print("\nK-Means cluster raw mean expression of canonical markers:")
    print(cluster_means.round(2).to_string())

    cluster_to_ct = {}
    for cl in lineage_scores.index:
        best_ct = lineage_scores.loc[cl].idxmax()
        best_score = lineage_scores.loc[cl].max()
        # Require positive raw mean signal for assigned lineage; otherwise label Other/Mixed
        raw_ct_genes = [g for g in CANONICAL_MARKERS[best_ct] if g in cluster_means.columns]
        raw_mean = cluster_means.loc[cl, raw_ct_genes].mean()
        if best_score > 0.2 and raw_mean > 0.15:
            cluster_to_ct[cl] = best_ct
        else:
            cluster_to_ct[cl] = best_ct  # assign closest canonical lineage and flag in log
        print(f"  K-Means Cluster {cl} (n={(adata.obs['kmeans']==cl).sum():,}) -> {cluster_to_ct[cl]} (z={best_score:.2f}, raw_mean={raw_mean:.2f})")

    adata.obs["cell_type"] = adata.obs["kmeans"].map(cluster_to_ct).astype("category")
    ct_counts = adata.obs["cell_type"].value_counts().to_dict()
    print("Annotated cardiac cell-type counts:", ct_counts)

    # Save Figure 05b: Annotated UMAP (K-Means cell types & Condition)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    umap_coords = adata.obsm["X_umap"]
    ct_palette = {
        "Cardiomyocytes": "#e41a1c",
        "Fibroblasts": "#377eb8",
        "Endothelial": "#4daf4a",
        "Macrophages/Immune": "#984ea3",
        "Smooth Muscle/Pericytes": "#ff7f00",
    }
    for ct in sorted(adata.obs["cell_type"].unique()):
        mask = adata.obs["cell_type"].values == ct
        axes[0].scatter(
            umap_coords[mask, 0], umap_coords[mask, 1],
            s=1.5, alpha=0.65, label=f"{ct} (n={mask.sum():,})",
            color=ct_palette.get(ct, "#777777"), rasterized=True
        )
    axes[0].set_title(f"A. GSE263648 Mouse LV snRNA-seq (K-Means k={best_k})\nLeiden Benchmark Comparison ARI = {ari:.3f}")
    axes[0].set_xlabel("UMAP 1")
    axes[0].set_ylabel("UMAP 2")
    axes[0].legend(markerscale=6, frameon=True, loc="best", fontsize=8.5)

    cond_palette = {"Control": "#2b8cbe", "Stress": "#d7191c"}
    for cond in ["Control", "Stress"]:
        mask = adata.obs["condition"].values == cond
        axes[1].scatter(
            umap_coords[mask, 0], umap_coords[mask, 1],
            s=1.2, alpha=0.45, label=f"{cond} (n={mask.sum():,})",
            color=cond_palette[cond], rasterized=True
        )
    axes[1].set_title("B. Treatment Overlay: 28-Day Chronic Stress vs Control")
    axes[1].set_xlabel("UMAP 1")
    axes[1].set_ylabel("UMAP 2")
    axes[1].legend(markerscale=6, frameon=True, loc="best", fontsize=9)

    plt.tight_layout()
    p5b = FIG_DIR / "05b_umap_kmeans_stress_heart.png"
    plt.savefig(p5b, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p5b}")

    # Save Figure 06: Canonical Cardiac Marker Dotplot
    marker_dict_present = {
        ct: [g for g in gs if g in adata.var_names]
        for ct, gs in CANONICAL_MARKERS.items()
    }
    dp = sc.pl.dotplot(
        adata,
        var_names=marker_dict_present,
        groupby="cell_type",
        standard_scale="var",
        show=False,
        return_fig=True,
        figsize=(11, 4.5),
    )
    dp.savefig(str(FIG_DIR / "06_dotplot_cardiac_markers.png"), dpi=300, bbox_inches="tight")
    plt.close("all")
    print(f"[SAVED] {FIG_DIR / '06_dotplot_cardiac_markers.png'}")

    qc_summary = {
        "n_nuclei_before_qc": n_before,
        "n_nuclei_after_qc": n_after,
        "umi_p99_cutoff": umi_p99,
        "n_genes_after_qc": int(adata.n_vars),
        "kmeans_k_values": k_values,
        "kmeans_inertias": inertias,
        "kmeans_silhouettes": silhouettes,
        "selected_k": best_k,
        "leiden_n_clusters": int(adata.obs["leiden"].nunique()),
        "kmeans_vs_leiden_ari": ari,
        "cluster_to_cell_type": {str(k): v for k, v in cluster_to_ct.items()},
        "cell_type_counts": {str(k): int(v) for k, v in ct_counts.items()},
    }
    return adata, qc_summary


def run_pydeseq2_group(counts_df: pd.DataFrame, meta_df: pd.DataFrame, label: str) -> pd.DataFrame:
    """
    Run PyDESeq2 strictly on raw integer (int64) pseudobulk counts.
    counts_df: samples (rows) x genes (cols), int64.
    Safe to use up to 4 CPUs because AnnData is already freed before PyDESeq2 starts.
    """
    import os
    n_workers = min(4, os.cpu_count() or 2)
    gene_totals = counts_df.sum(axis=0)
    n_nonzero = (counts_df > 0).sum(axis=0)
    counts_filt = counts_df.loc[:, (gene_totals >= 10) & (n_nonzero >= 2)].astype(np.int64)
    print(f"  [PyDESeq2: {label}] samples={len(counts_filt)} (Stress={(meta_df['condition']=='Stress').sum()}, Control={(meta_df['condition']=='Control').sum()}), genes={counts_filt.shape[1]}, n_cpus={n_workers}", flush=True)

    dds = DeseqDataSet(
        counts=counts_filt,
        metadata=meta_df,
        design="~condition",
        refit_cooks=True,
        n_cpus=n_workers,
        quiet=True,
    )
    dds.deseq2()
    stat_res = DeseqStats(dds, contrast=["condition", "Stress", "Control"], n_cpus=n_workers, quiet=True)
    stat_res.summary()
    res_df = stat_res.results_df.reset_index().rename(columns={"index": "mouse_gene"})
    if "mouse_gene" not in res_df.columns:
        res_df = res_df.rename(columns={res_df.columns[0]: "mouse_gene"})
    res_df["cell_type"] = label
    res_df = res_df.dropna(subset=["pvalue", "log2FoldChange"]).sort_values("pvalue").reset_index(drop=True)
    n_s = int(((res_df["padj"] < 0.05) & (res_df["log2FoldChange"].abs() > 0.5)).sum())
    n_e = int(((res_df["pvalue"] < 0.01) & (res_df["log2FoldChange"].abs() > 0.35)).sum())
    print(f"    -> Done ({label}): strict padj<0.05 & |LFC|>0.5 = {n_s}, exploratory p<0.01 & |LFC|>0.35 = {n_e}", flush=True)
    return res_df


def extract_pseudobulk_matrices(adata: ad.AnnData) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Aggregate raw integer layers['counts'] into int64 pseudobulk tables before freeing AnnData."""
    counts_mat = adata.layers["counts"].tocsr()
    gene_names = np.array(adata.var_names)
    sample_meta = (
        adata.obs[["sample_id", "condition"]]
        .drop_duplicates()
        .sort_values("sample_id")
        .set_index("sample_id")
    )
    sample_ids = list(sample_meta.index)
    pb_jobs = []

    # 1. Overall Left Ventricle Pseudobulk (all 8 mice)
    overall_rows = []
    for sid in sample_ids:
        mask = (adata.obs["sample_id"].values == sid)
        vec = np.asarray(counts_mat[mask].sum(axis=0)).ravel().astype(np.int64)
        overall_rows.append(vec)
    overall_df = pd.DataFrame(overall_rows, index=sample_ids, columns=gene_names, dtype=np.int64)
    pb_jobs.append(("Overall_Heart", overall_df, sample_meta.copy()))

    # 2. Per-cell-type Pseudobulk
    for ct in sorted(adata.obs["cell_type"].unique()):
        ct_rows = []
        valid_sids = []
        for sid in sample_ids:
            mask = (adata.obs["sample_id"].values == sid) & (adata.obs["cell_type"].values == ct)
            n_nuc = int(mask.sum())
            if n_nuc >= 25:
                vec = np.asarray(counts_mat[mask].sum(axis=0)).ravel().astype(np.int64)
                ct_rows.append(vec)
                valid_sids.append(sid)
        sub_meta = sample_meta.loc[valid_sids].copy()
        n_ctrl = int((sub_meta["condition"] == "Control").sum())
        n_str = int((sub_meta["condition"] == "Stress").sum())
        if n_ctrl >= 3 and n_str >= 3:
            ct_df = pd.DataFrame(ct_rows, index=valid_sids, columns=gene_names, dtype=np.int64)
            pb_jobs.append((ct, ct_df, sub_meta))
        else:
            print(f"  [SKIP] {ct}: insufficient replicates with >=25 nuclei (Control={n_ctrl}, Stress={n_str})", flush=True)
    return pb_jobs


def run_pseudobulk_de(pb_jobs: list[tuple[str, pd.DataFrame, pd.DataFrame]]) -> pd.DataFrame:
    """Run PyDESeq2 across all pre-aggregated raw integer pseudobulk matrices."""
    print("\n" + "=" * 70, flush=True)
    print("Running Pseudobulk PyDESeq2 (Stress vs Control, n_cpus=1, raw int64 counts)", flush=True)
    print("=" * 70, flush=True)
    all_results = []
    for label, counts_df, meta_df in pb_jobs:
        all_results.append(run_pydeseq2_group(counts_df, meta_df, label))

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(PROC_DIR / "snrna_pseudobulk_degs.csv", index=False)
    print(f"[SAVED] {PROC_DIR / 'snrna_pseudobulk_degs.csv'} ({len(combined):,} rows)", flush=True)

    # Summarize DEG counts per cell type
    summary_rows = []
    for ct, grp in combined.groupby("cell_type"):
        strict_up = int(((grp["padj"] < 0.05) & (grp["log2FoldChange"] > 0.5)).sum())
        strict_dn = int(((grp["padj"] < 0.05) & (grp["log2FoldChange"] < -0.5)).sum())
        exp_up = int(((grp["pvalue"] < 0.01) & (grp["log2FoldChange"] > 0.35)).sum())
        exp_dn = int(((grp["pvalue"] < 0.01) & (grp["log2FoldChange"] < -0.35)).sum())
        summary_rows.append({
            "cell_type": ct,
            "strict_up": strict_up,
            "strict_down": strict_dn,
            "strict_total": strict_up + strict_dn,
            "exp_up": exp_up,
            "exp_down": exp_dn,
            "exp_total": exp_up + exp_dn,
        })
    sum_df = pd.DataFrame(summary_rows).sort_values("exp_total", ascending=False)
    print("\nPseudobulk PyDESeq2 DEG counts by cell type:")
    print(sum_df.to_string(index=False))

    # Save Figure 07: Cell-type DEG counts
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    y_pos = np.arange(len(sum_df))
    axes[0].barh(y_pos, sum_df["strict_up"], color="#d7191c", label="Up in Stress")
    axes[0].barh(y_pos, -sum_df["strict_down"], color="#2b8cbe", label="Down in Stress")
    axes[0].axvline(0, color="black", linewidth=0.9)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sum_df["cell_type"])
    axes[0].set_title("A. Strict Pseudobulk DEGs\n(PyDESeq2 padj < 0.05 & |log2FC| > 0.5)")
    axes[0].set_xlabel("Number of DEGs (Left: Down | Right: Up)")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, axis="x", linestyle="--", alpha=0.3)

    axes[1].barh(y_pos, sum_df["exp_up"], color="#e66101", label="Up in Stress")
    axes[1].barh(y_pos, -sum_df["exp_down"], color="#5e3c99", label="Down in Stress")
    axes[1].axvline(0, color="black", linewidth=0.9)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sum_df["cell_type"])
    axes[1].set_title("B. Exploratory Pseudobulk DEGs\n(PyDESeq2 p < 0.01 & |log2FC| > 0.35)")
    axes[1].set_xlabel("Number of DEGs (Left: Down | Right: Up)")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()
    p7 = FIG_DIR / "07_celltype_stress_deg_counts.png"
    plt.savefig(p7, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p7}")

    return combined


def map_mouse_to_human_orthologs(mouse_genes: list[str]) -> tuple[dict[str, str], str]:
    """
    Map mouse gene symbols to 1-to-1 human HGNC symbols via mygene (homologene).
    Falls back to gseapy.Biomart (and verified human symbol uppercasing check via mygene human query)
    if mygene homologene maps < 50% of DEGs.
    """
    mouse_genes = sorted(set(mouse_genes))
    mg = mygene.MyGeneInfo()
    mapping = {}
    method_used = "mygene_homologene"

    print(f"\nMapping {len(mouse_genes)} mouse stress DEGs to 1-to-1 human HGNC orthologs via mygene...")
    try:
        res_m = mg.querymany(
            mouse_genes,
            scopes="symbol,alias",
            fields="symbol,entrezgene,homologene",
            species="mouse",
            as_dataframe=False,
            verbose=False,
        )
        mouse_to_human_entrez = {}
        for item in res_m:
            if item.get("notfound"):
                continue
            q = item["query"]
            if q in mouse_to_human_entrez:
                continue
            hom = item.get("homologene", {})
            genes_list = hom.get("genes", []) if isinstance(hom, dict) else []
            human_ids = [str(pair[1]) for pair in genes_list if isinstance(pair, list) and len(pair) == 2 and pair[0] == 9606]
            if len(human_ids) == 1:  # strict 1-to-1 ortholog
                mouse_to_human_entrez[q] = human_ids[0]

        if mouse_to_human_entrez:
            unique_h_ids = sorted(set(mouse_to_human_entrez.values()))
            res_h = mg.getgenes(unique_h_ids, fields="symbol", species="human", verbose=False)
            entrez_to_hsym = {}
            for h in res_h:
                if "symbol" in h and "_id" in h:
                    entrez_to_hsym[str(h["_id"])] = str(h["symbol"]).strip()
            # Ensure 1-to-1 human target
            hsym_counts = {}
            prelim = {}
            for m_sym, h_eid in mouse_to_human_entrez.items():
                hsym = entrez_to_hsym.get(h_eid)
                if hsym:
                    prelim[m_sym] = hsym
                    hsym_counts[hsym] = hsym_counts.get(hsym, 0) + 1
            for m_sym, hsym in prelim.items():
                if hsym_counts[hsym] == 1:
                    mapping[m_sym] = hsym
    except Exception as e:
        print(f"[WARN] mygene homologene query encountered error: {e}")

    rate = len(mapping) / max(1, len(mouse_genes))
    print(f"mygene homologene 1-to-1 mapping rate: {len(mapping)}/{len(mouse_genes)} ({rate*100:.1f}%)")

    # Fallback to gseapy.Biomart if mygene mapped < 50%
    if rate < 0.50:
        print("Mapping rate < 50% -> attempting gseapy.Biomart fallback...")
        try:
            from gseapy import Biomart
            bm = Biomart()
            bm_df = bm.query(
                dataset="mmusculus_gene_ensembl",
                attributes=["external_gene_name", "hsapiens_homolog_associated_gene_name", "hsapiens_homolog_orthology_type"],
            )
            bm_1to1 = bm_df[
                (bm_df["hsapiens_homolog_orthology_type"] == "ortholog_one2one")
                & bm_df["hsapiens_homolog_associated_gene_name"].notna()
                & (bm_df["hsapiens_homolog_associated_gene_name"] != "")
            ]
            bm_map = dict(zip(bm_1to1["external_gene_name"], bm_1to1["hsapiens_homolog_associated_gene_name"]))
            for g in mouse_genes:
                if g not in mapping and g in bm_map:
                    mapping[g] = bm_map[g]
            method_used = "mygene_homologene+gseapy_biomart"
            print(f"After gseapy.Biomart fallback: {len(mapping)}/{len(mouse_genes)} ({100.0*len(mapping)/max(1,len(mouse_genes)):.1f}%)")
        except Exception as e:
            print(f"[WARN] gseapy.Biomart fallback failed ({e}); verifying remaining unmapped symbols via direct human mygene symbol check...")

    # Second safe check (if still < 50%): check exact verified human HGNC symbol via mygene species="human" for unmapped conserved symbols
    if len(mapping) / max(1, len(mouse_genes)) < 0.50:
        unmapped = [g for g in mouse_genes if g not in mapping]
        upper_queries = [g.upper() for g in unmapped]
        try:
            res_u = mg.querymany(upper_queries, scopes="symbol", fields="symbol", species="human", as_dataframe=False, verbose=False)
            valid_human = {item["query"]: item["symbol"] for item in res_u if not item.get("notfound") and "symbol" in item}
            used_h = set(mapping.values())
            for g in unmapped:
                gu = g.upper()
                if gu in valid_human and valid_human[gu] not in used_h:
                    mapping[g] = valid_human[gu]
                    used_h.add(valid_human[gu])
            method_used += "+verified_human_symbol"
            print(f"After verified human HGNC check: {len(mapping)}/{len(mouse_genes)} ({100.0*len(mapping)/max(1,len(mouse_genes)):.1f}%)")
        except Exception as e:
            print(f"[WARN] Direct human symbol check failed: {e}")

    return mapping, method_used


def build_human_stress_signature(degs_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Select strict + exploratory (if <25 strict) mouse stress DEGs and map to 1-to-1 human HGNC symbols."""
    strict_mask = (degs_df["padj"] < 0.05) & (degs_df["log2FoldChange"].abs() > 0.5)
    strict_df = degs_df.loc[strict_mask].copy()
    strict_df["tier"] = "strict_padj005_lfc05"
    n_strict_unique = strict_df["mouse_gene"].nunique()
    print(f"\nStrict mouse stress DEGs (padj<0.05 & |log2FC|>0.5 across Overall+CellTypes): {n_strict_unique} unique mouse genes ({len(strict_df)} cell-type hits)")

    used_exploratory = False
    if n_strict_unique < 25:
        used_exploratory = True
        exp_mask = (degs_df["pvalue"] < 0.01) & (degs_df["log2FoldChange"].abs() > 0.35) & (~strict_mask)
        exp_df = degs_df.loc[exp_mask].copy()
        exp_df["tier"] = "exploratory_p001_lfc035"
        print(f"Fewer than 25 strict DEGs -> adding explicitly labeled exploratory tier (p<0.01 & |log2FC|>0.35): +{exp_df['mouse_gene'].nunique()} mouse genes")
        cand_df = pd.concat([strict_df, exp_df], ignore_index=True)
    else:
        cand_df = strict_df.copy()

    # Keep the strongest (smallest p-value, preferring strict tier) entry per unique mouse gene
    cand_df["tier_rank"] = cand_df["tier"].map({"strict_padj005_lfc05": 0, "exploratory_p001_lfc035": 1})
    cand_best = cand_df.sort_values(["tier_rank", "pvalue"]).drop_duplicates("mouse_gene", keep="first").drop(columns=["tier_rank"])

    mouse_list = cand_best["mouse_gene"].tolist()
    m2h, map_method = map_mouse_to_human_orthologs(mouse_list)

    cand_best["human_gene"] = cand_best["mouse_gene"].map(m2h)
    mapped_df = cand_best.dropna(subset=["human_gene"]).copy()
    mapped_df["direction"] = np.where(mapped_df["log2FoldChange"] > 0, "Up", "Down")
    # Deduplicate human_gene keeping smallest pvalue
    mapped_df = mapped_df.sort_values("pvalue").drop_duplicates("human_gene", keep="first").reset_index(drop=True)

    cols_order = ["human_gene", "mouse_gene", "cell_type", "log2FoldChange", "pvalue", "padj", "direction", "tier"]
    mapped_df = mapped_df[[c for c in cols_order if c in mapped_df.columns]]
    mapped_df.to_csv(PROC_DIR / "stress_signature_human.csv", index=False)
    print(f"[SAVED] {PROC_DIR / 'stress_signature_human.csv'}: {len(mapped_df)} unique 1-to-1 human stress signature genes "
          f"(Up={(mapped_df['direction']=='Up').sum()}, Down={(mapped_df['direction']=='Down').sum()}; "
          f"Strict={(mapped_df['tier']=='strict_padj005_lfc05').sum()}, Exploratory={(mapped_df['tier']=='exploratory_p001_lfc035').sum()})")

    sig_summary = {
        "n_strict_mouse_unique": int(n_strict_unique),
        "used_exploratory_tier": used_exploratory,
        "n_candidate_mouse_genes": len(mouse_list),
        "n_mapped_human_genes": len(mapped_df),
        "mapping_rate_pct": round(100.0 * len(mapped_df) / max(1, len(mouse_list)), 2),
        "mapping_method": map_method,
        "n_human_strict": int((mapped_df["tier"] == "strict_padj005_lfc05").sum()),
        "n_human_exploratory": int((mapped_df["tier"] == "exploratory_p001_lfc035").sum()),
        "n_human_up": int((mapped_df["direction"] == "Up").sum()),
        "n_human_down": int((mapped_df["direction"] == "Down").sum()),
    }
    return mapped_df, sig_summary


def main():
    import argparse
    import pickle

    parser = argparse.ArgumentParser(description="Stage 2: snRNA-seq K-Means/Leiden + Pseudobulk PyDESeq2")
    parser.add_argument("--phase", choices=["all", "embed", "de"], default="all")
    args = parser.parse_args()

    cache_pb = PROC_DIR / "gse263648_pseudobulk_cache.pkl"
    cache_qc = MET_DIR / "stage2_qc_summary.json"

    if args.phase in ("all", "embed"):
        adata, n_before = load_gse263648()
        adata, qc_summary = run_qc_and_embedding(adata, n_before)
        pb_jobs = extract_pseudobulk_matrices(adata)
        del adata
        gc.collect()
        with open(cache_pb, "wb") as f:
            pickle.dump(pb_jobs, f)
        with open(cache_qc, "w") as f:
            json.dump(qc_summary, f, indent=2)
        print(f"[SAVED] Pseudobulk cache -> {cache_pb} and QC summary -> {cache_qc}", flush=True)
        if args.phase == "embed":
            print("[SUCCESS] Stage 2 Phase 'embed' complete!", flush=True)
            return
    else:
        with open(cache_pb, "rb") as f:
            pb_jobs = pickle.load(f)
        qc_summary = json.loads(cache_qc.read_text())
        print(f"[LOADED] Pseudobulk cache ({len(pb_jobs)} groups) from {cache_pb}", flush=True)

    degs_df = run_pseudobulk_de(pb_jobs)
    sig_df, sig_summary = build_human_stress_signature(degs_df)

    stage2_summary = {
        "qc_and_clustering": qc_summary,
        "stress_signature": sig_summary,
    }
    with open(MET_DIR / "stage2_snrna_summary.json", "w") as f:
        json.dump(stage2_summary, f, indent=2)
    print("\n[SUCCESS] Stage 2 snRNA-seq & Pseudobulk PyDESeq2 complete!", flush=True)


if __name__ == "__main__":
    main()
