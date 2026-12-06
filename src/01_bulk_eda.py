#!/usr/bin/env python3
"""
Stage 1: Bulk Transcriptomics Preprocessing & Exploratory Data Analysis (EDA)
- GSE116250: Human LV Bulk RNA-seq RPKM (n=64: 14 NF, 37 DCM, 13 ICM)
- GSE29540:  Human Peripheral Blood Post-Cardiac Arrest Microarray (GPL13218;
             140 dye-swap arrays from 35 unique patients: 21 CPC 1-2 vs 14 CPC 3-5)
- GSE92696:  External Validation Post-Cardiac Arrest Blood Microarray (GPL10558;
             n=22 patients: 10 CPC 1 vs 12 CPC 4-5)
"""

import json
import re
from pathlib import Path

import GEOparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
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


def welch_deg(expr_df: pd.DataFrame, group1_cols: list, group0_cols: list) -> pd.DataFrame:
    """
    Vectorized/safe Welch's t-test + Benjamini-Hochberg FDR across genes.
    expr_df: genes (rows) x samples (cols) on log2 scale.
    Returns log2FC = mean(group1) - mean(group0), t_stat, pval, padj.
    """
    rows = []
    for gene, row in expr_df.iterrows():
        v1 = row[group1_cols].dropna().values.astype(float)
        v0 = row[group0_cols].dropna().values.astype(float)
        if len(v1) < 3 or len(v0) < 3:
            continue
        m1, m0 = np.mean(v1), np.mean(v0)
        lfc = m1 - m0
        t_stat, pval = stats.ttest_ind(v1, v0, equal_var=False)
        if np.isnan(pval):
            continue
        rows.append({
            "gene": gene,
            "mean_case": m1,
            "mean_ctrl": m0,
            "log2FC": lfc,
            "t_stat": t_stat,
            "pval": pval,
            "n_case": len(v1),
            "n_ctrl": len(v0),
        })
    res = pd.DataFrame(rows)
    _, padj, _, _ = multipletests(res["pval"].values, method="fdr_bh")
    res["padj"] = padj
    res = res.sort_values("pval").reset_index(drop=True)
    return res


def process_gse116250() -> dict:
    print("\n" + "=" * 70)
    print("Processing GSE116250 (Human Left Ventricle Bulk RNA-seq RPKM)")
    print("=" * 70)
    df = pd.read_csv(RAW_DIR / "GSE116250_rpkm.txt.gz", sep="\t")
    df.columns = [c.strip() for c in df.columns]
    sample_cols = list(df.columns[2:])
    n_raw_genes = len(df)

    # Parse conditions from column names (verified against GEO metadata)
    meta_rows = []
    for s in sample_cols:
        if s.startswith("NF"):
            cond = "NF"
        elif s.startswith("ICM"):
            cond = "ICM"
        elif s.startswith("DCM"):
            cond = "DCM"
        else:
            raise ValueError(f"Unrecognized GSE116250 sample prefix: {s}")
        meta_rows.append({"sample_id": s, "condition": cond})
    meta = pd.DataFrame(meta_rows)
    print("Condition counts:", meta["condition"].value_counts().to_dict())

    # Replace any values >= 1e8 (specifically the known 999999999 invalid entries) with NaN
    expr_raw = df[sample_cols].astype(float).copy()
    n_sentinels = int((expr_raw >= 1e8).sum().sum())
    expr_raw = expr_raw.mask(expr_raw >= 1e8, np.nan)

    # Collapse duplicate Ensembl IDs by mean (log exact counts)
    df_work = pd.concat([df[["Gene", "Common_name"]].copy(), expr_raw], axis=1)
    df_work["Gene"] = df_work["Gene"].astype(str).str.strip()
    df_work["Common_name"] = df_work["Common_name"].astype(str).str.strip()
    n_dup_ensembl = int(df_work["Gene"].duplicated().sum())
    if n_dup_ensembl > 0:
        gene_to_sym = df_work.drop_duplicates("Gene").set_index("Gene")["Common_name"]
        df_num = df_work.groupby("Gene")[sample_cols].mean()
        df_work = df_num.reset_index()
        df_work["Common_name"] = df_work["Gene"].map(gene_to_sym)
    print(f"Replaced {n_sentinels} invalid RPKM >= 1e8 sentinel cells; collapsed {n_dup_ensembl} duplicate Ensembl IDs (unique Ensembl IDs: {len(df_work)})")

    # Map Ensembl IDs to HGNC gene symbols via Common_name and log exact mapping count
    valid_sym_mask = df_work["Common_name"].map(is_clean_hgnc)
    n_mapped_hgnc = int(valid_sym_mask.sum())
    print(f"Ensembl -> clean HGNC symbol mapped: {n_mapped_hgnc} / {len(df_work)} ({100.0 * n_mapped_hgnc / len(df_work):.1f}%)")
    df_mapped = df_work.loc[valid_sym_mask].copy()

    # Keep only finite genes (no NaN/Inf from sentinel removal) before log2(RPKM + 1)
    finite_mask = np.isfinite(df_mapped[sample_cols].values).all(axis=1)
    dropped_nonfinite_genes = df_mapped.loc[~finite_mask, "Common_name"].tolist()
    df_finite = df_mapped.loc[finite_mask].copy()
    print(f"Finite genes retained before log2(RPKM + 1): {len(df_finite)} (dropped {len(dropped_nonfinite_genes)} genes containing >=1e8 sentinels)")

    expr_clean = df_finite.set_index("Common_name")[sample_cols]

    # Filter genes with mean RPKM >= 1.0
    mean_rpkm = expr_clean.mean(axis=1)
    expr_filt = expr_clean.loc[mean_rpkm >= 1.0].copy()
    print(f"After mean RPKM >= 1.0 filter: {len(expr_filt)} / {len(expr_clean)} finite genes retained")

    # Collapse duplicate HGNC Common_name symbols by keeping highest mean RPKM
    expr_filt["_mean"] = expr_filt.mean(axis=1)
    expr_filt = expr_filt.sort_values("_mean", ascending=False)
    expr_filt = expr_filt[~expr_filt.index.duplicated(keep="first")].drop(columns=["_mean"])
    expr_filt.index.name = "gene"
    print(f"Unique human HGNC genes after duplicate collapse: {len(expr_filt)}")

    # Apply log2(RPKM + 1)
    expr_log2 = np.log2(expr_filt + 1.0)

    # Save cleaned expression & metadata
    expr_log2.to_csv(PROC_DIR / "gse116250_log2rpkm.csv")
    meta.to_csv(PROC_DIR / "gse116250_meta.csv", index=False)

    # Welch's t-test + BH-FDR: ICM vs NF and DCM vs NF
    nf_cols = meta.loc[meta["condition"] == "NF", "sample_id"].tolist()
    icm_cols = meta.loc[meta["condition"] == "ICM", "sample_id"].tolist()
    dcm_cols = meta.loc[meta["condition"] == "DCM", "sample_id"].tolist()

    deg_icm = welch_deg(expr_log2, icm_cols, nf_cols)
    deg_dcm = welch_deg(expr_log2, dcm_cols, nf_cols)
    deg_icm.to_csv(PROC_DIR / "gse116250_deg_icm_vs_nf.csv", index=False)
    deg_dcm.to_csv(PROC_DIR / "gse116250_deg_dcm_vs_nf.csv", index=False)

    n_icm_sig = int(((deg_icm["padj"] < 0.05) & (deg_icm["log2FC"].abs() > 0.5)).sum())
    n_dcm_sig = int(((deg_dcm["padj"] < 0.05) & (deg_dcm["log2FC"].abs() > 0.5)).sum())
    print(f"GSE116250 ICM vs NF DEGs (padj<0.05 & |log2FC|>0.5): {n_icm_sig} (padj<0.05 any FC: {(deg_icm['padj']<0.05).sum()})")
    print(f"GSE116250 DCM vs NF DEGs (padj<0.05 & |log2FC|>0.5): {n_dcm_sig} (padj<0.05 any FC: {(deg_dcm['padj']<0.05).sum()})")
    print("Top 5 ICM vs NF DEGs:", deg_icm.head(5)[["gene", "log2FC", "padj"]].to_dict(orient="records"))

    return {
        "expr": expr_log2,
        "meta": meta,
        "deg_icm": deg_icm,
        "deg_dcm": deg_dcm,
        "summary": {
            "n_samples": len(meta),
            "conditions": meta["condition"].value_counts().to_dict(),
            "n_raw_genes": n_raw_genes,
            "n_dup_ensembl_collapsed": n_dup_ensembl,
            "n_mapped_hgnc": n_mapped_hgnc,
            "n_sentinel_cells_replaced": n_sentinels,
            "n_dropped_nonfinite_genes": len(dropped_nonfinite_genes),
            "dropped_nonfinite_genes_sample": dropped_nonfinite_genes[:20],
            "n_final_genes": len(expr_log2),
            "icm_vs_nf_padj005": int((deg_icm["padj"] < 0.05).sum()),
            "icm_vs_nf_padj005_lfc05": n_icm_sig,
            "dcm_vs_nf_padj005": int((deg_dcm["padj"] < 0.05).sum()),
            "dcm_vs_nf_padj005_lfc05": n_dcm_sig,
        },
    }


def is_clean_hgnc(sym: str) -> bool:
    """Filter out unmapped accession-based identifiers like AK055124_2149 or NM_000725_1278."""
    if not isinstance(sym, str):
        return False
    s = sym.strip()
    if not s or s.lower() in {"nan", "na", "none", "---", "control"}:
        return False
    # Exclude probe IDs with underscores/spaces/semicolons/slashes (e.g. AK055124_2149, NM_000725_1278)
    if any(ch in s for ch in ["_", ";", "/", " ", ","]):
        return False
    # Valid HGNC symbols are alphanumeric with optional hyphens (e.g., HLA-DRA, MT-CO1)
    return bool(re.match(r"^[A-Za-z][A-Za-z0-9\-]{1,20}$", s))


def process_gse29540() -> dict:
    print("\n" + "=" * 70)
    print("Processing GSE29540 (Human Post-Cardiac Arrest Blood Microarray GPL13218)")
    print("=" * 70)
    gse = GEOparse.get_GEO(filepath=str(RAW_DIR / "GSE29540_family.soft.gz"), silent=True)
    gpl_id = list(gse.gpls.keys())[0]
    gpl = gse.gpls[gpl_id].table.copy()
    print(f"Platform: {gpl_id}, annotation rows: {len(gpl)}")

    # Parse sample metadata across both ch1 and ch2 (dye-swap design)
    meta_rows = []
    for gsm_id, gsm in gse.gsms.items():
        m = gsm.metadata
        ch1 = m.get("characteristics_ch1", [])
        ch2 = m.get("characteristics_ch2", [])
        ch1_str = " | ".join(ch1)
        if "cpc:" in ch1_str.lower():
            channel = "ch1"
            patient_id = m.get("source_name_ch1", [""])[0].strip()
            cpc_val = [int(c.split(":", 1)[1].strip()) for c in ch1 if c.lower().startswith("cpc:")][0]
        else:
            channel = "ch2"
            patient_id = m.get("source_name_ch2", [""])[0].strip()
            cpc_val = [int(c.split(":", 1)[1].strip()) for c in ch2 if c.lower().startswith("cpc:")][0]
        y_poor = 1 if cpc_val >= 3 else 0  # y=0: CPC 1-2 (Good), y=1: CPC 3-5 (Poor)
        meta_rows.append({
            "gsm": gsm_id,
            "patient_id": patient_id,
            "channel": channel,
            "cpc": cpc_val,
            "outcome": "Poor (CPC 3-5)" if y_poor == 1 else "Good (CPC 1-2)",
            "y_poor": y_poor,
        })
    slides_meta = pd.DataFrame(meta_rows)

    # Pivot expression matrix (VALUE = Lowess-normalized log2 ratio Patient/Ref)
    piv = gse.pivot_samples("VALUE").apply(pd.to_numeric, errors="coerce")
    piv = piv[slides_meta["gsm"].tolist()]
    n_raw_probes = len(piv)

    # Programmatic scale check: apply log2 only if on linear scale (p99 > 50)
    raw_vals = piv.values.flatten()
    raw_vals = raw_vals[~np.isnan(raw_vals)]
    p99_295 = float(np.percentile(raw_vals, 99))
    if p99_295 > 50.0:
        print(f"GSE29540 p99={p99_295:.2f} > 50 -> applying log2(x + 1)")
        piv = np.log2(np.clip(piv, 0, None) + 1.0)
    else:
        print(f"GSE29540 p99={p99_295:.2f} <= 50 -> already log2-scale (Lowess log2 ratio); no log2 transform applied")

    # Filter probes with <= 20% missing across the 140 arrays
    probe_nan_frac = piv.isna().mean(axis=1)
    piv_filt = piv.loc[probe_nan_frac <= 0.20].copy()
    print(f"Probes passing <=20% missingness filter: {len(piv_filt)} / {n_raw_probes}")

    # Map ID_REF -> Gene_Symbol
    id_to_sym = gpl.set_index("ID")["Gene_Symbol"].astype(str).str.strip().to_dict()
    piv_filt.index = piv_filt.index.map(lambda x: id_to_sym.get(x, ""))
    clean_mask = np.asarray(piv_filt.index.map(is_clean_hgnc), dtype=bool)
    piv_clean = piv_filt.loc[clean_mask].copy()
    print(f"Probes mapped to clean HGNC gene symbols: {len(piv_clean)} (dropped {int((~clean_mask).sum())} unmapped/accession probes)")

    # Collapse duplicate probes per gene by highest variance across arrays
    piv_clean["_var"] = piv_clean.var(axis=1, skipna=True)
    piv_clean = piv_clean.sort_values("_var", ascending=False)
    slides_expr = piv_clean[~piv_clean.index.duplicated(keep="first")].drop(columns=["_var"])
    slides_expr.index.name = "gene"
    print(f"Unique HGNC genes in GSE29540: {len(slides_expr)} x {slides_expr.shape[1]} arrays")

    # Verify log2 ratio scale
    vals = slides_expr.values.flatten()
    vals_nonan = vals[~np.isnan(vals)]
    print(f"GSE29540 log2 ratio stats: min={vals_nonan.min():.3f}, median={np.median(vals_nonan):.3f}, max={vals_nonan.max():.3f}, missing={np.isnan(vals).mean()*100:.2f}%")

    # Collapse 4 technical dye-swap slides per patient -> 35 independent biological patients
    pat_meta = (
        slides_meta.groupby("patient_id", as_index=False)
        .agg(cpc=("cpc", "first"), outcome=("outcome", "first"), y_poor=("y_poor", "first"), n_slides=("gsm", "count"))
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    pat_expr_dict = {}
    for pid, grp in slides_meta.groupby("patient_id"):
        pat_expr_dict[pid] = slides_expr[grp["gsm"].tolist()].mean(axis=1, skipna=True)
    pat_expr = pd.DataFrame(pat_expr_dict)[pat_meta["patient_id"].tolist()]
    pat_expr.index.name = "gene"
    pat_missing_pct = float(pat_expr.isna().mean().mean() * 100)
    print(f"Collapsed to {len(pat_meta)} independent patients (Good CPC 1-2: {(pat_meta['y_poor']==0).sum()}, Poor CPC 3-5: {(pat_meta['y_poor']==1).sum()}); patient-level missingness: {pat_missing_pct:.2f}%")

    # Save both slide-level (for grouped CV) and patient-level (for DE & hypothesis testing)
    slides_expr.to_csv(PROC_DIR / "gse29540_slides_expr.csv")
    slides_meta.to_csv(PROC_DIR / "gse29540_slides_meta.csv", index=False)
    pat_expr.to_csv(PROC_DIR / "gse29540_patients_expr.csv")
    pat_meta.to_csv(PROC_DIR / "gse29540_patients_meta.csv", index=False)

    # Differential expression on 35 independent patients (Poor CPC 3-5 vs Good CPC 1-2)
    poor_ids = pat_meta.loc[pat_meta["y_poor"] == 1, "patient_id"].tolist()
    good_ids = pat_meta.loc[pat_meta["y_poor"] == 0, "patient_id"].tolist()
    deg_pat = welch_deg(pat_expr, poor_ids, good_ids)
    deg_pat.to_csv(PROC_DIR / "gse29540_deg_poor_vs_good.csv", index=False)

    n_fdr05 = int((deg_pat["padj"] < 0.05).sum())
    n_p05 = int((deg_pat["pval"] < 0.05).sum())
    n_p05_lfc03 = int(((deg_pat["pval"] < 0.05) & (deg_pat["log2FC"].abs() > 0.3)).sum())
    print(f"GSE29540 (n=35 patients) Poor vs Good DEGs: padj<0.05 = {n_fdr05}, nominal p<0.05 = {n_p05}, p<0.05 & |log2FC|>0.3 = {n_p05_lfc03}")
    print("Top 5 GSE29540 DEGs:", deg_pat.head(5)[["gene", "log2FC", "pval", "padj"]].to_dict(orient="records"))

    return {
        "slides_expr": slides_expr,
        "slides_meta": slides_meta,
        "pat_expr": pat_expr,
        "pat_meta": pat_meta,
        "deg": deg_pat,
        "summary": {
            "platform": gpl_id,
            "n_arrays": len(slides_meta),
            "n_unique_patients": len(pat_meta),
            "patient_cpc_counts": pat_meta["cpc"].value_counts().sort_index().to_dict(),
            "n_good_patients": int((pat_meta["y_poor"] == 0).sum()),
            "n_poor_patients": int((pat_meta["y_poor"] == 1).sum()),
            "n_raw_probes": n_raw_probes,
            "p99_raw": p99_295,
            "n_probes_after_missing_filter": len(piv_filt),
            "n_unique_hgnc_genes": len(slides_expr),
            "slide_missing_pct": float(np.isnan(vals).mean() * 100),
            "patient_missing_pct": pat_missing_pct,
            "deg_padj005": n_fdr05,
            "deg_pval005": n_p05,
            "deg_pval005_lfc03": n_p05_lfc03,
        },
    }


def process_gse92696() -> dict:
    print("\n" + "=" * 70)
    print("Processing GSE92696 (External Validation Cohort, GPL10558)")
    print("=" * 70)
    soft_path = RAW_DIR / "GSE92696_family.soft.gz"
    if not soft_path.exists():
        print("[SKIP] GSE92696 not present.")
        return {}
    gse = GEOparse.get_GEO(filepath=str(soft_path), silent=True)
    gpl_id = list(gse.gpls.keys())[0]
    gpl = gse.gpls[gpl_id].table.copy()

    meta_rows = []
    for gsm_id, gsm in gse.gsms.items():
        chars = gsm.metadata.get("characteristics_ch1", [])
        cpc_str = [c.split(":", 1)[1].strip() for c in chars if "cerebral performance" in c.lower() or "cpc" in c.lower()][0]
        cpc_num = int(re.search(r"(\d+)", cpc_str).group(1))
        y_poor = 1 if cpc_num >= 3 else 0
        meta_rows.append({
            "gsm": gsm_id,
            "cpc": cpc_num,
            "outcome": "Poor (CPC 3-5)" if y_poor == 1 else "Good (CPC 1-2)",
            "y_poor": y_poor,
        })
    meta = pd.DataFrame(meta_rows)

    piv = gse.pivot_samples("VALUE").apply(pd.to_numeric, errors="coerce")[meta["gsm"].tolist()]
    p99_926 = float(np.nanpercentile(piv.values.flatten(), 99))
    if p99_926 > 50.0:
        print(f"GSE92696 p99={p99_926:.2f} > 50 -> applying log2(x + 1)")
        piv = np.log2(np.clip(piv, 0, None) + 1.0)
    else:
        print(f"GSE92696 p99={p99_926:.2f} <= 50 -> already log2-scale; no log2 transform applied")

    id_to_sym = gpl.set_index("ID")["Symbol"].astype(str).str.strip().to_dict()
    piv.index = piv.index.map(lambda x: id_to_sym.get(x, ""))
    piv = piv.loc[piv.index.map(is_clean_hgnc)].copy()
    piv["_var"] = piv.var(axis=1, skipna=True)
    expr = piv.sort_values("_var", ascending=False)
    expr = expr[~expr.index.duplicated(keep="first")].drop(columns=["_var"])
    expr.index.name = "gene"

    expr.to_csv(PROC_DIR / "gse92696_expr.csv")
    meta.to_csv(PROC_DIR / "gse92696_meta.csv", index=False)
    print(f"GSE92696 cleaned: {expr.shape[0]} unique HGNC genes x {expr.shape[1]} patients (Good: {(meta['y_poor']==0).sum()}, Poor: {(meta['y_poor']==1).sum()})")
    return {
        "n_patients": len(meta),
        "n_genes": len(expr),
        "p99_raw": p99_926,
        "cpc_counts": meta["cpc"].value_counts().sort_index().to_dict(),
    }


def plot_pca_cohorts(res116: dict, res295: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Panel A: GSE116250
    X1 = res116["expr"].T.values
    X1_imp = SimpleImputer(strategy="median").fit_transform(X1)
    X1_sc = StandardScaler().fit_transform(X1_imp)
    pca1 = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs1 = pca1.fit_transform(X1_sc)
    m1 = res116["meta"]
    palette1 = {"NF": "#2b8cbe", "DCM": "#fdae61", "ICM": "#d7191c"}
    for cond in ["NF", "DCM", "ICM"]:
        idx = m1["condition"] == cond
        axes[0].scatter(
            pcs1[idx, 0], pcs1[idx, 1],
            label=f"{cond} (n={idx.sum()})",
            color=palette1[cond], s=65, alpha=0.88, edgecolors="white", linewidth=0.6
        )
    axes[0].set_title("A. GSE116250: Human Left Ventricle Bulk RNA-seq (n=64)")
    axes[0].set_xlabel(f"PC1 ({pca1.explained_variance_ratio_[0]*100:.1f}% var)")
    axes[0].set_ylabel(f"PC2 ({pca1.explained_variance_ratio_[1]*100:.1f}% var)")
    axes[0].legend(frameon=True, loc="best")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    # Panel B: GSE29540 (n=35 independent patients)
    X2 = res295["pat_expr"].T.values
    X2_imp = SimpleImputer(strategy="median").fit_transform(X2)
    X2_sc = StandardScaler().fit_transform(X2_imp)
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs2 = pca2.fit_transform(X2_sc)
    m2 = res295["pat_meta"]
    palette2 = {"Good (CPC 1-2)": "#1b9e77", "Poor (CPC 3-5)": "#d95f02"}
    for out in ["Good (CPC 1-2)", "Poor (CPC 3-5)"]:
        idx = m2["outcome"] == out
        axes[1].scatter(
            pcs2[idx, 0], pcs2[idx, 1],
            label=f"{out} (n={idx.sum()})",
            color=palette2[out], s=75, alpha=0.88, edgecolors="white", linewidth=0.6
        )
    axes[1].set_title("B. GSE29540: Post-Cardiac Arrest Blood (n=35 patients)")
    axes[1].set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}% var)")
    axes[1].set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}% var)")
    axes[1].legend(frameon=True, loc="best")
    axes[1].grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    out_path = FIG_DIR / "01_pca_bulk_cohorts.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out_path}")


def plot_volcano(deg: pd.DataFrame, ax, title: str, p_col: str = "padj", p_thresh: float = 0.05, lfc_thresh: float = 0.5, top_n: int = 10):
    df = deg.copy()
    df["neg_log10_p"] = -np.log10(np.clip(df[p_col].values, 1e-300, 1.0))
    up = (df[p_col] < p_thresh) & (df["log2FC"] >= lfc_thresh)
    down = (df[p_col] < p_thresh) & (df["log2FC"] <= -lfc_thresh)
    ns = ~(up | down)

    ax.scatter(df.loc[ns, "log2FC"], df.loc[ns, "neg_log10_p"], c="#bdbdbd", s=10, alpha=0.5, label=f"NS ({ns.sum()})")
    ax.scatter(df.loc[up, "log2FC"], df.loc[up, "neg_log10_p"], c="#d7191c", s=16, alpha=0.8, label=f"Up ({up.sum()})")
    ax.scatter(df.loc[down, "log2FC"], df.loc[down, "neg_log10_p"], c="#2b8cbe", s=16, alpha=0.8, label=f"Down ({down.sum()})")

    ax.axhline(-np.log10(p_thresh), color="black", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(lfc_thresh, color="black", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.axvline(-lfc_thresh, color="black", linestyle=":", linewidth=0.9, alpha=0.7)

    # Annotate top genes by smallest p-value with |log2FC| >= lfc_thresh (fallback to smallest p)
    sig_df = df[up | down]
    to_label = sig_df.head(top_n) if len(sig_df) >= 5 else df.head(top_n)
    for idx_i, (_, r) in enumerate(to_label.iterrows()):
        dx = 0.05 if r["log2FC"] >= 0 else -0.05
        ha = "left" if r["log2FC"] >= 0 else "right"
        ax.annotate(
            r["gene"],
            (r["log2FC"], r["neg_log10_p"]),
            xytext=(r["log2FC"] + dx, r["neg_log10_p"] + 0.15 * (1 + (idx_i % 3))),
            fontsize=8, fontweight="bold", ha=ha,
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.5, alpha=0.6),
        )

    ax.set_title(title)
    ax.set_xlabel("log2 Fold Change")
    ax.set_ylabel(f"-log10({'BH-FDR padj' if p_col == 'padj' else 'Welch p-value'})")
    ax.legend(frameon=True, loc="upper right", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.25)


def plot_volcanoes(res116: dict, res295: dict):
    # Figure 02: GSE116250 ICM vs NF and DCM vs NF
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    plot_volcano(res116["deg_icm"], axes[0], "A. GSE116250: Ischemic (ICM) vs Non-Failing (NF)", p_col="padj", p_thresh=0.05, lfc_thresh=0.5)
    plot_volcano(res116["deg_dcm"], axes[1], "B. GSE116250: Dilated (DCM) vs Non-Failing (NF)", p_col="padj", p_thresh=0.05, lfc_thresh=0.5)
    plt.tight_layout()
    p2 = FIG_DIR / "02_volcano_gse116250.png"
    plt.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p2}")

    # Figure 03: GSE29540 Poor vs Good (use nominal p-value on y-axis so signal distribution is visible; annotate FDR status explicitly)
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 5.6))
    n_fdr = int((res295["deg"]["padj"] < 0.05).sum())
    plot_volcano(
        res295["deg"], ax,
        f"GSE29540: Post-Cardiac Arrest Poor (CPC 3-5) vs Good (CPC 1-2)\n(n=35 independent patients; BH-FDR<0.05 genes = {n_fdr}; dashed line: nominal p=0.05)",
        p_col="pval", p_thresh=0.05, lfc_thresh=0.3, top_n=12,
    )
    plt.tight_layout()
    p3 = FIG_DIR / "03_volcano_gse29540.png"
    plt.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p3}")


def plot_top30_heatmaps(res116: dict, res295: dict):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2))

    # Panel A: GSE116250 Top 30 ICM vs NF DEGs across NF and ICM samples
    top30_116 = res116["deg_icm"].head(30)["gene"].tolist()
    m1 = res116["meta"]
    ordered_116 = m1[m1["condition"].isin(["NF", "ICM"])].sort_values("condition", ascending=False)  # NF then ICM
    sub1 = res116["expr"].loc[top30_116, ordered_116["sample_id"].tolist()]
    sub1_z = sub1.sub(sub1.mean(axis=1), axis=0).div(sub1.std(axis=1) + 1e-8, axis=0).clip(-2.5, 2.5)
    sns.heatmap(sub1_z, ax=axes[0], cmap="RdBu_r", center=0, cbar_kws={"label": "Row Z-score"}, xticklabels=False, yticklabels=True)
    n_nf = int((ordered_116["condition"] == "NF").sum())
    axes[0].axvline(n_nf, color="black", linewidth=2)
    axes[0].set_title(f"A. GSE116250 Top 30 DEGs (NF n={n_nf} | ICM n={len(ordered_116)-n_nf})")
    axes[0].set_xlabel("Samples (Left: NF | Right: ICM)")
    axes[0].set_ylabel("Genes")
    axes[0].tick_params(axis="y", labelsize=8)

    # Panel B: GSE29540 Top 30 Poor vs Good DEGs across 35 patients
    top30_295 = res295["deg"].head(30)["gene"].tolist()
    m2 = res295["pat_meta"].sort_values(["y_poor", "cpc"])
    sub2 = res295["pat_expr"].loc[top30_295, m2["patient_id"].tolist()]
    sub2_z = sub2.sub(sub2.mean(axis=1), axis=0).div(sub2.std(axis=1) + 1e-8, axis=0).clip(-2.5, 2.5)
    sns.heatmap(sub2_z, ax=axes[1], cmap="RdBu_r", center=0, cbar_kws={"label": "Row Z-score"}, xticklabels=False, yticklabels=True)
    n_good = int((m2["y_poor"] == 0).sum())
    axes[1].axvline(n_good, color="black", linewidth=2)
    axes[1].set_title(f"B. GSE29540 Top 30 DEGs (Good CPC 1-2 n={n_good} | Poor CPC 3-5 n={len(m2)-n_good})")
    axes[1].set_xlabel("Patients (Left: Good CPC 1-2 | Right: Poor CPC 3-5)")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="y", labelsize=8)

    plt.tight_layout()
    p4 = FIG_DIR / "04_heatmap_top30_bulk.png"
    plt.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p4}")


def main():
    res116 = process_gse116250()
    res295 = process_gse29540()
    res926 = process_gse92696()

    plot_pca_cohorts(res116, res295)
    plot_volcanoes(res116, res295)
    plot_top30_heatmaps(res116, res295)

    stage1_summary = {
        "GSE116250": res116["summary"],
        "GSE29540": res295["summary"],
        "GSE92696": res926,
    }
    with open(MET_DIR / "stage1_bulk_summary.json", "w") as f:
        json.dump(stage1_summary, f, indent=2)
    print("\n[SUCCESS] Stage 1 Bulk Transcriptomics EDA complete!")


if __name__ == "__main__":
    main()
