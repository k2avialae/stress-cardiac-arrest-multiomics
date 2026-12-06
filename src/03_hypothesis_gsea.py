#!/usr/bin/env python3
"""
Stage 3: Formal Null Hypothesis (H0) Testing & Pathway Enrichment
Tests whether mouse chronic-stress cardiac signatures (GSE263648) significantly:
  1. Overlap with human myocardial injury DEGs (GSE116250) and post-cardiac arrest blood DEGs (GSE29540) via Fisher's Exact Test.
  2. Correlate in patient-level Composite Chronic Stress Score with human cardiomyopathy (GSE116250) and post-arrest CPC severity (GSE29540) via Mann-Whitney U & Spearman tests.
  3. Enrich biologically coherent KEGG & GO Biological Process pathways via GSEApy.
"""

import json
import warnings
from pathlib import Path

import gseapy as gp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "results" / "figures"
MET_DIR = BASE_DIR / "results" / "metrics"
for d in [FIG_DIR, MET_DIR]:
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


def fisher_overlap_test(stress_genes: set, human_deg_genes: set, universe: set, label: str) -> dict:
    """Exact 2x2 Fisher's Exact Test over the shared background universe."""
    S = stress_genes & universe
    H = human_deg_genes & universe
    overlap = sorted(S & H)
    a = len(overlap)
    b = len(S - H)
    c = len(H - S)
    d = len(universe - (S | H))

    or_gt, p_gt = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
    or_2s, p_2s = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    verdict = "Reject H0" if p_gt < 0.05 else "Fail to Reject H0"
    print(f"  [Fisher: {label}] universe={len(universe)}, |Stress|={len(S)}, |HumanDEG|={len(H)}, "
          f"overlap={a}, OR={or_gt:.3f}, p(one-sided)={p_gt:.4e}, p(two-sided)={p_2s:.4e} -> {verdict}")
    return {
        "test_name": f"Fisher Overlap: {label}",
        "cohort": label.split(" ")[0],
        "method": "Fisher's Exact Test (greater)",
        "n_universe_or_samples": len(universe),
        "n_stress_genes_in_cohort": len(S),
        "n_human_degs": len(H),
        "n_overlap": a,
        "statistic_or_effect": float(or_gt),
        "effect_metric": "Odds Ratio",
        "p_value": float(p_gt),
        "p_value_two_sided": float(p_2s),
        "verdict_alpha_005": verdict,
        "notes": f"Top overlapping genes: {', '.join(overlap[:12])}",
    }, overlap


def compute_composite_stress_score(expr_df: pd.DataFrame, up_genes: list, down_genes: list) -> pd.Series:
    """
    Directional Chronic Stress Score:
      mean(z-scored Stress-Up genes) - mean(z-scored Stress-Down genes)
    Computed per sample/patient across genes present in expr_df.
    """
    present_up = [g for g in up_genes if g in expr_df.index]
    present_dn = [g for g in down_genes if g in expr_df.index]
    all_sig = sorted(set(present_up + present_dn))
    sub = expr_df.loc[all_sig].copy()
    # Gene-wise z-score across samples
    z = sub.sub(sub.mean(axis=1, skipna=True), axis=0).div(sub.std(axis=1, skipna=True) + 1e-8, axis=0)
    up_part = z.loc[present_up].mean(axis=0, skipna=True) if present_up else pd.Series(0.0, index=expr_df.columns)
    dn_part = z.loc[present_dn].mean(axis=0, skipna=True) if present_dn else pd.Series(0.0, index=expr_df.columns)
    if present_up and present_dn:
        score = up_part - dn_part
    elif present_up:
        score = up_part
    else:
        score = -dn_part
    return score, len(present_up), len(present_dn)


def try_ssgsea(expr_df: pd.DataFrame, up_genes: list, down_genes: list, label: str) -> pd.Series | None:
    """Optional ssGSEA enrichment score via GSEApy (returns Up - Down NES if available)."""
    try:
        p_up = [g for g in up_genes if g in expr_df.index]
        p_dn = [g for g in down_genes if g in expr_df.index]
        gene_sets = {}
        if len(p_up) >= 5:
            gene_sets["Stress_Up"] = p_up
        if len(p_dn) >= 5:
            gene_sets["Stress_Down"] = p_dn
        if not gene_sets:
            return None
        clean_expr = expr_df.copy()
        clean_expr = clean_expr.apply(lambda r: r.fillna(r.median()), axis=1).dropna()
        ss = gp.ssgsea(
            data=clean_expr,
            gene_sets=gene_sets,
            outdir=None,
            sample_norm_method="rank",
            min_size=5,
            max_size=5000,
            no_plot=True,
            threads=2,
            seed=RANDOM_STATE,
            verbose=False,
        )
        res = ss.res2d.pivot(index="Name", columns="Term", values="NES")
        if "Stress_Up" in res.columns and "Stress_Down" in res.columns:
            nes = res["Stress_Up"] - res["Stress_Down"]
        elif "Stress_Up" in res.columns:
            nes = res["Stress_Up"]
        else:
            nes = -res["Stress_Down"]
        print(f"  [ssGSEA: {label}] computed cleanly for {len(nes)} samples")
        return nes.reindex(expr_df.columns)
    except Exception as e:
        print(f"  [WARN] ssGSEA skipped for {label}: {e}")
        return None


def run_pathway_enrichment(stress_genes: list, overlap_genes: list) -> pd.DataFrame:
    """Run GSEApy Enrichr on KEGG and GO Biological Process with graceful fallback."""
    print("\n" + "=" * 70)
    print("Running Pathway Enrichment (GSEApy Enrichr: KEGG & GO Biological Process)")
    print("=" * 70)
    all_enrich = []
    gene_lists = [
        ("Chronic_Stress_Signature", sorted(set(stress_genes))),
    ]
    if len(overlap_genes) >= 10:
        gene_lists.append(("Stress_x_Human_ICM_Overlap", sorted(set(overlap_genes))))

    libs = [
        ("KEGG_2021_Human", "KEGG"),
        ("GO_Biological_Process_2023", "GO_BP"),
    ]

    for list_name, genes in gene_lists:
        for lib_name, short_lib in libs:
            try:
                enr = gp.enrichr(
                    gene_list=genes,
                    gene_sets=[lib_name],
                    organism="human",
                    outdir=None,
                    no_plot=True,
                    verbose=False,
                )
                df_e = enr.results.copy()
                if not df_e.empty:
                    df_e["query_set"] = list_name
                    df_e["library"] = short_lib
                    all_enrich.append(df_e)
                    n_sig = int((df_e["Adjusted P-value"] < 0.05).sum())
                    top3 = df_e.head(3)["Term"].tolist()
                    print(f"  [{list_name} | {lib_name}] total={len(df_e)}, padj<0.05={n_sig}, top3={top3}")
            except Exception as e:
                print(f"  [WARN] Enrichr failed for {list_name} / {lib_name}: {e}")
                if lib_name == "GO_Biological_Process_2023":
                    try:
                        enr = gp.enrichr(gene_list=genes, gene_sets=["GO_Biological_Process_2021"], organism="human", outdir=None, no_plot=True, verbose=False)
                        df_e = enr.results.copy()
                        if not df_e.empty:
                            df_e["query_set"] = list_name
                            df_e["library"] = "GO_BP"
                            all_enrich.append(df_e)
                    except Exception as e2:
                        print(f"  [WARN] Fallback GO_BP_2021 also failed: {e2}")

    if all_enrich:
        enr_df = pd.concat(all_enrich, ignore_index=True)
        enr_df.to_csv(MET_DIR / "pathway_enrichment_results.csv", index=False)
        print(f"[SAVED] {MET_DIR / 'pathway_enrichment_results.csv'} ({len(enr_df)} rows)")
        return enr_df
    return pd.DataFrame()


def plot_stress_score_boxplots(m116: pd.DataFrame, m295: pd.DataFrame, stats_dict: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Panel A: GSE116250 (NF vs DCM vs ICM)
    order1 = ["NF", "DCM", "ICM"]
    pal1 = {"NF": "#2b8cbe", "DCM": "#fdae61", "ICM": "#d7191c"}
    sns.boxplot(data=m116, x="condition", y="stress_score", order=order1, palette=pal1, ax=axes[0], width=0.5, showfliers=False)
    sns.stripplot(data=m116, x="condition", y="stress_score", order=order1, color="black", size=4.5, alpha=0.65, jitter=0.15, ax=axes[0])
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    s_icm = stats_dict["gse116250_icm_vs_nf"]
    s_dcm = stats_dict["gse116250_dcm_vs_nf"]
    s_rho = stats_dict["gse116250_spearman"]
    axes[0].set_title(
        f"A. GSE116250 Human LV Chronic Stress Score (n={len(m116)})\n"
        f"ICM vs NF: MWU p={s_icm['p_value']:.2e} | DCM vs NF: p={s_dcm['p_value']:.2e}\n"
        f"Severity Trend (NF<DCM<ICM): Spearman rho={s_rho['statistic_or_effect']:.3f}, p={s_rho['p_value']:.2e}",
        fontsize=10.5,
    )
    axes[0].set_xlabel("Human Left Ventricle Clinical Group")
    axes[0].set_ylabel("Composite Chronic Stress Score (Up - Down Z-score)")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.3)

    # Panel B: GSE29540 (Good CPC 1-2 vs Poor CPC 3-5, n=35 independent patients)
    order2 = ["Good (CPC 1-2)", "Poor (CPC 3-5)"]
    pal2 = {"Good (CPC 1-2)": "#1b9e77", "Poor (CPC 3-5)": "#d95f02"}
    sns.boxplot(data=m295, x="outcome", y="stress_score", order=order2, palette=pal2, ax=axes[1], width=0.45, showfliers=False)
    sns.stripplot(data=m295, x="outcome", y="stress_score", order=order2, color="black", size=5.5, alpha=0.7, jitter=0.14, ax=axes[1])
    axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    s_295_mwu = stats_dict["gse29540_poor_vs_good"]
    s_295_rho = stats_dict["gse29540_spearman_cpc"]
    axes[1].set_title(
        f"B. GSE29540 Post-Cardiac Arrest Blood Stress Score (n={len(m295)} patients)\n"
        f"Poor vs Good: MWU p={s_295_mwu['p_value']:.3f}\n"
        f"CPC (1-5) Severity: Spearman rho={s_295_rho['statistic_or_effect']:.3f}, p={s_295_rho['p_value']:.3f}",
        fontsize=10.5,
    )
    axes[1].set_xlabel("Post-Cardiac Arrest Neurological Outcome")
    axes[1].set_ylabel("Composite Chronic Stress Score (Up - Down Z-score)")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    p8 = FIG_DIR / "08_stress_score_boxplots.png"
    plt.savefig(p8, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p8}")


def plot_pathway_enrichment(enr_df: pd.DataFrame):
    if enr_df.empty:
        print("[WARN] No enrichment data to plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    panels = [
        ("KEGG", "A. Top Enriched KEGG Pathways\n(Mouse Chronic Stress -> Human Orthologs)", "#2b8cbe"),
        ("GO_BP", "B. Top Enriched GO Biological Processes\n(Mouse Chronic Stress -> Human Orthologs)", "#1b9e77"),
    ]
    for ax, (lib, title, color) in zip(axes, panels):
        sub = enr_df[(enr_df["query_set"] == "Chronic_Stress_Signature") & (enr_df["library"] == lib)].copy()
        if sub.empty:
            ax.text(0.5, 0.5, f"No {lib} results", ha="center", va="center")
            continue
        sub = sub.sort_values("P-value").head(12).iloc[::-1]
        sub["neg_log10_p"] = -np.log10(np.clip(sub["P-value"].values, 1e-300, 1.0))
        sub["short_term"] = sub["Term"].apply(lambda t: (t[:46] + "...") if len(t) > 49 else t)
        colors = [
            "#d7191c" if padj < 0.05 else color
            for padj in sub["Adjusted P-value"].values
        ]
        bars = ax.barh(sub["short_term"], sub["neg_log10_p"], color=colors, alpha=0.88)
        ax.axvline(-np.log10(0.05), color="black", linestyle="--", linewidth=0.9, label="p = 0.05")
        for bar, (_, r) in zip(bars, sub.iterrows()):
            ov = str(r.get("Overlap", ""))
            star = " *" if r["Adjusted P-value"] < 0.05 else ""
            ax.text(bar.get_width() + 0.08, bar.get_y() + bar.get_height() / 2, f"{ov}{star}", va="center", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("-log10(Enrichr P-value)   (* = BH-FDR < 0.05, red bars)")
        ax.tick_params(axis="y", labelsize=8.5)
        ax.grid(True, axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()
    p9 = FIG_DIR / "09_pathway_enrichment.png"
    plt.savefig(p9, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p9}")


def main():
    sig = pd.read_csv(PROC_DIR / "stress_signature_human.csv")
    stress_genes = set(sig["human_gene"].dropna().astype(str))
    up_genes = sig.loc[sig["direction"] == "Up", "human_gene"].tolist()
    down_genes = sig.loc[sig["direction"] == "Down", "human_gene"].tolist()
    print(f"Loaded human chronic stress signature: {len(stress_genes)} genes (Up={len(up_genes)}, Down={len(down_genes)})")

    expr116 = pd.read_csv(PROC_DIR / "gse116250_log2rpkm.csv", index_col=0)
    meta116 = pd.read_csv(PROC_DIR / "gse116250_meta.csv")
    deg116_icm = pd.read_csv(PROC_DIR / "gse116250_deg_icm_vs_nf.csv")
    deg116_dcm = pd.read_csv(PROC_DIR / "gse116250_deg_dcm_vs_nf.csv")

    expr295 = pd.read_csv(PROC_DIR / "gse29540_patients_expr.csv", index_col=0)
    meta295 = pd.read_csv(PROC_DIR / "gse29540_patients_meta.csv")
    deg295 = pd.read_csv(PROC_DIR / "gse29540_deg_poor_vs_good.csv")

    test_rows = []
    stats_dict = {}

    print("\n" + "=" * 70)
    print("1. Fisher's Exact Overlap Tests (Stress Signature vs Human DEGs)")
    print("=" * 70)
    u116 = set(deg116_icm["gene"])
    h_icm = set(deg116_icm.loc[(deg116_icm["padj"] < 0.05) & (deg116_icm["log2FC"].abs() > 0.5), "gene"])
    h_dcm = set(deg116_dcm.loc[(deg116_dcm["padj"] < 0.05) & (deg116_dcm["log2FC"].abs() > 0.5), "gene"])

    r_icm, ov_icm = fisher_overlap_test(stress_genes, h_icm, u116, "GSE116250 ICM vs NF (padj<0.05, |LFC|>0.5)")
    r_dcm, ov_dcm = fisher_overlap_test(stress_genes, h_dcm, u116, "GSE116250 DCM vs NF (padj<0.05, |LFC|>0.5)")
    test_rows.extend([r_icm, r_dcm])

    u295 = set(deg295["gene"])
    n_295_fdr = int((deg295["padj"] < 0.05).sum())
    if n_295_fdr >= 10:
        h_295 = set(deg295.loc[deg295["padj"] < 0.05, "gene"])
        lbl_295 = "GSE29540 Poor vs Good (padj<0.05)"
    else:
        h_295 = set(deg295.loc[deg295["pval"] < 0.05, "gene"])
        lbl_295 = "GSE29540 Poor vs Good (nominal p<0.05; 0 genes at FDR<0.05)"
    r_295, ov_295 = fisher_overlap_test(stress_genes, h_295, u295, lbl_295)
    test_rows.append(r_295)

    # Also test directional log2FC concordance across shared stress signature genes
    for name, hdf in [("GSE116250 ICM vs NF", deg116_icm), ("GSE116250 DCM vs NF", deg116_dcm), ("GSE29540 Poor vs Good", deg295)]:
        merged = sig.merge(hdf, left_on="human_gene", right_on="gene", how="inner")
        if len(merged) >= 10:
            rho, p_rho = stats.spearmanr(merged["log2FoldChange"], merged["log2FC"])
            verdict = "Reject H0" if p_rho < 0.05 else "Fail to Reject H0"
            print(f"  [LFC Concordance: {name}] n_genes={len(merged)}, Spearman rho={rho:.3f}, p={p_rho:.4e} -> {verdict}")
            test_rows.append({
                "test_name": f"Directional log2FC Concordance: {name}",
                "cohort": name.split(" ")[0],
                "method": "Spearman rank correlation (mouse vs human log2FC)",
                "n_universe_or_samples": len(merged),
                "n_stress_genes_in_cohort": len(merged),
                "n_human_degs": np.nan,
                "n_overlap": np.nan,
                "statistic_or_effect": float(rho),
                "effect_metric": "Spearman rho",
                "p_value": float(p_rho),
                "p_value_two_sided": float(p_rho),
                "verdict_alpha_005": verdict,
                "notes": "Compares direction & magnitude of mouse chronic stress log2FC vs human log2FC",
            })

    print("\n" + "=" * 70)
    print("2. Patient-Level Composite Chronic Stress Score Tests")
    print("=" * 70)
    score116, n_up116, n_dn116 = compute_composite_stress_score(expr116, up_genes, down_genes)
    meta116["stress_score"] = meta116["sample_id"].map(score116)
    ss116 = try_ssgsea(expr116, up_genes, down_genes, "GSE116250")
    if ss116 is not None:
        meta116["ssgsea_stress"] = meta116["sample_id"].map(ss116)

    nf_s = meta116.loc[meta116["condition"] == "NF", "stress_score"].values
    icm_s = meta116.loc[meta116["condition"] == "ICM", "stress_score"].values
    dcm_s = meta116.loc[meta116["condition"] == "DCM", "stress_score"].values
    fail_s = meta116.loc[meta116["condition"].isin(["ICM", "DCM"]), "stress_score"].values

    for lbl, g1, g0, key in [
        ("GSE116250 Stress Score: ICM vs NF", icm_s, nf_s, "gse116250_icm_vs_nf"),
        ("GSE116250 Stress Score: DCM vs NF", dcm_s, nf_s, "gse116250_dcm_vs_nf"),
        ("GSE116250 Stress Score: Failing (ICM+DCM) vs NF", fail_s, nf_s, "gse116250_fail_vs_nf"),
    ]:
        u_stat, p_u = stats.mannwhitneyu(g1, g0, alternative="two-sided")
        # Rank-biserial correlation r = 2U/(n1*n0) - 1
        r_rb = (2.0 * u_stat) / (len(g1) * len(g0)) - 1.0
        verdict = "Reject H0" if p_u < 0.05 else "Fail to Reject H0"
        row = {
            "test_name": lbl,
            "cohort": "GSE116250",
            "method": "Mann-Whitney U (two-sided)",
            "n_universe_or_samples": len(g1) + len(g0),
            "n_stress_genes_in_cohort": n_up116 + n_dn116,
            "n_human_degs": np.nan,
            "n_overlap": np.nan,
            "statistic_or_effect": float(r_rb),
            "effect_metric": "Rank-biserial r",
            "p_value": float(p_u),
            "p_value_two_sided": float(p_u),
            "verdict_alpha_005": verdict,
            "notes": f"mean_case={np.mean(g1):.3f}, mean_ctrl={np.mean(g0):.3f}, U={u_stat:.1f} (Up={n_up116}, Down={n_dn116})",
        }
        test_rows.append(row)
        stats_dict[key] = row
        print(f"  [{lbl}] U={u_stat:.1f}, r_rb={r_rb:.3f}, p={p_u:.4e} -> {verdict}")

    sev116 = meta116["condition"].map({"NF": 0, "DCM": 1, "ICM": 2}).values
    rho116, p_rho116 = stats.spearmanr(sev116, meta116["stress_score"].values)
    r_s116 = {
        "test_name": "GSE116250 Stress Score vs Severity (NF=0, DCM=1, ICM=2)",
        "cohort": "GSE116250",
        "method": "Spearman rank correlation",
        "n_universe_or_samples": len(meta116),
        "n_stress_genes_in_cohort": n_up116 + n_dn116,
        "n_human_degs": np.nan,
        "n_overlap": np.nan,
        "statistic_or_effect": float(rho116),
        "effect_metric": "Spearman rho",
        "p_value": float(p_rho116),
        "p_value_two_sided": float(p_rho116),
        "verdict_alpha_005": "Reject H0" if p_rho116 < 0.05 else "Fail to Reject H0",
        "notes": f"Ordinal myocardial injury severity across n={len(meta116)} LV samples",
    }
    test_rows.append(r_s116)
    stats_dict["gse116250_spearman"] = r_s116
    print(f"  [GSE116250 Severity Spearman] rho={rho116:.3f}, p={p_rho116:.4e} -> {r_s116['verdict_alpha_005']}")

    # GSE29540 patient-level stress score (n=35 independent biological patients)
    score295, n_up295, n_dn295 = compute_composite_stress_score(expr295, up_genes, down_genes)
    meta295["stress_score"] = meta295["patient_id"].map(score295)
    ss295 = try_ssgsea(expr295, up_genes, down_genes, "GSE29540")
    if ss295 is not None:
        meta295["ssgsea_stress"] = meta295["patient_id"].map(ss295)

    poor_s = meta295.loc[meta295["y_poor"] == 1, "stress_score"].values
    good_s = meta295.loc[meta295["y_poor"] == 0, "stress_score"].values
    u295_stat, p_u295 = stats.mannwhitneyu(poor_s, good_s, alternative="two-sided")
    r_rb295 = (2.0 * u295_stat) / (len(poor_s) * len(good_s)) - 1.0
    row_295_mwu = {
        "test_name": "GSE29540 Stress Score: Poor (CPC 3-5) vs Good (CPC 1-2)",
        "cohort": "GSE29540",
        "method": "Mann-Whitney U (two-sided, n=35 independent patients)",
        "n_universe_or_samples": len(meta295),
        "n_stress_genes_in_cohort": n_up295 + n_dn295,
        "n_human_degs": np.nan,
        "n_overlap": np.nan,
        "statistic_or_effect": float(r_rb295),
        "effect_metric": "Rank-biserial r",
        "p_value": float(p_u295),
        "p_value_two_sided": float(p_u295),
        "verdict_alpha_005": "Reject H0" if p_u295 < 0.05 else "Fail to Reject H0",
        "notes": f"mean_poor={np.mean(poor_s):.3f}, mean_good={np.mean(good_s):.3f}, U={u295_stat:.1f} (Up={n_up295}, Down={n_dn295})",
    }
    test_rows.append(row_295_mwu)
    stats_dict["gse29540_poor_vs_good"] = row_295_mwu
    print(f"  [GSE29540 Poor vs Good MWU (n=35)] U={u295_stat:.1f}, r_rb={r_rb295:.3f}, p={p_u295:.4e} -> {row_295_mwu['verdict_alpha_005']}")

    rho295, p_rho295 = stats.spearmanr(meta295["cpc"].values, meta295["stress_score"].values)
    row_295_rho = {
        "test_name": "GSE29540 Stress Score vs CPC Severity (1-5)",
        "cohort": "GSE29540",
        "method": "Spearman rank correlation (n=35 independent patients)",
        "n_universe_or_samples": len(meta295),
        "n_stress_genes_in_cohort": n_up295 + n_dn295,
        "n_human_degs": np.nan,
        "n_overlap": np.nan,
        "statistic_or_effect": float(rho295),
        "effect_metric": "Spearman rho",
        "p_value": float(p_rho295),
        "p_value_two_sided": float(p_rho295),
        "verdict_alpha_005": "Reject H0" if p_rho295 < 0.05 else "Fail to Reject H0",
        "notes": "Ordinal post-cardiac arrest CPC score (1=good to 5=brain death/death)",
    }
    test_rows.append(row_295_rho)
    stats_dict["gse29540_spearman_cpc"] = row_295_rho
    print(f"  [GSE29540 CPC Spearman (n=35)] rho={rho295:.3f}, p={p_rho295:.4e} -> {row_295_rho['verdict_alpha_005']}")

    # Save patient stress scores & formal hypothesis test summary
    meta116.to_csv(PROC_DIR / "gse116250_with_stress_score.csv", index=False)
    meta295.to_csv(PROC_DIR / "gse29540_with_stress_score.csv", index=False)
    summary_df = pd.DataFrame(test_rows)
    summary_df.to_csv(MET_DIR / "hypothesis_test_summary.csv", index=False)
    print(f"\n[SAVED] {MET_DIR / 'hypothesis_test_summary.csv'}")

    # Pathway enrichment
    enr_df = run_pathway_enrichment(sorted(stress_genes), ov_icm)

    # Figures
    plot_stress_score_boxplots(meta116, meta295, stats_dict)
    plot_pathway_enrichment(enr_df)
    print("\n[SUCCESS] Stage 3 Hypothesis Testing & Pathway Enrichment complete!")


if __name__ == "__main__":
    main()
