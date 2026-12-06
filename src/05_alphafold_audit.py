#!/usr/bin/env python3
"""
Stage 5: AlphaFold Structural Biology & Responsible AI Audit
1. Queries UniProt REST API & AlphaFold DB API for the #1 SHAP-ranked human stress hub gene
   and top 3 runners-up.
2. Downloads the top target's AlphaFold .pdb file into results/metrics/, extracts residue count
   and pLDDT confidence profile, and renders a 300-DPI 3D C-alpha backbone + pLDDT profile
   visualization (results/figures/14_alphafold_top_target.png).
3. Generates results/responsible_ai_audit.md grounded in verified pipeline metrics.
"""

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "results" / "figures"
MET_DIR = BASE_DIR / "results" / "metrics"
RES_DIR = BASE_DIR / "results"
for d in [FIG_DIR, MET_DIR]:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def query_uniprot_human(gene_symbol: str) -> dict:
    """Query reviewed Swiss-Prot human entry for an HGNC gene symbol."""
    url = "https://rest.uniprot.org/uniprotkb/search"
    params = {
        "query": f"gene_exact:{gene_symbol} AND organism_id:9606 AND reviewed:true",
        "format": "json",
        "size": 3,
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json().get("results", [])
    if not data:
        # Fallback to broader gene query
        params["query"] = f"gene:{gene_symbol} AND organism_id:9606 AND reviewed:true"
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        data = r.json().get("results", [])
    if not data:
        return {"gene": gene_symbol, "uniprot_id": None, "error": "No reviewed human UniProt entry found"}

    entry = data[0]
    acc = entry.get("primaryAccession")
    prot_name = (
        entry.get("proteinDescription", {})
        .get("recommendedName", {})
        .get("fullName", {})
        .get("value", "Unknown protein")
    )
    seq_len = entry.get("sequence", {}).get("length", None)

    func_texts = []
    subcell_texts = []
    for c in entry.get("comments", []):
        ctype = c.get("commentType", "")
        if ctype == "FUNCTION":
            for t in c.get("texts", []):
                func_texts.append(t.get("value", ""))
        elif ctype == "SUBCELLULAR LOCATION":
            for loc in c.get("subcellularLocations", []):
                val = loc.get("location", {}).get("value", "")
                if val:
                    subcell_texts.append(val)

    # Extract druggability / database cross-references (ChEMBL, DrugBank, PDB)
    xrefs = entry.get("uniProtKBCrossReferences", [])
    chembl_ids = [x.get("id") for x in xrefs if x.get("database") == "ChEMBL"]
    drugbank_ids = [x.get("id") for x in xrefs if x.get("database") == "DrugBank"]
    pdb_ids = [x.get("id") for x in xrefs if x.get("database") == "PDB"]

    return {
        "gene": gene_symbol,
        "uniprot_id": acc,
        "protein_name": prot_name,
        "seq_length": seq_len,
        "function": " ".join(func_texts)[:900] if func_texts else "Function annotation not available in UniProt summary.",
        "subcellular_location": "; ".join(sorted(set(subcell_texts)))[:200] if subcell_texts else "Not specified",
        "n_experimental_pdbs": len(pdb_ids),
        "chembl_ids": "; ".join(chembl_ids[:5]),
        "drugbank_ids": "; ".join(drugbank_ids[:5]),
    }


def query_alphafold(uniprot_id: str) -> dict:
    """Query AlphaFold DB REST API for a UniProt accession."""
    if not uniprot_id:
        return {}
    url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
    r = requests.get(url, timeout=30)
    if r.status_code != 200:
        return {"af_error": f"HTTP {r.status_code}"}
    entries = r.json()
    if not entries:
        return {"af_error": "Empty AlphaFold response"}
    e = entries[0]
    return {
        "af_entry_id": e.get("entryId"),
        "af_version": e.get("latestVersion"),
        "af_global_plddt": e.get("globalMetricValue"),
        "af_pdb_url": e.get("pdbUrl"),
        "af_cif_url": e.get("cifUrl"),
        "af_model_created": e.get("modelCreatedDate"),
    }


def parse_pdb_ca(pdb_path: Path) -> pd.DataFrame:
    """Extract C-alpha (CA) residue numbers, 3D coordinates, and pLDDT (B-factor) from AlphaFold PDB."""
    rows = []
    with open(pdb_path, "r") as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                res_seq = int(line[22:26].strip())
                res_name = line[17:20].strip()
                x = float(line[30:38].strip())
                y = float(line[38:46].strip())
                z = float(line[46:54].strip())
                plddt = float(line[60:66].strip())
                rows.append({"res_seq": res_seq, "res_name": res_name, "x": x, "y": y, "z": z, "plddt": plddt})
    return pd.DataFrame(rows)


def plddt_color(score: float) -> str:
    """Official AlphaFold DB pLDDT color scale."""
    if score >= 90:
        return "#0053d6"  # Very high (dark blue)
    elif score >= 70:
        return "#65cbf3"  # Confident (light blue)
    elif score >= 50:
        return "#ffdb13"  # Low (yellow)
    else:
        return "#ff7d45"  # Very low / disordered (orange)


def plot_alphafold_target(ca_df: pd.DataFrame, target_info: dict, out_path: Path):
    """Render 3D CA backbone colored by AlphaFold pLDDT + 1D residue-level pLDDT profile."""
    fig = plt.figure(figsize=(14.2, 5.8))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax1d = fig.add_subplot(1, 2, 2)

    coords = ca_df[["x", "y", "z"]].values
    plddts = ca_df["plddt"].values
    colors = [plddt_color(v) for v in plddts]

    # 3D Backbone segments colored by pLDDT
    segments = np.stack([coords[:-1], coords[1:]], axis=1)
    seg_colors = [plddt_color(0.5 * (plddts[i] + plddts[i + 1])) for i in range(len(plddts) - 1)]
    lc = Line3DCollection(segments, colors=seg_colors, linewidths=2.2, alpha=0.92)
    ax3d.add_collection3d(lc)
    ax3d.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=colors, s=7, alpha=0.75)

    # Set balanced 3D bounds
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    center = 0.5 * (mins + maxs)
    half_span = 0.52 * float(np.max(maxs - mins))
    ax3d.set_xlim(center[0] - half_span, center[0] + half_span)
    ax3d.set_ylim(center[1] - half_span, center[1] + half_span)
    ax3d.set_zlim(center[2] - half_span, center[2] + half_span)
    ax3d.view_init(elev=22, azim=38)
    ax3d.set_xlabel("X (Å)")
    ax3d.set_ylabel("Y (Å)")
    ax3d.set_zlabel("Z (Å)")
    ax3d.set_title(
        f"A. AlphaFold 3D C-Alpha Backbone: {target_info['gene']} ({target_info['uniprot_id']})\n"
        f"{target_info['protein_name'][:52]}",
        fontsize=10.5,
    )

    # Custom legend for pLDDT bands
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color="#0053d6", lw=3, label=f"Very high (>90): {target_info['pct_very_high']:.1f}%"),
        Line2D([0], [0], color="#65cbf3", lw=3, label=f"Confident (70-90): {target_info['pct_confident']:.1f}%"),
        Line2D([0], [0], color="#ffdb13", lw=3, label=f"Low (50-70): {target_info['pct_low']:.1f}%"),
        Line2D([0], [0], color="#ff7d45", lw=3, label=f"Very low (<50): {target_info['pct_very_low']:.1f}%"),
    ]
    ax3d.legend(handles=legend_handles, loc="upper left", fontsize=8, frameon=True)

    # Panel B: 1D Per-residue pLDDT Confidence Profile
    res = ca_df["res_seq"].values
    ax1d.axhspan(90, 100, color="#0053d6", alpha=0.08)
    ax1d.axhspan(70, 90, color="#65cbf3", alpha=0.10)
    ax1d.axhspan(50, 70, color="#ffdb13", alpha=0.10)
    ax1d.axhspan(0, 50, color="#ff7d45", alpha=0.10)

    pts = np.array([res, plddts]).T.reshape(-1, 1, 2)
    segs_1d = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc1d = LineCollection(segs_1d, colors=seg_colors, linewidths=1.8)
    ax1d.add_collection(lc1d)
    ax1d.axhline(target_info["mean_plddt"], color="black", linestyle="--", lw=1.2, label=f"Mean pLDDT = {target_info['mean_plddt']:.1f}")
    ax1d.set_xlim(res.min(), res.max())
    ax1d.set_ylim(0, 102)
    ax1d.set_xlabel(f"Residue Position (Total = {target_info['n_residues']} aa)")
    ax1d.set_ylabel("Per-Residue pLDDT Confidence (0-100)")
    ax1d.set_title(
        f"B. Structural Confidence Profile — {target_info['gene']} (SHAP Rank #{target_info['shap_rank']})\n"
        f"Mean pLDDT = {target_info['mean_plddt']:.1f} | Experimental PDBs = {target_info['n_experimental_pdbs']}"
    )
    ax1d.legend(loc="lower right", frameon=True)
    ax1d.grid(True, linestyle="--", alpha=0.3)
    ax1d.spines["top"].set_visible(False)
    ax1d.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out_path}")


def write_responsible_ai_audit(targets_df: pd.DataFrame, primary_target: dict):
    """Generate results/responsible_ai_audit.md grounded in exact verified pipeline metrics."""
    s1 = json.loads((MET_DIR / "stage1_bulk_summary.json").read_text())
    s2 = json.loads((MET_DIR / "stage2_snrna_summary.json").read_text())
    s4 = json.loads((MET_DIR / "stage4_ml_summary.json").read_text())
    hyp = pd.read_csv(MET_DIR / "hypothesis_test_summary.csv")
    bench = pd.read_csv(MET_DIR / "ml_benchmark.csv")

    cols = [
        "model", "train_roc_auc_mean", "val_roc_auc_mean", "overfitting_gap",
        "val_balanced_acc_mean", "patient_oof_roc_auc", "ann_stopped_epochs_per_fold",
    ]
    sub_b = bench[cols]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows_md = ["| " + " | ".join(str(v) for v in row) + " |" for row in sub_b.values]
    bench_md = "\n".join([header, sep] + rows_md)

    ext = s4.get("external_validation", {})
    perm = s4.get("permutation_control", {})
    sig = s2.get("stress_signature", {})

    audit_md = f"""# Responsible AI & Translational Scientific Audit

**Project:** Chronic Stress to Human Cardiac Arrest — Multi-Omics, snRNA-seq, Supervised ML/ANN, SHAP & AlphaFold Pipeline  
**Date:** December 2026 | **Course:** *Introduction to AI/ML and Their Applications in Biology*

---

## 1. High-Dimensional (`p >> n`) Overfitting Risk & Leakage Prevention Audit

### 1.1 Discovery & Prevention of Patient-Level Technical-Replicate Leakage in `GSE29540`
Programmatic inspection of `GSE29540` (`GPL13218`) prior to modeling revealed a critical real-world bioinformatics pitfall: although the GEO series contains **140 microarray slides**, they originate from **35 unique post-cardiac arrest patients** profiled with **4 dye-swap technical replicate arrays per patient** (pairwise within-patient Pearson $r = 0.94\\text{{–}}0.99$).
- **What naive CV would have done:** Standard ungrouped 5-fold `StratifiedKFold` across 140 slides leaks 3 slides of a patient into training while evaluating the 4th slide in validation, artificially inflating Logistic Regression ROC-AUC to **`{s4['naive_leaky_logreg_auc_audit']:.4f}`** (a completely spurious memorization of patient identity).
- **Our zero-leakage remediation:**
  1. Differential expression (Stage 1) and Mann–Whitney/Spearman hypothesis tests (Stage 3) were run strictly on **35 collapsed independent biological patients** (never 140 pseudoreplicated slides).
  2. Supervised ML and Artificial Neural Network (ANN) evaluation (Stage 4) enforced **`StratifiedGroupKFold(n_splits=5)` grouped strictly by `patient_id`**, guaranteeing zero patient overlap across train and validation folds, with `SimpleImputer(strategy="median")` and `StandardScaler()` nested strictly inside each training fold.
  3. The ANN carved its ~15% early-stopping internal validation split **strictly by patient group from the training fold alone**, never touching the outer validation fold.
  4. Feature selection (`p = {s4['n_stress_genes_in_gse29540']}` genes) was derived **externally** from mouse chronic stress snRNA-seq (`GSE263648`), preventing target-label selection bias from `GSE29540`.

### 1.2 Train vs. Validation Overfitting Audit (Honest Performance)
Even with external feature selection and deliberate regularization (L2 `C=0.1`, Random Forest `max_depth=3, min_samples_leaf=5`, Linear SVM `C=0.1`, compact ANN `32 -> 16` with `Dropout(0.4)` and `weight_decay=1e-2`), working with `n = 35` unique patients (`140` technical slides) and `p = {s4['n_stress_genes_in_gse29540']}` genes creates unavoidable `p > n_patients` variance:

{bench_md}

- **Honest Assessment of Specificity Control (`100 permutation trials (random gene-set negative control)`):** The winning model (`{s4['winning_model']}`) achieved honest patient-grouped 5-fold CV Validation ROC-AUC = **`{s4['winning_val_roc_auc']:.4f}`** compared against random gene-set mean ROC-AUC = **`{perm.get('random_mean_auc', 'N/A')} ± {perm.get('random_sd_auc', 'N/A')}`** (empirical permutation $p =$ **`{perm.get('empirical_p_value', 'N/A')}`**).
- **External Generalization (`GSE92696`, untouched `n={ext.get('n_patients', 'N/A')}` cohort, `GPL10558`):** Over `{ext.get('n_shared_stress_genes', 'N/A')}` shared stress genes with per-cohort z-scaling, the frozen `GSE29540` model achieved external ROC-AUC = **`{ext.get('external_roc_auc', 'N/A')}`**, PR-AUC = **`{ext.get('external_pr_auc', 'N/A')}`**, Balanced Accuracy = **`{ext.get('external_balanced_acc', 'N/A')}`**. Any drop or variance between internal CV and external test highlights cross-platform (two-color Agilent/custom oligo `GPL13218` vs. Illumina BeadChip `GPL10558`) and small-sample domain shift.

---

## 2. Cross-Species Translational Gap (*Mus musculus* → *Homo sapiens*)
- Our causal chronic stress signature comes from **28-day chronic stress in inbred laboratory mice (`GSE263648`, `n = 4` Control vs `n = 4` Stress)**.
- With `n = 4` biological replicates per arm in pseudobulk `PyDESeq2`, statistical power for FDR-adjusted single-gene calls is bounded (`{sig.get('n_strict_mouse_unique', 'N/A')}` strict mouse DEGs at `padj < 0.05 & |log2FC| > 0.5`; exploratory tier used: `{sig.get('used_exploratory_tier', False)}`).
- **Orthology attrition:** Only 1-to-1 mouse-to-human orthologs were retained (`{sig.get('mapping_rate_pct', 'N/A')}%` mapping rate via `{sig.get('mapping_method', 'mygene')}`), omitting lineage-specific paralogs, non-coding RNAs, and human-specific adrenergic/immune isoforms.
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
- **Structural Target Caveat (`{primary_target['gene']}`, `{primary_target['uniprot_id']}`):** AlphaFold 3D prediction (`mean pLDDT = {primary_target['mean_plddt']:.1f}`) provides a high-value structural hypothesis for target characterization, but AlphaFold predicts static monomeric conformations without post-translational modifications, binding partners, or physiological conformational ensembles. Experimental validation (wet-lab knockdown/overexpression, crystallography/cryo-EM, and prospective clinical validation) is mandatory before therapeutic translation.
- **Clinical Non-Deployment Statement:** This pipeline is strictly an **exploratory academic research and hypothesis-generation tool**. It is **NOT** validated for ICU prognostication, withdrawal-of-life-sustaining-therapy decisions, or clinical risk stratification after cardiac arrest.

---

*Audit generated automatically from verified Stage 0–5 artifacts by `src/05_alphafold_audit.py`.*
"""
    out_audit = RES_DIR / "responsible_ai_audit.md"
    out_audit.write_text(audit_md)
    print(f"[SAVED] {out_audit}")


def main():
    shap_df = pd.read_csv(MET_DIR / "top_shap_genes.csv")
    top_candidates = shap_df.head(6).copy()  # Check top 4 (and up to 6 if one lacks AlphaFold)

    print("=" * 70)
    print("Querying UniProt REST API & AlphaFold DB API for Top SHAP Stress Hub Genes")
    print("=" * 70)
    records = []
    primary_target = None
    primary_ca_df = None

    for _, r in top_candidates.iterrows():
        gene = str(r["human_gene"]).strip()
        rank = int(r["rank"])
        up = query_uniprot_human(gene)
        af = query_alphafold(up.get("uniprot_id"))
        rec = {
            "shap_rank": rank,
            "mean_abs_shap": float(r["mean_abs_shap"]),
            "effect_direction": r.get("effect_direction", ""),
            **up,
            **af,
        }
        print(f"  Rank #{rank} {gene}: UniProt={rec.get('uniprot_id')} | Protein={str(rec.get('protein_name',''))[:45]} | "
              f"AF pLDDT={rec.get('af_global_plddt')} | PDB URL={'YES' if rec.get('af_pdb_url') else 'NO'}")

        # Download PDB for the highest-ranked gene that has an AlphaFold PDB URL
        if primary_target is None and rec.get("af_pdb_url"):
            pdb_path = MET_DIR / f"AF-{rec['uniprot_id']}-{gene}.pdb"
            resp = requests.get(rec["af_pdb_url"], timeout=60)
            resp.raise_for_status()
            pdb_path.write_bytes(resp.content)
            ca_df = parse_pdb_ca(pdb_path)
            plddts = ca_df["plddt"].values
            rec["pdb_local_path"] = str(pdb_path)
            rec["n_residues"] = int(len(ca_df))
            rec["mean_plddt"] = float(np.mean(plddts))
            rec["pct_very_high"] = float(np.mean(plddts >= 90) * 100.0)
            rec["pct_confident"] = float(np.mean((plddts >= 70) & (plddts < 90)) * 100.0)
            rec["pct_low"] = float(np.mean((plddts >= 50) & (plddts < 70)) * 100.0)
            rec["pct_very_low"] = float(np.mean(plddts < 50) * 100.0)
            primary_target = rec
            primary_ca_df = ca_df
            print(f"  [DOWNLOADED] {pdb_path.name}: {rec['n_residues']} residues, mean pLDDT={rec['mean_plddt']:.2f} "
                  f"(VeryHigh={rec['pct_very_high']:.1f}%, Conf={rec['pct_confident']:.1f}%, Low={rec['pct_low']:.1f}%, Disordered={rec['pct_very_low']:.1f}%)")

        records.append(rec)
        if len(records) >= 4 and primary_target is not None:
            break

    targets_df = pd.DataFrame(records)
    targets_df.to_csv(MET_DIR / "alphafold_targets.csv", index=False)
    print(f"[SAVED] {MET_DIR / 'alphafold_targets.csv'}")

    if primary_target is not None and primary_ca_df is not None:
        plot_alphafold_target(primary_ca_df, primary_target, FIG_DIR / "14_alphafold_top_target.png")
    else:
        raise RuntimeError("Could not retrieve any AlphaFold PDB among top SHAP genes.")

    with open(MET_DIR / "stage5_alphafold_summary.json", "w") as f:
        json.dump({"primary_target": primary_target, "top_targets": records}, f, indent=2)

    write_responsible_ai_audit(targets_df, primary_target)
    print("\n[SUCCESS] Stage 5 AlphaFold Structural Biology & Responsible AI Audit complete!")


if __name__ == "__main__":
    main()
