#!/usr/bin/env python3
"""
Stage 4: Leak-Free Supervised ML, Regularized Artificial Neural Network (ANN),
100 Permutation Trials (Random Gene-Set Negative Control), External Validation (GSE92696),
and SHAP Explainability.

Task: Predict Poor (CPC 3-5, y=1) vs Good (CPC 1-2, y=0) post-cardiac arrest neurological
outcome in human peripheral blood (GSE29540: 140 dye-swap arrays from 35 unique patients).

Zero-Leakage Design:
  - Feature selection comes strictly from the external mouse chronic-stress signature (GSE263648).
  - SimpleImputer(median) + StandardScaler() are strictly fit inside each training fold.
  - StratifiedGroupKFold(n_splits=5) grouped by patient_id ensures all 4 technical replicate
    slides of any patient stay strictly together in either train OR validation (zero patient leakage).
"""

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "results" / "figures"
MET_DIR = BASE_DIR / "results" / "metrics"
for d in [FIG_DIR, MET_DIR]:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


class CompactANN(nn.Module):
    """Compact regularized Artificial Neural Network (ANN): Input -> 32 -> 16 -> 1 with Dropout(0.4)."""
    def __init__(self, in_features: int, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_ann_fold(
    X_tr_scaled: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    batch_size: int = 16,
    max_epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    patience: int = 10,
    seed: int = 42,
):
    """
    Train CompactANN strictly on the training fold, carving a ~15% patient-grouped
    stratified internal validation split from the training fold ONLY for early stopping.
    Never touches the outer test fold.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Carve ~15% (1 of 6 grouped splits -> ~16.7%, ~4-5 patients) internal validation split by patient group
    sgkf_inner = StratifiedGroupKFold(n_splits=6)
    inner_tr_idx, inner_val_idx = next(sgkf_inner.split(X_tr_scaled, y_tr, groups_tr))

    X_in_tr, y_in_tr = X_tr_scaled[inner_tr_idx], y_tr[inner_tr_idx]
    X_in_val, y_in_val = X_tr_scaled[inner_val_idx], y_tr[inner_val_idx]

    n_pos = max(1, int(y_in_tr.sum()))
    n_neg = max(1, int((y_in_tr == 0).sum()))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)

    model = CompactANN(X_tr_scaled.shape[1], dropout=0.4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    ds_tr = TensorDataset(
        torch.tensor(X_in_tr, dtype=torch.float32),
        torch.tensor(y_in_tr, dtype=torch.float32),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen)

    X_val_t = torch.tensor(X_in_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_in_val, dtype=torch.float32)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 1
    epochs_no_improve = 0
    total_iterations = 0
    tr_losses = []
    val_losses = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        batch_losses = []
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))
            total_iterations += 1
        tr_loss = float(np.mean(batch_losses))

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())

        tr_losses.append(tr_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    stopped_epoch = len(tr_losses)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return model, {
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "total_iterations": total_iterations,
        "iters_per_epoch": len(loader),
        "tr_losses": tr_losses,
        "val_losses": val_losses,
    }


def predict_proba_ann(model: nn.Module, X_scaled: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_scaled, dtype=torch.float32))
        probs = torch.sigmoid(logits).numpy()
    return probs


def build_sklearn_pipeline(model_name: str) -> Pipeline:
    if model_name == "Logistic Regression (L2, C=0.1)":
        clf = LogisticRegression(
            C=0.1, penalty="l2", solver="lbfgs",
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE,
        )
    elif model_name == "Random Forest (max_depth=3)":
        clf = RandomForestClassifier(
            n_estimators=100, max_depth=3, min_samples_leaf=5,
            class_weight="balanced", random_state=RANDOM_STATE,
        )
    elif model_name == "Linear SVM (C=0.1)":
        clf = SVC(
            kernel="linear", C=0.1, probability=True,
            class_weight="balanced", random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unknown sklearn model: {model_name}")
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])


def evaluate_models_grouped_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """
    Evaluate all 4 deliberately regularized models with 5-fold StratifiedGroupKFold
    grouped strictly by patient_id (zero patient leakage).
    Logs BOTH train and validation ROC-AUC & Balanced Accuracy, overfitting_gap,
    PR-AUC, F1, slide-level OOF metrics, patient-aggregated OOF metrics, and ANN epochs/iterations.
    """
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(X, y, groups))

    model_names = [
        "Logistic Regression (L2, C=0.1)",
        "Random Forest (max_depth=3)",
        "Linear SVM (C=0.1)",
        "Artificial Neural Network (ANN)",
    ]

    results = []
    oof_probs_dict = {}
    ann_fold_histories = []

    for mname in model_names:
        tr_aucs, val_aucs = [], []
        tr_baccs, val_baccs = [], []
        val_prs, val_f1s = [], []
        oof_probs = np.zeros(len(y), dtype=float)
        ann_epochs_list = []
        ann_iters_list = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], groups[tr_idx]
            X_va, y_va = X[va_idx], y[va_idx]

            # Sanity check: zero patient overlap between train and val
            assert len(set(g_tr) & set(groups[va_idx])) == 0, "Patient leakage detected!"

            if mname == "Artificial Neural Network (ANN)":
                prep = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ])
                X_tr_sc = prep.fit_transform(X_tr)
                X_va_sc = prep.transform(X_va)
                ann_model, hist = train_ann_fold(
                    X_tr_sc, y_tr, g_tr,
                    batch_size=16, max_epochs=50, lr=1e-3, weight_decay=1e-2,
                    patience=10, seed=RANDOM_STATE + fold_idx,
                )
                p_tr = predict_proba_ann(ann_model, X_tr_sc)
                p_va = predict_proba_ann(ann_model, X_va_sc)
                ann_fold_histories.append(hist)
                ann_epochs_list.append(hist["stopped_epoch"])
                ann_iters_list.append(hist["total_iterations"])
            else:
                pipe = build_sklearn_pipeline(mname)
                pipe.fit(X_tr, y_tr)
                p_tr = pipe.predict_proba(X_tr)[:, 1]
                p_va = pipe.predict_proba(X_va)[:, 1]

            oof_probs[va_idx] = p_va
            yhat_tr = (p_tr >= 0.5).astype(int)
            yhat_va = (p_va >= 0.5).astype(int)

            tr_aucs.append(roc_auc_score(y_tr, p_tr))
            val_aucs.append(roc_auc_score(y_va, p_va))
            tr_baccs.append(balanced_accuracy_score(y_tr, yhat_tr))
            val_baccs.append(balanced_accuracy_score(y_va, yhat_va))
            val_prs.append(average_precision_score(y_va, p_va))
            val_f1s.append(f1_score(y_va, yhat_va, zero_division=0))

        # Patient-aggregated OOF evaluation (n=35 independent biological patients)
        oof_df = pd.DataFrame({"patient_id": groups, "y": y, "prob": oof_probs})
        pat_df = oof_df.groupby("patient_id", as_index=False).agg(y=("y", "first"), prob=("prob", "mean"))
        pat_auc = float(roc_auc_score(pat_df["y"], pat_df["prob"]))
        pat_pr = float(average_precision_score(pat_df["y"], pat_df["prob"]))
        pat_bacc = float(balanced_accuracy_score(pat_df["y"], (pat_df["prob"] >= 0.5).astype(int)))

        tr_auc_m, tr_auc_s = float(np.mean(tr_aucs)), float(np.std(tr_aucs))
        va_auc_m, va_auc_s = float(np.mean(val_aucs)), float(np.std(val_aucs))
        tr_bacc_m, tr_bacc_s = float(np.mean(tr_baccs)), float(np.std(tr_baccs))
        va_bacc_m, va_bacc_s = float(np.mean(val_baccs)), float(np.std(val_baccs))
        gap = tr_auc_m - va_auc_m

        row = {
            "model": mname,
            "train_roc_auc_mean": round(tr_auc_m, 4),
            "train_roc_auc_sd": round(tr_auc_s, 4),
            "val_roc_auc_mean": round(va_auc_m, 4),
            "val_roc_auc_sd": round(va_auc_s, 4),
            "overfitting_gap": round(gap, 4),
            "train_balanced_acc_mean": round(tr_bacc_m, 4),
            "train_balanced_acc_sd": round(tr_bacc_s, 4),
            "val_balanced_acc_mean": round(va_bacc_m, 4),
            "val_balanced_acc_sd": round(va_bacc_s, 4),
            "val_pr_auc_mean": round(float(np.mean(val_prs)), 4),
            "val_pr_auc_sd": round(float(np.std(val_prs)), 4),
            "val_f1_mean": round(float(np.mean(val_f1s)), 4),
            "val_f1_sd": round(float(np.std(val_f1s)), 4),
            "patient_oof_roc_auc": round(pat_auc, 4),
            "patient_oof_pr_auc": round(pat_pr, 4),
            "patient_oof_balanced_acc": round(pat_bacc, 4),
            "ann_stopped_epochs_per_fold": str(ann_epochs_list) if ann_epochs_list else "N/A",
            "ann_total_iterations_per_fold": str(ann_iters_list) if ann_iters_list else "N/A",
        }
        results.append(row)
        oof_probs_dict[mname] = oof_probs
        print(
            f"  [{mname}] Train AUC={tr_auc_m:.3f}±{tr_auc_s:.3f} | "
            f"Val AUC={va_auc_m:.3f}±{va_auc_s:.3f} | Gap={gap:+.3f} | "
            f"Val BAcc={va_bacc_m:.3f} | Patient OOF AUC={pat_auc:.3f}"
        )
        if ann_epochs_list:
            print(f"    ANN stopped epochs per fold: {ann_epochs_list} | total iterations per fold: {ann_iters_list}")

    return pd.DataFrame(results), oof_probs_dict, ann_fold_histories, splits


def run_naive_leakage_audit(X: np.ndarray, y: np.ndarray) -> float:
    """
    Purely diagnostic audit (NOT used for reporting model quality!): quantifies how much
    fake ROC-AUC inflation naive StratifiedKFold (ignoring 4 replicate slides/patient) would cause.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    aucs = []
    for tr, va in skf.split(X, y):
        pipe = build_sklearn_pipeline("Logistic Regression (L2, C=0.1)")
        pipe.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[va], pipe.predict_proba(X[va])[:, 1]))
    return float(np.mean(aucs))


def run_permutation_control(
    full_expr: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_features: int,
    winning_model: str,
    observed_auc: float,
    splits: list,
    n_trials: int = 100,
) -> tuple[np.ndarray, float]:
    """
    100 permutation trials (random gene-set negative control):
    Samples 100 random gene sets of exact size `n_features` from all GSE29540 genes
    and runs them through the winning model's exact 5-fold StratifiedGroupKFold CV loop.
    """
    print(f"\nRunning 100 permutation trials (random gene-set negative control, p={n_features}) with {winning_model}...")
    rng = np.random.default_rng(RANDOM_STATE)
    all_genes = np.array(full_expr.index)
    full_vals = full_expr.T.values  # n_slides x n_all_genes
    perm_aucs = []

    for t in range(n_trials):
        idx_genes = rng.choice(len(all_genes), size=n_features, replace=False)
        X_rand = full_vals[:, idx_genes]
        fold_aucs = []
        for f_i, (tr_idx, va_idx) in enumerate(splits):
            if winning_model == "Artificial Neural Network (ANN)":
                prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
                X_tr_sc = prep.fit_transform(X_rand[tr_idx])
                X_va_sc = prep.transform(X_rand[va_idx])
                ann_m, _ = train_ann_fold(X_tr_sc, y[tr_idx], groups[tr_idx], seed=RANDOM_STATE + t * 10 + f_i)
                p_va = predict_proba_ann(ann_m, X_va_sc)
            else:
                pipe = build_sklearn_pipeline(winning_model)
                pipe.fit(X_rand[tr_idx], y[tr_idx])
                p_va = pipe.predict_proba(X_rand[va_idx])[:, 1]
            fold_aucs.append(roc_auc_score(y[va_idx], p_va))
        perm_aucs.append(float(np.mean(fold_aucs)))

    perm_aucs = np.array(perm_aucs)
    emp_p = float((1 + np.sum(perm_aucs >= observed_auc)) / (n_trials + 1))
    print(f"  100 permutation trials mean Val ROC-AUC = {perm_aucs.mean():.4f} ± {perm_aucs.std():.4f} | "
          f"Observed Stress Panel = {observed_auc:.4f} | Empirical p = {emp_p:.4f}")
    return perm_aucs, emp_p


def run_external_validation(
    slides_expr: pd.DataFrame,
    slides_meta: pd.DataFrame,
    stress_genes: list,
    winning_model: str,
) -> dict:
    """Evaluate frozen GSE29540 winning model on untouched external cohort GSE92696 over shared stress genes."""
    ext_expr_path = PROC_DIR / "gse92696_expr.csv"
    ext_meta_path = PROC_DIR / "gse92696_meta.csv"
    if not ext_expr_path.exists():
        print("[SKIP] GSE92696 external validation file not found.")
        return {}

    ext_expr = pd.read_csv(ext_expr_path, index_col=0)
    ext_meta = pd.read_csv(ext_meta_path)
    shared_genes = [g for g in stress_genes if g in slides_expr.index and g in ext_expr.index]
    print(f"\nExternal Validation (GSE92696, n={len(ext_meta)} patients): {len(shared_genes)} shared stress signature genes")

    X_train_raw = slides_expr.loc[shared_genes, slides_meta["gsm"].tolist()].T.values
    y_train = slides_meta["y_poor"].values
    groups_train = slides_meta["patient_id"].values

    X_ext_raw = ext_expr.loc[shared_genes, ext_meta["gsm"].tolist()].T.values
    y_ext = ext_meta["y_poor"].values

    # Per-cohort z-scaling to account for platform shift (GPL13218 two-color log2 ratio vs GPL10558 Illumina log2 intensity)
    X_train_sc = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_train_raw))
    X_ext_sc = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_ext_raw))

    if winning_model == "Artificial Neural Network (ANN)":
        ann_m, _ = train_ann_fold(X_train_sc, y_train, groups_train, seed=RANDOM_STATE)
        p_ext = predict_proba_ann(ann_m, X_ext_sc)
    else:
        pipe = build_sklearn_pipeline(winning_model)
        # Fit clf on already per-cohort scaled training data
        clf = pipe.named_steps["clf"]
        clf.fit(X_train_sc, y_train)
        p_ext = clf.predict_proba(X_ext_sc)[:, 1]

    ext_auc = float(roc_auc_score(y_ext, p_ext))
    ext_pr = float(average_precision_score(y_ext, p_ext))
    ext_bacc = float(balanced_accuracy_score(y_ext, (p_ext >= 0.5).astype(int)))
    ext_f1 = float(f1_score(y_ext, (p_ext >= 0.5).astype(int), zero_division=0))
    print(f"  [GSE92696 External Test ({winning_model})] ROC-AUC={ext_auc:.4f}, PR-AUC={ext_pr:.4f}, Balanced Acc={ext_bacc:.4f}, F1={ext_f1:.4f}")
    return {
        "cohort": "GSE92696",
        "model": winning_model,
        "n_patients": len(ext_meta),
        "n_shared_stress_genes": len(shared_genes),
        "external_roc_auc": round(ext_auc, 4),
        "external_pr_auc": round(ext_pr, 4),
        "external_balanced_acc": round(ext_bacc, 4),
        "external_f1": round(ext_f1, 4),
    }


def compute_and_plot_shap(
    slides_expr: pd.DataFrame,
    slides_meta: pd.DataFrame,
    pat_expr: pd.DataFrame,
    pat_meta: pd.DataFrame,
    panel_genes: list,
    winning_model: str,
) -> pd.DataFrame:
    """
    Compute SHAP values for the winning model using PROPERLY SCALED feature inputs
    (matching the trained classifier inside the pipeline).
    Evaluates explanations across the 35 independent patient profiles so each point in
    the beeswarm corresponds to one unique post-cardiac arrest patient.
    """
    print(f"\nComputing SHAP values for winning model: {winning_model} (using properly scaled inputs)...")
    X_slides = slides_expr.loc[panel_genes, slides_meta["gsm"].tolist()].T.values
    y_slides = slides_meta["y_poor"].values
    g_slides = slides_meta["patient_id"].values
    X_pats = pat_expr.loc[panel_genes, pat_meta["patient_id"].tolist()].T.values

    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_slides_sc = prep.fit_transform(X_slides)
    X_pats_sc = prep.transform(X_pats)
    X_pats_sc_df = pd.DataFrame(X_pats_sc, columns=panel_genes, index=pat_meta["patient_id"])

    if winning_model == "Logistic Regression (L2, C=0.1)":
        clf = LogisticRegression(C=0.1, penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
        clf.fit(X_slides_sc, y_slides)
        explainer = shap.LinearExplainer(clf, X_slides_sc)
        shap_vals = explainer.shap_values(X_pats_sc)
    elif winning_model == "Random Forest (max_depth=3)":
        clf = RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=5, class_weight="balanced", random_state=RANDOM_STATE)
        clf.fit(X_slides_sc, y_slides)
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_pats_sc)
        if isinstance(sv, list):
            shap_vals = sv[1]
        elif sv.ndim == 3:
            shap_vals = sv[:, :, 1]
        else:
            shap_vals = sv
    elif winning_model == "Linear SVM (C=0.1)":
        clf = SVC(kernel="linear", C=0.1, probability=True, class_weight="balanced", random_state=RANDOM_STATE)
        clf.fit(X_slides_sc, y_slides)
        bg = shap.kmeans(X_slides_sc, 15)
        explainer = shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], bg)
        shap_vals = explainer.shap_values(X_pats_sc, nsamples=120)
    else:
        ann_m, _ = train_ann_fold(X_slides_sc, y_slides, g_slides, seed=RANDOM_STATE)
        class _Ann2D(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base
            def forward(self, x):
                return self.base.net(x)
        ann_2d = _Ann2D(ann_m).eval()
        bg_t = torch.tensor(X_slides_sc, dtype=torch.float32)
        pat_t = torch.tensor(X_pats_sc, dtype=torch.float32)
        explainer = shap.DeepExplainer(ann_2d, bg_t)
        sv = explainer.shap_values(pat_t)
        shap_vals = np.asarray(sv, dtype=float)
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 0]

    shap_vals = np.asarray(shap_vals, dtype=float)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)

    # Also compute direction of association with Poor outcome (correlation between scaled feature and SHAP value)
    corr_dir = []
    for j in range(len(panel_genes)):
        if np.std(X_pats_sc[:, j]) > 1e-8 and np.std(shap_vals[:, j]) > 1e-8:
            c = float(np.corrcoef(X_pats_sc[:, j], shap_vals[:, j])[0, 1])
        else:
            c = 0.0
        corr_dir.append("Higher expr -> Poor CPC" if c >= 0 else "Lower expr -> Poor CPC")

    shap_df = pd.DataFrame({
        "rank": np.arange(1, len(panel_genes) + 1),
        "human_gene": panel_genes,
        "mean_abs_shap": mean_abs,
        "mean_signed_shap": mean_signed,
        "effect_direction": corr_dir,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df["rank"] = np.arange(1, len(shap_df) + 1)
    shap_df.to_csv(MET_DIR / "top_shap_genes.csv", index=False)
    print(f"[SAVED] {MET_DIR / 'top_shap_genes.csv'}")
    print("Top 10 SHAP genes:")
    print(shap_df.head(10)[["rank", "human_gene", "mean_abs_shap", "effect_direction"]].to_string(index=False))

    # Plot Figure 13: SHAP Beeswarm (top 15 genes)
    plt.figure(figsize=(9.5, 6.2))
    shap.summary_plot(
        shap_vals,
        features=X_pats_sc_df,
        feature_names=panel_genes,
        max_display=15,
        show=False,
        plot_size=(9.5, 6.2),
    )
    plt.title(f"SHAP Beeswarm — Top 15 Stress Signature Predictors\n({winning_model}; scaled features, n=35 patients)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    p13 = FIG_DIR / "13_shap_beeswarm.png"
    plt.savefig(p13, dpi=300, bbox_inches="tight")
    plt.close("all")
    print(f"[SAVED] {p13}")

    return shap_df


def plot_ml_figures(bench_df, oof_probs_dict, y, groups, ann_histories, perm_aucs, emp_p, winning_model, obs_auc):
    colors = {
        "Logistic Regression (L2, C=0.1)": "#1f78b4",
        "Random Forest (max_depth=3)": "#33a02c",
        "Linear SVM (C=0.1)": "#ff7f00",
        "Artificial Neural Network (ANN)": "#e31a1c",
    }

    # Figure 10: ROC & PR Comparison (Slide-level OOF under StratifiedGroupKFold)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    for _, row in bench_df.iterrows():
        m = row["model"]
        probs = oof_probs_dict[m]
        fpr, tpr, _ = roc_curve(y, probs)
        prec, rec, _ = precision_recall_curve(y, probs)
        oof_auc = roc_auc_score(y, probs)
        oof_pr = average_precision_score(y, probs)
        axes[0].plot(fpr, tpr, lw=2, color=colors[m], label=f"{m}\n(CV AUC={row['val_roc_auc_mean']:.3f}±{row['val_roc_auc_sd']:.3f})")
        axes[1].plot(rec, prec, lw=2, color=colors[m], label=f"{m}\n(CV PR={row['val_pr_auc_mean']:.3f}±{row['val_pr_auc_sd']:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Chance (AUC=0.500)")
    axes[0].set_title("A. 5-Fold Patient-Grouped CV ROC Curves\n(GSE29540: Poor CPC 3-5 vs Good CPC 1-2)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(True, linestyle="--", alpha=0.3)

    base_rate = float(np.mean(y))
    axes[1].axhline(base_rate, color="black", linestyle="--", lw=1, alpha=0.6, label=f"Baseline prevalence ({base_rate:.2f})")
    axes[1].set_title("B. 5-Fold Patient-Grouped CV Precision-Recall Curves\n(Zero Patient Leakage across 35 Patients)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    p10 = FIG_DIR / "10_roc_pr_comparison.png"
    plt.savefig(p10, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p10}")

    # Figure 11: Aggregated Out-of-Fold Confusion Matrices (Patient-Level n=35 & Slide-Level counts)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8))
    axes_flat = axes.ravel()
    for ax, (_, row) in zip(axes_flat, bench_df.iterrows()):
        m = row["model"]
        probs = oof_probs_dict[m]
        # Patient-aggregated OOF confusion matrix (n=35 independent patients)
        df_p = pd.DataFrame({"patient_id": groups, "y": y, "prob": probs}).groupby("patient_id").agg(y=("y", "first"), prob=("prob", "mean"))
        cm = confusion_matrix(df_p["y"], (df_p["prob"] >= 0.5).astype(int))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Pred Good\n(CPC 1-2)", "Pred Poor\n(CPC 3-5)"],
            yticklabels=["True Good\n(CPC 1-2)", "True Poor\n(CPC 3-5)"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(f"{m}\nPatient OOF AUC={row['patient_oof_roc_auc']:.3f} | BAcc={row['patient_oof_balanced_acc']:.3f}")
    plt.suptitle("Out-of-Fold Confusion Matrices (n=35 Unique Patients, Patient-Grouped 5-Fold CV)", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    p11 = FIG_DIR / "11_confusion_matrices.png"
    plt.savefig(p11, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p11}")

    # Figure 11b: Diagnostic Overfitting Audit (ANN Learning Curves + Train vs Val ROC-AUC across all 4 models)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.3))
    # Panel A: ANN Training vs Internal-Validation Loss per epoch across 5 folds
    for f_i, h in enumerate(ann_histories):
        epochs_x = np.arange(1, len(h["tr_losses"]) + 1)
        axes[0].plot(epochs_x, h["tr_losses"], color="#1f78b4", alpha=0.45, lw=1.4, label="Train Loss (5 folds)" if f_i == 0 else None)
        axes[0].plot(epochs_x, h["val_losses"], color="#e31a1c", alpha=0.65, lw=1.6, linestyle="--", label="Internal Val Loss (5 folds)" if f_i == 0 else None)
        axes[0].scatter([h["best_epoch"]], [h["val_losses"][h["best_epoch"] - 1]], color="#e31a1c", s=28, zorder=5)
    axes[0].set_title("A. Artificial Neural Network (ANN) Learning Curves\n(15% Train-Fold Internal Val Split, Patience=10, Batch=16)")
    axes[0].set_xlabel("Epoch (max = 50)")
    axes[0].set_ylabel("BCEWithLogits Loss")
    axes[0].legend(frameon=True, loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    # Panel B: Train vs Validation ROC-AUC side-by-side across all 4 models
    x = np.arange(len(bench_df))
    w = 0.35
    short_labels = [
        "LogReg\n(L2, C=0.1)",
        "Random Forest\n(depth=3)",
        "Linear SVM\n(C=0.1)",
        "Artificial Neural\nNetwork (ANN)",
    ]
    b1 = axes[1].bar(x - w / 2, bench_df["train_roc_auc_mean"], w, yerr=bench_df["train_roc_auc_sd"], capsize=4, color="#6baed6", label="Train ROC-AUC")
    b2 = axes[1].bar(x + w / 2, bench_df["val_roc_auc_mean"], w, yerr=bench_df["val_roc_auc_sd"], capsize=4, color="#e6550d", label="Validation ROC-AUC")
    axes[1].axhline(0.5, color="black", linestyle=":", lw=1, alpha=0.7)
    for i, r in bench_df.iterrows():
        axes[1].text(i, max(r["train_roc_auc_mean"], r["val_roc_auc_mean"]) + 0.06, f"Gap: {r['overfitting_gap']:+.2f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels)
    axes[1].set_ylim(0.0, 1.18)
    axes[1].set_ylabel("ROC-AUC (5-Fold Patient-Grouped CV)")
    axes[1].set_title("B. Overfitting Audit: Train vs. Validation ROC-AUC\n(All 4 Deliberately Regularized Models)")
    axes[1].legend(frameon=True, loc="lower right")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    p11b = FIG_DIR / "11b_learning_curves_overfitting_check.png"
    plt.savefig(p11b, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p11b}")

    # Figure 12: 100 Permutation Trials (Random Gene-Set Negative Control)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    sns.histplot(perm_aucs, bins=18, kde=True, color="#9ecae1", edgecolor="#3182bd", ax=ax, label="100 permutation trials\n(random gene-set negative control)")
    ax.axvline(obs_auc, color="#d7191c", lw=2.5, linestyle="--", label=f"Chronic Stress Signature\n(Val ROC-AUC = {obs_auc:.3f})")
    ax.axvline(float(np.mean(perm_aucs)), color="#252525", lw=1.5, linestyle=":", label=f"Random Mean = {np.mean(perm_aucs):.3f}")
    ax.set_title(
        f"Biological Specificity Control — {winning_model}\n"
        f"100 permutation trials (random gene-set negative control) | Empirical p = {emp_p:.4f}"
    )
    ax.set_xlabel("5-Fold Patient-Grouped CV Validation ROC-AUC")
    ax.set_ylabel("Number of Permutation Trials")
    ax.legend(frameon=True, loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    p12 = FIG_DIR / "12_permutation_control.png"
    plt.savefig(p12, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {p12}")


def main():
    sig = pd.read_csv(PROC_DIR / "stress_signature_human.csv")
    slides_expr = pd.read_csv(PROC_DIR / "gse29540_slides_expr.csv", index_col=0)
    slides_meta = pd.read_csv(PROC_DIR / "gse29540_slides_meta.csv")
    pat_expr = pd.read_csv(PROC_DIR / "gse29540_patients_expr.csv", index_col=0)
    pat_meta = pd.read_csv(PROC_DIR / "gse29540_patients_meta.csv")

    panel_genes = [g for g in sig["human_gene"].dropna().astype(str).tolist() if g in slides_expr.index]
    panel_genes = list(dict.fromkeys(panel_genes))
    print(f"External chronic-stress gene panel present in GSE29540: {len(panel_genes)} / {len(sig)} genes")

    X = slides_expr.loc[panel_genes, slides_meta["gsm"].tolist()].T.values
    y = slides_meta["y_poor"].values
    groups = slides_meta["patient_id"].values
    print(f"GSE29540 ML matrix: {X.shape[0]} slides ({len(np.unique(groups))} unique patients) x {X.shape[1]} stress features; class balance: Good={(y==0).sum()}, Poor={(y==1).sum()}")

    print("\n" + "=" * 70)
    print("Benchmarking 4 Regularized Models (5-Fold StratifiedGroupKFold by Patient)")
    print("=" * 70)
    bench_df, oof_probs_dict, ann_histories, splits = evaluate_models_grouped_cv(X, y, groups)
    bench_df.to_csv(MET_DIR / "ml_benchmark.csv", index=False)
    print(f"[SAVED] {MET_DIR / 'ml_benchmark.csv'}")

    # Diagnostic Leakage Audit (purely to quantify what naive StratifiedKFold would have falsely produced)
    naive_leak_auc = run_naive_leakage_audit(X, y)
    print(f"\n[DIAGNOSTIC AUDIT] Naive ungrouped StratifiedKFold LogReg AUC (LEAKY across technical slides!) = {naive_leak_auc:.4f}")

    # Select winning model strictly by highest honest patient-grouped val_roc_auc_mean
    best_row = bench_df.sort_values("val_roc_auc_mean", ascending=False).iloc[0]
    winning_model = best_row["model"]
    obs_auc = float(best_row["val_roc_auc_mean"])
    print(f"\nWinning model (by honest 5-fold patient-grouped Val ROC-AUC): {winning_model} (Val AUC = {obs_auc:.4f})")

    # 100 permutation trials (random gene-set negative control)
    perm_aucs, emp_p = run_permutation_control(
        slides_expr, y, groups, len(panel_genes), winning_model, obs_auc, splits, n_trials=100
    )

    # External validation on untouched GSE92696
    ext_res = run_external_validation(slides_expr, slides_meta, panel_genes, winning_model)

    # SHAP explainability with properly scaled inputs
    shap_df = compute_and_plot_shap(slides_expr, slides_meta, pat_expr, pat_meta, panel_genes, winning_model)

    # Generate ML figures (10, 11, 11b, 12)
    plot_ml_figures(bench_df, oof_probs_dict, y, groups, ann_histories, perm_aucs, emp_p, winning_model, obs_auc)

    stage4_summary = {
        "n_stress_genes_in_gse29540": len(panel_genes),
        "n_slides": int(len(y)),
        "n_unique_patients": int(len(np.unique(groups))),
        "cv_scheme": "5-fold StratifiedGroupKFold grouped by patient_id (zero patient leakage)",
        "naive_leaky_logreg_auc_audit": round(naive_leak_auc, 4),
        "winning_model": winning_model,
        "winning_val_roc_auc": round(obs_auc, 4),
        "permutation_control": {
            "label": "100 permutation trials (random gene-set negative control)",
            "n_trials": 100,
            "random_mean_auc": round(float(perm_aucs.mean()), 4),
            "random_sd_auc": round(float(perm_aucs.std()), 4),
            "empirical_p_value": round(emp_p, 4),
        },
        "external_validation": ext_res,
        "top_10_shap_genes": shap_df.head(10).to_dict(orient="records"),
    }
    with open(MET_DIR / "stage4_ml_summary.json", "w") as f:
        json.dump(stage4_summary, f, indent=2)
    print("\n[SUCCESS] Stage 4 Supervised ML, ANN, Permutation Control & SHAP complete!")


if __name__ == "__main__":
    main()
