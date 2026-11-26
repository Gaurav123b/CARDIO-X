"""
Cardio-X: XGBoost Classifier Baseline Module (Phase 5C).

Implements, trains, evaluates, and visualizes an extreme gradient boosted decision
tree (XGBoost) baseline classifier for 10-year incident cardiovascular disease (CVD)
risk prediction using the verified primary-prevention Framingham Heart Study cohort.

Strictly encapsulates tree-appropriate preprocessing (median imputation without scaling)
and XGBoost classification within a single scikit-learn Pipeline to guarantee
zero data leakage between training and testing partitions.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Ensure repository root is on sys.path when executed directly as a script
_repo_root = str(Path(__file__).resolve().parent.parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import joblib
import matplotlib
matplotlib.use("Agg")  # Headless backend to prevent Cocoa WindowServer deadlocks
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize, root_scalar
from scipy.special import expit, logit
from scipy.stats import norm
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocessing import (
    build_primary_prevention_cohort,
    create_preprocessor,
    extract_feature_sets,
    split_dataset,
)


def build_xgboost_pipeline(
    feature_set: str = "standard_bp",
    n_estimators: int = 150,
    max_depth: int = 3,
    learning_rate: float = 0.03,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    min_child_weight: int = 3,
    reg_alpha: float = 0.5,
    reg_lambda: float = 2.0,
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
    n_jobs: int = 1,
) -> Pipeline:
    """
    Constructs a unified Scikit-Learn Pipeline encapsulating tree-appropriate
    feature imputation (median for numeric, mode for categorical, no scaling)
    and XGBoost classification.

    Parameters
    ----------
    feature_set : str
        'standard_bp' (default: 14 features matching Phase 5A & 5B benchmarks)
        or 'combined_tree' (16 features including derived PULSE_PRESSURE and MAP).
    n_estimators : int
        Number of boosting rounds (default: 150).
    max_depth : int
        Maximum tree depth for base learners (default: 3).
    learning_rate : float
        Boosting shrinkage parameter eta (default: 0.03).
    subsample : float
        Subsample ratio of training instances (default: 0.8).
    colsample_bytree : float
        Subsample ratio of columns when constructing each tree (default: 0.8).
    min_child_weight : int
        Minimum sum of instance weight (hessian) needed in a child (default: 3).
    reg_alpha : float
        L1 regularization term on weights (default: 0.5).
    reg_lambda : float
        L2 regularization term on weights (default: 2.0).
    scale_pos_weight : float
        Balancing of positive and negative weights (default: 1.0, unweighted).
    random_state : int
        Deterministic random seed (default: 42).
    n_jobs : int
        Number of parallel jobs (default: 1 for deterministic stability).

    Returns
    -------
    Pipeline
        Unfitted Scikit-Learn Pipeline object.
    """
    preprocessor = create_preprocessor(feature_set=feature_set, model_family="tree")
    classifier = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=n_jobs,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return pipeline


def extract_feature_names_from_preprocessor(
    preprocessor: Any,
    feature_set: str = "standard_bp",
) -> List[str]:
    """Retrieves ordered feature names output by the preprocessor."""
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        if feature_set == "combined_tree":
            return [
                "AGE", "CIGPDAY", "SYSBP", "DIABP", "PULSE_PRESSURE", "MAP",
                "HEARTRTE", "TOTCHOL", "BMI", "GLUCOSE", "SEX", "CURSMOKE",
                "educ", "BPMEDS", "PREVHYP", "DIABETES"
            ]
        else:
            return [
                "AGE", "CIGPDAY", "SYSBP", "DIABP", "HEARTRTE", "TOTCHOL",
                "BMI", "GLUCOSE", "SEX", "CURSMOKE", "educ", "BPMEDS",
                "PREVHYP", "DIABETES"
            ]


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> Dict[str, Any]:
    """
    Computes rigorous logistic calibration parameters and Expected Calibration Error (ECE).

    1. Calibration-in-the-large (CITL, slope fixed strictly to 1.0):
       logit(P(Y=1)) = CITL + 1.0 * logit(p_hat)
    2. Joint logistic calibration (unconstrained intercept alpha and slope beta):
       logit(P(Y=1)) = alpha + beta * logit(p_hat)
    """
    y_arr = np.asarray(y_true).astype(int)
    p_arr = np.asarray(y_prob).astype(float)
    mean_pred = float(np.mean(p_arr))
    obs_prev = float(np.mean(y_arr))

    # Constant training prevalence null Brier baseline
    brier_null = float(np.mean((y_arr - obs_prev) ** 2))
    brier_model = float(brier_score_loss(y_arr, p_arr))
    bss = (brier_null - brier_model) / brier_null if brier_null > 0 else 0.0

    p_clipped = np.clip(p_arr, eps, 1.0 - eps)
    lp = logit(p_clipped)

    # 1. CITL (slope fixed to 1.0)
    root_res = root_scalar(lambda a: expit(a + lp).sum() - y_arr.sum(), bracket=[-15, 15])
    citl = float(root_res.root)
    s_citl = expit(citl + lp)
    info_citl = float(np.sum(s_citl * (1.0 - s_citl)))
    se_citl = float(np.sqrt(1.0 / info_citl))
    z95 = norm.ppf(0.975)
    ci_citl = (citl - z95 * se_citl, citl + z95 * se_citl)

    # 2. Joint calibration: logit(P(Y=1)) = alpha + beta * lp
    def joint_loss(params):
        a, b = params
        s = expit(a + b * lp)
        s = np.clip(s, 1e-15, 1.0 - 1e-15)
        return -np.sum(y_arr * np.log(s) + (1.0 - y_arr) * np.log(1.0 - s))

    res_joint = minimize(joint_loss, x0=[0.0, 1.0], method="BFGS")
    alpha_joint, beta_joint = float(res_joint.x[0]), float(res_joint.x[1])

    s_joint = expit(alpha_joint + beta_joint * lp)
    w = s_joint * (1.0 - s_joint)
    X = np.column_stack([np.ones_like(lp), lp])
    H = X.T @ (w[:, None] * X)
    try:
        cov_joint = np.linalg.inv(H)
        se_alpha = float(np.sqrt(cov_joint[0, 0]))
        se_beta = float(np.sqrt(cov_joint[1, 1]))
    except Exception:
        se_alpha, se_beta = 0.0, 0.0

    ci_alpha = (alpha_joint - z95 * se_alpha, alpha_joint + z95 * se_alpha)
    ci_beta = (beta_joint - z95 * se_beta, beta_joint + z95 * se_beta)

    # 3. Expected Calibration Error (ECE, 10 uniform bins)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p_arr >= bin_edges[i]) & (p_arr < bin_edges[i + 1])
        if i == n_bins - 1:
            mask = mask | (p_arr == bin_edges[i + 1])
        n_k = np.sum(mask)
        if n_k > 0:
            avg_pred = np.mean(p_arr[mask])
            avg_obs = np.mean(y_arr[mask])
            ece += (n_k / len(y_arr)) * abs(avg_pred - avg_obs)

    return {
        "mean_predicted": mean_pred,
        "observed_prevalence": obs_prev,
        "brier_null": brier_null,
        "brier_model": brier_model,
        "brier_skill_score": bss,
        "citl": citl,
        "citl_se": se_citl,
        "citl_ci_lower": ci_citl[0],
        "citl_ci_upper": ci_citl[1],
        "joint_intercept": alpha_joint,
        "joint_intercept_se": se_alpha,
        "joint_intercept_ci_lower": ci_alpha[0],
        "joint_intercept_ci_upper": ci_alpha[1],
        "joint_slope": beta_joint,
        "joint_slope_se": se_beta,
        "joint_slope_ci_lower": ci_beta[0],
        "joint_slope_ci_upper": ci_beta[1],
        "ece": float(ece),
    }


def evaluate_classification_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_set: str = "standard_bp",
    threshold: float = 0.50,
    model_name: str = "XGBoost Baseline",
) -> Dict[str, Any]:
    """
    Evaluates a trained classifier pipeline on the held-out test partition.
    Computes discrimination, calibration, and feature importance metrics.
    """
    y_proba = model.predict_proba(X_test)
    y_prob_pos = y_proba[:, 1]
    y_prob_neg = y_proba[:, 0]
    y_pred = (y_prob_pos >= threshold).astype(int)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    f2 = float((5 * prec * rec) / (4 * prec + rec)) if (4 * prec + rec) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_test, y_prob_pos))
    pr_auc = float(average_precision_score(y_test, y_prob_pos))
    brier = float(brier_score_loss(y_test, y_prob_pos))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

    cls_report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cls_report_text = classification_report(y_test, y_pred, zero_division=0)

    # Feature importances from XGBoost
    xgb_clf: XGBClassifier = model.named_steps["classifier"]
    raw_importances = xgb_clf.feature_importances_
    preprocessor = model.named_steps["preprocessor"]
    feature_names = extract_feature_names_from_preprocessor(preprocessor, feature_set)

    feat_imp_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": raw_importances,
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

    calib_metrics = compute_calibration_metrics(y_test.values, y_prob_pos)

    results: Dict[str, Any] = {
        "model_name": model_name,
        "feature_set": feature_set,
        "threshold": threshold,
        "n_test": len(y_test),
        "n_positives": int(y_test.sum()),
        "n_negatives": int((y_test == 0).sum()),
        "prevalence": float(y_test.mean()),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1_score": round(f1, 4),
        "f2_score": round(f2, 4),
        "npv": round(npv, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "confusion_matrix": cm,
        "feature_importances": feat_imp_df,
        "y_pred": y_pred,
        "y_prob_pos": y_prob_pos,
        "y_prob_neg": y_prob_neg,
        "calibration": calib_metrics,
        "classification_report_dict": cls_report_dict,
        "classification_report_text": cls_report_text,
    }
    return results


def evaluate_training_cv_thresholds(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_set: str = "standard_bp",
    n_splits: int = 5,
    random_state: int = 42,
    thresholds: Optional[List[float]] = None,
    scale_pos_weight: float = 1.0,
) -> Dict[str, Any]:
    """
    Performs out-of-fold stratified cross-validation on the training set strictly.
    Sweeps decision thresholds to evaluate precision-recall-specificity trade-offs
    without test-set data leakage.
    """
    if thresholds is None:
        thresholds = [0.05, 0.08, 0.09, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.40, 0.50]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(y_train), dtype=float)

    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]

        pipe = build_xgboost_pipeline(
            feature_set=feature_set,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
        )
        pipe.fit(X_tr, y_tr)
        oof_probs[val_idx] = pipe.predict_proba(X_val)[:, 1]

    cv_roc = float(roc_auc_score(y_train, oof_probs))
    cv_pr = float(average_precision_score(y_train, oof_probs))
    cv_brier = float(brier_score_loss(y_train, oof_probs))

    records = []
    for t in thresholds:
        preds = (oof_probs >= t).astype(int)
        rec = float(recall_score(y_train, preds))
        prec = float(precision_score(y_train, preds, zero_division=0))
        spec = float(((y_train == 0) & (preds == 0)).sum() / (y_train == 0).sum())
        f1 = float(f1_score(y_train, preds, zero_division=0))
        f2 = float((5 * prec * rec) / (4 * prec + rec)) if (4 * prec + rec) > 0 else 0.0

        records.append({
            "threshold": t,
            "cv_recall": round(rec, 4),
            "cv_precision": round(prec, 4),
            "cv_specificity": round(spec, 4),
            "cv_f1": round(f1, 4),
            "cv_f2": round(f2, 4),
        })

    tradeoff_df = pd.DataFrame(records)
    optimal_f1_row = tradeoff_df.loc[tradeoff_df["cv_f1"].idxmax()]
    optimal_f2_row = tradeoff_df.loc[tradeoff_df["cv_f2"].idxmax()]

    return {
        "cv_roc_auc": round(cv_roc, 4),
        "cv_pr_auc": round(cv_pr, 4),
        "cv_brier": round(cv_brier, 4),
        "oof_probs": oof_probs,
        "tradeoff_df": tradeoff_df,
        "optimal_f1_threshold": float(optimal_f1_row["threshold"]),
        "optimal_f1_score": float(optimal_f1_row["cv_f1"]),
        "optimal_f2_threshold": float(optimal_f2_row["threshold"]),
        "optimal_f2_score": float(optimal_f2_row["cv_f2"]),
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    output_path: Path,
    title: str = "XGBoost — Confusion Matrix (Held-Out Test Set)",
) -> None:
    """Renders an annotated clinical confusion matrix heatmap."""
    tn, fp, fn, tp = cm.ravel()
    total = np.sum(cm)

    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=ax,
        xticklabels=["Predicted No CVD", "Predicted Incident CVD"],
        yticklabels=["Actual No CVD", "Actual Incident CVD"],
        annot_kws={"size": 14, "weight": "bold"},
    )
    annotations = [
        f"TN: {tn}\n({tn/total*100:.1f}%)",
        f"FP: {fp}\n({fp/total*100:.1f}%)",
        f"FN: {fn}\n({fn/total*100:.1f}%)",
        f"TP: {tp}\n({tp/total*100:.1f}%)",
    ]
    k = 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j + 0.5, i + 0.75,
                annotations[k],
                ha="center", va="center",
                fontsize=9, color="#2b2b2b" if cm[i, j] < cm.max() / 2 else "#ffffff",
            )
            k += 1

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Clinical True Status", fontsize=10, fontweight="semibold")
    ax.set_xlabel("Model Classification Output", fontsize=10, fontweight="semibold")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_roc_curve(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    roc_auc: float,
    output_path: Path,
) -> None:
    """Plots the ROC curve against the uninformative diagonal."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    ax.plot(fpr, tpr, color="#2b5c8f", lw=2.5, label=f"XGBoost Baseline (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#888888", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10, fontweight="semibold")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=10, fontweight="semibold")
    ax.set_title("XGBoost — Receiver Operating Characteristic (ROC)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_precision_recall_curve(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    pr_auc: float,
    baseline_prevalence: float,
    output_path: Path,
) -> None:
    """Plots the Precision-Recall curve against baseline prevalence."""
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    ax.plot(recall, precision, color="#d95f02", lw=2.5, label=f"XGBoost Baseline (PR-AUC = {pr_auc:.4f})")
    ax.axhline(
        y=baseline_prevalence,
        color="#888888",
        linestyle="--",
        lw=1.5,
        label=f"Baseline Prevalence ({baseline_prevalence*100:.2f}%)",
    )
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Sensitivity / Recall (True Positive Fraction)", fontsize=10, fontweight="semibold")
    ax.set_ylabel("Precision / PPV (Positive Predictive Value)", fontsize=10, fontweight="semibold")
    ax.set_title("XGBoost — Precision-Recall Curve (Imbalanced Cohort)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_calibration_curve(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    brier_score: float,
    citl: float,
    slope: float,
    output_path: Path,
) -> None:
    """Renders a reliability calibration curve with logistic calibration parameters."""
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="uniform")
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    ax.plot(prob_pred, prob_true, marker="s", lw=2.0, color="#7570b3", label=f"XGBoost (Brier = {brier_score:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", lw=1.5, label="Perfect Calibration")

    info_str = f"CITL: {citl:+.4f}\nSlope: {slope:.4f}"
    ax.text(
        0.05, 0.85, info_str,
        transform=ax.transAxes,
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f0f0", edgecolor="#cccccc"),
    )
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_xlabel("Mean Predicted Probability", fontsize=10, fontweight="semibold")
    ax.set_ylabel("Observed Event Rate", fontsize=10, fontweight="semibold")
    ax.set_title("XGBoost — Probability Calibration / Reliability Curve", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_feature_importances(
    feat_imp_df: pd.DataFrame,
    output_path: Path,
    title: str = "XGBoost — Relative Feature Importances (Gain)",
) -> None:
    """Renders a horizontal bar chart of relative feature importances."""
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    y_pos = np.arange(len(feat_imp_df))
    ax.barh(y_pos, feat_imp_df["Importance"].values, color="#1b9e77", edgecolor="#0e624b")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feat_imp_df["Feature"].values, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Relative Feature Importance", fontsize=10, fontweight="semibold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    for i, v in enumerate(feat_imp_df["Importance"].values):
        ax.text(v + 0.005, i, f"{v*100:.1f}%", va="center", fontsize=8, color="#333333")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def train_and_evaluate_xgboost(
    data_path: str = "data/FraminghamDataset.csv",
    output_models_dir: str = "models",
    output_reports_dir: str = "reports",
    output_figures_dir: str = "reports/figures",
    feature_set: str = "standard_bp",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Main driver for Phase 5C:
    1. Loads primary-prevention cohort and extracts standard_bp features.
    2. Executes participant-level stratified split (80/20).
    3. Evaluates candidate thresholds strictly using training-only 5-fold CV.
    4. Fits final XGBoost pipeline on training data.
    5. Evaluates model on untouched test set at default (0.50) and CV-tuned thresholds.
    6. Saves model binary, predictions, probabilities, metrics CSVs, and plots.
    """
    df_raw = pd.read_csv(data_path)
    cohort_df, audit = build_primary_prevention_cohort(df_raw, return_audit=True)
    feature_sets, y = extract_feature_sets(cohort_df)
    X = feature_sets[feature_set]

    X_train, X_test, y_train, y_test = split_dataset(
        X, y, test_size=0.20, random_state=random_state
    )

    # 1. Training-only cross-validation threshold tuning
    cv_thresh_results = evaluate_training_cv_thresholds(
        X_train, y_train, feature_set=feature_set, n_splits=5, random_state=random_state
    )
    opt_f1_t = cv_thresh_results["optimal_f1_threshold"]
    opt_f2_t = cv_thresh_results["optimal_f2_threshold"]

    # 2. Build and fit final pipeline on training partition
    pipeline = build_xgboost_pipeline(
        feature_set=feature_set,
        n_estimators=150,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.5,
        reg_lambda=2.0,
        scale_pos_weight=1.0,
        random_state=random_state,
        n_jobs=1,
    )
    pipeline.fit(X_train, y_train)

    # 3. Evaluate on untouched test partition
    eval_results = evaluate_classification_model(
        pipeline, X_test, y_test, feature_set=feature_set, threshold=0.50, model_name="XGBoost Baseline"
    )

    # Also compute performance at CV-tuned thresholds
    test_probs = eval_results["y_prob_pos"]
    pred_opt_f1 = (test_probs >= opt_f1_t).astype(int)
    pred_opt_f2 = (test_probs >= opt_f2_t).astype(int)

    f1_t_metrics = {
        "threshold": opt_f1_t,
        "recall": round(float(recall_score(y_test, pred_opt_f1)), 4),
        "precision": round(float(precision_score(y_test, pred_opt_f1, zero_division=0)), 4),
        "specificity": round(float(((y_test == 0) & (pred_opt_f1 == 0)).sum() / (y_test == 0).sum()), 4),
        "f1": round(float(f1_score(y_test, pred_opt_f1, zero_division=0)), 4),
    }

    f2_t_metrics = {
        "threshold": opt_f2_t,
        "recall": round(float(recall_score(y_test, pred_opt_f2)), 4),
        "precision": round(float(precision_score(y_test, pred_opt_f2, zero_division=0)), 4),
        "specificity": round(float(((y_test == 0) & (pred_opt_f2 == 0)).sum() / (y_test == 0).sum()), 4),
        "f1": round(float(f1_score(y_test, pred_opt_f2, zero_division=0)), 4),
    }

    # 4. Save Model Pipeline
    models_dir = Path(output_models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "xgboost_baseline.joblib"
    joblib.dump(pipeline, model_path)

    # 5. Save Metrics Table
    reports_dir = Path(output_reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    calib = eval_results["calibration"]

    metrics_df = pd.DataFrame([{
        "Model": "XGBoost Baseline",
        "Feature_Set": feature_set,
        "N_Test": eval_results["n_test"],
        "N_Positives": eval_results["n_positives"],
        "Prevalence": eval_results["prevalence"],
        "Threshold": eval_results["threshold"],
        "Accuracy": eval_results["accuracy"],
        "Precision": eval_results["precision"],
        "Recall": eval_results["recall"],
        "Specificity": eval_results["specificity"],
        "NPV": eval_results["npv"],
        "F1_Score": eval_results["f1_score"],
        "F2_Score": eval_results["f2_score"],
        "ROC_AUC": eval_results["roc_auc"],
        "PR_AUC": eval_results["pr_auc"],
        "Brier_Score": eval_results["brier_score"],
        "Brier_Null": calib["brier_null"],
        "Brier_Skill_Score": calib["brier_skill_score"],
        "CITL": calib["citl"],
        "CITL_CI_Lower": calib["citl_ci_lower"],
        "CITL_CI_Upper": calib["citl_ci_upper"],
        "Joint_Intercept": calib["joint_intercept"],
        "Joint_Slope": calib["joint_slope"],
        "ECE": calib["ece"],
        "True_Negatives": eval_results["true_negatives"],
        "False_Positives": eval_results["false_positives"],
        "False_Negatives": eval_results["false_negatives"],
        "True_Positives": eval_results["true_positives"],
        "CV_ROC_AUC": cv_thresh_results["cv_roc_auc"],
        "CV_PR_AUC": cv_thresh_results["cv_pr_auc"],
        "CV_Opt_F1_Threshold": opt_f1_t,
        "CV_Opt_F2_Threshold": opt_f2_t,
    }])
    metrics_path = reports_dir / "xgboost_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # 6. Save Predictions & Probabilities
    predictions_df = pd.DataFrame({
        "sample_index": X_test.index,
        "true_label": y_test.values,
        "predicted_label": eval_results["y_pred"],
        "predicted_probability_negative": eval_results["y_prob_neg"],
        "predicted_probability_positive": eval_results["y_prob_pos"],
    })
    predictions_df.to_csv(reports_dir / "xgboost_predictions.csv", index=False)

    probabilities_df = pd.DataFrame({
        "sample_index": X_test.index,
        "predicted_probability_negative": eval_results["y_prob_neg"],
        "predicted_probability_positive": eval_results["y_prob_pos"],
    })
    probabilities_df.to_csv(reports_dir / "xgboost_predicted_probabilities.csv", index=False)

    # 7. Save Feature Importances
    eval_results["feature_importances"].to_csv(
        reports_dir / "xgboost_feature_importances.csv", index=False
    )

    # 8. Save Classification Reports
    with open(reports_dir / "xgboost_classification_report.txt", "w") as f:
        f.write(eval_results["classification_report_text"])

    with open(reports_dir / "xgboost_classification_report.md", "w") as f:
        f.write("# CARDIO-X — XGBoost Baseline Classification Report\n\n")
        f.write(f"- **Feature Set:** `{feature_set}` (14 features)\n")
        f.write(f"- **Threshold:** `{eval_results['threshold']}`\n")
        f.write(f"- **ROC-AUC:** `{eval_results['roc_auc']}`\n")
        f.write(f"- **PR-AUC:** `{eval_results['pr_auc']}`\n")
        f.write(f"- **Brier Score:** `{eval_results['brier_score']}`\n\n")
        f.write("```\n")
        f.write(eval_results["classification_report_text"])
        f.write("\n```\n")

    # 9. Render Diagnostic Plots
    fig_dir = Path(output_figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_confusion_matrix(eval_results["confusion_matrix"], fig_dir / "fig17_xgb_confusion_matrix.png")
    plot_roc_curve(y_test.values, eval_results["y_prob_pos"], eval_results["roc_auc"], fig_dir / "fig18_xgb_roc_curve.png")
    plot_precision_recall_curve(
        y_test.values, eval_results["y_prob_pos"], eval_results["pr_auc"], eval_results["prevalence"], fig_dir / "fig19_xgb_precision_recall_curve.png"
    )
    plot_calibration_curve(
        y_test.values, eval_results["y_prob_pos"], eval_results["brier_score"], calib["citl"], calib["joint_slope"], fig_dir / "fig20_xgb_calibration_curve.png"
    )
    plot_feature_importances(eval_results["feature_importances"], fig_dir / "fig21_xgb_feature_importances.png")

    return {
        "pipeline": pipeline,
        "eval_results": eval_results,
        "cv_thresh_results": cv_thresh_results,
        "f1_t_metrics": f1_t_metrics,
        "f2_t_metrics": f2_t_metrics,
        "paths": {
            "model": str(model_path),
            "metrics": str(metrics_path),
            "predictions": str(reports_dir / "xgboost_predictions.csv"),
            "probabilities": str(reports_dir / "xgboost_predicted_probabilities.csv"),
            "feature_importances": str(reports_dir / "xgboost_feature_importances.csv"),
        },
    }


def run_phase_5c_experiment() -> Dict[str, Any]:
    """Convenience runner for Phase 5C execution."""
    print("Executing Phase 5C: XGBoost Classifier Pipeline...")
    results = train_and_evaluate_xgboost()
    eval_res = results["eval_results"]
    print("XGBoost Baseline Execution Complete.")
    print(f"ROC-AUC: {eval_res['roc_auc']:.4f} | PR-AUC: {eval_res['pr_auc']:.4f} | Brier: {eval_res['brier_score']:.4f}")
    return results


if __name__ == "__main__":
    run_phase_5c_experiment()
