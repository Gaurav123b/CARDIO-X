"""
Cardio-X: Elastic Net Logistic Regression Module (Phase 5D).

Implements, trains, tunes, evaluates, and visualizes an Elastic Net regularized
Logistic Regression model for 10-year incident cardiovascular disease (CVD)
risk prediction using the verified primary-prevention Framingham Heart Study cohort.

Strictly encapsulates preprocessing (median imputation and standard scaling)
and Elastic Net classification within a single Scikit-Learn Pipeline to guarantee
zero data leakage between training and testing partitions.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import (
    build_primary_prevention_cohort,
    extract_feature_sets,
    split_dataset,
)


def create_elastic_net_preprocessor(
    feature_set: str = "standard_bp",
) -> ColumnTransformer:
    """
    Constructs a Scikit-Learn ColumnTransformer for Elastic Net Logistic Regression.
    
    Median imputation is applied to continuous features, mode imputation to categorical
    features, and StandardScaler is applied across all predictors so that L1 and L2
    regularization penalties apply uniformly to unit-variance standardized features.
    Imputation and scaling parameters are fit strictly on training partitions.

    Parameters
    ----------
    feature_set : str
        Feature configuration (strictly 'standard_bp' matching Phases 5A-5C).

    Returns
    -------
    ColumnTransformer
        Unfitted ColumnTransformer preprocessor.
    """
    if feature_set != "standard_bp":
        raise ValueError(
            f"Phase 5D strictly mandates the 14-feature 'standard_bp' configuration. "
            f"Received: '{feature_set}'."
        )

    continuous_features = [
        "AGE", "CIGPDAY", "SYSBP", "DIABP", "HEARTRTE", "TOTCHOL", "BMI", "GLUCOSE"
    ]
    categorical_features = [
        "SEX", "CURSMOKE", "educ", "BPMEDS", "PREVHYP", "DIABETES"
    ]

    continuous_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("cont", continuous_pipeline, continuous_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_elastic_net_pipeline(
    feature_set: str = "standard_bp",
    C: float = 0.1,
    l1_ratio: float = 0.7,
    class_weight: Optional[str] = None,
    max_iter: int = 3000,
    tol: float = 1e-4,
    random_state: int = 42,
) -> Pipeline:
    """
    Constructs a unified Scikit-Learn Pipeline encapsulating standardization
    preprocessing and Elastic Net Logistic Regression classification.

    Parameters
    ----------
    feature_set : str
        'standard_bp' (default: 14 features matching Phase 5A-5C benchmarks).
    C : float
        Inverse regularization strength (default: 0.1).
    l1_ratio : float
        The ElasticNet mixing parameter (0 <= l1_ratio <= 1, default: 0.7).
    class_weight : Optional[str]
        Weights associated with classes (None for unweighted, or 'balanced').
    max_iter : int
        Maximum number of iterations for solver convergence (default: 3000).
    tol : float
        Stopping tolerance for optimization (default: 1e-4).
    random_state : int
        Deterministic random seed (default: 42).

    Returns
    -------
    Pipeline
        Unfitted Scikit-Learn Pipeline object.
    """
    preprocessor = create_elastic_net_preprocessor(feature_set=feature_set)
    classifier = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        C=C,
        l1_ratio=l1_ratio,
        class_weight=class_weight,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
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
) -> List[str]:
    """Retrieves ordered feature names output by the preprocessor."""
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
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
    Computes rigorous logistic calibration parameters and Brier Skill Score.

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
    citl_ci_lower = citl - 1.96 * se_citl
    citl_ci_upper = citl + 1.96 * se_citl

    # 2. Joint logistic calibration (alpha and beta unconstrained)
    def joint_cal_nll(params: np.ndarray) -> float:
        a, b = params
        s = expit(a + b * lp)
        s = np.clip(s, 1e-15, 1.0 - 1e-15)
        return -float(np.sum(y_arr * np.log(s) + (1.0 - y_arr) * np.log(1.0 - s)))

    opt_res = minimize(joint_cal_nll, [0.0, 1.0], method="BFGS")
    cal_intercept = float(opt_res.x[0])
    cal_slope = float(opt_res.x[1])

    # Invert Hessian to obtain parameter standard errors
    try:
        cov_matrix = opt_res.hess_inv
        se_slope = float(np.sqrt(cov_matrix[1, 1]))
    except Exception:
        se_slope = np.nan

    # Binned reliability points
    prob_true, prob_pred = calibration_curve(y_arr, p_arr, n_bins=n_bins, strategy="uniform")

    return {
        "brier_score": brier_model,
        "brier_null": brier_null,
        "brier_skill_score": bss,
        "mean_predicted_probability": mean_pred,
        "observed_prevalence": obs_prev,
        "citl": citl,
        "citl_se": se_citl,
        "citl_ci_lower": citl_ci_lower,
        "citl_ci_upper": citl_ci_upper,
        "calibration_intercept": cal_intercept,
        "calibration_slope": cal_slope,
        "calibration_slope_se": se_slope,
        "prob_true": prob_true,
        "prob_pred": prob_pred,
    }


def evaluate_classification_model(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Computes comprehensive binary discrimination metrics at a specified decision threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    accuracy = float(accuracy_score(y_true, y_pred))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    f2 = float(fbeta_score(y_true, y_pred, beta=2, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))

    cal_metrics = compute_calibration_metrics(y_true, y_prob)

    return {
        "threshold": float(threshold),
        "accuracy": accuracy,
        "recall": recall,
        "sensitivity": recall,
        "specificity": specificity,
        "precision": precision,
        "ppv": precision,
        "npv": npv,
        "f1_score": f1,
        "f2_score": f2,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "confusion_matrix": cm,
        "calibration": cal_metrics,
    }


def tune_elastic_net_hyperparameters(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    c_candidates: Optional[List[float]] = None,
    l1_candidates: Optional[List[float]] = None,
    class_weight_candidates: Optional[List[Optional[str]]] = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Performs grid search tuning using strictly Stratified 5-Fold Cross-Validation
    on training data only. Evaluates unweighted and balanced configurations.
    Primary model selection metric is ROC-AUC.
    """
    if c_candidates is None:
        c_candidates = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
    if l1_candidates is None:
        l1_candidates = [0.1, 0.3, 0.5, 0.7, 0.9]
    if class_weight_candidates is None:
        class_weight_candidates = [None, "balanced"]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results: List[Dict[str, Any]] = []

    best_roc_auc = -1.0
    best_config: Dict[str, Any] = {}

    for cw in class_weight_candidates:
        for c in c_candidates:
            for l1 in l1_candidates:
                oof_prob = np.zeros(len(X_train))
                oof_pred = np.zeros(len(X_train))

                for train_idx, val_idx in cv.split(X_train, y_train):
                    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                    y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

                    pipe = build_elastic_net_pipeline(
                        feature_set="standard_bp",
                        C=c,
                        l1_ratio=l1,
                        class_weight=cw,
                        max_iter=3000,
                        random_state=random_state,
                    )
                    pipe.fit(X_tr, y_tr)
                    oof_prob[val_idx] = pipe.predict_proba(X_val)[:, 1]
                    oof_pred[val_idx] = pipe.predict(X_val)

                roc = float(roc_auc_score(y_train, oof_prob))
                pr = float(average_precision_score(y_train, oof_prob))
                brier = float(brier_score_loss(y_train, oof_prob))
                rec = float(recall_score(y_train, oof_pred, zero_division=0))
                prec = float(precision_score(y_train, oof_pred, zero_division=0))
                f1 = float(f1_score(y_train, oof_pred, zero_division=0))
                f2 = float(fbeta_score(y_train, oof_pred, beta=2, zero_division=0))

                entry = {
                    "class_weight": str(cw),
                    "C": float(c),
                    "l1_ratio": float(l1),
                    "roc_auc": roc,
                    "pr_auc": pr,
                    "brier_score": brier,
                    "recall": rec,
                    "precision": prec,
                    "f1_score": f1,
                    "f2_score": f2,
                }
                results.append(entry)

                if roc > best_roc_auc:
                    best_roc_auc = roc
                    best_config = {
                        "C": float(c),
                        "l1_ratio": float(l1),
                        "class_weight": cw,
                        "roc_auc": roc,
                        "pr_auc": pr,
                        "brier_score": brier,
                    }

    cv_df = pd.DataFrame(results)
    return best_config, cv_df


def evaluate_training_cv_thresholds(
    y_train: np.ndarray,
    oof_probs: np.ndarray,
    candidate_thresholds: Optional[List[float]] = None,
) -> Tuple[float, float, pd.DataFrame]:
    """
    Selects optimal operating thresholds strictly using training-only
    out-of-fold predicted probabilities.
    """
    if candidate_thresholds is None:
        candidate_thresholds = [
            0.05, 0.08, 0.09, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.40, 0.50
        ]

    y_arr = np.asarray(y_train).astype(int)
    rows: List[Dict[str, Any]] = []

    best_f2 = -1.0
    best_tau_f2 = 0.50

    best_f1 = -1.0
    best_tau_f1 = 0.50

    for tau in candidate_thresholds:
        pred_bin = (oof_probs >= tau).astype(int)
        cm = confusion_matrix(y_arr, pred_bin)
        tn, fp, fn, tp = cm.ravel()
        rec = float(recall_score(y_arr, pred_bin, zero_division=0))
        prec = float(precision_score(y_arr, pred_bin, zero_division=0))
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        f1 = float(f1_score(y_arr, pred_bin, zero_division=0))
        f2 = float(fbeta_score(y_arr, pred_bin, beta=2, zero_division=0))

        rows.append({
            "threshold": tau,
            "accuracy": float(accuracy_score(y_arr, pred_bin)),
            "recall": rec,
            "specificity": spec,
            "precision": prec,
            "f1_score": f1,
            "f2_score": f2,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        })

        if f2 > best_f2:
            best_f2 = f2
            best_tau_f2 = tau

        if f1 > best_f1:
            best_f1 = f1
            best_tau_f1 = tau

    results_df = pd.DataFrame(rows)
    return best_tau_f2, best_tau_f1, results_df


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
    save_path: str,
) -> None:
    """Generates and saves a publication-quality confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_title(
        f"Elastic Net Confusion Matrix (Cutoff $\\tau = {threshold:.2f}$)\n"
        f"Test Cohort (N = {len(y_true)}: 74 Events, 723 Controls)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted 10-Year CVD Outcome", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual 10-Year CVD Outcome", fontsize=11, fontweight="bold")
    ax.set_xticklabels(["No CVD Event (0)", "Incident CVD (1)"], fontsize=10)
    ax.set_yticklabels(["No CVD Event (0)", "Incident CVD (1)"], fontsize=10)

    stats_text = (
        f"TP={tp} | FP={fp}\nFN={fn} | TN={tn}\n"
        f"Sens={tp/(tp+fn):.1%} | Spec={tn/(tn+fp):.1%}"
    )
    ax.text(
        0.03, 0.03, stats_text,
        transform=ax.transAxes,
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.9),
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str,
) -> None:
    """Generates and saves the test ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    ax.plot(
        fpr, tpr,
        color="#2b5c8f",
        lw=2.5,
        label=f"Elastic Net (ROC-AUC = {roc_auc:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Random Classifier (AUC = 0.5000)")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Receiver Operating Characteristic (ROC) Curve\n"
        "Phase 5D Elastic Net Logistic Regression (Held-Out Test N = 797)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", fontsize=10, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str,
) -> None:
    """Generates and saves the test Precision-Recall curve."""
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    baseline_prev = np.mean(y_true)

    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    ax.plot(
        rec, prec,
        color="#c0392b",
        lw=2.5,
        label=f"Elastic Net (PR-AUC = {pr_auc:.4f})",
    )
    ax.axhline(
        y=baseline_prev,
        color="gray",
        lw=1.5,
        linestyle="--",
        label=f"Test Prevalence Baseline ({baseline_prev:.2%})",
    )
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("Recall (Sensitivity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Precision-Recall (PR) Curve\n"
        "Phase 5D Elastic Net Logistic Regression (Held-Out Test N = 797)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper right", fontsize=10, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str,
) -> None:
    """Generates and saves the reliability diagram."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    cal = compute_calibration_metrics(y_true, y_prob)

    fig, (ax1, ax2) = plt.subplots(
        nrows=2, ncols=1, figsize=(7, 7.5), dpi=300,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.25}
    )

    ax1.plot(
        prob_pred, prob_true,
        marker="s", markersize=6, lw=2.0, color="#16a085",
        label=f"Elastic Net (CITL = {cal['citl']:+.4f}, Slope = {cal['calibration_slope']:.4f})",
    )
    ax1.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Perfect Calibration")
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])
    ax1.set_ylabel("Observed Proportion of Incident Events", fontsize=10, fontweight="bold")
    ax1.set_title(
        "Calibration Reliability Diagram & Risk Distribution\n"
        "Phase 5D Elastic Net Logistic Regression (Held-Out Test N = 797)",
        fontsize=12, fontweight="bold", pad=12,
    )
    ax1.legend(loc="upper left", fontsize=9, frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    text_box = (
        f"Brier Score: {cal['brier_score']:.4f}\n"
        f"Brier Skill Score: {cal['brier_skill_score']*100:+.2f}%\n"
        f"Mean Pred Risk: {cal['mean_predicted_probability']:.2%}\n"
        f"Observed Prev: {cal['observed_prevalence']:.2%}"
    )
    ax1.text(
        0.65, 0.05, text_box,
        transform=ax1.transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.9),
    )

    ax2.hist(y_prob, bins=25, color="#16a085", edgecolor="black", alpha=0.7)
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_xlabel("Predicted 10-Year Cardiovascular Risk ($P(Y=1)$)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Count", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_coefficients(
    coef_df: pd.DataFrame,
    save_path: str,
) -> None:
    """Plots and saves standardized Elastic Net logistic regression coefficients."""
    df_sorted = coef_df.sort_values("coefficient", ascending=True).copy()

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    colors = ["#c0392b" if c < 0 else "#2980b9" for c in df_sorted["coefficient"]]
    # Highlight zeroed-out features in gray
    colors = ["#7f8c8d" if abs(c) < 1e-5 else col for c, col in zip(df_sorted["coefficient"], colors)]

    bars = ax.barh(df_sorted["feature"], df_sorted["coefficient"], color=colors, edgecolor="black", alpha=0.85)
    ax.axvline(0, color="black", lw=1.2, linestyle="-")
    ax.set_xlabel("Standardized Log-Odds Coefficient (Per 1-SD Increase)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Phase 5D Elastic Net Regularized Coefficients ($C=0.1, \\text{l1\\_ratio}=0.7$)\n"
        "Framingham Heart Study Training Cohort (N = 3,186)",
        fontsize=12, fontweight="bold", pad=12,
    )
    ax.grid(True, linestyle=":", alpha=0.6, axis="x")

    # Annotate values
    for bar in bars:
        width = bar.get_width()
        ha = "left" if width >= 0 else "right"
        offset = 0.015 if width >= 0 else -0.015
        val_str = f"{width:+.4f}" if abs(width) >= 1e-4 else "0.0000 (Sparsity)"
        ax.text(
            width + offset, bar.get_y() + bar.get_height() / 2,
            val_str,
            va="center", ha=ha, fontsize=9, fontweight="bold",
        )

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Master Pipeline Runner
# ---------------------------------------------------------------------------

def train_and_evaluate_elastic_net(
    data_path: str = "data/FraminghamDataset.csv",
    output_dir: str = "reports",
    model_dir: str = "models",
    figures_dir: str = "reports/figures",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes the end-to-end Phase 5D Elastic Net training, tuning, calibration,
    evaluation, and artifact generation pipeline.
    """
    print("=" * 70)
    print("CARDIO-X Phase 5D: Elastic Net Logistic Regression Pipeline")
    print("=" * 70)

    # 1. Load data and construct cohort
    df_raw = pd.read_csv(data_path)
    eval_cohort, audit = build_primary_prevention_cohort(df_raw, return_audit=True)
    X_dict, y = extract_feature_sets(eval_cohort)

    X = X_dict["standard_bp"]
    X_train, X_test, y_train, y_test = split_dataset(
        X, y, test_size=0.20, random_state=random_state
    )

    print(f"Cohort loaded: N = {len(eval_cohort)} evaluable participants.")
    print(f"Training partition: N = {len(X_train)} (Positive: {int(y_train.sum())}, Prev: {y_train.mean():.2%})")
    print(f"Held-out test partition: N = {len(X_test)} (Positive: {int(y_test.sum())}, Prev: {y_test.mean():.2%})")

    # 2. Hyperparameter Grid Search on Training CV
    print("\n--- Tuning Hyperparameters via 5-Fold Stratified CV on Training Data ---")
    best_config, cv_results_df = tune_elastic_net_hyperparameters(
        X_train=X_train,
        y_train=y_train,
        random_state=random_state,
    )
    print(f"Best Configuration: C = {best_config['C']}, l1_ratio = {best_config['l1_ratio']}, "
          f"class_weight = {best_config['class_weight']}")
    print(f"Training CV ROC-AUC: {best_config['roc_auc']:.4f}, PR-AUC: {best_config['pr_auc']:.4f}, "
          f"Brier: {best_config['brier_score']:.4f}")

    # Save CV results
    os.makedirs(output_dir, exist_ok=True)
    cv_csv_path = os.path.join(output_dir, "elastic_net_cv_results.csv")
    cv_results_df.to_csv(cv_csv_path, index=False)
    print(f"Cross-validation search grid saved to {cv_csv_path}")

    # 3. Generate Out-of-Fold Probabilities for Best Config & Select Threshold
    print("\n--- Generating Training OOF Probabilities & Selecting Screening Threshold ---")
    cv_eval = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(X_train))

    for train_idx, val_idx in cv_eval.split(X_train, y_train):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        pipe = build_elastic_net_pipeline(
            feature_set="standard_bp",
            C=best_config["C"],
            l1_ratio=best_config["l1_ratio"],
            class_weight=best_config["class_weight"],
            max_iter=3000,
            random_state=random_state,
        )
        pipe.fit(X_tr, y_tr)
        oof_probs[val_idx] = pipe.predict_proba(X_val)[:, 1]

    opt_tau_f2, opt_tau_f1, cv_thresholds_df = evaluate_training_cv_thresholds(
        y_train=y_train.values,
        oof_probs=oof_probs,
    )
    print(f"Training CV Optimal Screening Threshold (Max F2): tau = {opt_tau_f2:.4f}")
    print(f"Training CV Optimal F1 Threshold: tau = {opt_tau_f1:.4f}")

    # 4. Train Final Model on Full Training Set
    print("\n--- Training Final Elastic Net Model on Full Training Partition ---")
    final_pipeline = build_elastic_net_pipeline(
        feature_set="standard_bp",
        C=best_config["C"],
        l1_ratio=best_config["l1_ratio"],
        class_weight=best_config["class_weight"],
        max_iter=3000,
        random_state=random_state,
    )
    final_pipeline.fit(X_train, y_train)

    # 5. Evaluate on Held-Out Test Set
    print("\n--- Evaluating Final Elastic Net Model on Held-Out Test Set (N = 797) ---")
    test_probs = final_pipeline.predict_proba(X_test)[:, 1]
    test_preds_default = final_pipeline.predict(X_test)
    test_preds_f2 = (test_probs >= opt_tau_f2).astype(int)

    metrics_default = evaluate_classification_model(
        y_true=y_test.values,
        y_prob=test_probs,
        threshold=0.50,
    )
    metrics_f2 = evaluate_classification_model(
        y_true=y_test.values,
        y_prob=test_probs,
        threshold=opt_tau_f2,
    )

    print(f"Test ROC-AUC: {metrics_default['roc_auc']:.4f}")
    print(f"Test PR-AUC:  {metrics_default['pr_auc']:.4f}")
    print(f"Test Brier:   {metrics_default['brier_score']:.4f}")
    print(f"Default Cutoff (tau = 0.50): Acc = {metrics_default['accuracy']:.4f}, "
          f"Sens = {metrics_default['sensitivity']:.4f} ({metrics_default['true_positives']}/74), "
          f"Spec = {metrics_default['specificity']:.4f} ({metrics_default['true_negatives']}/723), "
          f"Prec = {metrics_default['precision']:.4f}")
    print(f"Screening Cutoff (tau = {opt_tau_f2:.2f}): Acc = {metrics_f2['accuracy']:.4f}, "
          f"Sens = {metrics_f2['sensitivity']:.4f} ({metrics_f2['true_positives']}/74), "
          f"Spec = {metrics_f2['specificity']:.4f} ({metrics_f2['true_negatives']}/723), "
          f"Prec = {metrics_f2['precision']:.4f}, F2 = {metrics_f2['f2_score']:.4f}")

    # 6. Extract Coefficients and Analyze Regularization Effects
    clf = final_pipeline.named_steps["classifier"]
    preprocessor = final_pipeline.named_steps["preprocessor"]
    feature_names = extract_feature_names_from_preprocessor(preprocessor)
    coef_values = clf.coef_[0]
    intercept_value = float(clf.intercept_[0])

    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coef_values,
        "abs_coefficient": np.abs(coef_values),
        "zeroed_out": np.abs(coef_values) < 1e-5,
    }).sort_values("abs_coefficient", ascending=False)

    print("\n--- Standardized Elastic Net Coefficients ---")
    print(f"Intercept: {intercept_value:+.4f}")
    for _, row in coef_df.iterrows():
        zero_flag = " [ZEROED / SPARSED]" if row["zeroed_out"] else ""
        print(f"  {row['feature']:12s}: {row['coefficient']:+.4f}{zero_flag}")

    # 7. Save Model Binary
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "elastic_net_logistic_regression.joblib")
    joblib.dump(final_pipeline, model_path)
    print(f"\nTrained model serialized to: {model_path}")

    # 8. Save CSV Deliverables
    metrics_row = {
        "model_name": "ElasticNet_LogisticRegression",
        "feature_set": "standard_bp",
        "n_features": len(feature_names),
        "C": best_config["C"],
        "l1_ratio": best_config["l1_ratio"],
        "class_weight": str(best_config["class_weight"]),
        "training_cv_roc_auc": best_config["roc_auc"],
        "training_cv_pr_auc": best_config["pr_auc"],
        "training_cv_brier": best_config["brier_score"],
        "training_cv_opt_f2_threshold": opt_tau_f2,
        # Default threshold test metrics
        "test_roc_auc": metrics_default["roc_auc"],
        "test_pr_auc": metrics_default["pr_auc"],
        "test_brier_score": metrics_default["brier_score"],
        "test_brier_skill_score": metrics_default["calibration"]["brier_skill_score"],
        "test_citl": metrics_default["calibration"]["citl"],
        "test_calibration_slope": metrics_default["calibration"]["calibration_slope"],
        "test_accuracy_default": metrics_default["accuracy"],
        "test_recall_default": metrics_default["recall"],
        "test_specificity_default": metrics_default["specificity"],
        "test_precision_default": metrics_default["precision"],
        "test_npv_default": metrics_default["npv"],
        "test_f1_default": metrics_default["f1_score"],
        "test_f2_default": metrics_default["f2_score"],
        "test_tp_default": metrics_default["true_positives"],
        "test_fp_default": metrics_default["false_positives"],
        "test_tn_default": metrics_default["true_negatives"],
        "test_fn_default": metrics_default["false_negatives"],
        # Screening threshold test metrics
        "test_accuracy_opt_f2": metrics_f2["accuracy"],
        "test_recall_opt_f2": metrics_f2["recall"],
        "test_specificity_opt_f2": metrics_f2["specificity"],
        "test_precision_opt_f2": metrics_f2["precision"],
        "test_npv_opt_f2": metrics_f2["npv"],
        "test_f1_opt_f2": metrics_f2["f1_score"],
        "test_f2_opt_f2": metrics_f2["f2_score"],
        "test_tp_opt_f2": metrics_f2["true_positives"],
        "test_fp_opt_f2": metrics_f2["false_positives"],
        "test_tn_opt_f2": metrics_f2["true_negatives"],
        "test_fn_opt_f2": metrics_f2["false_negatives"],
    }
    metrics_df = pd.DataFrame([metrics_row])
    metrics_csv_path = os.path.join(output_dir, "elastic_net_metrics.csv")
    metrics_df.to_csv(metrics_csv_path, index=False)

    # Predictions and Probabilities
    preds_df = pd.DataFrame({
        "y_true": y_test.values,
        "y_pred_default": test_preds_default,
        "y_pred_opt_f2": test_preds_f2,
    })
    preds_csv_path = os.path.join(output_dir, "elastic_net_predictions.csv")
    preds_df.to_csv(preds_csv_path, index=False)

    probs_df = pd.DataFrame({
        "prob_class_0": 1.0 - test_probs,
        "prob_class_1": test_probs,
    })
    probs_csv_path = os.path.join(output_dir, "elastic_net_predicted_probabilities.csv")
    probs_df.to_csv(probs_csv_path, index=False)

    # Coefficients
    coef_csv_path = os.path.join(output_dir, "elastic_net_coefficients.csv")
    coef_df.to_csv(coef_csv_path, index=False)

    # Classification report text & markdown
    cr_text = classification_report(
        y_test.values, test_preds_f2, target_names=["No CVD (0)", "Incident CVD (1)"]
    )
    cr_txt_path = os.path.join(output_dir, "elastic_net_classification_report.txt")
    with open(cr_txt_path, "w", encoding="utf-8") as f:
        f.write("Phase 5D Elastic Net Classification Report (Cutoff tau = 0.10):\n\n")
        f.write(cr_text)

    cr_md_path = os.path.join(output_dir, "elastic_net_classification_report.md")
    with open(cr_md_path, "w", encoding="utf-8") as f:
        f.write("# Phase 5D Elastic Net Classification Report\n\n")
        f.write(f"- **Operating Cutoff:** $\\tau = {opt_tau_f2:.2f}$ (Selected via Training CV to Maximize $F_2$)\n")
        f.write(f"- **Held-Out Test N:** {len(y_test)} (74 Events, 723 Controls)\n\n")
        f.write("```\n")
        f.write(cr_text)
        f.write("\n```\n")

    # 9. Generate Diagnostic Figures (fig22 to fig26)
    os.makedirs(figures_dir, exist_ok=True)
    fig22_path = os.path.join(figures_dir, "fig22_elastic_net_confusion_matrix.png")
    fig23_path = os.path.join(figures_dir, "fig23_elastic_net_roc_curve.png")
    fig24_path = os.path.join(figures_dir, "fig24_elastic_net_precision_recall_curve.png")
    fig25_path = os.path.join(figures_dir, "fig25_elastic_net_calibration_curve.png")
    fig26_path = os.path.join(figures_dir, "fig26_elastic_net_coefficients.png")

    plot_confusion_matrix(y_test.values, test_preds_f2, opt_tau_f2, fig22_path)
    plot_roc_curve(y_test.values, test_probs, fig23_path)
    plot_precision_recall_curve(y_test.values, test_probs, fig24_path)
    plot_calibration_curve(y_test.values, test_probs, fig25_path)
    plot_coefficients(coef_df, fig26_path)

    print(f"Diagnostic plots generated in {figures_dir}:")
    print(f"  - {fig22_path}")
    print(f"  - {fig23_path}")
    print(f"  - {fig24_path}")
    print(f"  - {fig25_path}")
    print(f"  - {fig26_path}")

    print("\nPhase 5D Pipeline execution completed successfully.")
    return {
        "pipeline": final_pipeline,
        "best_config": best_config,
        "opt_tau_f2": opt_tau_f2,
        "metrics_default": metrics_default,
        "metrics_f2": metrics_f2,
        "coef_df": coef_df,
    }


def run_phase_5d_experiment() -> Dict[str, Any]:
    """Convenience entry point for running the complete Phase 5D experiment."""
    return train_and_evaluate_elastic_net()


if __name__ == "__main__":
    run_phase_5d_experiment()
