"""
Cardio-X: Logistic Regression Baseline Model Module (Phase 5A).

Implements, trains, evaluates, and visualizes a clinical-grade Logistic Regression
baseline model for 10-year incident cardiovascular disease (CVD) risk prediction
using the verified primary-prevention Framingham Heart Study cohort.

Strictly encapsulates preprocessing and classification within a single scikit-learn
Pipeline to guarantee zero data leakage between training and testing folds.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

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
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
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
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    build_primary_prevention_cohort,
    create_preprocessor,
    extract_feature_sets,
    split_dataset,
)


def build_logistic_regression_pipeline(
    feature_set: str = "standard_bp",
    class_weight: Optional[str] = "balanced",
    random_state: int = 42,
    max_iter: int = 1000,
    C: float = 1.0,
    solver: str = "lbfgs",
) -> Pipeline:
    """
    Constructs a unified Scikit-Learn Pipeline encapsulating feature imputation,
    robust scaling, and Logistic Regression classification.

    Parameters
    ----------
    feature_set : str
        'standard_bp' (default: raw SYSBP/DIABP) or 'hemodynamic' (PULSE_PRESSURE/MAP).
    class_weight : Optional[str]
        'balanced' (default: weights inversely proportional to class frequencies) or None.
    random_state : int
        Deterministic random seed (default: 42).
    max_iter : int
        Maximum solver optimization iterations (default: 1000).
    C : float
        Inverse regularization strength (default: 1.0).
    solver : str
        Optimization algorithm (default: 'lbfgs').

    Returns
    -------
    Pipeline
        Unfitted Scikit-Learn Pipeline object.
    """
    preprocessor = create_preprocessor(feature_set=feature_set, model_family="linear")
    classifier = LogisticRegression(
        C=C,
        solver=solver,
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return pipeline


def evaluate_classification_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Logistic Regression (Balanced)",
) -> Dict[str, Any]:
    """
    Evaluates a trained classifier pipeline on the held-out test partition.
    Computes all standard clinical and discrimination metrics.

    Parameters
    ----------
    model : Pipeline
        Fitted Scikit-Learn Pipeline.
    X_test : pd.DataFrame
        Held-out test predictor matrix.
    y_test : pd.Series
        True binary test labels.
    model_name : str
        Label for reporting.

    Returns
    -------
    Dict[str, Any]
        Comprehensive dictionary of metric scalars, confusion matrix elements,
        prediction arrays, and classification reports.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    y_prob_pos = y_proba[:, 1]
    y_prob_neg = y_proba[:, 0]

    # Discrimination & threshold metrics
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    roc_auc = float(roc_auc_score(y_test, y_prob_pos))
    pr_auc = float(average_precision_score(y_test, y_prob_pos))
    brier = float(brier_score_loss(y_test, y_prob_pos))

    # Confusion matrix breakdown
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

    cls_report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cls_report_text = classification_report(y_test, y_pred, zero_division=0)

    results: Dict[str, Any] = {
        "model_name": model_name,
        "n_test": len(y_test),
        "n_positives": int(y_test.sum()),
        "n_negatives": int((y_test == 0).sum()),
        "prevalence": float(y_test.mean()),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1_score": round(f1, 4),
        "npv": round(npv, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "y_prob_pos": y_prob_pos,
        "y_prob_neg": y_prob_neg,
        "classification_report_dict": cls_report_dict,
        "classification_report_text": cls_report_text,
    }
    return results


def plot_confusion_matrix(
    cm: np.ndarray,
    output_path: Path,
    title: str = "Logistic Regression — Confusion Matrix (Held-Out Test Set)",
) -> None:
    """Renders a clinical confusion matrix with counts and percentages."""
    tn, fp, fn, tp = cm.ravel()
    total = np.sum(cm)

    group_names = ["True Negative (TN)", "False Positive (FP)", "False Negative (FN)", "True Positive (TP)"]
    group_counts = [f"{v:,}" for v in [tn, fp, fn, tp]]
    group_percentages = [f"{v / total * 100:.2f}%" for v in [tn, fp, fn, tp]]

    labels = [
        f"{name}\n{count}\n({pct})"
        for name, count, pct in zip(group_names, group_counts, group_percentages)
    ]
    labels = np.asarray(labels).reshape(2, 2)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        ax=ax,
        linewidths=1.5,
        linecolor="black",
        annot_kws={"fontsize": 11, "fontweight": "bold"},
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted 10-Year CVD Outcome", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("True 10-Year CVD Outcome", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_xticklabels(["0 (No CVD)", "1 (CVD Event)"], fontsize=10)
    ax.set_yticklabels(["0 (No CVD)", "1 (CVD Event)"], fontsize=10)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_roc_curve(
    y_test: pd.Series,
    y_prob: np.ndarray,
    roc_auc: float,
    output_path: Path,
    title: str = "Logistic Regression — Receiver Operating Characteristic (ROC)",
) -> None:
    """Renders the ROC curve with sensitivity, specificity, and reference diagonal."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(
        fpr,
        tpr,
        color="#1f77b4",
        lw=2.5,
        label=f"Logistic Regression (AUC = {roc_auc:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.5000)")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=10, frameon=True)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_precision_recall_curve(
    y_test: pd.Series,
    y_prob: np.ndarray,
    pr_auc: float,
    output_path: Path,
    title: str = "Logistic Regression — Precision-Recall Curve",
) -> None:
    """Renders the Precision-Recall curve with baseline positive prevalence."""
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    no_skill_prevalence = float(y_test.mean())

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(
        recall,
        precision,
        color="#2ca02c",
        lw=2.5,
        label=f"Logistic Regression (PR-AUC = {pr_auc:.4f})",
    )
    ax.axhline(
        y=no_skill_prevalence,
        color="#d62728",
        linestyle="--",
        lw=1.5,
        label=f"No-Skill Baseline (Prevalence = {no_skill_prevalence:.4f})",
    )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall (Sensitivity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=10, frameon=True)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_calibration_curve(
    y_test: pd.Series,
    y_prob: np.ndarray,
    brier_score: float,
    output_path: Path,
    title: str = "Logistic Regression — Probability Calibration & Reliability",
) -> None:
    """Renders the probability calibration curve and predicted risk distribution."""
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=8, strategy="uniform")

    fig, (ax1, ax2) = plt.subplots(
        nrows=2, ncols=1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )

    # Upper panel: Reliability diagram
    ax1.plot(
        prob_pred,
        prob_true,
        marker="o",
        linewidth=2,
        color="#9467bd",
        label=f"Logistic Regression (Brier = {brier_score:.4f})",
    )
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#7f7f7f", label="Perfect Calibration")
    ax1.set_ylabel("Observed Event Proportion", fontsize=11, fontweight="bold")
    ax1.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=10, frameon=True)

    # Lower panel: Probability distribution histogram
    ax2.hist(y_prob, bins=20, range=(0, 1), color="#9467bd", edgecolor="black", alpha=0.7)
    ax2.set_xlabel("Mean Predicted 10-Year Probability", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Count", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_artifacts(
    model: Pipeline,
    eval_results: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    models_dir: Path = Path("models"),
    reports_dir: Path = Path("reports"),
) -> Dict[str, Path]:
    """
    Serializes model pipeline, evaluation tables, predictions, and reports.

    Returns
    -------
    Dict[str, Path]
        Mapping of artifact identifiers to saved file paths.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    artifacts: Dict[str, Path] = {}

    # 1. Save trained pipeline
    model_path = models_dir / "logistic_regression_baseline.joblib"
    joblib.dump(model, model_path)
    artifacts["model_joblib"] = model_path

    # 2. Evaluation metrics table
    metrics_summary = pd.DataFrame([
        {
            "Model": eval_results["model_name"],
            "Dataset": "Framingham Baseline Primary-Prevention",
            "N_Train": 3186,
            "N_Test": eval_results["n_test"],
            "Positives_Test": eval_results["n_positives"],
            "Negatives_Test": eval_results["n_negatives"],
            "Test_Prevalence": eval_results["prevalence"],
            "Accuracy": eval_results["accuracy"],
            "Sensitivity_Recall": eval_results["recall"],
            "Specificity": eval_results["specificity"],
            "Precision_PPV": eval_results["precision"],
            "NPV": eval_results["npv"],
            "F1_Score": eval_results["f1_score"],
            "ROC_AUC": eval_results["roc_auc"],
            "PR_AUC": eval_results["pr_auc"],
            "Brier_Score": eval_results["brier_score"],
            "True_Negatives": eval_results["true_negatives"],
            "False_Positives": eval_results["false_positives"],
            "False_Negatives": eval_results["false_negatives"],
            "True_Positives": eval_results["true_positives"],
        }
    ])

    metrics_csv_reports = reports_dir / "logistic_regression_metrics.csv"
    metrics_csv_models = models_dir / "logistic_regression_metrics.csv"
    metrics_summary.to_csv(metrics_csv_reports, index=False)
    metrics_summary.to_csv(metrics_csv_models, index=False)
    artifacts["metrics_csv"] = metrics_csv_reports

    # 3. Test-set predictions and probabilities
    pred_df = pd.DataFrame({
        "sample_index": X_test.index,
        "true_label": y_test.values,
        "predicted_label": eval_results["y_pred"],
        "predicted_probability_negative": np.round(eval_results["y_prob_neg"], 6),
        "predicted_probability_positive": np.round(eval_results["y_prob_pos"], 6),
    })

    pred_csv_path = reports_dir / "logistic_regression_predictions.csv"
    pred_df.to_csv(pred_csv_path, index=False)
    artifacts["predictions_csv"] = pred_csv_path

    prob_csv_path = reports_dir / "logistic_regression_predicted_probabilities.csv"
    pred_df[["sample_index", "predicted_probability_negative", "predicted_probability_positive"]].to_csv(
        prob_csv_path, index=False
    )
    artifacts["probabilities_csv"] = prob_csv_path

    # 4. Classification report
    report_txt_path = reports_dir / "logistic_regression_classification_report.txt"
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write(eval_results["classification_report_text"])
    artifacts["classification_report_txt"] = report_txt_path

    report_md_path = reports_dir / "logistic_regression_classification_report.md"
    report_md_lines = [
        "# Cardio-X: Logistic Regression Baseline Classification Report",
        "\n> **Model:** Logistic Regression (Scikit-Learn, `class_weight='balanced'`, `random_state=42`)",
        f"> **Evaluation Cohort:** Primary-Prevention Held-Out Test Set ($N = {eval_results['n_test']}$, {eval_results['n_positives']} events, {eval_results['n_negatives']} controls)",
        "\n## 1. Primary Discrimination & Clinical Risk Metrics\n",
        "| Metric | Value | Clinical Interpretation |",
        "| :--- | :---: | :--- |",
        f"| **ROC-AUC** | **{eval_results['roc_auc']:.4f}** | Discrimination capacity across all operational risk cutoffs |",
        f"| **PR-AUC (Average Precision)** | **{eval_results['pr_auc']:.4f}** | Precision across recall spectrum (Baseline prevalence = {eval_results['prevalence']:.4f}) |",
        f"| **Sensitivity / Recall** | **{eval_results['recall']:.4f}** | Proportion of true 10-year CVD events correctly flagged |",
        f"| **Specificity** | **{eval_results['specificity']:.4f}** | Proportion of event-free controls correctly ruled out |",
        f"| **Precision (PPV)** | **{eval_results['precision']:.4f}** | Probability that a flagged individual truly experiences an event |",
        f"| **Negative Predictive Value (NPV)** | **{eval_results['npv']:.4f}** | Probability that an unflagged individual remains event-free |",
        f"| **Accuracy** | **{eval_results['accuracy']:.4f}** | Overall fraction of correct classifications |",
        f"| **F1-Score** | **{eval_results['f1_score']:.4f}** | Harmonic mean of precision and recall |",
        f"| **Brier Score** | **{eval_results['brier_score']:.4f}** | Mean squared probability error (Lower is superior) |",
        "\n## 2. Confusion Matrix Values\n",
        "| | Predicted Negative (0) | Predicted Positive (1) | Total |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Actual Negative (0)** | **{eval_results['true_negatives']} (TN)** | **{eval_results['false_positives']} (FP)** | {eval_results['n_negatives']} |",
        f"| **Actual Positive (1)** | **{eval_results['false_negatives']} (FN)** | **{eval_results['true_positives']} (TP)** | {eval_results['n_positives']} |",
        f"| **Total** | {eval_results['true_negatives'] + eval_results['false_negatives']} | {eval_results['false_positives'] + eval_results['true_positives']} | {eval_results['n_test']} |",
        "\n## 3. Scikit-Learn Classification Report Output\n",
        "```text",
        eval_results["classification_report_text"],
        "```",
    ]
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_md_lines))
    artifacts["classification_report_md"] = report_md_path

    return artifacts


def run_phase_5a_experiment(
    data_path: str = "data/FraminghamDataset.csv",
    reports_figures_dir: str = "reports/figures",
    reports_dir: str = "reports",
    models_dir: str = "models",
) -> Dict[str, Any]:
    """
    Orchestrates the complete Phase 5A Logistic Regression baseline experiment:
    1. Loads raw dataset and constructs primary-prevention cohort.
    2. Extracts leak-free baseline feature sets and target.
    3. Executes stratified 80:20 train/test split.
    4. Fits Scikit-Learn Logistic Regression pipeline on training set.
    5. Evaluates model on untouched held-out test partition.
    6. Generates high-resolution diagnostic plots.
    7. Serializes artifacts to models/ and reports/.

    Returns
    -------
    Dict[str, Any]
        Dictionary with execution status, evaluation results, and artifact paths.
    """
    raw_df = pd.read_csv(data_path)
    evaluable_df, audit = build_primary_prevention_cohort(raw_df, return_audit=True)
    feature_sets, y = extract_feature_sets(evaluable_df)

    # Use primary clinical baseline feature set (standard_bp)
    X = feature_sets["standard_bp"]
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.20, random_state=42)

    # Build and train balanced baseline model
    pipeline = build_logistic_regression_pipeline(
        feature_set="standard_bp",
        class_weight="balanced",
        random_state=42,
        max_iter=1000,
    )
    pipeline.fit(X_train, y_train)

    # Evaluate on held-out test set
    eval_results = evaluate_classification_model(
        pipeline, X_test, y_test, model_name="Logistic Regression (Balanced Baseline)"
    )

    # Generate and save 4 diagnostic figures
    fig_dir = Path(reports_figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cm_path = fig_dir / "fig08_lr_confusion_matrix.png"
    roc_path = fig_dir / "fig09_lr_roc_curve.png"
    pr_path = fig_dir / "fig10_lr_precision_recall_curve.png"
    cal_path = fig_dir / "fig11_lr_calibration_curve.png"

    plot_confusion_matrix(eval_results["confusion_matrix"], cm_path)
    plot_roc_curve(y_test, eval_results["y_prob_pos"], eval_results["roc_auc"], roc_path)
    plot_precision_recall_curve(y_test, eval_results["y_prob_pos"], eval_results["pr_auc"], pr_path)
    plot_calibration_curve(y_test, eval_results["y_prob_pos"], eval_results["brier_score"], cal_path)

    saved_plots = {
        "confusion_matrix": cm_path,
        "roc_curve": roc_path,
        "precision_recall_curve": pr_path,
        "calibration_curve": cal_path,
    }

    # Save artifacts
    artifacts = save_artifacts(
        model=pipeline,
        eval_results=eval_results,
        X_test=X_test,
        y_test=y_test,
        models_dir=Path(models_dir),
        reports_dir=Path(reports_dir),
    )

    return {
        "status": "success",
        "pipeline": pipeline,
        "eval_results": eval_results,
        "artifacts": artifacts,
        "plots": saved_plots,
        "train_shape": X_train.shape,
        "test_shape": X_test.shape,
    }


if __name__ == "__main__":
    out = run_phase_5a_experiment()
    res = out["eval_results"]
    print("=" * 70)
    print("CARDIO-X PHASE 5A: LOGISTIC REGRESSION BASELINE EVALUATION")
    print("=" * 70)
    print(f"Accuracy         : {res['accuracy']:.4f}")
    print(f"Sensitivity/Rec  : {res['recall']:.4f} ({res['true_positives']}/{res['n_positives']})")
    print(f"Specificity      : {res['specificity']:.4f} ({res['true_negatives']}/{res['n_negatives']})")
    print(f"Precision (PPV)  : {res['precision']:.4f}")
    print(f"NPV              : {res['npv']:.4f}")
    print(f"F1-Score         : {res['f1_score']:.4f}")
    print(f"ROC-AUC          : {res['roc_auc']:.4f}")
    print(f"PR-AUC           : {res['pr_auc']:.4f}")
    print(f"Brier Score      : {res['brier_score']:.4f}")
    print(f"Confusion Matrix : TN={res['true_negatives']}, FP={res['false_positives']}, FN={res['false_negatives']}, TP={res['true_positives']}")
    print("=" * 70)
