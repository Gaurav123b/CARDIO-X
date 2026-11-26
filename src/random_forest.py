"""
Cardio-X: Random Forest Classifier Baseline Module (Phase 5B).

Implements, trains, evaluates, and visualizes an ensemble-based Random Forest
baseline classifier for 10-year incident cardiovascular disease (CVD) risk prediction
using the verified primary-prevention Framingham Heart Study cohort.

Encapsulates tree-appropriate preprocessing (median imputation without scaling)
and ensemble classification within a single scikit-learn Pipeline to guarantee
zero data leakage between training and testing folds.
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
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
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


def build_random_forest_pipeline(
    feature_set: str = "combined_tree",
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    class_weight: Optional[str] = "balanced_subsample",
    random_state: int = 42,
    n_jobs: int = 1,
) -> Pipeline:
    """
    Constructs a unified Scikit-Learn Pipeline encapsulating tree-appropriate
    feature imputation (median for numeric, mode for categorical, no scaling)
    and Random Forest classification.

    Parameters
    ----------
    feature_set : str
        'combined_tree' (default: 16 features including derived PULSE_PRESSURE and MAP),
        or 'standard_bp' (14 features with raw SYSBP/DIABP).
    n_estimators : int
        Number of trees in the ensemble (default: 200).
    max_depth : Optional[int]
        Maximum tree depth (default: None, unconstrained).
    min_samples_split : int
        Minimum samples required to split an internal node (default: 2).
    min_samples_leaf : int
        Minimum samples required at a leaf node (default: 1).
    class_weight : Optional[str]
        'balanced_subsample' (default: weights calculated per bootstrap sample) or 'balanced'.
    random_state : int
        Deterministic random seed (default: 42).
    n_jobs : int
        Number of parallel jobs (default: 1 for macOS stability).

    Returns
    -------
    Pipeline
        Unfitted Scikit-Learn Pipeline object.
    """
    preprocessor = create_preprocessor(feature_set=feature_set, model_family="tree")
    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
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
    feature_set: str = "combined_tree",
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


def evaluate_classification_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_set: str = "combined_tree",
    model_name: str = "Random Forest (Balanced Subsample)",
) -> Dict[str, Any]:
    """
    Evaluates a trained classifier pipeline on the held-out test partition.
    Computes all standard discrimination, calibration, and feature importance metrics.

    Parameters
    ----------
    model : Pipeline
        Fitted Scikit-Learn Pipeline.
    X_test : pd.DataFrame
        Held-out test predictor matrix.
    y_test : pd.Series
        True binary test labels.
    feature_set : str
        Feature configuration used.
    model_name : str
        Label for reporting.

    Returns
    -------
    Dict[str, Any]
        Comprehensive dictionary of metric scalars, confusion matrix elements,
        feature importances, and classification reports.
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

    # Feature importances from Random Forest
    rf_clf: RandomForestClassifier = model.named_steps["classifier"]
    raw_importances = rf_clf.feature_importances_
    preprocessor = model.named_steps["preprocessor"]
    feature_names = extract_feature_names_from_preprocessor(preprocessor, feature_set)

    feat_imp_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": raw_importances,
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

    results: Dict[str, Any] = {
        "model_name": model_name,
        "feature_set": feature_set,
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
        "feature_importances": feat_imp_df,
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
    title: str = "Random Forest — Confusion Matrix (Held-Out Test Set)",
) -> None:
    """Renders an annotated clinical confusion matrix heatmap."""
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
        cmap="Greens",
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
    title: str = "Random Forest — Receiver Operating Characteristic (ROC)",
) -> None:
    """Renders the ROC curve with sensitivity, specificity, and reference diagonal."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(
        fpr,
        tpr,
        color="#2ca02c",
        lw=2.5,
        label=f"Random Forest (AUC = {roc_auc:.4f})",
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
    title: str = "Random Forest — Precision-Recall Curve",
) -> None:
    """Renders the Precision-Recall curve with baseline positive prevalence."""
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    no_skill_prevalence = float(y_test.mean())

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(
        recall,
        precision,
        color="#1f77b4",
        lw=2.5,
        label=f"Random Forest (PR-AUC = {pr_auc:.4f})",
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
    title: str = "Random Forest — Probability Calibration & Reliability",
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
        marker="s",
        linewidth=2,
        color="#2ca02c",
        label=f"Random Forest (Brier = {brier_score:.4f})",
    )
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#7f7f7f", label="Perfect Calibration")
    ax1.set_ylabel("Observed Event Proportion", fontsize=11, fontweight="bold")
    ax1.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=10, frameon=True)

    # Lower panel: Probability distribution histogram
    ax2.hist(y_prob, bins=20, range=(0, 1), color="#2ca02c", edgecolor="black", alpha=0.7)
    ax2.set_xlabel("Mean Predicted 10-Year Probability", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Count", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_feature_importances(
    feat_imp_df: pd.DataFrame,
    output_path: Path,
    title: str = "Random Forest — Gini Feature Importances (Top Clinical Predictors)",
) -> None:
    """Renders horizontal bar chart of Random Forest feature importances."""
    fig, ax = plt.subplots(figsize=(8.5, 6.5))

    plot_df = feat_imp_df.sort_values(by="Importance", ascending=True)
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(plot_df)))

    bars = ax.barh(plot_df["Feature"], plot_df["Importance"], color=colors, edgecolor="black", height=0.65)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Mean Decrease in Impurity (Gini Importance)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5, axis="x")

    # Add numeric percentage labels
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.002,
            bar.get_y() + bar.get_height() / 2.0,
            f"{width * 100:.1f}%",
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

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
    Serializes model pipeline, evaluation tables, predictions, feature importances,
    and markdown reports without overwriting Phase 5A artifacts.

    Returns
    -------
    Dict[str, Path]
        Mapping of artifact identifiers to saved file paths.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    artifacts: Dict[str, Path] = {}

    # 1. Save trained pipeline (preserve existing artifact if present)
    model_path = models_dir / "random_forest_baseline.joblib"
    if not model_path.is_file():
        joblib.dump(model, model_path)
    artifacts["model_joblib"] = model_path

    # 2. Evaluation metrics table
    metrics_summary = pd.DataFrame([
        {
            "Model": eval_results["model_name"],
            "Feature_Set": eval_results["feature_set"],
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

    metrics_csv_reports = reports_dir / "random_forest_metrics.csv"
    metrics_csv_models = models_dir / "random_forest_metrics.csv"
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

    pred_csv_path = reports_dir / "random_forest_predictions.csv"
    pred_df.to_csv(pred_csv_path, index=False)
    artifacts["predictions_csv"] = pred_csv_path

    prob_csv_path = reports_dir / "random_forest_predicted_probabilities.csv"
    pred_df[["sample_index", "predicted_probability_negative", "predicted_probability_positive"]].to_csv(
        prob_csv_path, index=False
    )
    artifacts["probabilities_csv"] = prob_csv_path

    # 4. Feature importances table
    feat_imp_csv_reports = reports_dir / "random_forest_feature_importances.csv"
    eval_results["feature_importances"].to_csv(feat_imp_csv_reports, index=False)
    artifacts["feature_importances_csv"] = feat_imp_csv_reports

    # 5. Classification report
    report_txt_path = reports_dir / "random_forest_classification_report.txt"
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write(eval_results["classification_report_text"])
    artifacts["classification_report_txt"] = report_txt_path

    report_md_path = reports_dir / "random_forest_classification_report.md"
    report_md_lines = [
        "# Cardio-X: Random Forest Classifier Baseline Report (Phase 5B)",
        "\n> **Model:** Random Forest Classifier (Scikit-Learn, `n_estimators=200`, `class_weight='balanced_subsample'`, `random_state=42`)",
        f"> **Feature Set:** `{eval_results['feature_set']}` (16 baseline continuous and categorical features)",
        f"> **Evaluation Cohort:** Primary-Prevention Held-Out Test Set ($N = {eval_results['n_test']}$, {eval_results['n_positives']} events, {eval_results['n_negatives']} controls)",
        "\n## 1. Discrimination & Clinical Risk Metrics\n",
        "| Metric | Value | Clinical Interpretation |",
        "| :--- | :---: | :--- |",
        f"| **ROC-AUC** | **{eval_results['roc_auc']:.4f}** | Ensemble ranking capacity across all decision thresholds |",
        f"| **PR-AUC (Average Precision)** | **{eval_results['pr_auc']:.4f}** | Area under the precision-recall curve (Baseline prevalence = {eval_results['prevalence']:.4f}) |",
        f"| **Sensitivity / Recall** | **{eval_results['recall']:.4f}** | Proportion of true 10-year CVD events detected |",
        f"| **Specificity** | **{eval_results['specificity']:.4f}** | Proportion of event-free controls correctly classified |",
        f"| **Precision (PPV)** | **{eval_results['precision']:.4f}** | Positive Predictive Value: probability that flagged subject experiences event |",
        f"| **Negative Predictive Value (NPV)** | **{eval_results['npv']:.4f}** | Probability that an unflagged subject remains event-free |",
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
        "\n## 4. Gini Feature Importances (Top Clinical Predictors)\n",
        "| Rank | Feature | Importance | Relative Contribution |",
        "| :---: | :--- | :---: | :---: |",
    ]
    for idx, row in eval_results["feature_importances"].iterrows():
        report_md_lines.append(
            f"| {idx + 1} | `{row['Feature']}` | {row['Importance']:.4f} | {row['Importance'] * 100:.2f}% |"
        )

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_md_lines))
    artifacts["classification_report_md"] = report_md_path

    return artifacts


def run_phase_5b_experiment(
    data_path: str = "data/FraminghamDataset.csv",
    feature_set: str = "combined_tree",
    reports_figures_dir: str = "reports/figures",
    reports_dir: str = "reports",
    models_dir: str = "models",
) -> Dict[str, Any]:
    """
    Orchestrates the complete Phase 5B Random Forest experiment:
    1. Loads raw dataset and reconstructs verified primary-prevention cohort.
    2. Extracts leak-free baseline feature sets and target.
    3. Reuses exact stratified 80:20 train/test split.
    4. Builds tree-appropriate Scikit-Learn Pipeline (median imputation, unscaled).
    5. Fits Random Forest on training fold only (N=3,186).
    6. Evaluates model on untouched held-out test partition (N=797).
    7. Generates high-resolution diagnostic plots (confusion matrix, ROC, PR, calibration, feature importance).
    8. Serializes artifacts to models/ and reports/ without modifying Phase 5A files.

    Returns
    -------
    Dict[str, Any]
        Dictionary with execution status, evaluation results, and artifact paths.
    """
    raw_df = pd.read_csv(data_path)
    evaluable_df, audit = build_primary_prevention_cohort(raw_df, return_audit=True)
    feature_sets, y = extract_feature_sets(evaluable_df)

    # Use designated tree feature set (combined_tree, 16 features)
    X = feature_sets[feature_set]
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.20, random_state=42)

    # Build and train balanced subsample Random Forest pipeline
    pipeline = build_random_forest_pipeline(
        feature_set=feature_set,
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )
    pipeline.fit(X_train, y_train)

    # Evaluate on held-out test set
    eval_results = evaluate_classification_model(
        pipeline,
        X_test,
        y_test,
        feature_set=feature_set,
        model_name="Random Forest (Balanced Subsample Baseline)",
    )

    # Generate and save 5 diagnostic figures
    fig_dir = Path(reports_figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cm_path = fig_dir / "fig12_rf_confusion_matrix.png"
    roc_path = fig_dir / "fig13_rf_roc_curve.png"
    pr_path = fig_dir / "fig14_rf_precision_recall_curve.png"
    cal_path = fig_dir / "fig15_rf_calibration_curve.png"
    fi_path = fig_dir / "fig16_rf_feature_importances.png"

    plot_confusion_matrix(eval_results["confusion_matrix"], cm_path)
    plot_roc_curve(y_test, eval_results["y_prob_pos"], eval_results["roc_auc"], roc_path)
    plot_precision_recall_curve(y_test, eval_results["y_prob_pos"], eval_results["pr_auc"], pr_path)
    plot_calibration_curve(y_test, eval_results["y_prob_pos"], eval_results["brier_score"], cal_path)
    plot_feature_importances(eval_results["feature_importances"], fi_path)

    saved_plots = {
        "confusion_matrix": cm_path,
        "roc_curve": roc_path,
        "precision_recall_curve": pr_path,
        "calibration_curve": cal_path,
        "feature_importances": fi_path,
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


def evaluate_training_cv_thresholds(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_set: str = "combined_tree",
    n_splits: int = 5,
    random_state: int = 42,
    thresholds: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Evaluates probability decision thresholds strictly on training folds via
    Stratified K-Fold Cross-Validation, preventing test-set leakage.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training predictor matrix.
    y_train : pd.Series
        Training target labels.
    feature_set : str
        Feature configuration ('combined_tree' or 'standard_bp').
    n_splits : int
        Number of cross-validation folds (default: 5).
    random_state : int
        Deterministic seed for fold splitting.
    thresholds : Optional[List[float]]
        Threshold candidates to evaluate.

    Returns
    -------
    Dict[str, Any]
        Dictionary with out-of-fold metrics, threshold trade-off DataFrame,
        optimal F1 threshold, and optimal F2 threshold.
    """
    if thresholds is None:
        thresholds = [0.05, 0.08, 0.0928, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.40, 0.50]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(y_train))

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        fold_X_tr = X_train.iloc[train_idx]
        fold_y_tr = y_train.iloc[train_idx]
        fold_X_va = X_train.iloc[val_idx]

        pipe = build_random_forest_pipeline(
            feature_set=feature_set,
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=random_state + fold,
            n_jobs=1,
        )
        pipe.fit(fold_X_tr, fold_y_tr)
        oof_probs[val_idx] = pipe.predict_proba(fold_X_va)[:, 1]

    oof_roc_auc = float(roc_auc_score(y_train, oof_probs))
    oof_pr_auc = float(average_precision_score(y_train, oof_probs))
    oof_brier = float(brier_score_loss(y_train, oof_probs))

    records = []
    for th in thresholds:
        preds = (oof_probs >= th).astype(int)
        rec = float(recall_score(y_train, preds, zero_division=0))
        prec = float(precision_score(y_train, preds, zero_division=0))
        f1 = float(f1_score(y_train, preds, zero_division=0))
        cm = confusion_matrix(y_train, preds)
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        # F2 score weights recall 2x more than precision (clinical screening standard)
        f2 = float((5 * prec * rec) / (4 * prec + rec)) if (4 * prec + rec) > 0 else 0.0

        records.append({
            "threshold": th,
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "specificity": round(spec, 4),
            "f1_score": round(f1, 4),
            "f2_score": round(f2, 4),
            "true_positives": tp,
            "false_positives": fp,
        })

    tradeoff_df = pd.DataFrame(records)
    best_f1_row = tradeoff_df.loc[tradeoff_df["f1_score"].idxmax()]
    best_f2_row = tradeoff_df.loc[tradeoff_df["f2_score"].idxmax()]

    return {
        "oof_roc_auc": round(oof_roc_auc, 4),
        "oof_pr_auc": round(oof_pr_auc, 4),
        "oof_brier": round(oof_brier, 4),
        "tradeoff_df": tradeoff_df,
        "optimal_f1_threshold": float(best_f1_row["threshold"]),
        "optimal_f1_value": float(best_f1_row["f1_score"]),
        "optimal_f2_threshold": float(best_f2_row["threshold"]),
        "optimal_f2_value": float(best_f2_row["f2_score"]),
        "oof_probs": oof_probs,
    }


def run_standard_bp_benchmark(
    data_path: Path = Path("data/FraminghamDataset.csv"),
    reports_dir: Path = Path("reports"),
) -> Dict[str, Any]:
    """
    Evaluates Random Forest on the identical 14-feature standard_bp configuration
    used in Phase 5A (Logistic Regression), establishing a controlled benchmark.
    Saves metrics to reports/random_forest_standard_bp_metrics.csv without
    modifying baseline files.
    """
    raw_df = pd.read_csv(data_path)
    evaluable_df, audit = build_primary_prevention_cohort(raw_df, return_audit=True)
    feature_sets, y = extract_feature_sets(evaluable_df)

    X_std = feature_sets["standard_bp"]
    X_train, X_test, y_train, y_test = split_dataset(X_std, y, test_size=0.20, random_state=42)

    pipeline = build_random_forest_pipeline(
        feature_set="standard_bp",
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )
    pipeline.fit(X_train, y_train)

    eval_results = evaluate_classification_model(
        pipeline,
        X_test,
        y_test,
        feature_set="standard_bp",
        model_name="Random Forest (Balanced Subsample Standard BP Benchmark)",
    )

    metrics_df = pd.DataFrame([
        {
            "Model": eval_results["model_name"],
            "Feature_Set": eval_results["feature_set"],
            "Dataset": "Framingham Baseline Primary-Prevention",
            "N_Train": len(y_train),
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

    out_csv = Path(reports_dir) / "random_forest_standard_bp_metrics.csv"
    metrics_df.to_csv(out_csv, index=False)

    # Save benchmark model artifact without overwriting combined_tree baseline (preserve if exists)
    models_path = Path("models")
    models_path.mkdir(parents=True, exist_ok=True)
    bench_model_path = models_path / "random_forest_standard_bp_baseline.joblib"
    if not bench_model_path.is_file():
        joblib.dump(pipeline, bench_model_path)

    # Save benchmark predictions table
    bench_pred_df = pd.DataFrame({
        "sample_index": X_test.index,
        "true_label": y_test.values,
        "predicted_label": eval_results["y_pred"],
        "predicted_probability_negative": np.round(eval_results["y_prob_neg"], 6),
        "predicted_probability_positive": np.round(eval_results["y_prob_pos"], 6),
    })
    bench_pred_csv = Path(reports_dir) / "random_forest_standard_bp_predictions.csv"
    bench_pred_df.to_csv(bench_pred_csv, index=False)

    # Save benchmark probabilities table
    bench_prob_csv = Path(reports_dir) / "random_forest_standard_bp_probabilities.csv"
    bench_pred_df[["sample_index", "predicted_probability_negative", "predicted_probability_positive"]].to_csv(
        bench_prob_csv, index=False
    )

    return {
        "pipeline": pipeline,
        "eval_results": eval_results,
        "metrics_csv": out_csv,
        "model_joblib": bench_model_path,
        "predictions_csv": bench_pred_csv,
        "probabilities_csv": bench_prob_csv,
    }


if __name__ == "__main__":
    out = run_phase_5b_experiment()
    res = out["eval_results"]
    print("=" * 70)
    print("CARDIO-X PHASE 5B: RANDOM FOREST CLASSIFIER EVALUATION")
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
    print("-" * 70)
    print("Top 5 Clinical Predictors by Gini Importance:")
    for idx, row in res["feature_importances"].head(5).iterrows():
        print(f"  {idx + 1}. {row['Feature']:<16}: {row['Importance'] * 100:.2f}%")
    print("=" * 70)
