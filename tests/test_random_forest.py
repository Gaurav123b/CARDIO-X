"""
Unit test suite for CARDIO-X Random Forest baseline model (Phase 5B).

Validates model training, predictions, probability boundaries, evaluation metric
correctness, artifact persistence and reloading, train/test split isolation,
feature importances, zero target leakage, and preservation of Phase 5A artifacts.
"""

import os
from pathlib import Path
import sys
import tempfile
import unittest

# Ensure repository root is on sys.path when executed directly
_repo_root = str(Path(__file__).resolve().parent.parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    build_primary_prevention_cohort,
    extract_feature_sets,
    split_dataset,
)
from src.random_forest import (
    build_random_forest_pipeline,
    evaluate_classification_model,
    evaluate_training_cv_thresholds,
    run_phase_5b_experiment,
    run_standard_bp_benchmark,
    save_artifacts,
)


class TestRandomForestBaseline(unittest.TestCase):
    """Test suite verifying Phase 5B Random Forest baseline implementation."""

    @classmethod
    def setUpClass(cls):
        """Load Framingham dataset and prepare training/testing partitions once."""
        cls.data_path = Path("data/FraminghamDataset.csv")
        cls.has_data = cls.data_path.is_file()
        if cls.has_data:
            cls.raw_df = pd.read_csv(cls.data_path)
            cls.evaluable_df, cls.audit = build_primary_prevention_cohort(cls.raw_df, return_audit=True)
            cls.feature_sets, cls.y = extract_feature_sets(cls.evaluable_df)
            cls.X_tree = cls.feature_sets["combined_tree"]
            cls.X_train, cls.X_test, cls.y_train, cls.y_test = split_dataset(
                cls.X_tree, cls.y, test_size=0.20, random_state=42
            )

    def setUp(self):
        """Skip if dataset not present."""
        if not self.has_data:
            self.skipTest("FraminghamDataset.csv not found.")

    def test_pipeline_construction_and_training(self):
        """Verify tree pipeline construction and successful fit without errors."""
        pipeline = build_random_forest_pipeline(
            feature_set="combined_tree",
            n_estimators=100,  # fast test size
            class_weight="balanced_subsample",
            random_state=42,
        )
        self.assertIsInstance(pipeline, Pipeline)
        self.assertIn("preprocessor", pipeline.named_steps)
        self.assertIn("classifier", pipeline.named_steps)

        # Fit on training partition
        pipeline.fit(self.X_train, self.y_train)
        self.assertTrue(hasattr(pipeline.named_steps["classifier"], "classes_"))
        np.testing.assert_array_equal(pipeline.named_steps["classifier"].classes_, np.array([0, 1]))

    def test_predictions_valid_binary_labels(self):
        """Verify predictions contain valid binary classes and match test partition length."""
        pipeline = build_random_forest_pipeline(n_estimators=100, random_state=42)
        pipeline.fit(self.X_train, self.y_train)

        y_pred = pipeline.predict(self.X_test)
        self.assertEqual(len(y_pred), len(self.y_test))
        self.assertEqual(len(y_pred), 797)
        self.assertTrue(set(np.unique(y_pred)).issubset({0, 1}))

    def test_predicted_probabilities_bounds_and_normalization(self):
        """Verify probabilities are strictly bounded within [0, 1] and sum to 1.0."""
        pipeline = build_random_forest_pipeline(n_estimators=100, random_state=42)
        pipeline.fit(self.X_train, self.y_train)

        y_proba = pipeline.predict_proba(self.X_test)
        self.assertEqual(y_proba.shape, (len(self.y_test), 2))

        # Check interval [0, 1]
        self.assertTrue(np.all(y_proba >= 0.0))
        self.assertTrue(np.all(y_proba <= 1.0))

        # Check normalization (row sums == 1.0)
        row_sums = np.sum(y_proba, axis=1)
        np.testing.assert_allclose(row_sums, np.ones(len(self.y_test)), rtol=1e-5)

    def test_evaluation_metrics_calculation(self):
        """Verify calculation of all discrimination, accuracy, calibration, and feature importances."""
        pipeline = build_random_forest_pipeline(n_estimators=100, random_state=42)
        pipeline.fit(self.X_train, self.y_train)

        results = evaluate_classification_model(pipeline, self.X_test, self.y_test, feature_set="combined_tree")

        required_metrics = [
            "accuracy", "precision", "recall", "specificity", "f1_score",
            "npv", "roc_auc", "pr_auc", "brier_score",
            "true_negatives", "false_positives", "false_negatives", "true_positives"
        ]
        for m in required_metrics:
            self.assertIn(m, results, f"Missing metric: {m}")
            self.assertFalse(np.isnan(results[m]), f"Metric {m} is NaN")

        # Range checks
        self.assertTrue(0.0 <= results["accuracy"] <= 1.0)
        self.assertTrue(0.0 <= results["precision"] <= 1.0)
        self.assertTrue(0.0 <= results["recall"] <= 1.0)
        self.assertTrue(0.0 <= results["f1_score"] <= 1.0)
        self.assertTrue(0.5 <= results["roc_auc"] <= 1.0)
        self.assertTrue(0.0 <= results["pr_auc"] <= 1.0)
        self.assertTrue(0.0 <= results["brier_score"] <= 1.0)

        # Confusion matrix sum identity
        cm_sum = (
            results["true_negatives"] + results["false_positives"] +
            results["false_negatives"] + results["true_positives"]
        )
        self.assertEqual(cm_sum, 797)

        # Feature importances dataframe
        self.assertIn("feature_importances", results)
        fi_df = results["feature_importances"]
        self.assertEqual(len(fi_df), 16)
        self.assertTrue(np.all(fi_df["Importance"] >= 0.0))
        self.assertAlmostEqual(fi_df["Importance"].sum(), 1.0, places=4)

    def test_saved_model_persistence_and_reloading(self):
        """Verify model serialization via Joblib and identical reload predictions."""
        pipeline = build_random_forest_pipeline(n_estimators=100, random_state=42)
        pipeline.fit(self.X_train, self.y_train)

        orig_preds = pipeline.predict(self.X_test)
        orig_probs = pipeline.predict_proba(self.X_test)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "test_rf_model.joblib"
            joblib.dump(pipeline, model_file)
            self.assertTrue(model_file.is_file())

            # Reload model
            reloaded_pipeline = joblib.load(model_file)
            reloaded_preds = reloaded_pipeline.predict(self.X_test)
            reloaded_probs = reloaded_pipeline.predict_proba(self.X_test)

            np.testing.assert_array_equal(orig_preds, reloaded_preds)
            np.testing.assert_allclose(orig_probs, reloaded_probs, rtol=1e-5)

    def test_train_test_split_integrity(self):
        """Verify participant-level split counts, stratification, and zero index overlap."""
        self.assertEqual(len(self.X_train), 3186)
        self.assertEqual(len(self.X_test), 797)
        self.assertEqual(len(self.X_train) + len(self.X_test), 3983)

        # Stratification counts
        self.assertEqual(int(self.y_train.sum()), 295)
        self.assertEqual(int(self.y_test.sum()), 74)

        # Zero index overlap
        overlap = set(self.X_train.index).intersection(set(self.X_test.index))
        self.assertEqual(len(overlap), 0)

    def test_zero_target_leakage_in_predictors(self):
        """Verify that no prospective outcome, time, or participant identifier leaks into predictors."""
        forbidden_substrings = [
            "TIME", "PERIOD", "DEATH", "STROKE", "CVD", "CHD", "ANGINA", "HOSPMI", "MI_", "RANDID"
        ]
        for col in self.X_train.columns:
            for forbidden in forbidden_substrings:
                self.assertNotIn(
                    forbidden,
                    col,
                    f"Leakage detected: feature '{col}' matches forbidden pattern '{forbidden}'"
                )

    def test_phase_5a_artifacts_preserved(self):
        """Verify that Phase 5B did not overwrite or corrupt Phase 5A Logistic Regression deliverables."""
        lr_joblib = Path("models/logistic_regression_baseline.joblib")
        lr_metrics = Path("reports/logistic_regression_metrics.csv")
        lr_cm_fig = Path("reports/figures/fig08_lr_confusion_matrix.png")

        self.assertTrue(lr_joblib.is_file(), "Phase 5A joblib was deleted or missing!")
        self.assertTrue(lr_metrics.is_file(), "Phase 5A metrics CSV was deleted or missing!")
        self.assertTrue(lr_cm_fig.is_file(), "Phase 5A confusion matrix figure was deleted or missing!")

    def test_artifacts_and_figures_generated_cleanly(self):
        """Verify that run_phase_5b_experiment produces valid deliverables on disk."""
        output = run_phase_5b_experiment()
        self.assertEqual(output["status"], "success")

        # Verify saved joblib model exists
        model_path = Path("models/random_forest_baseline.joblib")
        self.assertTrue(model_path.is_file())
        self.assertGreater(model_path.stat().st_size, 50000)

        # Verify metrics CSV exists
        metrics_csv = Path("reports/random_forest_metrics.csv")
        self.assertTrue(metrics_csv.is_file())
        df_metrics = pd.read_csv(metrics_csv)
        self.assertEqual(len(df_metrics), 1)
        self.assertIn("ROC_AUC", df_metrics.columns)
        self.assertIn("Sensitivity_Recall", df_metrics.columns)

        # Verify prediction tables
        pred_csv = Path("reports/random_forest_predictions.csv")
        prob_csv = Path("reports/random_forest_predicted_probabilities.csv")
        fi_csv = Path("reports/random_forest_feature_importances.csv")
        self.assertTrue(pred_csv.is_file())
        self.assertTrue(prob_csv.is_file())
        self.assertTrue(fi_csv.is_file())

        df_pred = pd.read_csv(pred_csv)
        self.assertEqual(len(df_pred), 797)
        df_fi = pd.read_csv(fi_csv)
        self.assertEqual(len(df_fi), 16)

        # Verify classification reports
        self.assertTrue(Path("reports/random_forest_classification_report.txt").is_file())
        self.assertTrue(Path("reports/random_forest_classification_report.md").is_file())

        # Verify all 5 diagnostic plots exist and are valid non-empty PNGs
        expected_plots = [
            "reports/figures/fig12_rf_confusion_matrix.png",
            "reports/figures/fig13_rf_roc_curve.png",
            "reports/figures/fig14_rf_precision_recall_curve.png",
            "reports/figures/fig15_rf_calibration_curve.png",
            "reports/figures/fig16_rf_feature_importances.png",
        ]
        for plot_path in expected_plots:
            p = Path(plot_path)
            self.assertTrue(p.is_file(), f"Missing plot: {plot_path}")
            self.assertGreater(p.stat().st_size, 10000, f"Plot unexpectedly small: {plot_path}")
            with open(p, "rb") as f:
                header = f.read(8)
                self.assertEqual(header, b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic bytes: {plot_path}")

    def test_standard_bp_benchmark_matches_reported_metrics(self):
        """Verify that Random Forest on 14-feature standard_bp executes cleanly and produces expected metrics."""
        bench_out = run_standard_bp_benchmark()
        self.assertIn("eval_results", bench_out)
        res = bench_out["eval_results"]
        self.assertEqual(res["feature_set"], "standard_bp")
        self.assertEqual(res["n_test"], 797)
        self.assertAlmostEqual(res["roc_auc"], 0.7350, places=2)
        self.assertAlmostEqual(res["pr_auc"], 0.2428, places=2)
        self.assertAlmostEqual(res["brier_score"], 0.0793, places=2)

        # Confirm benchmark deliverables exist and are non-empty
        bench_csv = Path("reports/random_forest_standard_bp_metrics.csv")
        bench_model = Path("models/random_forest_standard_bp_baseline.joblib")
        bench_preds = Path("reports/random_forest_standard_bp_predictions.csv")
        bench_probs = Path("reports/random_forest_standard_bp_probabilities.csv")
        self.assertTrue(bench_csv.is_file())
        self.assertTrue(bench_model.is_file())
        self.assertTrue(bench_preds.is_file())
        self.assertTrue(bench_probs.is_file())
        self.assertEqual(len(pd.read_csv(bench_preds)), 797)

    def test_training_cv_threshold_selection_isolation(self):
        """Verify that threshold search runs strictly on training partition without test-set access."""
        # Fast 2-split test with subset of thresholds
        cv_out = evaluate_training_cv_thresholds(
            self.X_train,
            self.y_train,
            feature_set="combined_tree",
            n_splits=2,
            random_state=42,
            thresholds=[0.08, 0.18, 0.50],
        )
        self.assertIn("optimal_f1_threshold", cv_out)
        self.assertIn("optimal_f2_threshold", cv_out)
        self.assertIn("tradeoff_df", cv_out)
        self.assertEqual(len(cv_out["oof_probs"]), len(self.y_train))
        self.assertGreater(cv_out["optimal_f1_threshold"], 0.0)
        self.assertLess(cv_out["optimal_f1_threshold"], 1.0)

    def test_brier_score_interpretation_and_null_baseline(self):
        """Verify constant-prevalence baseline Brier calculation and modest relative skill score."""
        p_train = float(self.y_train.mean())
        dummy_probs = np.full(len(self.y_test), p_train)
        dummy_brier = float(np.mean((self.y_test.values - dummy_probs) ** 2))
        self.assertAlmostEqual(dummy_brier, 0.0842, places=3)

        # Baseline RF Brier score
        metrics_df = pd.read_csv("reports/random_forest_metrics.csv")
        rf_brier = float(metrics_df["Brier_Score"].iloc[0])
        self.assertAlmostEqual(rf_brier, 0.0808, places=3)

        # Assert relative improvement is modest (~4%)
        bss = (dummy_brier - rf_brier) / dummy_brier
        self.assertTrue(0.03 <= bss <= 0.06, f"Expected BSS ~4%, got {bss:.4f}")


if __name__ == "__main__":
    unittest.main()
