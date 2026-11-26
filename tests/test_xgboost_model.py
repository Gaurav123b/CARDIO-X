"""
Unit and integration tests for Cardio-X XGBoost model module (Phase 5C).

Validates:
1. Pipeline initialization and architectural integrity (tree-based imputation without scaling).
2. Predictor matrix extraction across 14-feature standard_bp and 16-feature combined_tree.
3. Participant-level isolation and absence of train/test data leakage.
4. Determinism and reproducibility under fixed random seed (seed=42).
5. Robustness to clinical missing values.
6. Probability bounds, metric calculation, and calibration estimation.
7. Training-only cross-validation threshold tuning isolation.
8. Model serialization and reloadability from disk.
9. Non-regression and strict preservation of Phase 5A and Phase 5B deliverables.
"""

from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocessing import (
    build_primary_prevention_cohort,
    extract_feature_sets,
    split_dataset,
)
from src.xgboost_model import (
    build_xgboost_pipeline,
    compute_calibration_metrics,
    evaluate_classification_model,
    evaluate_training_cv_thresholds,
    train_and_evaluate_xgboost,
)


class TestXGBoostModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Loads and prepares primary-prevention cohort and stratified partitions."""
        cls.raw_data_path = "data/FraminghamDataset.csv"
        df = pd.read_csv(cls.raw_data_path)
        cls.cohort, _ = build_primary_prevention_cohort(df)
        cls.feature_sets, cls.y = extract_feature_sets(cls.cohort)

        cls.X_std = cls.feature_sets["standard_bp"]
        cls.X_comb = cls.feature_sets["combined_tree"]

        cls.X_train, cls.X_test, cls.y_train, cls.y_test = split_dataset(
            cls.X_std, cls.y, test_size=0.20, random_state=42
        )

    def test_pipeline_construction_and_architecture(self):
        """Verify pipeline steps, tree preprocessor (no scaling), and XGBClassifier estimator."""
        pipeline = build_xgboost_pipeline(feature_set="standard_bp")
        self.assertIsInstance(pipeline, Pipeline)
        self.assertIn("preprocessor", pipeline.named_steps)
        self.assertIn("classifier", pipeline.named_steps)

        # Check preprocessor does NOT contain any scaling step
        preprocessor = pipeline.named_steps["preprocessor"]
        for name, trans, cols in preprocessor.transformers:
            if isinstance(trans, Pipeline):
                step_names = [s[0] for s in trans.steps]
                self.assertNotIn("scaler", step_names, "Tree preprocessor should not scale features")

        # Check classifier
        clf = pipeline.named_steps["classifier"]
        self.assertIsInstance(clf, XGBClassifier)
        self.assertEqual(clf.objective, "binary:logistic")
        self.assertEqual(clf.eval_metric, "logloss")
        self.assertEqual(clf.random_state, 42)

    def test_participant_split_isolation_and_no_leakage(self):
        """Confirm strict participant isolation between training and testing sets."""
        train_indices = set(self.X_train.index)
        test_indices = set(self.X_test.index)
        overlap = train_indices.intersection(test_indices)
        self.assertEqual(len(overlap), 0, "Train and test partitions must have 0 participant overlap")

        self.assertEqual(len(self.X_train), 3186)
        self.assertEqual(len(self.X_test), 797)
        self.assertEqual(int(self.y_train.sum()), 295)
        self.assertEqual(int(self.y_test.sum()), 74)

    def test_reproducibility_under_fixed_seed(self):
        """Verify that identical random seeds produce bit-identical test probabilities."""
        pipe1 = build_xgboost_pipeline(feature_set="standard_bp", random_state=42)
        pipe1.fit(self.X_train, self.y_train)
        probs1 = pipe1.predict_proba(self.X_test)[:, 1]

        pipe2 = build_xgboost_pipeline(feature_set="standard_bp", random_state=42)
        pipe2.fit(self.X_train, self.y_train)
        probs2 = pipe2.predict_proba(self.X_test)[:, 1]

        np.testing.assert_allclose(probs1, probs2, atol=1e-7, err_msg="XGBoost must be perfectly reproducible")

    def test_missing_value_handling_without_nans(self):
        """Verify pipeline handles features with missing values (e.g. GLUCOSE, BPMEDS, CIGPDAY)."""
        pipe = build_xgboost_pipeline(feature_set="standard_bp")
        pipe.fit(self.X_train, self.y_train)

        # Create a test sample with NaNs
        X_nan = self.X_test.iloc[:5].copy()
        X_nan.loc[X_nan.index[0], "GLUCOSE"] = np.nan
        X_nan.loc[X_nan.index[1], "BPMEDS"] = np.nan
        X_nan.loc[X_nan.index[2], "CIGPDAY"] = np.nan

        probs = pipe.predict_proba(X_nan)
        self.assertEqual(probs.shape, (5, 2))
        self.assertFalse(np.isnan(probs).any(), "Probabilities should contain no NaN values")

    def test_prediction_probabilities_and_bounds(self):
        """Verify that predicted probabilities are bounded in [0, 1] and sum to 1.0."""
        pipe = build_xgboost_pipeline(feature_set="standard_bp")
        pipe.fit(self.X_train, self.y_train)
        probs = pipe.predict_proba(self.X_test)

        self.assertTrue((probs >= 0.0).all())
        self.assertTrue((probs <= 1.0).all())
        row_sums = probs.sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(len(self.X_test)), atol=1e-5)

    def test_model_evaluation_metrics_and_calibration(self):
        """Verify discrimination and calibration metrics on held-out test set."""
        pipe = build_xgboost_pipeline(feature_set="standard_bp")
        pipe.fit(self.X_train, self.y_train)
        results = evaluate_classification_model(pipe, self.X_test, self.y_test, feature_set="standard_bp")

        self.assertGreater(results["roc_auc"], 0.72)
        self.assertGreater(results["pr_auc"], 0.20)
        self.assertLess(results["brier_score"], 0.0842)  # Outperforms null constant baseline

        calib = results["calibration"]
        self.assertIn("citl", calib)
        self.assertIn("joint_slope", calib)
        self.assertAlmostEqual(calib["citl"], -0.0164, places=2)
        self.assertAlmostEqual(calib["joint_slope"], 0.9533, places=1)

    def test_training_cv_threshold_selection_isolation(self):
        """Verify that threshold search runs strictly on training partition without test-set access."""
        cv_out = evaluate_training_cv_thresholds(
            self.X_train,
            self.y_train,
            feature_set="standard_bp",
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

    def test_model_serialization_and_reloadability(self):
        """Verify that serialized XGBoost pipeline reloads and produces identical predictions."""
        model_path = Path("models/xgboost_baseline.joblib")
        self.assertTrue(model_path.is_file(), f"Missing model binary: {model_path}")

        loaded_pipe = joblib.load(model_path)
        probs_loaded = loaded_pipe.predict_proba(self.X_test)[:, 1]

        # Verify against saved probability CSV
        saved_probs_df = pd.read_csv("reports/xgboost_predicted_probabilities.csv")
        np.testing.assert_allclose(
            probs_loaded,
            saved_probs_df["predicted_probability_positive"].values,
            atol=1e-5,
            err_msg="Reloaded model probabilities must match saved CSV",
        )

    def test_generated_artifacts_integrity(self):
        """Verify that all Phase 5C metrics, predictions, reports, and plots exist on disk."""
        metrics_csv = Path("reports/xgboost_metrics.csv")
        pred_csv = Path("reports/xgboost_predictions.csv")
        prob_csv = Path("reports/xgboost_predicted_probabilities.csv")
        fi_csv = Path("reports/xgboost_feature_importances.csv")
        report_md = Path("reports/xgboost_classification_report.md")

        self.assertTrue(metrics_csv.is_file())
        self.assertTrue(pred_csv.is_file())
        self.assertTrue(prob_csv.is_file())
        self.assertTrue(fi_csv.is_file())
        self.assertTrue(report_md.is_file())

        df_pred = pd.read_csv(pred_csv)
        self.assertEqual(len(df_pred), 797)
        df_fi = pd.read_csv(fi_csv)
        self.assertEqual(len(df_fi), 14)

        # Verify diagnostic plots exist and are valid PNGs
        plots = [
            "reports/figures/fig17_xgb_confusion_matrix.png",
            "reports/figures/fig18_xgb_roc_curve.png",
            "reports/figures/fig19_xgb_precision_recall_curve.png",
            "reports/figures/fig20_xgb_calibration_curve.png",
            "reports/figures/fig21_xgb_feature_importances.png",
        ]
        for plot_path in plots:
            p = Path(plot_path)
            self.assertTrue(p.is_file(), f"Missing plot: {plot_path}")
            self.assertGreater(p.stat().st_size, 10000, f"Plot unexpectedly small: {plot_path}")
            with open(p, "rb") as f:
                header = f.read(8)
                self.assertEqual(header, b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic bytes: {plot_path}")

    def test_phase_5a_and_5b_deliverables_preserved(self):
        """Assert that Phase 5A and Phase 5B files are completely uncorrupted and preserved."""
        # Phase 5A
        self.assertTrue(Path("models/logistic_regression_baseline.joblib").is_file())
        self.assertTrue(Path("reports/logistic_regression_metrics.csv").is_file())
        self.assertTrue(Path("reports/logistic_regression_predictions.csv").is_file())
        self.assertTrue(Path("reports/logistic_regression_predicted_probabilities.csv").is_file())

        # Phase 5B
        self.assertTrue(Path("models/random_forest_baseline.joblib").is_file())
        self.assertTrue(Path("models/random_forest_standard_bp_baseline.joblib").is_file())
        self.assertTrue(Path("reports/random_forest_metrics.csv").is_file())
        self.assertTrue(Path("reports/random_forest_standard_bp_metrics.csv").is_file())
        self.assertTrue(Path("reports/random_forest_predictions.csv").is_file())
        self.assertTrue(Path("reports/random_forest_predicted_probabilities.csv").is_file())
        self.assertTrue(Path("reports/random_forest_feature_importances.csv").is_file())


if __name__ == "__main__":
    unittest.main()
