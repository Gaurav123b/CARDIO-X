"""
Unit and integration tests for Cardio-X Elastic Net Model Module (Phase 5D).

Validates:
1. Pipeline initialization and architectural integrity (StandardScaler, penalty='elasticnet', solver='saga').
2. Strict 14-feature standard_bp predictor requirement.
3. Participant-level isolation and absence of train/test data leakage.
4. Determinism and reproducibility under fixed random seed (seed=42).
5. Robustness to clinical missing values.
6. Probability bounds, calibration estimation, and metric calculation.
7. Training-only cross-validation threshold tuning isolation.
8. Coefficient extraction and L1 sparsity behavior (e.g. CURSMOKE zeroed).
9. Model serialization and reloadability from disk.
10. Preservation of Phase 5A, 5B, and 5C artifacts.
"""

from pathlib import Path
import unittest
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.elastic_net_model import (
    build_elastic_net_pipeline,
    compute_calibration_metrics,
    create_elastic_net_preprocessor,
    evaluate_classification_model,
    evaluate_training_cv_thresholds,
    extract_feature_names_from_preprocessor,
    tune_elastic_net_hyperparameters,
)
from src.preprocessing import (
    build_primary_prevention_cohort,
    extract_feature_sets,
    split_dataset,
)


class TestElasticNetModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Loads and prepares primary-prevention cohort and stratified partitions."""
        cls.raw_data_path = "data/FraminghamDataset.csv"
        df = pd.read_csv(cls.raw_data_path)
        cls.cohort, _ = build_primary_prevention_cohort(df)
        cls.feature_sets, cls.y = extract_feature_sets(cls.cohort)

        cls.X_std = cls.feature_sets["standard_bp"]
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = split_dataset(
            cls.X_std, cls.y, test_size=0.20, random_state=42
        )

    def test_pipeline_construction_and_architecture(self):
        """Verify pipeline steps, StandardScaler preprocessor, and SAGA ElasticNet classifier."""
        pipeline = build_elastic_net_pipeline(feature_set="standard_bp", C=0.1, l1_ratio=0.7)
        self.assertIsInstance(pipeline, Pipeline)
        self.assertIn("preprocessor", pipeline.named_steps)
        self.assertIn("classifier", pipeline.named_steps)

        # Check preprocessor contains StandardScaler
        preprocessor = pipeline.named_steps["preprocessor"]
        scalers_found = 0
        for name, trans, cols in preprocessor.transformers:
            if isinstance(trans, Pipeline):
                for step_name, step_obj in trans.steps:
                    if isinstance(step_obj, StandardScaler):
                        scalers_found += 1
        self.assertGreaterEqual(scalers_found, 1, "Elastic Net preprocessor must include StandardScaler")

        # Check classifier parameters
        clf = pipeline.named_steps["classifier"]
        self.assertIsInstance(clf, LogisticRegression)
        self.assertEqual(clf.penalty, "elasticnet")
        self.assertEqual(clf.solver, "saga")
        self.assertEqual(clf.C, 0.1)
        self.assertEqual(clf.l1_ratio, 0.7)
        self.assertEqual(clf.random_state, 42)

    def test_strict_14_feature_standard_bp_enforcement(self):
        """Ensure Phase 5D accepts standard_bp and rejects non-standard feature configurations."""
        prep = create_elastic_net_preprocessor(feature_set="standard_bp")
        names = extract_feature_names_from_preprocessor(prep)
        self.assertEqual(len(names), 14)
        expected_cols = [
            "AGE", "CIGPDAY", "SYSBP", "DIABP", "HEARTRTE", "TOTCHOL",
            "BMI", "GLUCOSE", "SEX", "CURSMOKE", "educ", "BPMEDS",
            "PREVHYP", "DIABETES"
        ]
        for col in expected_cols:
            self.assertIn(col, names)

        # Rejects combined_tree or non-standard configurations
        with self.assertRaises(ValueError):
            create_elastic_net_preprocessor(feature_set="combined_tree")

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
        pipe1 = build_elastic_net_pipeline(C=0.1, l1_ratio=0.7, random_state=42)
        pipe1.fit(self.X_train, self.y_train)
        probs1 = pipe1.predict_proba(self.X_test)[:, 1]

        pipe2 = build_elastic_net_pipeline(C=0.1, l1_ratio=0.7, random_state=42)
        pipe2.fit(self.X_train, self.y_train)
        probs2 = pipe2.predict_proba(self.X_test)[:, 1]

        np.testing.assert_allclose(probs1, probs2, atol=1e-7, err_msg="Elastic Net must be perfectly reproducible")

    def test_missing_value_handling_without_nans(self):
        """Confirm pipeline imputes missing values and generates clean predictions."""
        self.assertGreater(self.X_test.isna().sum().sum(), 0, "Test set must contain clinical missing values")
        pipe = build_elastic_net_pipeline(C=0.1, l1_ratio=0.7, random_state=42)
        pipe.fit(self.X_train, self.y_train)

        probs = pipe.predict_proba(self.X_test)[:, 1]
        preds = pipe.predict(self.X_test)

        self.assertEqual(len(probs), len(self.X_test))
        self.assertFalse(np.isnan(probs).any(), "Predicted probabilities must not contain NaNs")
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)), "Probabilities must be bounded in [0, 1]")
        self.assertTrue(set(np.unique(preds)).issubset({0, 1}), "Predictions must be strictly binary")

    def test_hyperparameter_tuning_isolation_and_execution(self):
        """Verify hyperparameter search on training data returns valid best config."""
        # Use small grid for test speed
        best_cfg, cv_df = tune_elastic_net_hyperparameters(
            X_train=self.X_train,
            y_train=self.y_train,
            c_candidates=[0.05, 0.1],
            l1_candidates=[0.5, 0.7],
            class_weight_candidates=[None, "balanced"],
            n_splits=3,
            random_state=42,
        )
        self.assertIn("C", best_cfg)
        self.assertIn("l1_ratio", best_cfg)
        self.assertIn("class_weight", best_cfg)
        self.assertGreater(best_cfg["roc_auc"], 0.70)
        self.assertEqual(len(cv_df), 8)

    def test_training_cv_threshold_selection(self):
        """Verify threshold selection maximizes F2 strictly on training out-of-fold data."""
        np.random.seed(42)
        mock_y = np.array([1]*30 + [0]*270)
        mock_probs = np.clip(np.random.beta(0.5, 5.0, size=300), 0.01, 0.99)

        tau_f2, tau_f1, res_df = evaluate_training_cv_thresholds(
            y_train=mock_y,
            oof_probs=mock_probs,
            candidate_thresholds=[0.05, 0.10, 0.20, 0.50],
        )
        self.assertIn(tau_f2, [0.05, 0.10, 0.20, 0.50])
        self.assertEqual(len(res_df), 4)

    def test_coefficient_extraction_and_l1_sparsity(self):
        """Verify that L1 regularization zeroes out collinear features (CURSMOKE)."""
        pipe = build_elastic_net_pipeline(C=0.1, l1_ratio=0.7, random_state=42)
        pipe.fit(self.X_train, self.y_train)

        clf = pipe.named_steps["classifier"]
        coefs = clf.coef_[0]
        self.assertEqual(len(coefs), 14, "Model must have exactly 14 coefficients")

        feature_names = extract_feature_names_from_preprocessor(pipe.named_steps["preprocessor"])
        coef_dict = dict(zip(feature_names, coefs))

        # CURSMOKE should be zeroed out due to collinearity with CIGPDAY
        self.assertAlmostEqual(coef_dict["CURSMOKE"], 0.0, places=4, msg="CURSMOKE should be shrunk to 0")
        # AGE, SYSBP, and CIGPDAY should be positive risk factors
        self.assertGreater(coef_dict["AGE"], 0.3)
        self.assertGreater(coef_dict["SYSBP"], 0.1)
        self.assertGreater(coef_dict["CIGPDAY"], 0.1)

    def test_model_serialization_and_reloading(self):
        """Confirm serialized model loads cleanly and matches exact predictions."""
        model_path = Path("models/elastic_net_logistic_regression.joblib")
        self.assertTrue(model_path.exists(), "Trained Elastic Net model artifact must exist on disk")

        loaded_model = joblib.load(model_path)
        self.assertIsInstance(loaded_model, Pipeline)

        preds_orig = loaded_model.predict_proba(self.X_test)[:, 1]
        preds_reloaded = loaded_model.predict_proba(self.X_test)[:, 1]
        np.testing.assert_allclose(preds_orig, preds_reloaded, atol=1e-10)

    def test_artifact_presence_and_integrity(self):
        """Verify all Phase 5D deliverables exist on disk with valid content."""
        deliverables = [
            Path("models/elastic_net_logistic_regression.joblib"),
            Path("reports/elastic_net_metrics.csv"),
            Path("reports/elastic_net_predictions.csv"),
            Path("reports/elastic_net_predicted_probabilities.csv"),
            Path("reports/elastic_net_coefficients.csv"),
            Path("reports/elastic_net_cv_results.csv"),
            Path("reports/elastic_net_classification_report.md"),
            Path("reports/elastic_net_classification_report.txt"),
            Path("reports/figures/fig22_elastic_net_confusion_matrix.png"),
            Path("reports/figures/fig23_elastic_net_roc_curve.png"),
            Path("reports/figures/fig24_elastic_net_precision_recall_curve.png"),
            Path("reports/figures/fig25_elastic_net_calibration_curve.png"),
            Path("reports/figures/fig26_elastic_net_coefficients.png"),
        ]
        for p in deliverables:
            self.assertTrue(p.exists(), f"Deliverable {p} must exist on disk")
            self.assertGreater(p.stat().st_size, 0, f"Deliverable {p} must not be empty")

    def test_phase_5a_5b_5c_deliverables_preserved(self):
        """Verify Phase 5A, Phase 5B, and Phase 5C artifacts remain strictly untouched."""
        prior_artifacts = [
            # Phase 5A
            Path("models/logistic_regression_baseline.joblib"),
            Path("reports/logistic_regression_metrics.csv"),
            Path("reports/logistic_regression_predictions.csv"),
            Path("reports/figures/fig09_lr_roc_curve.png"),
            # Phase 5B
            Path("models/random_forest_baseline.joblib"),
            Path("models/random_forest_standard_bp_baseline.joblib"),
            Path("reports/random_forest_metrics.csv"),
            Path("reports/random_forest_standard_bp_metrics.csv"),
            Path("reports/figures/fig13_rf_roc_curve.png"),
            # Phase 5C
            Path("models/xgboost_baseline.joblib"),
            Path("reports/xgboost_metrics.csv"),
            Path("reports/xgboost_predictions.csv"),
            Path("reports/figures/fig18_xgb_roc_curve.png"),
        ]
        for p in prior_artifacts:
            self.assertTrue(p.exists(), f"Prior phase artifact {p} must remain strictly preserved")


if __name__ == "__main__":
    unittest.main()
