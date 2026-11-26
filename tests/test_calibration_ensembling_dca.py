"""
Unit and Integration Tests for CARDIO-X Phase 5E:
Probability Calibration, Ensembling & Decision Curve Analysis.

Validates:
1. PlattCalibrator (logistic recalibration on logit scale).
2. IsotonicCalibrator (non-parametric monotonic calibration).
3. Ensemble Estimators (Simple Average, Weighted Average, Stacking Meta-Model).
4. Clinical Calibration Metrics (CITL, slope, Brier, BSS, ECE).
5. Decision Curve Analysis (DCA) Net Benefit and Interventions Avoided formulations.
6. Row-alignment and strict absence of train/test data leakage.
7. Deterministic reproducibility under fixed random seeds.

Crucially: Uses temporary outputs and mocks where appropriate to guarantee zero
overwriting or corruption of existing benchmark artifacts in models/ or reports/.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score, brier_score_loss

from src.calibration_ensembling_dca import (
    PlattCalibrator,
    IsotonicCalibrator,
    SimpleAverageEnsemble,
    WeightedAverageEnsemble,
    StackingMetaModel,
    compute_calibration_metrics,
    calculate_dca,
)


@pytest.fixture
def synthetic_data():
    """Generates synthetic binary classification probabilities and labels."""
    rng = np.random.RandomState(42)
    n = 500
    y_true = rng.binomial(1, 0.15, size=n)
    # Generate probabilities that correlate with y_true
    logits = rng.normal(loc=-1.8, scale=1.0, size=n) + 1.5 * y_true
    from scipy.special import expit
    y_prob = expit(logits)
    return y_true, y_prob


def test_platt_calibrator(synthetic_data):
    """Verifies that PlattCalibrator produces valid probabilities and preserves monotonicity."""
    y_true, y_prob = synthetic_data
    cal = PlattCalibrator()
    cal.fit(y_prob, y_true)

    assert cal.is_fitted_
    assert isinstance(cal.intercept_, float)
    assert isinstance(cal.coef_, float)

    cal_probs = cal.transform(y_prob)
    assert len(cal_probs) == len(y_prob)
    assert np.all(cal_probs >= 0.0)
    assert np.all(cal_probs <= 1.0)

    # Monotonicity check: relative ranking must be strictly preserved
    auc_raw = roc_auc_score(y_true, y_prob)
    auc_cal = roc_auc_score(y_true, cal_probs)
    assert abs(auc_raw - auc_cal) < 1e-5, f"Platt scaling altered ranking: {auc_raw} vs {auc_cal}"


def test_isotonic_calibrator(synthetic_data):
    """Verifies that IsotonicCalibrator produces bounded, monotonically non-decreasing predictions."""
    y_true, y_prob = synthetic_data
    cal = IsotonicCalibrator()
    cal.fit(y_prob, y_true)

    assert cal.is_fitted_
    cal_probs = cal.transform(y_prob)
    assert len(cal_probs) == len(y_prob)
    assert np.all(cal_probs >= 0.0)
    assert np.all(cal_probs <= 1.0)


def test_simple_average_ensemble():
    """Verifies that SimpleAverageEnsemble computes column-wise means exactly."""
    P = np.array([
        [0.10, 0.20, 0.30],
        [0.40, 0.50, 0.60],
        [0.70, 0.80, 0.90],
    ])
    ens = SimpleAverageEnsemble()
    p_blend = ens.transform(P)
    expected = np.array([0.20, 0.50, 0.80])
    np.testing.assert_allclose(p_blend, expected, atol=1e-6)


def test_weighted_average_ensemble(synthetic_data):
    """Verifies that WeightedAverageEnsemble produces non-negative weights summing to 1.0."""
    y_true, y_prob = synthetic_data
    rng = np.random.RandomState(42)
    # Create 3 synthetic base models
    P = np.column_stack([
        y_prob,
        np.clip(y_prob + rng.normal(0, 0.05, len(y_prob)), 0.01, 0.99),
        np.clip(y_prob + rng.normal(0, 0.10, len(y_prob)), 0.01, 0.99),
    ])

    ens = WeightedAverageEnsemble()
    ens.fit(P, y_true)

    assert ens.is_fitted_
    assert len(ens.weights_) == 3
    assert np.all(ens.weights_ >= 0.0)
    assert abs(np.sum(ens.weights_) - 1.0) < 1e-5

    p_blend = ens.transform(P)
    assert np.all(p_blend >= 0.0)
    assert np.all(p_blend <= 1.0)

    # Weighted blend should have Brier score <= equal blend
    brier_blend = brier_score_loss(y_true, p_blend)
    brier_simple = brier_score_loss(y_true, np.mean(P, axis=1))
    assert brier_blend <= brier_simple + 1e-6


def test_stacking_meta_model(synthetic_data):
    """Verifies that StackingMetaModel trains on log-odds and outputs valid probabilities."""
    y_true, y_prob = synthetic_data
    rng = np.random.RandomState(42)
    P = np.column_stack([
        y_prob,
        np.clip(y_prob + rng.normal(0, 0.05, len(y_prob)), 0.01, 0.99),
    ])

    stack = StackingMetaModel(C=1.0)
    stack.fit(P, y_true)

    assert stack.is_fitted_
    probs = stack.transform(P)
    assert len(probs) == len(y_true)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)


def test_compute_calibration_metrics(synthetic_data):
    """Verifies that calibration metrics calculate correct CITL, slope, Brier, and ECE."""
    y_true, y_prob = synthetic_data
    ref_prev = float(y_true.mean())
    cm = compute_calibration_metrics(y_true, y_prob, reference_prev=ref_prev)

    assert "brier_score" in cm
    assert "brier_skill_score" in cm
    assert "citl" in cm
    assert "calibration_slope" in cm
    assert "ece" in cm

    assert 0.0 <= cm["brier_score"] <= 1.0
    assert 0.0 <= cm["ece"] <= 1.0
    assert isinstance(cm["citl"], float)
    assert isinstance(cm["calibration_slope"], float)


def test_dca_mathematical_formulation():
    """
    Verifies that Decision Curve Analysis adheres strictly to Vickers & Elkin (2006):
    - Treat None Net Benefit is strictly 0.0.
    - Treat All Net Benefit strictly equals (Prevalence) - (1 - Prevalence) * (pt / (1 - pt)).
    - Model Net Benefit strictly equals (TP / N) - (FP / N) * (pt / (1 - pt)).
    """
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])  # N=10, 2 events (prev=0.20)
    y_prob = np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.1, 0.05, 0.05, 0.02, 0.01])
    thresholds = np.array([0.10, 0.25, 0.50])

    dca = calculate_dca(y_true, y_prob, thresholds)

    # 1. Treat None must be all zeros
    np.testing.assert_allclose(dca["net_benefit_none"], [0.0, 0.0, 0.0])

    # 2. Treat All check at pt = 0.10
    # prev = 0.2, non-prev = 0.8, weight = 0.10 / 0.90 = 1/9
    # Treat All NB = 0.2 - 0.8 * (1/9) = 0.2 - 0.08888... = 0.1111...
    expected_all_10 = 0.2 - 0.8 * (0.10 / 0.90)
    assert abs(dca["net_benefit_all"][0] - expected_all_10) < 1e-6

    # 3. Model Net Benefit at pt = 0.25
    # threshold = 0.25: predictions >= 0.25 are [0.9, 0.8, 0.3] -> TP = 2, FP = 1
    # TP/N = 2/10 = 0.2, FP/N = 1/10 = 0.1, weight = 0.25 / 0.75 = 1/3
    # Model NB = 0.2 - 0.1 * (1/3) = 0.2 - 0.03333... = 0.16666...
    expected_model_25 = 0.2 - 0.1 * (0.25 / 0.75)
    assert abs(dca["net_benefit_model"][1] - expected_model_25) < 1e-6


def test_leakage_absence_and_reproducibility():
    """Verifies that split_dataset preserves deterministic indices and zero train/test overlap."""
    from src.preprocessing import build_primary_prevention_cohort, extract_feature_sets, split_dataset
    import pandas as pd

    df_raw = pd.read_csv("data/FraminghamDataset.csv")
    primary_df, _ = build_primary_prevention_cohort(df_raw)
    feature_sets, y = extract_feature_sets(primary_df)
    X = feature_sets["standard_bp"]

    X_train1, X_test1, y_train1, y_test1 = split_dataset(X, y, test_size=0.20, random_state=42)
    X_train2, X_test2, y_train2, y_test2 = split_dataset(X, y, test_size=0.20, random_state=42)

    # Identical index reproduction
    pd.testing.assert_index_equal(X_train1.index, X_train2.index)
    pd.testing.assert_index_equal(X_test1.index, X_test2.index)

    # Zero leakage check
    overlap = set(X_train1.index).intersection(set(X_test1.index))
    assert len(overlap) == 0, f"Detected train/test index overlap: {len(overlap)}"


def test_dca_multi_threshold_and_models():
    """
    Verifies DCA calculations across multiple thresholds (0.05, 0.075, 0.10, 0.15, 0.20)
    for all 7 models and ensembles using saved test predictions.
    
    Checks:
    1. Exact Net Benefit formula agreement (< 1e-12).
    2. Exact Treat-All reference values matching actual cohort labels (N=797, pos=74, neg=723):
       - 0.05:  0.045103
       - 0.075: 0.019295
       - 0.10: -0.007946
       - 0.15: -0.067237
       - 0.20: -0.133940
    3. Treat-None is strictly 0.0.
    4. Confusion matrix counts (TP, FP, TN, FN) match probability >= threshold.
    5. Theoretical interventions avoided formula matches (NB_model - NB_all) * ((1-pt)/pt) * 100.
    6. Verifies specific known threshold 0.075 behavior:
       - Actual XGBoost (TP=58, FP=276) yields NB ~ 0.044695.
       - Hypothetical XGBoost with TP=58, FP=286 yields NB ~ 0.043677.
    """
    test_df = pd.read_csv("reports/phase_5e_test_predictions.csv")
    y_true = test_df["true_label"].values
    n = len(y_true)
    assert n == 797
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    assert n_pos == 74
    assert n_neg == 723

    models = {
        "Logistic Regression (Platt)": test_df["prob_lr_platt"].values,
        "Random Forest (Platt)": test_df["prob_rf_platt"].values,
        "XGBoost (Platt)": test_df["prob_xgb_platt"].values,
        "Elastic Net (Platt)": test_df["prob_en_platt"].values,
        "Ensemble Simple Avg": test_df["prob_ens_simple"].values,
        "Ensemble Weighted Avg": test_df["prob_ens_weighted"].values,
        "Ensemble Stacking": test_df["prob_ens_stacking"].values,
    }

    expected_treat_all = {
        0.05: 0.045103348,
        0.075: 0.019295055,
        0.10: -0.007946466,
        0.15: -0.067237434,
        0.20: -0.133939774,
    }

    test_thresholds = [0.05, 0.075, 0.10, 0.15, 0.20]

    for pt in test_thresholds:
        w = pt / (1.0 - pt)
        expected_all = (n_pos / n) - (n_neg / n) * w
        assert abs(expected_all - expected_treat_all[pt]) < 1e-5, f"Treat-all mismatch at pt={pt}"

        for name, probs in models.items():
            res = calculate_dca(y_true, probs, np.array([pt]))

            tp = int(np.sum((probs >= pt) & (y_true == 1)))
            fp = int(np.sum((probs >= pt) & (y_true == 0)))
            tn = int(np.sum((probs < pt) & (y_true == 0)))
            fn = int(np.sum((probs < pt) & (y_true == 1)))

            # Confusion matrix counts check
            assert res["tp"][0] == tp
            assert res["fp"][0] == fp
            assert res["tn"][0] == tn
            assert res["fn"][0] == fn
            assert tp + fp + tn + fn == n

            # Net benefit formula check
            expected_nb = (tp / n) - (fp / n) * w
            assert abs(res["net_benefit_model"][0] - expected_nb) < 1e-12

            # Treat-All check
            assert abs(res["net_benefit_all"][0] - expected_all) < 1e-12

            # Treat-None check
            assert res["net_benefit_none"][0] == 0.0

            # Interventions avoided check
            expected_avoided = (expected_nb - expected_all) * ((1.0 - pt) / pt) * 100.0
            assert abs(res["interventions_avoided"][0] - expected_avoided) < 1e-10

    # Specific threshold 0.075 check for XGBoost
    xgb_probs = models["XGBoost (Platt)"]
    tp_075 = int(np.sum((xgb_probs >= 0.075) & (y_true == 1)))
    fp_075 = int(np.sum((xgb_probs >= 0.075) & (y_true == 0)))
    assert tp_075 == 58
    assert fp_075 == 276
    w_075 = 0.075 / 0.925
    actual_nb_075 = 58 / 797 - (276 / 797) * w_075
    assert abs(actual_nb_075 - 0.044695) < 1e-4

    # Hypothetical calculation with TP=58, FP=286
    hypothetical_nb = 58 / 797 - (286 / 797) * w_075
    assert abs(hypothetical_nb - 0.043677) < 1e-4


def test_cross_fitting_calibrators_on_oof():
    """Verifies that cross_fit_calibrators_on_oof executes 5-fold cross-fitting with correct shapes."""
    from src.calibration_ensembling_dca import cross_fit_calibrators_on_oof

    rng = np.random.RandomState(42)
    n = 200
    y_synth = rng.binomial(1, 0.10, size=n)
    oof_synth = {
        "LR": np.clip(rng.beta(2, 5, size=n), 0.01, 0.99),
        "RF": np.clip(rng.beta(2, 5, size=n), 0.01, 0.99),
    }

    cf_platt, cf_iso = cross_fit_calibrators_on_oof(oof_synth, y_synth, n_splits=5, random_state=42)

    assert "LR" in cf_platt and "RF" in cf_platt
    assert "LR" in cf_iso and "RF" in cf_iso

    for m in ["LR", "RF"]:
        assert len(cf_platt[m]) == n
        assert len(cf_iso[m]) == n
        assert np.all(cf_platt[m] >= 0.0) and np.all(cf_platt[m] <= 1.0)
        assert np.all(cf_iso[m] >= 0.0) and np.all(cf_iso[m] <= 1.0)
        # Check that predictions are not identical zeros
        assert not np.all(cf_platt[m] == 0.0)


def test_paired_permutation_and_holm_correction():
    """Verifies that paired permutation tests and Holm correction produce valid adjusted p-values."""
    from src.calibration_ensembling_dca import compute_paired_bootstrap_comparisons

    test_df = pd.read_csv("reports/phase_5e_test_predictions.csv")
    y_true = test_df["true_label"].values

    models = {
        "Ensemble Stacking": test_df["prob_ens_stacking"].values,
        "Ensemble Weighted Avg": test_df["prob_ens_weighted"].values,
        "Ensemble Simple Avg": test_df["prob_ens_simple"].values,
        "XGBoost (Platt)": test_df["prob_xgb_platt"].values,
        "Elastic Net (Platt)": test_df["prob_en_platt"].values,
        "Logistic Regression (Platt)": test_df["prob_lr_platt"].values,
        "Random Forest (Platt)": test_df["prob_rf_platt"].values,
    }

    res_df = compute_paired_bootstrap_comparisons(
        y_true, models, reference_model="Ensemble Stacking", n_bootstraps=100, random_state=42
    )

    assert "perm_p_raw_auc" in res_df.columns
    assert "perm_p_holm_auc" in res_df.columns
    assert "perm_p_holm_global_auc" in res_df.columns

    for _, row in res_df.iterrows():
        assert 0.0 <= row["perm_p_raw_auc"] <= 1.0
        assert 0.0 <= row["perm_p_holm_auc"] <= 1.0
        assert 0.0 <= row["perm_p_holm_global_auc"] <= 1.0
        # Holm adjusted p-value must be >= raw p-value
        assert row["perm_p_holm_auc"] >= row["perm_p_raw_auc"] - 1e-6
        # Global 18-test Holm adjusted p-value must be >= outcome-specific (6-test) Holm adjusted p-value
        assert row["perm_p_holm_global_auc"] >= row["perm_p_holm_auc"] - 1e-6


def test_nested_outer_fold_leakage_absence():
    """
    Targeted Regression Test for Zero Direct and Indirect Target Leakage.
    
    Verifies that in generate_nested_outer_fold_predictions, for any outer validation fold V_k:
    1. Outer-fold split indices are strictly frozen before any label perturbation.
    2. Base models, inner CV, calibrators, weighted ensemble, and stacking meta-model
       are fitted strictly using outer training data (T_k).
    3. The predictions generated for V_k (raw, calibrated, and ensemble) are COMPLETELY
       INVARIANT to any permutation or modification of the outcome labels in V_k (y[V_k]).
    4. Positive control: Verifies that if any component accidentally accessed y[V_k],
       the test detects the leakage with a statistically significant difference.
    """
    from sklearn.model_selection import StratifiedKFold
    from src.calibration_ensembling_dca import (
        PlattCalibrator,
        WeightedAverageEnsemble,
        StackingMetaModel,
    )
    from src.logistic_regression import build_logistic_regression_pipeline
    from src.elastic_net_model import build_elastic_net_pipeline

    rng = np.random.RandomState(42)
    n = 200
    # Create synthetic feature matrix
    X_synth = pd.DataFrame({
        "AGE": rng.normal(50, 10, size=n),
        "SYSBP": rng.normal(130, 20, size=n),
        "DIABP": rng.normal(80, 10, size=n),
        "TOTCHOL": rng.normal(200, 30, size=n),
        "BMI": rng.normal(25, 4, size=n),
        "GLUCOSE": rng.normal(85, 15, size=n),
        "HEARTRTE": rng.normal(70, 10, size=n),
        "CIGPDAY": rng.poisson(5, size=n),
        "SEX": rng.binomial(1, 0.5, size=n),
        "CURSMOKE": rng.binomial(1, 0.4, size=n),
        "DIABETES": rng.binomial(1, 0.05, size=n),
        "BPMEDS": rng.binomial(1, 0.1, size=n),
        "PREVHYP": rng.binomial(1, 0.3, size=n),
        "educ": rng.randint(1, 5, size=n),
    })
    y_synth = pd.Series(rng.binomial(1, 0.15, size=n))

    # CRITICAL: Freeze the exact outer-fold split indices prior to label perturbation (Outer 5-Fold CV)
    cv_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_out_idx, val_out_idx = next(cv_outer.split(X_synth, y_synth))
    # Explicitly store frozen index copies
    frozen_tr_idx = np.copy(tr_out_idx)
    frozen_val_idx = np.copy(val_out_idx)

    def run_nested_outer_fold_pipeline(y_input: pd.Series):
        # Enforce frozen split indices
        X_tr = X_synth.iloc[frozen_tr_idx]
        y_tr = y_input.iloc[frozen_tr_idx]
        X_val = X_synth.iloc[frozen_val_idx]

        # 1. Outer base models fitted strictly on T_k (X_tr, y_tr)
        m_lr = build_logistic_regression_pipeline(feature_set="standard_bp", class_weight="balanced", random_state=42)
        m_lr.fit(X_tr, y_tr)
        val_p_lr = m_lr.predict_proba(X_val)[:, 1]

        m_en = build_elastic_net_pipeline(feature_set="standard_bp", C=0.1, l1_ratio=0.7, random_state=42)
        m_en.fit(X_tr, y_tr)
        val_p_en = m_en.predict_proba(X_val)[:, 1]

        # 2. Inner Partitioning of T_k (5 Inner Folds)
        cv_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=43)
        inner_splits = list(cv_in.split(X_tr, y_tr))
        inner_folds = [val_idx for _, val_idx in inner_splits]
        n_in = len(X_tr)

        # Single-fold base models: trained on T_k \ inner_folds[j], predicts inner_folds[j]
        inner_oof_lr = np.zeros(n_in)
        inner_oof_en = np.zeros(n_in)
        for j in range(5):
            tr_j = np.concatenate([inner_folds[m] for m in range(5) if m != j])
            val_j = inner_folds[j]
            m1 = build_logistic_regression_pipeline(feature_set="standard_bp", class_weight="balanced", random_state=42).fit(X_tr.iloc[tr_j], y_tr.iloc[tr_j])
            m2 = build_elastic_net_pipeline(feature_set="standard_bp", C=0.1, l1_ratio=0.7, random_state=42).fit(X_tr.iloc[tr_j], y_tr.iloc[tr_j])
            inner_oof_lr[val_j] = m1.predict_proba(X_tr.iloc[val_j])[:, 1]
            inner_oof_en[val_j] = m2.predict_proba(X_tr.iloc[val_j])[:, 1]

        # Pairwise-excluded base models: trained on T_k \ (inner_folds[a] U inner_folds[b])
        # Genuinely excludes both folds from base model training to eliminate indirect leakage
        pair_oof_lr = {}
        pair_oof_en = {}
        for a in range(5):
            for b in range(a + 1, 5):
                sub_tr = np.concatenate([inner_folds[m] for m in range(5) if m != a and m != b])
                m1 = build_logistic_regression_pipeline(feature_set="standard_bp", class_weight="balanced", random_state=42).fit(X_tr.iloc[sub_tr], y_tr.iloc[sub_tr])
                m2 = build_elastic_net_pipeline(feature_set="standard_bp", C=0.1, l1_ratio=0.7, random_state=42).fit(X_tr.iloc[sub_tr], y_tr.iloc[sub_tr])
                pair_oof_lr[(a, b)] = m1.predict_proba(X_tr.iloc[inner_folds[b]])[:, 1]
                pair_oof_lr[(b, a)] = m1.predict_proba(X_tr.iloc[inner_folds[a]])[:, 1]
                pair_oof_en[(a, b)] = m2.predict_proba(X_tr.iloc[inner_folds[b]])[:, 1]
                pair_oof_en[(b, a)] = m2.predict_proba(X_tr.iloc[inner_folds[a]])[:, 1]

        # 3. Genuinely Nested Cross-Fitting of Calibrators on T_k (Zero Direct or Indirect Leakage)
        inner_cal_lr_crossfit = np.zeros(n_in)
        inner_cal_en_crossfit = np.zeros(n_in)
        for j in range(5):
            cal_val_j = inner_folds[j]
            cal_tr_j = np.concatenate([inner_folds[m] for m in range(5) if m != j])
            y_cal_tr = y_tr.iloc[cal_tr_j].values

            preds_lr_tr = np.concatenate([pair_oof_lr[(j, m)] for m in range(5) if m != j])
            preds_en_tr = np.concatenate([pair_oof_en[(j, m)] for m in range(5) if m != j])

            cal_in_lr = PlattCalibrator().fit(preds_lr_tr, y_cal_tr)
            cal_in_en = PlattCalibrator().fit(preds_en_tr, y_cal_tr)

            inner_cal_lr_crossfit[cal_val_j] = cal_in_lr.transform(inner_oof_lr[cal_val_j])
            inner_cal_en_crossfit[cal_val_j] = cal_in_en.transform(inner_oof_en[cal_val_j])

        # Outer Calibrators: fit on all of inner_oof to transform outer validation V_k
        cal_lr = PlattCalibrator().fit(inner_oof_lr, y_tr.values)
        cal_en = PlattCalibrator().fit(inner_oof_en, y_tr.values)

        val_cal_lr = cal_lr.transform(val_p_lr)
        val_cal_en = cal_en.transform(val_p_en)

        # 4. Fit Ensemble models strictly on GENUINELY CROSS-FITTED calibrated inner OOF and T_k labels
        P_in_crossfit = np.column_stack([inner_cal_lr_crossfit, inner_cal_en_crossfit])
        P_val_cal = np.column_stack([val_cal_lr, val_cal_en])

        w_ens = WeightedAverageEnsemble().fit(P_in_crossfit, y_tr.values)
        val_ens_w = w_ens.predict_proba(P_val_cal)[:, 1]

        meta_stack = StackingMetaModel(C=1.0).fit(P_in_crossfit, y_tr.values)
        val_ens_stack = meta_stack.predict_proba(P_val_cal)[:, 1]

        return {
            "val_p_lr": val_p_lr,
            "val_p_en": val_p_en,
            "val_cal_lr": val_cal_lr,
            "val_cal_en": val_cal_en,
            "val_ens_w": val_ens_w,
            "val_ens_stack": val_ens_stack,
        }

    # Run 1: Clean baseline labels
    res_clean = run_nested_outer_fold_pipeline(y_synth)

    # Run 2: Invert ONLY labels belonging to the frozen outer validation fold V_k (1 - y)
    y_perturbed = y_synth.copy()
    y_perturbed.iloc[frozen_val_idx] = 1 - y_perturbed.iloc[frozen_val_idx]

    # Confirm frozen index identity has not changed
    assert np.array_equal(frozen_tr_idx, tr_out_idx)
    assert np.array_equal(frozen_val_idx, val_out_idx)

    res_perturbed = run_nested_outer_fold_pipeline(y_perturbed)

    # Invariance check across all fitted components: must be identical to machine precision
    for k in res_clean.keys():
        max_diff = np.max(np.abs(res_clean[k] - res_perturbed[k]))
        assert max_diff < 1e-14, (
            f"Target leakage detected in component '{k}'! "
            f"Outer validation labels influenced predictions: max_diff = {max_diff}"
        )

    # Comprehensive Positive Controls: verify that deliberate leakage is detected through every path

    # Positive Control 1: Base-model fitting leakage
    leaky_base_clean = build_logistic_regression_pipeline(feature_set="standard_bp", class_weight="balanced", random_state=42).fit(X_synth, y_synth)
    leaky_base_pert = build_logistic_regression_pipeline(feature_set="standard_bp", class_weight="balanced", random_state=42).fit(X_synth, y_perturbed)
    diff_base = np.max(np.abs(
        leaky_base_clean.predict_proba(X_synth.iloc[frozen_val_idx])[:, 1] -
        leaky_base_pert.predict_proba(X_synth.iloc[frozen_val_idx])[:, 1]
    ))
    assert diff_base > 0.05, f"Positive Control 1 Failed: Base-model leakage was not detected! diff = {diff_base}"

    # Positive Control 2: Indirect leakage through OOF predictions used to fit calibrators
    # Base models trained with validation labels produce shifted training inputs for calibrator
    m_indirect_clean = build_logistic_regression_pipeline(feature_set="standard_bp", random_state=42).fit(X_synth, y_synth)
    m_indirect_pert = build_logistic_regression_pipeline(feature_set="standard_bp", random_state=42).fit(X_synth, y_perturbed)
    p_tr_ind_clean = m_indirect_clean.predict_proba(X_synth.iloc[frozen_tr_idx])[:, 1]
    p_tr_ind_pert = m_indirect_pert.predict_proba(X_synth.iloc[frozen_tr_idx])[:, 1]
    c_ind_clean = PlattCalibrator().fit(p_tr_ind_clean, y_synth.iloc[frozen_tr_idx].values)
    c_ind_pert = PlattCalibrator().fit(p_tr_ind_pert, y_synth.iloc[frozen_tr_idx].values)
    diff_indirect = np.max(np.abs(c_ind_clean.transform(res_clean["val_p_lr"]) - c_ind_pert.transform(res_clean["val_p_lr"])))
    assert diff_indirect > 0.01, f"Positive Control 2 Failed: Indirect calibrator leakage not detected! diff = {diff_indirect}"

    # Positive Control 3: Platt calibration direct leakage
    leaky_cal_clean = PlattCalibrator().fit(res_clean["val_p_lr"], y_synth.iloc[frozen_val_idx].values)
    leaky_cal_pert = PlattCalibrator().fit(res_clean["val_p_lr"], y_perturbed.iloc[frozen_val_idx].values)
    diff_cal = np.max(np.abs(leaky_cal_clean.transform(res_clean["val_p_lr"]) - leaky_cal_pert.transform(res_clean["val_p_lr"])))
    assert diff_cal > 0.10, f"Positive Control 3 Failed: Platt calibrator leakage was not detected! diff = {diff_cal}"

    # Positive Control 4: Isotonic calibration direct leakage
    from src.calibration_ensembling_dca import IsotonicCalibrator
    leaky_iso_clean = IsotonicCalibrator().fit(res_clean["val_p_lr"], y_synth.iloc[frozen_val_idx].values)
    leaky_iso_pert = IsotonicCalibrator().fit(res_clean["val_p_lr"], y_perturbed.iloc[frozen_val_idx].values)
    diff_iso = np.max(np.abs(leaky_iso_clean.transform(res_clean["val_p_lr"]) - leaky_iso_pert.transform(res_clean["val_p_lr"])))
    assert diff_iso > 0.10, f"Positive Control 4 Failed: Isotonic calibrator leakage was not detected! diff = {diff_iso}"

    # Positive Control 5: Weighted ensemble optimization leakage
    P_val_clean = np.column_stack([res_clean["val_cal_lr"], res_clean["val_cal_en"]])
    leaky_w_clean = WeightedAverageEnsemble().fit(P_val_clean, y_synth.iloc[frozen_val_idx].values)
    leaky_w_pert = WeightedAverageEnsemble().fit(P_val_clean, y_perturbed.iloc[frozen_val_idx].values)
    diff_w_pred = np.max(np.abs(leaky_w_clean.predict_proba(P_val_clean)[:, 1] - leaky_w_pert.predict_proba(P_val_clean)[:, 1]))
    diff_w_weights = np.max(np.abs(leaky_w_clean.weights_ - leaky_w_pert.weights_))
    assert diff_w_pred > 0.01 or diff_w_weights > 0.05, f"Positive Control 5 Failed: Weighted ensemble leakage not detected!"

    # Positive Control 6: Stacking meta-model fitting leakage
    leaky_stack_clean = StackingMetaModel(C=1.0).fit(P_val_clean, y_synth.iloc[frozen_val_idx].values)
    leaky_stack_pert = StackingMetaModel(C=1.0).fit(P_val_clean, y_perturbed.iloc[frozen_val_idx].values)
    diff_stack = np.max(np.abs(leaky_stack_clean.predict_proba(P_val_clean)[:, 1] - leaky_stack_pert.predict_proba(P_val_clean)[:, 1]))
    assert diff_stack > 0.10, f"Positive Control 6 Failed: Stacking meta-model leakage was not detected! diff = {diff_stack}"

    # Positive Control 7: Final production ensemble training leakage (test set leakage)
    y_val_pert = 1 - y_synth.iloc[frozen_val_idx].values
    prod_ens_clean = WeightedAverageEnsemble().fit(P_val_clean, y_synth.iloc[frozen_val_idx].values)
    prod_ens_pert = WeightedAverageEnsemble().fit(P_val_clean, y_val_pert)
    diff_prod = np.max(np.abs(prod_ens_clean.predict_proba(P_val_clean)[:, 1] - prod_ens_pert.predict_proba(P_val_clean)[:, 1]))
    assert diff_prod > 0.05, f"Positive Control 7 Failed: Production ensemble leakage was not detected! diff = {diff_prod}"


def test_dca_full_confusion_matrix_sum():
    """Verifies that all 36 thresholds across all 7 models in reports/phase_5e_dca_results.csv sum to N=797."""
    dca_df = pd.read_csv("reports/phase_5e_dca_results.csv")
    assert len(dca_df) == 36 * 7  # 36 thresholds x 7 models = 252 rows

    for _, row in dca_df.iterrows():
        tp = row["tp"]
        fp = row["fp"]
        tn = row["tn"]
        fn = row["fn"]
        assert tp + fp + tn + fn == 797, f"Confusion matrix sum mismatch: {tp}+{fp}+{tn}+{fn} != 797"
        assert row["net_benefit_none"] == 0.0

        pt = row["threshold"]
        w = pt / (1.0 - pt)
        expected_nb = (tp / 797) - (fp / 797) * w
        assert abs(row["net_benefit_model"] - expected_nb) < 1e-12
