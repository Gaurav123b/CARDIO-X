"""
CARDIO-X: Phase 5F Unit and Integration Test Suite
===================================================
Automated test suite verifying the Phase 5F Individual Patient Prediction Module:
- Model loading and pipeline initialization
- Training cohort distribution bounds enforcement (N=3,186)
- Input schema validation and rejection of out-of-range inputs
- Explicit flagging of inconsistent smoking profiles without silent modification
- Hemodynamic physiological consistency checks (SYSBP > DIABP)
- End-to-end multi-model inference (base models, calibrators, ensembles)
- Pure numerical probability outputs without unsupported clinical classifications
- Monotonic risk gradient across contrastive clinical archetypes
- Interactive Streamlit application interface execution (AppTest)
- Preservation of historical model artifact integrity (SHA-256 digests)
"""

import os
import sys
import hashlib
import pytest
import numpy as np
import pandas as pd

# Ensure repository root is on sys.path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from src.phase_5f_prediction import (
    CardioXPredictor,
    PatientValidationError,
    CANONICAL_FEATURES,
    TRAINING_RANGES,
    RESEARCH_DISCLAIMER,
)


@pytest.fixture(scope="module")
def predictor():
    """Initializes and caches the CardioXPredictor instance."""
    return CardioXPredictor(model_dir="models")


@pytest.fixture
def valid_patient_a():
    """Low-risk archetype: 42yo Female, Non-Smoker, Normotensive."""
    return {
        "AGE": 42.0,
        "SEX": 0,
        "CURSMOKE": 0,
        "CIGPDAY": 0.0,
        "educ": 4.0,
        "BPMEDS": 0,
        "PREVHYP": 0,
        "HEARTRTE": 68.0,
        "TOTCHOL": 185.0,
        "BMI": 22.4,
        "DIABETES": 0,
        "GLUCOSE": 78.0,
        "SYSBP": 115.0,
        "DIABP": 74.0,
    }


@pytest.fixture
def valid_patient_b():
    """High-risk archetype: 64yo Male, Heavy Smoker, Diabetic, Severe HTN."""
    return {
        "AGE": 64.0,
        "SEX": 1,
        "CURSMOKE": 1,
        "CIGPDAY": 25.0,
        "educ": 1.0,
        "BPMEDS": 1,
        "PREVHYP": 1,
        "HEARTRTE": 84.0,
        "TOTCHOL": 275.0,
        "BMI": 32.1,
        "DIABETES": 1,
        "GLUCOSE": 145.0,
        "SYSBP": 162.0,
        "DIABP": 98.0,
    }


# ===========================================================================
# 1. Model Loading and Initialization Tests
# ===========================================================================

def test_model_loading(predictor):
    """Verifies that all required base models, calibrators, and ensembles load successfully."""
    # Check 4 base models
    for key in ["LR", "RF", "XGB", "EN"]:
        assert key in predictor.base_models
        assert hasattr(predictor.base_models[key], "predict_proba")

    # Check 4 Platt calibrators
    for key in ["LR", "RF", "XGB", "EN"]:
        assert key in predictor.platt_calibrators
        assert hasattr(predictor.platt_calibrators[key], "transform")

    # Check ensembles
    assert "weighted" in predictor.ensembles
    assert "stacking" in predictor.ensembles
    assert hasattr(predictor.ensembles["weighted"], "predict_proba")
    assert hasattr(predictor.ensembles["stacking"], "predict_proba")


def test_supported_models_list(predictor):
    """Verifies that the supported models list contains all expected architectures."""
    expected = [
        "Elastic Net (Platt Calibrated)",
        "XGBoost (Platt Calibrated)",
        "Weighted Average Ensemble",
        "Stacking Meta-Model",
        "Simple Average Ensemble",
        "Logistic Regression (Platt Calibrated)",
        "Random Forest (Platt Calibrated)",
        "Elastic Net (Raw)",
        "XGBoost (Raw)",
        "Logistic Regression (Raw)",
        "Random Forest (Raw)",
    ]
    for model in expected:
        assert model in predictor.SUPPORTED_MODELS


# ===========================================================================
# 2. Input Validation Tests
# ===========================================================================

def test_valid_input_cleaning(valid_patient_a):
    """Verifies that valid patient dictionaries pass validation and retain canonical features."""
    clean = CardioXPredictor.validate_patient_input(valid_patient_a)
    assert set(clean.keys()) == set(CANONICAL_FEATURES)
    assert clean["AGE"] == 42.0
    assert clean["SEX"] == 0
    assert clean["CURSMOKE"] == 0
    assert clean["SYSBP"] == 115.0
    assert clean["DIABP"] == 74.0


def test_missing_feature_raises_error(valid_patient_a):
    """Verifies that omitting any canonical feature raises PatientValidationError."""
    for feat in CANONICAL_FEATURES:
        incomplete = valid_patient_a.copy()
        del incomplete[feat]
        with pytest.raises(PatientValidationError, match="Missing required clinical features"):
            CardioXPredictor.validate_patient_input(incomplete)


def test_non_numeric_input_raises_error(valid_patient_a):
    """Verifies that non-numeric inputs for continuous features raise PatientValidationError."""
    invalid = valid_patient_a.copy()
    invalid["SYSBP"] = "one-hundred-twenty"
    with pytest.raises(PatientValidationError, match="Invalid non-numeric input"):
        CardioXPredictor.validate_patient_input(invalid)


@pytest.mark.parametrize("feature,invalid_val", [
    ("AGE", 30.0),      # Below training min 32.0
    ("AGE", 75.0),      # Above training max 70.0
    ("HEARTRTE", 40.0), # Below training min 44.0
    ("HEARTRTE", 150.0),# Above training max 140.0
    ("TOTCHOL", 100.0), # Below training min 113.0
    ("TOTCHOL", 720.0), # Above training max 696.0
    ("BMI", 14.0),      # Below training min 15.54
    ("BMI", 60.0),      # Above training max 56.80
    ("GLUCOSE", 35.0),  # Below training min 40.0
    ("GLUCOSE", 450.0), # Above training max 394.0
    ("SYSBP", 80.0),    # Below training min 83.5
    ("SYSBP", 310.0),   # Above training max 295.0
    ("DIABP", 45.0),    # Below training min 50.0
    ("DIABP", 150.0),   # Above training max 142.5
    ("CIGPDAY", -1.0),  # Below training min 0.0
    ("CIGPDAY", 80.0),  # Above training max 70.0
])
def test_training_cohort_bounds_enforcement(valid_patient_a, feature, invalid_val):
    """Verifies that continuous features outside empirical training bounds raise PatientValidationError."""
    invalid = valid_patient_a.copy()
    invalid[feature] = invalid_val
    if feature == "CIGPDAY" and invalid_val > 0:
        invalid["CURSMOKE"] = 1
    with pytest.raises(PatientValidationError, match="outside the empirical training data range"):
        CardioXPredictor.validate_patient_input(invalid)


@pytest.mark.parametrize("sex_input,expected_modeled", [
    (0, 0),
    ("0", 0),
    (2, 0),            # Raw Framingham Female code
    ("2", 0),
    ("female", 0),
    ("Female", 0),
    ("f", 0),
    (1, 1),            # Modeled and raw Framingham Male code
    ("1", 1),
    ("male", 1),
    ("Male", 1),
    ("m", 1),
])
def test_sex_encoding_support(valid_patient_a, sex_input, expected_modeled):
    """Verifies that both modeled (0=F, 1=M) and raw Framingham (2=F, 1=M) codes are supported."""
    patient = valid_patient_a.copy()
    patient["SEX"] = sex_input
    clean = CardioXPredictor.validate_patient_input(patient)
    assert clean["SEX"] == expected_modeled


def test_invalid_sex_raises_error(valid_patient_a):
    """Verifies that invalid SEX values raise PatientValidationError."""
    invalid = valid_patient_a.copy()
    invalid["SEX"] = 3
    with pytest.raises(PatientValidationError, match="Invalid numeric code for SEX"):
        CardioXPredictor.validate_patient_input(invalid)

    invalid_str = valid_patient_a.copy()
    invalid_str["SEX"] = "unknown"
    with pytest.raises(PatientValidationError, match="Invalid value for SEX"):
        CardioXPredictor.validate_patient_input(invalid_str)


@pytest.mark.parametrize("binary_feature", ["CURSMOKE", "BPMEDS", "PREVHYP", "DIABETES"])
def test_invalid_binary_values(valid_patient_a, binary_feature):
    """Verifies that invalid binary values raise PatientValidationError."""
    invalid = valid_patient_a.copy()
    invalid[binary_feature] = 3
    with pytest.raises(PatientValidationError, match="Invalid numeric code for binary feature"):
        CardioXPredictor.validate_patient_input(invalid)

    invalid_str = valid_patient_a.copy()
    invalid_str[binary_feature] = "unknown"
    with pytest.raises(PatientValidationError, match="Invalid binary value"):
        CardioXPredictor.validate_patient_input(invalid_str)


def test_smoking_consistency_non_smoker_positive_cigs(valid_patient_a):
    """Verifies that non-smoker with positive cigarette count raises PatientValidationError."""
    invalid = valid_patient_a.copy()
    invalid["CURSMOKE"] = 0
    invalid["CIGPDAY"] = 15.0
    with pytest.raises(PatientValidationError, match="Inconsistent smoking profile"):
        CardioXPredictor.validate_patient_input(invalid)


def test_smoking_consistency_active_smoker_zero_cigs_no_silent_modification(valid_patient_a):
    """Verifies that active smoker with 0 cigarettes raises PatientValidationError without silent modification."""
    invalid = valid_patient_a.copy()
    invalid["CURSMOKE"] = 1
    invalid["CIGPDAY"] = 0.0
    with pytest.raises(PatientValidationError, match="Inconsistent smoking profile: CURSMOKE=1 .* but CIGPDAY=0"):
        CardioXPredictor.validate_patient_input(invalid)


@pytest.mark.parametrize("educ_val", [0, 5, 2.5, "doctoral"])
def test_invalid_education_level(valid_patient_a, educ_val):
    """Verifies that invalid education values raise PatientValidationError."""
    invalid = valid_patient_a.copy()
    invalid["educ"] = educ_val
    with pytest.raises(PatientValidationError, match="Invalid education level"):
        CardioXPredictor.validate_patient_input(invalid)


def test_hemodynamic_consistency_check(valid_patient_a):
    """Verifies that SYSBP <= DIABP raises PatientValidationError."""
    # SYSBP < DIABP
    invalid1 = valid_patient_a.copy()
    invalid1["SYSBP"] = 100.0
    invalid1["DIABP"] = 110.0
    with pytest.raises(PatientValidationError, match="Physiological violation: Systolic Blood Pressure"):
        CardioXPredictor.validate_patient_input(invalid1)

    # SYSBP == DIABP
    invalid2 = valid_patient_a.copy()
    invalid2["SYSBP"] = 100.0
    invalid2["DIABP"] = 100.0
    with pytest.raises(PatientValidationError, match="Physiological violation: Systolic Blood Pressure"):
        CardioXPredictor.validate_patient_input(invalid2)


# ===========================================================================
# 3. Prediction Output and Numerical Boundaries Tests
# ===========================================================================

def test_predict_all_models_output_structure(predictor, valid_patient_a):
    """Verifies the output structure and mathematical bounds of predict_all_models."""
    res = predictor.predict_all_models(valid_patient_a)

    assert "patient_data" in res
    assert "raw_probabilities" in res
    assert "platt_probabilities" in res
    assert "ensemble_probabilities" in res
    assert "timestamp" in res

    # Verify probability bounds [0.0, 1.0]
    for m, p in res["raw_probabilities"].items():
        assert 0.0 <= p <= 1.0, f"Raw probability for {m} out of bounds: {p}"

    for m, p in res["platt_probabilities"].items():
        assert 0.0 <= p <= 1.0, f"Platt probability for {m} out of bounds: {p}"

    for m, p in res["ensemble_probabilities"].items():
        assert 0.0 <= p <= 1.0, f"Ensemble probability for {m} out of bounds: {p}"


def test_predict_individual_model_all_supported(predictor, valid_patient_a):
    """Verifies that predict() executes properly for all 11 supported models."""
    for model_name in predictor.SUPPORTED_MODELS:
        res = predictor.predict(valid_patient_a, model_name=model_name)

        assert res["model_name"] == model_name
        assert 0.0 <= res["predicted_risk_probability"] <= 1.0
        assert res["predicted_risk_percentage"].endswith("%")
        assert res["disclaimer"] == RESEARCH_DISCLAIMER
        assert "prediction_timestamp" in res

        # Ensure NO unsupported clinical classification keys are present
        assert "risk_stratum" not in res
        assert "risk_color" not in res
        assert "treatment_recommendation" not in res


def test_unsupported_model_raises_error(predictor, valid_patient_a):
    """Verifies that requesting an unsupported model raises ValueError."""
    with pytest.raises(ValueError, match="Unsupported model"):
        predictor.predict(valid_patient_a, model_name="Deep Neural Network 3000")


# ===========================================================================
# 4. Clinical Monotonicity and Risk Gradient Tests
# ===========================================================================

def test_contrastive_archetype_risk_gradient(predictor, valid_patient_a, valid_patient_b):
    """
    Verifies clinical monotonicity: Patient B (high risk archetype) must yield
    strictly higher risk probability than Patient A (low risk archetype) across all models.
    """
    res_a = predictor.predict_all_models(valid_patient_a)
    res_b = predictor.predict_all_models(valid_patient_b)

    # Check across all raw models
    for m in ["LR", "RF", "XGB", "EN"]:
        prob_a = res_a["raw_probabilities"][m]
        prob_b = res_b["raw_probabilities"][m]
        assert prob_b > prob_a, f"Monotonicity violation on raw model {m}: {prob_b} <= {prob_a}"

    # Check across all Platt-calibrated models
    for m in ["LR", "RF", "XGB", "EN"]:
        prob_a = res_a["platt_probabilities"][m]
        prob_b = res_b["platt_probabilities"][m]
        assert prob_b > prob_a, f"Monotonicity violation on Platt model {m}: {prob_b} <= {prob_a}"

    # Check across all ensembles
    for ens in ["simple_average", "weighted_average", "stacking"]:
        prob_a = res_a["ensemble_probabilities"][ens]
        prob_b = res_b["ensemble_probabilities"][ens]
        assert prob_b > prob_a, f"Monotonicity violation on ensemble {ens}: {prob_b} <= {prob_a}"


# ===========================================================================
# 5. Interactive Streamlit Interface Tests (AppTest)
# ===========================================================================

def test_streamlit_interface_prediction_flow():
    """Verifies that the actual Streamlit interface loads, accepts input, and displays predictions."""
    from streamlit.testing.v1 import AppTest

    app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))
    at = AppTest.from_file(app_path)
    at.run()
    assert not at.exception, f"App load raised exception: {at.exception}"

    # Click PREDICT button
    assert len(at.button) > 0
    at.button[0].click()
    at.run()

    assert not at.exception, f"App execution raised exception: {at.exception}"
    assert len(at.error) == 0, f"App showed errors: {[e.value for e in at.error]}"
    assert len(at.metric) >= 1, "App failed to render prediction metric"

    metric_val = at.metric[0].value
    assert "%" in metric_val and "p = " in metric_val, f"Unexpected metric text: {metric_val}"


# ===========================================================================
# 6. Historical Model Artifact Integrity Tests (SHA-256)
# ===========================================================================

def test_historical_model_sha256_integrity():
    """
    Verifies that all Phase 5A-5D baseline model files and Phase 5E calibration artifacts
    remain bitwise unchanged with identical verified SHA-256 digests.
    """
    expected_digests = {
        "models/logistic_regression_baseline.joblib": "9fd0d61365c85447093aa023deac3cb6c2d9bc58304eeab4311d3f0c2212f097",
        "models/random_forest_standard_bp_baseline.joblib": "4c92bd55e24f43c12c9c73dde7c097ba1e4b7693a9f128e40d00275138a93186",
        "models/xgboost_baseline.joblib": "40eee710314422dc59a7c62077d482c36c48d52edd444f0bd90900dca7e5e36d",
        "models/elastic_net_logistic_regression.joblib": "ba9d04a9c4a2a6cebf7219b8587a2991efe02a1e163543dcb339aeac2b2d00d1",
        "models/phase5e_calibrator_lr_platt.joblib": "70b8b0d8d08691e51d109fb184029ca5fe68a7d58d03d32182cc2c6c62d36d22",
        "models/phase5e_calibrator_rf_platt.joblib": "6b7818a29b3f5ad8457156938f7cc6149009ef3db57eeae4d47a942bf273a326",
        "models/phase5e_calibrator_xgb_platt.joblib": "009f5661ef8e233bd8dc0036311401667640d7a79be54594350c1b4580ab1282",
        "models/phase5e_calibrator_en_platt.joblib": "f4cbaedffe701e5afb9ac6e4d73f0c9a737e1e992b791cf5d26486ce39d1959a",
        "models/phase5e_ensemble_weighted_average.joblib": "781e682b8008caf45fc03d69a90c92ac6da1e1a1af7b2b07ab927b517fbf756e",
        "models/phase5e_ensemble_stacking_meta_model.joblib": "63aa68161cf861aeb0e1e81c1a96999506697d2a9f7be2c0ad07a0b3bdb8f6da",
    }

    for path, expected_hash in expected_digests.items():
        assert os.path.exists(path), f"Artifact missing: {path}"
        with open(path, "rb") as f:
            actual_hash = hashlib.sha256(f.read()).hexdigest()
        assert actual_hash == expected_hash, (
            f"SHA-256 mismatch for {path}!\n"
            f"Expected: {expected_hash}\n"
            f"Actual:   {actual_hash}"
        )
