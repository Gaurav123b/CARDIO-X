"""
Phase 6 Model Validation and Multi-Disease Testing
=================================================
Validates the trained Phase 6 prognostic model bundles, calibration,
inference bounds, threshold logic, and feature set consistency.
"""

import os
import sys
import pytest
import numpy as np
import joblib

# Ensure repository root is in sys.path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from src.phase_6_models import SigmoidPlattCalibrator
from src.phase_6_multidisease_predictor import Phase6MultiDiseasePredictor

# Ensure calibrator unpickling
import __main__
__main__.SigmoidPlattCalibrator = SigmoidPlattCalibrator

MODELS_DIR = os.path.join(_repo_root, "models")

EXPECTED_MODELS = [
    "phase6_cvd_lipid_enhanced.joblib",
    "phase6_anychd_model.joblib",
    "phase6_stroke_model.joblib",
    "phase6_hospmi_model.joblib",
    "phase6_mi_fchd_model.joblib",
    "phase6_angina_model.joblib",
    "phase6_hyperten_model.joblib",
]


@pytest.fixture
def predictor():
    return Phase6MultiDiseasePredictor(models_dir=MODELS_DIR)


@pytest.fixture
def sample_patient():
    return {
        "AGE": 55.0,
        "SEX": 1,
        "CURSMOKE": 1,
        "CIGPDAY": 20.0,
        "educ": 2.0,
        "BPMEDS": 0,
        "PREVHYP": 1,
        "HEARTRTE": 75.0,
        "TOTCHOL": 240.0,
        "BMI": 28.5,
        "DIABETES": 0,
        "GLUCOSE": 85.0,
        "SYSBP": 145.0,
        "DIABP": 92.0,
    }


def test_phase_6_model_files_exist():
    """All 7 Phase 6 model bundles must exist in models/."""
    for filename in EXPECTED_MODELS:
        path = os.path.join(MODELS_DIR, filename)
        assert os.path.exists(path), f"Phase 6 model file missing: {filename}"


def test_phase_6_bundle_structure():
    """Each Phase 6 bundle must contain pipeline, calibrator, threshold, and metrics."""
    for filename in EXPECTED_MODELS:
        path = os.path.join(MODELS_DIR, filename)
        bundle = joblib.load(path)

        assert "pipeline" in bundle, f"{filename} missing 'pipeline'"
        assert "calibrator" in bundle, f"{filename} missing 'calibrator'"
        assert "threshold" in bundle, f"{filename} missing 'threshold'"
        assert "features" in bundle, f"{filename} missing 'features'"

        thresh = bundle["threshold"]
        assert isinstance(thresh, (int, float, np.number))
        assert 0.0 < thresh < 1.0, f"{filename} has invalid threshold: {thresh}"

        # Calibrator must be fitted
        calibrator = bundle["calibrator"]
        assert hasattr(calibrator, "transform"), f"{filename} calibrator missing transform()"


def test_phase_6_predictor_loads_all_models(predictor):
    """Predictor must load all 7 supported diseases."""
    for dis in Phase6MultiDiseasePredictor.SUPPORTED_DISEASES:
        assert predictor.is_model_available(dis), f"Model {dis} not available in predictor"


def test_phase_6_prediction_with_lipids(predictor, sample_patient):
    """Predictions with complete lipid panel for normotensive patient must produce bounded probabilities and decisions across all 7 models."""
    patient_norm = sample_patient.copy()
    patient_norm["PREVHYP"] = 0
    patient_norm["BPMEDS"] = 0
    preds = predictor.predict_all_diseases(patient_norm, hdl=48.0, ldl=145.0)

    for dis, res in preds.items():
        assert res is not None, f"Prediction for {dis} was None despite complete lipids"
        assert res["status"] == "eligible", f"{dis} expected status 'eligible', got {res.get('status')}"
        prob = res["calibrated_probability"]
        assert 0.0 <= prob <= 1.0, f"{dis} calibrated probability out of bounds: {prob}"

        thresh = res["threshold"]
        assert 0.0 < thresh < 1.0

        decision = res["decision"]
        assert decision in ["Event Predicted", "No Event Predicted"]

        if prob >= thresh:
            assert res["is_event"] is True
            assert decision == "Event Predicted"
        else:
            assert res["is_event"] is False
            assert decision == "No Event Predicted"


def test_hyperten_ineligible_when_prevhyp_or_bpmeds_positive(predictor, sample_patient):
    """
    HYPERTEN model must return status='ineligible', calibrated_probability=None,
    probability_percentage=None, and decision='Not Applicable' when PREVHYP=1 or BPMEDS=1,
    consistent with audited normotensive training cohort eligibility.
    """
    # 1. Patient with PREVHYP=1, BPMEDS=0
    patient_prevhyp = sample_patient.copy()
    patient_prevhyp["PREVHYP"] = 1
    patient_prevhyp["BPMEDS"] = 0
    res1 = predictor.predict_disease("HYPERTEN", patient_prevhyp, hdl=48.0, ldl=145.0)
    assert res1 is not None
    assert res1["status"] == "ineligible"
    assert res1["calibrated_probability"] is None
    assert res1["probability_percentage"] is None
    assert res1["decision"] == "Not Applicable"
    assert res1["is_event"] is None
    assert "Pre-existing hypertension reported" in res1["reason"]

    # 2. Patient with PREVHYP=0, BPMEDS=1
    patient_bpmeds = sample_patient.copy()
    patient_bpmeds["PREVHYP"] = 0
    patient_bpmeds["BPMEDS"] = 1
    res2 = predictor.predict_disease("HYPERTEN", patient_bpmeds, hdl=48.0, ldl=145.0)
    assert res2 is not None
    assert res2["status"] == "ineligible"
    assert res2["calibrated_probability"] is None
    assert res2["probability_percentage"] is None
    assert res2["decision"] == "Not Applicable"
    assert res2["is_event"] is None

    # 3. Patient with PREVHYP=1, BPMEDS=1
    patient_both = sample_patient.copy()
    patient_both["PREVHYP"] = 1
    patient_both["BPMEDS"] = 1
    res3 = predictor.predict_disease("HYPERTEN", patient_both, hdl=48.0, ldl=145.0)
    assert res3 is not None
    assert res3["status"] == "ineligible"
    assert res3["calibrated_probability"] is None

    # 4. Ineligible status must not alter trained threshold or bundle features
    bundle = predictor.bundles["HYPERTEN"]
    assert res1["threshold"] == bundle["threshold"]
    assert "PREVHYP" not in bundle["features"]


def test_phase_6_prediction_missing_lipids_returns_none(predictor, sample_patient):
    """When lipids are None, lipid-dependent disease models must return None."""
    preds = predictor.predict_all_diseases(sample_patient, hdl=None, ldl=None)

    for dis in Phase6MultiDiseasePredictor.SUPPORTED_DISEASES:
        assert preds[dis] is None, f"{dis} should return None when lipids are missing"


def test_hyperten_feature_set_excludes_prevhyp(predictor):
    """HYPERTEN model must not include PREVHYP in its predictors (normotensive cohort)."""
    bundle = predictor.bundles["HYPERTEN"]
    features = bundle["features"]
    assert "PREVHYP" not in features, "HYPERTEN feature set must exclude PREVHYP"


def test_cvd_lipid_enhanced_model_features(predictor):
    """Lipid-enhanced CVD model must include HDL and LDL as supplementary predictors."""
    bundle = predictor.bundles["CVD_LIPID"]
    features = bundle["features"]
    assert "HDLC" in features, "CVD_LIPID must include HDLC"
    assert "LDLC" in features, "CVD_LIPID must include LDLC"
    assert len(features) == 16, f"Expected 16 features, got {len(features)}"
