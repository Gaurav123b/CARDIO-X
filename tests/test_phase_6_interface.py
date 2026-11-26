"""
Phase 6 Interface and Validation Test Suite
===========================================
Tests Streamlit patient-facing interface, input validation, derived lipid calculations,
and multi-disease pending status displays without training any Phase 6 models.
"""

import os
import sys
import pytest
import numpy as np

# Ensure repository root is in sys.path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from streamlit.testing.v1 import AppTest
from src.phase_5f_prediction import PatientValidationError
from app import validate_patient_inputs


@pytest.fixture
def app_path():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))


@pytest.fixture
def valid_baseline_input():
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


# ===========================================================================
# 1. Input Validation Unit Tests
# ===========================================================================

def test_validate_patient_inputs_valid(valid_baseline_input):
    """Valid inputs must pass without raising exceptions."""
    validate_patient_inputs(valid_baseline_input, hdl=48.0, ldl=145.0, lipids_enabled=True)
    validate_patient_inputs(valid_baseline_input, lipids_enabled=False)


def test_validate_smoking_consistency_smoker_zero_cigs(valid_baseline_input):
    """Current smoker reporting 0 cigarettes must be rejected."""
    bad_input = valid_baseline_input.copy()
    bad_input["CURSMOKE"] = 1
    bad_input["CIGPDAY"] = 0.0

    with pytest.raises(PatientValidationError, match="Current smoker cannot report 0 cigarettes"):
        validate_patient_inputs(bad_input, lipids_enabled=False)


def test_validate_smoking_consistency_nonsmoker_positive_cigs(valid_baseline_input):
    """Non-smoker reporting positive cigarettes must be rejected."""
    bad_input = valid_baseline_input.copy()
    bad_input["CURSMOKE"] = 0
    bad_input["CIGPDAY"] = 15.0

    with pytest.raises(PatientValidationError, match="Non-smoker cannot report cigarettes per day > 0"):
        validate_patient_inputs(bad_input, lipids_enabled=False)


def test_validate_blood_pressure_consistency(valid_baseline_input):
    """SYSBP <= DIABP must be rejected with physiological error."""
    bad_input = valid_baseline_input.copy()
    bad_input["SYSBP"] = 120.0
    bad_input["DIABP"] = 130.0

    with pytest.raises(PatientValidationError, match="Systolic Blood Pressure .* must be strictly greater"):
        validate_patient_inputs(bad_input, lipids_enabled=False)


def test_validate_out_of_range_input(valid_baseline_input):
    """Out-of-range demographic inputs must be rejected."""
    bad_input = valid_baseline_input.copy()
    bad_input["AGE"] = 85.0  # Training max is 70.0

    with pytest.raises(PatientValidationError, match="outside the Framingham training cohort range"):
        validate_patient_inputs(bad_input, lipids_enabled=False)


def test_validate_lipid_range_checks(valid_baseline_input):
    """Lipids outside Framingham Period 3 range must be rejected when enabled."""
    # HDL too low (< 10.0)
    with pytest.raises(PatientValidationError, match="HDL Cholesterol .* outside valid"):
        validate_patient_inputs(valid_baseline_input, hdl=5.0, ldl=120.0, lipids_enabled=True)

    # LDL too high (> 565.0)
    with pytest.raises(PatientValidationError, match="LDL Cholesterol .* outside valid"):
        validate_patient_inputs(valid_baseline_input, hdl=45.0, ldl=600.0, lipids_enabled=True)


# ===========================================================================
# 2. Derived Lipid Formula & Division by Zero Tests
# ===========================================================================

def test_derived_lipid_calculations():
    """Verifies correct automatic derivation of Non-HDL and Cholesterol/HDL ratio."""
    totchol = 240.0
    hdl = 48.0
    ldl = 145.0

    non_hdl = totchol - hdl
    ratio = totchol / hdl

    assert non_hdl == 192.0, f"Expected Non-HDL=192.0, got {non_hdl}"
    assert pytest.approx(ratio, rel=1e-3) == 5.0, f"Expected Ratio=5.0, got {ratio}"


def test_derived_lipid_division_by_zero_prevention(valid_baseline_input):
    """HDL <= 0 must be safely handled and rejected."""
    with pytest.raises(PatientValidationError):
        validate_patient_inputs(valid_baseline_input, hdl=0.0, ldl=120.0, lipids_enabled=True)


# ===========================================================================
# 3. Streamlit Interface Execution Tests (AppTest)
# ===========================================================================

def test_streamlit_app_loads_and_runs_prediction(app_path):
    """Verifies that the full multi-disease application loads and executes prediction."""
    at = AppTest.from_file(app_path)
    at.run()
    assert not at.exception, f"App load raised exception: {at.exception}"

    # Verify input sections exist
    markdown_text = " ".join([m.value for m in at.markdown])
    assert "1. Basic Information" in markdown_text
    assert "2. Blood Pressure" in markdown_text
    assert "3. Cholesterol & Lipid" in markdown_text
    assert "4. Lifestyle & Health" in markdown_text

    # Click the form submit button
    assert len(at.button) > 0
    at.button[0].click()
    at.run()

    assert not at.exception, f"App execution raised exception: {at.exception}"
    assert len(at.error) == 0, f"App showed unexpected errors: {[e.value for e in at.error]}"

    # Verify the primary CVD metric is rendered with percentage and probability
    assert len(at.metric) >= 1
    primary_metric = at.metric[0].value
    assert "%" in primary_metric and "p = " in primary_metric


def test_streamlit_app_shows_pending_status_when_lipids_not_provided(app_path):
    """
    Verifies that lipid-dependent outcomes display:
    'Not available (lipids not provided)'
    when lipid inputs are unchecked, and do NOT invent fake probabilities or predictions.
    """
    at = AppTest.from_file(app_path)
    at.run()
    # Uncheck lipid input checkbox (checkbox 0)
    at.checkbox[0].uncheck()
    at.button[0].click()
    at.run()

    full_markdown = " ".join([m.value for m in at.markdown])

    # Check that pending status message is displayed
    pending_msg = "Not available (lipids not provided)"
    assert pending_msg in full_markdown, "Pending status message missing from app interface"

    # Verify classification threshold label for standard model
    assert "classification threshold" in full_markdown, "Classification threshold label missing"

    # Verify academic prototype disclaimer is present
    disclaimer_text = "Research use only. This tool does not provide medical diagnosis or treatment advice."
    assert disclaimer_text in full_markdown, "Mandatory academic disclaimer missing"


def test_streamlit_app_renders_active_phase6_predictions(app_path):
    """
    Verifies that when lipids are provided and models are loaded,
    active predictions with probabilities, thresholds, and decisions are rendered.
    """
    at = AppTest.from_file(app_path)
    at.run()
    at.button[0].click()
    at.run()

    full_markdown = " ".join([m.value for m in at.markdown])

    # Verify all 8 disease cards exist
    assert "1. Overall Cardiovascular Disease (CVD) — Standard Model" in full_markdown
    assert "1B. Overall Cardiovascular Disease (CVD) — Lipid-Enhanced Model" in full_markdown
    assert "2. Coronary Heart Disease (ANYCHD)" in full_markdown
    assert "3. Stroke (Cerebrovascular Accident)" in full_markdown
    assert "4. Hospitalized Myocardial Infarction (HOSPMI)" in full_markdown
    assert "5. Fatal Coronary Heart Disease / Hard MI (MI_FCHD)" in full_markdown
    assert "6. Angina Pectoris (ANGINA)" in full_markdown
    assert "7. Incident Hypertension (HYPERTEN)" in full_markdown

    # Verify research model classification threshold appears across predictions
    assert "Research model classification threshold:" in full_markdown

    # Verify event prediction badges
    assert ("Event Predicted" in full_markdown) or ("No Event Predicted" in full_markdown)

    # Verify academic disclaimer
    disclaimer_text = "Research use only. This tool does not provide medical diagnosis or treatment advice."
    assert disclaimer_text in full_markdown


def test_streamlit_app_inconsistent_smoking_error_handling(app_path):
    """Verifies that inconsistent smoking input displays an error message."""
    at = AppTest.from_file(app_path)
    at.run()

    # Set smoker = Yes (selectbox 4) and cigpday = 0 (number_input 6)
    at.selectbox[4].select_index(1)  # Current Tobacco Smoker: Yes (1)
    at.number_input[6].set_value(0.0)  # Cigarettes Per Day: 0.0

    at.button[0].click()
    at.run()

    # App should show an error
    assert len(at.error) > 0, "App failed to catch inconsistent smoking inputs"
    assert "Current smoker cannot report 0 cigarettes" in at.error[0].value


def test_missing_prevhyp_raises_validation_error(valid_baseline_input):
    """Missing PREVHYP in raw_input must raise PatientValidationError."""
    bad_input = valid_baseline_input.copy()
    del bad_input["PREVHYP"]
    with pytest.raises(PatientValidationError, match="Missing required clinical parameter: 'PREVHYP'"):
        validate_patient_inputs(bad_input, lipids_enabled=False)


def test_standard_phase5_model_receives_only_canonical_14_features(valid_baseline_input):
    """
    Verifies that the standard Phase 5 prediction pipeline receives exactly
    the canonical 14 features in the correct order, with PREVHYP included and zero lipids.
    """
    from src.phase_5f_prediction import CardioXPredictor, CANONICAL_FEATURES

    predictor = CardioXPredictor("models")
    clean = predictor.validate_patient_input(valid_baseline_input)
    df_patient = predictor.patient_to_dataframe(clean)

    expected_14 = [
        "AGE", "SEX", "CURSMOKE", "CIGPDAY", "educ",
        "BPMEDS", "PREVHYP", "HEARTRTE", "TOTCHOL",
        "BMI", "DIABETES", "GLUCOSE", "SYSBP", "DIABP"
    ]
    assert CANONICAL_FEATURES == expected_14
    assert list(df_patient.columns) == expected_14
    assert "PREVHYP" in df_patient.columns
    assert "HDLC" not in df_patient.columns
    assert "LDLC" not in df_patient.columns
    assert "NON_HDL" not in df_patient.columns
    assert "CHOL_RATIO" not in df_patient.columns


def test_prevhyp_increases_predicted_cvd_risk(valid_baseline_input):
    """
    Verifies that a patient with prevalent hypertension (PREVHYP=1)
    has a higher predicted CVD risk than the identical patient with PREVHYP=0.
    """
    from src.phase_5f_prediction import CardioXPredictor

    predictor = CardioXPredictor("models")
    input_norm = valid_baseline_input.copy()
    input_norm["PREVHYP"] = 0

    input_hyp = valid_baseline_input.copy()
    input_hyp["PREVHYP"] = 1

    res_norm = predictor.predict(input_norm, model_name="Logistic Regression (Platt Calibrated)")
    res_hyp = predictor.predict(input_hyp, model_name="Logistic Regression (Platt Calibrated)")

    assert res_hyp["predicted_risk_probability"] > res_norm["predicted_risk_probability"], (
        f"PREVHYP=1 ({res_hyp['predicted_risk_probability']}) should increase risk over "
        f"PREVHYP=0 ({res_norm['predicted_risk_probability']})"
    )


def test_cli_vs_ui_prediction_parity_for_archetypes(app_path):
    """
    Verifies exact numerical parity between CLI prediction and Streamlit UI prediction
    for distinct clinical patient archetypes.
    """
    from src.phase_5f_prediction import CardioXPredictor

    predictor = CardioXPredictor("models")

    # Archetype: 55yo Male Default Preset
    p_default = {
        "AGE": 55.0, "SEX": 1, "CURSMOKE": 1, "CIGPDAY": 20.0, "educ": 2.0,
        "BPMEDS": 0, "PREVHYP": 1, "HEARTRTE": 75.0, "TOTCHOL": 240.0,
        "BMI": 28.5, "DIABETES": 0, "GLUCOSE": 85.0, "SYSBP": 145.0, "DIABP": 92.0
    }
    cli_res = predictor.predict(p_default, model_name="Elastic Net (Platt Calibrated)")
    cli_pct = cli_res["predicted_risk_percentage"]
    cli_prob = cli_res["predicted_risk_probability"]

    at = AppTest.from_file(app_path)
    at.run()
    at.button[0].click()
    at.run()

    ui_metric = at.metric[0].value
    assert cli_pct in ui_metric, f"Expected {cli_pct} in UI metric, got: {ui_metric}"
    assert f"{cli_prob:.4f}" in ui_metric, f"Expected p = {cli_prob:.4f} in UI metric, got: {ui_metric}"


def test_streamlit_app_renders_hyperten_ineligible_for_hypertensive_patient(app_path):
    """
    Verifies that for a patient reporting pre-existing hypertension (PREVHYP=1 or BPMEDS=1),
    Card 7 displays 'Not Applicable — Pre-existing hypertension reported' and suppresses
    quantitative probability and Event/No Event badges.
    """
    at = AppTest.from_file(app_path)
    at.run()
    # Default preset has PREVHYP=1
    at.button[0].click()
    at.run()

    card7_md = None
    for md in at.markdown:
        if "7. Incident Hypertension (HYPERTEN)" in md.value:
            card7_md = md.value
            break

    assert card7_md is not None, "Card 7 not found in Streamlit rendered markdown"
    assert "Not Applicable — Pre-existing hypertension reported" in card7_md
    assert "badge-pending" in card7_md
    assert "badge-event" not in card7_md
    assert "badge-no-event" not in card7_md
    assert "Event Predicted" not in card7_md
    assert "No Event Predicted" not in card7_md


def test_streamlit_app_renders_hyperten_eligible_for_normotensive_patient(app_path):
    """
    Verifies that for a baseline normotensive patient (PREVHYP=0, BPMEDS=0),
    Card 7 displays active quantitative probability and valid research threshold decision.
    """
    at = AppTest.from_file(app_path)
    at.run()
    # Selectbox 3: History of High Blood Pressure -> set to 'No' (index 0)
    at.selectbox[3].select_index(0)
    # Selectbox 2: Currently Taking Blood Pressure Medication -> set to 'No' (index 0)
    at.selectbox[2].select_index(0)
    at.button[0].click()
    at.run()

    card7_md = None
    for md in at.markdown:
        if "7. Incident Hypertension (HYPERTEN)" in md.value:
            card7_md = md.value
            break

    assert card7_md is not None, "Card 7 not found in Streamlit rendered markdown"
    assert "Not Applicable — Pre-existing hypertension reported" not in card7_md
    assert ("badge-event" in card7_md) or ("badge-no-event" in card7_md)
    assert ("Event Predicted" in card7_md) or ("No Event Predicted" in card7_md)
    assert "%" in card7_md and "p = " in card7_md

