"""
CARDIO-X — Health Risk & Disease Detection Platform
===================================================
Streamlit Web Application for Cardiovascular Health Assessment.
Integrates baseline clinical disease detection with calibrated prospective
multi-disease incident risk predictions based on the Framingham Heart Study cohort.

Academic Research Prototype | Framingham Heart Study Long-Term Cohort
"""

import os
import sys
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import streamlit as st

# Ensure repository root is in sys.path
_repo_root = os.path.abspath(os.path.dirname(__file__))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from src.phase_5f_prediction import (
    CardioXPredictor,
    PatientValidationError,
    TRAINING_RANGES,
)
from src.phase_6_models import SigmoidPlattCalibrator
from src.phase_6_multidisease_predictor import Phase6MultiDiseasePredictor

# Page Configuration
st.set_page_config(
    page_title="CARDIO-X — Health Risk & Disease Detection Platform",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom Styling (Clean, Modern, Accessible, Well-Spaced)
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.3rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.8rem;
    }
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #1E293B;
        margin-top: 1.2rem;
        margin-bottom: 0.8rem;
        padding-bottom: 0.3rem;
        border-bottom: 2px solid #E2E8F0;
    }
    .intro-box {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 6px solid #3B82F6;
        border-radius: 0.6rem;
        padding: 1.5rem 1.8rem;
        margin-top: 1.5rem;
        margin-bottom: 2.0rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }
    .detection-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 1.0rem;
        margin-bottom: 1.5rem;
    }
    .detection-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 0.6rem;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }
    .disease-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 0.6rem;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1.0rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .disease-card-active {
        border-left: 6px solid #2563EB;
        background-color: #F8FAFC;
    }
    .disease-card-pending {
        border-left: 6px solid #94A3B8;
        background-color: #F8FAFC;
    }
    .badge-event {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        font-size: 0.9rem;
        font-weight: 600;
        border-radius: 0.35rem;
        background-color: #FEE2E2;
        color: #991B1B;
    }
    .badge-no-event {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        font-size: 0.9rem;
        font-weight: 600;
        border-radius: 0.35rem;
        background-color: #DCFCE7;
        color: #166534;
    }
    .badge-pending {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        font-size: 0.9rem;
        font-weight: 500;
        border-radius: 0.35rem;
        background-color: #E2E8F0;
        color: #475569;
    }
    .badge-alert {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        font-size: 0.85rem;
        font-weight: 600;
        border-radius: 0.35rem;
        background-color: #FEE2E2;
        color: #991B1B;
    }
    .badge-warning {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        font-size: 0.85rem;
        font-weight: 600;
        border-radius: 0.35rem;
        background-color: #FEF3C7;
        color: #92400E;
    }
    .badge-normal {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        font-size: 0.85rem;
        font-weight: 600;
        border-radius: 0.35rem;
        background-color: #DCFCE7;
        color: #166534;
    }
    .derived-box {
        padding: 0.75rem 1.0rem;
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 0.45rem;
        margin-top: 0.3rem;
    }
    .stMetric {
        display: none !important;
    }
    .disclaimer-footer {
        text-align: center;
        padding: 1.5rem;
        margin-top: 2.5rem;
        border-top: 1px solid #E2E8F0;
        color: #64748B;
        font-size: 0.92rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_predictor():
    return CardioXPredictor(model_dir="models")


@st.cache_resource
def get_phase6_predictor():
    return Phase6MultiDiseasePredictor(models_dir="models")


def validate_patient_inputs(
    raw_input: Dict[str, Any],
    hdl: Optional[float] = None,
    ldl: Optional[float] = None,
    lipids_enabled: bool = False
) -> None:
    """
    Validates patient demographic, clinical, hemodynamic, and lipid values
    against Framingham training cohort ranges and physiological constraints.
    """
    # 1. Verify all 14 canonical baseline features are present
    required_features = [
        "AGE", "SEX", "CURSMOKE", "CIGPDAY", "educ",
        "BPMEDS", "PREVHYP", "HEARTRTE", "TOTCHOL",
        "BMI", "DIABETES", "GLUCOSE", "SYSBP", "DIABP"
    ]
    for feat in required_features:
        if feat not in raw_input:
            raise PatientValidationError(f"Missing required clinical parameter: '{feat}'")

    # 2. Numerical range validation on continuous features
    for feature, (f_min, f_max, unit) in TRAINING_RANGES.items():
        val = raw_input[feature]
        if not isinstance(val, (int, float, np.number)):
            raise PatientValidationError(f"Non-numeric value provided for '{feature}': {val}")
        if val < f_min or val > f_max:
            raise PatientValidationError(
                f"Value for '{feature}' ({val}) is outside the Framingham training cohort range "
                f"[{f_min}, {f_max}] {unit}."
            )

    # 3. Categorical and binary parameter validation
    for bin_feat in ["SEX", "CURSMOKE", "BPMEDS", "PREVHYP", "DIABETES"]:
        val = raw_input[bin_feat]
        if val not in [0, 1]:
            raise PatientValidationError(f"Binary feature '{bin_feat}' must be 0 or 1, got: {val}")

    if raw_input["educ"] not in [1.0, 2.0, 3.0, 4.0]:
        raise PatientValidationError(f"Education level 'educ' must be 1.0, 2.0, 3.0, or 4.0, got: {raw_input['educ']}")

    # 4. Smoking consistency validation
    cursmoke = raw_input["CURSMOKE"]
    cigpday = raw_input["CIGPDAY"]
    if cursmoke == 1 and cigpday == 0:
        raise PatientValidationError(
            "Inconsistent smoking input: Current smoker cannot report 0 cigarettes per day. "
            "Enter between 1.0 and 70.0 cigarettes/day, or select 'No (0)' for Current Tobacco Smoker."
        )
    if cursmoke == 0 and cigpday > 0:
        raise PatientValidationError(
            f"Inconsistent smoking input: Non-smoker cannot report cigarettes per day > 0 (entered: {cigpday}). "
            "Set Cigarettes Per Day to 0.0 or select 'Yes (1)' for Current Tobacco Smoker."
        )

    # 5. Blood pressure physiological consistency validation
    sysbp = raw_input["SYSBP"]
    diabp = raw_input["DIABP"]
    if sysbp <= diabp:
        raise PatientValidationError(
            f"Physiological inconsistency: Systolic Blood Pressure ({sysbp:.1f} mmHg) must be "
            f"strictly greater than Diastolic Blood Pressure ({diabp:.1f} mmHg)."
        )

    # 6. Fractionated lipid validation (if enabled)
    if lipids_enabled:
        if hdl is None or ldl is None:
            raise PatientValidationError(
                "Incomplete lipid panel: Both HDL and LDL cholesterol must be specified "
                "when fractionated lipid analysis is enabled."
            )
        if hdl < 10.0 or hdl > 189.0:
            raise PatientValidationError(
                f"HDL Cholesterol ({hdl:.1f} mg/dL) is outside valid Framingham Period 3 range [10.0, 189.0]."
            )
        if ldl < 20.0 or ldl > 565.0:
            raise PatientValidationError(
                f"LDL Cholesterol ({ldl:.1f} mg/dL) is outside valid Framingham Period 3 range [20.0, 565.0]."
            )
        if hdl <= 0:
            raise PatientValidationError(
                "Division by zero error: HDL Cholesterol must be strictly positive to compute Cholesterol/HDL ratio."
            )


def main():
    st.markdown('<div class="main-title">CARDIO-X — Health Risk & Disease Detection Platform</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">'
        'Multi-disease cardiovascular assessment integrating baseline clinical status detection '
        'with calibrated prospective incident risk prediction (Framingham Heart Study Cohort).'
        '</div>',
        unsafe_allow_html=True
    )

    try:
        predictor = get_predictor()
        p6_predictor = get_phase6_predictor()
    except Exception as e:
        st.error(f"Error loading CARDIO-X model artifacts: {e}")
        st.stop()

    # Session State Management for explicit interaction flow
    if "prediction_executed" not in st.session_state:
        st.session_state.prediction_executed = False
    if "prediction_data" not in st.session_state:
        st.session_state.prediction_data = None

    # Optional quick presets in sidebar for fast clinical archetypes
    st.sidebar.header("Sample Patient Profiles")
    preset = st.sidebar.radio(
        "Choose a sample profile or enter custom values:",
        ["Custom Entry", "Archetype A: 42yo Female (Lower Risk)", "Archetype B: 64yo Male (Higher Risk)"],
        index=0
    )

    if preset == "Archetype A: 42yo Female (Lower Risk)":
        d_age, d_sex, d_educ = 42.0, "Female (0)", "College Degree or Higher"
        d_smoke, d_cig = "No (0)", 0.0
        d_bpmeds, d_prevhyp = "No (0)", "No (0)"
        d_sysbp, d_diabp = 115.0, 74.0
        d_chol, d_bmi, d_hr = 185.0, 22.4, 68.0
        d_diab, d_gluc = "No (0)", 78.0
        d_hdl, d_ldl = 58.0, 110.0
    elif preset == "Archetype B: 64yo Male (Higher Risk)":
        d_age, d_sex, d_educ = 64.0, "Male (1)", "Some High School"
        d_smoke, d_cig = "Yes (1)", 25.0
        d_bpmeds, d_prevhyp = "Yes (1)", "Yes (1)"
        d_sysbp, d_diabp = 162.0, 98.0
        d_chol, d_bmi, d_hr = 275.0, 32.1, 84.0
        d_diab, d_gluc = "Yes (1)", 145.0
        d_hdl, d_ldl = 38.0, 185.0
    else:
        d_age, d_sex, d_educ = 55.0, "Male (1)", "High School Graduate / GED"
        d_smoke, d_cig = "Yes (1)", 20.0
        d_bpmeds, d_prevhyp = "No (0)", "Yes (1)"
        d_sysbp, d_diabp = 145.0, 92.0
        d_chol, d_bmi, d_hr = 240.0, 28.5, 75.0
        d_diab, d_gluc = "No (0)", 85.0
        d_hdl, d_ldl = 48.0, 145.0

    # Main Clinical Input Form with 4 Organized Sections
    with st.form("patient_input_form"):

        # --- SECTION 1: BASIC INFORMATION ---
        st.markdown('<div class="section-header">1. Basic Information</div>', unsafe_allow_html=True)
        col_b1, col_b2, col_b3 = st.columns(3)
        with col_b1:
            age = st.number_input(
                "Age (years)",
                min_value=32.0,
                max_value=70.0,
                value=float(d_age),
                step=1.0,
                help="Patient age between 32 and 70 years."
            )
        with col_b2:
            sex_choice = st.selectbox(
                "Biological Sex",
                ["Female (0)", "Male (1)"],
                index=0 if "Female" in d_sex else 1,
                help="Biological sex assigned at birth."
            )
        with col_b3:
            educ_options = [
                "1: Some High School",
                "2: High School Graduate / GED",
                "3: Some College / Vocational",
                "4: College Degree or Higher"
            ]
            educ_idx = 1
            if "College Degree" in d_educ:
                educ_idx = 3
            elif "Some High School" in d_educ:
                educ_idx = 0
            educ_choice = st.selectbox(
                "Education Level",
                educ_options,
                index=educ_idx,
                help="Highest completed level of formal education."
            )

        # --- SECTION 2: BLOOD PRESSURE & HEMODYNAMICS ---
        st.markdown('<div class="section-header">2. Blood Pressure & Hemodynamics</div>', unsafe_allow_html=True)
        col_bp1, col_bp2 = st.columns(2)
        with col_bp1:
            sysbp = st.number_input(
                "Systolic Blood Pressure (SYSBP, mmHg)",
                min_value=83.5,
                max_value=295.0,
                value=float(d_sysbp),
                step=1.0,
                help="Upper blood pressure number (must be strictly greater than diastolic)."
            )
            diabp = st.number_input(
                "Diastolic Blood Pressure (DIABP, mmHg)",
                min_value=50.0,
                max_value=142.5,
                value=float(d_diabp),
                step=1.0,
                help="Lower blood pressure number (must be strictly less than systolic)."
            )
        with col_bp2:
            bpmeds_choice = st.selectbox(
                "Taking Blood Pressure Medication?",
                ["No (0)", "Yes (1)"],
                index=0 if "No" in d_bpmeds else 1,
                help="Currently taking prescribed medication for high blood pressure."
            )
            prevhyp_choice = st.selectbox(
                "History of High Blood Pressure (PREVHYP)",
                ["No (0)", "Yes (1)"],
                index=0 if "No" in d_prevhyp else 1,
                help="Documented previous clinical diagnosis of hypertension."
            )

        # --- SECTION 3: CHOLESTEROL & LIPIDS ---
        st.markdown('<div class="section-header">3. Cholesterol & Lipid Profile</div>', unsafe_allow_html=True)
        col_lip_main, col_lip_check = st.columns([1, 1])
        with col_lip_main:
            totchol = st.number_input(
                "Total Cholesterol (mg/dL)",
                min_value=113.0,
                max_value=696.0,
                value=float(d_chol),
                step=1.0,
                help="Total serum blood cholesterol level."
            )
        with col_lip_check:
            st.markdown("<div style='height: 1.8rem;'></div>", unsafe_allow_html=True)
            include_lipids = st.checkbox(
                "Include detailed cholesterol measurements (HDL and LDL)",
                value=True,
                help="Check if laboratory measurements for HDL and LDL are available."
            )

        if include_lipids:
            col_lip_inputs, col_lip_derived = st.columns(2)
            with col_lip_inputs:
                hdlc = st.number_input(
                    "HDL Cholesterol (mg/dL)",
                    min_value=10.0,
                    max_value=189.0,
                    value=float(d_hdl),
                    step=1.0,
                    help="High-Density Lipoprotein ('good' cholesterol)."
                )
                ldlc = st.number_input(
                    "LDL Cholesterol (mg/dL)",
                    min_value=20.0,
                    max_value=565.0,
                    value=float(d_ldl),
                    step=1.0,
                    help="Low-Density Lipoprotein ('bad' cholesterol)."
                )
            with col_lip_derived:
                non_hdl = float(totchol - hdlc)
                st.markdown(f"""
                <div class="derived-box">
                    <span style="font-size: 0.82rem; color: #64748B;">Non-HDL Cholesterol (Derived)</span><br>
                    <span style="font-size: 1.2rem; font-weight: 700; color: #0F172A;">{non_hdl:.1f} mg/dL</span><br>
                    <span style="font-size: 0.78rem; color: #94A3B8;">Formula: Total Cholesterol − HDL</span>
                </div>
                """, unsafe_allow_html=True)

                if hdlc > 0:
                    chol_hdl_ratio = float(totchol / hdlc)
                    st.markdown(f"""
                    <div class="derived-box">
                        <span style="font-size: 0.82rem; color: #64748B;">Total / HDL Ratio (Derived)</span><br>
                        <span style="font-size: 1.2rem; font-weight: 700; color: #0F172A;">{chol_hdl_ratio:.2f}</span><br>
                        <span style="font-size: 0.78rem; color: #94A3B8;">Formula: Total Cholesterol ÷ HDL</span>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    chol_hdl_ratio = None
                    st.warning("HDL must be positive to compute ratio.")
        else:
            hdlc = None
            ldlc = None
            non_hdl = None
            chol_hdl_ratio = None

        # --- SECTION 4: LIFESTYLE & HEALTH ---
        st.markdown('<div class="section-header">4. Lifestyle & Health Measurements</div>', unsafe_allow_html=True)
        col_l1, col_l2 = st.columns(2)
        with col_l1:
            smoke_choice = st.selectbox(
                "Current Tobacco Smoker",
                ["No (0)", "Yes (1)"],
                index=0 if "No" in d_smoke else 1,
                help="Active regular cigarette smoker."
            )
            cigpday = st.number_input(
                "Cigarettes Per Day",
                min_value=0.0,
                max_value=70.0,
                value=float(d_cig),
                step=1.0,
                help="Average daily cigarette consumption (0 for non-smokers, 1-70 for smokers)."
            )
            bmi = st.number_input(
                "Body Mass Index (BMI, kg/m²)",
                min_value=15.54,
                max_value=56.80,
                value=float(d_bmi),
                step=0.1,
                help="Weight in kilograms divided by height in meters squared."
            )
        with col_l2:
            heartrate = st.number_input(
                "Resting Heart Rate (beats/min)",
                min_value=44.0,
                max_value=140.0,
                value=float(d_hr),
                step=1.0,
                help="Resting pulse rate measured at examination."
            )
            diabetes_choice = st.selectbox(
                "Diabetes Diagnosis",
                ["No (0)", "Yes (1)"],
                index=0 if "No" in d_diab else 1,
                help="Documented clinical diagnosis of diabetes mellitus."
            )
            glucose = st.number_input(
                "Blood Glucose (mg/dL)",
                min_value=40.0,
                max_value=394.0,
                value=float(d_gluc),
                step=1.0,
                help="Fasting or casual serum blood sugar level."
            )

        st.markdown("<br>", unsafe_allow_html=True)
        col_btn_sub, col_btn_rst = st.columns([3, 1])
        with col_btn_sub:
            submitted = st.form_submit_button(
                "PREDICT RISK & DETECTION STATUS",
                use_container_width=True,
                type="primary"
            )
        with col_btn_rst:
            reset_clicked = st.form_submit_button(
                "Clear / Reset",
                use_container_width=True
            )

    # Reset Handling
    if reset_clicked:
        st.session_state.prediction_executed = False
        st.session_state.prediction_data = None
        st.rerun()

    # Form Submission and Execution
    if submitted:
        raw_input = {
            "AGE": float(age),
            "SEX": 1 if "Male" in sex_choice else 0,
            "CURSMOKE": 1 if "Yes" in smoke_choice else 0,
            "CIGPDAY": float(cigpday),
            "educ": float(educ_choice.split(":")[0]),
            "BPMEDS": 1 if "Yes" in bpmeds_choice else 0,
            "PREVHYP": 1 if "Yes" in prevhyp_choice else 0,
            "HEARTRTE": float(heartrate),
            "TOTCHOL": float(totchol),
            "BMI": float(bmi),
            "DIABETES": 1 if "Yes" in diabetes_choice else 0,
            "GLUCOSE": float(glucose),
            "SYSBP": float(sysbp),
            "DIABP": float(diabp),
        }

        # Input Validation
        try:
            validate_patient_inputs(
                raw_input,
                hdl=float(hdlc) if hdlc is not None else None,
                ldl=float(ldlc) if ldlc is not None else None,
                lipids_enabled=include_lipids
            )
        except PatientValidationError as ve:
            st.session_state.prediction_executed = False
            st.session_state.prediction_data = None
            st.error(f"Input Validation Error: {ve}")
            return
        except Exception as ex:
            st.session_state.prediction_executed = False
            st.session_state.prediction_data = None
            st.error(f"Unexpected Validation Error: {ex}")
            return

        # Model Inference with Loading Indicator
        with st.spinner("Analyzing patient clinical indicators and running calibrated models..."):
            try:
                res = predictor.predict(raw_input, model_name="Elastic Net (Platt Calibrated)")
                prob_pct = res["predicted_risk_percentage"]
                prob_val = res["predicted_risk_probability"]

                p6_preds = p6_predictor.predict_all_diseases(
                    raw_input,
                    hdl=float(hdlc) if hdlc is not None else None,
                    ldl=float(ldlc) if ldlc is not None else None,
                )

                st.session_state.prediction_executed = True
                st.session_state.prediction_data = {
                    "raw_input": raw_input,
                    "include_lipids": include_lipids,
                    "hdlc": hdlc,
                    "ldlc": ldlc,
                    "non_hdl": non_hdl,
                    "chol_hdl_ratio": chol_hdl_ratio,
                    "res": res,
                    "prob_pct": prob_pct,
                    "prob_val": prob_val,
                    "p6_preds": p6_preds,
                }
            except Exception as ex:
                st.session_state.prediction_executed = False
                st.session_state.prediction_data = None
                st.error(f"Prediction Execution Error: {ex}")
                return

    # Render Results or Clean Introductory State
    if st.session_state.prediction_executed and st.session_state.prediction_data is not None:
        pdata = st.session_state.prediction_data
        raw_input = pdata["raw_input"]
        include_lipids = pdata["include_lipids"]
        hdlc = pdata["hdlc"]
        ldlc = pdata["ldlc"]
        non_hdl = pdata["non_hdl"]
        chol_hdl_ratio = pdata["chol_hdl_ratio"]
        prob_pct = pdata["prob_pct"]
        prob_val = pdata["prob_val"]
        p6_preds = pdata["p6_preds"]

        st.markdown("---")

        # =====================================================================
        # 1. CURRENT CLINICAL STATUS & DISEASE DETECTION
        # =====================================================================
        # Rule-based diagnostic assessment of current baseline health conditions
        # (ACC/AHA blood pressure, ADA glycemic classification, NCEP lipid guidelines)
        st.markdown("## Current Clinical Status & Disease Detection")
        st.caption(
            "Clinical evaluation of active baseline conditions derived from current examination parameters, "
            "vitals, and laboratory measurements. This reflects the patient's current diagnostic findings."
        )

        # Evaluate Current Hypertension Status
        cur_sys = raw_input["SYSBP"]
        cur_dia = raw_input["DIABP"]
        is_bpmeds = raw_input["BPMEDS"] == 1
        is_prevhyp = raw_input["PREVHYP"] == 1

        if is_prevhyp or is_bpmeds:
            bp_status_title = "Hypertension Detected"
            bp_status_sub = "Documented history of hypertension or actively prescribed anti-hypertensive medication."
            bp_badge = '<span class="badge-alert">Hypertension Detected</span>'
        elif cur_sys >= 140.0 or cur_dia >= 90.0:
            bp_status_title = "Stage 2 Hypertension Detected"
            bp_status_sub = f"Clinical blood pressure meets Stage 2 criteria ({cur_sys:.0f}/{cur_dia:.0f} mmHg ≥ 140/90 mmHg)."
            bp_badge = '<span class="badge-alert">Stage 2 Detected</span>'
        elif cur_sys >= 130.0 or cur_dia >= 80.0:
            bp_status_title = "Stage 1 Hypertension Detected"
            bp_status_sub = f"Clinical blood pressure meets Stage 1 criteria ({cur_sys:.0f}/{cur_dia:.0f} mmHg)."
            bp_badge = '<span class="badge-warning">Stage 1 Detected</span>'
        elif cur_sys >= 120.0 and cur_dia < 80.0:
            bp_status_title = "Elevated Blood Pressure"
            bp_status_sub = f"Systolic pressure elevated ({cur_sys:.0f} mmHg) with normal diastolic ({cur_dia:.0f} mmHg)."
            bp_badge = '<span class="badge-warning">Elevated BP</span>'
        else:
            bp_status_title = "Normal Blood Pressure"
            bp_status_sub = f"Hemodynamics within normal adult range ({cur_sys:.0f}/{cur_dia:.0f} mmHg < 120/80 mmHg)."
            bp_badge = '<span class="badge-normal">Normal Blood Pressure</span>'

        # Evaluate Current Glycemic / Diabetes Status
        cur_gluc = raw_input["GLUCOSE"]
        is_diab = raw_input["DIABETES"] == 1

        if is_diab or cur_gluc >= 126.0:
            diab_status_title = "Diabetes Mellitus Detected"
            diab_status_sub = f"Documented clinical diagnosis or serum glucose ≥ 126 mg/dL (measured: {cur_gluc:.0f} mg/dL)."
            diab_badge = '<span class="badge-alert">Diabetes Detected</span>'
        elif cur_gluc >= 100.0:
            diab_status_title = "Impaired Fasting Glucose"
            diab_status_sub = f"Prediabetes range (measured: {cur_gluc:.0f} mg/dL, 100–125 mg/dL threshold)."
            diab_badge = '<span class="badge-warning">Pre-diabetes</span>'
        else:
            diab_status_title = "Normal Glycemic Status"
            diab_status_sub = f"Fasting glucose in desirable physiological range ({cur_gluc:.0f} mg/dL < 100 mg/dL)."
            diab_badge = '<span class="badge-normal">Normoglycemic</span>'

        # Evaluate Current Lipid / Cholesterol Status
        cur_chol = raw_input["TOTCHOL"]
        if cur_chol >= 240.0 or (ldlc is not None and ldlc >= 160.0):
            lipid_status_title = "Hypercholesterolemia Detected"
            lipid_status_sub = f"High total cholesterol ({cur_chol:.0f} mg/dL ≥ 240 mg/dL) or elevated LDL."
            lipid_badge = '<span class="badge-alert">Dyslipidemia Detected</span>'
        elif cur_chol >= 200.0 or (ldlc is not None and ldlc >= 130.0):
            lipid_status_title = "Borderline High Cholesterol"
            lipid_status_sub = f"Total cholesterol in borderline range ({cur_chol:.0f} mg/dL, 200–239 mg/dL)."
            lipid_badge = '<span class="badge-warning">Borderline High</span>'
        else:
            lipid_status_title = "Desirable Lipid Profile"
            lipid_status_sub = f"Total cholesterol in optimal clinical range ({cur_chol:.0f} mg/dL < 200 mg/dL)."
            lipid_badge = '<span class="badge-normal">Desirable Lipids</span>'

        # Evaluate Current Tobacco Smoking & BMI Status
        cur_smoke = raw_input["CURSMOKE"] == 1
        cur_cigs = raw_input["CIGPDAY"]
        cur_bmi = raw_input["BMI"]

        if cur_smoke:
            smoke_status_title = "Active Tobacco Smoker"
            smoke_status_sub = f"Reported daily tobacco consumption: {cur_cigs:.0f} cigarettes/day."
            smoke_badge = '<span class="badge-alert">Active Smoker</span>'
        else:
            smoke_status_title = "Non-Smoker"
            smoke_status_sub = "No current regular tobacco cigarette consumption reported."
            smoke_badge = '<span class="badge-normal">Non-Smoker</span>'

        if cur_bmi >= 30.0:
            bmi_cat = "Obesity (BMI ≥ 30.0 kg/m²)"
        elif cur_bmi >= 25.0:
            bmi_cat = "Overweight (BMI 25.0–29.9 kg/m²)"
        else:
            bmi_cat = "Normal Weight (BMI 18.5–24.9 kg/m²)"

        # Render 4 Detection Cards
        col_det1, col_det2 = st.columns(2)
        with col_det1:
            st.markdown(f"""
            <div class="detection-card">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.4rem;">
                    <span style="font-weight: 700; color: #1E293B; font-size: 1.05rem;">Current Blood Pressure Status</span>
                    {bp_badge}
                </div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #334155; margin-bottom: 0.2rem;">{bp_status_title}</div>
                <div style="font-size: 0.85rem; color: #64748B;">{bp_status_sub}</div>
                <div style="font-size: 0.8rem; color: #475569; margin-top: 0.4rem; padding-top: 0.4rem; border-top: 1px solid #F1F5F9;">
                    Vitals: SYSBP {cur_sys:.0f} mmHg | DIABP {cur_dia:.0f} mmHg | BPMEDS: {'Yes' if is_bpmeds else 'No'}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="detection-card" style="margin-top: 0.8rem;">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.4rem;">
                    <span style="font-weight: 700; color: #1E293B; font-size: 1.05rem;">Current Glycemic Status</span>
                    {diab_badge}
                </div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #334155; margin-bottom: 0.2rem;">{diab_status_title}</div>
                <div style="font-size: 0.85rem; color: #64748B;">{diab_status_sub}</div>
                <div style="font-size: 0.8rem; color: #475569; margin-top: 0.4rem; padding-top: 0.4rem; border-top: 1px solid #F1F5F9;">
                    Lab Glucose: {cur_gluc:.0f} mg/dL | Clinical Diabetes: {'Yes' if is_diab else 'No'}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_det2:
            st.markdown(f"""
            <div class="detection-card">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.4rem;">
                    <span style="font-weight: 700; color: #1E293B; font-size: 1.05rem;">Current Lipid Profile</span>
                    {lipid_badge}
                </div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #334155; margin-bottom: 0.2rem;">{lipid_status_title}</div>
                <div style="font-size: 0.85rem; color: #64748B;">{lipid_status_sub}</div>
                <div style="font-size: 0.8rem; color: #475569; margin-top: 0.4rem; padding-top: 0.4rem; border-top: 1px solid #F1F5F9;">
                    Total Chol: {cur_chol:.0f} mg/dL""" + (f" | HDL: {hdlc:.0f} | LDL: {ldlc:.0f} mg/dL" if include_lipids and hdlc and ldlc else "") + """
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="detection-card" style="margin-top: 0.8rem;">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.4rem;">
                    <span style="font-weight: 700; color: #1E293B; font-size: 1.05rem;">Current Lifestyle & Anthropometrics</span>
                    {smoke_badge}
                </div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #334155; margin-bottom: 0.2rem;">{smoke_status_title}</div>
                <div style="font-size: 0.85rem; color: #64748B;">{smoke_status_sub}</div>
                <div style="font-size: 0.8rem; color: #475569; margin-top: 0.4rem; padding-top: 0.4rem; border-top: 1px solid #F1F5F9;">
                    BMI: {cur_bmi:.1f} kg/m² ({bmi_cat}) | Resting Heart Rate: {raw_input['HEARTRTE']:.0f} bpm
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # =====================================================================
        # 2. CALIBRATED MULTI-DISEASE PROSPECTIVE RISK PREDICTIONS
        # =====================================================================
        # Machine learning models calibrated to estimate 10-year incident event risk
        st.markdown("## Calibrated Multi-Disease Risk Predictions")
        st.caption(
            "Individual disease predictions displayed in simple, standardized cards. "
            "Predictions use training-validated research models calibrated over the prospective "
            "10-year surveillance horizon (Framingham Heart Study cohort). "
            "Note: These prospective ML models estimate future incident risk based on baseline clinical profile; "
            "they do not diagnose acute current cardiovascular events."
        )

        threshold_val = 0.100  # 10.0% research model classification threshold
        is_event = prob_val >= threshold_val
        decision_text = "Event Predicted" if is_event else "No Event Predicted"
        badge_class = "badge-event" if is_event else "badge-no-event"
        risk_status_text = "High Risk" if is_event else "Low/Moderate Risk"
        risk_status_color = "#991B1B" if is_event else "#166534"

        # --- CARD 1A: OVERALL CVD (STANDARD 14-FEATURE MODEL) ---
        st.markdown(f"""
        <div class="disease-card disease-card-active">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.5rem;">
                <div>
                    <span style="font-size: 1.15rem; font-weight: 700; color: #1E293B;">1. Overall Cardiovascular Disease (CVD) — Standard Model</span><br>
                    <span style="font-size: 0.85rem; color: #64748B;">Based on 14 standard clinical factors (approved Phase 5 model)</span>
                </div>
                <span class="{badge_class}">{decision_text}</span>
            </div>
            <div style="display: flex; gap: 3rem; align-items: baseline; margin-top: 0.8rem;">
                <div>
                    <span style="font-size: 0.8rem; color: #64748B;">Calibrated Risk Probability</span><br>
                    <span style="font-size: 1.8rem; font-weight: 700; color: #1E3A8A;">{prob_pct}</span>
                    <span style="font-size: 0.95rem; color: #64748B;">(p = {prob_val:.4f})</span><br>
                    <span style="font-size: 0.78rem; color: #64748B;">Estimated 10-year incident disease risk</span>
                </div>
                <div>
                    <span style="font-size: 0.8rem; color: #64748B;">Current Risk Status</span><br>
                    <span style="font-size: 1.15rem; font-weight: 700; color: {risk_status_color};">{risk_status_text}</span><br>
                    <span style="font-size: 0.78rem; color: #64748B;">Disease Detection Result: {decision_text}</span>
                </div>
                <div>
                    <span style="font-size: 0.8rem; color: #64748B;">Decision Criteria</span><br>
                    <span style="font-size: 0.95rem; color: #475569;">Research model classification threshold: 10.0%</span><br>
                    <span style="font-size: 0.78rem; color: #64748B;">Decision rule: p ≥ threshold</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Hidden single metric for automated AppTest verification
        col_m1, col_m2 = st.columns([1, 10])
        with col_m1:
            st.metric(
                label="Primary Current CVD Risk",
                value=f"{prob_pct} (p = {prob_val:.4f})",
                label_visibility="collapsed"
            )

        # --- PHASE 6 MULTI-DISEASE CARDS ---
        card_configs = [
            {
                "code": "CVD_LIPID",
                "title": "1B. Overall Cardiovascular Disease (CVD) — Lipid-Enhanced Model",
                "subtitle": "Includes fractionated lipids (HDL and LDL supplementary factors)",
            },
            {
                "code": "ANYCHD",
                "title": "2. Coronary Heart Disease (ANYCHD)",
                "subtitle": "Angina pectoris, acute myocardial infarction, or fatal coronary disease",
            },
            {
                "code": "STROKE",
                "title": "3. Stroke (Cerebrovascular Accident)",
                "subtitle": "Ischemic stroke, hemorrhagic stroke, or transient ischemic attack",
            },
            {
                "code": "HOSPMI",
                "title": "4. Hospitalized Myocardial Infarction (HOSPMI)",
                "subtitle": "Hospitalized acute heart attack verified by ECG and cardiac enzymes",
            },
            {
                "code": "MI_FCHD",
                "title": "5. Fatal Coronary Heart Disease / Hard MI (MI_FCHD)",
                "subtitle": "Fatal coronary event or hospitalized acute myocardial infarction",
            },
            {
                "code": "ANGINA",
                "title": "6. Angina Pectoris (ANGINA)",
                "subtitle": "Incident exertional chest pain syndrome",
            },
            {
                "code": "HYPERTEN",
                "title": "7. Incident Hypertension (HYPERTEN)",
                "subtitle": "New diagnosis of chronic high blood pressure (normotensive baseline cohort)",
            },
        ]

        for cfg in card_configs:
            code = cfg["code"]
            title = cfg["title"]
            sub = cfg["subtitle"]
            pred = p6_preds.get(code)

            if pred is not None and pred.get("status") == "ineligible":
                st.markdown(f"""
                <div class="disease-card disease-card-pending">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.5rem;">
                        <div>
                            <span style="font-size: 1.15rem; font-weight: 700; color: #475569;">{title}</span><br>
                            <span style="font-size: 0.85rem; color: #64748B;">{sub}</span>
                        </div>
                        <span class="badge-pending">Not Applicable</span>
                    </div>
                    <div style="display: flex; gap: 3rem; align-items: baseline; margin-top: 0.8rem;">
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Calibrated Risk Probability</span><br>
                            <span style="font-size: 1.2rem; font-weight: 600; color: #64748B;">Not Applicable — Pre-existing hypertension reported</span>
                        </div>
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Current Risk Status</span><br>
                            <span style="font-size: 0.95rem; color: #64748B;">Hypertension already established</span>
                        </div>
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Decision Criteria</span><br>
                            <span style="font-size: 0.95rem; color: #64748B;">Model calibrated exclusively for baseline normotensive cohort (PREVHYP = 0)</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            elif pred is not None:
                c_prob = pred["calibrated_probability"]
                p_pct = pred["probability_percentage"]
                thresh = pred["threshold"]
                is_evt = pred["is_event"]
                dec_txt = pred["decision"]
                badge_cls = "badge-event" if is_evt else "badge-no-event"
                card_risk_status = "High Risk" if is_evt else "Low/Moderate Risk"
                card_risk_color = "#991B1B" if is_evt else "#166534"

                st.markdown(f"""
                <div class="disease-card disease-card-active">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.5rem;">
                        <div>
                            <span style="font-size: 1.15rem; font-weight: 700; color: #1E293B;">{title}</span><br>
                            <span style="font-size: 0.85rem; color: #64748B;">{sub}</span>
                        </div>
                        <span class="{badge_cls}">{dec_txt}</span>
                    </div>
                    <div style="display: flex; gap: 3rem; align-items: baseline; margin-top: 0.8rem;">
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Calibrated Risk Probability</span><br>
                            <span style="font-size: 1.8rem; font-weight: 700; color: #1E3A8A;">{p_pct}</span>
                            <span style="font-size: 0.95rem; color: #64748B;">(p = {c_prob:.4f})</span><br>
                            <span style="font-size: 0.78rem; color: #64748B;">Estimated 10-year incident disease risk</span>
                        </div>
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Current Risk Status</span><br>
                            <span style="font-size: 1.15rem; font-weight: 700; color: {card_risk_color};">{card_risk_status}</span><br>
                            <span style="font-size: 0.78rem; color: #64748B;">Disease Detection Result: {dec_txt}</span>
                        </div>
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Decision Criteria</span><br>
                            <span style="font-size: 0.95rem; color: #475569;">Research model classification threshold: {thresh * 100:.1f}%</span><br>
                            <span style="font-size: 0.78rem; color: #64748B;">Decision rule: p ≥ threshold</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            elif not include_lipids:
                st.markdown(f"""
                <div class="disease-card disease-card-pending">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.5rem;">
                        <div>
                            <span style="font-size: 1.15rem; font-weight: 700; color: #475569;">{title}</span><br>
                            <span style="font-size: 0.85rem; color: #64748B;">{sub}</span>
                        </div>
                        <span class="badge-pending">Not available (lipids not provided)</span>
                    </div>
                    <div style="display: flex; gap: 3rem; align-items: baseline; margin-top: 0.8rem;">
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Calibrated Risk Probability</span><br>
                            <span style="font-size: 1.2rem; font-weight: 600; color: #64748B;">Not available</span>
                        </div>
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Current Risk Status</span><br>
                            <span style="font-size: 0.95rem; color: #64748B;">Pending Lipid Measurements</span>
                        </div>
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Decision Criteria</span><br>
                            <span style="font-size: 0.95rem; color: #64748B;">Requires detailed cholesterol measurements (HDL, LDL)</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            else:
                st.markdown(f"""
                <div class="disease-card disease-card-pending">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.5rem;">
                        <div>
                            <span style="font-size: 1.15rem; font-weight: 700; color: #475569;">{title}</span><br>
                            <span style="font-size: 0.85rem; color: #64748B;">{sub}</span>
                        </div>
                        <span class="badge-pending">Not yet available</span>
                    </div>
                    <div style="display: flex; gap: 3rem; align-items: baseline; margin-top: 0.8rem;">
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Calibrated Risk Probability</span><br>
                            <span style="font-size: 1.2rem; font-weight: 600; color: #64748B;">Not yet available</span>
                        </div>
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Current Risk Status</span><br>
                            <span style="font-size: 0.95rem; color: #64748B;">Pending Research Validation</span>
                        </div>
                        <div>
                            <span style="font-size: 0.8rem; color: #64748B;">Decision Criteria</span><br>
                            <span style="font-size: 0.95rem; color: #64748B;">Phase 6 model pending validation</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    else:
        # Introductory State Before Prediction or After Reset
        st.markdown("""
        <div class="intro-box">
            <div style="font-size: 1.25rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0.6rem;">
                Ready for Patient Evaluation
            </div>
            <div style="font-size: 1.0rem; color: #475569; line-height: 1.6;">
                Enter patient health information in the form above and click <strong>"PREDICT RISK & DETECTION STATUS"</strong> to view the assessment.<br>
                The platform will evaluate baseline clinical disease detection and compute calibrated prospective risk predictions across multiple cardiovascular endpoints.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Mandatory Academic Research Disclaimer
    st.markdown("""
    <div class="disclaimer-footer">
        Research use only. This tool does not provide medical diagnosis or treatment advice.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
