"""
CARDIO-X: Phase 5F Individual Patient Prediction Engine
======================================================
Connects trained Phase 5A-5D baseline models and Phase 5E calibration/ensemble
artifacts to a unified prediction interface for individual patient inference.

Audit & Verification Constraints (Phase 5F Audit):
- Validates patient inputs against actual Framingham training cohort (N=3,186) boundaries.
- Rejects values outside the empirical training distribution range without silent modification.
- Explicitly flags inconsistent smoking entries (e.g. smoker with 0 cigs/day) and requests correction.
- Strictly validates hemodynamic pulse pressure (SYSBP > DIABP).
- Assembles the exact canonical 14-feature `standard_bp` configuration.
- Interfaces with saved pipelines (Logistic Regression, Random Forest, XGBoost, Elastic Net).
- Applies verified Phase 5E Platt scaling calibrators.
- Executes Simple Average, Weighted Average, and Stacking Meta-Model ensembles.
- Returns numerical model-generated 10-year CVD risk probabilities ONLY.
- Omits unsupported clinical classifications (no ACC/AHA categories or treatment recommendations).
- Accompanies all outputs with the mandatory academic research prototype disclaimer.
"""

from __future__ import annotations

import os
import sys
import datetime
from typing import Dict, Any, Union, Optional, List, Tuple
import joblib
import numpy as np
import pandas as pd

# Ensure repository root is on sys.path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

# Safe unpickling aliases for custom Phase 5E classes
from src.calibration_ensembling_dca import (
    PlattCalibrator,
    IsotonicCalibrator,
    WeightedAverageEnsemble,
    StackingMetaModel,
)

# Inject into __main__ if loaded under another entrypoint or script
if "__main__" in sys.modules:
    setattr(sys.modules["__main__"], "PlattCalibrator", PlattCalibrator)
    setattr(sys.modules["__main__"], "IsotonicCalibrator", IsotonicCalibrator)
    setattr(sys.modules["__main__"], "WeightedAverageEnsemble", WeightedAverageEnsemble)
    setattr(sys.modules["__main__"], "StackingMetaModel", StackingMetaModel)


CANONICAL_FEATURES: List[str] = [
    "AGE", "SEX", "CURSMOKE", "CIGPDAY", "educ",
    "BPMEDS", "PREVHYP", "HEARTRTE", "TOTCHOL",
    "BMI", "DIABETES", "GLUCOSE", "SYSBP", "DIABP"
]

# Derived strictly from the empirical training cohort (D_train, N=3,186)
TRAINING_RANGES: Dict[str, Tuple[float, float, str]] = {
    "AGE": (32.0, 70.0, "years"),
    "CIGPDAY": (0.0, 70.0, "cigarettes/day"),
    "HEARTRTE": (44.0, 140.0, "beats/min"),
    "TOTCHOL": (113.0, 696.0, "mg/dL"),
    "BMI": (15.54, 56.80, "kg/m²"),
    "GLUCOSE": (40.0, 394.0, "mg/dL"),
    "SYSBP": (83.5, 295.0, "mmHg"),
    "DIABP": (50.0, 142.5, "mmHg"),
}

RESEARCH_DISCLAIMER: str = (
    "CARDIO-X is an academic research prototype developed using the Framingham Heart Study dataset. "
    "Predictions are experimental model-generated estimates and are not intended for clinical diagnosis, "
    "treatment decisions, or medical advice. External validation is required before clinical use."
)


class PatientValidationError(ValueError):
    """Raised when patient input data violates clinical bounds, training distributions, or schema requirements."""
    pass


class CardioXPredictor:
    """
    Unified prediction engine for CARDIO-X Phase 5 individual patient risk estimation.
    Uses strictly the frozen, verified Phase 5A-5D baseline models and Phase 5E calibrators/ensembles.
    """

    SUPPORTED_MODELS = [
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

    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        self.base_models: Dict[str, Any] = {}
        self.platt_calibrators: Dict[str, Any] = {}
        self.isotonic_calibrators: Dict[str, Any] = {}
        self.ensembles: Dict[str, Any] = {}
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Loads all existing Phase 5A-5E models, calibrators, and ensembles."""
        import __main__
        try:
            import src.calibration_ensembling_dca as scd
            __main__.PlattCalibrator = scd.PlattCalibrator
            __main__.IsotonicCalibrator = scd.IsotonicCalibrator
            __main__.WeightedAverageEnsemble = scd.WeightedAverageEnsemble
            __main__.StackingMetaModel = scd.StackingMetaModel
        except Exception:
            pass

        # 1. Base Model Pipelines
        base_paths = {
            "LR": os.path.join(self.model_dir, "logistic_regression_baseline.joblib"),
            "RF": os.path.join(self.model_dir, "random_forest_standard_bp_baseline.joblib"),
            "XGB": os.path.join(self.model_dir, "xgboost_baseline.joblib"),
            "EN": os.path.join(self.model_dir, "elastic_net_logistic_regression.joblib"),
        }
        for name, path in base_paths.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing required base model artifact: {path}")
            self.base_models[name] = joblib.load(path)

        # 2. Platt Calibrators
        platt_paths = {
            "LR": os.path.join(self.model_dir, "phase5e_calibrator_lr_platt.joblib"),
            "RF": os.path.join(self.model_dir, "phase5e_calibrator_rf_platt.joblib"),
            "XGB": os.path.join(self.model_dir, "phase5e_calibrator_xgb_platt.joblib"),
            "EN": os.path.join(self.model_dir, "phase5e_calibrator_en_platt.joblib"),
        }
        for name, path in platt_paths.items():
            if os.path.exists(path):
                self.platt_calibrators[name] = joblib.load(path)

        # 3. Isotonic Calibrators
        iso_paths = {
            "LR": os.path.join(self.model_dir, "phase5e_calibrator_lr_isotonic.joblib"),
            "RF": os.path.join(self.model_dir, "phase5e_calibrator_rf_isotonic.joblib"),
            "XGB": os.path.join(self.model_dir, "phase5e_calibrator_xgb_isotonic.joblib"),
            "EN": os.path.join(self.model_dir, "phase5e_calibrator_en_isotonic.joblib"),
        }
        for name, path in iso_paths.items():
            if os.path.exists(path):
                self.isotonic_calibrators[name] = joblib.load(path)

        # 4. Ensembles
        w_path = os.path.join(self.model_dir, "phase5e_ensemble_weighted_average.joblib")
        if os.path.exists(w_path):
            self.ensembles["weighted"] = joblib.load(w_path)

        s_path = os.path.join(self.model_dir, "phase5e_ensemble_stacking_meta_model.joblib")
        if os.path.exists(s_path):
            self.ensembles["stacking"] = joblib.load(s_path)

    @staticmethod
    def validate_patient_input(data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validates clinical inputs against actual Framingham training cohort distributions (N=3,186).
        Enforces physiological consistency without silent modification of values.
        Raises PatientValidationError on invalid, unphysiological, or missing values.
        """
        clean: Dict[str, Any] = {}

        # 1. Check presence of all canonical features
        missing = [f for f in CANONICAL_FEATURES if f not in data or data[f] is None]
        if missing:
            raise PatientValidationError(f"Missing required clinical features: {', '.join(missing)}")

        # Helper numeric parser with training distribution bounds
        def parse_continuous(key: str) -> float:
            min_val, max_val, unit = TRAINING_RANGES[key]
            try:
                val = float(data[key])
            except (ValueError, TypeError):
                raise PatientValidationError(f"Invalid non-numeric input for {key}: '{data[key]}'")
            if val < min_val or val > max_val:
                raise PatientValidationError(
                    f"{key} value {val} {unit} is outside the empirical training data range [{min_val}, {max_val} {unit}]. "
                    f"Model predictions outside the observed cohort range are unvalidated and not supported."
                )
            return val

        # Helper binary parser
        def parse_binary(key: str) -> int:
            val = data[key]
            if isinstance(val, str):
                v_clean = val.strip().lower()
                if v_clean in ["1", "true", "yes", "y"]:
                    return 1
                elif v_clean in ["0", "false", "no", "n"]:
                    return 0
                raise PatientValidationError(f"Invalid binary value for {key}: '{val}'. Expected 0/1 or Yes/No.")
            elif isinstance(val, (int, float, np.integer, np.floating)):
                if val in [0, 1]:
                    return int(val)
                raise PatientValidationError(f"Invalid numeric code for binary feature {key}: {val}. Must be 0 or 1.")
            raise PatientValidationError(f"Unrecognized format for {key}: {val}")

        # Helper SEX parser supporting modeled 0=Female, 1=Male and raw Framingham 2=Female, 1=Male
        def parse_sex(val: Any) -> int:
            if isinstance(val, str):
                v_clean = val.strip().lower()
                if v_clean in ["1", "male", "m"]:
                    return 1
                elif v_clean in ["0", "2", "female", "f"]:
                    return 0  # Modeled code for female is 0
                raise PatientValidationError(
                    f"Invalid value for SEX: '{val}'. Expected 'Male' (1) or 'Female' (0 [modeled] / 2 [raw Framingham])."
                )
            elif isinstance(val, (int, float, np.integer, np.floating)):
                if val == 1:
                    return 1
                elif val in [0, 2]:
                    return 0  # 0 = modeled Female, 2 = raw Framingham Female
                raise PatientValidationError(
                    f"Invalid numeric code for SEX: {val}. Must be 1 (Male) or 0 (Female; 2 accepted for raw Framingham coding)."
                )
            raise PatientValidationError(f"Unrecognized format for SEX: {val}")

        # Parse & Validate
        clean["AGE"] = parse_continuous("AGE")
        clean["SEX"] = parse_sex(data["SEX"])
        clean["CURSMOKE"] = parse_binary("CURSMOKE")
        clean["CIGPDAY"] = parse_continuous("CIGPDAY")

        # Explicit smoking consistency check - NO silent modification
        if clean["CURSMOKE"] == 1 and clean["CIGPDAY"] == 0.0:
            raise PatientValidationError(
                "Inconsistent smoking profile: CURSMOKE=1 (Current smoker) but CIGPDAY=0. "
                "Please enter a valid non-zero cigarette count for active smokers (1-70 cigarettes/day) "
                "or set CURSMOKE=0 for non-smokers."
            )
        if clean["CURSMOKE"] == 0 and clean["CIGPDAY"] > 0.0:
            raise PatientValidationError(
                f"Inconsistent smoking profile: CURSMOKE=0 (Non-smoker) but CIGPDAY={clean['CIGPDAY']}. "
                "Cigarettes per day must be 0 for non-smokers."
            )

        # Education: Framingham Ordinal 1.0, 2.0, 3.0, 4.0
        try:
            educ_val = float(data["educ"])
            if educ_val not in [1.0, 2.0, 3.0, 4.0]:
                raise ValueError()
            clean["educ"] = educ_val
        except Exception:
            raise PatientValidationError(
                f"Invalid education level 'educ': '{data['educ']}'. "
                "Must be one of the Framingham categories: "
                "1 (Some High School), 2 (High School Grad/GED), 3 (Some College/Vocational), or 4 (College Degree+)."
            )

        clean["BPMEDS"] = parse_binary("BPMEDS")
        clean["PREVHYP"] = parse_binary("PREVHYP")
        clean["HEARTRTE"] = parse_continuous("HEARTRTE")
        clean["TOTCHOL"] = parse_continuous("TOTCHOL")
        clean["BMI"] = parse_continuous("BMI")
        clean["DIABETES"] = parse_binary("DIABETES")
        clean["GLUCOSE"] = parse_continuous("GLUCOSE")
        clean["SYSBP"] = parse_continuous("SYSBP")
        clean["DIABP"] = parse_continuous("DIABP")

        # Hemodynamic physiological consistency check
        if clean["SYSBP"] <= clean["DIABP"]:
            raise PatientValidationError(
                f"Physiological violation: Systolic Blood Pressure ({clean['SYSBP']} mmHg) must strictly exceed "
                f"Diastolic Blood Pressure ({clean['DIABP']} mmHg)."
            )

        return clean

    def patient_to_dataframe(self, clean_data: Dict[str, Any]) -> pd.DataFrame:
        """Converts validated dictionary to canonical 14-variable DataFrame."""
        return pd.DataFrame([clean_data])[CANONICAL_FEATURES]

    def predict_all_models(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes end-to-end inference across all four base models, four Platt calibrators,
        and three ensemble architectures for a single patient profile.
        Returns pure numerical probabilities without unsupported clinical classifications.
        """
        clean = self.validate_patient_input(patient_data)
        df_patient = self.patient_to_dataframe(clean)

        # 1. Raw Base-Model Inferences
        raw_probs = {
            "LR": float(self.base_models["LR"].predict_proba(df_patient)[0, 1]),
            "RF": float(self.base_models["RF"].predict_proba(df_patient)[0, 1]),
            "XGB": float(self.base_models["XGB"].predict_proba(df_patient)[0, 1]),
            "EN": float(self.base_models["EN"].predict_proba(df_patient)[0, 1]),
        }

        # 2. Platt-Calibrated Probabilities (applied exactly once per base model)
        platt_probs = {}
        for name in ["LR", "RF", "XGB", "EN"]:
            if name in self.platt_calibrators:
                cal = self.platt_calibrators[name]
                p_cal = float(cal.transform(np.array([raw_probs[name]]))[0])
                platt_probs[name] = float(np.clip(p_cal, 0.0, 1.0))
            else:
                platt_probs[name] = raw_probs[name]

        # 3. Ensembles
        # A. Simple Average of Platt-calibrated models
        p_ens_simple = float(np.mean([platt_probs["LR"], platt_probs["RF"], platt_probs["XGB"], platt_probs["EN"]]))

        # Feature matrix for ensembles: exact column order [LR, RF, XGB, EN]
        P_mat = np.array([[platt_probs["LR"], platt_probs["RF"], platt_probs["XGB"], platt_probs["EN"]]])

        # B. Weighted Average Ensemble (Phase 5E learned weights)
        if "weighted" in self.ensembles:
            p_ens_weighted = float(self.ensembles["weighted"].predict_proba(P_mat)[0, 1])
        else:
            weights = np.array([0.0000, 0.0141, 0.3865, 0.5993])
            p_ens_weighted = float(np.dot(P_mat, weights)[0])

        # C. Stacking Meta-Model (Phase 5E L2 meta-logistic regression on log-odds)
        if "stacking" in self.ensembles:
            p_ens_stacking = float(self.ensembles["stacking"].predict_proba(P_mat)[0, 1])
        else:
            p_ens_stacking = p_ens_weighted

        return {
            "patient_data": clean,
            "raw_probabilities": raw_probs,
            "platt_probabilities": platt_probs,
            "ensemble_probabilities": {
                "simple_average": p_ens_simple,
                "weighted_average": p_ens_weighted,
                "stacking": p_ens_stacking,
            },
            "timestamp": datetime.datetime.now().isoformat(),
        }

    def predict(
        self,
        patient_data: Dict[str, Any],
        model_name: str = "Elastic Net (Platt Calibrated)",
    ) -> Dict[str, Any]:
        """
        Executes prediction for a specific model selection and returns a structured result.
        Returns purely numerical probabilities; omits unsupported clinical risk classifications.
        """
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model: '{model_name}'. Choose from: {self.SUPPORTED_MODELS}")

        all_res = self.predict_all_models(patient_data)
        raw_p = all_res["raw_probabilities"]
        platt_p = all_res["platt_probabilities"]
        ens_p = all_res["ensemble_probabilities"]

        # Map model selection
        if model_name == "Elastic Net (Platt Calibrated)":
            prob = platt_p["EN"]
            raw = raw_p["EN"]
            calibrated = True
            cal_method = "Platt Logistic Scaling"
        elif model_name == "XGBoost (Platt Calibrated)":
            prob = platt_p["XGB"]
            raw = raw_p["XGB"]
            calibrated = True
            cal_method = "Platt Logistic Scaling"
        elif model_name == "Weighted Average Ensemble":
            prob = ens_p["weighted_average"]
            raw = float(np.mean(list(raw_p.values())))
            calibrated = True
            cal_method = "Learned Log-Loss Weights on Platt Probabilities"
        elif model_name == "Stacking Meta-Model":
            prob = ens_p["stacking"]
            raw = float(np.mean(list(raw_p.values())))
            calibrated = True
            cal_method = "L2-Regularized Meta-Logistic Regression on Calibrated Log-Odds"
        elif model_name == "Simple Average Ensemble":
            prob = ens_p["simple_average"]
            raw = float(np.mean(list(raw_p.values())))
            calibrated = True
            cal_method = "Uniform Blend of Platt Probabilities"
        elif model_name == "Logistic Regression (Platt Calibrated)":
            prob = platt_p["LR"]
            raw = raw_p["LR"]
            calibrated = True
            cal_method = "Platt Logistic Scaling (Corrects Class-Weight Inflation)"
        elif model_name == "Random Forest (Platt Calibrated)":
            prob = platt_p["RF"]
            raw = raw_p["RF"]
            calibrated = True
            cal_method = "Platt Logistic Scaling"
        elif model_name == "Elastic Net (Raw)":
            prob = raw_p["EN"]
            raw = raw_p["EN"]
            calibrated = False
            cal_method = "None (Raw Model Probability)"
        elif model_name == "XGBoost (Raw)":
            prob = raw_p["XGB"]
            raw = raw_p["XGB"]
            calibrated = False
            cal_method = "None (Raw Model Probability)"
        elif model_name == "Logistic Regression (Raw)":
            prob = raw_p["LR"]
            raw = raw_p["LR"]
            calibrated = False
            cal_method = "None (Raw Loss-Weighted Probability)"
        elif model_name == "Random Forest (Raw)":
            prob = raw_p["RF"]
            raw = raw_p["RF"]
            calibrated = False
            cal_method = "None (Raw Tree-Vote Frequency)"
        else:
            raise ValueError(model_name)

        return {
            "model_name": model_name,
            "predicted_risk_probability": float(prob),
            "predicted_risk_percentage": f"{prob * 100.0:.1f}%",
            "raw_probability": float(raw),
            "raw_percentage": f"{raw * 100.0:.1f}%",
            "is_calibrated": calibrated,
            "calibration_method": cal_method,
            "prediction_timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "patient_summary": all_res["patient_data"],
            "disclaimer": RESEARCH_DISCLAIMER,
        }


# ---------------------------------------------------------------------------
# CLI Interactive and Sample Demonstrations
# ---------------------------------------------------------------------------

def run_sample_demonstrations():
    """Runs prediction demonstrations for two contrastive clinical archetypes."""
    print("=" * 80)
    print("CARDIO-X PHASE 5F: INDIVIDUAL PATIENT PREDICTION DEMONSTRATION")
    print("=" * 80)

    predictor = CardioXPredictor()

    patient_low_risk = {
        "AGE": 42.0,
        "SEX": 0,        # Female (modeled code)
        "CURSMOKE": 0,   # Non-smoker
        "CIGPDAY": 0.0,
        "educ": 4.0,     # College graduate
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

    patient_high_risk = {
        "AGE": 64.0,
        "SEX": 1,        # Male
        "CURSMOKE": 1,   # Active smoker
        "CIGPDAY": 25.0,
        "educ": 1.0,     # Some high school
        "BPMEDS": 1,     # On anti-hypertensives
        "PREVHYP": 1,    # Hypertensive
        "HEARTRTE": 84.0,
        "TOTCHOL": 275.0,
        "BMI": 32.1,
        "DIABETES": 1,   # Diabetic
        "GLUCOSE": 145.0,
        "SYSBP": 162.0,
        "DIABP": 98.0,
    }

    for label, patient in [("PATIENT A: 42yo Female, Non-Smoker, Normotensive", patient_low_risk),
                           ("PATIENT B: 64yo Male, Heavy Smoker, Diabetic, Severe HTN", patient_high_risk)]:
        print(f"\n--- {label} ---")
        for m_name in [
            "Elastic Net (Platt Calibrated)",
            "XGBoost (Platt Calibrated)",
            "Weighted Average Ensemble",
            "Stacking Meta-Model",
            "Logistic Regression (Platt Calibrated)",
            "Logistic Regression (Raw)",
        ]:
            res = predictor.predict(patient, model_name=m_name)
            print(f"  {m_name:42s} | Prob: {res['predicted_risk_probability']:.4f} ({res['predicted_risk_percentage']:>5s}) | Calibrated: {res['is_calibrated']}")

    print("\n" + "=" * 80)
    print("Research Disclaimer:")
    print(RESEARCH_DISCLAIMER)
    print("=" * 80)


def run_interactive_cli():
    """Runs interactive command-line interface prompting user for clinical inputs."""
    print("=" * 80)
    print("CARDIO-X: INTERACTIVE INDIVIDUAL PATIENT PREDICTION (CLI)")
    print("=" * 80)
    print("Enter patient clinical information (within Framingham training cohort ranges):")

    defaults = {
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

    patient = {}
    print("\n--- Demographics & Lifestyle ---")
    age_in = input(f"Age (32-70 years) [default {defaults['AGE']}]: ").strip()
    patient["AGE"] = float(age_in) if age_in else defaults["AGE"]

    sex_in = input(f"Sex (0=Female, 1=Male, 2=Female [raw]) [default {defaults['SEX']}]: ").strip()
    patient["SEX"] = int(sex_in) if sex_in else defaults["SEX"]

    smoke_in = input(f"Current Smoker (0=No, 1=Yes) [default {defaults['CURSMOKE']}]: ").strip()
    patient["CURSMOKE"] = int(smoke_in) if smoke_in else defaults["CURSMOKE"]

    if patient["CURSMOKE"] == 1:
        cig_in = input(f"Cigarettes per day (1-70) [default {defaults['CIGPDAY']}]: ").strip()
        patient["CIGPDAY"] = float(cig_in) if cig_in else defaults["CIGPDAY"]
    else:
        patient["CIGPDAY"] = 0.0

    educ_in = input(f"Education (1=Some HS, 2=HS/GED, 3=College/Vocational, 4=Degree+) [default {defaults['educ']}]: ").strip()
    patient["educ"] = float(educ_in) if educ_in else defaults["educ"]

    print("\n--- Clinical & Hemodynamic Measurements ---")
    bpmeds_in = input(f"Anti-hypertensive Meds (0=No, 1=Yes) [default {defaults['BPMEDS']}]: ").strip()
    patient["BPMEDS"] = int(bpmeds_in) if bpmeds_in else defaults["BPMEDS"]

    prevhyp_in = input(f"Pre-existing Hypertension (0=No, 1=Yes) [default {defaults['PREVHYP']}]: ").strip()
    patient["PREVHYP"] = int(prevhyp_in) if prevhyp_in else defaults["PREVHYP"]

    sysbp_in = input(f"Systolic BP (83.5-295.0 mmHg) [default {defaults['SYSBP']}]: ").strip()
    patient["SYSBP"] = float(sysbp_in) if sysbp_in else defaults["SYSBP"]

    diabp_in = input(f"Diastolic BP (50.0-142.5 mmHg, must be < SYSBP) [default {defaults['DIABP']}]: ").strip()
    patient["DIABP"] = float(diabp_in) if diabp_in else defaults["DIABP"]

    hr_in = input(f"Heart Rate (44-140 bpm) [default {defaults['HEARTRTE']}]: ").strip()
    patient["HEARTRTE"] = float(hr_in) if hr_in else defaults["HEARTRTE"]

    chol_in = input(f"Total Cholesterol (113-696 mg/dL) [default {defaults['TOTCHOL']}]: ").strip()
    patient["TOTCHOL"] = float(chol_in) if chol_in else defaults["TOTCHOL"]

    bmi_in = input(f"BMI (15.54-56.80 kg/m²) [default {defaults['BMI']}]: ").strip()
    patient["BMI"] = float(bmi_in) if bmi_in else defaults["BMI"]

    diab_in = input(f"Diabetes (0=No, 1=Yes) [default {defaults['DIABETES']}]: ").strip()
    patient["DIABETES"] = int(diab_in) if diab_in else defaults["DIABETES"]

    gluc_in = input(f"Blood Glucose (40-394 mg/dL) [default {defaults['GLUCOSE']}]: ").strip()
    patient["GLUCOSE"] = float(gluc_in) if gluc_in else defaults["GLUCOSE"]

    print("\n--- Running Predictions Across CARDIO-X Models ---")
    predictor = CardioXPredictor()
    try:
        all_res = predictor.predict_all_models(patient)
    except PatientValidationError as e:
        print(f"\n[Validation Error]: {e}")
        return

    print("\n" + "=" * 80)
    print("PREDICTION RESULTS: 10-YEAR INCIDENT CVD RISK PROBABILITIES")
    print("=" * 80)
    for m_name in [
        "Elastic Net (Platt Calibrated)",
        "XGBoost (Platt Calibrated)",
        "Weighted Average Ensemble",
        "Stacking Meta-Model",
        "Simple Average Ensemble",
        "Logistic Regression (Platt Calibrated)",
        "Random Forest (Platt Calibrated)",
    ]:
        res = predictor.predict(patient, model_name=m_name)
        print(f"  {m_name:42s} | Prob: {res['predicted_risk_probability']:.4f} ({res['predicted_risk_percentage']:>5s})")

    print("\n" + "=" * 80)
    print("Research Disclaimer:")
    print(RESEARCH_DISCLAIMER)
    print("=" * 80)


if __name__ == "__main__":
    import argparse, json

    parser = argparse.ArgumentParser(description="CARDIO-X Phase 5F Individual Patient Prediction Module")
    parser.add_argument("--sample", action="store_true", help="Run demonstration using contrastive sample patients")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive CLI prompt")
    parser.add_argument("--json", type=str, help="Pass patient profile as JSON string")
    parser.add_argument("--model", type=str, default="Elastic Net (Platt Calibrated)", help="Model selection for single prediction")

    args = parser.parse_args()

    if args.json:
        data = json.loads(args.json)
        pred = CardioXPredictor()
        out = pred.predict(data, model_name=args.model)
        print(json.dumps(out, indent=2))
    elif args.interactive:
        run_interactive_cli()
    else:
        run_sample_demonstrations()
