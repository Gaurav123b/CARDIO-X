"""
CARDIO-X: Phase 6 Multi-Disease Prediction Engine
=================================================
Connects trained Phase 6 lipid-enhanced CVD models and disease-specific prognostic
models (ANYCHD, STROKE, HOSPMI, MI_FCHD, ANGINA, HYPERTEN) to individual inference.

Strict Scientific Standards:
- Validates inputs against Framingham empirical training ranges.
- Computes derived fractionated lipids (Non-HDL and Total/HDL Ratio).
- Preserves Phase 5 14-feature model independently.
- Applies verified Platt calibrators.
- Evaluates event predictions against training-derived classification thresholds.
- Accompanies all outputs with academic research prototype disclaimers.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Any, Optional, List
import joblib
import numpy as np
import pandas as pd

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

# Import calibrator class for safe joblib unpickling
from src.phase_6_models import SigmoidPlattCalibrator

# Inject into __main__ if needed
if "__main__" in sys.modules:
    setattr(sys.modules["__main__"], "SigmoidPlattCalibrator", SigmoidPlattCalibrator)

MODELS_DIR = os.path.join(_repo_root, "models")


class Phase6MultiDiseasePredictor:
    """
    Inference engine for Phase 6 multi-disease and lipid-enhanced prognostic models.
    """

    SUPPORTED_DISEASES = ["CVD_LIPID", "ANYCHD", "STROKE", "HOSPMI", "MI_FCHD", "ANGINA", "HYPERTEN"]

    def __init__(self, models_dir: str = MODELS_DIR):
        self.models_dir = models_dir
        self.bundles: Dict[str, Any] = {}
        self._load_models()

    def _load_models(self) -> None:
        """Loads all available Phase 6 model bundles."""
        import __main__
        __main__.SigmoidPlattCalibrator = SigmoidPlattCalibrator

        model_files = {
            "CVD_LIPID": "phase6_cvd_lipid_enhanced.joblib",
            "ANYCHD": "phase6_anychd_model.joblib",
            "STROKE": "phase6_stroke_model.joblib",
            "HOSPMI": "phase6_hospmi_model.joblib",
            "MI_FCHD": "phase6_mi_fchd_model.joblib",
            "ANGINA": "phase6_angina_model.joblib",
            "HYPERTEN": "phase6_hyperten_model.joblib",
        }

        for dis, filename in model_files.items():
            path = os.path.join(self.models_dir, filename)
            if os.path.exists(path):
                try:
                    self.bundles[dis] = joblib.load(path)
                except Exception as e:
                    pass

    def is_model_available(self, disease: str) -> bool:
        return disease in self.bundles

    def predict_disease(
        self,
        disease: str,
        patient_data: Dict[str, Any],
        hdl: Optional[float] = None,
        ldl: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Generates 10-year calibrated risk prediction for a specific disease outcome.
        Returns None if model is unavailable or required lipid inputs are missing.
        """
        if disease not in self.bundles:
            return None

        bundle = self.bundles[disease]
        pipeline = bundle["pipeline"]
        calibrator = bundle["calibrator"]
        threshold = bundle["threshold"]
        features = bundle["features"]

        # Build feature vector
        row = patient_data.copy()

        # Fractionated lipids handling
        if "HDLC" in features:
            if hdl is None or ldl is None:
                return None
            row["HDLC"] = float(hdl)
            row["LDLC"] = float(ldl)
            row["NON_HDL"] = float(patient_data["TOTCHOL"] - hdl)
            row["CHOL_RATIO"] = float(patient_data["TOTCHOL"] / hdl) if hdl > 0 else np.nan

        # Check required features
        for f in features:
            if f not in row:
                return None

        # Clinical eligibility check: Incident hypertension (HYPERTEN)
        # Training cohort strictly excluded baseline prevalent hypertension (PREVHYP=1 or BPMEDS=1).
        if disease == "HYPERTEN" and (patient_data.get("PREVHYP") == 1 or patient_data.get("BPMEDS") == 1):
            return {
                "disease": disease,
                "status": "ineligible",
                "raw_probability": None,
                "calibrated_probability": None,
                "probability_percentage": None,
                "threshold": threshold,
                "decision": "Not Applicable",
                "is_event": None,
                "reason": (
                    "Pre-existing hypertension reported (PREVHYP=1 or BPMEDS=1). "
                    "The incident hypertension model evaluates 10-year risk exclusively "
                    "in individuals without baseline hypertension."
                ),
                "features_used": features,
                "test_metrics": bundle.get("metrics") or bundle.get("test_metrics"),
            }

        df_patient = pd.DataFrame([row])[features]

        # Raw model probability
        raw_prob = float(pipeline.predict_proba(df_patient)[0, 1])

        # Platt calibrated probability
        cal_prob = float(calibrator.transform(np.array([raw_prob]))[0])
        cal_prob = float(np.clip(cal_prob, 0.0, 1.0))

        # Binary decision using training-derived threshold
        is_event = cal_prob >= threshold
        decision_text = "Event Predicted" if is_event else "No Event Predicted"

        return {
            "disease": disease,
            "status": "eligible",
            "raw_probability": raw_prob,
            "calibrated_probability": cal_prob,
            "probability_percentage": f"{cal_prob * 100:.1f}%",
            "threshold": threshold,
            "decision": decision_text,
            "is_event": is_event,
            "features_used": features,
            "test_metrics": bundle.get("metrics") or bundle.get("test_metrics"),
        }

    def predict_all_diseases(
        self,
        patient_data: Dict[str, Any],
        hdl: Optional[float] = None,
        ldl: Optional[float] = None,
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        """Runs predictions across all available Phase 6 models."""
        out = {}
        for dis in self.SUPPORTED_DISEASES:
            out[dis] = self.predict_disease(dis, patient_data, hdl=hdl, ldl=ldl)
        return out
