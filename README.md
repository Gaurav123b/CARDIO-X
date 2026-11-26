# CARDIO-X: Intelligent Machine Learning System for Multi-Disease Cardiovascular Risk Prediction & Clinical Health Assessment

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT / Research Use Only](https://img.shields.io/badge/license-Academic_Research-green.svg)](#research-disclaimer)
[![Framingham Cohort](https://img.shields.io/badge/dataset-Framingham_Heart_Study-red.svg)](https://biolincc.nhlbi.nih.gov/studies/fhs/)
[![Tests: 162/163 Passed](https://img.shields.io/badge/tests-162%2F163_passed-brightgreen.svg)](#testing--verification)
[![Phase 6 Stage 2](https://img.shields.io/badge/status-COMPLETE_AND_APPROVED-success.svg)](#project-milestone-progress)

---

## 1. Project Overview

**CARDIO-X** is an academic healthcare informatics and machine learning platform designed to evaluate baseline cardiovascular health, detect current clinical risk factors, and predict the 10-year prospective incidence of multiple cardiovascular disease endpoints using data from the long-term **Framingham Heart Study** cohort.

The platform provides a dual-layer clinical assessment:
1. **Layer 1: Current Clinical Status & Baseline Disease Detection**
   Rule-based clinical guideline evaluations derived from current examination parameters, vitals, and laboratory measurements (blood pressure staging, glycemic status, lipid profile, and lifestyle risk factors).
2. **Layer 2: Calibrated Prospective Multi-Disease Incident Risk Predictions**
   Machine learning research models calibrated over the prospective 10-year follow-up horizon across 7 distinct disease endpoints (Overall CVD with lipids, Coronary Heart Disease, Stroke, Hospitalized MI, Fatal CHD / Hard MI, Angina Pectoris, and Incident Hypertension).

---

## 2. System Architecture & Dual-Layer Evaluation Framework

```
                          PATIENT CLINICAL INPUT
      (Demographics, Hemodynamics, Cholesterol & Lipids, Lifestyle/Labs)
                                    │
                                    ▼
                     [STRICT INPUT VALIDATION ENGINE]
     (Framingham Bounds, Physiological Consistency: SYSBP > DIABP, Smoking)
                                    │
            ┌───────────────────────┴───────────────────────┐
            │                                               │
            ▼                                               ▼
┌─────────────────────────────────┐   ┌───────────────────────────────────────────┐
│       LAYER 1: CURRENT STATUS   │   │        LAYER 2: PROSPECTIVE RISK          │
│        & DISEASE DETECTION      │   │          PREDICTION (10-YEAR)             │
├─────────────────────────────────┤   ├───────────────────────────────────────────┤
│ • Current Blood Pressure Status │   │ • 1. Overall CVD (Standard 14-Feature)    │
│   (Normal, Elevated, Stage 1/2) │   │ • 1B. Overall CVD (Lipid-Enhanced Model)  │
│ • Current Glycemic Status       │   │ • 2. Coronary Heart Disease (ANYCHD)      │
│   (Normoglycemic, Pre-diabetic, │   │ • 3. Stroke / TIA (STROKE)                │
│    Diabetes Mellitus Detected)  │   │ • 4. Hospitalized Acute MI (HOSPMI)       │
│ • Current Lipid Profile         │   │ • 5. Fatal CHD / Hard MI (MI_FCHD)        │
│   (Desirable, Borderline,       │   │ • 6. Angina Pectoris (ANGINA)             │
│    Hypercholesterolemia)        │   │ • 7. Incident Hypertension (HYPERTEN)     │
│ • Lifestyle & Anthropometrics   │   │   [Eligibility Gate: PREVHYP=0 Only]      │
│   (Active Smoker, BMI Class)    │   │                                           │
└─────────────────────────────────┘   └───────────────────────────────────────────┘
                                    │
                                    ▼
                [STANDARDIZED CLINICAL PRESENTATION]
      (Calibrated Risk Probabilities, Threshold Criteria, Event Badges)
```

### Scientific Distinction: Current Detection vs. Prospective Risk
- **Current Disease Detection:** Evaluates whether active baseline conditions exist right now at examination (e.g., patient is currently hypertensive, diabetic, or dyslipidemic based on ACC/AHA, ADA, and NCEP clinical guidelines).
- **Prospective Risk Prediction:** Evaluates the probability ($P(Y = 1)$) of an incident clinical event occurring over the subsequent 10-year horizon in participants free of the pre-existing disease at baseline. These models estimate future incidence, not acute diagnostic presence.

---

## 3. Directory Structure

```text
CARDIO-X/
├── app.py                                  # Interactive Streamlit clinical dashboard
├── WORK.md                                 # Master technical and research documentation
├── README.md                               # Project overview and setup guide
├── requirements.txt                        # Pinned dependencies
│
├── data/                                   # Local research datasets (excluded from git)
│   ├── Framingham Dataset.csv              # Longitudinal Framingham cohort dataset
│   └── README.md                           # Dataset documentation and ethics guidelines
│
├── models/                                 # Serialized model bundles and calibrators
│   ├── logistic_regression_baseline.joblib
│   ├── random_forest_standard_bp_baseline.joblib
│   ├── xgboost_baseline.joblib
│   ├── elastic_net_logistic_regression.joblib
│   ├── phase5e_calibrator_*.joblib         # Platt and isotonic calibrators
│   ├── phase5e_ensemble_*.joblib           # Stacking meta-models and weighted averages
│   ├── phase6_model_bundle_cvd_lipid.joblib
│   ├── phase6_model_bundle_anychd.joblib
│   ├── phase6_model_bundle_stroke.joblib
│   ├── phase6_model_bundle_hospmi.joblib
│   ├── phase6_model_bundle_mi_fchd.joblib
│   ├── phase6_model_bundle_angina.joblib
│   └── phase6_model_bundle_hyperten.joblib
│
├── src/                                    # Modular Python source packages
│   ├── __init__.py
│   ├── data_quality.py                     # Longitudinal cohort and missingness auditing
│   ├── eda.py                              # Exploratory data analysis and feature engineering
│   ├── preprocessing.py                    # Primary cohort derivation and leakage isolation
│   ├── logistic_regression.py              # Phase 5A baseline modeling
│   ├── random_forest.py                    # Phase 5B baseline modeling
│   ├── xgboost_model.py                    # Phase 5C baseline modeling
│   ├── elastic_net_model.py                # Phase 5D regularized modeling
│   ├── calibration_ensembling_dca.py       # Phase 5E Platt scaling, ensembles, and DCA
│   ├── phase_5f_prediction.py              # Single-patient clinical inference engine
│   ├── phase_6_multidisease_data.py        # Period 3 landmark cohort extraction
│   ├── phase_6_models.py                   # Phase 6 multi-disease modeling and calibration
│   └── phase_6_multidisease_predictor.py   # Multi-disease inference engine with eligibility gate
│
├── reports/                                # Research documentation and figures
│   ├── figures/                            # Visualizations, ROC/PR curves, and calibration plots
│   ├── phase_5e_calibration_ensembling_dca.md
│   ├── phase_5f_summary.md
│   ├── phase_6_dataset_feasibility_audit.md
│   └── phase_6_stage_2_model_development.md
│
└── tests/                                  # Automated test suite (163 test cases)
    ├── test_environment.py
    ├── test_data_quality.py
    ├── test_eda.py
    ├── test_preprocessing.py
    ├── test_logistic_regression.py
    ├── test_random_forest.py
    ├── test_xgboost_model.py
    ├── test_elastic_net_model.py
    ├── test_calibration_ensembling_dca.py
    ├── test_phase_5f_prediction.py
    ├── test_phase_6_models.py
    └── test_phase_6_interface.py
```

---

## 4. Installation & Setup Instructions

### 4.1 Prerequisites
- macOS or Linux (tested on Apple Silicon and Linux x86_64)
- Python 3.11, 3.12, or 3.13
- Virtual environment (`venv` or `conda`)

### 4.2 Clone and Setup Environment
```bash
# Clone the repository
git clone https://github.com/your-username/CARDIO-X.git
cd CARDIO-X

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 4.3 Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 5. Interactive Dashboard User Guide

The dashboard (`app.py`) follows a strict, user-driven interaction flow:

### 5.1 Before Prediction (Initial State / Reset)
- The user is presented with the **Patient Clinical Input Form** divided into four clean sections:
  1. **Basic Information:** Age ($32\text{--}70$ years), Biological Sex, Education Level.
  2. **Blood Pressure & Hemodynamics:** Systolic BP ($83.5\text{--}295\text{ mmHg}$), Diastolic BP ($50\text{--}142.5\text{ mmHg}$), Anti-hypertensive Medication, History of Hypertension.
  3. **Cholesterol & Lipid Profile:** Total Cholesterol ($113\text{--}696\text{ mg/dL}$), Detailed Lipid Panel Toggle (HDL $10\text{--}189\text{ mg/dL}$, LDL $20\text{--}565\text{ mg/dL}$, derived Non-HDL, derived Chol/HDL ratio).
  4. **Lifestyle & Health:** Current Smoker, Cigarettes/Day ($0\text{--}70$), BMI ($15.54\text{--}56.80\text{ kg/m}^2$), Resting Heart Rate ($44\text{--}140\text{ bpm}$), Diabetes History, Blood Glucose ($40\text{--}394\text{ mg/dL}$).
- **Sample Archetypes:** Quick-fill presets in the sidebar allow loading lower-risk or higher-risk clinical archetypes for rapid evaluation.
- **Guidance Banner:** Displays `Ready for Patient Evaluation`.
- **Zero Auto-Inference:** No probabilities, disease detection cards, or prediction metrics appear until the user clicks Predict.

### 5.2 Clicking "PREDICT RISK & DETECTION STATUS"
- **Input Validation:** Rigorously verifies training cohort ranges and physiological constraints ($SYSBP > DIABP$, smoker consistency).
- **Loading State:** Displays an active spinner (`Analyzing patient clinical indicators and running calibrated models...`).
- **Results Output:**
  - **Current Clinical Status & Disease Detection:** 4 diagnostic cards displaying current blood pressure status, glycemic status, lipid profile, and lifestyle indicators.
  - **Calibrated Multi-Disease Risk Predictions:** Standardized cards displaying calibrated probabilities, clinical threshold criteria, and binary event predictions across 7 disease endpoints.

### 5.3 Reset Behavior
- Clicking **"Clear / Reset"** clears all session state and prediction data, returning the dashboard immediately to the clean initial state.

---

## 6. Project Milestone Progress

| Milestone | Scope & Description | Status | Deliverables |
| :--- | :--- | :---: | :--- |
| **Phase 1** | Environment Setup, Dependency Pinning, Directory Verification | **COMPLETE** | `.venv`, `requirements.txt`, `tests/test_environment.py` |
| **Phase 2** | Data Quality Audit, Longitudinal Tracking, Missingness Inspection | **COMPLETE** | `src/data_quality.py`, `tests/test_data_quality.py` |
| **Phase 3** | Exploratory Data Analysis, Hemodynamic Redundancy Analysis | **COMPLETE** | `src/eda.py`, 7 figures, `tests/test_eda.py` |
| **Phase 4** | Primary Prevention Preprocessing, Leakage-Free Stratified Split ($N=3{,}983$) | **COMPLETE** | `src/preprocessing.py`, `tests/test_preprocessing.py` |
| **Phase 5A** | Logistic Regression Baseline Model (Balanced Weighting) | **COMPLETE** | `models/logistic_regression_baseline.joblib` |
| **Phase 5B** | Random Forest Classifier Baseline Model (Standard BP) | **COMPLETE** | `models/random_forest_standard_bp_baseline.joblib` |
| **Phase 5C** | XGBoost Classifier Baseline Model (Standard BP) | **COMPLETE** | `models/xgboost_baseline.joblib` |
| **Phase 5D** | Elastic Net Regularized Logistic Regression ($L_1/L_2$ Sparsity) | **COMPLETE** | `models/elastic_net_logistic_regression.joblib` |
| **Phase 5E** | Platt Recalibration, Ensemble Architectures, Decision Curve Analysis | **COMPLETE** | `src/calibration_ensembling_dca.py`, calibrators, ensembles |
| **Phase 5F** | Single-Patient Inference Engine & Validation Module | **COMPLETE** | `src/phase_5f_prediction.py`, `tests/test_phase_5f_prediction.py` |
| **Phase 6 Stage 1** | Multi-Disease Feasibility Audit & Period 3 Landmark Extraction | **COMPLETE** | `src/phase_6_multidisease_data.py`, feasibility audit |
| **Phase 6 Stage 2** | Multi-Disease Model Development, Calibration, & Interactive UI | **COMPLETE** | 7 model bundles, `src/phase_6_models.py`, `app.py` |

---

## 7. Model Benchmarks & Empirical Findings

### 7.1 Phase 5 Primary CVD Models (Held-Out Test Set, $N = 797$, $9.28\%$ Event Prevalence)

#### Performance at Default Threshold ($\tau = 0.50$)

| Metric | Logistic Regression (Phase 5A) | Random Forest (Phase 5B) | XGBoost (Phase 5C) | Elastic Net (Phase 5D) |
| :--- | :---: | :---: | :---: | :---: |
| **Operating Threshold ($\tau$)** | `0.50` | `0.50` | `0.50` | `0.50` |
| **Feature Set** | `standard_bp` (14 feats) | `standard_bp` (14 feats) | `standard_bp` (14 feats) | `standard_bp` (14 feats) |
| **Accuracy** | 68.88% | **91.09%** | 90.46% | 90.09% |
| **Sensitivity (Recall)** | **70.27%** (52/74) | 4.05% (3/74) | 1.35% (1/74) | 1.35% (1/74) |
| **Specificity** | 68.74% (497/723) | **100.0%** (723/723) | 99.59% (720/723) | 99.17% (717/723) |
| **Precision (PPV)** | 18.71% | **100.0%** (3/3) | 25.00% (1/4) | 14.29% (1/7) |
| **ROC-AUC** | 0.7648 | 0.7350 | **0.7708** | 0.7678 |
| **PR-AUC (Average Precision)** | 0.2424 | **0.2428** | 0.2357 | 0.2414 |
| **Brier Score (Lower is better)** | 0.1955 | 0.0793 | **0.0779** | 0.0782 |
| **Calibration-in-the-Large (CITL)** | -2.3149 (Overestimating) | +0.0251 | **-0.0164** | -0.0192 |
| **Calibration Slope ($\beta$, Ideal = 1.0)** | 0.7998 | 0.7204 | **0.9533** | 0.8988 |

#### Screening Performance at Training-CV Tuned Optimal $F_2$ Thresholds

| Metric | Logistic Regression ($\tau=0.45$) | Random Forest ($\tau=0.08$) | XGBoost ($\tau=0.09$) | Elastic Net ($\tau=0.10$) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 64.24% | 63.11% | 67.63% | **70.01%** |
| **Sensitivity (Recall)** | **74.32%** (55/74) | 71.62% (53/74) | 71.62% (53/74) | 70.27% (52/74) |
| **Specificity** | 63.21% (457/723) | 62.24% (450/723) | 67.22% (486/723) | **69.99%** (506/723) |
| **False Positive Flags (FP)** | 266 | 273 | 237 | **217** (Lowest) |
| **$F_1$-Score** | 0.2785 | 0.2650 | 0.2912 | **0.3032** |
| **$F_2$-Score** | 0.4457 | 0.4260 | 0.4522 | **0.4602** |

---

### 7.2 Phase 5E: Calibration, Ensembling, & Decision Curve Analysis

- **Platt Recalibration:** Parametric Platt scaling fitted strictly on training out-of-fold predictions completely resolved the class-weight bias of Logistic Regression: Brier score improved from `0.1955` to **`0.0780`**, CITL shifted from `-2.3149` to **`-0.0089`**, and ECE dropped from `0.3042` to **`0.0105`** while preserving full discrimination ($\text{ROC-AUC} = 0.7648$).
- **Ensemble Performance:**
  - **Weighted Average Ensemble** (Elastic Net 59.2%, XGBoost 36.8%, Random Forest 4.0%) achieved test $\text{ROC-AUC} = \mathbf{0.7728}$ and $\text{ECE} = \mathbf{0.0071}$.
  - **Simple Average Ensemble** achieved the lowest test Brier score: **`0.0774`** ($\text{BSS} = 8.08\%$) and a near-ideal calibration slope: $\beta = \mathbf{0.9853}$.
  - **Stacking Meta-Model** (L2-regularized logistic regression on nested calibrated OOF log-odds) achieved $\text{ROC-AUC} = \mathbf{0.7713}$ and Brier score `0.0780`.
- **Decision Curve Analysis (DCA):** Across the primary prevention clinical decision window ($p_t \in [0.05, 0.20]$), all calibrated models and ensembles provided Net Benefit superior to Treat All and Treat None. At $p_t = 0.10$, deploying Elastic Net (Platt) yields **`39.27` interventions avoided** per 100 participants relative to Treat All without missing a single true event.

---

### 7.3 Phase 6 Stage 2: Multi-Disease Predictive Suite (Held-Out Test Cohorts)

All models evaluated on held-out test sets using leakage-free stratified partitions:

| Target Outcome | Clinical Endpoint | Test $N$ (Events) | Prevalence | Threshold ($\tau^*$) | ROC-AUC | PR-AUC | Brier | Sensitivity | Specificity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CVD (Lipid-Enhanced)** | Composite cardiovascular disease | 483 (74) | 15.32% | 0.130 | **0.7520** | **0.3872** | 0.1132 | 74.32% | 60.39% |
| **ANYCHD** | Coronary Heart Disease | 482 (76) | 15.77% | 0.115 | **0.6793** | **0.3067** | 0.1252 | 77.63% | 41.87% |
| **STROKE** | Cerebrovascular Accident / TIA | 501 (33) | 6.59% | 0.070 | **0.7438** | **0.2191** | 0.0563 | 63.64% | 73.50% |
| **HOSPMI** | Hospitalized Acute Myocardial Infarction | 492 (29) | 5.89% | 0.055 | **0.8262** | **0.1754** | 0.0519 | 82.76% | 62.63% |
| **MI_FCHD** | Fatal CHD or Hard MI | 508 (48) | 9.45% | 0.090 | **0.7427** | **0.2338** | 0.0798 | 68.75% | 60.87% |
| **ANGINA** | Angina Pectoris (Incident exertional pain) | 473 (42) | 8.88% | 0.075 | **0.6282** | **0.1200** | 0.0801 | 78.57% | 39.68% |
| **HYPERTEN** | Incident Hypertension (Normotensive Cohort) | 224 (79) | 35.27% | 0.155 | **0.7886** | **0.6642** | 0.1766 | 97.47% | 26.21% |

---

## 8. Clinical Eligibility Gates & Edge-Case Handling

### 8.1 The HYPERTEN Clinical Eligibility Gate
The training cohort for `HYPERTEN` strictly excluded all participants with baseline chronic hypertension ($N = 1{,}739$ prevalent cases excluded at Period 3). The model models the transition from normotension to incident hypertension.
- If a patient presents with `PREVHYP == 1` or `BPMEDS == 1`:
  - Quantitative probability calculation is blocked (`status: ineligible`).
  - The UI displays: `"Not Applicable — Pre-existing hypertension reported"`.
  - Event badges and risk numbers are suppressed to prevent clinical misinformation.

### 8.2 Missing Lipids Handling
- If the patient does not have detailed lipid measurements (HDL/LDL unchecked):
  - Standard Phase 5 CVD prediction remains fully active on the canonical 14 features.
  - Lipid-enhanced models display: `"Not available (lipids not provided)"`.
  - The dashboard never imputes or fabricates synthetic lipid values.

---

## 9. Testing & Verification

The project includes an automated test suite with **163 test cases** covering environment integrity, data quality, preprocessing, model training, serialization, inference parity, and UI interaction:

```bash
# Run the complete test suite
pytest tests/ -v
```

### Verified Test Record:
- **162 Passed**, **1 Documented Failure** across 163 tests in $\sim 26\text{ seconds}$.
- **Phase 6 Tests:** 26/26 Passed (`tests/test_phase_6_models.py`, `tests/test_phase_6_interface.py`).
- **Documented Historical Hash Mismatch:** The single failure (`tests/test_phase_5f_prediction.py::test_historical_model_sha256_integrity`) is a transparently documented historical digest discrepancy for `models/random_forest_standard_bp_baseline.joblib` (`7fc6ecc6...` vs recorded `4c92bd55...`). As formally signed off in Phase 6 Stage 2, model weights remain strictly preserved and unretrained.

---

## 10. Research Disclaimer

> [!WARNING]
> **Academic Healthcare Machine Learning Demonstration — Research Use Only:**
> CARDIO-X is an academic research prototype developed strictly for machine learning methodology, clinical informatics research, and risk modeling demonstrations.
> - The software and models are **not certified medical devices** and must **not** be used for clinical diagnosis, patient management, or direct healthcare decision-making.
> - Probabilities represent statistical estimates calibrated on the historical Framingham Heart Study cohort and require external validation across diverse, modern clinical cohorts before any translational application.
