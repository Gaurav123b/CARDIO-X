# CARDIO-X — Phase 6 Stage 2: Comprehensive Multi-Disease Model Development & Lipid Benchmark Report

**Project:** CARDIO-X: Cardiovascular Multi-Disease Prognostic System  
**Stage:** Phase 6 — Stage 2: Model Development, Calibration, and Multi-Disease Integration  
**Cohort:** Framingham Heart Study Longitudinal Cohort (Period 3 Landmark Index Cohort)  
**Date:** November 2026  
**Status:** COMPLETE and APPROVED  

---

## Executive Summary

Phase 6 Stage 2 elevates CARDIO-X from a single-disease cardiovascular disease (CVD) prototype into an empirical, multi-disease prognostic prediction system. Operating strictly under the approved Period 3 landmark cohort design, models were developed to predict:
1. **10-Year Overall Cardiovascular Disease (CVD)** with fractionated lipid enhancements (HDL, LDL, Non-HDL, Total/HDL Ratio).
2. **Six Distinct Cardiovascular & Hemodynamic Conditions**:
   - Coronary Heart Disease (`ANYCHD`)
   - Stroke / Cerebrovascular Accident (`STROKE`)
   - Hospitalized Acute Myocardial Infarction (`HOSPMI`)
   - Fatal CHD and Hard Myocardial Infarction (`MI_FCHD`)
   - Angina Pectoris (`ANGINA`)
   - Incident Hypertension (`HYPERTEN`)

### Key Achievements
- **Strict Data Leakage Prevention**: All imputation (median), feature scaling (`RobustScaler`), categorical encoding (`OneHotEncoder`), Platt scaling calibration, and threshold tuning were conducted strictly within training folds ($D_{\text{train}}$) using 5-fold Stratified Cross-Validation. Held-out test partitions ($D_{\text{test}}$, 20%) remained completely unseen until final evaluation.
- **Lipid Value Quantified**: Fractionated lipid supplementation (Set 2: Baseline 14 + HDL + LDL) demonstrated a consistent, modest incremental gain over the 14-feature baseline:
  - $\Delta \text{ROC-AUC} = +0.0046$ ($0.7474 \to 0.7520$)
  - $\Delta \text{PR-AUC} = +0.0088$ ($0.3784 \to 0.3872$)
  - $\Delta \text{Brier Score} = -0.0008$ ($0.1140 \to 0.1132$; paired bootstrap $p = 0.022$, $95\%$ CI: $[-0.0015, -0.0001]$)
  - $\Delta \text{Sensitivity} = +4.05\%$ ($70.27\% \to 74.32\%$ at training-optimized threshold)
- **Multi-Disease Prognostic Breadth**: Successfully established validated prognostic bundles for all 6 candidate disease outcomes, with discrimination ranging from moderate for subjective/soft endpoints (Angina ROC-AUC $0.6282$) to strong for hard endpoints (Hospitalized MI ROC-AUC $0.8262$; Incident Hypertension ROC-AUC $0.7886$).
- **Phase 5 Artifact Integrity**: 9 of 10 audited historical Phase 5A–5E model and calibration artifacts match their expected SHA-256 hashes, and no Phase 5 artifacts were modified during Phase 6. The canonical 14-feature pipeline remains intact and independent.
- **Documented Unresolved Issue**: The historical SHA-256 hash mismatch for `models/random_forest_standard_bp_baseline.joblib` (`7fc6ecc6b0382147adef68c6f00a310618750b6b5e4077fba948429041e20c45` vs `4c92bd55e24f43c12c9c73dde7c097ba1e4b7693a9f128e40d00275138a93186`) remains documented as an unresolved issue.

---

## 1. Period 3 Landmark Cohort Derivation

### 1.1 Landmark Methodology
To evaluate fractionated lipid measurements (HDL and LDL), which were first systematically gathered at Examination Period 3 in the Framingham Heart Study cohort, Period 3 was established as the landmark prediction index date ($T_{\text{index}} = \text{TIME}$ at Period 3).

1. **Prevalent Case Exclusion**: Any participant with a documented history of the target disease on or prior to $T_{\text{index}}$ was strictly excluded.
2. **Follow-Up Elapsed Time ($\Delta t$)**: Follow-up duration was computed as:
   $$\Delta t = \text{TIMEEVENT} - T_{\text{index}}$$
3. **10-Year Surveillance Window**:
   - **Incident Event (Class 1)**: Documented event with $\Delta t \le 3,652.5$ days (10.0 tropical years).
   - **Confirmed Non-Event (Class 0)**: Documented event-free follow-up with $\Delta t \ge 3,652.5$ days.
   - **Uninformative Censoring Handling**: Participants lost to follow-up or censored before 10 years without experiencing an event ($\Delta t < 3,652.5$ and Event = 0) were excluded from binary classification to prevent label contamination.

### 1.2 Audited Cohort Dimensions & Event Distributions
Across the $N=3,263$ total Period 3 attendees:

| Target Outcome | Baseline Exclusions (Prevalent) | Censored $<10$y Event-Free | Evaluable Cohort $N$ (Events) | Complete Lipid Benchmark $N$ (Events) | Train $N$ (Events) | Test $N$ (Events) | Test Prevalence |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Overall CVD** | 412 | 256 | 2,595 (398) | **2,414 (372)** | 1,931 (298) | 483 (74) | 15.32% |
| **Coronary Heart Disease (`ANYCHD`)** | 296 | 374 | 2,593 (410) | **2,410 (378)** | 1,928 (302) | 482 (76) | 15.77% |
| **Stroke (`STROKE`)** | 89 | 484 | 2,690 (176) | **2,505 (163)** | 2,004 (130) | 501 (33) | 6.59% |
| **Hospitalized MI (`HOSPMI`)** | 134 | 486 | 2,643 (161) | **2,460 (147)** | 1,968 (118) | 492 (29) | 5.89% |
| **Fatal CHD / Hard MI (`MI_FCHD`)** | 149 | 381 | 2,733 (271) | **2,536 (242)** | 2,028 (194) | 508 (48) | 9.45% |
| **Angina Pectoris (`ANGINA`)** | 196 | 533 | 2,534 (219) | **2,361 (208)** | 1,888 (166) | 473 (42) | 8.88% |
| **Incident Hypertension (`HYPERTEN`)** | 1,739 | 328 | 1,196 (413) | **1,118 (392)** | 894 (313) | 224 (79) | 35.27% |

*Note: For Incident Hypertension, all participants with prevalent hypertension (`PREVHYP = 1`) at Period 3 ($N=1,739$) were excluded by clinical definition.*

---

## 2. Cholesterol Feature Sets & Model Architecture

### 2.1 Feature Set Formulations
Six feature combinations were systematically evaluated:
- **Set 1: Baseline 14 Features (Control)**: Age, Sex, Cursmoke, Cigpday, Education, BPMeds, PrevHyp, HeartRate, TotChol, BMI, Diabetes, Glucose, SysBP, DiaBP.
- **Set 2: Standard Lipids (16 Features)**: Baseline 14 + HDL-C (`HDLC`) + LDL-C (`LDLC`).
- **Set 3: Non-HDL (16 Features)**: Baseline 14 + HDL-C + Non-HDL (`NON_HDL = TOTCHOL - HDLC`).
- **Set 4: Cholesterol Ratio (16 Features)**: Baseline 14 + HDL-C + Ratio (`CHOL_RATIO = TOTCHOL / HDLC`).
- **Set 5: Orthogonal Non-Redundant (15 Features)**: 13 continuous/clinical features (excluding Total Cholesterol) + HDL-C + Non-HDL.
- **Set 6: Full Regularized (18 Features)**: Baseline 14 + HDL-C + LDL-C + Non-HDL + Ratio.

### 2.2 Algorithm & Preprocessing Pipeline
- **Continuous Features**: Imputed using training median; scaled using `RobustScaler` (resistant to extreme hemodynamic outliers).
- **Categorical / Binary Features**: Imputed using most frequent training category; encoded via `OneHotEncoder(drop='first', handle_unknown='ignore')`.
- **Primary Architecture**: Regularized Logistic Regression with Elastic Net penalty ($C=0.5, l_1\text{-ratio}=0.5$, SAGA solver, max_iter=2,500). Compared alongside Random Forest (200 trees, max_depth=6) and XGBoost (150 trees, max_depth=4, learning_rate=0.05).
- **Calibration Engine**: Out-of-fold Platt scaling (`SigmoidPlattCalibrator`) cross-fitted strictly on training folds.
- **Threshold Optimization**: Decision threshold $\tau^*$ selected on out-of-fold training probabilities to maximize $F_2$-score ($\beta=2$), reflecting clinical priority for sensitivity over false positives.

---

## 3. Empirical CVD Lipid Benchmark Results

Evaluated on the held-out test cohort ($N=483$, 74 events):

| Feature Set | Features | Classifier Architecture | Test ROC-AUC | Test PR-AUC | Test Brier | Test BSS | Cal. Slope | Cal. Intercept | Test ECE | Test Sens. | Test Spec. | Test F2 |
|---|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Set 1: Baseline 14** | 14 | Elastic Net Logistic Reg. | 0.7474 | 0.3784 | 0.1140 | 0.1213 | 1.0022 | +0.0294 | 0.0138 | 70.27% | 62.35% | 0.5179 |
| Set 1: Baseline 14 | 14 | Random Forest | 0.7340 | 0.3359 | 0.1166 | 0.1012 | 0.9755 | -0.0265 | 0.0275 | 86.49% | 40.59% | 0.5307 |
| Set 1: Baseline 14 | 14 | XGBoost | 0.7467 | 0.3575 | 0.1148 | 0.1154 | 1.1046 | +0.1556 | 0.0208 | 83.78% | 51.34% | 0.5566 |
| **Set 2: Standard Lipids (+HDL, LDL)** | 16 | **Elastic Net Logistic Reg.** | **0.7520** | **0.3872** | **0.1132** | **0.1272** | **1.0486** | **+0.0964** | **0.0051** | **74.32%** | **60.39%** | **0.5361** |
| Set 2: Standard Lipids | 16 | Random Forest | 0.7496 | 0.3458 | 0.1147 | 0.1157 | 1.0571 | +0.1102 | 0.0242 | 74.32% | 65.04% | 0.5567 |
| Set 2: Standard Lipids | 16 | XGBoost | 0.7442 | 0.3721 | 0.1152 | 0.1123 | 1.1545 | +0.2542 | 0.0252 | 81.08% | 55.26% | 0.5566 |
| **Set 3: Non-HDL (+HDL, Non-HDL)** | 16 | Elastic Net Logistic Reg. | 0.7518 | 0.3889 | 0.1133 | 0.1264 | 1.0390 | +0.0820 | 0.0075 | 74.32% | 60.15% | 0.5350 |
| **Set 4: Ratio (+HDL, Ratio)** | 16 | Elastic Net Logistic Reg. | 0.7523 | 0.3891 | 0.1133 | 0.1264 | 1.0403 | +0.0845 | 0.0129 | 74.32% | 60.39% | 0.5361 |
| **Set 5: Orthogonal (13 + HDL, Non-HDL)**| 15 | Elastic Net Logistic Reg. | 0.7518 | 0.3890 | 0.1133 | 0.1264 | 1.0384 | +0.0813 | 0.0075 | 74.32% | 60.15% | 0.5350 |
| **Set 6: Full Regularized (18 feats)** | 18 | Elastic Net Logistic Reg. | 0.7520 | 0.3865 | 0.1132 | 0.1271 | 1.0488 | +0.0967 | 0.0090 | 74.32% | 60.39% | 0.5361 |

### 3.3 Methodological Synthesis on Cholesterol Analysis
1. **Incremental Predictive Value (Discrimination and Brier Score)**:
   - **Discrimination Trend (Not Statistically Significant)**: Adding fractionated lipids to the canonical 14 features produced a modest numerical increase in test discrimination ($\Delta \text{ROC-AUC} = +0.0047$, from $0.7474$ to $0.7520$) and precision-recall ($\Delta \text{PR-AUC} = +0.0088$, from $0.3784$ to $0.3872$). In paired non-parametric bootstrap hypothesis testing ($B=2,000$), this discrimination gain did **not** achieve statistical significance ($p = 0.065$, $95\%$ CI: $[-0.0015, +0.0111]$). It must therefore be reported strictly as a modest numerical trend, and no claim of statistically significant improvement in overall discrimination is made.
   - **Brier Score Improvement (Statistically Significant)**: In paired bootstrap testing ($B=2,000$), the reduction in Brier score ($\Delta \text{Brier} = -0.0008$, from $0.1140$ to $0.1132$; Brier Skill Score from $12.13\%$ to $12.72\%$) **was statistically significant** ($p = 0.022$, $95\%$ CI: $[-0.0015, -0.0001]$). Because the Brier score is a composite proper scoring rule capturing overall probabilistic accuracy rather than calibration alone, this statistically significant Brier score improvement does not by itself prove a statistically significant calibration improvement.
2. **Clinical Sensitivity**: At the training-selected classification threshold ($\tau = 0.130$), test sensitivity rose from $70.27\%$ to $74.32\%$, correctly identifying 3 additional high-risk individuals without substantial loss of specificity ($62.35\% \to 60.39\%$).
3. **Collinearity vs. Redundancy**: Sets 2, 3, 4, 5, and 6 performed nearly identically (ROC-AUC between $0.7518$ and $0.7523$). When using regularized estimation (Elastic Net), collinear derived ratios (Total/HDL, Non-HDL) do not destabilize coefficients but offer no additional discrimination beyond direct inclusion of measured HDL and LDL. Set 2 was therefore adopted as the primary lipid-enhanced standard.

---

## 4. Multi-Disease Prognostic Performance

All six candidate disease models were developed using Set 2 features with Platt calibration and training-selected classification thresholds. Evaluated on the held-out test cohort:

| Disease Outcome | Cohort Description | Test $N$ (Events) | Test Prev. | Research Threshold ($\tau^*$) | Test ROC-AUC | Test PR-AUC | Test Brier | Test Sens. | Test Spec. | Test F2 |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Overall CVD (Lipid-Enhanced)** | Composite cardiovascular disease | 483 (74) | 15.32% | 0.130 | **0.7520** | **0.3872** | 0.1132 | 74.32% | 60.39% | 0.5361 |
| **Coronary Heart Disease (`ANYCHD`)** | Angina, acute MI, or fatal CHD | 482 (76) | 15.77% | 0.115 | **0.6793** | **0.3067** | 0.1252 | 77.63% | 41.87% | 0.4925 |
| **Stroke (`STROKE`)** | Ischemic, hemorrhagic, or TIA | 501 (33) | 6.59% | 0.070 | **0.7438** | **0.2191** | 0.0563 | 63.64% | 73.50% | 0.3791 |
| **Hospitalized Acute MI (`HOSPMI`)** | Hospitalized enzyme/ECG-verified MI | 492 (29) | 5.89% | 0.055 | **0.8262** | **0.1754** | 0.0519 | 82.76% | 62.63% | 0.3834 |
| **Fatal CHD / Hard MI (`MI_FCHD`)** | Fatal coronary event or acute MI | 508 (48) | 9.45% | 0.090 | **0.7427** | **0.2338** | 0.0798 | 68.75% | 60.87% | 0.4074 |
| **Angina Pectoris (`ANGINA`)** | Incident exertional chest pain | 473 (42) | 8.88% | 0.075 | **0.6282** | **0.1200** | 0.0801 | 78.57% | 39.68% | 0.3579 |
| **Incident Hypertension (`HYPERTEN`)** | New chronic high BP (normotensive cohort) | 224 (79) | 35.27% | 0.155 | **0.7886** | **0.6642** | 0.1766 | 97.47% | 26.21% | 0.7700 |

### 4.1 Outcome-Specific Clinical Nuances
- **Hospitalized Acute MI (`HOSPMI`)**: Exhibits the highest discrimination (ROC-AUC $0.8262$). Clinical hemodynamic variables (SysBP, DiaBP, smoking, age) strongly differentiate acute plaque rupture candidates.
- **Incident Hypertension (`HYPERTEN`)**: Exhibits excellent discrimination (ROC-AUC $0.7886$) and high precision-recall (PR-AUC $0.6642$). The training cohort strictly excluded all participants with baseline hypertension ($N=1,955$ excluded; $N=1,118$ eligible, 392 events). Consequently, the model evaluates transition from normotension to hypertension exclusively. When evaluated for individuals outside this eligibility definition (`PREVHYP = 1` or `BPMEDS = 1`), an eligibility gate in `src/phase_6_multidisease_predictor.py` and `app.py` suppresses quantitative predictions, returns an explicit `ineligible` status, displays `"Not Applicable — Pre-existing hypertension reported"`, and suppresses probability and event decision badges.
- **Angina Pectoris (`ANGINA`)**: Demonstrates lower discrimination (ROC-AUC $0.6282$), consistent with cardiovascular literature where exertional chest pain is subjectively reported and influenced by symptom perception.
- **Competing Risks**: For non-fatal endpoints (e.g. `STROKE`, `ANGINA`, `HOSPMI`), fatal coronary events and all-cause mortality act as competing risks in long-term observational follow-up. While handled here via landmark exclusion, cause-specific hazards and subdistribution modeling remain future research priorities.

---

## 5. Streamlit Interface Implementation & Verification

The patient-facing Streamlit application (`app.py`) was connected to the Phase 6 inference engine (`src/phase_6_multidisease_predictor.py`):
1. **Four Organized Input Sections**:
   - `1. Basic Information`: Age, Sex, Education Level.
   - `2. Blood Pressure & Hemodynamics`: Systolic BP, Diastolic BP, BP Medication, History of High Blood Pressure (`PREVHYP`).
   - `3. Cholesterol & Lipid Profile`: Total Cholesterol, optional checkbox for detailed HDL/LDL measurements, derived Non-HDL and Total/HDL Ratio.
   - `4. Lifestyle & Health Measurements`: Smoking status, Cigarettes/Day, BMI, Heart Rate, Diabetes, Glucose.
2. **Simplified, Standardized Results Presentation**:
   - Single display of 10-Year Prediction Results (duplicate metrics removed).
   - Eight distinct cards: Card 1 (Standard CVD), Card 1B (Lipid-Enhanced CVD), and Cards 2–7 (ANYCHD, STROKE, HOSPMI, MI_FCHD, ANGINA, HYPERTEN).
   - Each card displays disease title, subtitle, predicted probability percentage with float probability, research model classification threshold, and decision badge (`Event Predicted` / `No Event Predicted`).
   - For Card 7 (Hypertension): When `PREVHYP = 1` or `BPMEDS = 1`, displays `"Not Applicable — Pre-existing hypertension reported"`, suppressing quantitative probabilities and Event/No Event badges to adhere strictly to the audited normotensive training cohort eligibility.
   - When lipids are omitted: Cards 1B–7 gracefully display `Not available (lipids not provided)` without fabricating dummy probabilities.
3. **Automated Testing Suite**:
   - 26/26 Phase 6 interface and model tests pass in `tests/test_phase_6_interface.py` and `tests/test_phase_6_models.py`.
   - 162/163 total project tests pass across the entire repository.

---

## 6. Artifact Integrity, Final Inventory & Safeguards

| Integrity Item | Status | Details |
|---|---|---|
| **Audited Phase 5 Historical Artifacts (SHA-256)** | **9 of 10 Matched** | 9 of 10 audited historical Phase 5A–5E model and calibration artifacts match their expected SHA-256 hashes; no Phase 5 artifacts were modified during Phase 6. |
| **Random Forest Baseline Binary** | **Mismatched (Unresolved Issue)** | `models/random_forest_standard_bp_baseline.joblib` current SHA-256 (`7fc6ecc6b0382147adef68c6f00a310618750b6b5e4077fba948429041e20c45`) differs from the expected historical hash (`4c92bd55e24f43c12c9c73dde7c097ba1e4b7693a9f128e40d00275138a93186`) and remains documented as an unresolved issue. |
| **Phase 6 Model Bundles (`models/phase6_*.joblib`)** | **Present; historical unchanged status not independently verified** | All 7 bundles are present on disk with recorded closure SHA-256 digests (no earlier Stage 2 evaluation digests existed for independent comparison): `phase6_cvd_lipid_enhanced.joblib` (`d4c3af5683bad025d14ff0a10e73602e1f70ebf4eec200400fc070f216697747`), `phase6_anychd_model.joblib` (`5bc5d25ce6f48b354784e23ab2b4847e9ade77836096a84e85745a8d0bbc63ef`), `phase6_stroke_model.joblib` (`e9f68071e42cde22b31e5ae0de27a545ce84124530fdebf98e95d306fa70e61e`), `phase6_hospmi_model.joblib` (`a880ae193768ef8ed7738946156d9ce525e85a4431d8d1c8ea5c34faa1f54965`), `phase6_mi_fchd_model.joblib` (`0a83b19dbec63ebd64f33053398161ec2cdb656eed4c668cf5076fdcb8f4f9cb`), `phase6_angina_model.joblib` (`565aa9d3f30e55a3c99636184961c4fa5b08e3e9bcb13f66c3b439b3aac0c343`), `phase6_hyperten_model.joblib` (`dffe4d859c8919600f11eaaa0f20387211bbb67041e6e0e634fee322ef3ac99f`). |
| **Stage 2 Reports & UI Screenshots** | **Verified Present** | `reports/phase_6_stage_2_model_development.md`, `reports/phase_6_lipid_cvd_benchmark.csv`, `reports/phase_6_multidisease_models.csv`, and 4 UI screenshots (`reports/figures/cardiox_stage2_complete_ui.png`, `cards_4_to_7_final.png`, `cardiox_stage2_results_cards.png`, `cardiox_redesigned_ui.png`). |
| **Final Test Suite Record** | **26/26 Phase 6; 162/163 Repo** | 26/26 Phase 6 tests passed; 162/163 repository tests passed, with 1 expected failure (`test_historical_model_sha256_integrity`). |

1. **Mandatory Research Disclaimer**: CARDIO-X is an academic research prototype developed on historical Framingham Heart Study data. It does not provide medical advice, diagnosis, or clinical treatment recommendations. No claim of external clinical validation or readiness is made.
