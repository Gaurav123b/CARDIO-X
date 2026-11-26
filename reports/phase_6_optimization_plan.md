# CARDIO-X Phase 6: Model Improvement & Multi-Disease Optimization Blueprint (Revised)

**Project:** CARDIO-X — Advanced Multi-Disease Prediction System with Enhanced Cholesterol Analysis  
**Primary Dataset:** Framingham Heart Study Long-Term Cohort (`data/FraminghamDataset.csv`, $N = 11{,}627$, $4{,}434$ unique participants)  
**Baseline Reference:** Phase 5A–5F Established Research Benchmark  
**Phase:** Phase 6 — Technical Optimization Blueprint (Stage 1 Gate)  
**Author:** Senior Machine Learning Engineer, Python Developer, and Research Software Engineer  
**Date:** November 2026  
**Status:** **REVISED PROPOSAL — AWAITING EXPLICIT USER APPROVAL BEFORE STAGE 2**  

---

## 1. Executive Summary & Architecture Overview

Phase 6 expands CARDIO-X from a single-disease 10-year Cardiovascular Disease (CVD) prediction model into a multi-disease prognostic system incorporating supplementary lipid fractionation biomarkers (HDL, LDL, Non-HDL, and Cholesterol/HDL ratio).

### Core Methodological Pillars:
1. **Preservation of Phase 5 Baseline:** Phase 5 models, splits, calibration curves, ensembles, and test results are immutable scientific baselines. All Phase 6 artifacts will reside in dedicated `models/phase6_*.joblib` and `reports/phase_6_*.csv` files.
2. **Dual-Cohort Strategy:**
   - **Cohort A (Period 1 Baseline, $T_{\text{index}} = 0$):** Canonical 14-feature models for all candidate diseases, serving patients who present with standard clinical records without fractionated lipids.
   - **Cohort B (Period 3 Landmark, $T_{\text{index}} \approx 4{,}354\text{ days}$):** Direct head-to-head comparison between standard 14-feature models and lipid-enhanced feature combinations on identical participants ($N = 2{,}414$ evaluable lipid-measured participants for CVD).
3. **Period 3 Landmark Follow-up Validity:** Maximum post-index follow-up in the dataset is $13.74$ years (median $12.0$ years), proving that 10-year post-index prediction is methodologically sound and evaluable.
4. **Structured Feature Sets:** Collinear lipid variables are evaluated in five structured, biologically justified combinations (Sets 2–6) rather than pooled indiscriminately.
5. **Disease-Specific Eligibility Screening:** In primary prevention, prior disease history is strictly an **exclusion gate** (cohort eligibility), never an internal regression predictor.
6. **No Unsupported Clinical Claims:** All predictions will report exact numerical probabilities, training-derived decision thresholds, and research-only binary classifications ("Disease" vs. "No Disease"). The subjective term "High Risk / Clinical Attention Recommended" is eliminated.

---

## 2. Cohort Derivation & Competing Risk Protocol

### 2.1 Cohort A: Period 1 Baseline Wave ($T_{\text{index}} = 0$)
- **Baseline Sample:** All $N = 4{,}434$ participants at Examination 1.
- **Disease-Specific Prevalent Exclusions:** Exclude any participant with pre-existing disease at baseline (`PREV* == 1` or event at $TIME \le 0$).
- **Follow-up Window:** 10 tropical years ($3{,}652.5$ days).
- **Incident Event ($Y = 1$):** Event occurred strictly after baseline and within 10 years ($0 < TIME \le 3652.5$).
- **Confirmed Non-Event ($Y = 0$):** Followed $\ge 10$ years without the event ($TIME \ge 3652.5$ and $EVENT == 0$), or event occurred after 10 years ($TIME > 3652.5$).
- **Indeterminate / Competing Death Exclusion:** Participants without the disease censored before 10 years ($TIME < 3652.5$ and $EVENT == 0$) are excluded. For non-fatal outcomes, competing deaths ($\text{DEATH} == 1$) are explicitly documented.

### 2.2 Cohort B: Period 3 Landmark Wave ($T_{\text{index}} = \text{TIME}$ at Exam 3)
- **Landmark Sample:** All $N = 3{,}263$ participants attending Examination 3.
- **Lipid-Complete Benchmark:** $N = 3{,}026$ participants with complete `TOTCHOL`, `HDLC`, and `LDLC`.
- **Prevalent Exclusions at Landmark:** Any participant who experienced the target disease on or before Exam 3 ($\text{TIME\_EVENT} \le T_{\text{index}}$) or who has `PREV* == 1` at Exam 3 is excluded.
- **Post-Index Follow-up:** $\Delta t = \text{TIME\_EVENT} - T_{\text{index}}$.
  - Maximum $\Delta t = 5{,}018.0$ days ($13.74$ years); Median $\Delta t = 4{,}376.0$ days ($11.98$ years).
- **Incident Event ($Y = 1$):** Event occurred post-index within 10 years ($0 < \Delta t \le 3652.5$).
- **Confirmed Non-Event ($Y = 0$):** Followed $\ge 10$ years post-index without the event ($\Delta t \ge 3652.5$ and $EVENT == 0$), or event occurred after 10 years ($\Delta t > 3652.5$).
- **Indeterminate / Competing Death Handling:** Participants without the disease censored before 10 years ($\Delta t < 3652.5$ and $EVENT == 0$) are excluded from binary classification. Competing deaths ($\text{DEATH} == 1$) are explicitly cataloged (accounting for $98.7\%$ of all censored cases).

---

## 3. Candidate Feature Sets & Collinearity Strategy

To address the high collinearity between Total Cholesterol, LDL, and Non-HDL ($r > 0.90$), we evaluate six candidate feature sets:

```
+---------------------------------------------------------------------------------------------------+
| Feature Set 1: Primary Clinical Baseline (14 features)                                            |
| [AGE, SEX, CURSMOKE, CIGPDAY, educ, BPMEDS, PREVHYP, HEARTRTE, TOTCHOL, BMI, DIABETES, GLUCOSE,  |
|  SYSBP, DIABP]                                                                                    |
+---------------------------------------------------------------------------------------------------+
                                                  |
           +--------------------------------------+--------------------------------------+
           |                                      |                                      |
+-----------------------+              +-----------------------+              +-----------------------+
| Feature Set 2:        |              | Feature Set 3:        |              | Feature Set 4:        |
| Standard Lipid Panel  |              | Atherogenic Non-HDL   |              | Atherogenic Ratio     |
| (16 features)         |              | (16 features)         |              | (16 features)         |
| Set 1 + HDLC + LDLC   |              | Set 1 + HDLC + NON_HDL|              | Set 1 + HDLC + RATIO  |
+-----------------------+              +-----------------------+              +-----------------------+
           |                                      |                                      |
           +--------------------------------------+--------------------------------------+
                                                  |
           +--------------------------------------+--------------------------------------+
           |                                                                             |
+---------------------------------------+                             +---------------------------------------+
| Feature Set 5:                        |                             | Feature Set 6:                        |
| Orthogonal Compartment (15 features)  |                             | Full Regularized Panel (18 features)  |
| Set 1 (w/o TOTCHOL) + HDLC + NON_HDL  |                             | Set 1 + HDLC + LDLC + NON_HDL + RATIO |
+---------------------------------------+                             +---------------------------------------+
```

### Preprocessing & Missingness Encapsulation:
- In both cohorts, missing predictor values are imputed using Scikit-Learn `SimpleImputer(strategy='median')` fit **strictly on training folds** ($D_{\text{train}}$).
- Numerical features are scaled using `RobustScaler()` (or `StandardScaler()`) fit strictly on $D_{\text{train}}$.
- Categorical features are encoded using `OneHotEncoder(drop='first', sparse_output=False)`.

---

## 4. Modeling Families & Training Protocol

For each disease outcome and feature combination, four core model families will be systematically developed and tuned strictly on $D_{\text{train}}$ using 5-fold Stratified Cross-Validation:

1. **Regularized Logistic Regression (Elastic Net):**
   - Ideal for linear interpretability with collinear lipid predictors.
   - Grid search over inverse regularization $C \in [0.01, 10.0]$ and L1-ratio $l_1 \in [0.1, 0.5, 0.7, 0.9]$.
2. **Random Forest Classifier:**
   - Captures non-linear metabolic interactions (e.g., Glucose $\times$ BMI $\times$ Age).
   - Tuning: `n_estimators` $\in [100, 300]$, `max_depth` $\in [4, 8, 12]$, `min_samples_split` $\in [5, 10]$.
3. **Extreme Gradient Boosting (XGBoost):**
   - State-of-the-art gradient boosted decision trees with native regularization.
   - Tuning: `max_depth` $\in [3, 5]$, `learning_rate` $\in [0.03, 0.1]$, `colsample_bytree` $\in [0.7, 1.0]$, `scale_pos_weight` tuned to prevalence.
4. **Ensemble Models:**
   - Out-of-fold cross-fitted weighted averaging and logistic stacking meta-models.

### Post-Processing: Probability Calibration & Threshold Optimization:
- **Platt Scaling (Sigmoid Calibrator):** Fitted using out-of-fold cross-fitting on $D_{\text{train}}$.
- **Empirical Decision Threshold Selection:** Chosen strictly on $D_{\text{train}}$ out-of-fold predictions to optimize the $F_2$-score (prioritizing event recall while controlling precision) and clinical net benefit at $p_t = 0.10$. Default $0.50$ thresholds are strictly forbidden for imbalanced outcomes.

---

## 5. Statistical Evaluation & Comparison Protocol

Model performance will be evaluated on the locked held-out test set ($D_{\text{test}}$) using a comprehensive, multi-dimensional evaluation battery:

### 5.1 Discrimination:
- **ROC-AUC:** Area under the Receiver Operating Characteristic curve.
- **PR-AUC:** Precision-Recall AUC (critical for low-prevalence outcomes such as Stroke).
- **Paired DeLong Test:** Formal hypothesis testing for the difference in ROC-AUC ($\Delta\text{ROC-AUC}$) between Baseline Model (Set 1) and Enhanced Models (Sets 2–6) on identical test participants.
- **Bootstrap 95% Confidence Intervals:** 2,000 stratified bootstrap replicates for both ROC-AUC and PR-AUC.

### 5.2 Calibration:
- **Brier Score & Brier Skill Score (BSS):** Mean squared probability error relative to incidence climatology.
- **Calibration Intercept (CITL):** Target $= 0.0$ (measures systematic over- or under-prediction).
- **Calibration Slope:** Target $= 1.0$ (measures prediction spread and overconfidence).
- **Expected Calibration Error (ECE):** 10-bin adaptive ECE.

### 5.3 Clinical Decision Utility:
- **Decision Curve Analysis (DCA):** Net Benefit across clinical threshold probabilities $p_t \in [0.05, 0.30]$:
  $$\text{Net Benefit} = \frac{\text{True Positives}}{N} - \frac{\text{False Positives}}{N} \left( \frac{p_t}{1 - p_t} \right)$$
- Comparison against Treat-All and Treat-None strategies.

---

## 6. Prediction Interface & UI Design Architecture

### 6.1 Screening & Eligibility Gate
Prior disease questions serve exclusively as a **clinical eligibility check**:
- If a patient has pre-existing cardiovascular disease, stroke, or angina, the system blocks execution of primary-prevention models and displays:
  > **Cohort Ineligibility Notice:**  
  > *This patient has established cardiovascular disease. CARDIO-X primary prevention models are calibrated exclusively for individuals free of baseline CVD. Secondary prevention management is recommended.*

### 6.2 Output Structure
- **Target Disease Selector:** Choose among CVD, Coronary Heart Disease, Myocardial Infarction, Angina, Stroke, Hypertension, or All-Cause Mortality.
- **Numerical Predicted Probability:** Exact percentage (e.g., `14.2%`).
- **Validated Decision Threshold:** Displaying the training-derived cutoff (e.g., `Threshold = 0.098`).
- **Research-Only Binary Outcome:** Displaying `Disease` or `No Disease` (or `Incident Event Predicted` vs. `No Incident Event Predicted`).
- **Lipid Comparison Module:** When HDL and LDL are provided, displays side-by-side:
  - Standard Clinical Risk: `13.8%`
  - Lipid-Enhanced Risk: `15.1%`
  - Delta ($\Delta$): `+1.3%`
  - Model indicator disclosing whether lipid parameters were incorporated.
- **Academic Disclaimer:** Displayed prominently on all views.

---

## 7. Approval Gate Sign-Off Protocol

Following user review and formal approval of this blueprint and the Stage 1 audit report:
- **Stage 2 (Model Development):** Will implement `src/phase_6_multidisease_data.py` and `src/phase_6_models.py`.
- **Stage 3 (Evaluation):** Will evaluate models on locked $D_{\text{test}}$, running paired DeLong tests and DCA.
- **Stage 4 (UI Integration):** Will upgrade `app.py` with multi-disease tabs and eligibility screening.
- **Stage 5 (Verification):** Will run the comprehensive test suite and verify bitwise SHA-256 preservation of all Phase 5 artifacts.
