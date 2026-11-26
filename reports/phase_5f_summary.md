# CARDIO-X — Phase 5 Consolidated Summary Report
## Synthesis of Phases 5A–5E and Phase 5F Individual Patient Prediction Architecture

**Project:** CARDIO-X — 10-Year Incident Cardiovascular Disease Risk Prediction  
**Dataset:** Framingham Heart Study Primary-Prevention Cohort  
**Consolidation Date:** November 2026  
**Status:** Completed & Empirically Verified  

---

## 1. Executive Summary

This report establishes the consolidated scientific and engineering baseline of CARDIO-X across all completed research phases (5A through 5E) and specifies the design, implementation, and verification of Phase 5F (Individual Patient Prediction Module & Interface).

Across Phases 5A through 5E, four primary machine-learning model families and three ensemble architectures were developed, evaluated, calibrated, and audited under strict leakage-free protocols. Phase 5F connects these serialized model artifacts to an interactive, user-facing prediction interface, enabling clinicians and researchers to input individual patient profiles and generate reproducible 10-year incident cardiovascular disease (CVD) risk estimates without modifying historical model weights or compromising prior audit baselines.

---

## 2. Established Project Baseline Cohort & Data Partition

Across all phases, the evaluable primary-prevention cohort and stratified train/test split remain strictly identical, immutable, and preserved:

### 2.1 Cohort Derivation Protocol (Framingham Heart Study)
- **Baseline Examination Records ($PERIOD = 1$):** $N = 4{,}434$ participants.
- **Exclusion of Pre-Existing CVD at Baseline:** $N = 219$ participants with prior coronary heart disease (`PREVCHD`), angina pectoris (`PREVAP`), myocardial infarction (`PREVMI`), or stroke (`PREVSTRK`).
- **Exclusion of Indeterminate Follow-Up Censoring:** $N = 232$ participants whose follow-up ceased prior to 10 years without a confirmed CVD event ($N = 216$ non-CVD competing deaths; $N = 16$ loss-to-follow-up).
- **Evaluable Primary-Prevention Cohort:** **$N = 3{,}983$ participants**
  - Confirmed 10-Year Positive Events ($Y = 1$): **$369$ participants** ($9.2644\%$)
  - Confirmed 10-Year Event-Free Controls ($Y = 0$): **$3{,}614$ participants** ($90.7356\%$)

### 2.2 Stratified Partitioning Protocol
- **Stratification:** Fixed seed `random_state=42`, $80:20$ stratified split on binary 10-year outcome $Y$:
  - **Training Partition ($D_{\text{train}}$):** **$N = 3{,}186$ participants** ($295$ incident events, prevalence $9.2593\%$; $2{,}891$ non-events).
  - **Held-Out Test Partition ($D_{\text{test}}$):** **$N = 797$ participants** ($74$ incident events, prevalence $9.2848\%$; $723$ non-events).
  - **Participant Isolation:** $\text{Index}(D_{\text{train}}) \cap \text{Index}(D_{\text{test}}) = \emptyset$ ($0$ participants overlap).

### 2.3 The Canonical 14-Feature `standard_bp` Configuration
All models in Phase 5 rely on the standard blood pressure feature configuration (`standard_bp`), consisting of 14 baseline clinical risk variables:
1. `AGE`: Participant age at baseline (years, continuous, range $32 - 70$).
2. `SEX`: Biological sex (binary indicator: $0 = \text{Female}$, $1 = \text{Male}$).
3. `CURSMOKE`: Current cigarette smoking status (binary indicator: $0 = \text{No}$, $1 = \text{Yes}$).
4. `CIGPDAY`: Number of cigarettes smoked per day (continuous, range $0 - 70$).
5. `educ`: Educational attainment level (ordinal: $1 = \text{Some High School}$, $2 = \text{High School Grad/GED}$, $3 = \text{Some College/Vocational}$, $4 = \text{College Degree+}$).
6. `BPMEDS`: Use of anti-hypertensive medication at baseline (binary indicator: $0 = \text{No}$, $1 = \text{Yes}$).
7. `PREVHYP`: Pre-existing hypertension status (binary indicator: $0 = \text{No}$, $1 = \text{Yes}$).
8. `HEARTRTE`: Resting ventricular heart rate (continuous, beats/minute, range $44 - 143$).
9. `TOTCHOL`: Serum total cholesterol (continuous, mg/dL, range $113 - 696$).
10. `BMI`: Body mass index (continuous, $\text{kg/m}^2$, range $15.54 - 56.80$).
11. `DIABETES`: Diabetic status at baseline (binary indicator: $0 = \text{No}$, $1 = \text{Yes}$).
12. `GLUCOSE`: Casual/fasting blood glucose level (continuous, mg/dL, range $40 - 394$).
13. `SYSBP`: Systolic blood pressure (continuous, mmHg, range $83.5 - 295.0$).
14. `DIABP`: Diastolic blood pressure (continuous, mmHg, range $50.0 - 142.5$).

---

## 3. Consolidated Synthesis of Completed Phases (5A–5E)

### 3.1 Phase 5A — Logistic Regression (Standard BP Baseline)
- **Model Architecture:** Scikit-Learn `Pipeline` with `preprocessor` (`ColumnTransformer`: median imputation + standard scaling for continuous features; most-frequent imputation for categoricals) and `LogisticRegression(class_weight='balanced', solver='lbfgs', max_iter=1000)`.
- **Saved Model Artifact:** [`models/logistic_regression_baseline.joblib`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/models/logistic_regression_baseline.joblib) ($4{,}042$ B, SHA-256: `9fd0d61365c85447093aa023deac3cb6c2d9bc58304eeab4311d3f0c2212f097`).
- **Reported Test Metrics ($N = 797$, $74$ events):**
  - Discrimination: $\text{ROC-AUC} = \mathbf{0.7648}$, $\text{PR-AUC} = \mathbf{0.2424}$.
  - At Default Threshold ($0.50$): Accuracy $= 0.6888$, Sensitivity $= 0.7027$ ($52/74$), Specificity $= 0.6874$ ($497/723$), $\text{PPV} = 0.1871$, $\text{NPV} = 0.9576$, $F_1 = 0.2955$.
  - Calibration: Brier Score $= \mathbf{0.1955}$ (severely degraded by class-weight loss equalization; raw mean predicted risk $\sim 39.7\%$).

### 3.2 Phase 5B — Random Forest (Standard BP Benchmark)
- **Model Architecture:** Scikit-Learn `Pipeline` with median/mode preprocessing and `RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_split=10, min_samples_leaf=4, class_weight='balanced_subsample', random_state=42)`.
- **Saved Model Artifact:** [`models/random_forest_standard_bp_baseline.joblib`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/models/random_forest_standard_bp_baseline.joblib) ($11{,}290{,}155$ B, SHA-256: `4c92bd55e24f43c12c9c73dde7c097ba1e4b7693a9f128e40d00275138a93186`).
- **Reported Test Metrics ($N = 797$, $74$ events):**
  - Discrimination: $\text{ROC-AUC} = \mathbf{0.7350}$, $\text{PR-AUC} = \mathbf{0.2428}$.
  - At Default Threshold ($0.50$): Accuracy $= 0.9109$, Sensitivity $= 0.0405$ ($3/74$), Specificity $= 1.0000$ ($723/723$), $\text{PPV} = 1.0000$, $\text{NPV} = 0.9106$.
  - Calibration: Brier Score $= \mathbf{0.0793}$, Calibration Slope $= \mathbf{0.7204}$ ($95\%\text{ CI: } [0.4843, 0.9566]$), showing characteristic ensemble overconfidence in extreme tails.

### 3.3 Phase 5C — XGBoost Classifier
- **Model Architecture:** Scikit-Learn `Pipeline` with unweighted empirical loss and tuned hyperparameters (`max_depth=3`, `learning_rate=0.03`, `n_estimators=150`, `subsample=0.8`, `colsample_bytree=0.8`, `gamma=1.0`, `min_child_weight=5`, `reg_alpha=0.5`, `reg_lambda=2.0`).
- **Saved Model Artifact:** [`models/xgboost_baseline.joblib`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/models/xgboost_baseline.joblib) ($179{,}480$ B, SHA-256: `40eee710314422dc59a7c62077d482c36c48d52edd444f0bd90900dca7e5e36d`).
- **Reported Test Metrics ($N = 797$, $74$ events):**
  - Discrimination: $\text{ROC-AUC} = \mathbf{0.7708}$, $\text{PR-AUC} = \mathbf{0.2357}$.
  - At Optimal Screening Threshold ($0.10$): Sensitivity $= 0.7162$ ($53/74$), Specificity $= 0.7123$ ($515/723$), $\text{PPV} = 0.2031$, $F_2 = 0.4758$.
  - Calibration: Brier Score $= \mathbf{0.0779}$, $\text{CITL} = -0.0164$, Calibration Slope $= \mathbf{0.9533}$ ($95\%\text{ CI: } [0.6958, 1.2108]$), $\text{ECE} = 0.0161$.

### 3.4 Phase 5D — Elastic Net Logistic Regression
- **Model Architecture:** Scikit-Learn `Pipeline` with Standard BP preprocessing and `SGDClassifier(loss='log_loss', penalty='elasticnet', alpha=1/(C*n), l1_ratio=0.7)` parameterized as $C = 0.1$, $l_1\text{-ratio} = 0.70$.
- **Saved Model Artifact:** [`models/elastic_net_logistic_regression.joblib`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/models/elastic_net_logistic_regression.joblib) ($4{,}522$ B, SHA-256: `ba9d04a9c4a2a6cebf7219b8587a2991efe02a1e163543dcb339aeac2b2d00d1`).
- **Reported Test Metrics ($N = 797$, $74$ events):**
  - Discrimination: $\text{ROC-AUC} = \mathbf{0.7678}$, $\text{PR-AUC} = \mathbf{0.2414}$.
  - At Optimal Screening Threshold ($0.10$): Sensitivity $= 0.7027$ ($52/74$), Specificity $= 0.6999$ ($506/723$), $\text{PPV} = 0.1933$, $F_2 = 0.4602$.
  - Calibration: Brier Score $= \mathbf{0.0782}$, $\text{CITL} = -0.0192$, Calibration Slope $= \mathbf{0.8988}$ ($95\%\text{ CI: } [0.6504, 1.1471]$), $\text{ECE} = 0.0100$.

### 3.5 Phase 5E — Calibration, Ensembling & Decision Curve Analysis
- **Probability Recalibration:**
  - Parametric Platt scaling eliminated class-weight inflation for Logistic Regression: Brier score reduced from `0.1955` to **`0.0780`**, CITL shifted from `-2.3149` to **`-0.0089`**, and ECE plummeted from `0.3042` to **`0.0105`**.
  - For Random Forest, Platt scaling improved the slope from `0.7204` to **`0.8720`** ($95\%\text{ CI: } [0.5868, 1.1572]$).
- **Ensemble Modeling (Fitted on Cross-Fitted Outer-OOF Predictions):**
  - **Simple Average Ensemble:** Test $\text{ROC-AUC} = \mathbf{0.7685}$, Brier Score $= \mathbf{0.0774}$, Calibration Slope $\beta = \mathbf{0.9853}$ ($95\%\text{ CI: } [0.7164, 1.2543]$).
  - **Weighted Average Ensemble:** Test $\text{ROC-AUC} = \mathbf{0.7730}$, Brier Score $= \mathbf{0.0777}$, Calibration Slope $\beta = \mathbf{0.9362}$ ($95\%\text{ CI: } [0.6828, 1.1896]$). Learned weights on cross-fitted outer-OOF: Elastic Net $59.93\%$, XGBoost $38.65\%$, Random Forest $1.41\%$, Logistic Regression $0.00\%$.
  - **Stacking Meta-Model (L2 Logistic Regression):** Test $\text{ROC-AUC} = \mathbf{0.7715}$, Brier Score $= \mathbf{0.0780}$, Calibration Slope $\beta = \mathbf{0.8718}$ ($95\%\text{ CI: } [0.6309, 1.1128]$). Meta-coefficients: Intercept $+0.1226$, LR $-0.2101$, RF $+0.1589$, XGB $+0.2343$, EN $+0.8736$.
- **Decision Curve Analysis (36-Threshold Evaluation Grid):**
  - Across the primary prevention clinical decision window ($p_t \in [0.05, 0.20]$), all calibrated models and ensembles provided positive Net Benefit strictly superior to both "Treat All" and "Treat None" reference strategies.
  - At $p_t = 0.10$, Net Benefit was $+0.0375$ (XGBoost Platt), $+0.0357$ (Elastic Net Platt), and $+0.0349$ (Weighted Ensemble), compared to Treat-All ($-0.0079$) and Treat-None ($0.0000$).
- **Multiplicity & Permutation Testing:** Under omnibus 18-hypothesis Holm adjustment, no model is statistically significantly superior to Elastic Net or XGBoost ($p_{\text{adj}} = 1.000$).

---

## 4. Master Consolidated Performance Benchmark Table (Test Cohort $N = 797$)

The table below consolidates the verified test-set evaluations across all models and ensembles evaluated in Phases 5A–5E:

| Model / Ensemble Configuration | Calibration Method | Test ROC-AUC ($95\%\text{ CI}$) | Test PR-AUC | Test Brier Score | Brier Skill Score | CITL ($95\%\text{ CI}$) | Calibration Slope ($95\%\text{ CI}$) | Expected Calibration Error (ECE) | Net Benefit at $p_t=0.10$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (5A)** | Raw | `0.7648` (`0.7131`, `0.8150`) | `0.2424` | `0.1955` | `-132.09%` | `-2.3149` (`-2.5724`, `-2.0574`) | `0.7998` (`0.5799`, `1.0197`) | `0.3042` | $+0.0349$ |
| **Random Forest (5B)** | Raw | `0.7350` (`0.6786`, `0.7884`) | `0.2428` | `0.0793` | `+5.80%` | `+0.0251` (`-0.2291`, `+0.2793`) | `0.7204` (`0.4843`, `0.9566`) | `0.0256` | $+0.0284$ |
| **XGBoost (5C)** | Raw | `0.7708` (`0.7195`, `0.8226`) | `0.2357` | `0.0779` | `+7.55%` | `-0.0164` (`-0.2688`, `+0.2360`) | `0.9533` (`0.6958`, `1.2108`) | `0.0161` | $+0.0375$ |
| **Elastic Net (5D)** | Raw | `0.7678` (`0.7098`, `0.8196`) | `0.2414` | `0.0782` | `+7.21%` | `-0.0192` (`-0.2728`, `+0.2344`) | `0.8988` (`0.6504`, `1.1471`) | `0.0100` | $+0.0357$ |
| **Logistic Regression** | Platt | `0.7648` (`0.7131`, `0.8150`) | `0.2424` | `0.0780` | `+7.43%` | `-0.0089` (`-0.2623`, `+0.2445`) | `0.9077` (`0.6582`, `1.1571`) | `0.0105` | $+0.0349$ |
| **Random Forest** | Platt | `0.7350` (`0.6786`, `0.7884`) | `0.2428` | `0.0789` | `+6.37%` | `-0.0305` (`-0.2804`, `+0.2193`) | `0.8720` (`0.5868`, `1.1572`) | `0.0112` | $+0.0284$ |
| **XGBoost** | Platt | `0.7708` (`0.7195`, `0.8226`) | `0.2357` | `0.0780` | `+7.37%` | `-0.0365` (`-0.2899`, `+0.2168`) | `0.9223` (`0.6749`, `1.1697`) | `0.0108` | $+0.0375$ |
| **Elastic Net** | Platt | `0.7678` (`0.7098`, `0.8196`) | `0.2414` | `0.0782` | `+7.10%` | `-0.0171` (`-0.2715`, `+0.2372`) | `0.8747` (`0.6328`, `1.1165`) | `0.0137` | $+0.0357$ |
| **Simple Average Ensemble** | Platt-Base | `0.7685` (`0.7130`, `0.8185`) | `0.2412` | **`0.0774`** | **`+8.08%`** | `-0.0231` (`-0.2745`, `+0.2282`) | **`0.9853`** (`0.7164`, `1.2543`) | `0.0108` | $+0.0354$ |
| **Weighted Average Ensemble** | Platt-Base | **`0.7730`** (`0.7206`, `0.8243`) | `0.2405` | `0.0777` | `+7.76%` | `-0.0247` (`-0.2778`, `+0.2284`) | `0.9362` (`0.6828`, `1.1896`) | **`0.0093`** | $+0.0349$ |
| **Stacking Meta-Model** | Platt-Base | `0.7715` (`0.7196`, `0.8231`) | `0.2412` | `0.0780` | `+7.40%` | `-0.0166` (`-0.2712`, `+0.2380`) | `0.8718` (`0.6309`, `1.1128`) | `0.0137` | $+0.0353$ |

---

## 5. Phase 5F Architectural Design: Individual Patient Prediction

Phase 5F bridges the research models developed in Phases 5A–5E to a functional prediction interface:
1. **Core Module (`src/phase_5f_prediction.py`):** Encapsulates the `CardioXPredictor` engine, responsible for validating clinical input boundaries, assembling dataframes in the exact 14-variable canonical order, generating base-model probabilities, applying saved Platt/Isotonic calibrators, and computing ensemble predictions.
2. **Interactive User Interface (`app.py`):** A lightweight, local Streamlit web application providing clinical input forms, input validation feedback, real-time risk calculation, visual risk stratification badges, model selection toggles, and mandatory academic research disclaimers.
3. **Automated Testing Suite (`tests/test_phase_5f_prediction.py`):** Comprehensive functional tests verifying end-to-end inference, input validation error handling, monotonic clinical risk gradients, and bitwise preservation of historical model files and datasets.
