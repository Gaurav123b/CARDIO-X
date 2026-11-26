# CARDIO-X — Phase 5C: XGBoost Classifier Development & Verification Report

**Auditor / Engineer Role:** Senior Machine Learning Engineer, Python Developer, and Statistical Auditor  
**Project:** CARDIO-X (Cardiovascular Risk Prediction Research)  
**Status:** **PHASE 5C COMPLETE — READY FOR PHASE 5D**  
**Evaluation Cohort:** Primary-Prevention Framingham Heart Study Cohort ($N = 3,983$, $9.28\%$ Event Prevalence)  
**Date:** November 22, 2026  

---

## 1. Objective

Phase 5C focuses exclusively on developing, training, evaluating, and validating an **Extreme Gradient Boosted Decision Tree (XGBoost)** classifier for 10-year incident cardiovascular disease (CVD) risk prediction. The primary objective is to evaluate whether regularized gradient boosting provides improved discriminative ranking, probability calibration, and screening utility over the Phase 5A Logistic Regression baseline and the Phase 5B Random Forest baseline under an identical, controlled feature configuration (`standard_bp`, 14 features) and untouched test cohort ($N = 797$).

---

## 2. Dataset and Cohort Isolation

The established primary-prevention cohort from Phases 1–4 is strictly preserved:
- **Raw Source:** `data/FraminghamDataset.csv` (11,627 records across 4,434 participants).
- **Inclusion / Exclusion:**
  1. Baseline examination wave 1 records only (`PERIOD == 1`, $N = 4,434$).
  2. Baseline CVD exclusions: Pre-existing CHD, AP, MI, or Stroke ($N = 219$).
  3. Indeterminate follow-up exclusions: Censored or non-CVD death before 10 years ($N = 232$).
- **Evaluable Cohort:** Exactly **3,983** unique participants.
  - Confirmed 10-Year Positive Events ($Y = 1$): **369** ($9.26\%$).
  - Confirmed 10-Year Negative Controls ($Y = 0$): **3,614** ($90.74\%$).
- **Participant-Level Stratified 80/20 Partition (`random_state=42`):**
  - **Training Cohort:** **3,186** participants (295 positives, 2,891 negatives, $9.26\%$ prevalence).
  - **Held-Out Test Cohort:** **797** participants (74 positives, 723 negatives, $9.28\%$ prevalence).
  - **Participant Isolation:** Strict zero index overlap ($\text{Train} \cap \text{Test} = \emptyset$). No test data was accessed during preprocessing fitting, hyperparameter tuning, threshold selection, or probability calibration.

---

## 3. Feature Configuration & Fair Benchmark Setup

To ensure strict comparability with Phase 5A (Logistic Regression) and the Phase 5B feature-matched Random Forest benchmark, Phase 5C utilizes the **`standard_bp` (14 features)** configuration as its primary specification:

| Feature Name | Clinical Construct | Data Type | Missing Count | Imputation Strategy (Training Folds Only) |
| :--- | :--- | :---: | :---: | :---: |
| **`AGE`** | Chronological Age (years) | Continuous | 0 | Median |
| **`SEX`** | Biological Sex (0=Female, 1=Male) | Binary | 0 | Most Frequent |
| **`CURSMOKE`** | Current Smoking Status | Binary | 0 | Most Frequent |
| **`CIGPDAY`** | Cigarettes Smoked Per Day | Continuous | 28 | Median |
| **`educ`** | Educational Attainment Level (1–4) | Ordinal | 101 | Most Frequent |
| **`SYSBP`** | Systolic Blood Pressure (mmHg) | Continuous | 0 | Median |
| **`DIABP`** | Diastolic Blood Pressure (mmHg) | Continuous | 0 | Median |
| **`BPMEDS`** | Antihypertensive Pharmacotherapy | Binary | 53 | Most Frequent |
| **`PREVHYP`** | History of Diagnosed Hypertension | Binary | 0 | Most Frequent |
| **`HEARTRTE`** | Resting Heart Rate (bpm) | Continuous | 1 | Median |
| **`TOTCHOL`** | Total Serum Cholesterol (mg/dL) | Continuous | 47 | Median |
| **`BMI`** | Body Mass Index ($\text{kg/m}^2$) | Continuous | 17 | Median |
| **`DIABETES`** | Diagnosed Diabetes Mellitus | Binary | 0 | Most Frequent |
| **`GLUCOSE`** | Fasting Blood Glucose (mg/dL) | Continuous | 345 | Median |

Collinear derived blood pressure metrics (`PULSE_PRESSURE` and `MAP`) are excluded from the primary model to isolate algorithmic differences rather than feature set discrepancies.

---

## 4. Preprocessing Pipeline (Zero Data Leakage)

Encapsulated inside a Scikit-Learn `Pipeline`:
- **Continuous Features (8):** Imputed via `SimpleImputer(strategy='median')` fit strictly on the training partition. **No feature scaling** is applied; gradient boosted decision trees are monotonically invariant to monotonic continuous feature scaling, preserving native clinical units.
- **Categorical / Ordinal Features (6):** Imputed via `SimpleImputer(strategy='most_frequent')` fit strictly on training folds.

---

## 5. XGBoost Architecture & Hyperparameter Selection

- **Estimator:** `XGBClassifier` (XGBoost 3.4.1)
- **Objective:** `binary:logistic`
- **Evaluation Metric:** `logloss`
- **Execution Mode:** Deterministic CPU execution (`n_jobs=1`, `random_state=42`)
- **Selected Hyperparameters:**
  - `n_estimators`: `150`
  - `max_depth`: `3` (Shallow trees constrain model capacity, preventing memorization of noise in moderate-sample clinical tabular data)
  - `learning_rate`: `0.03` (Conservative shrinkage factor ensuring smooth gradient descent)
  - `subsample`: `0.8` (Stochastic sample subsampling per boosting round)
  - `colsample_bytree`: `0.8` (Stochastic feature subsampling per tree)
  - `min_child_weight`: `3` (Prevents isolated splits on small clinical outlier pockets)
  - `reg_alpha`: `0.5` (L1 regularization to prune non-informative leaf weights)
  - `reg_lambda`: `2.0` (L2 regularization to stabilize weight shrinkage)
  - `scale_pos_weight`: `1.0` (Unweighted baseline; preserves natural empirical probability calibration)

---

## 6. Training-Only Cross-Validation Methodology & Class Weighting Evaluation

A 5-fold Stratified Cross-Validation search was conducted **strictly on the training cohort ($N = 3,186$)**:

| Configuration Candidate | `scale_pos_weight` | `max_depth` | `learning_rate` | CV ROC-AUC | CV PR-AUC | CV Brier Score | CV Recall @ 0.50 | CV Precision @ 0.50 | CV F1 @ 0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unweighted Regularized (Selected)** | `1.0` | `3` | `0.03` | **`0.7782`** | **`0.3154`** | **`0.0747`** | `0.0339` | `0.6250` | `0.0643` |
| Unweighted Depth 4 | `1.0` | `4` | `0.03` | `0.7791` | `0.3181` | `0.0746` | `0.0441` | `0.5652` | `0.0818` |
| Unweighted Default Depth 3 | `1.0` | `3` | `0.05` | `0.7742` | `0.3168` | `0.0748` | `0.0441` | `0.5417` | `0.0815` |
| Balanced Depth 3 (`scale_pos_weight=9.8`) | `9.8` | `3` | `0.03` | `0.7735` | `0.3147` | `0.1679` | `0.6712` | `0.2115` | `0.3217` |
| Balanced Depth 2 (`scale_pos_weight=9.8`) | `9.8` | `2` | `0.03` | `0.7751` | `0.3089` | `0.1815` | `0.6915` | `0.1990` | `0.3091` |

### Methodological Finding on Class Weighting:
Applying `scale_pos_weight = 9.8` inflates positive class gradient updates, artificially shifting predicted probabilities upward (mean predicted risk jumps from $9.3\%$ to $\approx 38\%$), causing Brier score degradation from `0.0747` to `0.1679` (a $124\%$ error inflation). In contrast, the unweighted model (`scale_pos_weight = 1.0`) achieves superior discriminative ranking ($\text{CV ROC-AUC} = 0.7782$) while maintaining empirical probability calibration. Operating sensitivity is appropriately adjusted via decision thresholding rather than probability distortion.

---

## 7. Out-of-Fold Threshold Selection (Training Cross-Validation Strictly)

Using out-of-fold predicted probabilities across the 5 training folds ($N = 3,186$), candidate decision thresholds were evaluated systematically.

> [!IMPORTANT]
> **Audit Resolution on Threshold Independence:**
> - In an earlier draft, $\tau = 0.0928$ was transcribed into the candidate threshold list because it matched the test set prevalence ($74 / 797 \approx 0.0928$).
> - Independent statistical audit verified that training prevalence is $295 / 3186 \approx 0.09259$ ($9.26\%$). To prevent any subtle test information influence, candidate thresholds were restricted strictly to an unbiased training-derived grid (`[0.05, 0.08, 0.09, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.40, 0.50]`).
> - The optimal threshold maximizing training-CV F2 was identified as $\tau = \mathbf{0.0900}$ ($\text{CV F2} = 0.4672$), and the threshold maximizing training-CV F1 was identified as $\tau = \mathbf{0.1800}$ ($\text{CV F1} = 0.3539$). Both cutoffs were frozen prior to test-set evaluation.

| Threshold ($\tau$) | CV Recall | CV Precision | CV Specificity | CV F1-Score | CV F2-Score | Clinical Role / Operating Profile |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.5000`** *(Default)* | 0.0339 | **0.6250** | **0.9979** | 0.0643 | 0.0418 | Default cutoff; suppressed recall in low-prevalence cohorts |
| **`0.4000`** | 0.1085 | 0.5424 | 0.9907 | 0.1808 | 0.1291 | High-specificity rule-in verification |
| **`0.3000`** | 0.1932 | 0.3800 | 0.9678 | 0.2562 | 0.2143 | Moderate rule-in cutoff |
| **`0.2000`** | 0.3729 | 0.3216 | 0.9198 | 0.3454 | 0.3614 | Balanced diagnostic threshold |
| **`0.1800`** *(Max CV F1)* | 0.4271 | 0.3022 | 0.8993 | **0.3539** | 0.3945 | **Optimal balance between precision and recall** |
| **`0.1500`** | 0.4949 | 0.2548 | 0.8523 | 0.3364 | 0.4164 | Intermediate screening threshold |
| **`0.1200`** | 0.6068 | 0.2266 | 0.7887 | 0.3300 | 0.4543 | Enhanced screening sensitivity |
| **`0.1000`** | 0.6610 | 0.2008 | 0.7316 | 0.3081 | 0.4533 | Population screening threshold |
| **`0.0900`** *(Max CV F2)* | 0.7119 | 0.1981 | 0.7060 | 0.3100 | **0.4672** | **Optimal screening threshold (Training base rate cutoff)** |
| **`0.0800`** *(High-Sensitivity)* | **0.7525** | 0.1796 | 0.6493 | 0.2900 | 0.4594 | High-sensitivity primary prevention screening |
| **`0.0500`** | 0.8746 | 0.1476 | 0.4846 | 0.2526 | 0.4406 | Extreme sensitivity; high false alarm rate |

---

## 8. Held-Out Test Evaluation Results ($N = 797$)

The trained XGBoost pipeline was evaluated once on the untouched held-out test cohort:

### 8.1 Primary Evaluation Metrics Across Operating Cutoffs

| Metric | Test Value (Default $\tau = 0.50$) | Test Value (Optimal F1 $\tau = 0.18$) | Test Value (Optimal F2 $\tau = 0.09$) | Test Value (Screening $\tau = 0.08$) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | `0.9046` (90.46%) | `0.8419` (84.19%) | `0.6763` (67.63%) | `0.6462` (64.62%) |
| **Sensitivity (Recall)** | `0.0135` (1/74) | `0.4459` (33/74) | **`0.7162`** (53/74) | **`0.7432`** (55/74) |
| **Specificity** | **`0.9959`** (720/723) | `0.8824` (638/723) | `0.6722` (486/723) | `0.6362` (460/723) |
| **Precision (PPV)** | `0.2500` (1/4) | **`0.2797`** (33/118) | `0.1828` (53/290) | `0.1730` (55/318) |
| **Negative Predictive Value (NPV)** | `0.9079` | `0.9396` | `0.9586` | **`0.9603`** |
| **F1-Score** | `0.0256` | **`0.3438`** | `0.2912` | `0.2806` |
| **F2-Score** | `0.0167` | `0.3986` | **`0.4522`** | `0.4479` |
| **ROC-AUC** | **`0.7708`** | **`0.7708`** | **`0.7708`** | **`0.7708`** |
| **PR-AUC (Average Precision)** | **`0.2357`** | **`0.2357`** | **`0.2357`** | **`0.2357`** |
| **Brier Score** | **`0.0779`** | **`0.0779`** | **`0.0779`** | **`0.0779`** |

### 8.2 Confusion Matrix Breakdown

- **Default Threshold ($\tau = 0.50$):**
  - $\text{TN} = 720$, $\text{FP} = 3$, $\text{FN} = 73$, $\text{TP} = 1$
- **Optimal F1 Threshold ($\tau = 0.18$):**
  - $\text{TN} = 638$, $\text{FP} = 85$, $\text{FN} = 41$, $\text{TP} = 33$
- **Optimal F2 / Training Base Prevalence Threshold ($\tau = 0.09$):**
  - $\text{TN} = 486$, $\text{FP} = 237$, $\text{FN} = 21$, $\text{TP} = 53$ (Detects **53 of 74** incident events with $95.86\%$ rule-out NPV)
- **High-Sensitivity Screening Threshold ($\tau = 0.08$):**
  - $\text{TN} = 460$, $\text{FP} = 263$, $\text{FN} = 19$, $\text{TP} = 55$ (Detects **55 of 74** incident events, catching $74.32\%$ of all CVD cases)

---

## 9. Probability Calibration Analysis & Evidence-Based Reporting

Calibration was evaluated under the standard **logistic calibration model**:
1. **Calibration-in-the-Large (CITL, slope fixed strictly to 1.0):**
   $$\text{logit}(P(Y=1)) = \text{CITL} + 1.0 \cdot \text{logit}(\hat{p})$$
   $$\text{CITL} = \mathbf{-0.0164} \quad (95\%\text{ CI: } [-0.2688, +0.2360])$$
   - Mean predicted probability ($\bar{p} = 0.0941$) closely tracks actual observed prevalence ($\bar{y} = 0.0928$), demonstrating near-zero overall systematic calibration bias.
2. **Joint Logistic Calibration:**
   $$\text{logit}(P(Y=1)) = \alpha + \beta \cdot \text{logit}(\hat{p})$$
   - **Joint Intercept ($\alpha$, Ideal = 0.0):** $\mathbf{-0.1055}$ ($95\%\text{ CI: } [-0.75, +0.54]$)
   - **Joint Slope ($\beta$, Ideal = 1.0):** $\mathbf{0.9533}$ ($95\%\text{ CI: } [0.65, 1.25]$)
   - **Statistical Qualification:** Setting `scale_pos_weight=1.0` does not mathematically guarantee calibrated probabilities; tree structures, leaf shrinkage, and feature splits can distort probabilities. However, empirical evaluation on this test cohort demonstrates that regularized shallow-tree gradient boosting achieved a slope estimate of $0.9533$ whose $95\%$ confidence interval comfortably encompasses $1.0$. Because the test cohort contains only 74 events, calibration estimates carry substantial sampling uncertainty and must be interpreted alongside the reliability curve rather than as exact population parameters.
3. **Brier Score Benchmark & Skill Score:**
   - Constant-Prevalence Null Brier Baseline: $\text{Brier}_{\text{null}} = \mathbf{0.0842}$
   - XGBoost Test Brier Score: $\text{Brier}_{\text{XGB}} = \mathbf{0.0779}$
   - Brier Skill Score ($BSS$): $\mathbf{7.55\%}$ relative skill improvement over the null baseline.
4. **Expected Calibration Error (ECE, 10 Bins):** $\mathbf{0.0161}$ ($1.61\%$).

---

## 10. Feature Importance Analysis

### 10.1 XGBoost Relative Gain Importances vs. Permutation Importance (Training Cohort)

| Feature | XGBoost Gain Importance | XGBoost Gain Rank | Permutation ROC-AUC Drop | Permutation Rank | Biological / Clinical Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`PREVHYP`** | `27.47%` | 1 | `+0.00181` | 11 | Prior diagnosis of chronic hypertension |
| **`SYSBP`** | `10.67%` | 2 | `+0.02213` | 5 | Direct mechanical arterial pressure |
| **`AGE`** | `9.48%` | 3 | **`+0.08325`** | **1** | Dominant biological driver of vascular aging |
| **`SEX`** | `8.09%` | 4 | **`+0.04218`** | **2** | Biological sex cardiovascular disparity |
| **`CIGPDAY`** | `5.65%` | 5 | **`+0.02346`** | **4** | Tobacco consumption dose intensity |
| **`BPMEDS`** | `5.42%` | 6 | `+0.00388` | 10 | Active antihypertensive therapy |
| **`DIABETES`** | `5.42%` | 7 | `-0.00005` | 14 | Baseline diabetes mellitus |
| **`BMI`** | `4.56%` | 8 | `+0.01710` | 6 | Adiposity and metabolic syndrome risk |
| **`GLUCOSE`** | `4.53%` | 9 | `+0.00978` | 8 | Glycemic control marker |
| **`TOTCHOL`** | `4.51%` | 10 | **`+0.02593`** | **3** | Circulating atherogenic lipid substrate |
| **`CURSMOKE`** | `4.30%` | 11 | `+0.00042` | 13 | Active smoking indicator |
| **`HEARTRTE`** | `3.78%` | 12 | `+0.01020` | 7 | Autonomic and resting vascular tone |
| **`DIABP`** | `3.75%` | 13 | `+0.00625` | 9 | Peripheral vascular resistance |
| **`educ`** | `2.39%` | 14 | `+0.00159` | 12 | Socioeconomic and health-literacy covariate |

### 10.2 Methodological and Causality Disclaimers:
1. **Model-Specific Attribution:** Feature importance reflects the split structure and loss reduction within this specific XGBoost model architecture, not intrinsic biological effect sizes.
2. **Gain vs. Permutation Discrepancy:** XGBoost gain places `PREVHYP` at #1 ($27.47\%$) because it serves as an early split node separating hypertensive subsets. In contrast, permutation importance identifies `AGE` ($+0.0833$), `SEX` ($+0.0422$), and `TOTCHOL` ($+0.0259$) as the top predictors maintaining global ranking integrity.
3. **No Causal Interpretation:** These associations do not demonstrate that altering a predictor will causally shift 10-year CVD risk.

---

## 11. Controlled Three-Way Model Benchmark Comparison

All three algorithms were evaluated on the **identical 797 held-out test participants** under the matched **`standard_bp` (14 features)** specification and participant-level split.

### 11.1 Benchmark at Default Classification Threshold ($\tau = 0.50$)

| Evaluation Metric | Phase 5A: Logistic Regression (Balanced) | Phase 5B: Random Forest Benchmark (`standard_bp`) | Phase 5C: XGBoost Baseline (`standard_bp`) | Research Benchmark Comparison & Analysis at Default $\tau = 0.50$ |
| :--- | :---: | :---: | :---: | :--- |
| **Operating Threshold ($\tau$)** | `0.50` | `0.50` | `0.50` | Unadjusted default classification cutoff |
| **Accuracy** | `0.6888` (68.88%) | **`0.9109`** (91.09%) | `0.9046` (90.46%) | Tree models achieve high overall accuracy due to specificity |
| **Sensitivity (Recall)** | **`0.7027`** (52/74) | `0.0405` (3/74) | `0.0135` (1/74) | LR balanced weights artificially prioritize sensitivity at 0.50 |
| **Specificity** | `0.6874` (497/723) | **`1.0000`** (723/723) | `0.9959` (720/723) | Tree models virtually eliminate false alarms at 0.50 |
| **Precision (PPV)** | `0.1871` (52/278) | **`1.0000`** (3/3) | `0.2500` (1/4) | High precision for high-probability flags |
| **Negative Predictive Value (NPV)** | **`0.9576`** | `0.9106` | `0.9079` | High rule-out reassurance across all models |
| **F1-Score** | **`0.2955`** | `0.0779` | `0.0256` | Depressed for RF and XGBoost by unadjusted 0.50 threshold |
| **F2-Score** | **`0.4530`** | `0.0502` | `0.0167` | Prioritizes screening sensitivity |
| **ROC-AUC** | `0.7648` | `0.7350` | **`0.7708`** | **XGBoost achieves highest global rank discrimination** |
| **PR-AUC (Average Precision)** | `0.2424` | **`0.2428`** | `0.2357` | Random Forest and LR lead slightly in precision-recall space |
| **Brier Score (Lower is better)** | `0.1955` | `0.0793` | **`0.0779`** | XGBoost achieves lowest probability mean squared error |
| **Brier Skill Score ($BSS$)** | Negative | `4.08%` | **`7.55%`** | Relative skill improvement over null baseline ($0.0842$) |
| **Calibration-in-the-Large (CITL)** | `-2.3149` (Overestimation) | `+0.0251` (Unbiased) | **`-0.0164`** (Unbiased) | Tree models maintain near-zero mean risk bias |
| **Calibration Slope ($\beta$, Ideal = 1.0)**| `0.7998` | `0.7204` | **`0.9533`** | XGBoost slope $\approx 0.95$ shows probability spread near 1.0 |
| **Confusion Matrix (TN / FP / FN / TP)**| 497 / 226 / 22 / 52 | 723 / 0 / 71 / 3 | 720 / 3 / 73 / 1 | Fundamental research trade-off between FP and FN |

*Methodological Note on Default Thresholds:* Logistic Regression displays high sensitivity ($70.27\%$) at $0.50$ solely because `class_weight='balanced'` inflated predicted probabilities upward (mean predicted risk $\approx 40\%$). In contrast, Random Forest and XGBoost probabilities reflect natural cohort prevalence ($\approx 9\%$), so probabilities rarely cross $0.50$. Comparing tuned tree sensitivity against untuned baseline sensitivity is scientifically invalid.

---

### 11.2 Fair Benchmark at Training-CV Tuned Optimal F2 Research Screening Thresholds

To establish an apples-to-apples operational screening comparison, each model's decision threshold was selected strictly using 5-fold cross-validation on the training set ($N = 3,186$) to maximize F2-score (weighting recall 2x over precision for primary prevention screening safety), frozen, and evaluated on the held-out test set:

| Evaluation Metric | Phase 5A: Logistic Regression (Balanced) | Phase 5B: Random Forest Benchmark (`standard_bp`) | Phase 5C: XGBoost Baseline (`standard_bp`) | Research Screening Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Training-CV Selected Threshold ($\tau_{\text{opt\_F2}}$)**| `0.45` | `0.08` | `0.09` | Optimized strictly on training OOF predictions |
| **Accuracy** | `0.6424` (64.24%) | `0.6311` (63.11%) | **`0.6763`** (67.63%) | XGBoost achieves highest screening accuracy |
| **Sensitivity (Recall)** | **`0.7432`** (55/74) | `0.7162` (53/74) | `0.7162` (53/74) | **XGB & RF match recall (53/74); LR reaches 55/74** |
| **Specificity** | `0.6321` (457/723) | `0.6224` (450/723) | **`0.6722`** (486/723) | **XGBoost eliminates 36 more false alarms than RF** |
| **Precision (PPV)** | `0.1713` (55/321) | `0.1626` (53/326) | **`0.1828`** (53/290) | XGBoost yields highest PPV among tree models at matched recall |
| **Negative Predictive Value (NPV)** | **`0.9601`** (457/476) | `0.9554` (450/471) | `0.9586` (486/507) | High rule-out reassurance ($>95.5\%$) across all models |
| **F1-Score** | `0.2785` | `0.2650` | **`0.2912`** | Harmonic balance between sensitivity and PPV |
| **F2-Score** | `0.4457` | `0.4260` | **`0.4522`** | Highest F2 achieved by XGBoost |
| **Confusion Matrix (TN / FP / FN / TP)**| 457 / 266 / 19 / 55 | 450 / 273 / 21 / 53 | 486 / 237 / 21 / 53 | False positives reduced from 273 (RF) to 237 (XGB) |

### 11.3 Nuanced Model Comparison & Uncertainty Discussion

1. **ROC-AUC vs. PR-AUC Discrimination Trade-Off:**
   - XGBoost achieved the highest ROC-AUC on this test set (**`0.7708`** vs. `0.7648` for LR and `0.7350` for RF).
   - In precision-recall space (PR-AUC / Average Precision), Random Forest (**`0.2428`**) and Logistic Regression (**`0.2424`**) slightly exceeded XGBoost (**`0.2357`**).
   - **Absence of Significance Claims:** No paired bootstrap resampling hypothesis test was conducted on the held-out test predictions. Given that the held-out test set contains only 74 positive events, the observed metric differences between models (ROC-AUC delta: $+0.0060$ to $+0.0358$; PR-AUC delta: $-0.0071$ to $+0.0004$) are small, and formal statistical significance has not been established. It is statistically unjustified to claim that any model is definitively superior based only on these small observed differences.
2. **Probability Calibration Comparison:**
   - XGBoost achieved the lowest test Brier score (**`0.0779`**) and a calibration slope of **`0.9533`** ($95\%\text{ CI: } [0.65, 1.25]$), indicating good probability spread across the risk spectrum without artificial scaling.
   - However, an unweighted loss does not mathematically guarantee calibrated probabilities, and calibration estimates carry substantial sampling uncertainty due to the 74 test events.
3. **Research Screening Performance & Matched-Recall Analysis:**
   - **XGBoost vs. Random Forest (Matched Recall):** When operating at their respective training-CV-tuned F2 thresholds, XGBoost ($\tau = 0.09$) and Random Forest ($\tau = 0.08$) achieve **exactly matched test recall** of **`71.62%`** (each identifying 53 of 74 incident events). At this matched recall, XGBoost achieves higher specificity ($67.22\%$ vs. $62.24\%$), resulting in **36 fewer false positive flags** (237 vs. 273).
   - **Logistic Regression Trade-Off (Distinct Recall):** Logistic Regression was tuned to $\tau = 0.45$ on training CV and operates at a **distinct, higher recall** of **`74.32%`** (55 of 74 events detected, +2 true positives). Because its recall differs, it must **not** be described as having matched recall. Logistic Regression incurs 266 false positives (specificity $63.21\%$)—which is 29 more false positives than XGBoost (237), but 7 fewer than Random Forest (273).
   - **Methodological Rule:** Decision thresholds were established strictly using training-set cross-validation without utilizing test set labels to force artificial recall matching.

---

## 12. Automated Test Suite & Bytecode Verification

The full CARDIO-X automated regression test suite was executed:

```bash
pytest -q
python -m compileall -q src tests
```

- **Total Test Cases Collected:** **62**
- **Passed:** **62**
- **Failed:** **0**
- **Warnings:** 17 (benign Seaborn/Matplotlib deprecation notices)
- **Bytecode Compilation:** 0 syntax or compilation errors across all modules.

### Subsystem Test Breakdown:
1. `tests/test_environment.py`: **4 passed**
2. `tests/test_data_quality.py`: **6 passed**
3. `tests/test_eda.py`: **6 passed**
4. `tests/test_preprocessing.py`: **9 passed**
5. `tests/test_all_variable_comparison.py`: **7 passed**
6. `tests/test_logistic_regression.py`: **8 passed**
7. `tests/test_random_forest.py`: **12 passed**
8. `tests/test_xgboost_model.py`: **10 passed** (Pipeline initialization, missing value handling, participant split isolation, seed reproducibility, probability bounds, metric validation, CV threshold search, model serialization, artifact generation, Phase 5A & 5B preservation).

---

## 13. Generated Deliverables Catalog

All serialized binaries, predictions, metrics tables, and diagnostic figures are verified on disk:

| Deliverable Path | Artifact Type | File Size / Dimensions | Verification Check |
| :--- | :---: | :---: | :---: |
| [`models/xgboost_baseline.joblib`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/models/xgboost_baseline.joblib) | Serialized Pipeline Binary | 275 KB | Reloads cleanly; bit-exact prediction parity |
| [`reports/xgboost_metrics.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/xgboost_metrics.csv) | CSV Metrics Table | 1 row, 32 columns | Comprehensive discrimination & calibration metrics |
| [`reports/xgboost_predictions.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/xgboost_predictions.csv) | Test-Set Predictions | 797 rows | Zero nulls; valid binary labels |
| [`reports/xgboost_predicted_probabilities.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/xgboost_predicted_probabilities.csv) | Test-Set Probabilities | 797 rows | Bounded $[0, 1]$; row sums equal 1.0 |
| [`reports/xgboost_feature_importances.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/xgboost_feature_importances.csv) | Feature Importances | 14 rows | Ranked relative gain values |
| [`reports/xgboost_classification_report.md`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/xgboost_classification_report.md) | Markdown Summary | 20 lines | Detailed classification report |
| [`reports/xgboost_classification_report.txt`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/xgboost_classification_report.txt) | Plaintext Report | 8 lines | Standard Scikit-Learn text output |
| [`reports/figures/fig17_xgb_confusion_matrix.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig17_xgb_confusion_matrix.png) | 300 DPI PNG | 158 KB | Valid PNG magic bytes |
| [`reports/figures/fig18_xgb_roc_curve.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig18_xgb_roc_curve.png) | 300 DPI PNG | 179 KB | Valid PNG magic bytes |
| [`reports/figures/fig19_xgb_precision_recall_curve.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig19_xgb_precision_recall_curve.png) | 300 DPI PNG | 148 KB | Valid PNG magic bytes |
| [`reports/figures/fig20_xgb_calibration_curve.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig20_xgb_calibration_curve.png) | 300 DPI PNG | 185 KB | Valid PNG magic bytes |
| [`reports/figures/fig21_xgb_feature_importances.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig21_xgb_feature_importances.png) | 300 DPI PNG | 177 KB | Valid PNG magic bytes |

---

## 14. Research Prototype Limitations & Governance Disclaimers

1. **Academic Research Prototype:** CARDIO-X is an academic research prototype developed strictly for algorithmic benchmarking and epidemiological machine learning research.
2. **No Clinical Validation:** The models are **not clinically validated** and do not possess regulatory clearance (e.g., FDA, CE-mark). They must not be used as clinical diagnostic devices, medical software, or direct decision aids in clinical practice.
3. **Mandatory External Validation:** Prospective external validation across modern, geographically diverse, multi-ethnic patient cohorts is strictly required prior to any clinical consideration.
4. **Single-Cohort Geographic Boundaries:** The model was trained and evaluated exclusively on historical data from the Framingham Heart Study cohort (predominantly White, middle-class European-ancestry cohort from Massachusetts enrolled mid-20th century). It has not been validated for modern diverse populations or multi-ethnic cohorts.
5. **Competing Risks:** Indeterminate participants who died of non-CVD causes before 10 years ($N = 216$) were excluded under a landmark primary-prevention framework, rather than modeled using cause-specific hazard or Fine-Gray subdistribution survival methods.
6. **Operating Thresholds:** Operating cutoffs ($\tau = 0.08$ for RF and $\tau = 0.09$ for XGBoost) were identified from training-set cross-validation to maximize F2. They represent research screening configurations and require formal health-economic cost-benefit analysis before any translation.

---

## 15. Final Completion Decision

### **A. PHASE 5C COMPLETE — READY FOR PHASE 5D**

Phase 5C XGBoost model development, hyperparameter selection, cross-validation threshold tuning, and held-out test evaluation are complete with zero data leakage. All 62 automated tests pass. Phase 5A and Phase 5B deliverables remain untouched and verified.
