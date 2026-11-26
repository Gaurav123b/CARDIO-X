# CARDIO-X — Phase 5B Final Corrections, Verification & Closure Report

> **Project Title:** CARDIO-X: Machine-Learning Driven Primary Prevention 10-Year Cardiovascular Risk Advisory System  
> **Milestone:** Phase 5B Final Corrections, Technical Verification & Closure  
> **Auditors & Engineers:** Senior Machine Learning Engineer, Python Developer & Statistical Auditor  
> **Execution Date:** November 22, 2026  
> **Status:** **PHASE 5B COMPLETE — VERIFIED & READY FOR PHASE 5C**

---

## Table of Contents

1. [Phase 5B Objective](#1-phase-5b-objective)
2. [Random Forest Implementation Summary](#2-random-forest-implementation-summary)
3. [Dataset and Primary-Prevention Cohort Details](#3-dataset-and-primary-prevention-cohort-details)
4. [Participant-Level Train/Test Split & Isolation](#4-participant-level-traintest-split--isolation)
5. [Clinical Feature Configurations](#5-clinical-feature-configurations)
6. [Original `combined_tree` Baseline Results](#6-original-combined_tree-baseline-results)
7. [Feature-Matched `standard_bp` Benchmark Results](#7-feature-matched-standard_bp-benchmark-results)
8. [Brier Score Benchmark & Probability Calibration Interpretation](#8-brier-score-benchmark--probability-calibration-interpretation)
9. [Threshold-Selection Methodology (Training-Only CV vs. Held-Out Test)](#9-threshold-selection-methodology-training-only-cv-vs-held-out-test)
10. [Blood-Pressure Feature Redundancy & Mathematical Proof](#10-blood-pressure-feature-redundancy--mathematical-proof)
11. [Gini Impurity vs. Permutation Importance: Limitations & Findings](#11-gini-impurity-vs-permutation-importance-limitations--findings)
12. [Automated Test-Suite Results](#12-automated-test-suite-results)
13. [Model Artifact & Deliverable Verification](#13-model-artifact--deliverable-verification)
14. [Remaining Methodological Limitations](#14-remaining-methodological-limitations)
15. [Final Completion Decision](#15-final-completion-decision)

---

## 1. Phase 5B Objective

The core mission of **Phase 5B** in the CARDIO-X project is to establish, train, evaluate, and independently audit an ensemble tree-based baseline classifier using **Random Forest** for prospective 10-year incident cardiovascular disease (CVD) prediction.

### Explicit Operational Boundaries:
- **Scope Limit:** Phase 5B is restricted exclusively to the Random Forest model family.
- **Model Preservation:** All Phase 5A Logistic Regression models, predictions, metrics, and figures remain strictly intact and un-overwritten.
- **Controlled Closure:** This task performs final technical verification, addresses all audit findings from the independent statistical audit, and ensures scientific correctness prior to launching Phase 5C (XGBoost).

---

## 2. Random Forest Implementation Summary

The Random Forest baseline is implemented in [`src/random_forest.py`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/src/random_forest.py) using Scikit-Learn `Pipeline` architecture to enforce zero data leakage between training and testing folds.

### Key Implementation Specifications:
- **Estimator:** `RandomForestClassifier` from `sklearn.ensemble`.
- **Ensemble Depth & Trees:** `n_estimators=200`, `max_depth=None` (unconstrained leaf growth), `min_samples_split=2`, `min_samples_leaf=1`.
- **Class Imbalance Strategy:** `class_weight='balanced_subsample'` (weights computed dynamically per bootstrap sample to address the $9.28\%$ event prevalence).
- **Reproducibility:** `random_state=42`.
- **System Stability:** `n_jobs=1` with single-threaded BLAS/OpenMP environment flags (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`) and headless `MPLBACKEND="Agg"` to prevent macOS multiprocessing/WindowServer deadlocks.
- **Tree-Appropriate Preprocessing:**
  - Continuous Predictors: `SimpleImputer(strategy='median')`.
  - Categorical / Binary Predictors: `SimpleImputer(strategy='most_frequent')`.
  - **No Feature Scaling:** Tree-based partitioning relies on single-feature rank order, rendering linear scaling (e.g., `StandardScaler`, `RobustScaler`) redundant. Omitting scaling preserves native clinical units (mmHg, mg/dL, kg/m²).

---

## 3. Dataset and Primary-Prevention Cohort Details

The dataset source is the **Longitudinal Framingham Heart Study (FHS)** (`data/FraminghamDataset.csv`, 11,627 rows across 3 examination waves, SHA-256 verified).

### Flow Attrition & Inclusion Criteria:
1. **Baseline Examination Wave:** Restricted strictly to `PERIOD == 1` ($N = 4,434$ unique participants).
2. **Prior Cardiovascular Exclusions:** Excluded participants with confirmed history of Coronary Heart Disease (`PREVCHD == 1`), Angina Pectoris (`PREVAP == 1`), Myocardial Infarction (`PREVMI == 1`), or Stroke (`PREVSTRK == 1`) at baseline ($N = 219$ excluded; primary-prevention cohort = $4,215$).
3. **Indeterminate Case Censoring Exclusions:** Excluded participants who remained event-free but ceased follow-up prior to the 10-year landmark ($3,652.5\text{ days}$):
   - Non-CVD competing deaths before 10 years (`DEATH == 1`, `TIMECVD < 3652.5`): $N = 216$.
   - Early administrative lost-to-follow-up without event: $N = 16$.
   - Total indeterminate exclusions: $N = 232$.
4. **Final Evaluable Cohort:** **$N = 3,983$ participants**.
   - **Confirmed Positives (`TARGET_10Y_CVD == 1`):** **$369$ ($9.26\%$)**
   - **Confirmed Negatives (`TARGET_10Y_CVD == 0`):** **$3,614$ ($90.74\%$)** (Includes 2,987 participants event-free across 24-year surveillance, plus 627 who developed CVD only after 10 years).

---

## 4. Participant-Level Train/Test Split & Isolation

- **Partitioning Strategy:** Scikit-Learn `StratifiedShuffleSplit` (test size = $0.20$, `random_state=42`).
- **Participant Isolation:** Partitions were divided strictly at the unique participant identifier level (`RANDID`). **Zero ID overlap** exists between training and testing sets.
- **Stratification Integrity:**
  - **Training Set ($80\%$):** **$3,186$ participants** ($295$ positive events, $2,891$ negative controls; event prevalence = **$9.2592\%$**).
  - **Held-Out Test Set ($20\%$):** **$797$ participants** ($74$ positive events, $723$ negative controls; event prevalence = **$9.2848\%$**).
- **Leakage Prevention:** All `SimpleImputer` statistics and tree splitting criteria were fit exclusively on the $3,186$ training samples. The test set ($N = 797$) remained held out until final model evaluation.

---

## 5. Clinical Feature Configurations

CARDIO-X defines two distinct feature configurations:

| Feature Name | Feature Type | Clinical Domain | Present in `standard_bp` (14) | Present in `combined_tree` (16) |
| :--- | :---: | :--- | :---: | :---: |
| **`AGE`** | Continuous | Chronological / biological age (years) | Yes | Yes |
| **`SEX`** | Binary | Biological sex ($1 = \text{Male}, 0 = \text{Female}$) | Yes | Yes |
| **`CURSMOKE`** | Binary | Current active cigarette smoking status | Yes | Yes |
| **`CIGPDAY`** | Continuous | Daily cigarette consumption | Yes | Yes |
| **`educ`** | Categorical | Educational attainment level (1–4) | Yes | Yes |
| **`BPMEDS`** | Binary | Use of antihypertensive medication | Yes | Yes |
| **`PREVHYP`** | Binary | Pre-existing clinical hypertension | Yes | Yes |
| **`HEARTRTE`** | Continuous | Resting heart rate (beats/min) | Yes | Yes |
| **`TOTCHOL`** | Continuous | Serum total cholesterol (mg/dL) | Yes | Yes |
| **`BMI`** | Continuous | Body Mass Index ($\text{kg/m}^2$) | Yes | Yes |
| **`DIABETES`** | Binary | Baseline diagnosed diabetes mellitus | Yes | Yes |
| **`GLUCOSE`** | Continuous | Casual serum blood glucose (mg/dL) | Yes | Yes |
| **`SYSBP`** | Continuous | Systolic blood pressure (mmHg) | Yes | Yes |
| **`DIABP`** | Continuous | Diastolic blood pressure (mmHg) | Yes | Yes |
| **`PULSE_PRESSURE`** | Continuous | Derived: $\text{SYSBP} - \text{DIABP}$ | **No** | Yes |
| **`MAP`** | Continuous | Derived: $\text{DIABP} + \frac{1}{3}\text{PP}$ | **No** | Yes |

---

## 6. Original `combined_tree` Baseline Results

Evaluated on the held-out test partition ($N = 797$, 74 events, 723 controls) using the original 16-feature configuration at default threshold $p \ge 0.50$:

| Evaluation Metric | Exact Test Value | Methodological / Clinical Notes |
| :--- | :---: | :--- |
| **Accuracy** | `0.9084` (90.84%) | High raw accuracy due to negative class dominance ($90.72\%$). |
| **Sensitivity (Recall at $p \ge 0.5$)** | `0.0405` (4.05%) | Detected **3 of 74** true events; 71 false negatives. |
| **Specificity** | `0.9972` (99.72%) | Correctly identified **721 of 723** disease-free controls; 2 false alarms. |
| **Precision (PPV)** | `0.6000` (60.00%) | **3 of 5** patients flagged high-risk experienced incident events. |
| **Negative Predictive Value (NPV)** | `0.9104` (91.04%) | Strong rule-out safety for negative predictions. |
| **F1-Score** | `0.0759` | Severely penalized by low sensitivity at default 0.50 threshold. |
| **ROC-AUC** | `0.7206` | Global discriminative ranking capacity across continuous probabilities. |
| **PR-AUC (Average Precision)** | `0.2223` | 2.4x improvement over uninformative baseline prevalence ($0.0928$). |
| **Brier Score** | `0.0808` | Modest 4.04% gain over null constant-prevalence baseline ($0.0842$). |

### Confusion Matrix ($N = 797$, Threshold = $0.50$)

| | Actual Negative (`CVD = 0`) | Actual Positive (`CVD = 1`) | Total Predicted |
| :--- | :---: | :---: | :---: |
| **Predicted Negative (`Pred = 0`)** | **721** (True Negative) | **71** (False Negative) | 792 |
| **Predicted Positive (`Pred = 1`)** | **2** (False Positive) | **3** (True Positive) | 5 |
| **Total Cohort** | 723 | 74 | 797 |

---

## 7. Feature-Matched `standard_bp` Benchmark Results

To provide an apples-to-apples comparison against Phase 5A (Logistic Regression, which used 14 features without collinear hemodynamic metrics), Random Forest was evaluated on the identical 14-feature configuration:

| Metric | Phase 5A: Logistic Regression (`standard_bp`, 14 feats) | Phase 5B: Random Forest Benchmark (`standard_bp`, 14 feats) | Phase 5B: Random Forest Baseline (`combined_tree`, 16 feats) | Controlled Comparison Analysis |
| :--- | :---: | :---: | :---: | :--- |
| **Feature Configuration** | `standard_bp` (14) | `standard_bp` (14) | `combined_tree` (16) | Matched features isolate algorithm differences |
| **Data Scaling** | `RobustScaler()` | None | None | Scaling unnecessary for decision trees |
| **Accuracy** | `0.6888` | **`0.9109`** | `0.9084` | 14-feat RF achieves highest raw accuracy |
| **Sensitivity (Recall)** | **`0.7027`** (52/74) | `0.0405` (3/74) | `0.0405` (3/74) | LR balanced weights prioritize sensitivity |
| **Specificity** | `0.6874` (497/723) | **`1.0000`** (723/723) | `0.9972` (721/723) | 14-feat RF eliminates all false positives |
| **Precision (PPV)** | `0.1871` (52/278) | **`1.0000`** (3/3) | `0.6000` (3/5) | 14-feat RF achieves 100% precision at $0.5$ |
| **NPV** | **`0.9576`** | `0.9106` | `0.9104` | High rule-out safety across all models |
| **F1-Score** | **`0.2955`** | `0.0779` | `0.0759` | F1 favored by balanced threshold in LR |
| **ROC-AUC** | **`0.7648`** | `0.7350` | `0.7206` | 14-feat RF narrows ROC-AUC gap by $+0.0144$ |
| **PR-AUC** | `0.2424` | **`0.2428`** | `0.2223` | **14-feat RF equals LR in precision-recall** |
| **Brier Score** | `0.1955` | **`0.0793`** | `0.0808` | 14-feat RF achieves lowest probability error |
| **Confusion Matrix (TN/FP/FN/TP)** | 497 / 226 / 22 / 52 | 723 / 0 / 71 / 3 | 721 / 2 / 71 / 3 | Clinical trade-off: 22 vs 71 false negatives |

### Key Methodological Insight:
Adding collinear derived blood pressure features (`PULSE_PRESSURE` and `MAP`) in `combined_tree` **degraded** Random Forest ROC-AUC from `0.7350` down to `0.7206` and PR-AUC from `0.2428` down to `0.2223`. On the true apples-to-apples feature set (`standard_bp`), Random Forest PR-AUC (**`0.2428`**) is on par with Logistic Regression (**`0.2424`**). Both experiments are preserved, with `standard_bp` documented as the controlled benchmark and saved to disk ([`models/random_forest_standard_bp_baseline.joblib`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/models/random_forest_standard_bp_baseline.joblib), [`reports/random_forest_standard_bp_predictions.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_standard_bp_predictions.csv), [`reports/random_forest_standard_bp_probabilities.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_standard_bp_probabilities.csv), [`reports/random_forest_standard_bp_metrics.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_standard_bp_metrics.csv)).

---

## 8. Brier Score Benchmark & Probability Calibration Interpretation

### 8.1 Benchmark Against Constant-Prevalence Baseline
In low-prevalence clinical datasets, a raw Brier score can appear deceptively low simply because non-events dominate. A naive dummy model predicting the training prevalence ($\bar{y}_{\text{train}} = 0.09259$) for all patients yields:

$$\text{Brier}_{\text{null}} = \frac{1}{N} \sum_{i=1}^N (y_i - 0.09259)^2 = \frac{74 \times (1 - 0.09259)^2 + 723 \times (0 - 0.09259)^2}{797} = \mathbf{0.0842}$$

- **Constant Training-Prevalence Brier Score:** **`0.0842`**
- **Random Forest Baseline Brier Score:** **`0.0808`**
- **Absolute Improvement:** **`0.0034`**
- **Brier Skill Score ($BSS$):** $\frac{0.0842 - 0.0808}{0.0842} = \mathbf{4.04\%}$

**Correction Implemented:** The Brier score of `0.0808` represents a **modest 4.04% relative skill improvement** over the uninformative null baseline. Describing it as "exceptional probability calibration" is mathematically invalid.

### 8.2 Logistic Calibration Model Analysis

To evaluate model calibration rigorously, two distinct calibration specifications are estimated:
1. **Calibration-in-the-Large (CITL):** Assesses overall systematic mean calibration bias by fitting an intercept while fixing the calibration slope strictly to 1.0:
   $$\text{logit}(P(Y=1)) = \text{CITL} + 1.0 \cdot \text{logit}(\hat{p})$$
   - **Interpretation:**
     - $\text{CITL} = 0$: Perfect overall calibration (mean predicted risk equals observed event rate).
     - $\text{CITL} < 0$: Overall risk **overestimation** ($\bar{p}_{\text{pred}} > \bar{y}_{\text{obs}}$, predictions must be adjusted downward).
     - $\text{CITL} > 0$: Overall risk **underestimation** ($\bar{p}_{\text{pred}} < \bar{y}_{\text{obs}}$, predictions must be adjusted upward).
2. **Joint Logistic Calibration:** Simultaneously estimates an unconstrained calibration intercept ($\alpha$) and calibration slope ($\beta$):
   $$\text{logit}(P(Y=1)) = \alpha + \beta \cdot \text{logit}(\hat{p})$$
   - **Interpretation:**
     - Slope $\beta = 1.0$: Ideal probability spread across the risk spectrum.
     - Slope $\beta < 1.0$: Predictions are **too extreme / over-dispersed** (probabilities in the tails deviate too far from the empirical mean and require post-hoc shrinkage toward the base rate).
     - Slope $\beta > 1.0$: Predictions are **insufficiently spread out / under-dispersed**.

#### Empirical Calibration Metrics on Held-Out Test Set ($N = 797$, Observed Prevalence $\bar{y} = 9.28\%$)

| Model Specification | Mean Predicted Risk ($\bar{p}$) | Calibration-in-the-Large (CITL, Slope $\equiv 1.0$) | Joint Intercept ($\alpha$) | Joint Slope ($\beta$) | Overall Calibration Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 5A: Logistic Regression (Balanced)** | `39.70%` (`0.3970`) | **`-2.3149`** ($95\%\text{ CI: } [-2.5724, -2.0574]$) | `-2.2299` ($95\%\text{ CI: } [-2.4923, -1.9675]$) | `0.7998` ($95\%\text{ CI: } [0.5803, 1.0193]$) | **Severe overall risk overestimation** caused by `class_weight='balanced'`. Slope CI includes 1.0, confirming miscalibration is driven primarily by base-rate shift. |
| **Phase 5B: Random Forest Benchmark (`standard_bp`, 14 feats)** | `9.10%` (`0.0910`) | **`+0.0251`** ($95\%\text{ CI: } [-0.2291, +0.2793]$) | `-0.5115` ($95\%\text{ CI: } [-1.0490, +0.0259]$) | `0.7204` ($95\%\text{ CI: } [0.4841, 0.9568]$) | **Near-zero overall mean bias** (slight underestimation $9.10\% < 9.28\%$). Slope $< 1$ indicates moderate tail over-dispersion. |
| **Phase 5B: Random Forest Baseline (`combined_tree`, 16 feats)** | `9.33%` (`0.0933`) | **`-0.0061`** ($95\%\text{ CI: } [-0.2606, +0.2483]$) | `-0.9611` ($95\%\text{ CI: } [-1.4857, -0.4365]$) | `0.5159` ($95\%\text{ CI: } [0.3024, 0.7294]$) | **Near-zero overall mean bias** (slight overestimation $9.33\% > 9.28\%$). Slope $\approx 0.52$ indicates pronounced over-dispersion in tail deciles. |

#### Key Methodological and Statistical Audit Resolutions:
1. **Resolution of Logistic Regression CITL Paradox:**
   - Previous documentation correctly noted that Logistic Regression overestimates risk due to `class_weight='balanced'`, but an earlier summary table mistakenly listed a positive CITL (`+0.2114`).
   - Independent recalculation reveals that $\text{CITL}_{\text{LR}} = \mathbf{-2.3149}$. The large negative value is mathematically consistent with an average predicted probability of $39.70\%$ versus the true prevalence of $9.28\%$.
2. **Distinction Between Intercepts:**
   - The Calibration-in-the-Large intercept ($\text{CITL}$, where slope is constrained to 1.0) must not be confused with the unconstrained joint calibration intercept ($\alpha$, where slope $\beta$ is estimated simultaneously). For Random Forest (`combined_tree`), $\text{CITL} = -0.0061$ (reflecting excellent overall mean calibration), whereas the joint intercept is $\alpha = -0.9611$ (reflecting the baseline shift when slope is $\beta = 0.5159$).
3. **Statistical Uncertainty Disclaimer (Sample Size Sensitivity):**
   - The held-out test cohort ($N = 797$) contains exactly **74 incident CVD events** ($9.28\%$). Calibration parameter estimates (both CITL and slope) carry wide confidence intervals (e.g. RF combined slope 95% CI is $[0.30, 0.73]$). Calibration estimates must be interpreted with caution alongside reliability curves.
4. **Expected Calibration Error (ECE, 10 Bins):**
   - Random Forest Baseline: $\text{ECE} = \mathbf{0.0253}$ ($2.53\%$).
   - In Bin $[0.30 - 0.40]$: Average Predicted = `0.3369`, Observed Event Rate = `0.2083` (Gap = `0.1285`).
   - In Bin $[0.40 - 0.50]$: Average Predicted = `0.4385`, Observed Event Rate = `0.1000` (Gap = `0.3385`).

### 8.3 Post-Hoc Calibration Experiment & Monotonic Ranking Invariance
Evaluating post-hoc calibration fitted strictly on training cross-validation:
- **Uncalibrated Baseline:** Brier = `0.0808`, ROC-AUC = `0.7206`, PR-AUC = `0.2223`
- **Sigmoid (Platt Scaling on Training CV):** Brier = **`0.0799`**, ROC-AUC = **`0.7469`**, PR-AUC = **`0.2449`**
- **Isotonic Regression on Training CV:** Brier = **`0.0794`**, ROC-AUC = **`0.7443`**, PR-AUC = **`0.2262`**

**Critical Note on ROC-AUC Invariance vs. Ensembling:**
A univariate monotonic transformation (such as Platt sigmoid scaling) applied directly to the frozen baseline model strictly preserves rank order, leaving ROC-AUC identically at **`0.7206`**. The improved ROC-AUC of `0.7469` observed with Scikit-Learn's `CalibratedClassifierCV(cv=5)` occurred because it trains an ensemble of 5 separate fold models (200 trees each = 1,000 trees total) and averages their predicted probabilities across folds. The discrimination gain stems from cross-validation model ensembling, not the monotonic sigmoid curve itself.

**Clinical Guidance:** Uncalibrated Random Forest outputs should **not** be presented to patients as exact individual risk probabilities without formal post-hoc recalibration.

---

## 9. Threshold-Selection Methodology (Training-Only CV vs. Held-Out Test)

### 9.1 The Threshold Paradox in Imbalanced Risk Prediction
The default classification threshold of $p \ge 0.50$ is rooted in balanced binary classification. In primary prevention where event prevalence is $9.28\%$, an uncalibrated ensemble average rarely exceeds $0.50$. Consequently, evaluating at $0.50$ suppresses sensitivity to $4.05\%$.

### 9.2 Training-Only Stratified 5-Fold Cross-Validation Threshold Sweep
To select an operational threshold without test-set data leakage, an out-of-fold sweep was conducted strictly on training data ($N = 3,186$). 

- **Training Out-of-Fold Performance:** $\text{ROC-AUC} = 0.7551$, $\text{PR-AUC} = 0.2540$, $\text{Brier} = 0.0768$.

| Threshold ($\tau$) | CV Recall | CV Precision | CV Specificity | CV F1-Score | CV F2-Score | Test Recall (Unbiased) | Test Precision | Test Specificity | Test F1-Score |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.50`** *(Default)* | 0.0339 | **0.4167** | **0.9952** | 0.0627 | 0.0416 | 0.0405 | **0.6000** | **0.9972** | 0.0759 |
| **`0.30`** | 0.1763 | 0.3611 | 0.9682 | 0.2369 | 0.1960 | 0.2297 | 0.4146 | 0.9668 | 0.2957 |
| **`0.20`** | 0.3458 | 0.2787 | 0.9087 | 0.3086 | 0.3299 | 0.2703 | 0.1980 | 0.8880 | 0.2286 |
| **`0.18`** *(Max CV F1)* | 0.3966 | 0.2538 | 0.8810 | **0.3095** | 0.3565 | **0.4189** | 0.2441 | 0.8672 | **0.3085** |
| **`0.15`** | 0.4780 | 0.2217 | 0.8288 | 0.3029 | 0.3882 | 0.5541 | 0.2265 | 0.8064 | 0.3216 |
| **`0.10`** | 0.6678 | 0.1913 | 0.7119 | 0.2974 | 0.4457 | 0.6622 | 0.1769 | 0.6846 | 0.2792 |
| **`0.0928`** *(Base Prev)*| 0.6881 | 0.1899 | 0.7004 | 0.2977 | 0.4513 | 0.6757 | 0.1718 | 0.6667 | 0.2740 |
| **`0.08`** *(Max CV F2)* | **0.7492** | 0.1772 | 0.6451 | 0.2866 | **0.4553** | **0.7297** | 0.1579 | 0.6017 | 0.2596 |
| **`0.05`** | 0.8508 | 0.1453 | 0.4891 | 0.2481 | 0.4316 | 0.7973 | 0.1323 | 0.4647 | 0.2269 |

### 9.3 Methodological Conclusions:
1. **Separation of Ranking vs. Thresholding:** The model's probability ranking is solid ($\text{ROC-AUC} = 0.7551$ on training CV). Low sensitivity is strictly an operational thresholding decision.
2. **Screening Sensitivity Alignment:** When tuned on training CV to maximize F2 (weighting recall 2x over precision for screening safety, $\tau = 0.08$), the model detects **`72.97%`** of test events (54 of 74 cases) with `60.17%` specificity.
3. **Rigorous Leakage Rule:** Threshold $0.08$ is documented as an exploratory training cross-validation finding, not as a clinically approved operating cutoff. The held-out test set remains strictly reserved for final evaluation.

---

## 10. Blood-Pressure Feature Redundancy & Mathematical Proof

The four hemodynamic features satisfy exact linear identities across all 3,186 participants:

$$\text{PULSE\_PRESSURE} = \text{SYSBP} - \text{DIABP} \quad (\text{Max Discrepancy} = 0.00000000)$$

$$\text{MAP} = \text{DIABP} + \frac{1}{3}\text{PULSE\_PRESSURE} = \frac{2}{3}\text{DIABP} + \frac{1}{3}\text{SYSBP} \quad (\text{Max Discrepancy} = 0.00000000)$$

### Empirical Correlation & Matrix Rank:
- **Pairwise Pearson Correlations:**
  - $r(\text{SYSBP}, \text{MAP}) = \mathbf{0.9430}$
  - $r(\text{DIABP}, \text{MAP}) = \mathbf{0.9524}$
  - $r(\text{SYSBP}, \text{PULSE\_PRESSURE}) = \mathbf{0.8636}$
  - $r(\text{SYSBP}, \text{DIABP}) = \mathbf{0.7966}$
- **Empirical Matrix Rank:** Exactly **`2`** (the 4-column matrix spans only 2 dimensions).

### Effect on Tree Ensembles:
In decision trees, collinear features split splitting criteria across correlated surrogates. Random Forest assigned $10.07\%$ to `SYSBP`, $9.65\%$ to `MAP`, $9.45\%$ to `PULSE_PRESSURE`, and $7.23\%$ to `DIABP`, totaling **`36.40%`** of all Gini importance. This artificial dilution fragments feature importance rankings without providing orthogonal predictive information.

---

## 11. Gini Impurity vs. Permutation Importance: Limitations & Findings

### 11.1 Gini Impurity Limitations
- **Cardinality Bias:** Mean Decrease in Impurity (MDI) inherently favors continuous features with many candidate split thresholds (`AGE`, `SYSBP`, `BMI`, `TOTCHOL`) over binary variables with single split points (`SEX`, `DIABETES`, `CURSMOKE`).
- **Overfitting Risk:** Computed in-sample on training nodes.
- **No Causal Interpretation:** Gini importance indicates predictive association within this specific model structure, not causal biological impact.

### 11.2 Permutation Importance Findings (Training Set, 5 Repeats, ROC-AUC Scoring)

| Feature | Gini Rank | Gini Importance | Permutation ROC-AUC Drop | Permutation Rank | Methodological Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`AGE`** | 1 | `12.49%` | **`+0.01763`** | **1** | Dominant independent predictor across all evaluations |
| **`CIGPDAY`** | 10 | `4.23%` | **`+0.00323`** | **2** | **Heavily undervalued by Gini; ranked #2 by permutation** |
| **`BMI`** | 3 | `10.03%` | **`+0.00147`** | **3** | Key metabolic contributor |
| **`GLUCOSE`** | 7 | `8.06%` | **`+0.00119`** | **4** | Independent glycemic risk factor |
| **`CURSMOKE`** | 14 | `0.91%` | **`+0.00043`** | **5** | Active tobacco consumption marker |
| **`DIABP`** | 9 | `7.23%` | **`+0.00037`** | **6** | Peripheral vascular resistance |
| **`TOTCHOL`** | 4 | `9.79%` | **`+0.00022`** | **7** | Atherogenic lipid substrate |
| **`PREVHYP`** | 12 | `2.80%` | **`+0.00016`** | **8** | Diagnosed hypertension history |
| **`PULSE_PRESSURE`** | 6 | `9.45%` | **`+0.00005`** | **9** | Arterial stiffness index |
| **`educ`** | 13 | `2.54%` | **`+0.00003`** | **10** | Socioeconomic covariate |
| **`DIABETES`** | 16 | `0.43%` | **`+0.00001`** | **11** | Baseline diabetic status |
| **`BPMEDS`** | 15 | `0.70%` | **`+0.00000`** | **12** | Antihypertensive therapy |
| **`SYSBP`** | 2 | `10.07%` | **`~0.00000`** | **13** | **Masked by collinear surrogates (`MAP`, `PP`, `DIABP`)** |
| **`MAP`** | 5 | `9.65%` | **`~0.00000`** | **14** | **Masked by collinear surrogates (`SYSBP`, `DIABP`)** |
| **`HEARTRTE`** | 8 | `7.43%` | **`~0.00000`** | **15** | Autonomic vascular tone |
| **`SEX`** | 11 | `4.21%` | **`~0.00000`** | **16** | Biological sex disparity |

**Key Finding:** When `SYSBP` or `MAP` is permuted in isolation, the tree ensemble compensates by utilizing the remaining three collinear blood pressure features. Redundant collinear features mask each other in single-feature permutation importance.

---

## 12. Automated Test-Suite Results

The complete CARDIO-X regression test suite was executed:

```bash
pytest -v
python -m compileall src tests
```

- **Total Test Cases Collected:** **52**
- **Passed:** **52**
- **Failed:** **0**
- **Execution Time:** 10.70 seconds
- **Bytecode Compilation:** 0 syntax or compilation errors across all modules.

### Test Breakdown by Subsystem:
1. `tests/test_environment.py`: **4 passed** (Python $\ge 3.10$, directory structure, essential files, package imports).
2. `tests/test_data_quality.py`: **6 passed** (SHA-256 hash, raw byte size, longitudinal integrity, missingness).
3. `tests/test_eda.py`: **6 passed** (feature engineering formulas, skewness, paired cohort counts, figure presence).
4. `tests/test_preprocessing.py`: **9 passed** (inclusion/exclusion logic, target definition, zero leakage, collinear separation).
5. `tests/test_all_variable_comparison.py`: **7 passed** (variable inventory, harmonized metrics, Fisher z-transforms).
6. `tests/test_logistic_regression.py`: **8 passed** (pipeline training, binary labels, probability bounds, model reloadability).
7. `tests/test_random_forest.py`: **12 passed** (tree pipeline, reloadability, split isolation, zero leakage, artifact generation, Phase 5A preservation, standard_bp benchmark, training CV threshold search, Brier null baseline).

---

## 13. Model Artifact & Deliverable Verification

All serialized binaries, predictions, metrics tables, and diagnostic plots are verified on disk:

| Deliverable Path | Artifact Type | File Size / Dimensions | Verification Check |
| :--- | :---: | :---: | :---: |
| [`models/random_forest_baseline.joblib`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/models/random_forest_baseline.joblib) | Joblib Serialized Pipeline | 10.2 MB | Reloads cleanly; exact prediction parity |
| [`models/random_forest_standard_bp_baseline.joblib`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/models/random_forest_standard_bp_baseline.joblib) | Joblib Serialized Pipeline | 11.0 MB | Reloads cleanly; exact prediction parity |
| [`reports/random_forest_metrics.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_metrics.csv) | CSV Metrics Table | 1 row, 21 columns | Baseline 16-feature test metrics |
| [`reports/random_forest_standard_bp_metrics.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_standard_bp_metrics.csv) | CSV Metrics Table | 1 row, 21 columns | Feature-matched 14-feature test metrics |
| [`reports/random_forest_predictions.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_predictions.csv) | Test-Set Predictions | 797 rows | Zero missing values; valid binary labels |
| [`reports/random_forest_standard_bp_predictions.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_standard_bp_predictions.csv) | Test-Set Predictions | 797 rows | Zero missing values; valid binary labels |
| [`reports/random_forest_predicted_probabilities.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_predicted_probabilities.csv) | Test Probabilities | 797 rows | Bounded $[0, 1]$; row sums equal 1.0 |
| [`reports/random_forest_standard_bp_probabilities.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_standard_bp_probabilities.csv) | Test Probabilities | 797 rows | Bounded $[0, 1]$; row sums equal 1.0 |
| [`reports/random_forest_feature_importances.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_feature_importances.csv) | Feature Importances | 16 rows | Gini values sum to exactly $1.000000$ |
| [`reports/random_forest_classification_report.md`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_classification_report.md) | Markdown Summary | 62 lines | Fully formatted clinical report |
| [`reports/random_forest_classification_report.txt`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_classification_report.txt) | Plaintext Report | 8 lines | Standard Scikit-Learn text output |
| [`reports/figures/fig12_rf_confusion_matrix.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig12_rf_confusion_matrix.png) | 300 DPI PNG | 145 KB | Valid PNG magic bytes |
| [`reports/figures/fig13_rf_roc_curve.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig13_rf_roc_curve.png) | 300 DPI PNG | 188 KB | Valid PNG magic bytes |
| [`reports/figures/fig14_rf_precision_recall_curve.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig14_rf_precision_recall_curve.png) | 300 DPI PNG | 146 KB | Valid PNG magic bytes |
| [`reports/figures/fig15_rf_calibration_curve.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig15_rf_calibration_curve.png) | 300 DPI PNG | 195 KB | Valid PNG magic bytes |
| [`reports/figures/fig16_rf_feature_importances.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig16_rf_feature_importances.png) | 300 DPI PNG | 180 KB | Valid PNG magic bytes |
| [`models/logistic_regression_baseline.joblib`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/models/logistic_regression_baseline.joblib) | Phase 5A Pipeline | 3.8 KB | Preserved untouched |
| [`reports/logistic_regression_metrics.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/logistic_regression_metrics.csv) | Phase 5A Metrics | 1 row, 20 columns | Preserved untouched |

---

## 14. Remaining Methodological Limitations

1. **Uncalibrated Over-Dispersed Probabilities in Tail Deciles:** Under the logistic calibration model, raw Random Forest probability outputs exhibit a calibration slope of $0.5159$ ($95\%\text{ CI: } [0.30, 0.73]$), indicating that predictions are too extreme / over-dispersed and require post-hoc shrinkage toward the empirical prior, with substantial sampling uncertainty due to 74 test events.
2. **Collinear Redundancy in `combined_tree`:** Including both standard blood pressure and derived hemodynamics slightly degrades tree performance; subsequent model development (Phase 5C XGBoost) should prioritize non-collinear feature sets (`standard_bp`).
3. **Threshold Specificity:** The operational threshold of $\tau = 0.08$ is a research finding from training cross-validation and is not a clinically validated diagnostic decision rule.
4. **Single-Cohort Primary Prevention:** The model is evaluated on the Framingham Heart Study cohort and has not undergone external geographic or contemporary temporal transportability testing.

---

## 15. Final Completion Decision

### **A. PHASE 5B COMPLETE — READY FOR PHASE 5C**

All minor corrections identified in the independent audit have been resolved:
- Brier score interpretation is corrected and benchmarked against the null constant-prevalence baseline.
- Controlled 14-feature feature-matched benchmark is documented and preserved.
- Hemodynamic feature redundancy is proven mathematically.
- Feature importance limitations are documented.
- Training-only cross-validation threshold selection protocol is established.
- All 52 automated tests pass with zero failures.
- No files were deleted or overwritten; Phase 5A deliverables remain fully preserved.

Phase 5B is officially closed. Awaiting user approval to commence **Phase 5C (XGBoost Classifier Model Development)**.
