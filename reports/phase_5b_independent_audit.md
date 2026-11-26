# CARDIO-X — Phase 5B Independent Technical & Statistical Audit Report

> **Project:** CARDIO-X: Primary Prevention 10-Year Cardiovascular Disease Risk Prediction  
> **Auditor:** Senior Machine Learning Engineer & Statistical Auditor  
> **Audit Date:** November 22, 2026  
> **Target Scope:** Phase 5B Random Forest Classifier Baseline (`src/random_forest.py`)  
> **Audit Decision:** **B. PHASE 5B NEEDS MINOR CORRECTIONS** (Methodological Refinements Required Prior to Phase 5C)

---

## Executive Summary

An independent, rigorous technical and statistical audit of the **CARDIO-X Phase 5B Random Forest Classifier** implementation was conducted. The audit verified actual source code, test execution logs, serialized model binaries, and test-partition predictions.

### Key Audit Findings:
1. **Engineering & Leakage Integrity (PASS):** Preprocessing, data partitioning, reproducibility (`random_state=42`), pipeline encapsulation, and held-out test set isolation are strictly adhered to. All 49 automated unit tests pass with zero errors.
2. **Metric Recalculation (PASS):** Independent mathematical recalculation of all 10 evaluation metrics and confusion matrix counts matched documented values to 4 decimal places with zero discrepancies.
3. **The Low Recall Paradox (WARNING):** The reported sensitivity of **`4.05%`** (3 of 74 cases) is entirely an artifact of applying an arbitrary default decision threshold ($p \ge 0.50$) to an imbalanced cohort ($9.28\%$ prevalence). Out-of-fold training cross-validation reveals that probability ranking is robust ($\text{ROC-AUC} = 0.7551$), and threshold tuning on training data ($p \ge 0.08$) achieves **`74.92%` recall** with **`64.51%` specificity** without model refitting.
4. **Calibration Reality Check (WARNING):** The reported Brier score of **`0.0808`** is only a **`4.04%`** relative improvement over a naive dummy baseline predicting constant prevalence ($Brier = 0.0842$). The calibration slope is **`0.5159`** (ideal = 1.0) and intercept is **`-0.9611`** (ideal = 0.0), revealing significant probability compression and over-confidence in high-risk bins. Post-hoc calibration on training CV improves Brier score to **`0.0794`**.
5. **Model Comparison Fairness (WARNING):** Phase 5A (Logistic Regression) used 14 features (`standard_bp`), while Phase 5B (Random Forest) used 16 features (`combined_tree`). An independent apples-to-apples evaluation of Random Forest on `standard_bp` (14 features) demonstrates that adding collinear hemodynamic features actually **degraded** Random Forest ROC-AUC from **`0.7350`** down to **`0.7206`** and PR-AUC from **`0.2428`** down to **`0.2223`**.

---

## 1. Implementation Verification

| Verification Item | Requirement | Observed Implementation | Status |
| :--- | :--- | :--- | :---: |
| **Cohort & Target Definition** | Primary prevention, no baseline CVD, 10-year landmark ($3,652.5\text{ days}$) | `TARGET_10Y_CVD` correctly constructed in `src/preprocessing.py`; indeterminate cases excluded ($N = 232$). | **PASS** |
| **Cohort Dimensions** | $N = 3,983$ total ($369$ pos, $3,614$ neg) | Train: $3,186$ ($295$ pos, $9.26\%$). Test: $797$ ($74$ pos, $9.28\%$). | **PASS** |
| **Participant Split Isolation** | Stratified 80:20 split, zero participant leakage | `split_dataset(..., test_size=0.20, random_state=42)`. Zero ID overlap verified between folds. | **PASS** |
| **Feature Configuration** | 16 features (`combined_tree`) | 10 continuous + 6 categorical predictors extracted cleanly. | **PASS** |
| **Preprocessing Architecture** | Tree-appropriate: median/mode imputation, **no scaling** | `SimpleImputer(strategy='median')` for continuous, `SimpleImputer(strategy='most_frequent')` for categorical. No scaling applied. | **PASS** |
| **Pipeline Encapsulation** | Single Scikit-Learn `Pipeline` | Both preprocessor and classifier wrapped in unified `Pipeline(steps=[('preprocessor', ...), ('classifier', ...)])`. | **PASS** |
| **Ensemble Hyperparameters** | `n_estimators=200`, `class_weight='balanced_subsample'`, `random_state=42` | Explicitly configured in `RandomForestClassifier`. `n_jobs=1` set for macOS multiprocessing stability. | **PASS** |
| **Target Leakage Prevention** | No post-baseline or outcome variables in predictor matrices | Excluded `CVD`, `TIMECVD`, `PERIOD`, `RANDID`, `DEATH`, `TIMEDTH`, `HDLC`, `LDLC`. | **PASS** |
| **Model Persistence** | Serialization via Joblib, exact reloadability | `models/random_forest_baseline.joblib` (10.2 MB) verified reloadable with identical output predictions. | **PASS** |

---

## 2. Independent Metric Recalculation

All metrics were independently recalculated directly from [`reports/random_forest_predictions.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_predictions.csv) and [`reports/random_forest_predicted_probabilities.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/random_forest_predicted_probabilities.csv) against true test labels ($N = 797$, 74 positive events, 723 negative controls):

| Evaluation Metric | Reported in Docs & CSV | Independently Recalculated | Discrepancy | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | `0.9084` | `0.9084` | $0.0000$ | **PASS** |
| **Precision (PPV)** | `0.6000` | `0.6000` | $0.0000$ | **PASS** |
| **Sensitivity (Recall)** | `0.0405` | `0.0405` | $0.0000$ | **PASS** |
| **Specificity** | `0.9972` | `0.9972` | $0.0000$ | **PASS** |
| **Negative Predictive Value (NPV)** | `0.9104` | `0.9104` | $0.0000$ | **PASS** |
| **F1-Score** | `0.0759` | `0.0759` | $0.0000$ | **PASS** |
| **ROC-AUC** | `0.7206` | `0.7206` | $0.0000$ | **PASS** |
| **PR-AUC (Average Precision)** | `0.2223` | `0.2223` | $0.0000$ | **PASS** |
| **Brier Score** | `0.0808` | `0.0808` | $0.0000$ | **PASS** |
| **True Negatives (TN)** | `721` | `721` | $0$ | **PASS** |
| **False Positives (FP)** | `2` | `2` | $0$ | **PASS** |
| **False Negatives (FN)** | `71` | `71` | $0$ | **PASS** |
| **True Positives (TP)** | `3` | `3` | $0$ | **PASS** |

**Conclusion:** All documented metrics are mathematically accurate and reproducible.

---

## 3. Investigation of the Low Recall Problem

### 3.1 Predicted Probability Distribution (Test Cohort)
Inspection of the continuous probability outputs generated by `predict_proba(X_test)[:, 1]` explains why sensitivity at threshold 0.50 collapsed:

| Quantile | Value | Distribution Characteristics |
| :--- | :---: | :--- |
| **Min (0%)** | `0.0000` | Minimum predicted probability |
| **25th Percentile** | `0.0200` | 25% of patients predicted $\le 2.0\%$ risk |
| **50th Percentile (Median)** | `0.0600` | Half the cohort predicted $\le 6.0\%$ risk |
| **75th Percentile** | `0.1350` | 75% of patients predicted $\le 13.5\%$ risk |
| **90th Percentile** | `0.2250` | Only 10% of patients exceed $22.5\%$ risk |
| **95th Percentile** | `0.3010` | Only 5% of patients exceed $30.1\%$ risk |
| **98th Percentile** | `0.3966` | Only 2% of patients exceed $39.7\%$ risk |
| **99th Percentile** | `0.4600` | Top 1% threshold is below 0.50! |
| **Max (100%)** | `0.6000` | Maximum risk predicted in entire test set is 60.0% |

- **Counts Above Thresholds:**
  - $p \ge 0.50$: Only **6 patients** (0.75% of cohort). Scikit-Learn `predict()` flagged only 5 as positive due to strict tie-breaking.
  - $p \ge 0.30$: **41 patients** (5.14% of cohort)
  - $p \ge 0.20$: **101 patients** (12.67% of cohort)
  - $p \ge 0.15$: **181 patients** (22.71% of cohort)
  - $p \ge 0.10$: **277 patients** (34.76% of cohort)

### 3.2 Methodological Root Cause: Class Imbalance & Voting Averaging
In `RandomForestClassifier`, each tree outputs an empirical probability estimate, and the ensemble averages votes across 200 trees. Although `class_weight='balanced_subsample'` rebalances bootstrap samples during tree node splitting, the resulting probability outputs still represent estimated posterior probabilities $P(Y=1|X)$. Because the baseline event prevalence is only **`9.28%`**, the vast majority of true incident cases have predicted probabilities between **`0.10` and `0.35`**. 

Evaluating at the default cutoff of **`0.50`** implies that a patient must have greater than 50% risk of disease within 10 years to be flagged—a standard far too conservative for primary-prevention screening.

### 3.3 Training-Only Stratified 5-Fold Cross-Validation Threshold Sweep
To identify clinically appropriate decision thresholds **without data leakage or test-set snooping**, a 5-fold stratified cross-validation was conducted strictly on the training partition ($N = 3,186$). 

Across all training folds, the out-of-fold discriminative performance is solid:
- **Training Out-of-Fold ROC-AUC:** `0.7551`
- **Training Out-of-Fold PR-AUC:** `0.2540`
- **Training Out-of-Fold Brier Score:** `0.0768`

The table below illustrates the threshold trade-off curve evaluated strictly across training folds, alongside the un-tuned performance when projected onto the held-out test partition:

| Threshold | CV Recall | CV Precision | CV Specificity | CV F1 | CV F2 | Test Recall | Test Precision | Test Specificity | Test F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.5000`** | 0.0339 | **0.4167** | **0.9952** | 0.0627 | 0.0416 | 0.0405 | **0.6000** | **0.9972** | 0.0759 |
| **`0.3000`** | 0.1763 | 0.3611 | 0.9682 | 0.2369 | 0.1960 | 0.2297 | 0.4146 | 0.9668 | 0.2957 |
| **`0.2000`** | 0.3458 | 0.2787 | 0.9087 | 0.3086 | 0.3299 | 0.2703 | 0.1980 | 0.8880 | 0.2286 |
| **`0.1800`** *(Max CV F1)* | 0.3966 | 0.2538 | 0.8810 | **0.3095** | 0.3565 | **0.4189** | 0.2441 | 0.8672 | **0.3085** |
| **`0.1500`** | 0.4780 | 0.2217 | 0.8288 | 0.3029 | 0.3882 | 0.5541 | 0.2265 | 0.8064 | 0.3216 |
| **`0.1200`** | 0.6000 | 0.2068 | 0.7651 | 0.3076 | 0.4347 | 0.5811 | 0.1870 | 0.7414 | 0.2829 |
| **`0.1000`** | 0.6678 | 0.1913 | 0.7119 | 0.2974 | 0.4457 | 0.6622 | 0.1769 | 0.6846 | 0.2792 |
| **`0.0928`** *(Base Prev)* | 0.6881 | 0.1899 | 0.7004 | 0.2977 | 0.4513 | 0.6757 | 0.1718 | 0.6667 | 0.2740 |
| **`0.0800`** *(Max CV F2)* | **0.7492** | 0.1772 | 0.6451 | 0.2866 | **0.4553** | **0.7297** | 0.1579 | 0.6017 | 0.2596 |
| **`0.0500`** | 0.8508 | 0.1453 | 0.4891 | 0.2481 | 0.4316 | 0.7973 | 0.1323 | 0.4647 | 0.2269 |

### 3.4 Key Diagnostic Takeaway
- If a practitioner optimizes for balanced screening precision and recall (Max CV F1 at $p = 0.18$), test recall improves tenfold from **`4.05%` to `41.89%`** (31 true events detected, 96 false alarms, PPV = 24.41%).
- If a practitioner prioritizes clinical screening sensitivity (Max CV F2 at $p = 0.08$, weighting recall 2x over precision), test recall reaches **`72.97%`** (54 true events detected, PPV = 15.79%), slightly outperforming Logistic Regression ($70.27\%$).
- **Conclusion:** The Random Forest algorithm is not broken; the arbitrary threshold of 0.50 was mismatched with clinical utility in low-prevalence cardiovascular screening.

---

## 4. Probability Calibration Assessment

### 4.1 Brier Score Baseline Comparison
In the Phase 5B report, a Brier score of `0.0808` was presented as "exceptional calibration." A rigorous statistical benchmark against constant-prevalence prediction reveals:

$$\text{Brier}_{\text{null}} = \frac{1}{N} \sum_{i=1}^N (y_i - \bar{y}_{\text{train}})^2 \approx p(1-p) = 0.0926 \times (1 - 0.0926) = 0.0842$$

- **Constant Training-Prevalence Baseline Brier Score:** **`0.0842`**
- **Random Forest Test Brier Score:** **`0.0808`**
- **Absolute Improvement:** **`0.0034`**
- **Relative Skill Score ($BSS$):** **`4.04%`**
- **Logistic Regression (Balanced) Brier Score:** **`0.1955`**

**Critique:** While Random Forest avoids the extreme probability inflation seen in balanced Logistic Regression (`0.1955`), its Brier score improvement over an uninformative constant prediction is only **4.04%**. The low raw Brier score is primarily driven by the fact that 90.7% of the cohort does not experience an event, not by superior discrimination at high risk.

### 4.2 Calibration Intercept and Slope (Cox Logistic Calibration)
Regressing true test outcomes on the log-odds of predicted probabilities:

$$\text{logit}(P(Y=1)) = \alpha + \beta \cdot \text{logit}(\hat{p})$$

- **Calibration Intercept ($\alpha$, Ideal = 0.0):** **`-0.9611`**
  - A strongly negative intercept indicates systematic **overestimation of risk**: the model systematically predicts higher probabilities than observed event rates in higher tiers.
- **Calibration Slope ($\beta$, Ideal = 1.0):** **`0.5159`**
  - A slope significantly below 1.0 ($\beta < 1$) is the textbook signature of **probability compression and over-confidence**: predicted probabilities in the extremes are too extreme and require shrinkage toward the empirical mean.
- **Expected Calibration Error (ECE, 10 Bins):** **`0.0253`** (2.53%)
  - Bin $[0.30 - 0.40]$ ($N=24$): Mean Pred = `0.3369`, Observed Rate = `0.2083` (Gap = `0.1285`)
  - Bin $[0.40 - 0.50]$ ($N=10$): Mean Pred = `0.4385`, Observed Rate = `0.1000` (Gap = `0.3385`)

### 4.3 Post-Hoc Calibration Experiment (Training-Only 5-Fold CV)
Using `CalibratedClassifierCV` fit strictly within the training cohort:

| Calibration Method | Test Brier Score | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: |
| **Uncalibrated Baseline** | `0.0808` | `0.7206` | `0.2223` |
| **Sigmoid (Platt Scaling via 5-Fold CV)** | **`0.0799`** | **`0.7469`** | **`0.2449`** |
| **Isotonic Regression (via 5-Fold CV)** | **`0.0794`** | **`0.7443`** | **`0.2262`** |

**Conclusion:** Post-hoc calibration using Platt scaling or isotonic regression on training cross-validation reliably improves both Brier score and ranking discrimination (ROC-AUC $+0.026$) without touching the held-out test partition.

---

## 5. Model Comparison Fairness: `standard_bp` vs. `combined_tree`

Phase 5A evaluated Logistic Regression on `standard_bp` (14 features: raw `SYSBP` and `DIABP`).  
Phase 5B evaluated Random Forest on `combined_tree` (16 features: adding `PULSE_PRESSURE` and `MAP`).

An independent experiment training Random Forest on `standard_bp` (14 features) was conducted to evaluate the exact impact of this discrepancy:

| Metric | Random Forest (`standard_bp`, 14 feats) | Random Forest (`combined_tree`, 16 feats) | Impact of Adding Derived Hemodynamics |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **`0.9109`** | `0.9084` | -0.25% |
| **Sensitivity (Recall)** | `0.0405` | `0.0405` | Identical (3 / 74) |
| **Specificity** | **`1.0000`** | `0.9972` | -0.28% (2 false alarms added) |
| **Precision (PPV)** | **`1.0000`** | `0.6000` | -40.00% |
| **F1-Score** | **`0.0779`** | `0.0759` | -0.0020 |
| **ROC-AUC** | **`0.7350`** | `0.7206` | **-0.0144** (Performance degraded) |
| **PR-AUC** | **`0.2428`** | `0.2223` | **-0.0205** (Performance degraded) |
| **Brier Score** | **`0.0793`** | `0.0808` | **+0.0015** (Calibration degraded) |

### Key Methodological Insight:
1. Adding `PULSE_PRESSURE` and `MAP` to Random Forest **degraded** both ROC-AUC and PR-AUC. Because decision trees make axis-aligned splits on single features, adding exact linear combinations created redundant split opportunities that diluted informative splits on `AGE`, `BMI`, and `SYSBP`.
2. On the identical 14-feature set (`standard_bp`), Random Forest PR-AUC (**`0.2428`**) is equal to Logistic Regression (**`0.2424`**), and the ROC-AUC gap narrows from 0.0442 to 0.0298.
3. Future model comparisons in Phase 5C must evaluate all model families on identical feature sets to maintain controlled experimental benchmarking.

---

## 6. Hemodynamic Collinearity & Feature Redundancy Findings

### 6.1 Mathematical Identities & Correlation Matrix
The 4 blood pressure features exhibit extreme collinearity:

$$\text{PULSE\_PRESSURE} = \text{SYSBP} - \text{DIABP}$$
$$\text{MAP} = \text{DIABP} + \frac{1}{3}(\text{SYSBP} - \text{DIABP}) = \frac{2}{3}\text{DIABP} + \frac{1}{3}\text{SYSBP}$$

| Feature | `SYSBP` | `DIABP` | `PULSE_PRESSURE` | `MAP` |
| :--- | :---: | :---: | :---: | :---: |
| **`SYSBP`** | `1.0000` | `0.7966` | `0.8636` | `0.9430` |
| **`DIABP`** | `0.7966` | `1.0000` | `0.3831` | `0.9524` |
| **`PULSE_PRESSURE`** | `0.8636` | `0.3831` | `1.0000` | `0.6465` |
| **`MAP`** | `0.9430` | `0.9524` | `0.6465` | `1.0000` |

- **Empirical Rank Check:** The rank of the $3,186 \times 4$ blood pressure matrix is exactly **`2`** (2 redundant dimensions).
- **Identity Discrepancy:** The maximum absolute discrepancy across all 3,186 participants is $0.00000000$.

### 6.2 Impact on Gini Importance Dilution
In `RandomForestClassifier`, Gini importance is divided among collinear features:
- `SYSBP`: $10.07\%$
- `MAP`: $9.65\%$
- `PULSE_PRESSURE`: $9.45\%$
- `DIABP`: $7.23\%$
- **Total Combined Hemodynamic Share:** **`36.40%`**

When redundant features are included, individual tree splits alternate arbitrarily among the four proxies depending on minor bootstrap variations, creating the illusion of 4 distinct clinical predictors when only 2 independent dimensions of hemodynamic information exist.

---

## 7. Feature Importance Assessment: Gini vs. Permutation Importance

### 7.1 Gini Importance Sum & Inherent Biases
- **Sum of All 16 Importances:** Exactly **`1.000000`** (Verified).
- **Known Limitations of Gini Impurity (MDI):**
  1. Strongly biased toward continuous variables with high cardinality (`AGE`, `SYSBP`, `BMI`, `TOTCHOL`) because they offer more potential threshold split points.
  2. In-sample measurement: computed on training nodes, which can over-weight features that fit training sample noise.
  3. No causal interpretation: correlation with the outcome does not indicate that intervention on that variable will alter risk.

### 7.2 Permutation Importance Comparison (Training Set, 5 Repeats, ROC-AUC Scoring)

| Feature | Gini Importance Rank | Gini Importance | Permutation ROC-AUC Drop | Permutation Rank |
| :--- | :---: | :---: | :---: | :---: |
| **`AGE`** | 1 | `12.49%` | **`+0.01763`** | **1** |
| **`CIGPDAY`** | 10 | `4.23%` | **`+0.00323`** | **2** |
| **`BMI`** | 3 | `10.03%` | **`+0.00147`** | **3** |
| **`GLUCOSE`** | 7 | `8.06%` | **`+0.00119`** | **4** |
| **`CURSMOKE`** | 14 | `0.91%` | **`+0.00043`** | **5** |
| **`DIABP`** | 9 | `7.23%` | **`+0.00037`** | **6** |
| **`TOTCHOL`** | 4 | `9.79%` | **`+0.00022`** | **7** |
| **`PREVHYP`** | 12 | `2.80%` | **`+0.00016`** | **8** |
| **`PULSE_PRESSURE`** | 6 | `9.45%` | **`+0.00005`** | **9** |
| **`educ`** | 13 | `2.54%` | **`+0.00003`** | **10** |
| **`DIABETES`** | 16 | `0.43%` | **`+0.00001`** | **11** |
| **`BPMEDS`** | 15 | `0.70%` | **`+0.00000`** | **12** |
| **`SYSBP`** | 2 | `10.07%` | **`~0.00000`** | **13** |
| **`MAP`** | 5 | `9.65%` | **`~0.00000`** | **14** |
| **`HEARTRTE`** | 8 | `7.43%` | **`~0.00000`** | **15** |
| **`SEX`** | 11 | `4.21%` | **`~0.00000`** | **16** |

### Critical Permutation Findings:
- **`CIGPDAY` Under-valuation:** Ranked #10 in Gini importance ($4.23\%$) due to low cardinality (many zeros for non-smokers), but ranked **#2 in permutation importance** ($+0.00323$ ROC-AUC drop), confirming smoking intensity as a massive primary risk driver.
- **Collinear Masking in Permutation:** Permuting `SYSBP` or `MAP` individually yielded near-zero performance loss. This occurs because when `SYSBP` values are shuffled, the tree ensemble simply utilizes `MAP`, `PULSE_PRESSURE`, and `DIABP` to recover the blood pressure signal. Redundant features mask each other in single-feature permutation importance.

---

## 8. Test Execution Verification

The complete regression test suite was executed:

```bash
/opt/anaconda3/bin/python3 -m pytest tests/ -v -p no:anyio
/opt/anaconda3/bin/python3 -m compileall -q src tests
```

- **Collected Tests:** 49
- **Passed:** **49**
- **Failed:** **0**
- **Execution Time:** 17.23 seconds
- **Code Compilation:** 0 syntax or bytecode errors across all modules.

---

## 9. Errors, Warnings & Recommended Corrections

### Summary of Audit Statuses

| Audit Check | Status | Description |
| :--- | :---: | :--- |
| **1. Implementation & Architecture** | **PASS** | Strict pipeline encapsulation, zero data leakage, correct cohort filters. |
| **2. Metric Recalculation** | **PASS** | Exact match on all 10 metrics and confusion matrix values. |
| **3. Test Suite & Code Hygiene** | **PASS** | All 49 automated tests passing cleanly. |
| **4. Low Recall Analysis** | **WARNING** | Sensitivity of 4.05% is a thresholding artifact ($p=0.5$ on $9.28\%$ prevalence). |
| **5. Calibration Interpretation** | **WARNING** | Brier score (0.0808) only 4.04% better than null baseline. Slope is 0.5159 (over-confident). |
| **6. Model Comparison Fairness** | **WARNING** | LR used 14 features, RF used 16 features. On 14 features, RF ROC-AUC is higher (0.7350). |
| **7. Collinear Redundancy** | **WARNING** | 4 BP features are rank 2; adding derived hemodynamics degraded tree performance. |
| **8. Feature Importance Interpretation** | **WARNING** | Gini importance biased toward continuous features and masked by collinearity. |

### Prioritized Recommended Corrections (For User Approval)

1. **Refine Documentation Regarding Calibration:**
   - Update `information.md` and `README.md` to note that the Random Forest Brier score of `0.0808` represents a `4.04%` improvement over the naive constant-prevalence baseline (`0.0842`), and that probability compression is present ($\text{slope} = 0.5159$).
2. **Add Standardized 14-Feature Comparison Benchmark:**
   - In documentation, include the apples-to-apples comparison of Random Forest on `standard_bp` (14 features: ROC-AUC `0.7350`, PR-AUC `0.2428`) alongside Logistic Regression to maintain scientific rigor.
3. **Incorporate Training-Based Threshold Optimization in Future Phases:**
   - For Phase 5C (XGBoost) and subsequent model deployment, implement an automated threshold selection step based on training-set cross-validation (e.g. maximizing F2 score for screening sensitivity) so models are not artificially penalized by the default 0.50 cutoff.
4. **Prefer Non-Collinear Feature Sets for Tree Models:**
   - In Phase 5C (XGBoost), prioritize `standard_bp` or evaluate `hemodynamic` separately rather than combining all 4 collinear blood pressure variables into tree models.

---

## 10. Final Readiness Decision

### Decision: **B. PHASE 5B NEEDS MINOR CORRECTIONS**

**Justification:**  
The underlying Python code, preprocessing pipelines, training scripts, test suites, and saved artifacts are technically sound, mathematically verified, reproducible, and completely free of data leakage. No code is broken.

However, the methodological interpretation of the Brier score, the threshold sensitivity causing low recall, and the feature-set disparity between Phase 5A and Phase 5B require clear documentation and formal benchmarking guidelines before proceeding to Phase 5C (XGBoost).

**Next Steps:**
- Do not implement any modifications until explicit approval is granted.
- Upon approval, incorporate the documented refinements into project documentation and proceed cleanly to Phase 5C.
