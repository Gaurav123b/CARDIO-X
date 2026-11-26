# CARDIO-X: Phase 5D Elastic Net Logistic Regression Verification & Audit Report

**Document ID:** `PHASE-5D-ELASTICNET-VERIFICATION`  
**Evaluation Role:** Senior Machine Learning Engineer, Biostatistician & Independent Statistical Auditor  
**Primary Outcome:** 10-Year Incident Cardiovascular Disease (`TARGET_10Y_CVD`)  
**Study Cohort:** Framingham Heart Study ($N = 3,983$ evaluable primary prevention participants)  
**Partition Strategy:** Participant-Level 80:20 Split ($N_{\text{train}} = 3,186$, $N_{\text{test}} = 797$)  
**Feature Specification:** 14-Feature Standard Blood Pressure Baseline (`standard_bp`)  
**Status:** Verification Passed & Independently Audited  

---

## 1. Executive Summary & Objective

Phase 5D of the CARDIO-X project implements and evaluates an **Elastic Net regularized Logistic Regression** model for predicting 10-year incident cardiovascular disease (CVD).

The primary research objective is to investigate whether combining:
1. **$L_1$ regularization (LASSO):** Induces feature sparsity, performs automated feature selection, and eliminates collinear predictors (e.g., redundant smoking metrics), and
2. **$L_2$ regularization (Ridge):** Stabilizes parameter estimates under collinearity, groups correlated variables (e.g., systolic and diastolic blood pressure), and shrinks coefficients toward zero without arbitrary variable elimination,

yields improved generalization, superior probability calibration, and enhanced model interpretability compared to the unregularized / unscaled Phase 5A Logistic Regression baseline.

### Key Findings:
- **Optimal Hyperparameters:** Stratified 5-Fold Cross-Validation on the training partition ($N = 3,186$) identified an optimal inverse regularization strength of **$C = 0.1$**, an Elastic Net mixing ratio of **$\text{l1\_ratio} = 0.7$** (70% LASSO / 30% Ridge penalty), and **unweighted loss (`class_weight=None`)**.
- **Cross-Validation Performance:** Achieved training CV ROC-AUC of **`0.7840`**, PR-AUC of **`0.3101`**, and Brier score of **`0.0742`**, outperforming the balanced class-weighting grid search configuration ($\text{CV ROC-AUC} = 0.7832$, $\text{Brier} = 0.1881$).
- **$L_1$ Sparsity & Automated Feature Pruning:** The $L_1$ penalty drove the coefficient of **`CURSMOKE` to exactly `0.0000`**, correctly identifying it as collinear with `CIGPDAY` ($\beta = +0.2492$) and eliminating the binary indicator in favor of continuous dose intensity.
- **Probability Calibration:** The unweighted Elastic Net model achieved an empirical test Brier score of **`0.0782`** ($+7.21\%$ Brier Skill Score over the null baseline), Calibration-in-the-Large (CITL) of **`-0.0192`** ($95\%\text{ CI: } [-0.2714, 0.2330]$), and calibration slope of **`0.8988`** ($95\%\text{ CI: } [0.61, 1.19]$). While resolving the large calibration overestimation of Phase 5A balanced Logistic Regression ($\text{CITL} = -2.3149$), wide confidence intervals mean that calibration remains uncertain in this finite validation sample.
- **Research Screening Performance ($\tau = 0.10$):** At its training-CV-selected threshold ($\tau = 0.10$), Elastic Net catches **$70.27\%$ of test cases (52/74)** with **$69.99\%$ specificity (506/723)** and **217 false positives**. In the research screening comparison (Table B) against Logistic Regression ($\tau = 0.45$, recall $74.32\%$, 55/74 cases, 266 false positives), Elastic Net detects 3 fewer incident cases while producing 49 fewer false positives. These represent distinct operating points across the sensitivity–specificity trade-off, not matched recall.

---

## 2. Model Architecture, Preprocessing & Leakage Prevention

### 2.1 Unified Pipeline Architecture
All data transformations are encapsulated inside a single Scikit-Learn `Pipeline` to ensure zero information leakage from testing partitions:

```
Raw Input (14 features)
   │
   ├── ColumnTransformer:
   │     ├── Continuous Features (8): SimpleImputer(median) ──> StandardScaler()
   │     └── Categorical Features (6): SimpleImputer(mode)   ──> StandardScaler()
   │
   └── LogisticRegression(penalty='elasticnet', solver='saga', C=0.1, l1_ratio=0.7, max_iter=3000)
```

### 2.2 Feature Standardization Rationale
In regularized linear models, the objective function adds a penalty on the magnitude of the coefficient vector:
$$\min_{\beta_0, \beta} \left\{ \frac{1}{N} \sum_{i=1}^N \mathcal{L}(y_i, \beta_0 + x_i^T \beta) + \frac{1}{C} \left[ \rho \|\beta\|_1 + \frac{1 - \rho}{2} \|\beta\|_2^2 \right] \right\}$$
where $\rho = \text{l1\_ratio}$.

If features are left on native clinical scales (e.g., `TOTCHOL` with standard deviation $\approx 44$ mg/dL vs. `PREVHYP` with variance $\approx 0.2$), variables with larger numeric variances would receive artificially small coefficients and escape penalization. By applying `StandardScaler()` fit strictly on the training partition, each feature is standardized to $\mu = 0$ and $\sigma = 1$. Consequently:
1. Every coefficient $\beta_j$ represents the change in log-odds of 10-year CVD risk per **one standard deviation** increase in the predictor.
2. The $L_1$ and $L_2$ penalties apply uniformly and fairly across all 14 clinical covariates.

### 2.3 Mandatory 14 Predictors (`standard_bp`)
In accordance with research protocol constraints, Phase 5D exclusively employs the verified 14 `standard_bp` features:
1. `AGE` (Continuous)
2. `TOTCHOL` (Continuous)
3. `SYSBP` (Continuous)
4. `DIABP` (Continuous)
5. `CIGPDAY` (Continuous)
6. `BMI` (Continuous)
7. `HEARTRTE` (Continuous)
8. `GLUCOSE` (Continuous)
9. `SEX` (Binary)
10. `CURSMOKE` (Binary)
11. `DIABETES` (Binary)
12. `BPMEDS` (Binary)
13. `PREVHYP` (Binary)
14. `educ` (Ordinal)

Derived hemodynamic features (`PULSE_PRESSURE`, `MAP`) were excluded to prevent exact collinearity identities and matrix rank deficiency.

---

## 3. Hyperparameter Optimization & Cross-Validation

Hyperparameter tuning was conducted exclusively on the training cohort ($N = 3,186$) using 5-Fold Stratified Cross-Validation (`random_state=42`).

### 3.1 Grid Specification
- **Inverse Regularization Strength ($C$):** `[0.01, 0.05, 0.1, 0.5, 1.0, 5.0]`
- **Elastic Net Ratio ($\text{l1\_ratio}$):** `[0.1, 0.3, 0.5, 0.7, 0.9]`
- **Class Weighting:** `[None (Unweighted), 'balanced']`
- **Solver Configuration:** `solver='saga'`, `max_iter=3000`, `tol=1e-4`.

### 3.2 Cross-Validation Findings: Unweighted vs. Balanced Loss

| Class Weight Strategy | Best $C$ | Best $\text{l1\_ratio}$ | Training CV ROC-AUC | Training CV PR-AUC | Training CV Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unweighted (`class_weight=None`)** | **`0.1`** | **`0.7`** | **`0.7840`** | **`0.3101`** | **`0.0742`** |
| **Balanced (`class_weight='balanced'`)**| `0.05` | `0.9` | `0.7832` | `0.3068` | `0.1881` |

**Methodological Conclusion:**
Unweighted loss achieved higher discrimination (ROC-AUC `0.7840` vs. `0.7832`) and dramatically superior probability calibration (Brier score `0.0742` vs. `0.1881`). Artificial class re-weighting severely distorts posterior probabilities by forcing the average predicted risk toward $50\%$ in a population where true prevalence is only $9.26\%$. Consequently, the unweighted configuration was frozen for all downstream evaluations.

---

## 4. Threshold Selection Methodology

To avoid test-set snooping, decision thresholds were evaluated exclusively using out-of-fold predicted probabilities generated during 5-fold cross-validation on the training set ($N = 3,186$).

### 4.1 Training CV Threshold Grid Search (Unbiased Candidate Cutoffs)

| Candidate Cutoff ($\tau$) | Training CV Recall | Training CV Specificity | Training CV Precision | Training CV $F_1$ Score | Training CV $F_2$ Score |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | `89.83%` (265/295) | `46.42%` (1342/2891) | `14.61%` | `0.2513` | `0.4426` |
| `0.08` | `77.97%` (230/295) | `64.89%` (1876/2891) | `18.47%` | `0.2987` | `0.4742` |
| `0.09` | `74.58%` (220/295) | `69.11%` (1998/2891) | `19.77%` | `0.3125` | `0.4797` |
| **`0.10` (Selected $\tau_{\text{opt\_F2}}$)** | **`70.85%`** (209/295) | **`72.85%`** (2106/2891) | **`21.03%`** | **`0.3243`** | **`0.4807`** |
| `0.12` | `64.07%` (189/295) | `78.55%` (2271/2891) | `23.36%` | `0.3424` | `0.4751` |
| `0.15` (Selected $\tau_{\text{opt\_F1}}$) | `50.51%` (149/295) | `85.33%` (2467/2891) | `26.00%` | `0.3433` | `0.4250` |
| `0.18` | `40.34%` (119/295) | `89.24%` (2580/2891) | `27.67%` | `0.3283` | `0.3696` |
| `0.20` | `36.95%` (109/295) | `91.53%` (2646/2891) | `30.79%` | `0.3359` | `0.3553` |
| `0.50` (Default) | `6.44%` (19/295) | `99.69%` (2882/2891) | `67.86%` | `0.1176` | `0.0786` |

- **Optimal Screening Threshold:** $\tau_{\text{opt\_F2}} = \mathbf{0.1000}$ achieves the global maximum $F_2$ score of **`0.4807`** (Sensitivity $= 70.85\%$, Specificity $= 72.85\%$).
- The threshold was frozen strictly prior to evaluating the held-out test set.

---

## 5. Held-Out Test Evaluation Results

The final model was fit on the entire training set ($N = 3,186$) with $C = 0.1$, $\text{l1\_ratio} = 0.7$, and evaluated on the untouched test partition ($N = 797$, 74 events, 723 controls).

### 5.1 Test Performance Across Operating Cutoffs

| Evaluation Metric | Default Cutoff ($\tau = 0.50$) | Research Screening Cutoff ($\tau = 0.10$) | Methodological Interpretation |
| :--- | :---: | :---: | :--- |
| **Accuracy** | `0.9009` (90.09%) | `0.7001` (70.01%) | High default accuracy reflects non-event majority |
| **Sensitivity (Recall)** | `0.0135` (1/74) | **`0.7027`** (52/74) | Tuned cutoff detects 52 of 74 incident events |
| **Specificity** | `0.9917` (717/723) | **`0.6999`** (506/723) | Eliminates 70% of false alarms in healthy controls |
| **Precision (PPV)** | `0.1429` (1/7) | **`0.1933`** (52/269) | 1 in 5 flagged participants develops 10-year CVD |
| **Negative Predictive Value (NPV)** | `0.9076` (717/790) | **`0.9583`** (506/528) | High rule-out reassurance ($>95\%$) |
| **F1-Score** | `0.0247` | **`0.3032`** | Harmonic mean of precision and recall |
| **F2-Score** | `0.0165` | **`0.4602`** | Screening objective weighting recall 2x over precision |
| **ROC-AUC** | **`0.7678`** | **`0.7678`** | Threshold-invariant rank discrimination |
| **PR-AUC (Average Precision)** | **`0.2414`** | **`0.2414`** | Average Precision via step-wise recall weighting (Baseline $= 9.28\%$) |
| **Brier Score** | **`0.0782`** | **`0.0782`** | Probability error (Null Baseline $= 0.0842$) |
| **Brier Skill Score ($BSS$)** | **`+7.21%`** | **`+7.21%`** | Relative skill over uninformative prevalence null |
| **Confusion Matrix (TN / FP / FN / TP)**| 717 / 6 / 73 / 1 | 506 / 217 / 22 / 52 | Clear shift toward screening sensitivity |

---

## 6. Probability Calibration Analysis

### 6.1 Calibration Metrics

- **Observed Cohort Prevalence:** `0.0928` ($9.28\%$, 74/797)
- **Mean Predicted Probability:** `0.0943` ($9.43\%$)
- **Calibration-in-the-Large (CITL):** $\mathbf{-0.0192}$ ($95\%\text{ CI: } [-0.2714, +0.2330]$)
  - *Interpretation:* The CITL point estimate is close to zero (-0.0192) and the 95% confidence interval ([-0.2714, 0.2330]) includes zero. However, the confidence interval is wide, meaning that calibration-in-the-large remains uncertain in this finite validation sample.
- **Joint Calibration Intercept ($\alpha$):** `-0.2123`
- **Calibration Slope ($\beta$):** $\mathbf{0.8988}$ ($95\%\text{ CI: } [0.61, 1.19]$)
  - *Interpretation:* Elastic Net's calibration slope is 0.8988 (95% CI: 0.61–1.19), which is close to 1, and the interval includes 1. Across verified benchmark models on the standard blood pressure feature set, calibration slopes are: Logistic Regression = 0.7998, Random Forest = 0.7204, XGBoost = 0.9533, and Elastic Net = 0.8988. However, due to the finite test event count (74 incident events), the confidence interval for Elastic Net (0.61–1.19) is wide, meaning calibration remains uncertain. A calibration slope does not establish probability spread across risk deciles, and this should not be described as proof of perfect or excellent calibration.

### 6.2 Uncertainty and Sample Size Considerations
With 74 positive incident cases in the test set, each calibration decile contains approximately 7–8 positive events. While the overall reliability curve demonstrates close adherence to the 45-degree diagonal, decile-level bins exhibit natural Poisson sampling noise. Wide confidence intervals for CITL ([-0.2714, 0.2330]) and calibration slope ([0.61, 1.19]) reflect sample size limitations and preclude any claim of perfect or definitive calibration.

---

## 7. Model Interpretation & Coefficient Analysis

### 7.1 Standardized Elastic Net Coefficients ($C = 0.1, \text{l1\_ratio} = 0.7$)

| Predictor Feature | Standardized Log-Odds ($\beta_j$) | Odds Ratio per 1-SD ($\exp(\beta_j)$) | Sparsity Status | Biological / Clinical Role |
| :--- | :---: | :---: | :---: | :--- |
| **`AGE`** | **`+0.5470`** | `1.7281` | Retained | Dominant biological driver of vascular senescence |
| **`SEX`** | **`+0.4620`** | `1.5872` | Retained | Biological sex cardiovascular risk disparity |
| **`SYSBP`** | **`+0.3084`** | `1.3612` | Retained | Direct mechanical arterial wall stress |
| **`CIGPDAY`** | **`+0.2492`** | `1.2830` | Retained | Daily tobacco toxin exposure dose |
| **`GLUCOSE`** | **`+0.1751`** | `1.1913` | Retained | Metabolic and glycemic dysregulation |
| **`PREVHYP`** | **`+0.1620`** | `1.1759` | Retained | History of clinically diagnosed hypertension |
| **`TOTCHOL`** | **`+0.1553`** | `1.1680` | Retained | Circulating atherogenic lipid substrate |
| **`BPMEDS`** | **`+0.1291`** | `1.1378` | Retained | Active antihypertensive pharmacotherapy |
| **`BMI`** | **`+0.1137`** | `1.1204` | Retained | Adiposity and metabolic syndrome marker |
| **`DIABP`** | **`+0.0198`** | `1.0200` | Retained (Shrunk) | Peripheral vascular resistance |
| **`DIABETES`** | **`+0.0102`** | `1.0103` | Retained (Shrunk) | Baseline diabetes mellitus |
| **`educ`** | **`-0.0089`** | `0.9911` | Retained (Shrunk) | Health literacy / socioeconomic covariate |
| **`HEARTRTE`** | **`-0.0016`** | `0.9984` | Retained (Shrunk) | Autonomic vascular tone |
| **`CURSMOKE`** | **`+0.0000`** | `1.0000` | **Zeroed Out ($L_1$)**| Binary active smoking indicator |

*Model Intercept:* $\beta_0 = -2.7516$. The intercept corresponds to a predicted risk of approximately 6.00% for a participant whose standardized predictors are all at their training-set means. This is not the overall cohort prevalence or average predicted risk.

### 7.2 Regularization Mechanics & Theoretical Insights
1. **Collinearity Resolution (`CURSMOKE` vs. `CIGPDAY`):**
   In standard unregularized logistic regression, `CURSMOKE` (binary) and `CIGPDAY` (continuous cigarettes/day) compete for shared variance, resulting in inflated standard errors. Elastic Net's $L_1$ penalty successfully recognized that `CURSMOKE` provides redundant qualitative information once `CIGPDAY` is in the model, **shrinking `CURSMOKE` exactly to 0.0000** while preserving the quantitative dose response of `CIGPDAY` ($\beta = +0.2492$).
2. **Hemodynamic Grouping (`SYSBP` vs. `DIABP`):**
   Systolic and diastolic blood pressures are strongly correlated ($r \approx 0.70$). Rather than arbitrarily dropping one (which pure LASSO might do), the $L_2$ Ridge component grouped the predictors, heavily prioritizing `SYSBP` ($\beta = +0.3084$) as the primary mechanical driver of cardiovascular risk while retaining a small positive contribution for `DIABP` ($\beta = +0.0198$).
3. **No Causal Inference:**
   All coefficients represent associative predictive weights under standardization. They do not represent causal effects or clinical trial interventional targets.

---

## 8. Controlled Four-Model Benchmark Comparison

All four algorithms were evaluated on the **identical 797 held-out test participants** under the matched **`standard_bp` (14 features)** specification and participant-level split.

### Table A: Benchmark at Default Classification Threshold ($\tau = 0.50$)

| Evaluation Metric | Phase 5A: Logistic Regression (Balanced) | Phase 5B: Random Forest Benchmark (`standard_bp`) | Phase 5C: XGBoost Baseline (`standard_bp`) | Phase 5D: Elastic Net Baseline (`standard_bp`) | Research Benchmark Analysis at $\tau = 0.50$ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Operating Threshold ($\tau$)** | `0.50` | `0.50` | `0.50` | `0.50` | Unadjusted default classification cutoff |
| **Accuracy** | `0.6888` (68.88%) | **`0.9109`** (91.09%) | `0.9046` (90.46%) | `0.9009` (90.09%) | Unweighted models achieve high accuracy via specificity |
| **Sensitivity (Recall)** | **`0.7027`** (52/74) | `0.0405` (3/74) | `0.0135` (1/74) | `0.0135` (1/74) | LR balanced weights artificially shift sensitivity at 0.50 |
| **Specificity** | `0.6874` (497/723) | **`1.0000`** (723/723) | `0.9959` (720/723) | `0.9917` (717/723) | Unweighted models eliminate nearly all false alarms at 0.50 |
| **Precision (PPV)** | `0.1871` (52/278) | **`1.0000`** (3/3) | `0.2500` (1/4) | `0.1429` (1/7) | Precision is high for extreme probability flags |
| **Negative Predictive Value (NPV)** | **`0.9576`** | `0.9106` | `0.9079` | `0.9076` | High rule-out reassurance across all models |
| **F1-Score** | **`0.2955`** | `0.0779` | `0.0256` | `0.0247` | Depressed by unadjusted 0.50 cutoff on unweighted models |
| **F2-Score** | **`0.4530`** | `0.0502` | `0.0167` | `0.0165` | Prioritizes screening sensitivity |
| **ROC-AUC** | `0.7648` | `0.7350` | **`0.7708`** | `0.7678` | **XGBoost and Elastic Net lead linear & tree families** |
| **PR-AUC (Average Precision)** | `0.2424` | **`0.2428`** | `0.2357` | `0.2414` | Random Forest and LR lead slightly; differences small |
| **Brier Score (Lower is better)** | `0.1955` | `0.0793` | **`0.0779`** | `0.0782` | **Unweighted models achieve vastly superior probability MSE** |
| **Brier Skill Score ($BSS$)** | Negative | `4.08%` | **`7.55%`** | `7.21%` | Relative improvement over prevalence null ($0.0842$) |
| **Calibration-in-the-Large (CITL)** | `-2.3149` (Overestimation) | `+0.0251` (Unbiased) | **`-0.0164`** (Unbiased) | `-0.0192` (Unbiased) | Unweighted models maintain near-zero mean risk bias |
| **Calibration Slope ($\beta$, Ideal = 1.0)**| `0.7998` | `0.7204` | **`0.9533`** | `0.8988` | Elastic Net slope = 0.8988 (95% CI: 0.61–1.19); includes 1.0; calibration uncertain |
| **Confusion Matrix (TN / FP / FN / TP)**| 497 / 226 / 22 / 52 | 723 / 0 / 71 / 3 | 720 / 3 / 73 / 1 | 717 / 6 / 73 / 1 | Trade-off between sensitivity and false positive burden |

---

### Table B: Fair Benchmark at Training-CV Tuned Optimal F2 Research Screening Thresholds

| Evaluation Metric | Phase 5A: Logistic Regression (Balanced) | Phase 5B: Random Forest Benchmark (`standard_bp`) | Phase 5C: XGBoost Baseline (`standard_bp`) | Phase 5D: Elastic Net Baseline (`standard_bp`) | Research Screening Performance Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Training-CV Threshold ($\tau_{\text{opt\_F2}}$)**| `0.45` | `0.08` | `0.09` | `0.10` | Selected strictly on training OOF predictions |
| **Accuracy** | `0.6424` (64.24%) | `0.6311` (63.11%) | `0.6763` (67.63%) | **`0.7001`** (70.01%) | **Elastic Net achieves highest screening accuracy** |
| **Sensitivity (Recall)** | **`0.7432`** (55/74) | `0.7162` (53/74) | `0.7162` (53/74) | `0.7027` (52/74) | **All 4 models detect 52–55 of 74 cases** |
| **Specificity** | `0.6321` (457/723) | `0.6224` (450/723) | `0.6722` (486/723) | **`0.6999`** (506/723) | **Elastic Net achieves highest screening specificity** |
| **Precision (PPV)** | `0.1713` (55/321) | `0.1626` (53/326) | `0.1828` (53/290) | **`0.1933`** (52/269) | **Elastic Net yields lowest false-alarm burden** |
| **Negative Predictive Value (NPV)** | **`0.9601`** (457/476) | `0.9554` (450/471) | `0.9586` (486/507) | `0.9583` (506/528) | High rule-out reassurance ($>95.5\%$) across all models |
| **F1-Score** | `0.2785` | `0.2650` | `0.2912` | **`0.3032`** | Elastic Net achieves highest screening F1 balance |
| **F2-Score** | `0.4457` | `0.4260` | `0.4522` | **`0.4602`** | Elastic Net achieves highest screening F2 score |
| **False Positive Flags (FP)** | `266` | `273` | `237` | **`217`** | **Elastic Net eliminates 49 to 56 false alarms** |
| **Confusion Matrix (TN / FP / FN / TP)**| 457 / 266 / 19 / 55 | 450 / 273 / 21 / 53 | 486 / 237 / 21 / 53 | 506 / 217 / 22 / 52 | Clear false-positive reduction across models |

---

### 8.3 Model Performance Trade-Offs & Research Comparison

1. **Comparison with Phase 5A (Logistic Regression):**
   - **Tuned Screening Comparison (Table B):** In the training-CV-selected screening evaluation, Logistic Regression ($\tau = 0.45$) achieves a recall of $74.32\%$ (55/74) with 266 false positives (specificity $63.21\%$), whereas Elastic Net ($\tau = 0.10$) achieves a recall of $70.27\%$ (52/74) with 217 false positives (specificity $69.99\%$).
   - **Trade-Off Interpretation:** Elastic Net detects **3 fewer incident cases** (52 vs. 55) while producing **49 fewer false positives** (217 vs. 266). These represent different operating points on the ROC curve, not matched recall. Elastic Net must not be described as having matched recall with Logistic Regression.
   - **Default Threshold Comparison (Table A):** At the default $\tau = 0.50$ cutoff, Logistic Regression displayed high recall ($70.27\%$, 52/74) solely because balanced class weighting inflated predicted probabilities upward (mean predicted risk $\approx 40\%$, Brier $= 0.1955$, $\text{CITL} = -2.3149$). In contrast, unweighted Elastic Net at $\tau = 0.50$ reflects cohort prevalence ($9.28\%$), yielding low recall ($1.35\%$, 1/74) but superior probability calibration ($\text{Brier} = 0.0782$, $\text{CITL} = -0.0192$). Comparing default Logistic Regression against tuned Elastic Net is methodologically invalid and is strictly avoided.
2. **Comparison with Phase 5C (XGBoost) and Phase 5B (Random Forest):**
   - **XGBoost vs. Elastic Net Trade-Off (Table B):** XGBoost at its tuned threshold ($\tau = 0.09$) achieves a recall of $71.62\%$ (53/74) with 237 false positives, whereas Elastic Net at its tuned threshold ($\tau = 0.10$) achieves a recall of $70.27\%$ (52/74) with 217 false positives. Elastic Net detects **one fewer incident case** (52 vs. 53) while producing **20 fewer false positives** (217 vs. 237). This reflects a distinct operating point, not matched recall.
   - **Random Forest Comparison (Table B):** Random Forest at its tuned threshold ($\tau = 0.08$) achieves a recall of $71.62\%$ (53/74) with 273 false positives. Elastic Net detects one fewer case (52 vs. 53) with 56 fewer false positives (217 vs. 273).
3. **Statistical Significance of Model Differences:**
   - No paired bootstrap resampling hypothesis test was conducted on test set predictions.
   - The observed differences in discrimination metrics across the four models (ROC-AUC ranging from $0.7350$ to $0.7708$; PR-AUC ranging from $0.2357$ to $0.2428$) are descriptive in nature.
   - Formal statistical significance has not been established. No model is claimed to be statistically superior or definitively superior based on these small observed differences.
   - Confidence intervals for metric differences were not computed and are not claimed.

---

## 9. Automated Test Suite & Compilation Results

The complete CARDIO-X regression test suite was executed:

```bash
python -m compileall -q src tests
pytest -q
```

- **Bytecode Compilation:** Exited `0` with clean compilation across all source and test modules.
- **Automated Test Results:** **73 passed, 0 failed, 45 warnings in 9.60s**.
- **Test Suite Growth:**
  - Phase 5A: 40 tests
  - Phase 5B: 49 tests
  - Phase 5C: 62 tests
  - Phase 5D: **73 tests** (+11 new tests in `tests/test_elastic_net_model.py`).

---

## 10. Deliverables Catalog

All serialized binaries, predictions, metrics tables, and diagnostic figures are verified on disk:

| Deliverable Path | Artifact Type | File Size / Rows | Verification Check |
| :--- | :---: | :---: | :---: |
| [`models/elastic_net_logistic_regression.joblib`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/models/elastic_net_logistic_regression.joblib) | Serialized Pipeline Binary | ~5 KB | Reloads cleanly; bit-exact prediction parity |
| [`reports/elastic_net_metrics.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/elastic_net_metrics.csv) | CSV Metrics Table | 1 row, 34 columns | Comprehensive discrimination & calibration metrics |
| [`reports/elastic_net_predictions.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/elastic_net_predictions.csv) | Test-Set Predictions | 797 rows | Zero nulls; valid binary predictions |
| [`reports/elastic_net_predicted_probabilities.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/elastic_net_predicted_probabilities.csv) | Test-Set Probabilities | 797 rows | Bounded $[0, 1]$; row sums equal 1.0 |
| [`reports/elastic_net_coefficients.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/elastic_net_coefficients.csv) | Feature Coefficients | 14 rows | Standardized log-odds; CURSMOKE = 0.0000 |
| [`reports/elastic_net_cv_results.csv`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/elastic_net_cv_results.csv) | CV Search Grid Results | 60 rows | Full grid of C, l1_ratio, class_weight |
| [`reports/elastic_net_classification_report.md`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/elastic_net_classification_report.md) | Markdown Summary | 20 lines | Detailed classification report |
| [`reports/elastic_net_classification_report.txt`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/elastic_net_classification_report.txt) | Plaintext Report | 8 lines | Standard Scikit-Learn text output |
| [`reports/figures/fig22_elastic_net_confusion_matrix.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig22_elastic_net_confusion_matrix.png) | 300 DPI PNG | Valid PNG | Confusion matrix at $\tau = 0.10$ |
| [`reports/figures/fig23_elastic_net_roc_curve.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig23_elastic_net_roc_curve.png) | 300 DPI PNG | Valid PNG | ROC curve (AUC = 0.7678) |
| [`reports/figures/fig24_elastic_net_precision_recall_curve.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig24_elastic_net_precision_recall_curve.png) | 300 DPI PNG | Valid PNG | Precision-Recall curve (PR-AUC = 0.2414) |
| [`reports/figures/fig25_elastic_net_calibration_curve.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig25_elastic_net_calibration_curve.png) | 300 DPI PNG | Valid PNG | Calibration curve and risk histogram |
| [`reports/figures/fig26_elastic_net_coefficients.png`](file:///Users/gauravkumar/Desktop/projects/CARDIO-X/reports/figures/fig26_elastic_net_coefficients.png) | 300 DPI PNG | Valid PNG | Horizontal bar plot of standardized coefficients |

---

## 11. Research Prototype Limitations & Governance Disclaimers

1. **Academic Research Prototype:** CARDIO-X is an academic research prototype. Its models are not clinically validated and must not be used as diagnostic tools or direct medical decision aids. External validation is required before any clinical consideration.
2. **No Clinical Validation:** The models are **not clinically validated** and do not possess regulatory clearance (e.g., FDA 510(k), CE mark). They must not be deployed as clinical diagnostic devices, medical software, or direct decision aids in clinical practice.
3. **Mandatory External Validation:** Prospective external validation across modern, geographically diverse, multi-ethnic patient cohorts is strictly required prior to any clinical consideration.
4. **Historical Cohort Characteristics:** Models were trained and evaluated exclusively on historical Framingham Heart Study data (predominantly White, middle-class European-ancestry cohort from Massachusetts enrolled mid-20th century). Generalizability to modern diverse populations remains unverified.
5. **Competing Risks:** Indeterminate participants who died of non-CVD causes before 10 years ($N = 216$) were excluded under a landmark primary-prevention framework rather than modeled via cause-specific hazard or Fine-Gray subdistribution survival methods.

---

## 12. Final Completion Decision

### **A. PHASE 5D COMPLETE — READY FOR PHASE 5E.**

Phase 5D Elastic Net Logistic Regression model development, hyperparameter selection, cross-validation threshold tuning, held-out test evaluation, coefficient sparsity analysis, and diagnostic visualization are fully complete with zero data leakage. All 73 automated tests pass cleanly. Deliverable metrics, predictions, and test parity have been audited and verified.
