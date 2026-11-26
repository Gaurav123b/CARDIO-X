# CARDIO-X Phase 6: Stage 1 — Revised Dataset Feasibility Audit & Multi-Disease Lipid Architecture

**Project:** CARDIO-X — Advanced Multi-Disease Prediction System with Enhanced Cholesterol Analysis  
**Dataset:** Framingham Heart Study Long-Term Dataset (`data/FraminghamDataset.csv`, $N = 11{,}627$ records, $4{,}434$ unique participants)  
**Phase:** Phase 6 — Stage 1 Mandatory Approval Gate (Reconciled & Finalized)  
**Author:** Senior Machine Learning Engineer, Python Developer, and Research Software Engineer  
**Date:** November 2026  
**Status:** **STAGE 1 REVISED & RECONCILED AUDIT COMPLETE — AWAITING EXPLICIT USER APPROVAL BEFORE STAGE 2**  

---

## 1. Executive Summary & Audit Reconciliations

In strict adherence to project research governance, this revised Stage 1 document addresses all audit requirements and reconciles all reported cohort, feature-set, and participant counts. **Zero models have been trained, retrained, or modified.** All Phase 5 model artifacts, datasets, splits, and reports remain 100% untouched with verified bitwise SHA-256 digests.

### Key Audit Reconciliations:
1. **Reconciliation of Cohort & Sample Size Terminology:** We resolve the apparent discrepancies among the numbers $3{,}263$, $3{,}026$, $2{,}595$, $2{,}414$, $2{,}236$, and $1{,}807$ by explicitly distinguishing the distinct filtering stages (from raw attendees down to complete cases).
2. **Period 3 Landmark Follow-up Validity:** Confirmed that all time-to-event columns (`TIMECVD`, `TIMESTRK`, etc.) represent elapsed days from Examination 1 ($TIME = 0$). Defining Examination 3 as a new prediction index date ($T_{\text{index}} = \text{TIME}$ at Exam 3), post-index follow-up extends up to **$5{,}018.0$ days ($13.74$ years)** with a median of **$4{,}376.0$ days ($12.0$ years)**. Valid 10-year follow-up post-Period 3 is thus mathematically and epidemiologically confirmed.
3. **Structured Cholesterol Feature Combinations:** Avoids indiscriminate pooling of collinear lipid parameters ($r > 0.90$) by specifying five distinct, biologically justified combinations (Standard Lipoprotein panel, Atherogenic Non-HDL panel, Atherogenic Ratio panel, Orthogonal Compartment panel, and Full Regularized panel).
4. **Primary-Prevention Eligibility Enforcement:** Documented prior disease is an **exclusion gate** (determining cohort eligibility), never an internal regression predictor.
5. **Clear Prediction Interface Design:** Removes unsupported clinical labels ("High Risk / Clinical Attention Recommended") in favor of numerical predicted probabilities, model-specific decision thresholds, and research-only binary classifications ("Disease" vs. "No Disease").

---

## 2. Reconciled Cohort & Feature-Set Counts: Full Attrition Dissection

### 2.1 Why the Different Numbers Exist: The 5-Level Population Hierarchy
In longitudinal epidemiologic analysis, sample sizes differ depending on the stage of the attrition pipeline. The previously reported numbers describe five distinct, nested populations:

```
Level 1: All Period 3 Examination Attendees (N = 3,263)
   │     [All participants attending Exam 3, regardless of health status or follow-up]
   │     - Complete lipid panel measured (HDLC + LDLC + TOTCHOL): N = 3,026 (92.74%)
   │     - Complete cases across all 16 clinical + lipid features: N = 2,236 (68.53%)
   ▼
Level 2: Disease-Free (Eligible) Landmark Population (N = 2,854 for CVD)
   │     [Excludes N = 409 prevalent CVD cases occurring on or before Exam 3]
   ▼
Level 3: 10-Year Evaluable Landmark Population (N = 2,595 for CVD)
   │     [Excludes N = 259 participants censored < 10 years without event]
   │     (256 died of competing non-CVD causes; 3 lost to follow-up)
   ▼
Level 4: Lipid-Measured 10-Year Evaluable Benchmark Population (N = 2,414 for CVD)
   │     [Excludes N = 181 evaluable participants with unmeasured HDL or LDL]
   │     - Incident CVD events within 10 years: N = 372 (15.41%)
   │     - Confirmed 10-year non-events: N = 2,042 (84.59%)
   ▼
Level 5: Complete-Case Subset of the Evaluable Benchmark (N = 1,807 for CVD)
         [Excludes N = 607 participants with missing clinical features]
         (GLUCOSE: 333, BPMEDS: 334, educ: 58, BMI: 8, CIGPDAY: 7 missing)
```

### 2.2 Mathematical Reconciliation of the Reported Numbers
- **$3{,}263$ participants:** Total raw attendee count for Examination 3 (`PERIOD == 3`).
- **$3{,}026$ participants:** Attendees in Level 1 with measured `HDLC`, `LDLC`, and `TOTCHOL` ($92.74\%$). Unmeasured lipids were never collected and cannot be imputed.
- **$2{,}595$ participants:** Total evaluable 10-year CVD primary-prevention cohort at Level 3 (regardless of lipid availability).
  $$\text{Calculation: } 3{,}263 \text{ (Total)} - 409 \text{ (Prevalent CVD)} - 259 \text{ (Censored } <10\text{y)} = 2{,}595$$
- **$2{,}414$ participants:** Total evaluable 10-year CVD benchmark cohort at Level 4 with measured lipids.
  $$\text{Calculation: } 2{,}595 \text{ (Evaluable CVD)} - 181 \text{ (Unmeasured Lipids)} = 2{,}414$$
- **$2{,}236$ participants:** Complete cases for the 16-feature set measured in the **entire unfiltered Period 3 attendee population** (Level 1, $N = 3{,}263$) before excluding prevalent or censored cases.
- **$1{,}807$ participants:** Complete cases for the 16-feature set inside the **evaluable lipid benchmark cohort** (Level 5 inside Level 4, $N = 2{,}414$). With training-fold median imputation of routine clinical features, the full sample of **$2{,}414$ evaluable participants** is preserved.

### 2.3 Exact Feature-Set Definitions, Variable Lists & Mathematical Dependencies

To prevent any ambiguity regarding feature selection and model architecture, the six evaluated feature combinations are formally defined below:

| Feature Set | Feature Count | Exact Predictor Column Names | Mathematical Dependencies & Collinearity Notes |
|---|:---:|---|---|
| **Set 1: Primary Clinical Baseline** | **14** | `AGE`, `SEX`, `CURSMOKE`, `CIGPDAY`, `educ`, `BPMEDS`, `PREVHYP`, `HEARTRTE`, `TOTCHOL`, `BMI`, `DIABETES`, `GLUCOSE`, `SYSBP`, `DIABP` | **Standard Phase 5 baseline model.** Contains `PREVHYP` (prevalent hypertension). Does **NOT** contain `HDLC`, `LDLC`, or derived lipids. |
| **Set 2: Standard Lipoprotein Panel** | **16** | Set 1 (14 features) + `HDLC`, `LDLC` | Biological lipid fractionation. Evaluated on lipid-measured benchmark ($N=2,414$). Moderate correlation ($r \approx 0.65$ between TOTCHOL and LDLC). |
| **Set 3: Atherogenic Non-HDL Panel** | **16** | Set 1 (14 features) + `HDLC`, `NON_HDL` | Derived feature: $\text{NON\_HDL} = \text{TOTCHOL} - \text{HDLC}$. Mathematically dependent with TOTCHOL and HDLC. Handled via regularized models. |
| **Set 4: Atherogenic Ratio Panel** | **16** | Set 1 (14 features) + `HDLC`, `CHOL_RATIO` | Derived feature: $\text{CHOL\_RATIO} = \frac{\text{TOTCHOL}}{\text{HDLC}}$. Non-linear mathematical dependency. Division-by-zero protected ($\text{HDLC} > 0$). |
| **Set 5: Orthogonal Compartment Panel** | **15** | Set 1 without `TOTCHOL` (13 features) + `HDLC`, `NON_HDL` | **Eliminates exact collinearity.** Replaces TOTCHOL with its two non-overlapping additive components: Anti-Atherogenic ($\text{HDLC}$) and Atherogenic ($\text{NON\_HDL}$). |
| **Set 6: Full Regularized Lipid Panel** | **18** | Set 1 (14 features) + `HDLC`, `LDLC`, `NON_HDL`, `CHOL_RATIO` | Contains multiple mathematical dependencies. **NOT orthogonal.** Exclusively evaluated with L2-penalized regressors (Elastic Net) and tree ensembles (RF/XGB). |

---

## 3. Comprehensive Multi-Disease & Feature-Set Audit Table

For every candidate disease outcome and every proposed feature set, the table below reports the complete attrition and sample sizes:

| Outcome | Feature Set | 1. Total P3 | 2. Eligible (No Prev) | 3. Valid Post-P3 FU | 4. Measured Lipids | 5. Complete Cases | 6. Imputed N | 7. Events $\le 10\text{y}$ | 8. Confirmed Non-Events | 9. Competing Deaths | 10. Censored $<10\text{y}$ |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Overall CVD (CVD)** | Set 1: Baseline 14 | 3,263 | 2,854 | 2,595 | 2,414 | 1,823 | 2,595 | 398 | 2,197 | 256 | 259 |
| | Set 2: Standard Lipids (14+HDL+LDL) | 3,263 | 2,854 | 2,595 | 2,414 | 1,807 | 2,414 | 372 | 2,042 | 236 | 239 |
| | Set 3: Atherogenic Non-HDL (14+HDL+NonHDL) | 3,263 | 2,854 | 2,595 | 2,414 | 1,807 | 2,414 | 372 | 2,042 | 236 | 239 |
| | Set 4: Atherogenic Ratio (14+HDL+Ratio) | 3,263 | 2,854 | 2,595 | 2,414 | 1,807 | 2,414 | 372 | 2,042 | 236 | 239 |
| | Set 5: Orthogonal Compartment (13+HDL+NonHDL) | 3,263 | 2,854 | 2,595 | 2,414 | 1,807 | 2,414 | 372 | 2,042 | 236 | 239 |
| | Set 6: Full Regularized Panel (18 feats) | 3,263 | 2,854 | 2,595 | 2,414 | 1,807 | 2,414 | 372 | 2,042 | 236 | 239 |
| **Coronary Heart Disease (ANYCHD)** | Set 1: Baseline 14 | 3,263 | 2,903 | 2,593 | 2,410 | 1,820 | 2,593 | 410 | 2,183 | 307 | 310 |
| | Set 2: Standard Lipids (14+HDL+LDL) | 3,263 | 2,903 | 2,593 | 2,410 | 1,803 | 2,410 | 378 | 2,032 | 283 | 286 |
| | Sets 3–6: Alternative Lipid Panels | 3,263 | 2,903 | 2,593 | 2,410 | 1,803 | 2,410 | 378 | 2,032 | 283 | 286 |
| **Stroke (STROKE)** | Set 1: Baseline 14 | 3,263 | 3,194 | 2,690 | 2,505 | 1,902 | 2,690 | 176 | 2,514 | 501 | 504 |
| | Set 2: Standard Lipids (14+HDL+LDL) | 3,263 | 3,194 | 2,690 | 2,505 | 1,886 | 2,505 | 163 | 2,342 | 456 | 459 |
| | Sets 3–6: Alternative Lipid Panels | 3,263 | 3,194 | 2,690 | 2,505 | 1,886 | 2,505 | 163 | 2,342 | 456 | 459 |
| **Hospitalized MI (HOSPMI)** | Set 1: Baseline 14 | 3,263 | 3,105 | 2,643 | 2,460 | 1,867 | 2,643 | 161 | 2,482 | 458 | 462 |
| | Set 2: Standard Lipids (14+HDL+LDL) | 3,263 | 3,105 | 2,643 | 2,460 | 1,850 | 2,460 | 147 | 2,313 | 415 | 419 |
| | Sets 3–6: Alternative Lipid Panels | 3,263 | 3,105 | 2,643 | 2,460 | 1,850 | 2,460 | 147 | 2,313 | 415 | 419 |
| **Hard MI / Fatal CHD (MI_FCHD)** | Set 1: Baseline 14 | 3,263 | 3,105 | 2,733 | 2,536 | 1,917 | 2,733 | 271 | 2,462 | 368 | 372 |
| | Set 2: Standard Lipids (14+HDL+LDL) | 3,263 | 3,105 | 2,733 | 2,536 | 1,900 | 2,536 | 242 | 2,294 | 339 | 343 |
| | Sets 3–6: Alternative Lipid Panels | 3,263 | 3,105 | 2,733 | 2,536 | 1,900 | 2,536 | 242 | 2,294 | 339 | 343 |
| **Angina (ANGINA)** | Set 1: Baseline 14 | 3,263 | 3,003 | 2,534 | 2,361 | 1,797 | 2,534 | 219 | 2,315 | 466 | 469 |
| | Set 2: Standard Lipids (14+HDL+LDL) | 3,263 | 3,003 | 2,534 | 2,361 | 1,781 | 2,361 | 208 | 2,153 | 423 | 426 |
| | Sets 3–6: Alternative Lipid Panels | 3,263 | 3,003 | 2,534 | 2,361 | 1,781 | 2,361 | 208 | 2,153 | 423 | 426 |
| **Hypertension (HYPERTEN)** | Set 1: Baseline 14 | 3,263 | 1,308 | 1,196 | 1,118 | 863 | 1,196 | 413 | 783 | 112 | 112 |
| | Set 2: Standard Lipids (14+HDL+LDL) | 3,263 | 1,308 | 1,196 | 1,118 | 852 | 1,118 | 392 | 726 | 104 | 104 |
| | Sets 3–6: Alternative Lipid Panels | 3,263 | 1,308 | 1,196 | 1,118 | 852 | 1,118 | 392 | 726 | 104 | 104 |

---

## 4. Methodological Safeguards for Missing Values & Imputation

1. **Unmeasured Lipids vs. Routine Clinical Missingness:**
   - In Examination Periods 1 and 2, HDL and LDL were never measured. They **cannot and must not be median-imputed** or back-propagated.
   - In Examination Period 3, participants without measured lipids ($N=237$) cannot be included in lipid-enhanced models. They are not assigned synthetic lipid numbers.
   - Clinical features (`GLUCOSE`, `BPMEDS`, `BMI`, `educ`) that were part of the standard examination protocol can have legitimate random missingness. These are imputed using `SimpleImputer(strategy='median')` fit **strictly inside training folds**.
2. **Identical Benchmark Evaluation:**
   - When evaluating whether adding fractionated lipids improves prediction over the baseline 14 features in Period 3, both models will be evaluated on the **exact same 2,414 evaluable participants** in the exact same test split.

---

## 5. UI Presentation & Clinical Eligibility Gate

1. **Eligibility Gate:**  
   Prior disease questions screen out individuals who are ineligible for primary-prevention risk equations. If prior CVD, stroke, MI, or angina is reported, the interface displays:
   > **Cohort Ineligibility Notice:**  
   > *The CARDIO-X 10-Year Primary-Prevention model is not applicable. The patient has established pre-existing cardiovascular disease. Primary prevention equations are calibrated exclusively for individuals free of baseline CVD. Consult secondary prevention management guidelines.*
2. **Prediction Display Rules:**  
   - Exact numerical predicted probability (e.g., `14.2%`).
   - Validated model threshold (e.g., `0.098`).
   - Research-only binary outcome: `Predicted event` vs. `Predicted no event`.
   - Distinct display for Standard Clinical CVD vs. Lipid-Enhanced CVD.
   - When Phase 6 models are pending training, display: `"Model not yet available — Phase 6 validation pending."`
   - Mandatory disclaimer:
     > *"This tool is an academic research prototype based on the Framingham dataset. Its predictions are not medical diagnoses and must not be used to make treatment or clinical decisions. External validation is required."*

---

## 6. Request for Stage 1 Approval Gate Sign-Off

The reconciled Stage 1 Feasibility Audit is complete. **Zero models have been trained.** 

We await your review and explicit approval before commencing **Stage 2 (Model Development)**.
