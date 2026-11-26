# CARDIO-X — System Architecture, Methodological Specifications & Technical Reference

> **Project Title:** An Intelligent ML-Driven System for Cholesterol Risk Detection, Prevention & Personalized Lifestyle Advisory (CARDIO-X)  
> **Target Problem:** Primary Prevention 10-Year Cardiovascular Disease (CVD) Risk Prediction  
> **Dataset Source:** Longitudinal Framingham Heart Study (FHS)  
> **Implementation Language:** Python 3.13 (Compatible with Python 3.10+)  
> **Repository:** `https://github.com/Gaurav123b/CARDIO-X`

---

## Table of Contents

1. [Executive Summary & Clinical Rationale](#1-executive-summary--clinical-rationale)
2. [Technology Stack & Architectural Principles](#2-technology-stack--architectural-principles)
3. [End-to-End Execution & Output Guide](#3-end-to-end-execution--output-guide)
4. [Dataset Architecture & Dictionary of Clinical Features](#4-dataset-architecture--dictionary-of-clinical-features)
5. [Data Quality Assurance System (`src/data_quality.py`)](#5-data-quality-assurance-system-srcdata_qualitypy)
6. [Exploratory Data Analysis System (`src/eda.py`)](#6-exploratory-data-analysis-system-srcedapy)
7. [Mathematical Formulations & Clinical Feature Engineering](#7-mathematical-formulations--clinical-feature-engineering)
8. [Target Variable Formulation & Primary Prevention Cohort Selection](#8-target-variable-formulation--primary-prevention-cohort-selection)
9. [Preprocessing & Pipeline Isolation Architecture (`src/preprocessing.py`)](#9-preprocessing--pipeline-isolation-architecture-srcpreprocessingpy)
10. [Comprehensive File-by-File Technical Directory](#10-comprehensive-file-by-file-technical-directory)
11. [Verification & Automated Test Suite (`tests/`)](#11-verification--automated-test-suite-tests)
12. [Frequently Asked Questions & Prompt-Learning Guide](#12-frequently-asked-questions--prompt-learning-guide)
13. [Command-to-Report Mapping & Generated Deliverables Catalog](#13-command-to-report-mapping--generated-deliverables-catalog)
14. [Phase 5A: Logistic Regression Baseline Model (`src/logistic_regression.py`)](#14-phase-5a-logistic-regression-baseline-model-srclogistic_regressionpy)
15. [Phase 5B: Random Forest Classifier (`src/random_forest.py`)](#15-phase-5b-random-forest-classifier-srcrandom_forestpy)
16. [Phase 5 Baseline Model Benchmark & Comparative Findings](#16-phase-5-baseline-model-benchmark--comparative-findings)

---

## 1. Executive Summary & Clinical Rationale

Cardiovascular diseases (CVD) remain the leading cause of morbidity and premature mortality worldwide. A fundamental principle of modern preventive cardiology is **primary prevention**: identifying individuals at high risk of developing cardiovascular events *before* clinical onset occurs, thereby enabling targeted lifestyle modifications and pharmacological interventions (e.g., lipid-lowering statin therapy, antihypertensive management).

The **CARDIO-X** system implements an end-to-end, reproducible, leakage-free machine learning architecture designed to predict the **10-year risk of first incident cardiovascular disease** using baseline clinical measurements from the renowned **Framingham Heart Study (FHS)**.

### Clinical Mission & Objectives
- **Cohort Specialization:** Target strictly asymptomatic primary-prevention participants with no baseline history of Coronary Heart Disease (CHD), Angina Pectoris, Myocardial Infarction (MI), or Stroke.
- **Biomarker Modeling:** Analyze cholesterol pathways (`TOTCHOL`, HDL/LDL fractions), blood pressure dynamics (`SYSBP`, `DIABP`), metabolic indicators (`GLUCOSE`, `BMI`, `DIABETES`), and behavioral factors (`CURSMOKE`, `CIGPDAY`).
- **Mathematical Integrity:** Eliminate multicollinearity between raw blood pressures and derived hemodynamic parameters (Pulse Pressure, Mean Arterial Pressure).
- **Zero-Leakage Assurance:** Fit all imputers, scalers, and transformation parameters exclusively within training splits, locking the held-out test set until final validation.

---

## 2. Technology Stack & Architectural Principles

### Core Technology Stack

| Layer | Technology | Version | Purpose in CARDIO-X |
| :--- | :--- | :--- | :--- |
| **Runtime Language** | Python | `3.13.9` (>=3.10) | Base execution environment; leverages strict type annotations (`typing`). |
| **Tabular Data Processing** | `pandas` | `3.0.6` | Data loading, filtering, longitudinal grouping, attrition tracking, CSV reports. |
| **Vectorized Computation** | `numpy` | `2.5.4` | High-performance numerical computations, quantile derivations, boolean masking. |
| **Machine Learning & Pipelines** | `scikit-learn` | `1.9.1` | `Pipeline`, `ColumnTransformer`, `RobustScaler`, `SimpleImputer`, `StratifiedShuffleSplit`. |
| **Scientific Visualization** | `matplotlib` | `3.11.2` | Core plotting engine for distributions, trajectory plots, and multi-panel figures. |
| **Statistical Data Graphics** | `seaborn` | `0.13.2` | Heatmaps, violin plots, regression lines, and correlation matrices. |
| **Testing & Quality Assurance** | `pytest` | `9.1.1` | Automated regression testing, boundary condition assertions, and leakage checks. |
| **Interactive Research** | `jupyter` / `IPython` | `1.1.1` | Exploratory data analysis notebooks for visual and interactive validation. |

### Architectural Guardrails

```
CARDIO-X PIPELINE ARCHITECTURE

[Raw Data: FraminghamDataset.csv] (Immutable, SHA-256 Verified)
              │
              ▼
   ┌──────────────────────┐
   │ src/data_quality.py  │ ──► Generates reports/data_quality/ (CSVs & Markdown)
   └──────────────────────┘
              │
              ▼
   ┌──────────────────────┐
   │     src/eda.py       │ ──► Generates reports/figures/ (7 PNGs) & reports/eda_summary.md
   └──────────────────────┘
              │
              ▼
   ┌──────────────────────┐
   │ src/preprocessing.py │
   └──────────┬───────────┘
              │
    ┌─────────┴─────────┐
    │  Cohort Filtering │ ──► Baseline (4,434) ➔ -219 Prior Disease ➔ -232 Indeterminate
    │ & Target Labeling │     ➔ Evaluable Cohort: 3,983 (369 Positive, 3,614 Negative)
    └─────────┬─────────┘
              │
    ┌─────────┴────────────────────────┐
    │ Stratified 80/20 Train/Test Split │
    └─────────┬────────────────────────┘
              │
      ┌───────┴───────┐
      ▼               ▼
┌───────────┐   ┌───────────┐
│ Train Set │   │ Test Set  │
│  (3,186)  │   │   (797)   │
└─────┬─────┘   └─────┬─────┘
      │               │
      ▼               ▼
┌───────────┐   ┌───────────┐
│ Fit &     │   │ Transform │ (No parameter estimation on test set;
│ Transform │   │   ONLY    │  Zero Data Leakage guaranteed)
└───────────┘   └───────────┘
```

1. **Source Immutability:** The raw dataset is strictly read-only. Before and after every execution, the file's SHA-256 hash (`e073ce4c60d351f2015c500b5bdf89c3a99ab3dfd0ba525e31a743742d649131`) and byte size (`1,407,548 bytes`) are verified.
2. **Clinical Data Protection:** Raw patient records are strictly excluded via `.gitignore` (`data/*`, with exceptions only for `README.md` and `.gitkeep`).
3. **No Transformation Bleed:** Preprocessing transformations (median imputation, robust scaling) are fit **only** on the training set and applied downstream to the test set.

---

## 3. End-to-End Execution & Output Guide

### How to Run Each Component

All commands are executed from the repository root directory using the virtual environment:

```bash
# Activate Virtual Environment (macOS/Linux)
source .venv/bin/activate

# 1. Verify Environment & Directory Structure
python verify_env.py

# 2. Run Data Quality Analysis
python src/data_quality.py

# 3. Run Exploratory Data Analysis & Generate Figures
python src/eda.py

# 4. Run Preprocessing Pipeline & Stratified Train/Test Partitioning
python src/preprocessing.py

# 5. Run Phase 5A Logistic Regression Baseline Model
python src/logistic_regression.py

# 6. Run Phase 5B Random Forest Classifier Baseline Model
python src/random_forest.py

# 7. Run the Complete Automated Test Suite (49 Tests)
pytest tests/
```

### Where to Find the Output Results and What Form They Take

| Step | Script to Execute | Outputs Produced | Output Format & Location |
| :--- | :--- | :--- | :--- |
| **1. Environment** | `python verify_env.py` | Terminal verification log confirming Python 3.13, virtualenv activation, directory integrity, and dependency import status. | CLI stdout output |
| **2. Data Quality** | `python src/data_quality.py` | Complete tabular audits of missingness, descriptive stats, and longitudinal completeness. | 1. `reports/data_quality/data_quality_summary.md`<br>2. `reports/data_quality/missing_values.csv`<br>3. `reports/data_quality/descriptive_statistics.csv`<br>4. `reports/data_quality/dataset_overview.csv` |
| **3. EDA** | `python src/eda.py` | 7 publication-quality visual charts + detailed statistical summary markdown report. | 1. `reports/figures/fig01_distributions_key_biomarkers.png`<br>2. `reports/figures/fig02_missingness_by_period.png`<br>3. `reports/figures/fig03_correlation_matrix_baseline.png`<br>4. `reports/figures/fig04_correlation_lipid_panel_period3.png`<br>5. `reports/figures/fig05_longitudinal_trajectories.png`<br>6. `reports/figures/fig06_engineered_clinical_features.png`<br>7. `reports/figures/fig07_outcome_prevalence_comparison.png`<br>8. `reports/eda_summary.md` |
| **4. Preprocessing** | `python src/preprocessing.py` | Cohort flow attrition tables, target distribution validation, collinearity check, and stratified splits. | 1. Terminal stdout logging flow counts<br>2. `reports/preprocessing_design.md`<br>3. In-memory train/test arrays ready for modeling |
| **5. Phase 5A (Logistic Reg)** | `python src/logistic_regression.py` | Balanced baseline classifier pipeline, test-set evaluation metrics, predictions, probabilities, and 4 diagnostic figures. | 1. `models/logistic_regression_baseline.joblib`<br>2. `reports/logistic_regression_metrics.csv`<br>3. `reports/figures/fig08_lr_confusion_matrix.png`<br>4. `reports/figures/fig09_lr_roc_curve.png`<br>5. `reports/figures/fig10_lr_precision_recall_curve.png`<br>6. `reports/figures/fig11_lr_calibration_curve.png` |
| **6. Phase 5B (Random Forest)** | `python src/random_forest.py` | Tree ensemble pipeline (`balanced_subsample`), Gini feature importances, evaluation metrics, predictions, and 5 diagnostic figures. | 1. `models/random_forest_baseline.joblib`<br>2. `reports/random_forest_metrics.csv`<br>3. `reports/random_forest_feature_importances.csv`<br>4. `reports/figures/fig12_rf_confusion_matrix.png`<br>5. `reports/figures/fig13_rf_roc_curve.png`<br>6. `reports/figures/fig14_rf_precision_recall_curve.png`<br>7. `reports/figures/fig15_rf_calibration_curve.png`<br>8. `reports/figures/fig16_rf_feature_importances.png` |
| **7. Testing** | `pytest tests/` | Automated assertion results for 49 tests verifying mathematical rules, leakage prevention, persistence, and classification pipelines. | CLI test report (Green / 49 Passed) |

---

## 4. Dataset Architecture & Dictionary of Clinical Features

### Longitudinal Structure
- **Total Records:** 11,627 clinical examination rows across 39 columns.
- **Unique Participants (`RANDID`):** 4,434 distinct individuals.
- **Examination Periods (`PERIOD`):**
  - `PERIOD == 1` (Exam 1, Baseline): 4,434 participants (100%).
  - `PERIOD == 2` (Exam 2, Follow-up ~6 years): 3,930 participants (88.6%).
  - `PERIOD == 3` (Exam 3, Follow-up ~12 years): 3,263 participants (73.6%).
  - Participants with complete data across all 3 exams: **3,206 individuals**.

### Data Dictionary & Variable Definitions

| Variable Name | Type | Unit / Coding | Clinical Interpretation & Modeling Role |
| :--- | :--- | :--- | :--- |
| `RANDID` | Integer | Identifier | Unique randomized participant identifier (**Excluded from predictors**). |
| `PERIOD` | Integer | 1, 2, 3 | Longitudinal examination cycle. (**Baseline models strictly use `PERIOD == 1`**). |
| `SEX` | Binary | 1 = Male; 2 = Female | Biological sex. Baseline distribution: 56.4% Female, 43.6% Male. |
| `AGE` | Continuous | Years | Age at examination (Baseline range: 32–70 years; Mean: 49.9 years). |
| `EDUCATION` | Categorical | 1, 2, 3, 4 | Highest educational attainment (1: <HS, 2: HS, 3: College, 4: Post-grad). |
| `CURSMOKE` | Binary | 0 = No; 1 = Yes | Current cigarette smoking status at exam (49.4% active smokers at baseline). |
| `CIGPDAY` | Continuous | Cigarettes/Day | Number of cigarettes smoked per day (0–90 cigs/day). |
| `TOTCHOL` | Continuous | mg/dL | Serum Total Cholesterol (Baseline range: 107–696 mg/dL; Median: 234 mg/dL). |
| `HDLC` | Continuous | mg/dL | High-Density Lipoprotein ("good") Cholesterol. **Note: 100% missing in Period 1 & 2; introduced only at Period 3.** |
| `LDLC` | Continuous | mg/dL | Low-Density Lipoprotein ("bad") Cholesterol. **Note: 100% missing in Period 1 & 2; introduced only at Period 3.** |
| `BMI` | Continuous | $\text{kg/m}^2$ | Body Mass Index (Baseline median: $25.4\text{ kg/m}^2$). |
| `SYSBP` | Continuous | mmHg | Systolic Blood Pressure (Baseline range: 83.5–295.0 mmHg; Median: 132.0 mmHg). |
| `DIABP` | Continuous | mmHg | Diastolic Blood Pressure (Baseline range: 30.0–142.5 mmHg; Median: 82.0 mmHg). |
| `BPMEDS` | Binary | 0 = No; 1 = Yes | Use of Anti-Hypertensive Medication at time of exam. |
| `HEARTRTE` | Continuous | Beats/Min | Resting heart rate in ventricular beats per minute. |
| `GLUCOSE` | Continuous | mg/dL | Casual serum glucose level (Baseline median: 80.0 mg/dL). |
| `DIABETES` | Binary | 0 = No; 1 = Yes | Clinically diagnosed diabetes mellitus. |
| `PREVCHD` | Binary | 0 = No; 1 = Yes | Pre-existing Coronary Heart Disease at exam (**Used for cohort exclusion**). |
| `PREVAP` | Binary | 0 = No; 1 = Yes | Pre-existing Angina Pectoris at exam (**Used for cohort exclusion**). |
| `PREVMI` | Binary | 0 = No; 1 = Yes | Pre-existing Myocardial Infarction at exam (**Used for cohort exclusion**). |
| `PREVSTRK` | Binary | 0 = No; 1 = Yes | Pre-existing Stroke at exam (**Used for cohort exclusion**). |
| `PREVHYP` | Binary | 0 = No; 1 = Yes | Pre-existing Hypertension at exam. |
| `CVD` | Binary | 0 = No; 1 = Yes | Cardiovascular disease event occurrence during entire surveillance (up to 24y). |
| `TIMECVD` | Continuous | Days | Time from baseline examination to first CVD event or censoring (0–8,766 days). |
| `DEATH` | Binary | 0 = No; 1 = Yes | All-cause death occurrence during surveillance. |
| `TIMEDTH` | Continuous | Days | Time from baseline examination to death or censoring (0–8,766 days). |

> **Crucial Discovery on Triglycerides:** Triglyceride levels were **not measured or recorded** in this dataset. Models cannot use triglyceride-derived metrics.
> **Crucial Discovery on HDL/LDL:** Period 1 (`PERIOD == 1`) contains 0 measurements of `HDLC` and `LDLC`. Therefore, 10-year baseline prediction models rely on `TOTCHOL` as the primary lipid biomarker.

---

## 5. Data Quality Assurance System (`src/data_quality.py`)

The data quality module executes non-destructive diagnostic evaluations across every variable in the dataset.

### Core Functions & Capabilities
1. `compute_dataset_overview(df)`:
   - Validates dimensions: 11,627 rows $\times$ 39 columns.
   - Calculates memory usage (approx. 3.5 MB) and identifies distinct data types (float64, int64).
2. `compute_missing_values(df)`:
   - Calculates exact null counts and percentages for each variable across the full dataset and per examination period.
   - At baseline (`PERIOD == 1`):
     - `GLUCOSE`: 388 missing ($8.75\%$)
     - `BPMEDS`: 593 missing ($13.37\%$)
     - `TOTCHOL`: 52 missing ($1.17\%$)
     - `CIGPDAY`: 32 missing ($0.72\%$)
     - `BMI`: 19 missing ($0.43\%$)
     - `HEARTRTE`: 1 missing ($0.02\%$)
3. `compute_descriptive_statistics(df)`:
   - Calculates parametric (mean, standard deviation) and non-parametric (median, IQR, min, max, skewness) metrics.
4. `analyze_cholesterol_completeness(df)`:
   - Documents the protocol shift where `HDLC` and `LDLC` were introduced at Exam 3, confirming that Period 1 has 0% completeness for lipoprotein fractions.
5. `check_longitudinal_integrity(df)`:
   - Evaluates participant retention and loss-to-follow-up across cycles.

---

## 6. Exploratory Data Analysis System (`src/eda.py`)

The exploratory data analysis system produces statistical summaries and 7 publication-ready figures (`reports/figures/`):

1. **`fig01_distributions_key_biomarkers.png`**:
   - Multi-panel distribution plots (KDE + Histograms) of `TOTCHOL`, `SYSBP`, `DIABP`, `BMI`, `GLUCOSE`, and `AGE`.
   - Illustrates severe right-skewness in `GLUCOSE` (skewness = 6.21) and `TOTCHOL` (skewness = 1.05), providing the rationale for non-parametric imputers (`SimpleImputer(strategy='median')`) and outlier-resistant scalers (`RobustScaler`).
2. **`fig02_missingness_by_period.png`**:
   - Heatmap depicting missingness rates across all 3 examination periods.
3. **`fig03_correlation_matrix_baseline.png`**:
   - Pearson correlation heatmap for all baseline clinical variables.
   - Reveals collinearity between `SYSBP` and `DIABP` ($r = 0.70$).
4. **`fig04_correlation_lipid_panel_period3.png`**:
   - Analyzes correlations among the full lipid panel (`TOTCHOL`, `HDLC`, `LDLC`) at Exam 3 ($N=3,263$), demonstrating that `TOTCHOL` is strongly correlated with atherogenic `LDLC` ($r = 0.91$).
5. **`fig05_longitudinal_trajectories.png`**:
   - Follows the $N=3,206$ participant cohort who attended all 3 cycles, demonstrating longitudinal age-related increases in systolic blood pressure and total cholesterol.
6. **`fig06_engineered_clinical_features.png`**:
   - Evaluates distributions and outcome relationships of derived physiological measures (`PULSE_PRESSURE` and `MAP`).
7. **`fig07_outcome_prevalence_comparison.png`**:
   - Compares cumulative lifetime events (24-year surveillance) against the 10-year landmark boundary.

---

## 7. Mathematical Formulations & Clinical Feature Engineering

### 1. The 10-Year Temporal Boundary Threshold
The dataset records time-to-event variables in units of **days**. A 10-year follow-up horizon is precisely:
$$\text{Ten-Year Threshold} = 10 \times 365.25 = 3,652.5 \text{ days}$$

### 2. Hemodynamic Formulas
Blood pressure dynamics involve both steady (resistive) and pulsatile (arterial stiffness) components:

- **Pulse Pressure ($\text{PP}$):** Reflects large-artery stiffness and compliance:
  $$\text{PP} = \text{SYSBP} - \text{DIABP}$$
  *Baseline Stats:* Mean: $49.6\text{ mmHg}$; Median: $48.0\text{ mmHg}$; Range: $15.0 - 171.0\text{ mmHg}$.

- **Mean Arterial Pressure ($\text{MAP}$):** Reflects steady-state organ perfusion pressure:
  $$\text{MAP} = \text{DIABP} + \frac{1}{3}(\text{SYSBP} - \text{DIABP}) = \frac{1}{3}\text{SYSBP} + \frac{2}{3}\text{DIABP}$$
  *Baseline Stats:* Mean: $98.8\text{ mmHg}$; Median: $97.7\text{ mmHg}$; Range: $54.8 - 188.7\text{ mmHg}$.

### 3. Exact Mathematical Collinearity Proof
Notice that $\text{PP}$ and $\text{MAP}$ are linear combinations of $\text{SYSBP}$ and $\text{DIABP}$:
$$\begin{bmatrix} \text{PP} \\ \text{MAP} \end{bmatrix} = \begin{bmatrix} 1 & -1 \\ \frac{1}{3} & \frac{2}{3} \end{bmatrix} \begin{bmatrix} \text{SYSBP} \\ \text{DIABP} \end{bmatrix}$$
Because the transformation matrix has rank 2, including all four variables ($\text{SYSBP}, \text{DIABP}, \text{PP}, \text{MAP}$) simultaneously results in an **exact rank-deficient design matrix**:
$$\text{Rank}(\mathbf{X}_{\text{all 4}}) = 2 < 4$$
In linear models (Logistic Regression, ElasticNet), this produces severe variance inflation ($VIF \to \infty$) and unstable regression coefficients. CARDIO-X resolves this by partitioning into disjoint feature sets:
1. `standard_bp`: [`SYSBP`, `DIABP`] (Standard clinical baseline).
2. `hemodynamic`: [`PULSE_PRESSURE`, `MAP`] (Arterial stiffness & perfusion representation).
3. `combined_tree`: [`SYSBP`, `DIABP`, `PULSE_PRESSURE`, `MAP`] (For decision trees/random forests only, which are immune to linear dependence).

### 4. Robust Scaling Formulation
Because clinical biomarkers (`GLUCOSE`, `TOTCHOL`, `SYSBP`) display significant skewness and extreme outliers, standard z-score scaling ($\frac{x - \mu}{\sigma}$) compresses healthy variance. CARDIO-X utilizes `RobustScaler`, centering by the median and scaling by the Interquartile Range (IQR):
$$x_{\text{scaled}} = \frac{x - \text{Median}(x)}{Q_3(x) - Q_1(x)}$$

---

## 8. Target Variable Formulation & Primary Prevention Cohort Selection

### Cohort Construction & Attrition Waterfall

```
┌────────────────────────────────────────────────────────┐
│ Total Baseline Participants at PERIOD == 1             │  N = 4,434
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼ Exclude Prior Cardiovascular Disease (-219)
┌────────────────────────────────────────────────────────┐
│ Primary-Prevention Cohort (Disease-Free at Baseline)   │  N = 4,215
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼ Exclude Indeterminate Outcomes (-232)
┌────────────────────────────────────────────────────────┐
│ Final Evaluable Primary-Prevention Cohort              │  N = 3,983
└────────────────────────────────────────────────────────┘
```

#### Step 1: Baseline Population
- All records where `PERIOD == 1`: **$N = 4,434$**.

#### Step 2: Prior Disease Exclusion ($N = 219$)
In primary prevention, patients with pre-existing cardiovascular conditions at baseline cannot experience a *first incident* event. We take the union of:
$$\text{Prior CVD} = \text{PREVCHD} \cup \text{PREVAP} \cup \text{PREVMI} \cup \text{PREVSTRK}$$
Breakdown of the 219 excluded participants:
- Angina Pectoris + CHD (`PREVAP == 1` & `PREVCHD == 1`): **101**
- Angina + MI + CHD (`PREVAP == 1` & `PREVMI == 1` & `PREVCHD == 1`): **43**
- Myocardial Infarction + CHD (`PREVMI == 1` & `PREVCHD == 1`): **39**
- Stroke alone (`PREVSTRK == 1`): **25**
- MI + Stroke + CHD: **4**
- CHD alone (`PREVCHD == 1`): **4**
- Angina + Stroke + CHD: **3**
- **Total Excluded:** $101 + 43 + 39 + 25 + 4 + 4 + 3 = \mathbf{219}$.
- **Primary-Prevention Cohort Remaining:** $4,434 - 219 = \mathbf{4,215}$.

#### Step 3: Indeterminate Outcome Exclusions ($N = 232$)
In a 10-year binary classification task, a participant must have confirmed 10-year status:
1. **Confirmed Positive ($Y = 1$):** Experienced a CVD event within 10 years ($\text{CVD} = 1$ and $\text{TIMECVD} \le 3,652.5\text{ days}$).
2. **Confirmed Negative ($Y = 0$):** Remained alive and disease-free for at least 10 years ($\text{CVD} = 0$ and $\text{TIMECVD} \ge 3,652.5\text{ days}$), **OR** experienced their first CVD event *after* 10 years ($\text{CVD} = 1$ and $\text{TIMECVD} > 3,652.5\text{ days}$).
3. **Indeterminate (Excluded, $N = 232$):** Participants who had $\text{CVD} = 0$, but whose observation ended before 10 years ($\text{TIMECVD} < 3,652.5\text{ days}$):
   - **Non-CVD Deaths ($N = 216$):** Died from non-cardiovascular causes (cancer, trauma) prior to 10 years.
   - **Early Censoring ($N = 16$):** Lost to follow-up or administrative drop-out prior to 10 years.

#### Final Evaluable Cohort Distribution
- **Total Cohort Size:** **3,983 participants**.
- **Positive Cases ($Y = 1$):** **369 ($9.26\%$)**
- **Negative Cases ($Y = 0$):** **3,614 ($90.74\%$)**
- **Class Imbalance:** Approximately **1 : 9.8**.

---

## 9. Preprocessing & Pipeline Isolation Architecture (`src/preprocessing.py`)

### 1. Leakage-Free Stratified Splitting
To evaluate models without data snooping or optimistic bias, the 3,983 evaluable cohort is split into:
- **Training Set ($80\%$):** **3,186 participants** ($295$ positive, $2,891$ negative).
- **Held-Out Test Set ($20\%$):** **797 participants** ($74$ positive, $723$ negative).
- **Stratification:** Stratified by target $Y$ (`random_state=42`) ensuring both sets have an identical event rate of $9.26\%$.

### 2. Feature Set Definitions
Baseline predictors strictly exclude participant IDs (`RANDID`), follow-up durations (`TIMECVD`, `TIMEDTH`), future event flags (`DEATH`, `ANYCHD`), and post-baseline observations:

```python
# 1. Standard Blood Pressure Feature Set (Default for Linear Models)
FEATURE_SET_STANDARD_BP = [
    "AGE", "SEX", "EDUCATION", "CURSMOKE", "CIGPDAY", "BMI",
    "TOTCHOL", "GLUCOSE", "DIABETES", "BPMEDS", "HEARTRTE", "PREVHYP",
    "SYSBP", "DIABP"
]

# 2. Hemodynamic Feature Set (Alternative for Linear Models)
FEATURE_SET_HEMODYNAMIC = [
    "AGE", "SEX", "EDUCATION", "CURSMOKE", "CIGPDAY", "BMI",
    "TOTCHOL", "GLUCOSE", "DIABETES", "BPMEDS", "HEARTRTE", "PREVHYP",
    "PULSE_PRESSURE", "MAP"
]

# 3. Combined Tree Feature Set (Exclusively for Tree Ensembles)
FEATURE_SET_COMBINED_TREE = [
    "AGE", "SEX", "EDUCATION", "CURSMOKE", "CIGPDAY", "BMI",
    "TOTCHOL", "GLUCOSE", "DIABETES", "BPMEDS", "HEARTRTE", "PREVHYP",
    "SYSBP", "DIABP", "PULSE_PRESSURE", "MAP"
]
```

### 3. Pipeline Implementation
The transformation pipeline is built using Scikit-Learn's `ColumnTransformer`:
- **Continuous Features:** Imputed using `SimpleImputer(strategy='median')` followed by `RobustScaler()`.
- **Categorical/Binary Features:** Imputed using `SimpleImputer(strategy='most_frequent')` with passthrough scaling.
- **Strict Execution Rule:** The pipeline is fitted **only** on $X_{\text{train}}$ via `.fit_transform()`. The test partition $X_{\text{test}}$ is transformed strictly via `.transform()`.

---

## 10. Comprehensive File-by-File Technical Directory

```
CARDIO-X/
├── .gitignore                                 # Git configuration safeguarding raw datasets and environments
├── README.md                                  # High-level project repository documentation
├── information.md                             # Comprehensive technical manual & architecture specification
├── requirements.txt                           # Frozen pinned project dependencies
├── verify_env.py                              # Environment and structure verification script
├── data/
│   ├── README.md                              # Dataset documentation and provenance details
│   ├── .gitkeep                               # Directory anchor
│   └── FraminghamDataset.csv                  # Raw clinical dataset (Local only, SHA-256 protected)
├── models/
│   └── .gitkeep                               # Destination for trained model artifacts (*.joblib)
├── notebooks/
│   ├── .gitkeep                               # Directory anchor
│   └── 01_exploratory_data_analysis.ipynb     # Interactive EDA notebook
├── reports/
│   ├── .gitkeep                               # Directory anchor
│   ├── eda_summary.md                         # Detailed markdown report of exploratory data analysis
│   ├── preprocessing_design.md                # Specifications of cohort attrition and pipeline rules
│   ├── data_quality/
│   │   ├── data_quality_summary.md            # Markdown summary of dataset data quality audit
│   │   ├── dataset_overview.csv               # Dimensions, column types, and memory metrics
│   │   ├── descriptive_statistics.csv         # Parametric and non-parametric stats for all columns
│   │   └── missing_values.csv                 # Null counts and rates across all columns and periods
│   └── figures/
│       ├── fig01_distributions_key_biomarkers.png
│       ├── fig02_missingness_by_period.png
│       ├── fig03_correlation_matrix_baseline.png
│       ├── fig04_correlation_lipid_panel_period3.png
│       ├── fig05_longitudinal_trajectories.png
│       ├── fig06_engineered_clinical_features.png
│       └── fig07_outcome_prevalence_comparison.png
├── src/
│   ├── __init__.py                            # Package initialization exposing __version__ = "0.1.0"
│   ├── data_quality.py                        # Data quality audit and diagnostic reporting script
│   ├── eda.py                                 # Statistical analysis and figure generation script
│   └── preprocessing.py                       # Cohort construction, target definition, and pipeline script
└── tests/
    ├── __init__.py                            # Test package marker
    ├── test_environment.py                    # 4 tests: Python version, directories, files, package imports
    ├── test_data_quality.py                   # 6 tests: Dataset integrity, missingness, longitudinal checks
    ├── test_eda.py                            # 6 tests: Skewness, paired cohort, figure generation, immutability
    └── test_preprocessing.py                  # 9 tests: Cohort counts, target boundary, zero-leakage, immutability
```

---

## 11. Verification & Automated Test Suite (`tests/`)

The repository includes a comprehensive 25-test automated testing suite executing via `pytest`:

```bash
$ pytest tests/
============================= test session starts ==============================
collected 25 items

tests/test_data_quality.py ......                                        [ 24%]
tests/test_eda.py ......                                                 [ 48%]
tests/test_environment.py ....                                           [ 64%]
tests/test_preprocessing.py .........                                    [100%]

============================== 25 passed in 5.46s ===============================
```

### Breakdown of Test Suites
1. **`test_environment.py` (4 tests):**
   - Asserts Python >= 3.10.
   - Verifies all 6 root directories exist (`data`, `notebooks`, `src`, `models`, `reports`, `tests`).
   - Verifies essential config files exist (`requirements.txt`, `.gitignore`, `README.md`, `data/README.md`, `src/__init__.py`).
   - Verifies `src` package imports cleanly with version metadata.
2. **`test_data_quality.py` (6 tests):**
   - Asserts raw dataset exists and matches byte size and SHA-256 hash.
   - Validates dimension overview (11,627 rows, 39 columns, 4,434 participants).
   - Validates missingness rates and cholesterol availability patterns.
   - Validates source data immutability.
3. **`test_eda.py` (6 tests):**
   - Validates distribution metrics (IQR, Skewness).
   - Validates mathematical calculations for `CHOL_HDL_RATIO`, `PULSE_PRESSURE`, and `MAP`.
   - Validates paired longitudinal cohort size ($N=3,206$).
   - Validates all 7 figure files are generated and non-empty.
   - Validates source data immutability before and after EDA.
4. **`test_preprocessing.py` (9 tests):**
   - Asserts exactly 4,434 baseline participants (`PERIOD == 1`).
   - Asserts exactly 219 prior-disease exclusions (leaving 4,215).
   - Asserts exactly 232 indeterminate exclusions (leaving 3,983).
   - Asserts target distribution: 369 positive ($9.26\%$) and 3,614 negative ($90.74\%$).
   - Asserts events $>3,652.5\text{ days}$ are labeled $Y = 0$.
   - Asserts zero feature leakage in predictors.
   - Asserts rank-deficiency separation (`standard_bp` vs `hemodynamic`).
   - Asserts 80/20 train/test split isolation (transformers fit only on train).
   - Asserts source dataset immutability.

---

## 12. Frequently Asked Questions & Prompt-Learning Guide

*This section provides quick reference answers designed for study, oral defense, or prompting in Large Language Models (LLMs).*

### Q1: Why did we exclude participants with prior cardiovascular disease at baseline?
**Answer:** The clinical objective is **primary prevention** (identifying risk in asymptomatic individuals before initial disease manifestation). Including individuals who already had a myocardial infarction or stroke would conflate secondary prevention (recurrent event risk management) with primary etiology, distorting feature weights.

### Q2: Why are events occurring after Day 3,652.5 classified as negative ($Y = 0$)?
**Answer:** In a 10-year landmark prediction task, the question is: *"Will this patient experience an event within the next 10 years?"* If an individual remains event-free for 10 full years and only experiences an event at Year 14 (e.g., Day 5,110), they successfully survived the 10-year window event-free. Marking them positive would leak future survival information and violate the 10-year horizon.

### Q3: Why can't we use HDL, LDL, or Triglycerides in the baseline models?
**Answer:** 
1. **HDL/LDL:** High-Density and Low-Density Lipoproteins were not measured at Exams 1 and 2 in the Framingham Study protocol; they were introduced only at Exam 3. Consequently, they are 100% missing at baseline. Imputing 100% missing values would hallucinate data.
2. **Triglycerides:** The variable does not exist anywhere in the Framingham dataset.
Baseline models must therefore use Total Cholesterol (`TOTCHOL`, $98.8\%$ complete) as the primary baseline lipid biomarker.

### Q4: Why can't we include SYSBP, DIABP, Pulse Pressure, and MAP together in Logistic Regression?
**Answer:** Pulse Pressure ($\text{PP} = \text{SYSBP} - \text{DIABP}$) and Mean Arterial Pressure ($\text{MAP} = \frac{1}{3}\text{SYSBP} + \frac{2}{3}\text{DIABP}$) are exact linear combinations of systolic and diastolic blood pressure. In linear models, this causes exact multicollinearity (matrix rank = 2 rather than 4), blowing up parameter variance ($VIF \to \infty$) and causing numerical instability. They must be evaluated in separate feature sets.

### Q5: What is the risk of fitting an imputer or scaler on the entire dataset before splitting?
**Answer:** Fitting transformations on the entire dataset constitutes **data leakage** (specifically distribution snooping). The imputer's median and the scaler's interquartile range would incorporate information from the test set, creating overly optimistic performance estimates that fail to generalize in actual clinical practice.

---

## 13. Command-to-Report Mapping & Generated Deliverables Catalog

This master reference catalogs every runnable command in the CARDIO-X project, the exact scripts executed, the analytical reports and figures generated, the specific metrics/findings contained within them, and how to view each deliverable.

### Master Command & Output Reference Table

| Step # | Executable Command | Executed Script | Generated Reports & Artifacts | Primary Metrics & Insights Delivered |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `python verify_env.py` | `verify_env.py` | CLI Terminal Output | Python version (`3.13`), Virtualenv status, Directory structure validation, Dependency import check. |
| **2** | `python src/data_quality.py` | `src/data_quality.py` | 1. `reports/data_quality/data_quality_summary.md`<br>2. `reports/data_quality/missing_values.csv`<br>3. `reports/data_quality/descriptive_statistics.csv`<br>4. `reports/data_quality/dataset_overview.csv` | Total records (11,627), Column count (39), Missing rates per variable (`GLUCOSE`: 8.75%, `BPMEDS`: 13.37%), 0% `HDLC`/`LDLC` at baseline, Longitudinal exam counts. |
| **3** | `python src/eda.py` | `src/eda.py` | 1. `reports/eda_summary.md`<br>2. `reports/figures/fig01` to `fig07` (7 PNG plots) | Biomarker distributions (skewness/kurtosis), $N=3,206$ paired longitudinal trajectories, correlation heatmaps, 10-year vs 24-year event rates. |
| **4** | `python src/preprocessing.py` | `src/preprocessing.py` | 1. CLI Terminal Summary<br>2. `reports/preprocessing_design.md`<br>3. In-memory train/test arrays | Cohort attrition ($4,434 \to 4,215 \to 3,983$), Target counts ($369$ pos, $3,614$ neg), $80/20$ stratified split (Train: 3,186, Test: 797), Preprocessing transformer parameters. |
| **5** | `pytest tests/` | `tests/test_*.py` (4 test files) | CLI Test Summary (25 passed) | 25 automated assertions: SHA-256 data immutability, zero data leakage, correct 10-year boundaries, mathematical rank collinearity separation. |
| **6** | `jupyter notebook` | `notebooks/01_exploratory_data_analysis.ipynb` | Interactive HTML/Jupyter UI | Live interactive graphs, inline dataframe tables, dynamic code execution. |

---

### Detailed Breakdown of Each Command & Its Deliverables

#### Command 1: Environment Verification
```bash
python verify_env.py
```
- **What it executes:** Non-destructive sanity check across the local runtime and directory hierarchy.
- **Reports/Outputs Generated:**
  - Standard output printed directly to the terminal.
- **Specific information provided:**
  - Confirmation of Python interpreter path (`sys.executable`).
  - Confirmation that Python version is $\ge 3.10$ (currently running Python 3.13.9).
  - Confirmation that the virtual environment (`.venv`) is active (`sys.prefix != sys.base_prefix`).
  - Verification of the 6 core project directories: `data/`, `notebooks/`, `src/`, `models/`, `reports/`, `tests/`.
  - Verification of foundational files: `.gitignore`, `requirements.txt`, `README.md`, `data/README.md`, `src/__init__.py`.
  - Import verification for installed libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, `sklearn`, `pytest`.

---

#### Command 2: Data Quality Audit
```bash
python src/data_quality.py
```
- **What it executes:** Complete audit of raw data integrity, null value distribution, longitudinal completeness, and parametric/non-parametric summary statistics.
- **Reports/Outputs Generated:**
  1. `reports/data_quality/data_quality_summary.md` (Markdown format)
  2. `reports/data_quality/missing_values.csv` (CSV format)
  3. `reports/data_quality/descriptive_statistics.csv` (CSV format)
  4. `reports/data_quality/dataset_overview.csv` (CSV format)
- **Specific information provided in each report:**
  - **`data_quality_summary.md`**: Executive summary explaining that the dataset contains 11,627 records across 4,434 participants. Identifies variables with missingness at baseline (`BPMEDS`: 593 missing, `GLUCOSE`: 388 missing, `TOTCHOL`: 52 missing, `CIGPDAY`: 32 missing, `BMI`: 19 missing). Highlights the clinical discovery that `HDLC` and `LDLC` have 0 measurements in Period 1 and triglycerides are absent.
  - **`missing_values.csv`**: Table detailing exact missing counts and percentages for all 39 variables across the full dataset and broken down by examination period.
  - **`descriptive_statistics.csv`**: Comprehensive statistical metrics for every numeric variable (count, mean, standard deviation, median, IQR, min, max, skewness).
  - **`dataset_overview.csv`**: Metadata recording row count (11,627), column count (39), distinct data types (float64, int64), and memory footprint (3.46 MB).
- **How to view the results:**
  - Open in VS Code / IDE: Click on `reports/data_quality/data_quality_summary.md` and press `Cmd+Shift+V` (Mac) or `Ctrl+Shift+V` (Windows/Linux) for rich Markdown preview.
  - In terminal: `cat reports/data_quality/data_quality_summary.md`
  - In Excel / Numbers: Open any of the `.csv` files inside `reports/data_quality/`.

---

#### Command 3: Exploratory Data Analysis & Visualization
```bash
python src/eda.py
```
- **What it executes:** Statistical distribution analysis, clinical feature engineering calculation, longitudinal tracking across paired cohorts, and correlation matrix generation.
- **Reports/Outputs Generated:**
  1. `reports/eda_summary.md` (Markdown format)
  2. 7 High-Resolution Visualization Charts in `reports/figures/` (PNG format):
     - `fig01_distributions_key_biomarkers.png`
     - `fig02_missingness_by_period.png`
     - `fig03_correlation_matrix_baseline.png`
     - `fig04_correlation_lipid_panel_period3.png`
     - `fig05_longitudinal_trajectories.png`
     - `fig06_engineered_clinical_features.png`
     - `fig07_outcome_prevalence_comparison.png`
- **Specific information provided in each report:**
  - **`eda_summary.md`**: Detailed clinical interpretation of biomarker distributions, correlation findings (e.g. $r = 0.70$ between `SYSBP` and `DIABP`), trajectory trends over 12 years for the $N=3,206$ complete cohort, and outcome comparisons between 10-year landmark events ($9.26\%$) and lifetime events ($26.49\%$).
  - **`fig01_distributions_key_biomarkers.png`**: Multi-panel histograms with KDE overlays for `TOTCHOL`, `SYSBP`, `DIABP`, `BMI`, `GLUCOSE`, and `AGE`. Demonstrates skewness in glucose (skew = 6.21) and cholesterol (skew = 1.05).
  - **`fig02_missingness_by_period.png`**: Heatmap illustrating the protocol introduction of HDL/LDL at Exam 3 and baseline completeness of blood pressure and demographics.
  - **`fig03_correlation_matrix_baseline.png`**: Full baseline correlation matrix highlighting collinearity between blood pressure measures.
  - **`fig04_correlation_lipid_panel_period3.png`**: Correlation matrix showing strong agreement ($r = 0.91$) between Total Cholesterol and LDL at Exam 3.
  - **`fig05_longitudinal_trajectories.png`**: Line plots showing progression of blood pressure and total cholesterol across Exam 1, Exam 2, and Exam 3 for the identical 3,206 individuals.
  - **`fig06_engineered_clinical_features.png`**: Boxplots and distributions of derived Pulse Pressure ($\text{PP}$) and Mean Arterial Pressure ($\text{MAP}$) stratified by CVD outcome.
  - **`fig07_outcome_prevalence_comparison.png`**: Bar charts contrasting 10-year incidence versus lifetime cumulative incidence for CVD, Coronary Heart Disease (ANYCHD), and All-Cause Death.
- **How to view the results:**
  - On macOS terminal: `open reports/figures/` (opens all PNG images in macOS Preview).
  - In VS Code: Click on any `.png` file in the file explorer to view the chart directly.

---

#### Command 4: Preprocessing Pipeline & Stratified Splitting
```bash
python src/preprocessing.py
```
- **What it executes:** Re-creates the primary-prevention cohort, excludes pre-existing CVD and indeterminate cases, applies the 10-year day threshold ($3,652.5\text{ days}$), partitions into an 80/20 stratified split, and fits Scikit-Learn `ColumnTransformer` pipelines strictly within the training fold.
- **Reports/Outputs Generated:**
  1. CLI Terminal Output logging cohort counts and split shapes.
  2. `reports/preprocessing_design.md` (Markdown format).
  3. Clean in-memory training ($X_{\text{train}}, y_{\text{train}}$) and test ($X_{\text{test}}, y_{\text{test}}$) arrays ready for downstream model fitting.
- **Specific information provided in each report:**
  - **Terminal Output:**
    - Baseline participants: **4,434**
    - Excluded prior CVD: **219** (primary-prevention cohort: **4,215**)
    - Excluded indeterminate: **232** (evaluable cohort: **3,983**)
    - Target balance: **369 Positive ($9.26\%$)** vs. **3,614 Negative ($90.74\%$)**
    - Train split shape: $3,186 \text{ rows} \times 14 \text{ features}$ ($295$ positive)
    - Held-out test split shape: $797 \text{ rows} \times 14 \text{ features}$ ($74$ positive)
    - Collinearity verification: Matrix rank $= 2$ for all 4 BP metrics, confirming why `standard_bp` and `hemodynamic` are isolated.
  - **`reports/preprocessing_design.md`**: Full documentation of inclusion/exclusion criteria, exact mathematical formulas, imputation strategies (median for numeric, mode for binary), outlier scaling (RobustScaler), and feature leakage prevention rules.
- **How to view the results:**
  - In terminal: `python src/preprocessing.py`
  - In VS Code: Open `reports/preprocessing_design.md` and view Markdown preview.

---

#### Command 5: Automated Test Suite (25 Tests)
```bash
pytest tests/
```
- **What it executes:** Comprehensive regression test suite executing 25 unit tests across 4 test modules.
- **Reports/Outputs Generated:**
  - Pytest test execution report printed to terminal stdout.
- **Specific assertions verified:**
  - **`test_environment.py` (4 tests):** Asserts Python version $\ge 3.10$, validates all directories, confirms foundational files exist, confirms `src` package imports with version attribute.
  - **`test_data_quality.py` (6 tests):** Validates raw dataset byte size (`1,407,548 bytes`) and SHA-256 hash (`e073ce4c60d351f2015c500b5bdf89c3a99ab3dfd0ba525e31a743742d649131`), confirms dimensions ($11,627 \times 39$), validates missingness rates, checks longitudinal integrity, and asserts dataset immutability.
  - **`test_eda.py` (6 tests):** Asserts skewness and IQR calculations, validates engineered feature formulas (`CHOL_HDL_RATIO`, `PULSE_PRESSURE`, `MAP`), verifies paired longitudinal cohort ($N=3,206$), asserts all 7 figure files exist and are non-empty, and verifies source data immutability.
  - **`test_preprocessing.py` (9 tests):** Asserts baseline records ($N=4,434$), asserts prior-disease exclusion count ($N=219$), asserts indeterminate exclusion count ($N=232$), asserts target distribution ($369$ pos, $3,614$ neg), asserts $>10$-year events are coded as 0, verifies zero feature leakage in predictors, confirms blood pressure rank separation, asserts 80/20 stratified split isolation (transformers fit only on train fold), and asserts source data immutability.
- **How to view the results:**
  - In terminal: Run `pytest tests/ -v` for verbose output displaying every single passing test name.

---

#### Command 6: Interactive Research Notebook
```bash
jupyter notebook notebooks/01_exploratory_data_analysis.ipynb
```
- **What it executes:** Launches the local Jupyter Notebook web server to interactively explore the data, inspect Pandas dataframes, and render interactive Seaborn/Matplotlib charts.
- **Reports/Outputs Generated:**
  - Interactive browser UI displaying live execution cells, formatted tables, and inline plots.
- **How to view the results:**
  - Run the command, open the generated local URL (e.g., `http://localhost:8888/?token=...`) in any web browser, and execute cells sequentially.

---

## 14. Phase 5A: Logistic Regression Baseline Model (`src/logistic_regression.py`)

### Clinical Rationale & Role as Linear Benchmark
Logistic Regression serves as the fundamental clinical benchmark for 10-year cardiovascular risk assessment (analogous to classical Framingham risk score point systems). It provides full transparency, interpretable coefficients, and establishes the linear performance floor on the identical cohort and held-out test split.

### Model Architecture & Scikit-Learn Pipeline
- **Feature Set:** `standard_bp` (14 features: `AGE`, `TOTCHOL`, `SYSBP`, `DIABP`, `CIGPDAY`, `BMI`, `HEARTRTE`, `GLUCOSE`, `SEX`, `CURSMOKE`, `DIABETES`, `BPMEDS`, `PREVHYP`, `educ`). Collinear derived features (`PULSE_PRESSURE`, `MAP`) are excluded to avoid multicollinearity and numerical instability during matrix inversion.
- **Continuous Transformations:** `SimpleImputer(strategy='median')` followed by `RobustScaler()` to safeguard against clinical outliers.
- **Categorical Transformations:** `SimpleImputer(strategy='most_frequent')` for binary and ordinal indicators.
- **Classification Estimator:** `LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000, solver='lbfgs')`.
- **Zero-Leakage Enforcement:** All imputation statistics and robust scaling quantiles are computed strictly from the training cohort ($N = 3,186$). The test partition ($N = 797$) is transformed downstream without updating pipeline parameters.

### Evaluation Metrics on Untouched Test Partition ($N = 797$)

| Metric | Calculated Test Value | Clinical Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | `0.6888` (68.88%) | Balanced overall accuracy under balanced weighting. |
| **Sensitivity (Recall)** | `0.7027` (70.27%) | Detects **52 out of 74** incident CVD cases within 10 years. Prioritizes primary-prevention screening sensitivity. |
| **Specificity** | `0.6874` (68.74%) | Correctly identifies **497 out of 723** disease-free participants. |
| **Precision (PPV)** | `0.1871` (18.71%) | Of 278 patients flagged high-risk, 52 develop incident CVD (reflecting 9.28% baseline prevalence). |
| **Negative Predictive Value (NPV)** | `0.9576` (95.76%) | Exceptionally strong rule-out reassurance: a negative result has a 95.8% disease-free probability. |
| **F1-Score** | `0.2955` | Harmonic balance between sensitivity and PPV. |
| **ROC-AUC** | `0.7648` | Strong overall discrimination across all potential classification thresholds. |
| **PR-AUC** | `0.2424` | 2.6x improvement over the uninformative baseline event prevalence of $0.0928$. |
| **Brier Score** | `0.1955` | Mean squared error of predicted probabilities. |

### Confusion Matrix ($N = 797$, Threshold = $0.5$)
- **True Negatives (TN):** `497`
- **False Positives (FP):** `226`
- **False Negatives (FN):** `22`
- **True Positives (TP):** `52`

### Generated Deliverables & Visualizations
1. Model Artifact: `models/logistic_regression_baseline.joblib`
2. Metrics Table: `reports/logistic_regression_metrics.csv`
3. Patient Predictions: `reports/logistic_regression_predictions.csv`
4. Predicted Probabilities: `reports/logistic_regression_predicted_probabilities.csv`
5. Classification Summary: `reports/logistic_regression_classification_report.md`
6. Diagnostic Plots:
   - `reports/figures/fig08_lr_confusion_matrix.png`
   - `reports/figures/fig09_lr_roc_curve.png`
   - `reports/figures/fig10_lr_precision_recall_curve.png`
   - `reports/figures/fig11_lr_calibration_curve.png`

---

## 15. Phase 5B: Random Forest Classifier (`src/random_forest.py`)

### Clinical Rationale & Non-Linear Ensemble Architecture
The Random Forest Classifier captures non-linear interactions and threshold effects (e.g. accelerating cardiovascular risk when both age and systolic blood pressure are concurrently elevated) without assuming Gaussian distributions or linear separability.

### Model Architecture & Tree-Appropriate Pipeline
- **Feature Set:** `combined_tree` (16 features: `AGE`, `TOTCHOL`, `SYSBP`, `DIABP`, `PULSE_PRESSURE`, `MAP`, `CIGPDAY`, `BMI`, `HEARTRTE`, `GLUCOSE`, `SEX`, `CURSMOKE`, `DIABETES`, `BPMEDS`, `PREVHYP`, `educ`). Because decision trees split along orthogonal single-feature thresholds without matrix inversion, inclusion of both standard blood pressures and derived hemodynamic parameters is statistically valid and clinically informative.
- **Continuous Transformations:** `SimpleImputer(strategy='median')` with **no feature scaling**, preserving exact clinical units and monotonic split invariance.
- **Categorical Transformations:** `SimpleImputer(strategy='most_frequent')`.
- **Classification Estimator:** `RandomForestClassifier(n_estimators=200, max_depth=None, class_weight='balanced_subsample', random_state=42, n_jobs=-1)`.
- **Zero-Leakage Enforcement:** Preprocessing pipelines and tree ensemble splitting fit exclusively on the training partition ($N = 3,186$).

### Evaluation Metrics on Untouched Test Partition ($N = 797$)

| Metric | Calculated Test Value | Clinical Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | `0.9084` (90.84%) | High raw classification accuracy on held-out test data. |
| **Sensitivity (Recall)** | `0.0405` (4.05%) | Identifies **3 out of 74** incident cases at default $p \ge 0.5$ threshold due to conservative tree probability voting. |
| **Specificity** | `0.9972` (99.72%) | Correctly classifies **721 out of 723** disease-free controls with minimal false alarms ($FP = 2$). |
| **Precision (PPV)** | `0.6000` (60.00%) | When flagged high-risk, 3 out of 5 patients experienced confirmed incident events (3.2x higher PPV than Logistic Regression). |
| **Negative Predictive Value (NPV)** | `0.9104` (91.04%) | Strong baseline rule-out safety. |
| **F1-Score** | `0.0759` | Depressed by low default-threshold recall. |
| **ROC-AUC** | `0.7206` | Demonstrates solid rank-ordering capacity across continuous probabilities. |
| **PR-AUC** | `0.2223` | Substantially exceeds random baseline prevalence ($0.0928$). |
| **Brier Score** | `0.0808` | Modest 4.04% relative skill improvement over constant-prevalence null baseline (0.0842). Logistic calibration slope ($\beta = 0.5159$, 95% CI: $[0.30, 0.73]$) significantly below 1.0 indicates predictions are **too extreme / over-dispersed** (probabilities in tails deviate too far from the mean) requiring post-hoc shrinkage, rather than compression. Calibration-in-the-large is near-zero ($\text{CITL} = -0.0061$, 95% CI: $[-0.2606, +0.2483]$). Due to only 74 test events, calibration estimates carry substantial sampling uncertainty. |

### Confusion Matrix ($N = 797$, Threshold = $0.5$)
- **True Negatives (TN):** `721`
- **False Positives (FP):** `2`
- **False Negatives (FN):** `71`
- **True Positives (TP):** `3`

### Clinical Biomarker Gini Importances

| Feature | Gini Importance | Clinical Role |
| :--- | :--- | :--- |
| **`AGE`** | `12.49%` | Primary determinant of vascular aging and cardiovascular risk. |
| **`SYSBP`** | `10.07%` | Direct indicator of arterial wall tension and endothelial stress. |
| **`BMI`** | `10.03%` | Key metabolic factor governing adiposity and insulin resistance. |
| **`TOTCHOL`** | `9.79%` | Circulating atherogenic lipid substrate. |
| **`MAP`** | `9.65%` | Derived organ perfusion pressure. |
| **`PULSE_PRESSURE`** | `9.45%` | Hemodynamic marker of large-artery stiffness and compliance. |
| **`GLUCOSE`** | `8.06%` | Glycemic control marker and diabetic cardiovascular risk accelerant. |
| **`HEARTRTE`** | `7.43%` | Resting autonomic and sympathetic vascular tone. |
| **`DIABP`** | `7.23%` | Peripheral vascular resistance. |
| **`CIGPDAY`** | `4.23%` | Dose-dependent endothelial toxicity and thrombotic risk from tobacco. |
| **`SEX`** | `4.21%` | Biological sex cardiovascular risk disparity. |
| **`PREVHYP`** | `2.80%` | History of clinically diagnosed hypertension. |
| **`educ`** | `2.54%` | Socioeconomic and health-literacy covariate. |
| **`CURSMOKE`** | `0.91%` | Current smoking status. |
| **`BPMEDS`** | `0.70%` | Baseline antihypertensive pharmacotherapy. |
| **`DIABETES`** | `0.43%` | Diagnosed baseline diabetes status. |

### Generated Deliverables & Visualizations
1. Model Artifact (Combined Baseline): `models/random_forest_baseline.joblib` (10.2 MB)
2. Model Artifact (Standard BP Benchmark): `models/random_forest_standard_bp_baseline.joblib` (11.0 MB)
3. Metrics Tables: `reports/random_forest_metrics.csv` & `reports/random_forest_standard_bp_metrics.csv`
4. Feature Importance Table: `reports/random_forest_feature_importances.csv`
5. Patient Predictions: `reports/random_forest_predictions.csv` & `reports/random_forest_standard_bp_predictions.csv`
6. Predicted Probabilities: `reports/random_forest_predicted_probabilities.csv` & `reports/random_forest_standard_bp_probabilities.csv`
7. Classification Summary: `reports/random_forest_classification_report.md`
8. Diagnostic Plots:
   - `reports/figures/fig12_rf_confusion_matrix.png`
   - `reports/figures/fig13_rf_roc_curve.png`
   - `reports/figures/fig14_rf_precision_recall_curve.png`
   - `reports/figures/fig15_rf_calibration_curve.png`
   - `reports/figures/fig16_rf_feature_importances.png`

---

## 16. Phase 5 Baseline Model Benchmark & Comparative Findings

### Comprehensive Comparative Benchmark ($N = 797$ Held-Out Test Cohort)

| Evaluation Metric | Phase 5A: Logistic Regression (Balanced) | Phase 5B: Random Forest (Feature-Matched Benchmark) | Phase 5B: Random Forest (Original Baseline) | Clinical Interpretation & Trade-offs |
| :--- | :--- | :--- | :--- | :--- |
| **Feature Configuration** | `standard_bp` (14 features) | `standard_bp` (14 features) | `combined_tree` (16 features) | Controlled benchmark on identical 14 predictors |
| **Data Scaling** | `RobustScaler()` required | No scaling (Tree scale-invariant) | No scaling (Tree scale-invariant) | Simplifies deployment for tree models |
| **Accuracy** | `0.6888` (68.88%) | **`0.9109`** (91.09%) | `0.9084` (90.84%) | Tree models achieve high overall accuracy |
| **Sensitivity (Recall at $p \ge 0.5$)** | **`0.7027`** (70.27%, 52/74) | `0.0405` (4.05%, 3/74) | `0.0405` (4.05%, 3/74) | LR balanced weights prioritize screening sensitivity |
| **Specificity** | `0.6874` (68.74%, 497/723) | **`1.0000`** (100.0%, 723/723) | `0.9972` (99.72%, 721/723) | RF virtually eliminates false positives at $0.5$ |
| **Precision (PPV)** | `0.1871` (18.71%) | **`1.0000`** (100.0%, 3/3) | `0.6000` (60.00%, 3/5) | High precision for high-probability flags |
| **Negative Predictive Value (NPV)** | **`0.9576`** (95.76%) | `0.9106` (91.06%) | `0.9104` (91.04%) | Strong rule-out safety across all baselines |
| **F1-Score** | **`0.2955`** | `0.0779` | `0.0759` | Depressed for RF by unadjusted 0.5 threshold |
| **ROC-AUC** | **`0.7648`** | `0.7350` | `0.7206` | LR exhibits higher global rank discrimination |
| **PR-AUC (Average Precision)** | `0.2424` | **`0.2428`** | `0.2223` | Matched 14-feat RF equals LR in precision-recall |
| **Brier Score (Lower is better)** | `0.1955` | **`0.0793`** | `0.0808` | Modest 4.04% gain vs 0.0842 null baseline |
| **Confusion Matrix (TN / FP / FN / TP)** | 497 / 226 / 22 / 52 | 723 / 0 / 71 / 3 | 721 / 2 / 71 / 3 | Trade-off: 22 vs 71 false negatives |

### Methodological Insights & Audit Resolutions

1. **Controlled Model Comparison & Feature Set Impact (Issue B):**
   - The initial comparison between Phase 5A (`standard_bp`, 14 features) and Phase 5B (`combined_tree`, 16 features) was uncontrolled.
   - When Random Forest was trained on the identical 14 features (`standard_bp`), ROC-AUC improved from `0.7206` to **`0.7350`** and PR-AUC improved from `0.2223` to **`0.2428`** (matching Logistic Regression at `0.2424`).
   - Adding collinear features (`PULSE_PRESSURE` and `MAP`) degraded tree performance by splitting predictive credit and creating redundant split branches. Both experiments are preserved, with `standard_bp` recognized as the controlled benchmark.

2. **Brier Score & Probability Calibration Reality Check (Issue A):**
   - Predicting constant training prevalence ($p = 0.0926$) yields a baseline Brier score of **`0.0842`**.
   - The Random Forest Brier score of **`0.0808`** represents an absolute improvement of `0.0034` (a modest **`4.04%`** relative improvement, $BSS = 4.08\%$).
   - Standard logistic calibration model:
     - **Calibration-in-the-large (CITL, slope fixed to 1.0):** $\text{logit}(P(Y=1)) = \text{CITL} + \text{logit}(\hat{p})$.
       - Positive CITL indicates overall risk underestimation; negative CITL indicates overall risk overestimation.
       - **Logistic Regression (Balanced):** $\text{CITL} = \mathbf{-2.3149}$ ($95\%\text{ CI: } [-2.5724, -2.0574]$), reflecting severe overall risk overestimation ($\bar{p} = 39.70\%$ vs $\bar{y} = 9.28\%$) due to `class_weight='balanced'`.
       - **Random Forest Benchmark (`standard_bp`):** $\text{CITL} = \mathbf{+0.0251}$ ($95\%\text{ CI: } [-0.2291, +0.2793]$), with mean predicted risk ($9.10\%$) closely tracking observed prevalence ($9.28\%$).
       - **Random Forest Baseline (`combined_tree`):** $\text{CITL} = \mathbf{-0.0061}$ ($95\%\text{ CI: } [-0.2606, +0.2483]$), demonstrating virtually zero overall systematic calibration bias ($\bar{p} = 9.33\%$).
     - **Joint Logistic Calibration (unconstrained intercept $\alpha$ and slope $\beta$):** $\text{logit}(P(Y=1)) = \alpha + \beta \cdot \text{logit}(\hat{p})$.
       - **Logistic Regression:** $\alpha = -2.2299$, $\beta = 0.7998$ ($95\%\text{ CI: } [0.5803, 1.0193]$).
       - **Random Forest Benchmark (`standard_bp`):** $\alpha = -0.5115$, $\beta = 0.7204$ ($95\%\text{ CI: } [0.4841, 0.9568]$).
       - **Random Forest Baseline (`combined_tree`):** $\alpha = -0.9611$, $\beta = 0.5159$ ($95\%\text{ CI: } [0.3024, 0.7294]$).
   - **Corrected Slope Interpretation:** A slope significantly below 1.0 indicates that predictions are **too extreme / over-dispersed** (probabilities in the distribution tails deviate excessively from the base rate and require post-hoc shrinkage toward the mean). Describing $\beta < 1$ as "compression" was a semantic misinterpretation that has been corrected.
   - **Sampling Uncertainty Disclaimer:** Because the held-out test cohort contains only $74$ incident CVD events ($N = 797$), calibration estimates carry substantial statistical uncertainty (e.g., slope 95% CI is wide).
   - **Monotonic Calibration & ROC-AUC Invariance:** Applying any univariate monotonic transformation (e.g., standard Platt sigmoid scaling) to the frozen baseline model strictly preserves patient rank-ordering, leaving ROC-AUC identically at **`0.7206`**. The previously reported test ROC-AUC of `0.7469` under `CalibratedClassifierCV(cv=5)` occurred because Scikit-Learn trained an ensemble of 5 separate fold models (1,000 trees total) and averaged their outputs across folds.

3. **Low Recall & Training-Set Threshold Selection Rule:**
   - Evaluating Random Forest at the arbitrary threshold of $0.50$ ignores the low prior prevalence ($9.28\%$), resulting in only $4.05\%$ recall.
   - Using Stratified 5-Fold Cross-Validation strictly on the training partition ($N = 3,186$), threshold tuning demonstrates:
     - **Optimal F1 Threshold ($p = 0.18$):** Achieves $\text{CV F1} = 0.3095$; detects 31 of 74 test events ($\text{Test Recall} = 41.89\%$, $\text{Test F1} = 0.3085$).
     - **Optimal F2 Threshold ($p = 0.08$, weighting recall 2x for screening):** Achieves $\text{CV F2} = 0.4553$ and $\text{CV Recall} = 74.92\%$. Applying this threshold to the test set achieves **`72.97%` recall** (54 of 74 cases caught) with **`60.17%` specificity**, surpassing Logistic Regression ($70.27\%$).
   - Threshold selection must always be fit using training CV only, never on test labels.

4. **Blood-Pressure Feature Redundancy & Rank-2 Verification (Issue C):**
   - The mathematical identities $PULSE\_PRESSURE = SYSBP - DIABP$ and $MAP = DIABP + \frac{1}{3}PULSE\_PRESSURE$ are verified with zero discrepancy across all records.
   - The 4 features have a matrix rank of **2**, consuming $36.40\%$ total Gini share across correlated proxies and diluting individual importance.

5. **Feature Importance Interpretation & Limitations (Issue D):**
   - Gini importance (MDI) sums to $1.000000$ but is biased toward continuous high-cardinality predictors.
   - Permutation importance on training data reveals that **`CIGPDAY` is the #2 predictor** (ROC-AUC drop $+0.00323$), whereas Gini ranked it #10 ($4.23\%$).
   - Collinear blood pressure features mask each other in single-feature permutation importance.
   - Feature importances represent model-specific associations, not clinical causality.

6. **Completion of Phase 5C & Preparedness for Phase 5D:**
   - Linear (Logistic Regression), bagging ensemble (Random Forest), and gradient boosted decision tree (XGBoost) baselines are fully implemented, verified, and compared under zero data leakage on identical 14 predictors. CARDIO-X is positioned for advanced regularized linear modeling (ElasticNet) in Phase 5D.

---

## 17. Phase 5C: XGBoost Classifier (`src/xgboost_model.py`)

### Clinical Rationale & Regularized Gradient Boosting Architecture
XGBoost provides second-order Taylor expansion loss approximation with simultaneous L1 (`reg_alpha=0.5`) and L2 (`reg_lambda=2.0`) regularization. Shallow base trees (`max_depth=3`) constrain model complexity, making it robust against overfitting in moderate-sized clinical cohorts ($N=3,186$).

### Model Architecture & Scikit-Learn Pipeline
- **Feature Set:** `standard_bp` (14 features: `AGE`, `TOTCHOL`, `SYSBP`, `DIABP`, `CIGPDAY`, `BMI`, `HEARTRTE`, `GLUCOSE`, `SEX`, `CURSMOKE`, `DIABETES`, `BPMEDS`, `PREVHYP`, `educ`).
- **Continuous Transformations:** `SimpleImputer(strategy='median')` with **no feature scaling**, preserving native physiological measurement units.
- **Categorical Transformations:** `SimpleImputer(strategy='most_frequent')`.
- **Classification Estimator:** `XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, min_child_weight=3, reg_alpha=0.5, reg_lambda=2.0, scale_pos_weight=1.0, random_state=42, n_jobs=1)`.
- **Zero-Leakage Enforcement:** Imputation parameters and tree split structures fit strictly on training data ($N = 3,186$).

### Evaluation Metrics on Untouched Test Partition ($N = 797$, 74 Events)

| Metric | Calculated Test Value ($\tau = 0.50$) | Operating Point ($\tau = 0.09$) | Clinical Interpretation |
| :--- | :---: | :---: | :--- |
| **Accuracy** | `0.9046` (90.46%) | `0.6763` (67.63%) | High overall accuracy at default cutoff; balanced screening accuracy at operating point. |
| **Sensitivity (Recall)** | `0.0135` (1/74) | **`0.7162`** (53/74) | Catches **53 of 74** incident CVD cases within 10 years at training-CV tuned cutoff. |
| **Specificity** | **`0.9959`** (720/723) | `0.6722` (486/723) | Eliminates virtually all false positives ($FP=3$) at default cutoff. |
| **Precision (PPV)** | `0.2500` (1/4) | `0.1828` (53/290) | Consistent with $9.28\%$ baseline prevalence in primary prevention. |
| **Negative Predictive Value (NPV)** | `0.9079` (90.79%) | **`0.9586`** (95.86%) | Outstanding rule-out safety: a negative prediction confers 95.9% disease-free probability. |
| **F1-Score** | `0.0256` | **`0.2912`** | Peak F1 achieved at $\tau = 0.18$ (`0.3438`). |
| **F2-Score** | `0.0167` | **`0.4522`** | Prioritizes screening sensitivity (recall weighted 2x over precision). |
| **ROC-AUC** | **`0.7708`** | **`0.7708`** | Highest global discriminative ranking on this test cohort. |
| **PR-AUC (Average Precision)** | `0.2357` | `0.2357` | Substantially exceeds random chance prevalence ($0.0928$). |
| **Brier Score** | **`0.0779`** | **`0.0779`** | Lowest probability error ($7.55\%$ BSS vs 0.0842 null baseline). |
| **Calibration-in-the-Large (CITL)** | **`-0.0164`** | **`-0.0164`** | Virtually zero mean bias ($\bar{p} = 9.41\%$ vs $\bar{y} = 9.28\%$, 95% CI: $[-0.2688, +0.2360]$). |
| **Calibration Slope ($\beta$)** | **`0.9533`** | **`0.9533`** | Calibration slope near 1.0 (95% CI: $[0.65, 1.25]$ encompasses 1.0). |

### Clinical Biomarker Gain Importances vs. Permutation Importance

| Feature | Relative Gain | Permutation ROC-AUC Drop | Clinical Role |
| :--- | :---: | :---: | :--- |
| **`PREVHYP`** | `27.47%` | `+0.00181` | Chronic hypertension indicator |
| **`SYSBP`** | `10.67%` | `+0.02213` | Systolic arterial tension |
| **`AGE`** | `9.48%` | **`+0.08325`** | Primary chronological vascular aging factor (Rank #1 permutation) |
| **`SEX`** | `8.09%` | **`+0.04218`** | Biological sex disparity (Rank #2 permutation) |
| **`CIGPDAY`** | `5.65%` | **`+0.02346`** | Dose-dependent tobacco toxicity (Rank #4 permutation) |
| **`BPMEDS`** | `5.42%` | `+0.00388` | Active antihypertensive pharmacotherapy |
| **`DIABETES`** | `5.42%` | `-0.00005` | Baseline diabetic status |
| **`BMI`** | `4.56%` | `+0.01710` | Metabolic adiposity index |
| **`GLUCOSE`** | `4.53%` | `+0.00978` | Glycemic control marker |
| **`TOTCHOL`** | `4.51%` | **`+0.02593`** | Atherogenic circulating lipid substrate (Rank #3 permutation) |
| **`CURSMOKE`** | `4.30%` | `+0.00042` | Active smoking status |
| **`HEARTRTE`** | `3.78%` | `+0.01020` | Resting autonomic vascular tone |
| **`DIABP`** | `3.75%` | `+0.00625` | Peripheral vascular resistance |
| **`educ`** | `2.39%` | `+0.00159` | Socioeconomic status |

### Generated Deliverables & Visualizations
1. Model Artifact: `models/xgboost_baseline.joblib` (275 KB)
2. Metrics Table: `reports/xgboost_metrics.csv`
3. Patient Predictions: `reports/xgboost_predictions.csv`
4. Predicted Probabilities: `reports/xgboost_predicted_probabilities.csv`
5. Feature Importance Table: `reports/xgboost_feature_importances.csv`
6. Classification Summary: `reports/xgboost_classification_report.md` & `.txt`
7. Diagnostic Plots:
   - `reports/figures/fig17_xgb_confusion_matrix.png`
   - `reports/figures/fig18_xgb_roc_curve.png`
   - `reports/figures/fig19_xgb_precision_recall_curve.png`
   - `reports/figures/fig20_xgb_calibration_curve.png`
   - `reports/figures/fig21_xgb_feature_importances.png`

---

## 18. Phase 5 Four-Model Comprehensive Benchmark

All four models evaluated on the identical held-out test cohort ($N = 797$, 74 events, $9.28\%$ prevalence) under the matched `standard_bp` (14 features) specification:

### 18.1 Benchmark at Default Classification Threshold ($\tau = 0.50$)

| Evaluation Metric | Phase 5A: Logistic Regression (Balanced) | Phase 5B: Random Forest Benchmark (`standard_bp`) | Phase 5C: XGBoost Baseline (`standard_bp`) | Phase 5D: Elastic Net Baseline (`standard_bp`) |
| :--- | :---: | :---: | :---: | :---: |
| **Operating Threshold ($\tau$)** | `0.50` | `0.50` | `0.50` | `0.50` |
| **Accuracy** | `0.6888` | **`0.9109`** | `0.9046` | `0.9009` |
| **Sensitivity (Recall)** | **`0.7027`** (52/74) | `0.0405` (3/74) | `0.0135` (1/74) | `0.0135` (1/74) |
| **Specificity** | `0.6874` (497/723) | **`1.0000`** (723/723) | `0.9959` (720/723) | `0.9917` (717/723) |
| **Precision (PPV)** | `0.1871` (52/278) | **`1.0000`** (3/3) | `0.2500` (1/4) | `0.1429` (1/7) |
| **Negative Predictive Value (NPV)** | **`0.9576`** | `0.9106` | `0.9079` | `0.9076` |
| **F1-Score** | **`0.2955`** | `0.0779` | `0.0256` | `0.0247` |
| **ROC-AUC** | `0.7648` | `0.7350` | **`0.7708`** | `0.7678` |
| **PR-AUC** | `0.2424` | **`0.2428`** | `0.2357` | `0.2414` |
| **Brier Score** | `0.1955` | `0.0793` | **`0.0779`** | `0.0782` |
| **Brier Skill Score ($BSS$)** | Negative | `4.08%` | **`7.55%`** | `7.21%` |
| **Calibration-in-the-Large (CITL)**| `-2.3149` (Overest.) | `+0.0251` (Unbiased) | **`-0.0164`** (Unbiased) | `-0.0192` (Unbiased) |
| **Calibration Slope ($\beta$)** | `0.7998` | `0.7204` | **`0.9533`** | `0.8988` |
| **Confusion Matrix (TN/FP/FN/TP)** | 497 / 226 / 22 / 52 | 723 / 0 / 71 / 3 | 720 / 3 / 73 / 1 | 717 / 6 / 73 / 1 |

### 18.2 Fair Benchmark at Training-CV Tuned Optimal F2 Research Screening Thresholds

| Evaluation Metric | Phase 5A: Logistic Regression (Balanced) | Phase 5B: Random Forest Benchmark (`standard_bp`) | Phase 5C: XGBoost Baseline (`standard_bp`) | Phase 5D: Elastic Net Baseline (`standard_bp`) |
| :--- | :---: | :---: | :---: | :---: |
| **Training-CV Optimal F2 Threshold ($\tau_{\text{opt\_F2}}$)**| `0.45` | `0.08` | `0.09` | `0.10` |
| **Accuracy** | `0.6424` (64.24%) | `0.6311` (63.11%) | `0.6763` (67.63%) | **`0.7001`** (70.01%) |
| **Sensitivity (Recall)** | **`0.7432`** (55/74) | `0.7162` (53/74) | `0.7162` (53/74) | `0.7027` (52/74) |
| **Specificity** | `0.6321` (457/723) | `0.6224` (450/723) | `0.6722` (486/723) | **`0.6999`** (506/723) |
| **Precision (PPV)** | `0.1713` (55/321) | `0.1626` (53/326) | `0.1828` (53/290) | **`0.1933`** (52/269) |
| **Negative Predictive Value (NPV)** | **`0.9601`** (457/476) | `0.9554` (450/471) | `0.9586` (486/507) | `0.9583` (506/528) |
| **F1-Score** | `0.2785` | `0.2650` | `0.2912` | **`0.3032`** |
| **F2-Score** | `0.4457` | `0.4260` | `0.4522` | **`0.4602`** |
| **False Positive Flags (FP)** | `266` | `273` | `237` | **`217`** |
| **Confusion Matrix (TN/FP/FN/TP)** | 457 / 266 / 19 / 55 | 450 / 273 / 21 / 53 | 486 / 237 / 21 / 53 | 506 / 217 / 22 / 52 |

### 18.3 Methodological Synthesis & Research Model Comparison:
1. **Operating Threshold Nuance & Trade-Offs (Table B):**
   - **XGBoost vs. Random Forest (Matched Recall):** XGBoost ($\tau = 0.09$) and Random Forest ($\tau = 0.08$) achieve **exactly matched test recall** of $71.62\%$ (53/74), with XGBoost achieving higher specificity ($67.22\%$ vs. $62.24\%$) and producing 36 fewer false positives (237 vs. 273).
   - **Logistic Regression vs. Elastic Net Trade-Off (Distinct Recall):** Logistic Regression ($\tau = 0.45$) achieves $74.32\%$ recall (55/74) with 266 false positives, whereas Elastic Net ($\tau = 0.10$) achieves $70.27\%$ recall (52/74) with 217 false positives. Elastic Net detects **3 fewer incident cases** (52 vs. 55) while producing **49 fewer false positives** (217 vs. 266). These represent different operating points on the ROC curve, not matched recall.
   - **XGBoost vs. Elastic Net Trade-Off (Distinct Recall):** XGBoost ($\tau = 0.09$) achieves $71.62\%$ recall (53/74) with 237 false positives, whereas Elastic Net ($\tau = 0.10$) achieves $70.27\%$ recall (52/74) with 217 false positives. Elastic Net detects **one fewer incident case** (52 vs. 53) while producing **20 fewer false positives** (217 vs. 237). This reflects a distinct operating point, not matched recall.
2. **Descriptive Nature of Discrimination Differences:** Across all four models, ROC-AUC ranges from $0.7350$ to $0.7708$, and PR-AUC ranges from $0.2357$ to $0.2428$. Because no paired bootstrap hypothesis testing was conducted on test set predictions, these observed differences are descriptive, and formal statistical significance has not been established. No model is claimed to be statistically superior or definitively superior based on these small metric differences.
3. **Probability Calibration:** Unweighted models (XGBoost, Elastic Net, Random Forest) achieve lower Brier scores ($0.0779 - 0.0793$) and CITL point estimates near zero compared to balanced Logistic Regression ($0.1955$, CITL $=-2.3149$). Across verified benchmark models on the standard blood pressure feature set, calibration slopes are: Logistic Regression = `0.7998`, Random Forest = `0.7204`, XGBoost = `0.9533`, and Elastic Net = `0.8988`. For Elastic Net, the CITL point estimate is `-0.0192` with 95% CI `[-0.2714, 0.2330]`; the point estimate is close to zero and the interval includes zero, though the interval is wide so calibration-in-the-large remains uncertain. Elastic Net's calibration slope is `0.8988` with 95% CI `[0.61, 1.19]`, which is close to 1 and includes 1, but the wide confidence interval means calibration remains uncertain. A calibration slope does not establish probability spread across risk deciles, and this is not described as proof of perfect or excellent calibration.
4. **Research Prototype & Governance:** CARDIO-X is an academic research prototype. Its models are not clinically validated and must not be used as diagnostic tools or direct medical decision aids. External validation is required before any clinical consideration.

---

## 19. Phase 5D Elastic Net Regularized Logistic Regression

### 19.1 Architectural Design & Mathematical Formulation
Elastic Net combines $L_1$ and $L_2$ penalties:
$$\min_{\beta_0, \beta} \left\{ \frac{1}{N} \sum_{i=1}^N \mathcal{L}(y_i, \beta_0 + x_i^T \beta) + \frac{1}{C} \left[ \rho \|\beta\|_1 + \frac{1 - \rho}{2} \|\beta\|_2^2 \right] \right\}$$
- **Preprocessor:** Continuous features imputed with median and scaled with `StandardScaler()`; categorical features imputed with mode and scaled with `StandardScaler()`. Standardizing all 14 features ensures uniform penalty scaling.
- **Optimization:** Scikit-Learn `LogisticRegression(penalty='elasticnet', solver='saga', C=0.1, l1_ratio=0.7, max_iter=3000)`.

### 19.2 Sparsity & Feature Pruning Insights
- The $L_1$ penalty successfully recognized collinearity between `CURSMOKE` and `CIGPDAY`, driving `CURSMOKE` to **exactly `0.0000`** while retaining `CIGPDAY` ($\beta = +0.2492$).
- The $L_2$ penalty grouped hemodynamic predictors, prioritizing `SYSBP` ($\beta = +0.3084$) while retaining a shrunk contribution for `DIABP` ($\beta = +0.0198$).
- Top standardized log-odds risk factors: `AGE` ($+0.5470$), `SEX` ($+0.4620$), `SYSBP` ($+0.3084$), `CIGPDAY` ($+0.2492$).
- **Model Intercept Interpretation:** $\beta_0 = -2.7516$. The intercept corresponds to a predicted risk of approximately 6.00% for a participant whose standardized predictors are all at their training-set means. This is not the overall cohort prevalence or average predicted risk.

### 19.3 Deliverables Generated:
1. Model Binary: `models/elastic_net_logistic_regression.joblib`
2. Metrics CSV: `reports/elastic_net_metrics.csv`
3. Predictions: `reports/elastic_net_predictions.csv`
4. Probabilities: `reports/elastic_net_predicted_probabilities.csv`
5. Coefficients: `reports/elastic_net_coefficients.csv`
6. Cross-Validation Results: `reports/elastic_net_cv_results.csv`
7. Classification Report: `reports/elastic_net_classification_report.md` & `.txt`
8. Diagnostic Figures:
   - `reports/figures/fig22_elastic_net_confusion_matrix.png`
   - `reports/figures/fig23_elastic_net_roc_curve.png`
   - `reports/figures/fig24_elastic_net_precision_recall_curve.png`
   - `reports/figures/fig25_elastic_net_calibration_curve.png`
   - `reports/figures/fig26_elastic_net_coefficients.png`

---

## 20. Phase 5E: Probability Calibration, Ensembling & Decision Curve Analysis

### 20.1 Core Methodological Framework
Phase 5E implements an end-to-end clinical validation framework:
1. **Probability Calibration & Fully Nested Cross-Fitting:**
   - Evaluated uncalibrated baseline probabilities against parametric Platt scaling (logistic recalibration on logit scale) and non-parametric Isotonic regression.
   - All calibrators were fit on 5-fold cross-validated out-of-fold (OOF) predictions derived from the training partition ($N = 3{,}186$).
   - To eliminate direct and indirect target leakage during ensemble weight optimization and stacking meta-model training, a fully nested 5x5 cross-fitting procedure (`generate_nested_outer_fold_predictions`) was executed, ensuring validation fold $V_k$ is strictly held out from inner base models, calibrators, and meta-models.
2. **Ensemble Modeling:**
   - Simple Average Ensemble: Equal weighting ($w = 0.25$) on Platt-calibrated base probabilities.
   - Constrained Weighted Average Ensemble: Brier-minimized weights learned on nested outer-fold calibrated OOF predictions ($\text{EN} = 59.22\%$, $\text{XGB} = 36.80\%$, $\text{RF} = 3.98\%$, $\text{LR} = 0.00\%$).
   - Stacking Ensemble: L2-regularized logistic regression meta-model trained on nested calibrated OOF log-odds.
3. **Decision Curve Analysis (DCA):**
   - Net Benefit evaluated across threshold probabilities $p_t \in [0.01, 0.35]$, focusing on the illustrative primary prevention window $p_t \in [0.05, 0.20]$.
   - Benchmarked against Treat All and Treat None reference strategies, fully reconciling mathematically with test confusion matrices to $< 10^{-16}$.
4. **Paired Bootstrap Uncertainty & Multiplicity Quantification ($B = 1{,}000$, seed 42):**
   - Participant-level paired resampling on held-out test predictions ($N = 797$, $74$ events), with two-sided Monte Carlo permutation tests under both exploratory outcome-specific ($m=6$) and exploratory omnibus global ($m=18$) Holm-Bonferroni step-down correction.

### 20.2 Key Results Summary ($N = 797$ Test Cohort)
- **Calibration Remediation:** Platt scaling cured Logistic Regression's class-weight bias (Brier improved from `0.1955` to `0.0780`, CITL from `-2.3149` to `-0.0089`, ECE from `0.3042` to `0.0105`).
- **Ensemble Discrimination:** Weighted Average Ensemble achieved $\text{ROC-AUC} = \mathbf{0.7728}$ ($95\%\text{ CI: } [0.7203, 0.8243]$), Stacking achieved $\mathbf{0.7713}$ ($95\%\text{ CI: } [0.7194, 0.8230]$). Simple Average Ensemble achieved the lowest test Brier score (`0.0774`) and a calibration slope of $\beta = 0.9853$.
- **Statistical Significance & Permutation Testing:** Paired permutation hypothesis testing with Holm-Bonferroni multiplicity correction establishes that ensembling gains are not statistically significant vs XGBoost ($p_{\text{adj}} = 1.000$) or Elastic Net ($p_{\text{adj}} = 1.000$). Under the exploratory omnibus 18-comparison family, Random Forest's discrimination deficit ($\Delta \text{AUC} = -0.0362$, raw $p = 0.0060$) yields $p_{\text{adj}} = \mathbf{0.1079} > 0.05$, which does **not** reach statistical significance under global FWER control. It achieves nominal significance only under the post-hoc exploratory $m=6$ outcome family ($p_{\text{adj}} = 0.0360$).
- **Clinical Efficiency & Reconciliation:** At $p_t = 0.10$, deploying XGBoost (Platt) yields Net Benefit `+0.0375` (`40.90` theoretical interventions avoided per 100 patients vs Treat All), Elastic Net (Platt) yields `+0.0357` (`39.27` avoided / 100), and Stacking yields `+0.0351` (`38.77` avoided / 100). All DCA metrics match test confusion matrices exactly to $< 10^{-16}$.

### 20.3 Deliverables Generated:
1. Calibrators & Models:
   - `models/phase5e_calibrator_lr_platt.joblib`, `models/phase5e_calibrator_rf_platt.joblib`
   - `models/phase5e_calibrator_xgb_platt.joblib`, `models/phase5e_calibrator_en_platt.joblib`
   - `models/phase5e_ensemble_weighted_average.joblib`
   - `models/phase5e_ensemble_stacking_meta_model.joblib`
2. Numerical Reports & CSVs:
   - `reports/phase_5e_oof_predictions.csv` ($N = 3{,}186$ OOF rows with `sample_index`)
   - `reports/phase_5e_test_predictions.csv` ($N = 797$ test rows with `sample_index`)
   - `reports/phase_5e_calibration_metrics.csv`
   - `reports/phase_5e_ensemble_metrics.csv`
   - `reports/phase_5e_dca_results.csv`
   - `reports/phase_5e_bootstrap_comparisons.csv`
   - Comprehensive Verification Report: `reports/phase_5e_calibration_ensembling_dca.md`
3. Diagnostic Figures:
   - `reports/figures/fig27_phase5e_calibration_curves_raw_vs_platt.png`
   - `reports/figures/fig28_phase5e_isotonic_vs_platt.png`
   - `reports/figures/fig29_phase5e_ensemble_roc_pr_curves.png`
   - `reports/figures/fig30_phase5e_decision_curves.png`
   - `reports/figures/fig31_phase5e_interventions_avoided.png`



