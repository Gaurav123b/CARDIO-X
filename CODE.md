# CODE.md — CARDIO-X Technical Code Explanation

This document explains the actual Python implementation of **CARDIO-X** based on the repository source code. It is designed as a clear, concise reference for explaining how the data pipeline, machine learning models, calibration, multi-disease inference, tests, and Streamlit dashboard work together.

---

## 1. Main Python Files

| File | Role | Key Functions / Classes | Inputs & Outputs | Connects To |
| :--- | :--- | :--- | :--- | :--- |
| `src/preprocessing.py` | Constructs the Phase 4 primary-prevention cohort, extracts leak-free features, creates model-tailored preprocessors, and performs 80/20 stratified splitting. | `build_primary_prevention_cohort()`, `extract_feature_sets()`, `create_preprocessor()`, `split_dataset()`, `run_preprocessing_pipeline()` | **In:** `data/FraminghamDataset.csv` <br>**Out:** Evaluable cohort (`N=3,983`), `X_train`/`X_test`, `ColumnTransformer`, `reports/preprocessing_design.md` | All Phase 5A–5E training modules (`logistic_regression.py`, `random_forest.py`, `xgboost_model.py`, `elastic_net_model.py`, `calibration_ensembling_dca.py`) |
| `src/logistic_regression.py` | Phase 5A baseline Logistic Regression training, evaluation, and diagnostic plotting. | `build_logistic_regression_pipeline()`, `evaluate_classification_model()`, `save_artifacts()`, `run_phase_5a_experiment()` | **In:** `standard_bp` (14 features) <br>**Out:** `models/logistic_regression_baseline.joblib`, metrics CSVs, 4 plots | `calibration_ensembling_dca.py`, `phase_5f_prediction.py` |
| `src/random_forest.py` | Phase 5B Random Forest baseline training, 5-fold CV threshold evaluation, and `standard_bp` benchmark. | `build_random_forest_pipeline()`, `evaluate_classification_model()`, `evaluate_training_cv_thresholds()`, `run_phase_5b_experiment()`, `run_standard_bp_benchmark()` | **In:** `combined_tree` (16 features) or `standard_bp` (14 features) <br>**Out:** `models/random_forest_baseline.joblib`, `models/random_forest_standard_bp_baseline.joblib`, metrics CSVs, 5 plots | `calibration_ensembling_dca.py`, `phase_5f_prediction.py` |
| `src/xgboost_model.py` | Phase 5C XGBoost baseline training, 5-fold CV threshold sweep, calibration diagnostics, and plotting. | `build_xgboost_pipeline()`, `compute_calibration_metrics()`, `evaluate_training_cv_thresholds()`, `train_and_evaluate_xgboost()` | **In:** `standard_bp` (14 features) <br>**Out:** `models/xgboost_baseline.joblib`, metrics CSVs, 5 plots | `calibration_ensembling_dca.py`, `phase_5f_prediction.py` |
| `src/elastic_net_model.py` | Phase 5D Elastic Net Logistic Regression with `StandardScaler` preprocessing and 5-fold CV grid search. | `create_elastic_net_preprocessor()`, `build_elastic_net_pipeline()`, `tune_elastic_net_hyperparameters()`, `train_and_evaluate_elastic_net()` | **In:** `standard_bp` (14 features) <br>**Out:** `models/elastic_net_logistic_regression.joblib`, CV grid CSV, metrics CSVs, plots | `calibration_ensembling_dca.py`, `phase_5f_prediction.py` |
| `src/calibration_ensembling_dca.py` | Phase 5E probability calibration, ensemble modeling, nested CV, Decision Curve Analysis (DCA), and bootstrap/permutation testing. | `PlattCalibrator`, `IsotonicCalibrator`, `SimpleAverageEnsemble`, `WeightedAverageEnsemble`, `StackingMetaModel`, `calculate_dca()`, `cross_fit_calibrators_on_oof()`, `generate_nested_outer_fold_predictions()`, `compute_paired_bootstrap_comparisons()` | **In:** Phase 5A–5D pipelines & `X_train`/`X_test` <br>**Out:** Calibrator/ensemble `.joblib` files, DCA & bootstrap CSVs | `phase_5f_prediction.py` |
| `src/phase_5f_prediction.py` | Phase 5F unified individual patient inference engine with strict input validation and CLI support. | `CardioXPredictor`, `PatientValidationError`, `CANONICAL_FEATURES`, `TRAINING_RANGES` | **In:** Patient dictionary (14 canonical features) <br>**Out:** Calibrated and raw risk probabilities across 11 supported model options | `app.py` |
| `src/phase_6_multidisease_data.py` | Extracts Period 3 landmark cohorts for 7 outcomes with fractionated lipids (`HDLC`, `LDLC`, `NON_HDL`, `CHOL_RATIO`). | `extract_period3_cohort()`, `get_stratified_train_test_split()`, `get_feature_types_for_set()`, `OUTCOME_CONFIGS`, `FEATURE_SETS` | **In:** Framingham CSV <br>**Out:** Outcome-specific `X_train`, `X_test`, `y_train`, `y_test` | `src/phase_6_models.py` |
| `src/phase_6_models.py` | Phase 6 training, 5-fold CV, Platt calibration, F2 threshold tuning, and evaluation for 7 disease models. | `SigmoidPlattCalibrator`, `build_pipeline()`, `find_optimal_threshold()`, `train_cv_calibrate()`, `run_phase_6_cvd_lipid_benchmark()`, `run_phase_6_disease_models()` | **In:** Period 3 cohorts <br>**Out:** 7 `.joblib` bundles (`phase6_cvd_lipid_enhanced.joblib` + 6 disease models), benchmark CSVs | `src/phase_6_multidisease_predictor.py` |
| `src/phase_6_multidisease_predictor.py` | Phase 6 inference engine for the 7 lipid-enhanced / disease-specific models with `HYPERTEN` eligibility gating. | `Phase6MultiDiseasePredictor`, `predict_disease()`, `predict_all_diseases()` | **In:** Patient dictionary + optional `hdl`, `ldl` <br>**Out:** Per-disease calibrated probability, threshold, decision, or `ineligible`/`None` status | `app.py` |
| `app.py` | Patient-facing Streamlit web application combining baseline clinical status detection with Phase 5F & Phase 6 predictions. | `get_predictor()`, `get_phase6_predictor()`, `validate_patient_inputs()`, `main()` | **In:** Interactive form / sidebar presets <br>**Out:** Rule-based Layer 1 status cards + Layer 2 calibrated probability cards | End user browser (`http://localhost:8501`) |

---

## 2. Actual Code Workflow

1. **Dataset Loading:** Raw Framingham data (`data/FraminghamDataset.csv`) is read into a Pandas DataFrame without mutating the source file (verified via SHA-256 checks in `run_preprocessing_pipeline()`).
2. **Data Cleaning & Cohort Filtering:**
   - **Phase 4/5 (`build_primary_prevention_cohort`):** Keeps baseline records (`PERIOD == 1`, `N=4,434`), removes participants with prior CVD (`PREVCHD`, `PREVAP`, `PREVMI`, `PREVSTRK == 1`, `-219`), removes indeterminate cases lost or dying of non-CVD causes before 10 years (`-232`), and labels `TARGET_10Y_CVD` (`1` if `CVD == 1` and `TIMECVD <= 3652.5`, else `0`) leaving `N=3,983` (`369` positives, `3,614` negatives).
   - **Phase 6 (`extract_period3_cohort`):** Uses Period 3 (`PERIOD == 3`) as the landmark index date, excludes prevalent cases for each specific outcome, enforces a 10-year post-index window (`0 < delta_t <= 3652.5`), and filters to participants with measured `HDLC`, `LDLC`, and `TOTCHOL`.
3. **Feature Preparation:**
   - `extract_feature_sets()` converts `SEX` from `1/2` to `1/0` (`1=Male, 0=Female`) and builds `standard_bp` (14 features), `hemodynamic` (replaces `SYSBP`/`DIABP` with `PULSE_PRESSURE` and `MAP`), and `combined_tree` (16 features).
   - Phase 6 computes derived lipids `NON_HDL = TOTCHOL - HDLC` and `CHOL_RATIO = TOTCHOL / HDLC`.
4. **Train-Test Split:** Data is split 80% training / 20% held-out test (`random_state=42`) using `StratifiedShuffleSplit` (Phase 5: `3,186` train / `797` test) or `train_test_split(..., stratify=y)` (Phase 6).
5. **Missing Value Handling & Scaling (Inside Pipeline):** All imputers, scalers, and encoders are encapsulated inside a Scikit-Learn `Pipeline` (`ColumnTransformer`) and fit **strictly on training folds** to prevent data leakage.
6. **Model Training:** Four Phase 5 base models (Logistic Regression, Random Forest, XGBoost, Elastic Net) and seven Phase 6 Elastic Net models are fit on training data, using 5-fold stratified CV on `X_train` for hyperparameter/threshold tuning.
7. **Evaluation:** Models are evaluated on the untouched held-out test set using ROC-AUC, PR-AUC, Brier Score, Brier Skill Score, sensitivity, specificity, precision, NPV, F1, F2, CITL, calibration slope, and ECE.
8. **Calibration & Ensembling:** Raw model probabilities are recalibrated using `PlattCalibrator` / `SigmoidPlattCalibrator` or `IsotonicCalibrator`, and combined via `SimpleAverageEnsemble`, `WeightedAverageEnsemble`, and `StackingMetaModel`.
9. **Prediction:** `CardioXPredictor` and `Phase6MultiDiseasePredictor` validate incoming patient inputs, assemble DataFrames in the exact training feature order, run `.predict_proba()`, apply Platt calibration, and compare against thresholds.
10. **Dashboard:** `app.py` collects inputs via a Streamlit form, validates them on submit, displays Layer 1 (current clinical status rules) and Layer 2 (calibrated ML risk cards), and suppresses all result cards until the user clicks Predict.

---

## 3. Preprocessing Techniques

### Median Imputation (Numerical Features)
- **Implementation:** `SimpleImputer(strategy="median")` inside `ColumnTransformer` (`src/preprocessing.py`, `src/elastic_net_model.py`, `src/phase_6_models.py`).
- **What it means & why:** Replaces missing values in continuous columns (e.g., `GLUCOSE`, `TOTCHOL`, `CIGPDAY`, `BMI`, `HEARTRTE`) with the median of the training fold. Median is used instead of the mean because clinical biomarkers can be right-skewed or contain extreme values.
- **Example:** If training `GLUCOSE` values are `[78, 82, 85, 90, 394]`, the median is `85`. A missing `GLUCOSE` entry is filled with `85.0`.

### Mode Imputation (Categorical / Binary / Ordinal Features)
- **Implementation:** `SimpleImputer(strategy="most_frequent")` inside `ColumnTransformer` (`src/preprocessing.py`, `src/elastic_net_model.py`, `src/phase_6_models.py`).
- **What it means & why:** Replaces missing values in discrete columns (`SEX`, `CURSMOKE`, `educ`, `BPMEDS`, `PREVHYP`, `DIABETES`) with the most frequent category observed in the training fold, preserving valid integer/category codes.
- **Example:** If `BPMEDS` in the training fold has `2,800` zeros (`0`) and `333` ones (`1`), a missing `BPMEDS` value is filled with `0`.

### Scaling Methods (Verified from Source Code)
- **`RobustScaler`:** Used in `src/preprocessing.py` (`create_preprocessor(..., model_family="linear")`, consumed by `src/logistic_regression.py`) and in `src/phase_6_models.py` (`build_pipeline()`) for continuous features. Centers using the median and scales by the interquartile range (IQR), reducing sensitivity to physiological outliers (e.g., `SYSBP = 295`).
- **`StandardScaler`:** Used in `src/elastic_net_model.py` (`create_elastic_net_preprocessor()`) on **both** continuous and categorical features so L1/L2 penalties apply uniformly to unit-variance features ($\mu = 0, \sigma = 1$).
- **No Scaling for Phase 5 Tree Models:** `random_forest.py` and `xgboost_model.py` call `create_preprocessor(..., model_family="tree")`, which applies median/mode imputation **only** and leaves raw clinical units unscaled.

### Categorical Encoding (Verified from Source Code)
- **Phase 5 (`src/preprocessing.py`, `src/elastic_net_model.py`):** `SEX` is converted from Framingham coding (`1=Male, 2=Female`) to binary (`1=Male, 0=Female`) in `extract_feature_sets()`. All other categorical/binary/ordinal features (`CURSMOKE`, `educ`, `BPMEDS`, `PREVHYP`, `DIABETES`) are kept as numeric columns without one-hot encoding.
- **Phase 6 (`src/phase_6_models.py`):** `build_pipeline()` applies `OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")` to `cat_feats` (`SEX`, `CURSMOKE`, `educ`, `BPMEDS`, `PREVHYP`, `DIABETES`).

### Train-Test Splitting & Cross-Validation
- **Train-Test Split:**
  - Phase 5 (`split_dataset()`): `StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` preserves the `9.26%` event rate across `3,186` training and `797` test samples.
  - Phase 6 (`get_stratified_train_test_split()`): `train_test_split(..., test_size=0.20, random_state=42, stratify=y)`.
- **Cross-Validation:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` is run strictly on `X_train` for hyperparameter tuning (`tune_elastic_net_hyperparameters`), threshold tuning (`evaluate_training_cv_thresholds`, `find_optimal_threshold`), out-of-fold probability generation (`generate_base_model_oof_predictions`), and nested cross-fitting (`generate_nested_outer_fold_predictions`).

---

## 4. Machine Learning Models

### 1. Logistic Regression (`src/logistic_regression.py`)
- **Working Principle:** Linear binary classifier that models the log-odds of a cardiovascular event as a weighted sum of clinical predictors and maps it to a probability via the sigmoid function.
- **Formulas:**
  $$z = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n$$
  $$P(Y=1 \mid X) = \frac{1}{1 + e^{-z}}$$
- **Important Functions:** `build_logistic_regression_pipeline()`, `evaluate_classification_model()`, `save_artifacts()`, `run_phase_5a_experiment()`.
- **Actual Hyperparameters:** `feature_set="standard_bp"` (14 features, `RobustScaler`), `C=1.0`, `solver="lbfgs"`, `max_iter=1000`, `class_weight="balanced"`, `random_state=42`.
- **Workflow:** Fits `preprocessor` + `LogisticRegression` on `X_train` (`N=3,186`), predicts probabilities on `X_test` (`N=797`), saves `models/logistic_regression_baseline.joblib` and diagnostic plots (`fig08`–`fig11`). Note: `class_weight="balanced"` inflates raw probabilities toward 0.50, which is corrected later by Platt scaling.

### 2. Random Forest (`src/random_forest.py`)
- **Working Principle:** Ensemble of decision trees trained on bootstrap samples (random sampling with replacement) of the training data, using random feature subsets at each split. Final predicted probability is the average of class-1 leaf proportions across all trees.
- **Important Functions:** `build_random_forest_pipeline()`, `evaluate_classification_model()`, `evaluate_training_cv_thresholds()`, `run_phase_5b_experiment()`, `run_standard_bp_benchmark()`.
- **Actual Hyperparameters:**
  - Phase 5B (`run_phase_5b_experiment`): `feature_set="combined_tree"` (16 features), `n_estimators=200`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `class_weight="balanced_subsample"`, `random_state=42`, `n_jobs=1`.
  - Phase 5B Benchmark & Phase 5E/5F (`run_standard_bp_benchmark`): Same hyperparameters on `standard_bp` (14 features), saved to `models/random_forest_standard_bp_baseline.joblib`.
  - Phase 6 (`src/phase_6_models.py`): `n_estimators=200`, `max_depth=6`, `min_samples_split=10`, `min_samples_leaf=4`, `random_state=42`.
- **Workflow:** Fits median/mode imputer (no scaling) + `RandomForestClassifier` on `X_train`, evaluates Gini feature importances and 5-fold CV F1/F2 thresholds, and saves models and plots (`fig12`–`fig16`).

### 3. XGBoost (`src/xgboost_model.py`)
- **Working Principle:** Sequential gradient boosting of shallow decision trees (`objective="binary:logistic"`). Each new tree is trained to predict and reduce the residual errors (negative gradient of log-loss) left by all previous trees, scaled by the learning rate ($\eta$).
- **Important Functions:** `build_xgboost_pipeline()`, `compute_calibration_metrics()`, `evaluate_classification_model()`, `evaluate_training_cv_thresholds()`, `train_and_evaluate_xgboost()`.
- **Actual Hyperparameters:**
  - Phase 5C: `feature_set="standard_bp"` (14 features, unscaled), `n_estimators=150`, `max_depth=3`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=3`, `reg_alpha=0.5` (L1), `reg_lambda=2.0` (L2), `scale_pos_weight=1.0`, `eval_metric="logloss"`, `random_state=42`, `n_jobs=1`.
  - Phase 6 (`src/phase_6_models.py`): `n_estimators=150`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric="logloss"`.
- **Workflow:** Runs 5-fold CV threshold tuning on `X_train`, fits the pipeline on full `X_train`, evaluates at default `0.50` and CV-tuned F1/F2 thresholds on `X_test`, computes CITL/slope/ECE calibration metrics, and saves `models/xgboost_baseline.joblib` + plots (`fig17`–`fig21`).

### 4. Elastic Net Logistic Regression (`src/elastic_net_model.py`)
- **Working Principle:** Regularized Logistic Regression that combines **L1 (Lasso)** and **L2 (Ridge)** penalties in its loss function:
  - **L1 penalty** ($\text{l1\_ratio} \cdot \|\beta\|_1$): Can shrink weak or redundant feature coefficients to exactly zero (automatic feature selection/sparsity).
  - **L2 penalty** ($\frac{1}{2}(1 - \text{l1\_ratio}) \cdot \|\beta\|_2^2$): Shrinks correlated coefficients smoothly together and prevents extreme weights.
- **Important Functions:** `create_elastic_net_preprocessor()`, `build_elastic_net_pipeline()`, `tune_elastic_net_hyperparameters()`, `evaluate_training_cv_thresholds()`, `train_and_evaluate_elastic_net()`.
- **Actual Hyperparameters:**
  - Phase 5D: `feature_set="standard_bp"` (14 features with `StandardScaler`), `penalty="elasticnet"`, `solver="saga"`, `C=0.1`, `l1_ratio=0.7` (70% L1, 30% L2), `class_weight=None` (unweighted), `max_iter=3000`, `tol=1e-4`, `random_state=42`.
  - Phase 6 (`src/phase_6_models.py`): `penalty="elasticnet"`, `solver="saga"`, `l1_ratio=0.5`, `C=0.5`, `max_iter=2500`, `random_state=42`.
- **Workflow:** Grid-searches `C`, `l1_ratio`, and `class_weight` via 5-fold CV on `X_train` optimizing ROC-AUC, selects optimal F1/F2 screening thresholds from OOF predictions, fits the final pipeline on `X_train`, and saves `models/elastic_net_logistic_regression.joblib`.

---

## 5. Calibration and Prediction (`src/calibration_ensembling_dca.py` & `src/phase_5f_prediction.py`)

- **Platt Scaling (`PlattCalibrator` / `SigmoidPlattCalibrator`):** Fits a univariate logistic regression on the log-odds of raw model probabilities:
  $$\text{logit}(P_{\text{cal}}) = \alpha + \beta \cdot \text{logit}(p_{\text{raw}})$$
  Corrects systematic over/under-confidence (such as `class_weight="balanced"` inflation in Logistic Regression) while preserving ROC-AUC ranking.
- **Isotonic Regression (`IsotonicCalibrator`):** Wraps `IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)` using the Pool Adjacent Violators Algorithm (PAVA) to fit a non-parametric monotonic step mapping from raw probabilities to calibrated probabilities.
- **Simple Averaging (`SimpleAverageEnsemble`):** Computes the equal-weighted arithmetic mean of the 4 Platt-calibrated base model probabilities (`[LR, RF, XGB, EN]`).
- **Weighted Averaging (`WeightedAverageEnsemble`):** Uses `scipy.optimize.minimize(..., method="SLSQP")` to find non-negative weights ($w_m \ge 0, \sum w_m = 1$) that minimize the Brier score on cross-fitted training OOF predictions (`cross_fit_calibrators_on_oof()`).
- **Stacking (`StackingMetaModel`):** Fits an L2-regularized `LogisticRegression(C=1.0, solver="lbfgs")` meta-model on the logit-transformed (`logit(clip(P_mat, eps, 1 - eps))`) cross-fitted calibrated OOF probabilities.
- **Decision Curve Analysis (`calculate_dca`):** Computes clinical **Net Benefit** across thresholds $p_t \in [0.01, 0.35]$:
  $$\text{Net Benefit} = \frac{TP}{N} - \frac{FP}{N}\left(\frac{p_t}{1 - p_t}\right)$$
  and compares each model against **Treat None** (`0.0`) and **Treat All** strategies, including interventions avoided per 100 patients.
- **Individual Patient Prediction Workflow (`CardioXPredictor` in `src/phase_5f_prediction.py`):**
  1. `_load_artifacts()` loads the 4 Phase 5 base pipelines, 4 Platt calibrators, 4 Isotonic calibrators, and 2 learned ensembles from `models/`.
  2. `validate_patient_input()` enforces all 14 `CANONICAL_FEATURES`, checks `TRAINING_RANGES`, accepts `SEX` (`0/1/2` -> `0/1`), validates `educ` in `{1,2,3,4}`, blocks smoking contradictions (`CURSMOKE=1` with `CIGPDAY=0` or `CURSMOKE=0` with `CIGPDAY>0`), and enforces `SYSBP > DIABP`.
  3. `patient_to_dataframe()` orders the 14 features into a single-row DataFrame.
  4. `predict_all_models()` runs `.predict_proba()`, applies Platt calibrators, computes all 3 ensembles, and `predict()` returns the selected model's probability and percentage with `RESEARCH_DISCLAIMER`.

---

## 6. Phase 6 Multi-Disease Models

- **`src/phase_6_multidisease_data.py`:**
  - `extract_period3_cohort()` builds outcome-specific landmark cohorts from `PERIOD == 3` for 7 targets defined in `OUTCOME_CONFIGS`: `CVD`, `ANYCHD`, `STROKE`, `HOSPMI`, `MI_FCHD`, `ANGINA`, and `HYPERTEN`.
  - Excludes prevalent cases at or before Period 3 (`TIME`), enforces the 10-year post-index horizon (`3652.5` days), filters to complete `HDLC`/`LDLC`/`TOTCHOL` (`require_lipids=True`), and derives `NON_HDL` and `CHOL_RATIO`.
  - Defines 6 candidate feature sets in `FEATURE_SETS` (`set1_baseline14` through `set6_full_regularized`).
- **`src/phase_6_models.py`:**
  - `run_phase_6_cvd_lipid_benchmark()` benchmarks `elastic_net`, `random_forest`, and `xgboost` across all 6 feature sets for `CVD`, saving `set2_standard_lipids_elastic_net` (16 features: 14 baseline + `HDLC` + `LDLC`) as `models/phase6_cvd_lipid_enhanced.joblib`.
  - `run_phase_6_disease_models()` trains 6 Elastic Net models (`ANYCHD`, `STROKE`, `HOSPMI`, `MI_FCHD`, `ANGINA`, `HYPERTEN`) using `set2_standard_lipids`. For `HYPERTEN`, `PREVHYP` is excluded from predictors because all eligible cohort members are normotensive at baseline (`PREVHYP=0`).
  - `train_cv_calibrate()` runs 5-fold Stratified CV on `D_train`, fits `SigmoidPlattCalibrator` on OOF probabilities, picks the F2-optimal threshold in `[0.05, 0.40]` via `find_optimal_threshold()`, and fits the final pipeline on full `D_train`. Each bundle stores `pipeline`, `calibrator`, `threshold`, `features`, and metrics.
- **`src/phase_6_multidisease_predictor.py` & `app.py`:**
  - `Phase6MultiDiseasePredictor` loads all 7 Phase 6 bundles.
  - **Missing Lipid Handling:** If `hdl` or `ldl` is `None`, `predict_disease()` returns `None`, and `app.py` renders `"Not available (lipids not provided)"` without blocking the Phase 5 14-feature CVD prediction.
  - **Input Validation (`validate_patient_inputs` in `app.py`):** Validates the 14 baseline features against `TRAINING_RANGES`, smoking/BP rules, plus `HDL` in `[10.0, 189.0]` and `LDL` in `[20.0, 565.0]` when lipids are enabled (blocking `HDL <= 0`).
  - **Hypertension Eligibility Gate:** In `predict_disease("HYPERTEN", ...)`, if `PREVHYP == 1` or `BPMEDS == 1`, inference is bypassed and it returns `status="ineligible"`, `calibrated_probability=None`, `decision="Not Applicable"`, and an explanation that the model only evaluates individuals without baseline hypertension.

---

## 7. Testing and Verification

### Test Suite Overview
| Test File | What It Checks |
| :--- | :--- |
| `tests/test_preprocessing.py` | Cohort counts (`4,434 -> 4,215 -> 3,983`), prior-disease & indeterminate exclusions, zero column leakage, 80/20 split isolation, raw CSV immutability. |
| `tests/test_logistic_regression.py`, `test_random_forest.py`, `test_xgboost_model.py`, `test_elastic_net_model.py` | Pipeline architecture, NaN-free missing value handling, probability bounds `[0, 1]`, training-only CV tuning/threshold isolation, serialization/reloading, L1 sparsity (Elastic Net), artifact preservation. |
| `tests/test_calibration_ensembling_dca.py` | `PlattCalibrator`, `IsotonicCalibrator`, `SimpleAverageEnsemble`, `WeightedAverageEnsemble`, `StackingMetaModel`, DCA Net Benefit math & confusion-matrix reconciliation, cross-fitting & nested CV leakage absence, paired permutation + Holm-Bonferroni correction. |
| `tests/test_phase_5f_prediction.py` | Artifact loading, training-range validation, smoking/BP consistency errors, monotonicity across risk archetypes, Streamlit `AppTest` flow, and `test_historical_model_sha256_integrity` (SHA-256 check on 10 Phase 5 artifacts). |
| `tests/test_phase_6_models.py` | Presence and structure of all 7 Phase 6 `.joblib` bundles, bounded calibrated probabilities, `HYPERTEN` ineligibility when `PREVHYP=1` or `BPMEDS=1`, missing-lipid `None` return, `HYPERTEN` excluding `PREVHYP`, `CVD_LIPID` 16 features. |
| `tests/test_phase_6_interface.py` | Unit tests for `validate_patient_inputs()`, lipid range & zero-HDL checks, derived lipid formulas, and Streamlit `AppTest` integration tests (pending lipids, active Phase 6 cards, `HYPERTEN` eligible vs. ineligible rendering, CLI vs. UI parity). |
| `tests/test_data_quality.py`, `test_eda.py`, `test_all_variable_comparison.py`, `test_environment.py` | Raw data quality checks, EDA engineered features & immutability, cross-period variable harmonization, Python package environment. |

### How Tests Are Executed
```bash
/opt/anaconda3/bin/pytest -v
```
*(Or `pytest -v` in the activated environment.)*

### Actual Test Results (Verified)
- **Result:** **162 passed, 1 failed** out of **163 collected tests** (execution time: `30.14s`).
- **Documented Failure:** `tests/test_phase_5f_prediction.py::test_historical_model_sha256_integrity` fails exclusively on `models/random_forest_standard_bp_baseline.joblib`:
  - **Expected SHA-256:** `4c92bd55e24f43c12c9c73dde7c097ba1e4b7693a9f128e40d00275138a93186`
  - **Actual SHA-256:** `7fc6ecc6b0382147adef68c6f00a310618750b6b5e4077fba948429041e20c45`
- **What These Tests Prove:** All preprocessing, model training, calibration, ensembling, DCA, Phase 5F prediction, Phase 6 multi-disease logic, and Streamlit UI integration tests pass; the only failure is the known historical Random Forest SHA-256 digest mismatch.

---

## 8. Final Execution Workflow

```text
data/FraminghamDataset.csv
   │
   ├──► [Phase 4–5: src/preprocessing.py]
   │       build_primary_prevention_cohort() -> extract_feature_sets() -> split_dataset()
   │       │
   │       ├──► src/logistic_regression.py ──► models/logistic_regression_baseline.joblib
   │       ├──► src/random_forest.py         ──► models/random_forest_standard_bp_baseline.joblib
   │       ├──► src/xgboost_model.py         ──► models/xgboost_baseline.joblib
   │       └──► src/elastic_net_model.py     ──► models/elastic_net_logistic_regression.joblib
   │               │
   │               ▼
   │       [Phase 5E: src/calibration_ensembling_dca.py]
   │       5-Fold OOF + Cross-Fitting -> Platt/Isotonic Calibrators + Ensembles + DCA
   │               │
   │               ▼
   │       [Phase 5F: src/phase_5f_prediction.py (CardioXPredictor)]
   │
   └──► [Phase 6: src/phase_6_multidisease_data.py -> src/phase_6_models.py]
           extract_period3_cohort() -> 5-Fold CV + SigmoidPlattCalibrator + F2 Threshold
           │
           ├──► models/phase6_cvd_lipid_enhanced.joblib + 6 disease .joblib bundles
           │
           ▼
           [src/phase_6_multidisease_predictor.py (Phase6MultiDiseasePredictor)]
                   │
                   ▼
   ┌───────────────────────────────────────────────────────────────────────┐
   │  app.py (Streamlit Dashboard on http://localhost:8501)                │
   │  1. Form Input -> validate_patient_inputs()                           │
   │  2. Click "PREDICT RISK & DETECTION STATUS"                           │
   │  3. Layer 1: Rule-based Current Clinical Status cards                 │
   │  4. Layer 2: CardioXPredictor (CVD 14-feat) +                         │
   │              Phase6MultiDiseasePredictor (7 models, HYPERTEN gate)    │
   └───────────────────────────────────────────────────────────────────────┘
```
