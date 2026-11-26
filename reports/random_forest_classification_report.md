# Cardio-X: Random Forest Classifier Baseline Report (Phase 5B)

> **Model:** Random Forest Classifier (Scikit-Learn, `n_estimators=200`, `class_weight='balanced_subsample'`, `random_state=42`)
> **Feature Set:** `combined_tree` (16 baseline continuous and categorical features)
> **Evaluation Cohort:** Primary-Prevention Held-Out Test Set ($N = 797$, 74 events, 723 controls)

## 1. Discrimination & Clinical Risk Metrics

| Metric | Value | Clinical Interpretation |
| :--- | :---: | :--- |
| **ROC-AUC** | **0.7206** | Ensemble ranking capacity across all decision thresholds |
| **PR-AUC (Average Precision)** | **0.2223** | Area under the precision-recall curve (Baseline prevalence = 0.0928) |
| **Sensitivity / Recall** | **0.0405** | Proportion of true 10-year CVD events detected |
| **Specificity** | **0.9972** | Proportion of event-free controls correctly classified |
| **Precision (PPV)** | **0.6000** | Positive Predictive Value: probability that flagged subject experiences event |
| **Negative Predictive Value (NPV)** | **0.9104** | Probability that an unflagged subject remains event-free |
| **Accuracy** | **0.9084** | Overall fraction of correct classifications |
| **F1-Score** | **0.0759** | Harmonic mean of precision and recall |
| **Brier Score** | **0.0808** | Mean squared probability error (Lower is superior) |

## 2. Confusion Matrix Values

| | Predicted Negative (0) | Predicted Positive (1) | Total |
| :--- | :---: | :---: | :---: |
| **Actual Negative (0)** | **721 (TN)** | **2 (FP)** | 723 |
| **Actual Positive (1)** | **71 (FN)** | **3 (TP)** | 74 |
| **Total** | 792 | 5 | 797 |

## 3. Scikit-Learn Classification Report Output

```text
              precision    recall  f1-score   support

           0       0.91      1.00      0.95       723
           1       0.60      0.04      0.08        74

    accuracy                           0.91       797
   macro avg       0.76      0.52      0.51       797
weighted avg       0.88      0.91      0.87       797

```

## 4. Gini Feature Importances (Top Clinical Predictors)

| Rank | Feature | Importance | Relative Contribution |
| :---: | :--- | :---: | :---: |
| 1 | `AGE` | 0.1249 | 12.49% |
| 2 | `SYSBP` | 0.1007 | 10.07% |
| 3 | `BMI` | 0.1003 | 10.03% |
| 4 | `TOTCHOL` | 0.0979 | 9.79% |
| 5 | `MAP` | 0.0965 | 9.65% |
| 6 | `PULSE_PRESSURE` | 0.0945 | 9.45% |
| 7 | `GLUCOSE` | 0.0806 | 8.06% |
| 8 | `HEARTRTE` | 0.0743 | 7.43% |
| 9 | `DIABP` | 0.0723 | 7.23% |
| 10 | `CIGPDAY` | 0.0423 | 4.23% |
| 11 | `SEX` | 0.0421 | 4.21% |
| 12 | `PREVHYP` | 0.0280 | 2.80% |
| 13 | `educ` | 0.0254 | 2.54% |
| 14 | `CURSMOKE` | 0.0091 | 0.91% |
| 15 | `BPMEDS` | 0.0070 | 0.70% |
| 16 | `DIABETES` | 0.0043 | 0.43% |