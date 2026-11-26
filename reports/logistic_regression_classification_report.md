# Cardio-X: Logistic Regression Baseline Classification Report

> **Model:** Logistic Regression (Scikit-Learn, `class_weight='balanced'`, `random_state=42`)
> **Evaluation Cohort:** Primary-Prevention Held-Out Test Set ($N = 797$, 74 events, 723 controls)

## 1. Primary Discrimination & Clinical Risk Metrics

| Metric | Value | Clinical Interpretation |
| :--- | :---: | :--- |
| **ROC-AUC** | **0.7648** | Discrimination capacity across all operational risk cutoffs |
| **PR-AUC (Average Precision)** | **0.2424** | Precision across recall spectrum (Baseline prevalence = 0.0928) |
| **Sensitivity / Recall** | **0.7027** | Proportion of true 10-year CVD events correctly flagged |
| **Specificity** | **0.6874** | Proportion of event-free controls correctly ruled out |
| **Precision (PPV)** | **0.1871** | Probability that a flagged individual truly experiences an event |
| **Negative Predictive Value (NPV)** | **0.9576** | Probability that an unflagged individual remains event-free |
| **Accuracy** | **0.6888** | Overall fraction of correct classifications |
| **F1-Score** | **0.2955** | Harmonic mean of precision and recall |
| **Brier Score** | **0.1955** | Mean squared probability error (Lower is superior) |

## 2. Confusion Matrix Values

| | Predicted Negative (0) | Predicted Positive (1) | Total |
| :--- | :---: | :---: | :---: |
| **Actual Negative (0)** | **497 (TN)** | **226 (FP)** | 723 |
| **Actual Positive (1)** | **22 (FN)** | **52 (TP)** | 74 |
| **Total** | 519 | 278 | 797 |

## 3. Scikit-Learn Classification Report Output

```text
              precision    recall  f1-score   support

           0       0.96      0.69      0.80       723
           1       0.19      0.70      0.30        74

    accuracy                           0.69       797
   macro avg       0.57      0.70      0.55       797
weighted avg       0.89      0.69      0.75       797

```