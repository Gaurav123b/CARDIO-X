# Phase 5D Elastic Net Classification Report

- **Operating Cutoff:** $\tau = 0.10$ (Selected via Training CV to Maximize $F_2$)
- **Held-Out Test N:** 797 (74 Events, 723 Controls)

```
                  precision    recall  f1-score   support

      No CVD (0)       0.96      0.70      0.81       723
Incident CVD (1)       0.19      0.70      0.30        74

        accuracy                           0.70       797
       macro avg       0.58      0.70      0.56       797
    weighted avg       0.89      0.70      0.76       797

```
