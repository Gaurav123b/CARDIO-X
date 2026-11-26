import pandas as pd
import numpy as np

df = pd.read_csv('data/FraminghamDataset.csv')
p3 = df[df['PERIOD'] == 3].copy().set_index('RANDID')
p3['EXAM3_TIME'] = p3['TIME']

# 14 baseline features
base_features = ['AGE', 'SEX', 'CURSMOKE', 'CIGPDAY', 'educ', 'BPMEDS', 'PREVHYP', 
                 'HEARTRTE', 'TOTCHOL', 'BMI', 'DIABETES', 'GLUCOSE', 'SYSBP', 'DIABP']

# Add derived lipid features
p3['NON_HDL'] = p3['TOTCHOL'] - p3['HDLC']
p3['CHOL_HDL_RATIO'] = p3['TOTCHOL'] / p3['HDLC']

combos = {
    "Combo 1: Baseline 14 Features (TOTCHOL only)": base_features,
    "Combo 2: Baseline 14 + HDLC (15 Features)": base_features + ['HDLC'],
    "Combo 3: Baseline 14 + HDLC + LDLC (16 Features - Standard Lipid Panel)": base_features + ['HDLC', 'LDLC'],
    "Combo 4: Baseline 14 + HDLC + NON_HDL (16 Features - Atherogenic Non-HDL)": base_features + ['HDLC', 'NON_HDL'],
    "Combo 5: Baseline 14 + HDLC + CHOL_HDL_RATIO (16 Features - Atherogenic Ratio)": base_features + ['HDLC', 'CHOL_HDL_RATIO'],
    "Combo 6: Parsimonious Non-Collinear (Baseline w/o TOTCHOL + HDLC + NON_HDL - 15 Features)": [f for f in base_features if f != 'TOTCHOL'] + ['HDLC', 'NON_HDL'],
    "Combo 7: All 18 Features (Baseline + HDLC + LDLC + NON_HDL + RATIO)": base_features + ['HDLC', 'LDLC', 'NON_HDL', 'CHOL_HDL_RATIO']
}

print("=== FEATURE COMBINATIONS MISSINGNESS & ELIGIBLE PARTICIPANT COUNTS (PERIOD 3, N=3263) ===")
for name, feats in combos.items():
    missing_any = p3[feats].isna().any(axis=1)
    complete_n = (~missing_any).sum()
    pct = complete_n / len(p3) * 100
    print(f"\n{name}:")
    print(f"  Feature count: {len(feats)}")
    print(f"  Complete participants: {complete_n} / {len(p3)} ({pct:.2f}%)")
    missing_by_col = p3[feats].isna().sum()
    missing_cols = missing_by_col[missing_by_col > 0]
    if len(missing_cols) > 0:
        print("  Missing by feature:", missing_cols.to_dict())

# Check missingness in Period 1 for the 14 baseline features
p1 = df[df['PERIOD'] == 1].copy().set_index('RANDID')
print("\n=== BASELINE 14 FEATURES MISSINGNESS IN PERIOD 1 (N=4434) ===")
missing_p1 = p1[base_features].isna().sum()
print(missing_p1[missing_p1 > 0].to_dict())
complete_p1 = (~p1[base_features].isna().any(axis=1)).sum()
print(f"Complete cases in Period 1: {complete_p1} / {len(p1)} ({complete_p1/len(p1)*100:.2f}%)")
