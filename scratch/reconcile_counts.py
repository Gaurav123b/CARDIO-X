import pandas as pd
import numpy as np

df = pd.read_csv('data/FraminghamDataset.csv')
p3 = df[df['PERIOD'] == 3].copy().set_index('RANDID')
p3['EXAM3_TIME'] = p3['TIME']

# 14 baseline features
base_features = ['AGE', 'SEX', 'CURSMOKE', 'CIGPDAY', 'educ', 'BPMEDS', 'PREVHYP', 
                 'HEARTRTE', 'TOTCHOL', 'BMI', 'DIABETES', 'GLUCOSE', 'SYSBP', 'DIABP']

p3['NON_HDL'] = p3['TOTCHOL'] - p3['HDLC']
p3['CHOL_HDL_RATIO'] = p3['TOTCHOL'] / p3['HDLC']

combos = {
    "Set 1: Baseline 14 (TOTCHOL only)": base_features,
    "Set 2: Standard Panel (Baseline + HDLC + LDLC)": base_features + ['HDLC', 'LDLC'],
    "Set 3: Atherogenic Non-HDL (Baseline + HDLC + NON_HDL)": base_features + ['HDLC', 'NON_HDL'],
    "Set 4: Atherogenic Ratio (Baseline + HDLC + RATIO)": base_features + ['HDLC', 'CHOL_HDL_RATIO'],
    "Set 5: Orthogonal Compartment (Baseline w/o TOTCHOL + HDLC + NON_HDL)": [f for f in base_features if f != 'TOTCHOL'] + ['HDLC', 'NON_HDL'],
    "Set 6: Full 18 Features (Baseline + HDLC + LDLC + NON_HDL + RATIO)": base_features + ['HDLC', 'LDLC', 'NON_HDL', 'CHOL_HDL_RATIO']
}

outcomes = [
    ('Cardiovascular Disease (CVD)', 'CVD', 'TIMECVD', ['PREVCHD', 'PREVAP', 'PREVMI', 'PREVSTRK']),
    ('Coronary Heart Disease (ANYCHD)', 'ANYCHD', 'TIMECHD', ['PREVCHD', 'PREVAP', 'PREVMI']),
    ('Hard MI / Fatal CHD (MI_FCHD)', 'MI_FCHD', 'TIMEMIFC', ['PREVMI']),
    ('Hospitalized MI (HOSPMI)', 'HOSPMI', 'TIMEMI', ['PREVMI']),
    ('Angina Pectoris (ANGINA)', 'ANGINA', 'TIMEAP', ['PREVAP']),
    ('Stroke (STROKE)', 'STROKE', 'TIMESTRK', ['PREVSTRK']),
    ('Hypertension (HYPERTEN)', 'HYPERTEN', 'TIMEHYP', ['PREVHYP']),
    ('All-Cause Mortality (DEATH)', 'DEATH', 'TIMEDTH', [])
]

print("=== PART 1: COMPLETE PARTICIPANT ATTRITION PIPELINE FOR PERIOD 3 CVD ===")
# 1. Total Period 3 attendees
total_p3 = len(p3)
print(f"1. Total Period 3 participants: {total_p3}")

# 2. Prevalent CVD at Exam 3
prev_mask_cvd = (p3[['PREVCHD', 'PREVAP', 'PREVMI', 'PREVSTRK']] == 1).any(axis=1) | ((p3['CVD'] == 1) & (p3['TIMECVD'] <= p3['EXAM3_TIME']))
n_prev_cvd = prev_mask_cvd.sum()
cvd_free = p3[~prev_mask_cvd].copy()
print(f"2. Prevalent CVD at Exam 3 excluded: {n_prev_cvd}")
print(f"   Disease-free (eligible) at Exam 3: {len(cvd_free)}")

# 3. Post-index follow-up for CVD
cvd_free['delta_t'] = cvd_free['TIMECVD'] - cvd_free['EXAM3_TIME']
ev_10y = (cvd_free['CVD'] == 1) & (cvd_free['delta_t'] > 0) & (cvd_free['delta_t'] <= 3652.5)
ev_after10y = (cvd_free['CVD'] == 1) & (cvd_free['delta_t'] > 3652.5)
nonev_ge10y = (cvd_free['CVD'] == 0) & (cvd_free['delta_t'] >= 3652.5)
cens_lt10y = (cvd_free['CVD'] == 0) & (cvd_free['delta_t'] < 3652.5)

competing_death = (cvd_free.loc[cens_lt10y[cens_lt10y].index, 'DEATH'] == 1).sum()
lost_fu = cens_lt10y.sum() - competing_death

evaluable_cvd = cvd_free[~cens_lt10y].copy()
print(f"3. Follow-up categorization for all {len(cvd_free)} disease-free:")
print(f"   - Incident CVD within 10 years: {ev_10y.sum()}")
print(f"   - Followed >= 10y without CVD: {nonev_ge10y.sum()}")
print(f"   - Developed CVD only AFTER 10y: {ev_after10y.sum()}")
print(f"   - Confirmed non-events at 10y: {nonev_ge10y.sum() + ev_after10y.sum()}")
print(f"   - Censored < 10y without CVD: {cens_lt10y.sum()} (Competing deaths: {competing_death}, Lost to FU: {lost_fu})")
print(f"   => Evaluable CVD cohort (Confirmed Events + Confirmed Non-Events): {len(evaluable_cvd)}")

# 4. Measured lipid availability in the evaluable CVD cohort:
has_lipids = evaluable_cvd['HDLC'].notna() & evaluable_cvd['LDLC'].notna() & evaluable_cvd['TOTCHOL'].notna()
evaluable_cvd_lipid = evaluable_cvd[has_lipids].copy()
print(f"\n4. Measured lipid availability among the {len(evaluable_cvd)} evaluable CVD participants:")
print(f"   - Measured HDL & LDL: {len(evaluable_cvd_lipid)}")
print(f"   - Missing HDL or LDL (never collected / unmeasured): {(~has_lipids).sum()}")
print(f"   - Incident events in lipid-measured CVD cohort: {(evaluable_cvd_lipid['CVD'] == 1).sum()} ({(evaluable_cvd_lipid['CVD'] == 1).sum() / len(evaluable_cvd_lipid) * 100:.2f}%)")
print(f"   - Confirmed non-events in lipid-measured CVD cohort: {(evaluable_cvd_lipid['CVD'] == 0).sum() + ((evaluable_cvd_lipid['CVD'] == 1) & (evaluable_cvd_lipid['delta_t'] > 3652.5)).sum()}")

# 5. Complete-case vs. Imputed Clinical Features within the 2,414 Lipid-Measured CVD Cohort:
print(f"\n5. Inside the 2,414 Lipid-Measured CVD Cohort:")
for name, feats in combos.items():
    missing_mask = evaluable_cvd_lipid[feats].isna().any(axis=1)
    complete_count = (~missing_mask).sum()
    print(f"   - {name}: Complete cases = {complete_count} ({complete_count/len(evaluable_cvd_lipid)*100:.2f}%), with training-fold median imputation = {len(evaluable_cvd_lipid)}")
    missing_by_feat = evaluable_cvd_lipid[feats].isna().sum()
    print(f"     Missing clinical features: {missing_by_feat[missing_by_feat > 0].to_dict()}")

# 6. Now explain where the previous numbers came from:
print("\n=== RECONCILING THE 4 NUMBERS FROM THE PREVIOUS REPORT ===")
print(f"A. '2,595 participants': This is the total evaluable Period 3 CVD cohort (regardless of whether lipids were measured).")
print(f"   Calculation: {len(p3)} total - {n_prev_cvd} prevalent - {cens_lt10y.sum()} censored <10y = {len(evaluable_cvd)}")
print(f"B. '2,414 participants': This is the evaluable Period 3 CVD cohort with measured HDL, LDL, and Total Cholesterol.")
print(f"   Calculation: 2,595 evaluable CVD - 181 with unmeasured lipids = {len(evaluable_cvd_lipid)}")
print(f"C. '2,236 participants': This was the complete-case count across the ENTIRE Period 3 attendee population (N=3,263),")
print(f"   BEFORE excluding prevalent disease and BEFORE excluding participants censored before 10 years!")
print(f"   Calculation on full p3 (N={len(p3)}): {(~p3[combos['Set 2: Standard Panel (Baseline + HDLC + LDLC)']].isna().any(axis=1)).sum()}")
print(f"D. '3,026 or 3,027 participants': This was the count of participants with measured lipids in the ENTIRE Period 3 attendee population (N=3,263),")
print(f"   BEFORE excluding prevalent disease and BEFORE excluding participants censored before 10 years!")
print(f"   Calculation on full p3 (N={len(p3)}): HDLC measured = {p3['HDLC'].notna().sum()}, LDLC measured = {p3['LDLC'].notna().sum()}, Complete lipids = {(p3['HDLC'].notna() & p3['LDLC'].notna() & p3['TOTCHOL'].notna()).sum()}")
