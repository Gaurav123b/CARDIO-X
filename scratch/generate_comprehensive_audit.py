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
    "Set 1: Baseline 14": (base_features, False),
    "Set 2: Standard Lipids (14+HDL+LDL)": (base_features + ['HDLC', 'LDLC'], True),
    "Set 3: Atherogenic Non-HDL (14+HDL+NonHDL)": (base_features + ['HDLC', 'NON_HDL'], True),
    "Set 4: Atherogenic Ratio (14+HDL+Ratio)": (base_features + ['HDLC', 'CHOL_HDL_RATIO'], True),
    "Set 5: Orthogonal Compartment (13+HDL+NonHDL)": ([f for f in base_features if f != 'TOTCHOL'] + ['HDLC', 'NON_HDL'], True),
    "Set 6: Full Regularized Panel (18 feats)": (base_features + ['HDLC', 'LDLC', 'NON_HDL', 'CHOL_HDL_RATIO'], True)
}

outcomes = [
    ('Overall CVD (CVD)', 'CVD', 'TIMECVD', ['PREVCHD', 'PREVAP', 'PREVMI', 'PREVSTRK']),
    ('Coronary Heart Disease (ANYCHD)', 'ANYCHD', 'TIMECHD', ['PREVCHD', 'PREVAP', 'PREVMI']),
    ('Stroke (STROKE)', 'STROKE', 'TIMESTRK', ['PREVSTRK']),
    ('Hospitalized MI (HOSPMI)', 'HOSPMI', 'TIMEMI', ['PREVMI']),
    ('Hard MI / Fatal CHD (MI_FCHD)', 'MI_FCHD', 'TIMEMIFC', ['PREVMI']),
    ('Angina (ANGINA)', 'ANGINA', 'TIMEAP', ['PREVAP']),
    ('Hypertension (HYPERTEN)', 'HYPERTEN', 'TIMEHYP', ['PREVHYP'])
]

rows = []
for out_label, out_col, time_col, prev_cols in outcomes:
    # 1. Total Period 3
    n_total = len(p3)
    
    # 2. Disease-specific eligible after excluding prevalent
    prev_mask = (p3[prev_cols] == 1).any(axis=1) | ((p3[out_col] == 1) & (p3[time_col] <= p3['EXAM3_TIME']))
    p3_elig = p3[~prev_mask].copy()
    n_elig = len(p3_elig)
    
    # 3. Post-index follow-up delta_t
    p3_elig['delta_t'] = p3_elig[time_col] - p3_elig['EXAM3_TIME']
    
    # Outcomes on all disease-free
    cens_lt10 = (p3_elig[out_col] == 0) & (p3_elig['delta_t'] < 3652.5)
    comp_death = (p3_elig.loc[cens_lt10[cens_lt10].index, 'DEATH'] == 1).sum()
    n_cens = cens_lt10.sum()
    
    # Valid post-period-3 follow-up (evaluable = confirmed event <=10y OR followed >=10y without event)
    p3_eval = p3_elig[~cens_lt10].copy()
    n_valid_fu = len(p3_eval)
    
    for combo_name, (feat_list, req_lipids) in combos.items():
        if req_lipids:
            # Must have measured HDL & LDL (never collected / unmeasured cannot be imputed)
            lipid_mask = p3_eval['HDLC'].notna() & p3_eval['LDLC'].notna() & p3_eval['TOTCHOL'].notna()
            target_cohort = p3_eval[lipid_mask].copy()
            n_measured_lipids = len(target_cohort)
            
            # Censored & competing deaths in this lipid subset among eligible
            lipid_elig = p3_elig[p3_elig['HDLC'].notna() & p3_elig['LDLC'].notna() & p3_elig['TOTCHOL'].notna()]
            cens_lip = (lipid_elig[out_col] == 0) & (lipid_elig['delta_t'] < 3652.5)
            comp_death_lip = (lipid_elig.loc[cens_lip[cens_lip].index, 'DEATH'] == 1).sum()
            n_cens_lip = cens_lip.sum()
        else:
            target_cohort = p3_eval.copy()
            n_measured_lipids = (target_cohort['HDLC'].notna() & target_cohort['LDLC'].notna()).sum()
            comp_death_lip = comp_death
            n_cens_lip = n_cens
        
        # 5. Complete-case sample size (all features in feat_list non-null)
        complete_mask = ~target_cohort[feat_list].isna().any(axis=1)
        n_complete = complete_mask.sum()
        
        # 6. Sample size after permitted missing-value imputation (clinical feature imputation)
        n_imputed = len(target_cohort)
        
        # 7. Incident events within 10y
        ev_10y = ((target_cohort[out_col] == 1) & (target_cohort['delta_t'] <= 3652.5)).sum()
        
        # 8. Confirmed non-events
        nonev_10y = ((target_cohort[out_col] == 0) | ((target_cohort[out_col] == 1) & (target_cohort['delta_t'] > 3652.5))).sum()
        
        rows.append({
            'Outcome': out_label,
            'Feature Set': combo_name,
            '1. Total P3': n_total,
            '2. Eligible (No Prev)': n_elig,
            '3. Valid Post-P3 FU': n_valid_fu,
            '4. Measured Lipids': n_measured_lipids,
            '5. Complete Cases': n_complete,
            '6. Imputed N': n_imputed,
            '7. Events <=10y': ev_10y,
            '8. Confirmed Non-Events': nonev_10y,
            '9. Competing Deaths': comp_death_lip,
            '10. Censored <10y': n_cens_lip
        })

df_audit_full = pd.DataFrame(rows)
df_audit_full.to_csv('scratch/comprehensive_period3_audit.csv', index=False)
print("Saved scratch/comprehensive_period3_audit.csv")

# Print summary table for CVD across all 6 feature sets:
print("\n=== CVD OUTCOME ACROSS ALL 6 FEATURE SETS ===")
print(df_audit_full[df_audit_full['Outcome'].str.startswith('Overall CVD')].to_string(index=False))

# Print summary table for Feature Set 2 (Standard Lipids) across all 7 outcomes:
print("\n=== ALL 7 OUTCOMES FOR SET 2 (STANDARD LIPIDS) ===")
print(df_audit_full[df_audit_full['Feature Set'].str.startswith('Set 2')].to_string(index=False))
