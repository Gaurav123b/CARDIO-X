import pandas as pd
import numpy as np

df = pd.read_csv('data/FraminghamDataset.csv')

p1 = df[df['PERIOD'] == 1].copy().set_index('RANDID')
p3 = df[df['PERIOD'] == 3].copy().set_index('RANDID')
p3['EXAM3_TIME'] = p3['TIME']

outcomes = [
    ('CVD', 'TIMECVD', ['PREVCHD', 'PREVAP', 'PREVMI', 'PREVSTRK']),
    ('ANYCHD', 'TIMECHD', ['PREVCHD', 'PREVAP', 'PREVMI']),
    ('MI_FCHD', 'TIMEMIFC', ['PREVMI']),
    ('HOSPMI', 'TIMEMI', ['PREVMI']),
    ('ANGINA', 'TIMEAP', ['PREVAP']),
    ('STROKE', 'TIMESTRK', ['PREVSTRK']),
    ('HYPERTEN', 'TIMEHYP', ['PREVHYP']),
    ('DEATH', 'TIMEDTH', [])
]

print("=========================================================================")
print("=== TABLE 1: PERIOD 1 (BASELINE EXAM 1) MULTI-DISEASE OUTCOME AUDIT ===")
print("=========================================================================")
results_p1 = []
for out_name, time_col, prev_cols in outcomes:
    # Prevalent condition at baseline
    if len(prev_cols) > 0:
        prev_mask = (p1[prev_cols] == 1).any(axis=1) | ((p1[out_name] == 1) & (p1[time_col] <= 0))
    else:
        prev_mask = pd.Series(False, index=p1.index)
    
    n_prev = prev_mask.sum()
    disease_free = p1[~prev_mask].copy()
    
    # 10-year horizon from baseline = 3652.5 days
    events_10yr = (disease_free[out_name] == 1) & (disease_free[time_col] > 0) & (disease_free[time_col] <= 3652.5)
    events_after_10yr = (disease_free[out_name] == 1) & (disease_free[time_col] > 3652.5)
    nonevents_ge10 = (disease_free[out_name] == 0) & (disease_free[time_col] >= 3652.5)
    cens_lt10 = (disease_free[out_name] == 0) & (disease_free[time_col] < 3652.5)
    
    # Competing death among censored < 10yr
    competing_death = (disease_free[cens_lt10]['DEATH'] == 1).sum() if out_name != 'DEATH' else 0
    lost_to_fu = cens_lt10.sum() - competing_death
    
    # Standard evaluable definition: confirmed events within 10y + confirmed non-events >= 10y
    evaluable = disease_free[~cens_lt10]
    n_eval = len(evaluable)
    n_events = events_10yr.sum()
    n_nonevents = nonevents_ge10.sum() + events_after_10yr.sum()
    prev_rate = n_events / n_eval * 100 if n_eval > 0 else 0
    
    results_p1.append({
        'Outcome': out_name,
        'Time_Col': time_col,
        'Total_Exam1': len(p1),
        'Prevalent_Excl': n_prev,
        'Disease_Free_Baseline': len(disease_free),
        'Censored_LT10y': cens_lt10.sum(),
        'Competing_Deaths': competing_death,
        'Lost_to_FU': lost_to_fu,
        'Events_10y': n_events,
        'NonEvents_10y': n_nonevents,
        'Evaluable_N': n_eval,
        'Event_Rate_Pct': prev_rate
    })

df_res_p1 = pd.DataFrame(results_p1)
print(df_res_p1.to_string(index=False))

print("\n=========================================================================")
print("=== TABLE 2: PERIOD 3 (LANDMARK EXAM 3) MULTI-DISEASE OUTCOME AUDIT ===")
print("=========================================================================")
results_p3 = []
results_p3_lipid = []

lipid_mask_p3 = p3['HDLC'].notna() & p3['LDLC'].notna() & p3['TOTCHOL'].notna()

for out_name, time_col, prev_cols in outcomes:
    # Prevalent condition at or before Exam 3:
    if len(prev_cols) > 0:
        prev_mask = (p3[prev_cols] == 1).any(axis=1) | ((p3[out_name] == 1) & (p3[time_col] <= p3['EXAM3_TIME']))
    else:
        prev_mask = pd.Series(False, index=p3.index)
    
    n_prev = prev_mask.sum()
    disease_free = p3[~prev_mask].copy()
    disease_free['delta_t'] = disease_free[time_col] - disease_free['EXAM3_TIME']
    
    # Post-landmark 10-year horizon: 0 < delta_t <= 3652.5
    events_10yr = (disease_free[out_name] == 1) & (disease_free['delta_t'] > 0) & (disease_free['delta_t'] <= 3652.5)
    events_after_10yr = (disease_free[out_name] == 1) & (disease_free['delta_t'] > 3652.5)
    nonevents_ge10 = (disease_free[out_name] == 0) & (disease_free['delta_t'] >= 3652.5)
    cens_lt10 = (disease_free[out_name] == 0) & (disease_free['delta_t'] < 3652.5)
    
    competing_death = (disease_free.loc[cens_lt10[cens_lt10].index, 'DEATH'] == 1).sum() if out_name != 'DEATH' else 0
    lost_to_fu = cens_lt10.sum() - competing_death
    
    evaluable = disease_free[~cens_lt10]
    n_eval = len(evaluable)
    n_events = events_10yr.sum()
    n_nonevents = nonevents_ge10.sum() + events_after_10yr.sum()
    rate = n_events / n_eval * 100 if n_eval > 0 else 0
    
    results_p3.append({
        'Outcome': out_name,
        'Time_Col': time_col,
        'Total_Exam3': len(p3),
        'Prevalent_Excl': n_prev,
        'Disease_Free_Index': len(disease_free),
        'Censored_LT10y': cens_lt10.sum(),
        'Competing_Deaths': competing_death,
        'Lost_to_FU': lost_to_fu,
        'Events_10y': n_events,
        'NonEvents_10y': n_nonevents,
        'Evaluable_N': n_eval,
        'Event_Rate_Pct': rate
    })
    
    # Now for Lipid-Measured subset:
    disease_free_lipid = disease_free[lipid_mask_p3.loc[disease_free.index]].copy()
    events_10yr_lip = (disease_free_lipid[out_name] == 1) & (disease_free_lipid['delta_t'] > 0) & (disease_free_lipid['delta_t'] <= 3652.5)
    events_after_10yr_lip = (disease_free_lipid[out_name] == 1) & (disease_free_lipid['delta_t'] > 3652.5)
    nonevents_ge10_lip = (disease_free_lipid[out_name] == 0) & (disease_free_lipid['delta_t'] >= 3652.5)
    cens_lt10_lip = (disease_free_lipid[out_name] == 0) & (disease_free_lipid['delta_t'] < 3652.5)
    
    comp_death_lip = (disease_free_lipid.loc[cens_lt10_lip[cens_lt10_lip].index, 'DEATH'] == 1).sum() if out_name != 'DEATH' else 0
    lost_to_fu_lip = cens_lt10_lip.sum() - comp_death_lip
    
    evaluable_lip = disease_free_lipid[~cens_lt10_lip]
    n_eval_lip = len(evaluable_lip)
    n_events_lip = events_10yr_lip.sum()
    n_nonevents_lip = nonevents_ge10_lip.sum() + events_after_10yr_lip.sum()
    rate_lip = n_events_lip / n_eval_lip * 100 if n_eval_lip > 0 else 0
    
    results_p3_lipid.append({
        'Outcome': out_name,
        'Lipid_Free_Index_N': len(disease_free_lipid),
        'Censored_LT10y': cens_lt10_lip.sum(),
        'Competing_Deaths': comp_death_lip,
        'Lost_to_FU': lost_to_fu_lip,
        'Events_10y': n_events_lip,
        'NonEvents_10y': n_nonevents_lip,
        'Evaluable_Lipid_N': n_eval_lip,
        'Event_Rate_Pct': rate_lip
    })

df_res_p3 = pd.DataFrame(results_p3)
df_res_p3_lipid = pd.DataFrame(results_p3_lipid)

print("\n--- ALL PERIOD 3 ATTENDEES ---")
print(df_res_p3.to_string(index=False))

print("\n--- LIPID-MEASURED PERIOD 3 ATTENDEES ---")
print(df_res_p3_lipid.to_string(index=False))
