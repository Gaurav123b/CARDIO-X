import pandas as pd
import numpy as np

df = pd.read_csv('data/FraminghamDataset.csv')

p1 = df[df['PERIOD'] == 1].copy().set_index('RANDID')
p3 = df[df['PERIOD'] == 3].copy().set_index('RANDID')
p3['EXAM3_TIME'] = p3['TIME']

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

records = []
for label, out_col, time_col, prev_cols in outcomes:
    # --- Period 1 ---
    if len(prev_cols) > 0:
        prev_p1 = (p1[prev_cols] == 1).any(axis=1) | ((p1[out_col] == 1) & (p1[time_col] <= 0))
    else:
        prev_p1 = pd.Series(False, index=p1.index)
    
    df_p1 = p1[~prev_p1].copy()
    ev_10y_p1 = (df_p1[out_col] == 1) & (df_p1[time_col] > 0) & (df_p1[time_col] <= 3652.5)
    ev_after10y_p1 = (df_p1[out_col] == 1) & (df_p1[time_col] > 3652.5)
    nonev_ge10y_p1 = (df_p1[out_col] == 0) & (df_p1[time_col] >= 3652.5)
    cens_p1 = (df_p1[out_col] == 0) & (df_p1[time_col] < 3652.5)
    comp_death_p1 = (df_p1.loc[cens_p1[cens_p1].index, 'DEATH'] == 1).sum() if out_col != 'DEATH' else 0
    lost_fu_p1 = cens_p1.sum() - comp_death_p1
    
    eval_n_p1 = len(df_p1[~cens_p1])
    n_ev_p1 = ev_10y_p1.sum()
    rate_p1 = n_ev_p1 / eval_n_p1 * 100
    
    # --- Period 3 All ---
    if len(prev_cols) > 0:
        prev_p3 = (p3[prev_cols] == 1).any(axis=1) | ((p3[out_col] == 1) & (p3[time_col] <= p3['EXAM3_TIME']))
    else:
        prev_p3 = pd.Series(False, index=p3.index)
        
    df_p3 = p3[~prev_p3].copy()
    df_p3['delta_t'] = df_p3[time_col] - df_p3['EXAM3_TIME']
    
    ev_10y_p3 = (df_p3[out_col] == 1) & (df_p3['delta_t'] > 0) & (df_p3['delta_t'] <= 3652.5)
    ev_after10y_p3 = (df_p3[out_col] == 1) & (df_p3['delta_t'] > 3652.5)
    nonev_ge10y_p3 = (df_p3[out_col] == 0) & (df_p3['delta_t'] >= 3652.5)
    cens_p3 = (df_p3[out_col] == 0) & (df_p3['delta_t'] < 3652.5)
    comp_death_p3 = (df_p3.loc[cens_p3[cens_p3].index, 'DEATH'] == 1).sum() if out_col != 'DEATH' else 0
    lost_fu_p3 = cens_p3.sum() - comp_death_p3
    
    eval_n_p3 = len(df_p3[~cens_p3])
    n_ev_p3 = ev_10y_p3.sum()
    rate_p3 = n_ev_p3 / eval_n_p3 * 100
    
    # --- Period 3 Lipid-Measured ---
    lipid_mask = p3['HDLC'].notna() & p3['LDLC'].notna() & p3['TOTCHOL'].notna()
    df_p3_lip = df_p3[lipid_mask.loc[df_p3.index]].copy()
    
    ev_10y_p3_lip = (df_p3_lip[out_col] == 1) & (df_p3_lip['delta_t'] > 0) & (df_p3_lip['delta_t'] <= 3652.5)
    nonev_ge10y_p3_lip = (df_p3_lip[out_col] == 0) & (df_p3_lip['delta_t'] >= 3652.5)
    ev_after10y_p3_lip = (df_p3_lip[out_col] == 1) & (df_p3_lip['delta_t'] > 3652.5)
    cens_p3_lip = (df_p3_lip[out_col] == 0) & (df_p3_lip['delta_t'] < 3652.5)
    comp_death_p3_lip = (df_p3_lip.loc[cens_p3_lip[cens_p3_lip].index, 'DEATH'] == 1).sum() if out_col != 'DEATH' else 0
    lost_fu_p3_lip = cens_p3_lip.sum() - comp_death_p3_lip
    
    eval_n_p3_lip = len(df_p3_lip[~cens_p3_lip])
    n_ev_p3_lip = ev_10y_p3_lip.sum()
    rate_p3_lip = n_ev_p3_lip / eval_n_p3_lip * 100
    
    records.append({
        'Disease Outcome': label,
        'P1 Prevalent Excl': prev_p1.sum(),
        'P1 Competing Death': comp_death_p1,
        'P1 Lost to FU': lost_fu_p1,
        'P1 Evaluable N': eval_n_p1,
        'P1 Events': n_ev_p1,
        'P1 Rate %': f"{rate_p1:.2f}%",
        'P3 Prevalent Excl': prev_p3.sum(),
        'P3 Competing Death': comp_death_p3,
        'P3 Lost to FU': lost_fu_p3,
        'P3 Evaluable N': eval_n_p3,
        'P3 Events': n_ev_p3,
        'P3 Rate %': f"{rate_p3:.2f}%",
        'P3 Lipid Eval N': eval_n_p3_lip,
        'P3 Lipid Events': n_ev_p3_lip,
        'P3 Lipid Rate %': f"{rate_p3_lip:.2f}%"
    })

summary_df = pd.DataFrame(records)
print(summary_df.to_string(index=False))
summary_df.to_csv('scratch/cohort_summary.csv', index=False)

