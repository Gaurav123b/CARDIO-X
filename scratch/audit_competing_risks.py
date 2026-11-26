import pandas as pd
import numpy as np

df = pd.read_csv('data/FraminghamDataset.csv')
p3 = df[df['PERIOD'] == 3].copy().set_index('RANDID')
p3['EXAM3_TIME'] = p3['TIME']

print("=== DETAILED CENSORING & COMPETING RISK ANALYSIS FOR CVD AT PERIOD 3 ===")
# CVD prevalent definition:
prev_cvd = (p3['PREVCHD'] == 1) | (p3['PREVAP'] == 1) | (p3['PREVMI'] == 1) | (p3['PREVSTRK'] == 1) | ((p3['CVD'] == 1) & (p3['TIMECVD'] <= p3['EXAM3_TIME']))
eligible_cvd = p3[~prev_cvd].copy()
eligible_cvd['delta_t_cvd'] = eligible_cvd['TIMECVD'] - eligible_cvd['EXAM3_TIME']
eligible_cvd['delta_t_dth'] = eligible_cvd['TIMEDTH'] - eligible_cvd['EXAM3_TIME']

print(f"Total Period 3: {len(p3)}")
print(f"Prevalent CVD at Exam 3: {prev_cvd.sum()}")
print(f"Eligible (free of CVD at Exam 3): {len(eligible_cvd)}")

# Event within 10yr
cvd_10yr_event = (eligible_cvd['CVD'] == 1) & (eligible_cvd['delta_t_cvd'] > 0) & (eligible_cvd['delta_t_cvd'] <= 3652.5)
# Event after 10yr
cvd_after_10yr = (eligible_cvd['CVD'] == 1) & (eligible_cvd['delta_t_cvd'] > 3652.5)
# Non-event followed >= 10yr
cvd_no_event_ge10 = (eligible_cvd['CVD'] == 0) & (eligible_cvd['delta_t_cvd'] >= 3652.5)
# Non-event censored < 10yr
cvd_cens_lt10 = (eligible_cvd['CVD'] == 0) & (eligible_cvd['delta_t_cvd'] < 3652.5)

print(f"\nBreakdown of 2854 CVD-free participants:")
print(f"  Incident CVD within 10 years: {cvd_10yr_event.sum()}")
print(f"  Incident CVD after 10 years: {cvd_after_10yr.sum()}")
print(f"  No CVD, followed >= 10 years: {cvd_no_event_ge10.sum()}")
print(f"  No CVD, follow-up < 10 years: {cvd_cens_lt10.sum()}")

cens_sub = eligible_cvd[cvd_cens_lt10]
print(f"\nFor the {len(cens_sub)} censored before 10 years:")
print(f"  Died before 10 years without CVD (DEATH=1, delta_t_dth < 3652.5): {(cens_sub['DEATH'] == 1).sum()}")
print(f"  Alive at censoring (lost to follow-up / study end before 10y): {(cens_sub['DEATH'] == 0).sum()}")

# Check TIMEDTH for those where DEATH==1
death_without_cvd = cens_sub[cens_sub['DEATH'] == 1]
print(f"  Of those who died, TIMECVD == TIMEDTH? {(death_without_cvd['TIMECVD'] == death_without_cvd['TIMEDTH']).sum()} / {len(death_without_cvd)}")

# Check lipid complete numbers
lipid_mask = eligible_cvd['HDLC'].notna() & eligible_cvd['LDLC'].notna() & eligible_cvd['TOTCHOL'].notna()
elig_lipid = eligible_cvd[lipid_mask]
print(f"\n--- Lipid-Complete Subset (N={len(elig_lipid)}) ---")
ev_lip = (elig_lipid['CVD'] == 1) & (elig_lipid['delta_t_cvd'] > 0) & (elig_lipid['delta_t_cvd'] <= 3652.5)
non_ev_ge10_lip = (elig_lipid['CVD'] == 0) & (elig_lipid['delta_t_cvd'] >= 3652.5)
ev_after10_lip = (elig_lipid['CVD'] == 1) & (elig_lipid['delta_t_cvd'] > 3652.5)
cens_lt10_lip = (elig_lipid['CVD'] == 0) & (elig_lipid['delta_t_cvd'] < 3652.5)
cens_sub_lip = elig_lipid[cens_lt10_lip]

print(f"  Incident CVD within 10 years: {ev_lip.sum()}")
print(f"  CVD after 10 years (non-event at 10y): {ev_after10_lip.sum()}")
print(f"  No CVD, followed >= 10 years: {non_ev_ge10_lip.sum()}")
print(f"  Censored before 10 years without CVD: {cens_lt10_lip.sum()}")
print(f"    - Competing death without CVD: {(cens_sub_lip['DEATH'] == 1).sum()}")
print(f"    - Lost to follow-up / administrative censor: {(cens_sub_lip['DEATH'] == 0).sum()}")
