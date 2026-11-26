import pandas as pd
import numpy as np

df = pd.read_csv('data/FraminghamDataset.csv')

print("Dataset Shape:", df.shape)
print("Unique RANDID:", df['RANDID'].nunique())

# Period 1 and Period 3 rows
p1 = df[df['PERIOD'] == 1].copy().set_index('RANDID')
p2 = df[df['PERIOD'] == 2].copy().set_index('RANDID')
p3 = df[df['PERIOD'] == 3].copy().set_index('RANDID')

print(f"Period 1 rows: {len(p1)}, Period 2 rows: {len(p2)}, Period 3 rows: {len(p3)}")

time_cols = ['TIMECVD', 'TIMESTRK', 'TIMECHD', 'TIMEMI', 'TIMEMIFC', 'TIMEAP', 'TIMEHYP', 'TIMEDTH']
outcome_cols = ['CVD', 'STROKE', 'ANYCHD', 'HOSPMI', 'MI_FCHD', 'ANGINA', 'HYPERTEN', 'DEATH']

# Check if time_cols in Period 3 are measured from Exam 1 (baseline) or Exam 3
common_ids = p1.index.intersection(p3.index)
print(f"\nCommon IDs between P1 and P3: {len(common_ids)}")

print("\n--- ARE TIME-TO-EVENT COLUMNS IDENTICAL IN P1 AND P3 ROWS? ---")
for tc in time_cols:
    s1 = p1.loc[common_ids, tc]
    s3 = p3.loc[common_ids, tc]
    identical = (s1 == s3) | (s1.isna() & s3.isna())
    print(f"{tc:10s}: Identical in P1 and P3? {identical.all()} (Identical count: {identical.sum()}/{len(common_ids)})")

# Check TIME column for Period 3
print("\n--- PERIOD 3 EXAM TIME (DAYS FROM BASELINE EXAM 1) ---")
print(p3['TIME'].describe())

print("\n--- MAXIMUM FOLLOW-UP IN DATASET (FROM BASELINE EXAM 1) ---")
for tc in time_cols:
    print(f"{tc:10s}: min={df[tc].min():.1f}, 25%={df[tc].quantile(0.25):.1f}, 50%={df[tc].quantile(0.5):.1f}, 75%={df[tc].quantile(0.75):.1f}, max={df[tc].max():.1f}")

# Now let's analyze post-Period-3 follow-up!
# For a participant attending Period 3, their index date is T_index = p3['TIME']
# The remaining follow-up time for an event or censoring is:
# Remaining_time = TIMECVD - p3['TIME']

print("\n=======================================================")
print("=== PERIOD 3 LANDMARK ANALYSIS: POST-INDEX FOLLOW-UP ===")
print("=======================================================")

p3['EXAM3_TIME'] = p3['TIME']

# Let's inspect for each outcome:
# 1. Did the event happen BEFORE or ON Exam 3? (TIMEEVENT <= EXAM3_TIME) -> Prevalent / Pre-index event!
# 2. Or was PREV* == 1 at Exam 3?
# 3. Post-index follow-up time: delta_time = TIMEEVENT - EXAM3_TIME.
# What is the maximum post-index follow-up time available in the study?

for outcome, tc in zip(outcome_cols, time_cols):
    prev_col = None
    if outcome == 'CVD':
        # PREVCHD, PREVAP, PREVMI, PREVSTRK
        prev_expr = (p3['PREVCHD'] == 1) | (p3['PREVAP'] == 1) | (p3['PREVMI'] == 1) | (p3['PREVSTRK'] == 1)
    elif outcome == 'STROKE':
        prev_expr = (p3['PREVSTRK'] == 1)
    elif outcome == 'ANYCHD':
        prev_expr = (p3['PREVCHD'] == 1) | (p3['PREVAP'] == 1) | (p3['PREVMI'] == 1)
    elif outcome == 'HOSPMI':
        prev_expr = (p3['PREVMI'] == 1)
    elif outcome == 'MI_FCHD':
        prev_expr = (p3['PREVMI'] == 1)
    elif outcome == 'ANGINA':
        prev_expr = (p3['PREVAP'] == 1)
    elif outcome == 'HYPERTEN':
        prev_expr = (p3['PREVHYP'] == 1)
    elif outcome == 'DEATH':
        prev_expr = pd.Series(False, index=p3.index)
    
    # Event before or at Exam 3
    event_prior_to_exam3 = (p3[outcome] == 1) & (p3[tc] <= p3['EXAM3_TIME'])
    
    # Combined pre-existing at Exam 3:
    pre_existing = prev_expr | event_prior_to_exam3
    
    # Free of disease at Exam 3:
    eligible_at_index = ~pre_existing
    
    subset = p3[eligible_at_index].copy()
    subset['delta_t'] = subset[tc] - subset['EXAM3_TIME']
    
    print(f"\nOutcome: {outcome} ({tc})")
    print(f"  Total P3 rows: {len(p3)}")
    print(f"  Pre-existing / Prior event at or before Exam 3: {pre_existing.sum()} (prev_col={prev_expr.sum()}, prior_event={event_prior_to_exam3.sum()})")
    print(f"  Disease-free at Exam 3 index: {len(subset)}")
    print(f"  Post-index follow-up delta_t summary (days):")
    print(f"    min={subset['delta_t'].min():.1f}, median={subset['delta_t'].median():.1f}, max={subset['delta_t'].max():.1f}, max_years={subset['delta_t'].max()/365.25:.2f}")
    
    # Check 10-year follow-up (3652.5 days):
    events_within_10yr = (subset[outcome] == 1) & (subset['delta_t'] > 0) & (subset['delta_t'] <= 3652.5)
    censored_before_10yr_no_event = (subset[outcome] == 0) & (subset['delta_t'] < 3652.5)
    followed_10yr_no_event = (subset[outcome] == 0) & (subset['delta_t'] >= 3652.5)
    events_after_10yr = (subset[outcome] == 1) & (subset['delta_t'] > 3652.5)
    
    print(f"    Events within 10 years (0 < delta_t <= 3652.5): {events_within_10yr.sum()}")
    print(f"    Censored before 10 years without event: {censored_before_10yr_no_event.sum()}")
    print(f"    Followed >= 10 years without event: {followed_10yr_no_event.sum()}")
    print(f"    Events occurring AFTER 10 years: {events_after_10yr.sum()}")
    
    # Also check lipid-complete subset
    lipid_complete = subset['HDLC'].notna() & subset['LDLC'].notna() & subset['TOTCHOL'].notna()
    sub_lipid = subset[lipid_complete].copy()
    events_10yr_lipid = (sub_lipid[outcome] == 1) & (sub_lipid['delta_t'] > 0) & (sub_lipid['delta_t'] <= 3652.5)
    cens_10yr_lipid = (sub_lipid[outcome] == 0) & (sub_lipid['delta_t'] < 3652.5)
    fu_10yr_lipid = (sub_lipid[outcome] == 0) & (sub_lipid['delta_t'] >= 3652.5)
    
    print(f"    --- In Lipid-Complete Subgroup (N={len(sub_lipid)}) ---")
    print(f"      Events within 10 years: {events_10yr_lipid.sum()}")
    print(f"      Censored before 10y: {cens_10yr_lipid.sum()}")
    print(f"      Followed >= 10y: {fu_10yr_lipid.sum()}")
