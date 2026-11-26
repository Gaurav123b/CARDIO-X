"""
CARDIO-X: Phase 6 Multi-Disease Data Extraction Module
======================================================
Extracts and structures the Period 3 landmark cohort for multi-disease
and fractionated lipid-enhanced 10-year incident risk prediction.

Strict Safeguards:
- Period 3 examination serves as landmark prediction index date (T_index = TIME at Period 3).
- Excludes all prevalent disease cases occurring on or before index date.
- Enforces 10-year post-index follow-up horizon (0 < delta_t <= 3652.5 days).
- Excludes indeterminate cases censored before 10 years without event.
- Provides 6 candidate feature combinations with explicit collinearity management.
- Performs stratified participant-level train/test splits without leakage.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# Canonical 14 Clinical Features (Phase 5 Baseline)
SET1_BASELINE14: List[str] = [
    "AGE", "SEX", "CURSMOKE", "CIGPDAY", "educ",
    "BPMEDS", "PREVHYP", "HEARTRTE", "TOTCHOL",
    "BMI", "DIABETES", "GLUCOSE", "SYSBP", "DIABP"
]

# Set 2: Standard Lipoprotein Panel (16 features)
SET2_STANDARD_LIPIDS: List[str] = SET1_BASELINE14 + ["HDLC", "LDLC"]

# Set 3: Atherogenic Non-HDL Panel (16 features)
SET3_NON_HDL: List[str] = SET1_BASELINE14 + ["HDLC", "NON_HDL"]

# Set 4: Atherogenic Ratio Panel (16 features)
SET4_RATIO: List[str] = SET1_BASELINE14 + ["HDLC", "CHOL_RATIO"]

# Set 5: Orthogonal Compartment Panel (15 features: Set 1 w/o TOTCHOL + HDLC + NON_HDL)
SET5_ORTHOGONAL: List[str] = [
    f for f in SET1_BASELINE14 if f != "TOTCHOL"
] + ["HDLC", "NON_HDL"]

# Set 6: Full Regularized Panel (18 features: all lipids and derivations)
SET6_FULL_REGULARIZED: List[str] = SET1_BASELINE14 + ["HDLC", "LDLC", "NON_HDL", "CHOL_RATIO"]

FEATURE_SETS: Dict[str, List[str]] = {
    "set1_baseline14": SET1_BASELINE14,
    "set2_standard_lipids": SET2_STANDARD_LIPIDS,
    "set3_non_hdl": SET3_NON_HDL,
    "set4_ratio": SET4_RATIO,
    "set5_orthogonal": SET5_ORTHOGONAL,
    "set6_full_regularized": SET6_FULL_REGULARIZED,
}

# Continuous vs Categorical/Binary Split for Preprocessing Pipelines
CONTINUOUS_BASE = ["AGE", "CIGPDAY", "SYSBP", "DIABP", "HEARTRTE", "TOTCHOL", "BMI", "GLUCOSE"]
CATEGORICAL_BASE = ["SEX", "CURSMOKE", "educ", "BPMEDS", "PREVHYP", "DIABETES"]

OUTCOME_CONFIGS = {
    "CVD": {
        "time_col": "TIMECVD",
        "prev_cols": ["PREVCHD", "PREVAP", "PREVMI", "PREVSTRK"],
        "display_name": "Overall Cardiovascular Disease (CVD)",
    },
    "ANYCHD": {
        "time_col": "TIMECHD",
        "prev_cols": ["PREVCHD", "PREVAP", "PREVMI"],
        "display_name": "Coronary Heart Disease (ANYCHD)",
    },
    "STROKE": {
        "time_col": "TIMESTRK",
        "prev_cols": ["PREVSTRK"],
        "display_name": "Stroke (Cerebrovascular Accident)",
    },
    "HOSPMI": {
        "time_col": "TIMEMI",
        "prev_cols": ["PREVMI"],
        "display_name": "Hospitalized Myocardial Infarction (HOSPMI)",
    },
    "MI_FCHD": {
        "time_col": "TIMEMIFC",
        "prev_cols": ["PREVMI"],
        "display_name": "Fatal CHD / Hard MI (MI_FCHD)",
    },
    "ANGINA": {
        "time_col": "TIMEAP",
        "prev_cols": ["PREVAP"],
        "display_name": "Angina Pectoris (ANGINA)",
    },
    "HYPERTEN": {
        "time_col": "TIMEHYP",
        "prev_cols": ["PREVHYP"],
        "display_name": "Incident Hypertension (HYPERTEN)",
    },
}


def load_raw_dataset(data_path: Optional[str] = None) -> pd.DataFrame:
    """Loads the Framingham dataset from the configured path."""
    if data_path is None:
        candidates = [
            "data/Framingham Dataset.csv",
            "data/FraminghamDataset.csv",
            "../data/Framingham Dataset.csv",
            "../data/FraminghamDataset.csv",
        ]
        for c in candidates:
            if os.path.exists(c):
                data_path = c
                break
    if data_path is None or not os.path.exists(data_path):
        raise FileNotFoundError(f"Could not locate Framingham dataset at: {data_path}")
    return pd.read_csv(data_path)


def extract_period3_cohort(
    outcome: str = "CVD",
    data_path: Optional[str] = None,
    require_lipids: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extracts the audited Period 3 landmark cohort for a specific disease outcome.

    Parameters:
    -----------
    outcome: One of ['CVD', 'ANYCHD', 'STROKE', 'HOSPMI', 'MI_FCHD', 'ANGINA', 'HYPERTEN']
    data_path: Optional path to dataset CSV
    require_lipids: If True, restricts to participants with measured HDLC and LDLC (N=2,414 for CVD)

    Returns:
    --------
    X: DataFrame of candidate predictor variables (including derived lipids)
    y: Series of binary 10-year incident event targets (1 = event <= 10y, 0 = non-event)
    """
    if outcome not in OUTCOME_CONFIGS:
        raise ValueError(f"Unsupported outcome '{outcome}'. Choose from: {list(OUTCOME_CONFIGS.keys())}")

    df = load_raw_dataset(data_path)
    p3 = df[df["PERIOD"] == 3].copy().set_index("RANDID")

    cfg = OUTCOME_CONFIGS[outcome]
    time_col = cfg["time_col"]
    prev_cols = cfg["prev_cols"]

    # 1. Prevalent disease exclusion at or before Period 3 examination
    prev_mask = (p3[prev_cols] == 1).any(axis=1) | ((p3[outcome] == 1) & (p3[time_col] <= p3["TIME"]))
    df_free = p3[~prev_mask].copy()

    # 2. Post-index follow-up delta (days from Period 3 exam)
    delta_t = df_free[time_col] - df_free["TIME"]

    # 3. 10-year horizon: 3,652.5 tropical days
    is_event = (df_free[outcome] == 1) & (delta_t > 0) & (delta_t <= 3652.5)
    is_nonevent = (delta_t >= 3652.5) | ((delta_t > 3652.5) & (df_free[outcome] == 1))

    # Evaluable population (excludes censored < 10y without event)
    evaluable = df_free[is_event | is_nonevent].copy()
    y_target = is_event[evaluable.index].astype(int)

    # 4. Fractionated lipids filter (if required)
    if require_lipids:
        lipid_mask = evaluable["HDLC"].notna() & evaluable["LDLC"].notna() & evaluable["TOTCHOL"].notna()
        evaluable = evaluable[lipid_mask].copy()
        y_target = y_target[lipid_mask]

    # 5. Compute derived lipid features
    evaluable["NON_HDL"] = evaluable["TOTCHOL"] - evaluable["HDLC"]
    evaluable["CHOL_RATIO"] = np.where(evaluable["HDLC"] > 0, evaluable["TOTCHOL"] / evaluable["HDLC"], np.nan)

    # Ensure binary and categorical fields are properly formatted
    for cat_col in ["SEX", "CURSMOKE", "BPMEDS", "PREVHYP", "DIABETES"]:
        if cat_col in evaluable.columns:
            evaluable[cat_col] = evaluable[cat_col].astype(float)

    return evaluable, y_target


def get_stratified_train_test_split(
    outcome: str = "CVD",
    require_lipids: bool = True,
    test_size: float = 0.20,
    random_state: int = 42,
    data_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Generates a locked, reproducible, stratified participant-level train/test split.
    """
    X, y = extract_period3_cohort(outcome=outcome, require_lipids=require_lipids, data_path=data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def get_feature_types_for_set(feature_list: List[str]) -> Tuple[List[str], List[str]]:
    """Splits a feature set into continuous and categorical/binary subsets for ColumnTransformer."""
    cat_feats = [f for f in feature_list if f in CATEGORICAL_BASE]
    cont_feats = [f for f in feature_list if f not in CATEGORICAL_BASE]
    return cont_feats, cat_feats
