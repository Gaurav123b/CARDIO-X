"""
Cardio-X: Probability Calibration, Ensembling & Decision Curve Analysis (Phase 5E).

Implements:
1. Probability Calibration:
   - Evaluates uncalibrated baseline probabilities for all 4 Phase 5 models
     (Logistic Regression, Random Forest, XGBoost, Elastic Net).
   - Fits parametric Platt scaling (logistic recalibration on logit scale)
     and non-parametric Isotonic Regression.
   - Strictly uses a 5-fold cross-fitting procedure on the training OOF predictions
     so that the calibrated predictions used for ensemble training are generated
     without using that participant's outcome to fit the calibration mapping (zero target leakage).
   - Evaluates test-set Brier Score, Brier Skill Score (BSS), Calibration-in-the-Large (CITL),
     Calibration Slope (beta), Expected Calibration Error (ECE), and reliability diagrams.
2. Ensemble Modeling:
   - Simple equal-weighted average probability ensemble.
   - Constrained weighted average probability ensemble (optimizing Brier score on cross-fitted OOF).
   - Stacking ensemble (L2-regularized logistic regression meta-model trained on cross-fitted OOF log-odds).
   - Evaluates discrimination (ROC-AUC, Average Precision), calibration, and decision metrics.
3. Decision Curve Analysis (DCA):
   - Computes Net Benefit and avoidable interventions across a prespecified exploratory
     threshold probability range (pt in [0.01, 0.35]), with primary focus on the clinical
     prevention window (pt in [0.05, 0.20]).
   - Benchmarks against standard Treat None and Treat All reference strategies.
   - Mathematically reconciles Net Benefit at pt = 0.10 with test confusion matrix classifications.
4. Paired Non-Parametric Bootstrap Inferential Comparison:
   - Evaluates 95% percentile confidence intervals, paired deltas, and empirical two-sided
     p-values on the held-out test cohort across 1,000 resamples.

Strictly preserves zero data leakage: all calibrators, ensemble weights, and meta-models
are fit exclusively on training data and training-derived out-of-fold predictions.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Ensure repository root is on sys.path
_repo_root = str(Path(__file__).resolve().parent.parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize, root_scalar
from scipy.special import expit, logit
from scipy.stats import norm
import seaborn as sns
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    build_primary_prevention_cohort,
    extract_feature_sets,
    split_dataset,
)
from src.logistic_regression import build_logistic_regression_pipeline
from src.random_forest import build_random_forest_pipeline
from src.xgboost_model import build_xgboost_pipeline
from src.elastic_net_model import build_elastic_net_pipeline


# ---------------------------------------------------------------------------
# Calibration Classes & Estimators
# ---------------------------------------------------------------------------

class PlattCalibrator(BaseEstimator, ClassifierMixin):
    """
    Standard parametric Platt scaling / logistic recalibration estimator.
    
    Fits the univariate logistic recalibration model on log-odds:
        logit(P(Y=1)) = alpha + beta * logit(p)
    where p is clipped to [eps, 1 - eps] to avoid infinite logits.
    
    In biostatistics and clinical prediction modeling, this formulation
    adjusts overall calibration-in-the-large via alpha and corrects
    overconfidence / underconfidence via the calibration slope beta,
    while strictly preserving predictor ranking and ROC-AUC.
    """

    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.intercept_: float = 0.0
        self.coef_: float = 1.0
        self.is_fitted_: bool = False

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        p_arr = np.asarray(p, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=int).ravel()

        p_clipped = np.clip(p_arr, self.eps, 1.0 - self.eps)
        lp = logit(p_clipped).reshape(-1, 1)

        # Fit unpenalized univariate logistic regression
        clf = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        clf.fit(lp, y_arr)

        self.intercept_ = float(clf.intercept_[0])
        self.coef_ = float(clf.coef_[0][0])
        self.is_fitted_ = True
        return self

    def predict_proba(self, p: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise ValueError("PlattCalibrator must be fitted before predict_proba.")
        p_arr = np.asarray(p, dtype=float)
        orig_shape = p_arr.shape
        p_flat = p_arr.ravel()

        p_clipped = np.clip(p_flat, self.eps, 1.0 - self.eps)
        lp = logit(p_clipped)
        cal_lp = self.intercept_ + self.coef_ * lp
        cal_p = expit(cal_lp)
        cal_p = np.clip(cal_p, 0.0, 1.0)

        prob_1 = cal_p.reshape(orig_shape)
        prob_0 = 1.0 - prob_1
        return np.column_stack([prob_0, prob_1])

    def transform(self, p: np.ndarray) -> np.ndarray:
        """Convenience method returning 1D calibrated probability for class 1."""
        return self.predict_proba(p)[:, 1]


class IsotonicCalibrator(BaseEstimator, ClassifierMixin):
    """
    Non-parametric Isotonic Regression probability calibrator.
    
    Fits a monotonic step function:
        P(Y=1) = m(p)
    using pool adjacent violators algorithm (PAVA).
    """

    def __init__(self):
        self.iso_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.is_fitted_: bool = False

    def fit(self, p: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        p_arr = np.asarray(p, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=int).ravel()
        self.iso_.fit(p_arr, y_arr)
        self.is_fitted_ = True
        return self

    def predict_proba(self, p: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise ValueError("IsotonicCalibrator must be fitted before predict_proba.")
        p_arr = np.asarray(p, dtype=float).ravel()
        cal_p = self.iso_.predict(p_arr)
        cal_p = np.clip(cal_p, 0.0, 1.0)
        return np.column_stack([1.0 - cal_p, cal_p])

    def transform(self, p: np.ndarray) -> np.ndarray:
        return self.predict_proba(p)[:, 1]


# ---------------------------------------------------------------------------
# Calibration Metrics Calculation
# ---------------------------------------------------------------------------

def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    reference_prev: float = 0.092593,  # 295 / 3186 (train prevalence)
    n_bins: int = 10,
    eps: float = 1e-6,
) -> Dict[str, Any]:
    """
    Computes rigorous clinical calibration metrics:
    1. Brier score
    2. Brier Skill Score (BSS) relative to training reference prevalence
    3. Calibration-in-the-large (CITL, slope fixed strictly to 1.0):
       logit(P(Y=1)) = CITL + 1.0 * logit(p_hat)
    4. Joint logistic calibration parameters:
       logit(P(Y=1)) = alpha + beta * logit(p_hat)
    5. Expected Calibration Error (ECE) across 10 bins
    6. Reliability diagram coordinates with 95% confidence intervals
    """
    y_arr = np.asarray(y_true, dtype=int).ravel()
    p_arr = np.asarray(y_prob, dtype=float).ravel()
    n = len(y_arr)

    brier = float(brier_score_loss(y_arr, p_arr))
    brier_null = float(np.mean((y_arr - reference_prev) ** 2))
    bss = float((brier_null - brier) / brier_null) if brier_null > 0 else 0.0

    p_clipped = np.clip(p_arr, eps, 1.0 - eps)
    lp = logit(p_clipped)

    # 1. CITL (slope fixed to 1.0) via root-finding on score equation
    def citl_score(a: float) -> float:
        s = expit(a + lp)
        return float(s.sum() - y_arr.sum())

    try:
        root_res = root_scalar(citl_score, bracket=[-15.0, 15.0], method="brentq")
        citl = float(root_res.root)
        s_citl = expit(citl + lp)
        info_citl = float(np.sum(s_citl * (1.0 - s_citl)))
        se_citl = float(np.sqrt(1.0 / info_citl)) if info_citl > 0 else np.nan
        citl_ci_lower = citl - 1.96 * se_citl
        citl_ci_upper = citl + 1.96 * se_citl
    except Exception:
        citl, se_citl, citl_ci_lower, citl_ci_upper = np.nan, np.nan, np.nan, np.nan

    # 2. Joint logistic calibration (alpha and beta unconstrained)
    def joint_cal_nll(params: np.ndarray) -> float:
        a, b = params
        s = expit(a + b * lp)
        s = np.clip(s, 1e-15, 1.0 - 1e-15)
        return -float(np.sum(y_arr * np.log(s) + (1.0 - y_arr) * np.log(1.0 - s)))

    opt_res = minimize(joint_cal_nll, [0.0, 1.0], method="BFGS")
    cal_intercept = float(opt_res.x[0])
    cal_slope = float(opt_res.x[1])

    try:
        cov_matrix = opt_res.hess_inv
        se_slope = float(np.sqrt(cov_matrix[1, 1]))
        slope_ci_lower = cal_slope - 1.96 * se_slope
        slope_ci_upper = cal_slope + 1.96 * se_slope
    except Exception:
        se_slope, slope_ci_lower, slope_ci_upper = np.nan, np.nan, np.nan

    # 3. Expected Calibration Error (ECE) via uniform binning
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        mask = (p_arr >= low) & (p_arr < high) if i < n_bins - 1 else (p_arr >= low) & (p_arr <= high)
        n_in_bin = int(mask.sum())
        if n_in_bin > 0:
            obs = float(y_arr[mask].mean())
            pred = float(p_arr[mask].mean())
            ece += (n_in_bin / n) * abs(obs - pred)
            z = 1.96
            denom = 1.0 + (z**2) / n_in_bin
            center = (obs + (z**2) / (2 * n_in_bin)) / denom
            half = z * np.sqrt((obs * (1.0 - obs) + (z**2) / (4 * n_in_bin)) / n_in_bin) / denom
            bin_stats.append({
                "bin": i + 1,
                "low": low,
                "high": high,
                "count": n_in_bin,
                "pred_mean": pred,
                "obs_mean": obs,
                "obs_ci_lower": max(0.0, center - half),
                "obs_ci_upper": min(1.0, center + half),
            })

    prob_true, prob_pred = calibration_curve(y_arr, p_arr, n_bins=n_bins, strategy="uniform")

    return {
        "brier_score": brier,
        "brier_null": brier_null,
        "brier_skill_score": bss,
        "mean_predicted_probability": float(p_arr.mean()),
        "observed_prevalence": float(y_arr.mean()),
        "citl": citl,
        "citl_se": se_citl,
        "citl_ci_lower": citl_ci_lower,
        "citl_ci_upper": citl_ci_upper,
        "calibration_intercept": cal_intercept,
        "calibration_slope": cal_slope,
        "calibration_slope_se": se_slope,
        "calibration_slope_ci_lower": slope_ci_lower,
        "calibration_slope_ci_upper": slope_ci_upper,
        "ece": float(ece),
        "bin_stats": pd.DataFrame(bin_stats),
        "prob_true": prob_true,
        "prob_pred": prob_pred,
    }


# ---------------------------------------------------------------------------
# Cross-Fitting Calibrators on Training OOF Data (Zero Target Leakage)
# ---------------------------------------------------------------------------

def cross_fit_calibrators_on_oof(
    oof_dict: Dict[str, np.ndarray],
    y_train: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Performs 5-fold cross-fitting of Platt and Isotonic calibrators strictly
    on training out-of-fold predictions.
    
    Guarantees that each participant's calibrated OOF prediction is produced by
    a calibration model fitted WITHOUT using that participant's outcome label.
    This eliminates target leakage when training ensemble weights or stacking meta-models.
    
    Returns
    -------
    Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]
        crossfit_platt_dict, crossfit_isotonic_dict
    """
    y_arr = np.asarray(y_train, dtype=int).ravel()
    n_samples = len(y_arr)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    crossfit_platt: Dict[str, np.ndarray] = {m: np.zeros(n_samples) for m in oof_dict}
    crossfit_isotonic: Dict[str, np.ndarray] = {m: np.zeros(n_samples) for m in oof_dict}

    for fold, (tr_idx, val_idx) in enumerate(cv.split(np.zeros(n_samples), y_arr), 1):
        y_tr = y_arr[tr_idx]

        for m_name, raw_oof in oof_dict.items():
            p_tr = raw_oof[tr_idx]
            p_val = raw_oof[val_idx]

            # Platt scaling cross-fitted
            cal_p = PlattCalibrator().fit(p_tr, y_tr)
            crossfit_platt[m_name][val_idx] = cal_p.transform(p_val)

            # Isotonic regression cross-fitted
            cal_iso = IsotonicCalibrator().fit(p_tr, y_tr)
            crossfit_isotonic[m_name][val_idx] = cal_iso.transform(p_val)

    return crossfit_platt, crossfit_isotonic


# ---------------------------------------------------------------------------
# Ensemble Estimators
# ---------------------------------------------------------------------------

class SimpleAverageEnsemble(BaseEstimator, ClassifierMixin):
    """Equal-weighted probability average of base models."""

    def __init__(self):
        self.is_fitted_: bool = True

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "SimpleAverageEnsemble":
        return self

    def predict_proba(self, P_mat: np.ndarray) -> np.ndarray:
        p_ens = np.mean(P_mat, axis=1)
        p_ens = np.clip(p_ens, 0.0, 1.0)
        return np.column_stack([1.0 - p_ens, p_ens])

    def transform(self, P_mat: np.ndarray) -> np.ndarray:
        return self.predict_proba(P_mat)[:, 1]


class WeightedAverageEnsemble(BaseEstimator, ClassifierMixin):
    """
    Constrained optimal weighted average ensemble.
    
    Optimizes weights w_m >= 0 summing to 1.0 by minimizing
    the Brier score on cross-fitted training out-of-fold predictions.
    """

    def __init__(self):
        self.weights_: np.ndarray = np.array([])
        self.is_fitted_: bool = False

    def fit(self, P_mat: np.ndarray, y: np.ndarray) -> "WeightedAverageEnsemble":
        y_arr = np.asarray(y, dtype=int).ravel()
        n_models = P_mat.shape[1]

        def brier_obj(w: np.ndarray) -> float:
            p_blend = np.dot(P_mat, w)
            return float(np.mean((y_arr - p_blend) ** 2))

        init_w = np.full(n_models, 1.0 / n_models)
        bounds = [(0.0, 1.0) for _ in range(n_models)]
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

        res = minimize(
            brier_obj,
            init_w,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={"ftol": 1e-9, "maxiter": 1000},
        )
        self.weights_ = res.x / np.sum(res.x)
        self.is_fitted_ = True
        return self

    def predict_proba(self, P_mat: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise ValueError("WeightedAverageEnsemble must be fitted.")
        p_ens = np.dot(P_mat, self.weights_)
        p_ens = np.clip(p_ens, 0.0, 1.0)
        return np.column_stack([1.0 - p_ens, p_ens])

    def transform(self, P_mat: np.ndarray) -> np.ndarray:
        return self.predict_proba(P_mat)[:, 1]


class StackingMetaModel(BaseEstimator, ClassifierMixin):
    """
    Stacking ensemble with regularized logistic regression meta-model.
    
    Trained strictly on cross-fitted base-model out-of-fold log-odds,
    ensuring zero target leakage.
    """

    def __init__(self, C: float = 1.0, eps: float = 1e-6):
        self.C = C
        self.eps = eps
        self.meta_clf_ = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=1000)
        self.is_fitted_: bool = False

    def fit(self, P_mat: np.ndarray, y: np.ndarray) -> "StackingMetaModel":
        y_arr = np.asarray(y, dtype=int).ravel()
        p_clipped = np.clip(P_mat, self.eps, 1.0 - self.eps)
        L_mat = logit(p_clipped)

        self.meta_clf_.fit(L_mat, y_arr)
        self.is_fitted_ = True
        return self

    def predict_proba(self, P_mat: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise ValueError("StackingMetaModel must be fitted.")
        p_clipped = np.clip(P_mat, self.eps, 1.0 - self.eps)
        L_mat = logit(p_clipped)
        return self.meta_clf_.predict_proba(L_mat)

    def transform(self, P_mat: np.ndarray) -> np.ndarray:
        return self.predict_proba(P_mat)[:, 1]


# ---------------------------------------------------------------------------
# Decision Curve Analysis (DCA)
# ---------------------------------------------------------------------------

def calculate_dca(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Calculates Decision Curve Analysis (DCA) Net Benefit across threshold probabilities.
    
    Standard formulation (Vickers & Elkin, 2006):
        Net Benefit = (TP / N) - (FP / N) * (pt / (1 - pt))
    
    Reference strategies:
        Treat None: Net Benefit = 0
        Treat All:  Net Benefit = (Events / N) - (Non-events / N) * (pt / (1 - pt))
    
    Interventions avoided per 100 participants:
        (Net Benefit_model - Net Benefit_treat_all) * ((1 - pt) / pt) * 100
        
    Also returns exact TP, FP, TN, FN counts at each threshold to ensure 100%
    verifiable mathematical consistency with confusion-matrix classifications.
    """
    y_arr = np.asarray(y_true, dtype=int).ravel()
    p_arr = np.asarray(y_prob, dtype=float).ravel()
    n = len(y_arr)
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))

    if thresholds is None:
        thresholds = np.unique(np.sort(np.concatenate([np.linspace(0.01, 0.35, 35), [0.075]])))

    nb_model = []
    nb_all = []
    nb_none = []
    interventions_avoided = []
    tps = []
    fps = []
    tns = []
    fns = []

    for pt in thresholds:
        weight = pt / (1.0 - pt)

        tp = int(np.sum((p_arr >= pt) & (y_arr == 1)))
        fp = int(np.sum((p_arr >= pt) & (y_arr == 0)))
        tn = n_neg - fp
        fn = n_pos - tp

        nb_m = (tp / n) - (fp / n) * weight
        nb_a = (n_pos / n) - (n_neg / n) * weight

        nb_model.append(nb_m)
        nb_all.append(nb_a)
        nb_none.append(0.0)

        # Theoretical reduction in test-positive classifications per 100 participants relative to treat-all
        avoided = (nb_m - nb_a) * ((1.0 - pt) / pt) * 100.0
        interventions_avoided.append(avoided)

        tps.append(tp)
        fps.append(fp)
        tns.append(tn)
        fns.append(fn)

    return {
        "thresholds": np.asarray(thresholds, dtype=float),
        "net_benefit_model": np.asarray(nb_model, dtype=float),
        "net_benefit_all": np.asarray(nb_all, dtype=float),
        "net_benefit_none": np.asarray(nb_none, dtype=float),
        "interventions_avoided": np.asarray(interventions_avoided, dtype=float),
        "tp": np.asarray(tps, dtype=int),
        "fp": np.asarray(fps, dtype=int),
        "tn": np.asarray(tns, dtype=int),
        "fn": np.asarray(fns, dtype=int),
    }


# ---------------------------------------------------------------------------
# Paired Non-Parametric Bootstrap Comparisons
# ---------------------------------------------------------------------------

def compute_paired_bootstrap_comparisons(
    y_test: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    reference_model: str = "Ensemble Stacking",
    n_bootstraps: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Computes paired non-parametric bootstrap differences and paired Monte Carlo permutation tests
    on the held-out test cohort.
    
    Resamples participant indices with replacement (B = 1000), evaluating all models
    on the identical resampled participant cohorts.
    Calculates 95% percentile confidence intervals for ROC-AUC, Brier score, and Net Benefit
    at pt = 0.10.
    
    Additionally computes two-sided paired Monte Carlo permutation p-values under the
    exchangeability null hypothesis H0: (p_A, p_Ref) =_d (p_Ref, p_A), along with
    both outcome-specific (m = 6) and conservative omnibus (m = 18) Holm-Bonferroni
    step-down multiplicity adjustments.
    """
    y_arr = np.asarray(y_test, dtype=int).ravel()
    n = len(y_arr)
    rng = np.random.RandomState(random_state)

    ref_probs = probs_dict[reference_model]

    # 1. Paired Monte Carlo Permutation Testing under H0: exchangeability
    perm_p_raw_auc: Dict[str, float] = {}
    perm_p_raw_brier: Dict[str, float] = {}
    perm_p_raw_nb10: Dict[str, float] = {}

    pt = 0.10
    wt = pt / (1.0 - pt)
    obs_auc_ref = roc_auc_score(y_arr, ref_probs)
    obs_brier_ref = brier_score_loss(y_arr, ref_probs)
    obs_nb_ref = (np.sum((ref_probs >= pt) & (y_arr == 1)) / n) - (np.sum((ref_probs >= pt) & (y_arr == 0)) / n) * wt

    rng_perm = np.random.RandomState(random_state)
    for model_name, comp_probs in probs_dict.items():
        if model_name == reference_model:
            perm_p_raw_auc[model_name] = 1.0
            perm_p_raw_brier[model_name] = 1.0
            perm_p_raw_nb10[model_name] = 1.0
            continue

        obs_diff_auc = roc_auc_score(y_arr, comp_probs) - obs_auc_ref
        obs_diff_brier = brier_score_loss(y_arr, comp_probs) - obs_brier_ref
        obs_nb_comp = (np.sum((comp_probs >= pt) & (y_arr == 1)) / n) - (np.sum((comp_probs >= pt) & (y_arr == 0)) / n) * wt
        obs_diff_nb = obs_nb_comp - obs_nb_ref

        perm_diffs_auc = []
        perm_diffs_brier = []
        perm_diffs_nb = []

        for _ in range(n_bootstraps):
            swap = rng_perm.rand(n) < 0.5
            p1 = np.where(swap, ref_probs, comp_probs)
            p2 = np.where(swap, comp_probs, ref_probs)

            perm_diffs_auc.append(roc_auc_score(y_arr, p1) - roc_auc_score(y_arr, p2))
            perm_diffs_brier.append(brier_score_loss(y_arr, p1) - brier_score_loss(y_arr, p2))
            nb1 = (np.sum((p1 >= pt) & (y_arr == 1)) / n) - (np.sum((p1 >= pt) & (y_arr == 0)) / n) * wt
            nb2 = (np.sum((p2 >= pt) & (y_arr == 1)) / n) - (np.sum((p2 >= pt) & (y_arr == 0)) / n) * wt
            perm_diffs_nb.append(nb1 - nb2)

        perm_diffs_auc = np.array(perm_diffs_auc)
        perm_diffs_brier = np.array(perm_diffs_brier)
        perm_diffs_nb = np.array(perm_diffs_nb)

        # Exact two-sided Monte Carlo permutation p-value with continuity correction (+1 / (B+1))
        perm_p_raw_auc[model_name] = float((1.0 + np.sum(np.abs(perm_diffs_auc) >= np.abs(obs_diff_auc))) / (n_bootstraps + 1.0))
        perm_p_raw_brier[model_name] = float((1.0 + np.sum(np.abs(perm_diffs_brier) >= np.abs(obs_diff_brier))) / (n_bootstraps + 1.0))
        perm_p_raw_nb10[model_name] = float((1.0 + np.sum(np.abs(perm_diffs_nb) >= np.abs(obs_diff_nb))) / (n_bootstraps + 1.0))

    def apply_holm(raw_dict: Dict[str, float]) -> Dict[str, float]:
        non_ref = [k for k in raw_dict if k != reference_model]
        sorted_k = sorted(non_ref, key=lambda k: raw_dict[k])
        m = len(sorted_k)
        adj = {}
        running_max = 0.0
        for i, k in enumerate(sorted_k):
            val = min(1.0, raw_dict[k] * (m - i))
            running_max = max(running_max, val)
            adj[k] = running_max
        adj[reference_model] = 1.0
        return adj

    # Family A: Outcome-Specific Multiplicity Correction (m = 6 per metric)
    perm_p_holm_auc = apply_holm(perm_p_raw_auc)
    perm_p_holm_brier = apply_holm(perm_p_raw_brier)
    perm_p_holm_nb10 = apply_holm(perm_p_raw_nb10)

    # Family B: Omnibus Conservative Multiplicity Correction (m = 18 across all 6 models x 3 metrics)
    global_raw = []
    for m_name in probs_dict:
        if m_name == reference_model:
            continue
        global_raw.append(((m_name, "auc"), perm_p_raw_auc[m_name]))
        global_raw.append(((m_name, "brier"), perm_p_raw_brier[m_name]))
        global_raw.append(((m_name, "nb10"), perm_p_raw_nb10[m_name]))

    global_raw.sort(key=lambda x: x[1])
    m_total = len(global_raw)  # 18
    global_adj = {}
    running_max_global = 0.0
    for i, ((m_name, metric), raw_p) in enumerate(global_raw):
        val = min(1.0, raw_p * (m_total - i))
        running_max_global = max(running_max_global, val)
        global_adj[(m_name, metric)] = running_max_global

    perm_p_holm_global_auc = {
        m: (global_adj.get((m, "auc"), 1.0) if m != reference_model else 1.0)
        for m in probs_dict
    }
    perm_p_holm_global_brier = {
        m: (global_adj.get((m, "brier"), 1.0) if m != reference_model else 1.0)
        for m in probs_dict
    }
    perm_p_holm_global_nb10 = {
        m: (global_adj.get((m, "nb10"), 1.0) if m != reference_model else 1.0)
        for m in probs_dict
    }

    # 2. Paired Bootstrap Confidence Intervals
    records = []
    for model_name, comp_probs in probs_dict.items():
        boot_ref_auc = []
        boot_comp_auc = []
        boot_diff_auc = []

        boot_ref_brier = []
        boot_comp_brier = []
        boot_diff_brier = []

        boot_ref_nb10 = []
        boot_comp_nb10 = []
        boot_diff_nb10 = []

        for b in range(n_bootstraps):
            idx = rng.randint(0, n, size=n)
            y_b = y_arr[idx]

            # Skip degenerate resamples with zero events or controls
            if y_b.sum() == 0 or y_b.sum() == n:
                continue

            ref_b = ref_probs[idx]
            comp_b = comp_probs[idx]

            # 1. ROC-AUC
            auc_ref = roc_auc_score(y_b, ref_b)
            auc_comp = roc_auc_score(y_b, comp_b)
            boot_ref_auc.append(auc_ref)
            boot_comp_auc.append(auc_comp)
            boot_diff_auc.append(auc_comp - auc_ref)

            # 2. Brier score
            brier_ref = brier_score_loss(y_b, ref_b)
            brier_comp = brier_score_loss(y_b, comp_b)
            boot_ref_brier.append(brier_ref)
            boot_comp_brier.append(brier_comp)
            boot_diff_brier.append(brier_comp - brier_ref)

            # 3. Net Benefit at pt = 0.10
            nb_ref = (np.sum((ref_b >= pt) & (y_b == 1)) / n) - (np.sum((ref_b >= pt) & (y_b == 0)) / n) * wt
            nb_comp = (np.sum((comp_b >= pt) & (y_b == 1)) / n) - (np.sum((comp_b >= pt) & (y_b == 0)) / n) * wt
            boot_ref_nb10.append(nb_ref)
            boot_comp_nb10.append(nb_comp)
            boot_diff_nb10.append(nb_comp - nb_ref)

        diff_auc_arr = np.array(boot_diff_auc)
        diff_brier_arr = np.array(boot_diff_brier)
        diff_nb10_arr = np.array(boot_diff_nb10)

        records.append({
            "model_name": model_name,
            "roc_auc_point": float(roc_auc_score(y_arr, comp_probs)),
            "roc_auc_ci_lower": float(np.percentile(boot_comp_auc, 2.5)),
            "roc_auc_ci_upper": float(np.percentile(boot_comp_auc, 97.5)),
            "delta_auc_vs_ref": float(np.mean(diff_auc_arr)),
            "delta_auc_ci_lower": float(np.percentile(diff_auc_arr, 2.5)),
            "delta_auc_ci_upper": float(np.percentile(diff_auc_arr, 97.5)),
            "perm_p_raw_auc": perm_p_raw_auc[model_name],
            "perm_p_holm_auc": perm_p_holm_auc[model_name],
            "perm_p_holm_global_auc": perm_p_holm_global_auc[model_name],
            "p_value_auc": perm_p_holm_global_auc[model_name],
            "brier_point": float(brier_score_loss(y_arr, comp_probs)),
            "brier_ci_lower": float(np.percentile(boot_comp_brier, 2.5)),
            "brier_ci_upper": float(np.percentile(boot_comp_brier, 97.5)),
            "delta_brier_vs_ref": float(np.mean(diff_brier_arr)),
            "delta_brier_ci_lower": float(np.percentile(diff_brier_arr, 2.5)),
            "delta_brier_ci_upper": float(np.percentile(diff_brier_arr, 97.5)),
            "perm_p_raw_brier": perm_p_raw_brier[model_name],
            "perm_p_holm_brier": perm_p_holm_brier[model_name],
            "perm_p_holm_global_brier": perm_p_holm_global_brier[model_name],
            "p_value_brier": perm_p_holm_global_brier[model_name],
            "nb10_point": float(calculate_dca(y_arr, comp_probs, [0.10])["net_benefit_model"][0]),
            "nb10_ci_lower": float(np.percentile(boot_comp_nb10, 2.5)),
            "nb10_ci_upper": float(np.percentile(boot_comp_nb10, 97.5)),
            "delta_nb10_vs_ref": float(np.mean(diff_nb10_arr)),
            "delta_nb10_ci_lower": float(np.percentile(diff_nb10_arr, 2.5)),
            "delta_nb10_ci_upper": float(np.percentile(diff_nb10_arr, 97.5)),
            "perm_p_raw_nb10": perm_p_raw_nb10[model_name],
            "perm_p_holm_nb10": perm_p_holm_nb10[model_name],
            "perm_p_holm_global_nb10": perm_p_holm_global_nb10[model_name],
            "p_value_nb10": perm_p_holm_global_nb10[model_name],
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Out-of-Fold Generation Function
# ---------------------------------------------------------------------------

def generate_base_model_oof_predictions(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Generates leakage-free 5-Fold Stratified CV out-of-fold predictions
    for all four benchmark models on the training partition.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n_samples = len(X_train)

    oof_lr = np.zeros(n_samples)
    oof_rf = np.zeros(n_samples)
    oof_xgb = np.zeros(n_samples)
    oof_en = np.zeros(n_samples)

    print("Generating 5-Fold Stratified CV OOF Predictions on Training Data (N = 3,186)...")
    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
        print(f"  Training Fold {fold}/{n_splits}...")
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]

        # 1. Logistic Regression (balanced)
        m_lr = build_logistic_regression_pipeline(
            feature_set="standard_bp",
            class_weight="balanced",
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=random_state,
        )
        m_lr.fit(X_tr, y_tr)
        oof_lr[val_idx] = m_lr.predict_proba(X_val)[:, 1]

        # 2. Random Forest (balanced_subsample)
        m_rf = build_random_forest_pipeline(
            feature_set="standard_bp",
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        )
        m_rf.fit(X_tr, y_tr)
        oof_rf[val_idx] = m_rf.predict_proba(X_val)[:, 1]

        # 3. XGBoost (unweighted)
        m_xgb = build_xgboost_pipeline(
            feature_set="standard_bp",
            n_estimators=150,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_alpha=0.5,
            reg_lambda=2.0,
            scale_pos_weight=1.0,
            random_state=random_state,
            n_jobs=1,
        )
        m_xgb.fit(X_tr, y_tr)
        oof_xgb[val_idx] = m_xgb.predict_proba(X_val)[:, 1]

        # 4. Elastic Net (unweighted)
        m_en = build_elastic_net_pipeline(
            feature_set="standard_bp",
            C=0.1,
            l1_ratio=0.7,
            class_weight=None,
            max_iter=3000,
            tol=1e-4,
            random_state=random_state,
        )
        m_en.fit(X_tr, y_tr)
        oof_en[val_idx] = m_en.predict_proba(X_val)[:, 1]

    oof_df = pd.DataFrame({
        "sample_index": X_train.index.values,
        "true_label": y_train.values,
        "prob_lr_raw": oof_lr,
        "prob_rf_raw": oof_rf,
        "prob_xgb_raw": oof_xgb,
        "prob_en_raw": oof_en,
    })

    oof_dict = {
        "LR": oof_lr,
        "RF": oof_rf,
        "XGB": oof_xgb,
        "EN": oof_en,
    }

    return oof_df, oof_dict


# ---------------------------------------------------------------------------
# Nested Cross-Validation for Genuinely Leakage-Free Outer-Fold Predictions
# ---------------------------------------------------------------------------

def generate_nested_outer_fold_predictions(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits_outer: int = 5,
    n_splits_inner: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Executes a fully nested cross-validation architecture on the training partition
    (N = 3,186) to eliminate BOTH direct and indirect target leakage:

    1. Outer 5-fold Stratified split partitions D_train into (T_k, V_k).
    2. For each outer fold k:
       a. Outer base models are trained strictly on T_k (never observing V_k)
          and predict raw probabilities on V_k.
       b. An inner 5-fold Stratified split is executed strictly within T_k to produce
          inner OOF predictions for T_k.
       c. Calibrators (Platt and Isotonic) are fitted strictly on T_k's inner OOF
          predictions and T_k's labels (never observing V_k).
       d. The fitted calibrators transform:
          - T_k's inner OOF predictions (to train ensembles).
          - V_k's outer raw predictions (to produce leakage-free calibrated predictions for V_k).
       e. Ensemble models (Weighted Average and Stacking Meta-Model) are fitted strictly
          on T_k's calibrated inner OOF predictions and T_k's labels (never observing V_k).
       f. The fitted ensemble models transform V_k's calibrated predictions.
    3. Assembles full training-cohort out-of-fold predictions where every participant in V_k
       is predicted by base models, calibrators, and ensemble weights fitted with zero exposure
       to V_k's features or outcome labels.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, np.ndarray]]
        oof_df, oof_dict
    """
    y_arr = np.asarray(y_train, dtype=int).ravel()
    n_samples = len(y_arr)
    cv_outer = StratifiedKFold(n_splits=n_splits_outer, shuffle=True, random_state=random_state)

    oof_lr = np.zeros(n_samples)
    oof_rf = np.zeros(n_samples)
    oof_xgb = np.zeros(n_samples)
    oof_en = np.zeros(n_samples)

    oof_lr_platt = np.zeros(n_samples)
    oof_lr_iso = np.zeros(n_samples)
    oof_rf_platt = np.zeros(n_samples)
    oof_rf_iso = np.zeros(n_samples)
    oof_xgb_platt = np.zeros(n_samples)
    oof_xgb_iso = np.zeros(n_samples)
    oof_en_platt = np.zeros(n_samples)
    oof_en_iso = np.zeros(n_samples)

    oof_ens_simple = np.zeros(n_samples)
    oof_ens_weighted = np.zeros(n_samples)
    oof_ens_stacking = np.zeros(n_samples)

    print(f"Generating Fully Nested {n_splits_outer}x{n_splits_inner} CV Outer Predictions (N = {n_samples})...")
    for fold_out, (tr_out_idx, val_out_idx) in enumerate(cv_outer.split(X_train, y_train), 1):
        print(f"  Outer Fold {fold_out}/{n_splits_outer}: Training outer base models and inner {n_splits_inner}-fold CV...")
        X_tr_out, y_tr_out = X_train.iloc[tr_out_idx], y_train.iloc[tr_out_idx]
        X_val_out, y_val_out = X_train.iloc[val_out_idx], y_train.iloc[val_out_idx]

        # 1. Fit outer base models on X_tr_out (never seeing X_val_out, y_val_out)
        m_lr_out = build_logistic_regression_pipeline(
            feature_set="standard_bp", class_weight="balanced", C=1.0, solver="lbfgs", max_iter=1000, random_state=random_state
        )
        m_lr_out.fit(X_tr_out, y_tr_out)

        m_rf_out = build_random_forest_pipeline(
            feature_set="standard_bp", n_estimators=200, class_weight="balanced_subsample", random_state=random_state, n_jobs=n_jobs
        )
        m_rf_out.fit(X_tr_out, y_tr_out)

        m_xgb_out = build_xgboost_pipeline(
            feature_set="standard_bp", n_estimators=150, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=3, reg_alpha=0.5, reg_lambda=2.0, scale_pos_weight=1.0, random_state=random_state, n_jobs=n_jobs
        )
        m_xgb_out.fit(X_tr_out, y_tr_out)

        m_en_out = build_elastic_net_pipeline(
            feature_set="standard_bp", C=0.1, l1_ratio=0.7, class_weight=None, max_iter=3000, tol=1e-4, random_state=random_state
        )
        m_en_out.fit(X_tr_out, y_tr_out)

        p_val_raw = {
            "LR": m_lr_out.predict_proba(X_val_out)[:, 1],
            "RF": m_rf_out.predict_proba(X_val_out)[:, 1],
            "XGB": m_xgb_out.predict_proba(X_val_out)[:, 1],
            "EN": m_en_out.predict_proba(X_val_out)[:, 1],
        }
        oof_lr[val_out_idx] = p_val_raw["LR"]
        oof_rf[val_out_idx] = p_val_raw["RF"]
        oof_xgb[val_out_idx] = p_val_raw["XGB"]
        oof_en[val_out_idx] = p_val_raw["EN"]

        # 2. Inner CV strictly on X_tr_out to generate inner OOF predictions
        cv_inner = StratifiedKFold(n_splits=n_splits_inner, shuffle=True, random_state=random_state + fold_out)
        inner_splits = list(cv_inner.split(X_tr_out, y_tr_out))
        inner_folds = [val_idx for _, val_idx in inner_splits]
        n_in = len(X_tr_out)

        # Single-fold excluded base models: trained on T_k \ inner_folds[j], predicts inner_folds[j]
        # This gives raw inner OOF predictions on T_k: inner_oof[m]
        inner_oof = {m: np.zeros(n_in) for m in ["LR", "RF", "XGB", "EN"]}
        for j in range(n_splits_inner):
            tr_idx = np.concatenate([inner_folds[m] for m in range(n_splits_inner) if m != j])
            val_idx = inner_folds[j]
            X_tr_in, y_tr_in = X_tr_out.iloc[tr_idx], y_tr_out.iloc[tr_idx]
            X_val_in = X_tr_out.iloc[val_idx]

            m_lr_in = build_logistic_regression_pipeline(
                feature_set="standard_bp", class_weight="balanced", C=1.0, solver="lbfgs", max_iter=1000, random_state=random_state
            ).fit(X_tr_in, y_tr_in)
            m_rf_in = build_random_forest_pipeline(
                feature_set="standard_bp", n_estimators=200, class_weight="balanced_subsample", random_state=random_state, n_jobs=n_jobs
            ).fit(X_tr_in, y_tr_in)
            m_xgb_in = build_xgboost_pipeline(
                feature_set="standard_bp", n_estimators=150, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=3, reg_alpha=0.5, reg_lambda=2.0, scale_pos_weight=1.0, random_state=random_state, n_jobs=n_jobs
            ).fit(X_tr_in, y_tr_in)
            m_en_in = build_elastic_net_pipeline(
                feature_set="standard_bp", C=0.1, l1_ratio=0.7, class_weight=None, max_iter=3000, tol=1e-4, random_state=random_state
            ).fit(X_tr_in, y_tr_in)

            inner_oof["LR"][val_idx] = m_lr_in.predict_proba(X_val_in)[:, 1]
            inner_oof["RF"][val_idx] = m_rf_in.predict_proba(X_val_in)[:, 1]
            inner_oof["XGB"][val_idx] = m_xgb_in.predict_proba(X_val_in)[:, 1]
            inner_oof["EN"][val_idx] = m_en_in.predict_proba(X_val_in)[:, 1]

        # 3. Pairwise-excluded base models for genuinely nested calibration cross-fitting:
        # For each unordered pair of inner folds (a, b) with 0 <= a < b < n_splits_inner:
        # Base models are trained on T_k \ (inner_folds[a] U inner_folds[b]).
        # They predict inner_folds[b] (when fold a is held out from calibration training)
        # AND inner_folds[a] (when fold b is held out from calibration training).
        # Neither inner_folds[a] nor inner_folds[b] was seen during training!
        pair_oof = {m: {} for m in ["LR", "RF", "XGB", "EN"]}
        for a in range(n_splits_inner):
            for b in range(a + 1, n_splits_inner):
                sub_tr_idx = np.concatenate([inner_folds[m] for m in range(n_splits_inner) if m != a and m != b])
                X_sub_tr, y_sub_tr = X_tr_out.iloc[sub_tr_idx], y_tr_out.iloc[sub_tr_idx]

                m_lr_pair = build_logistic_regression_pipeline(
                    feature_set="standard_bp", class_weight="balanced", C=1.0, solver="lbfgs", max_iter=1000, random_state=random_state
                ).fit(X_sub_tr, y_sub_tr)
                m_rf_pair = build_random_forest_pipeline(
                    feature_set="standard_bp", n_estimators=200, class_weight="balanced_subsample", random_state=random_state, n_jobs=n_jobs
                ).fit(X_sub_tr, y_sub_tr)
                m_xgb_pair = build_xgboost_pipeline(
                    feature_set="standard_bp", n_estimators=150, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=3, reg_alpha=0.5, reg_lambda=2.0, scale_pos_weight=1.0, random_state=random_state, n_jobs=n_jobs
                ).fit(X_sub_tr, y_sub_tr)
                m_en_pair = build_elastic_net_pipeline(
                    feature_set="standard_bp", C=0.1, l1_ratio=0.7, class_weight=None, max_iter=3000, tol=1e-4, random_state=random_state
                ).fit(X_sub_tr, y_sub_tr)

                X_val_b = X_tr_out.iloc[inner_folds[b]]
                pair_oof["LR"][(a, b)] = m_lr_pair.predict_proba(X_val_b)[:, 1]
                pair_oof["RF"][(a, b)] = m_rf_pair.predict_proba(X_val_b)[:, 1]
                pair_oof["XGB"][(a, b)] = m_xgb_pair.predict_proba(X_val_b)[:, 1]
                pair_oof["EN"][(a, b)] = m_en_pair.predict_proba(X_val_b)[:, 1]

                X_val_a = X_tr_out.iloc[inner_folds[a]]
                pair_oof["LR"][(b, a)] = m_lr_pair.predict_proba(X_val_a)[:, 1]
                pair_oof["RF"][(b, a)] = m_rf_pair.predict_proba(X_val_a)[:, 1]
                pair_oof["XGB"][(b, a)] = m_xgb_pair.predict_proba(X_val_a)[:, 1]
                pair_oof["EN"][(b, a)] = m_en_pair.predict_proba(X_val_a)[:, 1]

        # 4. Genuinely Nested Cross-Fitting of Calibrators on T_k:
        # For each calibration validation fold j, construct calibration-training inputs strictly from
        # the remaining folds (m != j). Each fold m was predicted by a model that excluded fold m AND excluded fold j.
        # Zero direct or indirect exposure to fold j!
        inner_cal_crossfit = {m: np.zeros(n_in) for m in ["LR", "RF", "XGB", "EN"]}
        for j in range(n_splits_inner):
            cal_val_idx = inner_folds[j]
            cal_tr_idx_list = [inner_folds[m] for m in range(n_splits_inner) if m != j]
            cal_tr_idx = np.concatenate(cal_tr_idx_list)
            y_cal_tr = y_tr_out.iloc[cal_tr_idx].values

            for m in ["LR", "RF", "XGB", "EN"]:
                cal_tr_preds = np.concatenate([pair_oof[m][(j, fold_m)] for fold_m in range(n_splits_inner) if fold_m != j])
                cal_inner_fold = PlattCalibrator().fit(cal_tr_preds, y_cal_tr)
                inner_cal_crossfit[m][cal_val_idx] = cal_inner_fold.transform(inner_oof[m][cal_val_idx])

        # Outer Calibrators: fit on all of inner_oof[m] (across full T_k) to transform outer validation V_k
        cal_p = {}
        cal_iso = {}
        p_val_cal = {}
        p_val_iso = {}

        for m in ["LR", "RF", "XGB", "EN"]:
            cal_p[m] = PlattCalibrator().fit(inner_oof[m], y_tr_out.values)
            cal_iso[m] = IsotonicCalibrator().fit(inner_oof[m], y_tr_out.values)

            p_val_cal[m] = cal_p[m].transform(p_val_raw[m])
            p_val_iso[m] = cal_iso[m].transform(p_val_raw[m])

        oof_lr_platt[val_out_idx] = p_val_cal["LR"]
        oof_rf_platt[val_out_idx] = p_val_cal["RF"]
        oof_xgb_platt[val_out_idx] = p_val_cal["XGB"]
        oof_en_platt[val_out_idx] = p_val_cal["EN"]

        oof_lr_iso[val_out_idx] = p_val_iso["LR"]
        oof_rf_iso[val_out_idx] = p_val_iso["RF"]
        oof_xgb_iso[val_out_idx] = p_val_iso["XGB"]
        oof_en_iso[val_out_idx] = p_val_iso["EN"]

        # 5. Fit ensembles strictly on GENUINELY CROSS-FITTED calibrated predictions (inner_cal_crossfit) and y_tr_out
        P_inner_mat = np.column_stack([inner_cal_crossfit[m] for m in ["LR", "RF", "XGB", "EN"]])
        P_val_mat = np.column_stack([p_val_cal[m] for m in ["LR", "RF", "XGB", "EN"]])

        # Simple average
        oof_ens_simple[val_out_idx] = SimpleAverageEnsemble().transform(P_val_mat)

        # Weighted average
        ens_w = WeightedAverageEnsemble().fit(P_inner_mat, y_tr_out.values)
        oof_ens_weighted[val_out_idx] = ens_w.transform(P_val_mat)

        # Stacking meta-model
        ens_s = StackingMetaModel(C=1.0).fit(P_inner_mat, y_tr_out.values)
        oof_ens_stacking[val_out_idx] = ens_s.transform(P_val_mat)

    oof_df = pd.DataFrame({
        "sample_index": X_train.index.values,
        "true_label": y_train.values,
        # Raw Base OOF
        "prob_lr_raw": oof_lr,
        "prob_rf_raw": oof_rf,
        "prob_xgb_raw": oof_xgb,
        "prob_en_raw": oof_en,
        # Nested Cross-Fitted Platt
        "prob_lr_crossfit_platt": oof_lr_platt,
        "prob_lr_crossfit_isotonic": oof_lr_iso,
        "prob_rf_crossfit_platt": oof_rf_platt,
        "prob_rf_crossfit_isotonic": oof_rf_iso,
        "prob_xgb_crossfit_platt": oof_xgb_platt,
        "prob_xgb_crossfit_isotonic": oof_xgb_iso,
        "prob_en_crossfit_platt": oof_en_platt,
        "prob_en_crossfit_isotonic": oof_en_iso,
        # Nested Ensembles
        "prob_ens_simple": oof_ens_simple,
        "prob_ens_weighted": oof_ens_weighted,
        "prob_ens_stacking": oof_ens_stacking,
    })

    oof_dict = {
        "LR": oof_lr,
        "RF": oof_rf,
        "XGB": oof_xgb,
        "EN": oof_en,
        "LR_platt": oof_lr_platt,
        "RF_platt": oof_rf_platt,
        "XGB_platt": oof_xgb_platt,
        "EN_platt": oof_en_platt,
        "LR_iso": oof_lr_iso,
        "RF_iso": oof_rf_iso,
        "XGB_iso": oof_xgb_iso,
        "EN_iso": oof_en_iso,
        "ens_simple": oof_ens_simple,
        "ens_weighted": oof_ens_weighted,
        "ens_stacking": oof_ens_stacking,
    }

    return oof_df, oof_dict


# ---------------------------------------------------------------------------
# Visualization Routines
# ---------------------------------------------------------------------------

def plot_calibration_comparison(
    y_test: np.ndarray,
    probs_raw: Dict[str, np.ndarray],
    probs_platt: Dict[str, np.ndarray],
    save_path: str,
) -> None:
    """Plots side-by-side reliability diagrams comparing raw vs. Platt-calibrated models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    colors = {
        "Logistic Regression": "#2b5c8f",
        "Random Forest": "#27ae60",
        "XGBoost": "#e67e22",
        "Elastic Net": "#8e44ad",
    }

    # Left: Raw Probabilities
    ax1 = axes[0]
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal Calibration")
    for name, p in probs_raw.items():
        pt, pp = calibration_curve(y_test, p, n_bins=10, strategy="uniform")
        ax1.plot(pp, pt, marker="o", lw=2, color=colors[name], label=name)
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])
    ax1.set_xlabel("Mean Predicted Probability", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Observed Event Proportion", fontsize=11, fontweight="bold")
    ax1.set_title("A: Uncalibrated Raw Model Probabilities\n(Note: LR & RF shifted by class weighting)", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=9, frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Right: Platt Calibrated
    ax2 = axes[1]
    ax2.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal Calibration")
    for name, p in probs_platt.items():
        pt, pp = calibration_curve(y_test, p, n_bins=10, strategy="uniform")
        ax2.plot(pp, pt, marker="s", lw=2, color=colors[name], label=f"{name} (Platt)")
    ax2.set_xlim([-0.02, 0.45])
    ax2.set_ylim([-0.02, 0.45])
    ax2.set_xlabel("Mean Predicted Probability", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Observed Event Proportion", fontsize=11, fontweight="bold")
    ax2.set_title("B: Platt-Calibrated Probabilities\n(Recalibrated on Training OOF)", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=9, frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_isotonic_vs_platt_comparison(
    y_test: np.ndarray,
    probs_platt: Dict[str, np.ndarray],
    probs_isotonic: Dict[str, np.ndarray],
    save_path: str,
) -> None:
    """Plots 2x2 grid comparing Platt Scaling vs Isotonic Regression for all 4 base models."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=300)
    models = ["Logistic Regression", "Random Forest", "XGBoost", "Elastic Net"]
    keys = ["LR", "RF", "XGB", "EN"]

    for ax, name, k in zip(axes.ravel(), models, keys):
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal Calibration")
        pt_platt, pp_platt = calibration_curve(y_test, probs_platt[k], n_bins=10, strategy="uniform")
        ax.plot(pp_platt, pt_platt, marker="o", lw=2, color="#2b5c8f", label="Platt Scaling (Sigmoid)")
        pt_iso, pp_iso = calibration_curve(y_test, probs_isotonic[k], n_bins=10, strategy="uniform")
        ax.plot(pp_iso, pt_iso, marker="s", lw=2, linestyle="-.", color="#e74c3c", label="Isotonic Regression")

        ax.set_xlim([-0.02, 0.45])
        ax.set_ylim([-0.02, 0.45])
        ax.set_xlabel("Mean Predicted Probability", fontsize=10, fontweight="bold")
        ax.set_ylabel("Observed Event Proportion", fontsize=10, fontweight="bold")
        ax.set_title(f"{name}: Platt vs. Isotonic", fontsize=11, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.5, frameon=True)
        ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_dca_curves(
    y_test: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    save_path: str,
    thresholds: Optional[np.ndarray] = None,
) -> None:
    """Plots Decision Curve Analysis (Net Benefit vs. Threshold Probability)."""
    if thresholds is None:
        thresholds = np.unique(np.sort(np.concatenate([np.linspace(0.01, 0.35, 35), [0.075]])))

    fig, ax = plt.subplots(figsize=(9, 6.5), dpi=300)

    # Treat All and Treat None
    first_model = list(probs_dict.keys())[0]
    dca_ref = calculate_dca(y_test, probs_dict[first_model], thresholds)
    ax.plot(thresholds, dca_ref["net_benefit_none"], color="black", lw=1.5, linestyle=":", label="Treat None (Net Benefit = 0)")
    ax.plot(thresholds, dca_ref["net_benefit_all"], color="gray", lw=1.5, linestyle="--", label="Treat All")

    dca_colors = {
        "Logistic Regression (Platt)": "#2b5c8f",
        "Random Forest (Platt)": "#27ae60",
        "XGBoost (Platt)": "#e67e22",
        "Elastic Net (Platt)": "#8e44ad",
        "Ensemble Simple Avg": "#34495e",
        "Ensemble Weighted Avg": "#d35400",
        "Ensemble Stacking": "#c0392b",
    }

    for name, p in probs_dict.items():
        res = calculate_dca(y_test, p, thresholds)
        lw = 2.5 if "Ensemble" in name else 1.5
        ax.plot(thresholds, res["net_benefit_model"], label=name, color=dca_colors.get(name, None), lw=lw)

    ax.set_xlim([0.01, 0.35])
    ax.set_ylim([-0.05, 0.09])
    ax.set_xlabel("Threshold Probability ($p_t$)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Net Benefit", fontsize=11, fontweight="bold")
    ax.set_title(
        "Decision Curve Analysis (DCA): 10-Year CVD Risk Prediction\n"
        "Held-Out Test Cohort (N = 797: 74 Events, 723 Controls)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.axvspan(0.05, 0.20, alpha=0.10, color="green", label="Primary Exploratory Window (5% - 20%)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_interventions_avoided(
    y_test: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    save_path: str,
    thresholds: Optional[np.ndarray] = None,
) -> None:
    """Plots net reduction in interventions avoided per 100 participants across thresholds."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.25, 21)

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)

    dca_colors = {
        "Logistic Regression (Platt)": "#2b5c8f",
        "Random Forest (Platt)": "#27ae60",
        "XGBoost (Platt)": "#e67e22",
        "Elastic Net (Platt)": "#8e44ad",
        "Ensemble Simple Avg": "#34495e",
        "Ensemble Weighted Avg": "#d35400",
        "Ensemble Stacking": "#c0392b",
    }

    for name, p in probs_dict.items():
        res = calculate_dca(y_test, p, thresholds)
        lw = 2.5 if "Ensemble" in name else 1.5
        ax.plot(thresholds, res["interventions_avoided"], label=name, color=dca_colors.get(name, None), lw=lw)

    ax.set_xlim([0.05, 0.25])
    ax.set_ylim([-5, 65])
    ax.set_xlabel("Threshold Probability ($p_t$)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Decision-Analytic Interventions Avoided per 100 Patients", fontsize=11, fontweight="bold")
    ax.set_title(
        "Net Avoidable Interventions Relative to Treat-All Strategy\n"
        "Held-Out Test Cohort (N = 797)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_ensemble_roc_pr(
    y_test: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    save_path: str,
) -> None:
    """Plots ROC and PR curves for individual models vs ensembles."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    colors = {
        "Logistic Regression": "#2b5c8f",
        "Random Forest": "#27ae60",
        "XGBoost": "#e67e22",
        "Elastic Net": "#8e44ad",
        "Ensemble Simple Avg": "#34495e",
        "Ensemble Weighted Avg": "#d35400",
        "Ensemble Stacking": "#c0392b",
    }

    # Left: ROC Curves
    ax1 = axes[0]
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance (AUC = 0.5000)")
    for name, p in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        auc = roc_auc_score(y_test, p)
        lw = 2.5 if "Ensemble" in name else 1.5
        ax1.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", lw=lw, color=colors.get(name, None))
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])
    ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
    ax1.set_title("A: Receiver Operating Characteristic (ROC)", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Right: Precision-Recall Curves
    ax2 = axes[1]
    baseline_prev = np.mean(y_test)
    ax2.axhline(baseline_prev, linestyle="--", color="gray", label=f"Prevalence ({baseline_prev:.2%})")
    for name, p in probs_dict.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        ap = average_precision_score(y_test, p)
        lw = 2.5 if "Ensemble" in name else 1.5
        ax2.plot(rec, prec, label=f"{name} (AP = {ap:.4f})", lw=lw, color=colors.get(name, None))
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_ylim([-0.02, 0.60])
    ax2.set_xlabel("Recall (Sensitivity)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Precision (PPV)", fontsize=11, fontweight="bold")
    ax2.set_title("B: Precision-Recall Curve (Average Precision)", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Phase 5E Orchestration
# ---------------------------------------------------------------------------

def run_phase_5e_experiment(
    data_path: str = "data/FraminghamDataset.csv",
    output_dir: str = "reports",
    model_dir: str = "models",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes the comprehensive Phase 5E experiment pipeline.
    
    1. Loads Framingham primary-prevention cohort ($N = 3,983$).
    2. Replicates exact participant-level stratified split (train $N = 3,186$, test $N = 797$).
    3. Loads existing Phase 5A-5D benchmark models and extracts raw test predictions.
    4. Generates leakage-free 5-Fold Stratified CV out-of-fold predictions on training data.
    5. Implements 5-fold cross-fitting of calibrators on training OOF data, guaranteeing
       zero target leakage when training ensemble weights and the stacking meta-model.
    6. Fits Ensembles (Simple Average, Brier-Weighted Average, Stacking Meta-Model)
       strictly on cross-fitted training OOF predictions.
    7. Fits full calibrators on full training OOF to calibrate test set predictions.
    8. Evaluates calibration and discrimination on held-out test cohort ($N = 797$).
    9. Conducts Decision Curve Analysis (DCA), generating mathematically reconciled
       Net Benefit and avoidable interventions across thresholds.
    10. Performs paired bootstrap comparisons ($B = 1000$) with empirical two-sided p-values.
    11. Serializes all calibrators, models, predictions, figures, and CSV deliverables.
    """
    print("=" * 80)
    print("CARDIO-X: PHASE 5E EXPERIMENT PIPELINE (CORRECTED & RE-AUDITED)")
    print("Probability Calibration, Ensembling & Decision Curve Analysis")
    print("=" * 80)

    # 1. Load Data and Split
    df_raw = pd.read_csv(data_path)
    primary_df, audit = build_primary_prevention_cohort(df_raw, return_audit=True)
    feature_sets, y = extract_feature_sets(primary_df)
    X = feature_sets["standard_bp"]

    X_train, X_test, y_train, y_test = split_dataset(
        X, y, test_size=0.20, random_state=random_state
    )

    print(f"Evaluable Cohort: N = {len(primary_df)} participants.")
    print(f"Training Partition: N = {len(X_train)} (Positive: {int(y_train.sum())}, Prev: {y_train.mean():.2%})")
    print(f"Held-Out Test Partition: N = {len(X_test)} (Positive: {int(y_test.sum())}, Prev: {y_test.mean():.2%})")

    # 2. Load Existing Full Base Models and Generate Raw Test Predictions
    print("\n--- Loading Saved Phase 5A-5D Base Models ---")
    m_lr = joblib.load(os.path.join(model_dir, "logistic_regression_baseline.joblib"))
    m_rf = joblib.load(os.path.join(model_dir, "random_forest_standard_bp_baseline.joblib"))
    m_xgb = joblib.load(os.path.join(model_dir, "xgboost_baseline.joblib"))
    m_en = joblib.load(os.path.join(model_dir, "elastic_net_logistic_regression.joblib"))

    test_raw = {
        "LR": m_lr.predict_proba(X_test)[:, 1],
        "RF": m_rf.predict_proba(X_test)[:, 1],
        "XGB": m_xgb.predict_proba(X_test)[:, 1],
        "EN": m_en.predict_proba(X_test)[:, 1],
    }

    # 3. Generate Nested Leakage-Free Training Out-of-Fold Predictions
    print("\n--- Generating Nested 5x5 CV Out-of-Fold Predictions (Zero Direct/Indirect Leakage) ---")
    oof_df, oof_dict = generate_nested_outer_fold_predictions(
        X_train=X_train,
        y_train=y_train,
        n_splits_outer=5,
        n_splits_inner=5,
        random_state=random_state,
        n_jobs=-1,
    )

    # 4. Fit Final Full Calibrators on Full Training OOF Predictions
    print("\n--- Fitting Final Full Calibrators on Full Training OOF for Test Deployment ---")
    cal_platt_full: Dict[str, PlattCalibrator] = {}
    cal_isotonic_full: Dict[str, IsotonicCalibrator] = {}
    test_platt: Dict[str, np.ndarray] = {}
    test_isotonic: Dict[str, np.ndarray] = {}

    for name in ["LR", "RF", "XGB", "EN"]:
        cal_p = PlattCalibrator().fit(oof_dict[name], y_train.values)
        cal_platt_full[name] = cal_p
        test_platt[name] = cal_p.transform(test_raw[name])

        cal_iso = IsotonicCalibrator().fit(oof_dict[name], y_train.values)
        cal_isotonic_full[name] = cal_iso
        test_isotonic[name] = cal_iso.transform(test_raw[name])

        print(f"  {name:4s} Final Platt: Intercept = {cal_p.intercept_:+.4f}, Slope = {cal_p.coef_:+.4f}")

    # 5. Build and Fit Production Ensembles on Cross-Fitted Calibrated OOF Probabilities
    print("\n--- Fitting Production Ensemble Models on Cross-Fitted Calibrated OOF Probabilities ---")
    # P_oof_cal_crossfit_mat: strictly cross-fitted calibrated features across D_train.
    # For every participant i in outer validation fold V_k, their calibrated features were produced by
    # outer calibrators and base models fitted strictly on T_k = D_train \ V_k (zero direct or indirect leakage).
    P_oof_cal_crossfit_mat = np.column_stack([oof_dict[f"{m}_platt"] for m in ["LR", "RF", "XGB", "EN"]])
    P_test_cal_mat = np.column_stack([test_platt[m] for m in ["LR", "RF", "XGB", "EN"]])

    # Ensemble 1: Simple Average
    ens_simple = SimpleAverageEnsemble()
    test_ens_simple = ens_simple.transform(P_test_cal_mat)

    # Ensemble 2: Weighted Average (Brier-minimized on cross-fitted calibrated OOF)
    ens_weighted = WeightedAverageEnsemble().fit(P_oof_cal_crossfit_mat, y_train.values)
    test_ens_weighted = ens_weighted.transform(P_test_cal_mat)
    print("  Weighted Average Ensemble Weights (Learned on Cross-Fitted OOF):")
    for m, w in zip(["LR", "RF", "XGB", "EN"], ens_weighted.weights_):
        print(f"    {m:4s}: {w:.4f}")

    # Ensemble 3: Stacking Meta-Model (L2 Logistic Regression on cross-fitted calibrated OOF log-odds)
    ens_stack = StackingMetaModel(C=1.0).fit(P_oof_cal_crossfit_mat, y_train.values)
    test_ens_stack = ens_stack.transform(P_test_cal_mat)
    print(f"  Stacking Meta-Model (Learned on Cross-Fitted OOF): Intercept = {ens_stack.meta_clf_.intercept_[0]:+.4f}")
    for m, c in zip(["LR", "RF", "XGB", "EN"], ens_stack.meta_clf_.coef_[0]):
        print(f"    {m:4s} Meta-Coefficient: {c:+.4f}")

    # 6. Comprehensive Calibration Metrics Evaluation
    print("\n--- Evaluating Calibration Across Models & Methods on Held-Out Test Set ---")
    cal_records = []

    model_eval_dict = {
        # Raw
        ("Logistic Regression", "Raw"): test_raw["LR"],
        ("Random Forest", "Raw"): test_raw["RF"],
        ("XGBoost", "Raw"): test_raw["XGB"],
        ("Elastic Net", "Raw"): test_raw["EN"],
        # Platt
        ("Logistic Regression", "Platt"): test_platt["LR"],
        ("Random Forest", "Platt"): test_platt["RF"],
        ("XGBoost", "Platt"): test_platt["XGB"],
        ("Elastic Net", "Platt"): test_platt["EN"],
        # Isotonic
        ("Logistic Regression", "Isotonic"): test_isotonic["LR"],
        ("Random Forest", "Isotonic"): test_isotonic["RF"],
        ("XGBoost", "Isotonic"): test_isotonic["XGB"],
        ("Elastic Net", "Isotonic"): test_isotonic["EN"],
        # Ensembles
        ("Ensemble Simple Avg", "Platt-Base"): test_ens_simple,
        ("Ensemble Weighted Avg", "Platt-Base"): test_ens_weighted,
        ("Ensemble Stacking", "Platt-Base"): test_ens_stack,
    }

    for (m_name, method), probs in model_eval_dict.items():
        cm = compute_calibration_metrics(y_test.values, probs, reference_prev=y_train.mean())
        cal_records.append({
            "model_name": m_name,
            "calibration_method": method,
            "brier_score": cm["brier_score"],
            "brier_skill_score": cm["brier_skill_score"],
            "citl": cm["citl"],
            "citl_ci_lower": cm["citl_ci_lower"],
            "citl_ci_upper": cm["citl_ci_upper"],
            "calibration_slope": cm["calibration_slope"],
            "calibration_slope_ci_lower": cm["calibration_slope_ci_lower"],
            "calibration_slope_ci_upper": cm["calibration_slope_ci_upper"],
            "ece": cm["ece"],
            "mean_pred_prob": cm["mean_predicted_probability"],
            "observed_prevalence": cm["observed_prevalence"],
        })

    cal_df = pd.DataFrame(cal_records)
    print(cal_df[["model_name", "calibration_method", "brier_score", "brier_skill_score", "citl", "calibration_slope", "ece"]].to_string(index=False))

    # 7. Comprehensive Ensemble & Benchmark Discrimination Evaluation
    print("\n--- Evaluating Discrimination & Decision Metrics on Held-Out Test Set ---")
    all_models_for_comparison = {
        "Logistic Regression (Platt)": test_platt["LR"],
        "Random Forest (Platt)": test_platt["RF"],
        "XGBoost (Platt)": test_platt["XGB"],
        "Elastic Net (Platt)": test_platt["EN"],
        "Ensemble Simple Avg": test_ens_simple,
        "Ensemble Weighted Avg": test_ens_weighted,
        "Ensemble Stacking": test_ens_stack,
    }

    ens_records = []
    for name, probs in all_models_for_comparison.items():
        roc_auc = float(roc_auc_score(y_test.values, probs))
        pr_auc = float(average_precision_score(y_test.values, probs))
        brier = float(brier_score_loss(y_test.values, probs))
        cal_m = compute_calibration_metrics(y_test.values, probs, reference_prev=y_train.mean())

        # Decision metrics at screening threshold tau = 0.10
        tau_screen = 0.10
        pred_screen = (probs >= tau_screen).astype(int)
        cm_screen = confusion_matrix(y_test.values, pred_screen)
        tn, fp, fn, tp = cm_screen.ravel()

        ens_records.append({
            "model_name": name,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "brier_score": brier,
            "brier_skill_score": cal_m["brier_skill_score"],
            "citl": cal_m["citl"],
            "calibration_slope": cal_m["calibration_slope"],
            "ece": cal_m["ece"],
            "threshold_screen": tau_screen,
            "sensitivity_screen": float(tp / (tp + fn)),
            "specificity_screen": float(tn / (tn + fp)),
            "precision_screen": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
            "f1_screen": float(f1_score(y_test.values, pred_screen)),
            "f2_screen": float(fbeta_score(y_test.values, pred_screen, beta=2)),
            "tp_screen": int(tp),
            "fp_screen": int(fp),
            "tn_screen": int(tn),
            "fn_screen": int(fn),
        })

    ens_df = pd.DataFrame(ens_records)
    print(ens_df[["model_name", "roc_auc", "pr_auc", "brier_score", "sensitivity_screen", "specificity_screen", "precision_screen", "f2_screen"]].to_string(index=False))

    # 8. Decision Curve Analysis (DCA) - Standardized Threshold Grid (35 linspace points + 0.075 clinical threshold)
    print("\n--- Computing Decision Curve Analysis (DCA) Across Standard Threshold Grid (35 points + 0.075) ---")
    dca_thresholds = np.unique(np.sort(np.concatenate([np.linspace(0.01, 0.35, 35), [0.075]])))
    dca_rows = []

    for name, probs in all_models_for_comparison.items():
        res = calculate_dca(y_test.values, probs, dca_thresholds)
        for i, pt in enumerate(dca_thresholds):
            dca_rows.append({
                "model_name": name,
                "threshold": float(pt),
                "net_benefit_model": float(res["net_benefit_model"][i]),
                "net_benefit_all": float(res["net_benefit_all"][i]),
                "net_benefit_none": float(res["net_benefit_none"][i]),
                "interventions_avoided": float(res["interventions_avoided"][i]),
                "tp": int(res["tp"][i]),
                "fp": int(res["fp"][i]),
                "tn": int(res["tn"][i]),
                "fn": int(res["fn"][i]),
            })

    dca_df = pd.DataFrame(dca_rows)

    # 9. Paired Bootstrap Inference with Exact Empirical P-Values
    print("\n--- Running Paired Bootstrap Comparison (B = 1,000 resamples) ---")
    boot_df = compute_paired_bootstrap_comparisons(
        y_test=y_test.values,
        probs_dict=all_models_for_comparison,
        reference_model="Ensemble Stacking",
        n_bootstraps=1000,
        random_state=random_state,
    )
    print(boot_df[["model_name", "roc_auc_point", "roc_auc_ci_lower", "roc_auc_ci_upper", "delta_auc_vs_ref", "delta_auc_ci_lower", "delta_auc_ci_upper", "p_value_auc"]].to_string(index=False))

    # 10. Save Deliverables & Figures
    print("\n--- Saving Artifacts and Generating Figures ---")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Serialize Models & Calibrators
    for name in ["LR", "RF", "XGB", "EN"]:
        joblib.dump(cal_platt_full[name], os.path.join(model_dir, f"phase5e_calibrator_{name.lower()}_platt.joblib"))
        joblib.dump(cal_isotonic_full[name], os.path.join(model_dir, f"phase5e_calibrator_{name.lower()}_isotonic.joblib"))

    joblib.dump(ens_weighted, os.path.join(model_dir, "phase5e_ensemble_weighted_average.joblib"))
    joblib.dump(ens_stack, os.path.join(model_dir, "phase5e_ensemble_stacking_meta_model.joblib"))

    # Save OOF Predictions DataFrame (with sample_index, generated via nested CV)
    oof_export_df = oof_df.copy()
    oof_export_path = os.path.join(output_dir, "phase_5e_oof_predictions.csv")
    oof_export_df.to_csv(oof_export_path, index=False)
    print(f"Saved OOF predictions: {oof_export_path}")

    # Save Test Predictions DataFrame (with explicit sample_index)
    test_export_df = pd.DataFrame({
        "sample_index": X_test.index.values,
        "true_label": y_test.values,
        # Raw
        "prob_lr_raw": test_raw["LR"],
        "prob_rf_raw": test_raw["RF"],
        "prob_xgb_raw": test_raw["XGB"],
        "prob_en_raw": test_raw["EN"],
        # Platt
        "prob_lr_platt": test_platt["LR"],
        "prob_rf_platt": test_platt["RF"],
        "prob_xgb_platt": test_platt["XGB"],
        "prob_en_platt": test_platt["EN"],
        # Isotonic
        "prob_lr_isotonic": test_isotonic["LR"],
        "prob_rf_isotonic": test_isotonic["RF"],
        "prob_xgb_isotonic": test_isotonic["XGB"],
        "prob_en_isotonic": test_isotonic["EN"],
        # Ensembles
        "prob_ens_simple": test_ens_simple,
        "prob_ens_weighted": test_ens_weighted,
        "prob_ens_stacking": test_ens_stack,
        # Binary predictions at tau = 0.10
        "pred_screen_stacking": (test_ens_stack >= 0.10).astype(int),
        "pred_screen_simple": (test_ens_simple >= 0.10).astype(int),
    })
    test_export_path = os.path.join(output_dir, "phase_5e_test_predictions.csv")
    test_export_df.to_csv(test_export_path, index=False)
    print(f"Saved Test predictions: {test_export_path}")

    # Save Metrics CSVs
    cal_csv_path = os.path.join(output_dir, "phase_5e_calibration_metrics.csv")
    cal_df.to_csv(cal_csv_path, index=False)
    print(f"Saved Calibration metrics: {cal_csv_path}")

    ens_csv_path = os.path.join(output_dir, "phase_5e_ensemble_metrics.csv")
    ens_df.to_csv(ens_csv_path, index=False)
    print(f"Saved Ensemble metrics: {ens_csv_path}")

    dca_csv_path = os.path.join(output_dir, "phase_5e_dca_results.csv")
    dca_df.to_csv(dca_csv_path, index=False)
    print(f"Saved DCA numerical results: {dca_csv_path}")

    boot_csv_path = os.path.join(output_dir, "phase_5e_bootstrap_comparisons.csv")
    boot_df.to_csv(boot_csv_path, index=False)
    print(f"Saved Bootstrap comparisons: {boot_csv_path}")

    # Generate Figures
    fig27_path = os.path.join(figures_dir, "fig27_phase5e_calibration_curves_raw_vs_platt.png")
    plot_calibration_comparison(
        y_test=y_test.values,
        probs_raw={
            "Logistic Regression": test_raw["LR"],
            "Random Forest": test_raw["RF"],
            "XGBoost": test_raw["XGB"],
            "Elastic Net": test_raw["EN"],
        },
        probs_platt={
            "Logistic Regression": test_platt["LR"],
            "Random Forest": test_platt["RF"],
            "XGBoost": test_platt["XGB"],
            "Elastic Net": test_platt["EN"],
        },
        save_path=fig27_path,
    )
    print(f"Saved Figure 27: {fig27_path}")

    fig28_path = os.path.join(figures_dir, "fig28_phase5e_isotonic_vs_platt.png")
    plot_isotonic_vs_platt_comparison(
        y_test=y_test.values,
        probs_platt=test_platt,
        probs_isotonic=test_isotonic,
        save_path=fig28_path,
    )
    print(f"Saved Figure 28: {fig28_path}")

    fig29_path = os.path.join(figures_dir, "fig29_phase5e_ensemble_roc_pr_curves.png")
    plot_ensemble_roc_pr(
        y_test=y_test.values,
        probs_dict=all_models_for_comparison,
        save_path=fig29_path,
    )
    print(f"Saved Figure 29: {fig29_path}")

    fig30_path = os.path.join(figures_dir, "fig30_phase5e_decision_curves.png")
    plot_dca_curves(
        y_test=y_test.values,
        probs_dict=all_models_for_comparison,
        save_path=fig30_path,
        thresholds=dca_thresholds,
    )
    print(f"Saved Figure 30: {fig30_path}")

    fig31_path = os.path.join(figures_dir, "fig31_phase5e_interventions_avoided.png")
    plot_interventions_avoided(
        y_test=y_test.values,
        probs_dict=all_models_for_comparison,
        save_path=fig31_path,
        thresholds=np.linspace(0.05, 0.25, 21),
    )
    print(f"Saved Figure 31: {fig31_path}")

    print("\nPhase 5E pipeline execution successfully completed.")
    return {
        "calibration_df": cal_df,
        "ensemble_df": ens_df,
        "dca_df": dca_df,
        "bootstrap_df": boot_df,
    }


if __name__ == "__main__":
    run_phase_5e_experiment()
