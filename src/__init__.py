"""
Cardio-X: An Intelligent ML-Driven System for Cholesterol Risk Detection,
Prevention & Personalized Lifestyle Advisory.
"""

from src.logistic_regression import (
    build_logistic_regression_pipeline,
    evaluate_classification_model,
    run_phase_5a_experiment,
)
from src.random_forest import (
    build_random_forest_pipeline,
    evaluate_training_cv_thresholds,
    run_phase_5b_experiment,
    run_standard_bp_benchmark,
)
from src.xgboost_model import (
    build_xgboost_pipeline,
    run_phase_5c_experiment,
    train_and_evaluate_xgboost,
)
from src.elastic_net_model import (
    build_elastic_net_pipeline,
    run_phase_5d_experiment,
    train_and_evaluate_elastic_net,
)
from src.calibration_ensembling_dca import (
    PlattCalibrator,
    IsotonicCalibrator,
    SimpleAverageEnsemble,
    WeightedAverageEnsemble,
    StackingMetaModel,
    compute_calibration_metrics,
    calculate_dca,
    run_phase_5e_experiment,
)

__version__ = "0.1.0"
__all__ = [
    "build_logistic_regression_pipeline",
    "evaluate_classification_model",
    "run_phase_5a_experiment",
    "build_random_forest_pipeline",
    "evaluate_training_cv_thresholds",
    "run_phase_5b_experiment",
    "run_standard_bp_benchmark",
    "build_xgboost_pipeline",
    "run_phase_5c_experiment",
    "train_and_evaluate_xgboost",
    "build_elastic_net_pipeline",
    "run_phase_5d_experiment",
    "train_and_evaluate_elastic_net",
    "PlattCalibrator",
    "IsotonicCalibrator",
    "SimpleAverageEnsemble",
    "WeightedAverageEnsemble",
    "StackingMetaModel",
    "compute_calibration_metrics",
    "calculate_dca",
    "run_phase_5e_experiment",
]

