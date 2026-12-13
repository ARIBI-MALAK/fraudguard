"""Constants for External Fraud model training (D5.2) — isolated from ULB."""

from __future__ import annotations

from typing import Any, Final

DEFAULT_PROCESSED_DIR: Final[str] = "data/processed/external_fraud"
DEFAULT_MODEL_DIR: Final[str] = "models/external_fraud"
DEFAULT_SEED: Final[int] = 42
EXPECTED_ENCODING_VERSION: Final[str] = "d5_1_1_onehot_freq"
EXPECTED_N_FEATURES_FULL: Final[int] = 79
EXPECTED_N_FEATURES_NO_AGE_GENDER: Final[int] = 75

EXPERIMENT_IDS: Final[tuple[str, ...]] = (
    "XGB_FULL",
    "XGB_NO_AGE_GENDER",
    "RF_FULL",
    "RF_NO_AGE_GENDER",
)

# Conservative defaults for a limited-resource Windows/dev machine.
XGB_PARAMS: Final[dict[str, Any]] = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "n_jobs": 2,
    "random_state": DEFAULT_SEED,
}

RF_PARAMS: Final[dict[str, Any]] = {
    "n_estimators": 100,
    "max_depth": 20,
    "min_samples_leaf": 10,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "n_jobs": 2,
    "random_state": DEFAULT_SEED,
}

THRESHOLD_CRITERION: Final[str] = "f2"
MIN_GROUP_SIZE_FAIRNESS: Final[int] = 500
AGE_BINS: Final[tuple[float, ...]] = (0, 25, 35, 50, 65, 120)
AGE_LABELS: Final[tuple[str, ...]] = ("<25", "25-34", "35-49", "50-64", "65+")

COMPARISON_FILE: Final[str] = "comparison_validation.json"
SELECTION_FILE: Final[str] = "selection.json"
FINAL_MODEL_FILE: Final[str] = "external_fraud_model.joblib"
FINAL_METADATA_FILE: Final[str] = "external_model_metadata.json"
FAIRNESS_FILE: Final[str] = "fairness_validation.json"
RESOURCE_FILE: Final[str] = "resource_usage.json"
TEST_METRICS_FILE: Final[str] = "test_metrics_final.json"
