"""External fraud dataset preparation — isolated from the ULB PCA pipeline.

This package reads ``data/raw/external/fraudTrain.csv`` and ``fraudTest.csv``,
derives leakage-safe business features, fits preprocessing on the temporal train
split only, and writes artefacts under ``data/processed/external_fraud/``.

Encoding (D5.1.1): one-hot for low-cardinality categoricals + frequency for
merchant/job — no artificial ordinal integer codes.

No ML training happens here. The ULB model, ``/predict``, MongoDB, Dashboard,
Review, Historique, and Dataset Analyzer are out of scope.
"""

from __future__ import annotations

from src.external_fraud.constants import (
    ALLOWED_FEATURE_COLUMNS,
    EXCLUDED_COLUMNS,
    FORBIDDEN_ORDINAL_CODE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    ONEHOT_CATEGORICAL_COLUMNS,
    PII_COLUMNS,
    TARGET_COLUMN,
    TARGET_LABEL_MAP,
)
from src.external_fraud.inference import ExternalFraudInferenceEngine, ExternalFraudPrediction
from src.external_fraud.prepare import run_external_preparation

__all__ = [
    "ExternalFraudInferenceEngine",
    "ExternalFraudPrediction",
    "ALLOWED_FEATURE_COLUMNS",
    "EXCLUDED_COLUMNS",
    "FORBIDDEN_ORDINAL_CODE_COLUMNS",
    "NUMERIC_FEATURE_COLUMNS",
    "ONEHOT_CATEGORICAL_COLUMNS",
    "PII_COLUMNS",
    "TARGET_COLUMN",
    "TARGET_LABEL_MAP",
    "run_external_preparation",
]
