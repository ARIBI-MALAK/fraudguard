"""Build estimators and apply class-imbalance strategies.

Class-imbalance handling (priority order requested for this project):

1. **Class weighting** - Random Forest ``class_weight="balanced_subsample"``; XGBoost
   ``scale_pos_weight = (n_negative / n_positive) ** spw_power`` computed from the
   TRAINING labels only.
2. **SMOTE** (complementary experiment) - applied ONLY to the training data by
   :func:`resample_training_data`. That function takes training arrays and nothing
   else, so validation/test data cannot be passed through it by accident.
3. **None** - baseline without any imbalance handling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from xgboost import XGBClassifier

from src.models.specs import (
    FAMILY_IF,
    FAMILY_RF,
    FAMILY_XGB,
    SMOTE_K_NEIGHBORS,
    SMOTE_SAMPLING_STRATEGY,
    STRATEGY_CLASS_WEIGHT,
    STRATEGY_SMOTE,
    ModelSpec,
)


def compute_scale_pos_weight(y_train: np.ndarray | pd.Series, power: float = 1.0) -> float:
    """``(n_negative / n_positive) ** power`` from TRAINING labels (power 1 = full balance)."""
    y = np.asarray(y_train).astype(int)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0:
        raise ValueError("Training labels contain no fraud cases; cannot compute scale_pos_weight.")
    return float((n_neg / n_pos) ** power)


def resample_training_data(
    X_train: pd.DataFrame, y_train: pd.Series, strategy: str, seed: int
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Apply SMOTE to TRAINING data when ``strategy == 'smote'``; otherwise return it unchanged.

    Returns ``(X, y, info)``. Only ever called with the training split.
    """
    info: dict[str, Any] = {
        "resampling": "none",
        "n_rows_before": int(len(X_train)),
        "n_fraud_before": int(np.asarray(y_train).sum()),
    }
    if strategy != STRATEGY_SMOTE:
        info.update(n_rows_after=info["n_rows_before"], n_fraud_after=info["n_fraud_before"])
        return X_train, y_train, info

    smote = SMOTE(
        sampling_strategy=SMOTE_SAMPLING_STRATEGY,
        k_neighbors=SMOTE_K_NEIGHBORS,
        random_state=seed,
    )
    X_res, y_res = smote.fit_resample(X_train, y_train)
    info.update(
        resampling="smote",
        smote_sampling_strategy=SMOTE_SAMPLING_STRATEGY,
        smote_k_neighbors=SMOTE_K_NEIGHBORS,
        n_rows_after=int(len(X_res)),
        n_fraud_after=int(np.asarray(y_res).sum()),
    )
    return X_res, y_res, info


def build_estimator(
    spec: ModelSpec, y_train: np.ndarray | pd.Series, seed: int, n_jobs: int = -1
) -> tuple[Any, dict[str, Any]]:
    """Create an UNFITTED estimator for ``spec`` plus a dict describing the imbalance settings.

    ``y_train`` is used only to compute ``scale_pos_weight`` (XGBoost, class-weight strategy).
    """
    p = dict(spec.params)
    weighting: dict[str, Any] = {}

    if spec.family == FAMILY_RF:
        class_weight = "balanced_subsample" if spec.strategy == STRATEGY_CLASS_WEIGHT else None
        weighting["class_weight"] = class_weight
        est = RandomForestClassifier(
            class_weight=class_weight, max_features="sqrt", n_jobs=n_jobs, random_state=seed, **p
        )
    elif spec.family == FAMILY_XGB:
        power = p.pop("spw_power", 1.0)
        spw = compute_scale_pos_weight(y_train, power) if spec.strategy == STRATEGY_CLASS_WEIGHT else 1.0
        weighting["scale_pos_weight"] = spw
        weighting["spw_power"] = power if spec.strategy == STRATEGY_CLASS_WEIGHT else None
        est = XGBClassifier(
            scale_pos_weight=spw,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method="hist",
            eval_metric="aucpr",
            n_jobs=n_jobs,
            random_state=seed,
            **p,
        )
    elif spec.family == FAMILY_IF:
        est = IsolationForest(contamination="auto", n_jobs=n_jobs, random_state=seed, **p)
    else:
        raise ValueError(f"Unknown model family '{spec.family}'")
    return est, weighting


def fit_estimator(
    spec: ModelSpec, estimator: Any, X_train: pd.DataFrame, y_train: pd.Series
) -> Any:
    """Fit on TRAINING data. Isolation Forest is unsupervised: labels are not passed to ``fit``."""
    if spec.family == FAMILY_IF:
        estimator.fit(X_train)
    else:
        estimator.fit(X_train, y_train)
    return estimator
