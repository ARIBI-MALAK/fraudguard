"""Build External Fraud estimators (XGBoost / Random Forest) — no ULB coupling."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.external_fraud.training_constants import RF_PARAMS, XGB_PARAMS


def build_xgboost(scale_pos_weight: float, seed: int | None = None) -> Any:
    from xgboost import XGBClassifier

    params = dict(XGB_PARAMS)
    if seed is not None:
        params["random_state"] = seed
    params["scale_pos_weight"] = float(scale_pos_weight)
    return XGBClassifier(**params)


def build_random_forest(seed: int | None = None) -> Any:
    from sklearn.ensemble import RandomForestClassifier

    params = dict(RF_PARAMS)
    if seed is not None:
        params["random_state"] = seed
    return RandomForestClassifier(**params)


def predict_scores(model: Any, X: np.ndarray) -> np.ndarray:
    """Fraud scores = P(class=1) from predict_proba — not claimed calibrated."""
    proba = model.predict_proba(X)
    return np.asarray(proba[:, 1], dtype=np.float64)


def experiment_spec(experiment_id: str) -> dict[str, Any]:
    """Parse experiment ID into model family + feature set."""
    if experiment_id.startswith("XGB_"):
        family = "xgboost"
        feature_set = experiment_id[len("XGB_") :]
    elif experiment_id.startswith("RF_"):
        family = "random_forest"
        feature_set = experiment_id[len("RF_") :]
    else:
        raise ValueError(f"Unknown experiment id: {experiment_id}")
    if feature_set not in ("FULL", "NO_AGE_GENDER"):
        raise ValueError(f"Unknown feature set in {experiment_id}: {feature_set}")
    return {"experiment_id": experiment_id, "family": family, "feature_set": feature_set}
