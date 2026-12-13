"""Validation-only fairness slices for External Fraud (demographic grouping).

Group labels are derived from the FULL feature matrix columns (``gender__*``, ``age``)
even when the scored model is ``NO_AGE_GENDER`` — those columns are never added back
into that model's training features.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics
from src.external_fraud.training_constants import (
    AGE_BINS,
    AGE_LABELS,
    MIN_GROUP_SIZE_FAIRNESS,
)


def _gender_from_onehot(X_full: pd.DataFrame) -> pd.Series:
    if "gender__F" in X_full.columns and "gender__M" in X_full.columns:
        gender = np.where(
            X_full["gender__F"].to_numpy() >= 0.5,
            "F",
            np.where(X_full["gender__M"].to_numpy() >= 0.5, "M", "UNKNOWN"),
        )
        return pd.Series(gender, index=X_full.index)
    return pd.Series(["UNKNOWN"] * len(X_full), index=X_full.index)


def _age_band(X_full: pd.DataFrame) -> pd.Series:
    if "age" not in X_full.columns:
        return pd.Series(["unknown"] * len(X_full), index=X_full.index)
    ages = pd.to_numeric(X_full["age"], errors="coerce")
    bands = pd.cut(ages, bins=list(AGE_BINS), labels=list(AGE_LABELS), right=False)
    return bands.astype("string").fillna("unknown")


def group_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    groups: pd.Series,
    *,
    min_group_size: int = MIN_GROUP_SIZE_FAIRNESS,
) -> dict[str, Any]:
    """Per-group metrics on validation; skip tiny groups with a note."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    out: dict[str, Any] = {"min_group_size": min_group_size, "groups": {}}
    for name, idx in groups.groupby(groups).groups.items():
        index = list(idx)
        n = len(index)
        entry: dict[str, Any] = {"n": n, "n_fraud": int(y_true[index].sum())}
        if n < min_group_size:
            entry["skipped"] = True
            entry["reason"] = f"n < {min_group_size}"
            out["groups"][str(name)] = entry
            continue
        m = compute_metrics(y_true[index], scores[index], threshold)
        entry.update(
            {
                "skipped": False,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "f2": m["f2"],
                "fpr": m["fpr"],
                "n_flagged": m["n_flagged"],
                "positive_rate": float(m["n_flagged"] / n) if n else 0.0,
                "tp": m["tp"],
                "fp": m["fp"],
                "tn": m["tn"],
                "fn": m["fn"],
            }
        )
        out["groups"][str(name)] = entry
    return out


def fairness_report_for_experiment(
    *,
    experiment_id: str,
    feature_set: str,
    X_val_full: pd.DataFrame,
    y_val: np.ndarray,
    scores_val: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    gender = _gender_from_onehot(X_val_full)
    age_band = _age_band(X_val_full)
    return {
        "experiment_id": experiment_id,
        "feature_set": feature_set,
        "note": (
            "Demographic group labels taken from FULL validation feature columns; "
            "NO_AGE_GENDER models are not trained on age/gender features."
        ),
        "by_gender": group_metrics(y_val, scores_val, threshold, gender),
        "by_age_band": group_metrics(y_val, scores_val, threshold, age_band),
        "limitations": [
            "Group PR-AUC not computed (small fraud counts per slice).",
            "Close global metrics do not prove absence of disparate impact.",
            f"Groups with n < {MIN_GROUP_SIZE_FAIRNESS} are reported but skipped for metrics.",
            "Synthetic/Kaggle-like data — fairness gaps may not transfer to production.",
        ],
    }
