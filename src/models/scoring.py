"""Unified "how suspicious is this row?" score for every model family.

Higher always means more suspicious.

* Supervised classifiers (Random Forest, XGBoost): ``predict_proba(X)[:, 1]`` - the
  model's class-1 output. With class weighting or resampling this is NOT a calibrated
  probability of fraud.
* Isolation Forest: ``-score_samples(X)`` - an anomaly score in (0, 1]. It is NOT a
  probability; it only ranks how easy a row was to isolate.

``estimator`` can be a bare model or a Pipeline whose last step is the model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SCORE_TYPE_PROBA = "classifier_output_uncalibrated"
SCORE_TYPE_ANOMALY = "anomaly_score"


def get_scores(estimator: Any, X: Any) -> np.ndarray:
    """Return a 1-D array of fraud scores (higher = more suspicious)."""
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        return np.asarray(proba)[:, 1].astype(float)
    if hasattr(estimator, "score_samples"):
        return -np.asarray(estimator.score_samples(X), dtype=float)
    raise TypeError(f"{type(estimator).__name__} supports neither predict_proba nor score_samples")


def score_type(estimator: Any) -> str:
    """Describe what the score means (never a calibrated probability)."""
    final = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    return SCORE_TYPE_PROBA if hasattr(final, "predict_proba") else SCORE_TYPE_ANOMALY
