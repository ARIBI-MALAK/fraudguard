"""Decision-threshold selection - on VALIDATION data only.

Every function here receives labels and scores explicitly; nothing in this module
can reach the test set. Callers must pass validation arrays (the training code
never even loads the test split during model selection).

A transaction is flagged when ``score >= threshold``. The chosen threshold is the
midpoint between the selected score and the next lower distinct score, so it flags
exactly the same validation rows but sits between two observed scores instead of
on one of them (slightly less tied to individual validation points).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.evaluation.metrics import compute_metrics, fbeta

#: Supported selection criteria.
CRITERIA = ("f1", "f2", "recall_at_precision")
DEFAULT_CRITERION = "f2"
DEFAULT_MIN_PRECISION = 0.90


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    criterion: str
    criterion_value: float
    precision: float
    recall: float
    f1: float
    f2: float
    n_flagged: int
    selected_on: str = "validation"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _curve(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and the thresholds they correspond to (ascending thresholds)."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    if y_true.sum() == 0:
        raise ValueError("Cannot select a threshold: no positive (fraud) examples in the validation labels.")
    if y_true.sum() == len(y_true):
        raise ValueError("Cannot select a threshold: no negative examples in the validation labels.")
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    return precision[:-1], recall[:-1], thresholds


def select_threshold(
    y_val: np.ndarray,
    scores_val: np.ndarray,
    criterion: str = DEFAULT_CRITERION,
    min_precision: float = DEFAULT_MIN_PRECISION,
) -> ThresholdResult:
    """Choose the decision threshold that is best on validation data.

    * ``"f1"``  maximise F1 (precision and recall weighted equally)
    * ``"f2"``  maximise F2 (recall counts 4x more than precision) - the default, because
      a missed fraud is usually costlier than an extra alert, while still penalising
      false positives
    * ``"recall_at_precision"``  highest recall among thresholds whose validation
      precision is at least ``min_precision``

    Ties are broken towards the higher threshold (fewer alerts).
    """
    if criterion not in CRITERIA:
        raise ValueError(f"Unknown criterion '{criterion}'. Choose from {CRITERIA}.")
    precision, recall, thresholds = _curve(y_val, scores_val)
    note = ""

    if criterion in ("f1", "f2"):
        beta = 1.0 if criterion == "f1" else 2.0
        value = np.array([fbeta(p, r, beta) for p, r in zip(precision, recall)])
    else:
        feasible = precision >= min_precision
        if feasible.any():
            value = np.where(feasible, recall, -1.0)
        else:  # nothing reaches the precision floor: fall back to F2 and say so
            note = f"no threshold reaches precision >= {min_precision}; fell back to F2"
            value = np.array([fbeta(p, r, 2.0) for p, r in zip(precision, recall)])

    best = int(np.flatnonzero(value == value.max())[-1])  # ties -> highest threshold
    selected_score = float(thresholds[best])
    threshold = (selected_score + float(thresholds[best - 1])) / 2.0 if best > 0 else selected_score

    p, r = float(precision[best]), float(recall[best])
    flagged = int((np.asarray(scores_val, dtype=float) >= threshold).sum())
    return ThresholdResult(
        threshold=float(threshold),
        criterion=criterion,
        criterion_value=float(value[best]),
        precision=p,
        recall=r,
        f1=fbeta(p, r, 1.0),
        f2=fbeta(p, r, 2.0),
        n_flagged=flagged,
        note=note,
    )


def threshold_study(y_val: np.ndarray, scores_val: np.ndarray, n_points: int = 40) -> pd.DataFrame:
    """Table of precision / recall / F1 / F2 / FPR at ~``n_points`` thresholds (validation)."""
    _, _, thresholds = _curve(y_val, scores_val)
    if len(thresholds) > n_points:
        idx = np.unique(np.linspace(0, len(thresholds) - 1, n_points).round().astype(int))
        thresholds = thresholds[idx]
    rows = []
    for t in thresholds:
        m = compute_metrics(y_val, scores_val, float(t))
        rows.append({"threshold": float(t), **{k: m[k] for k in ("precision", "recall", "f1", "f2", "fpr", "tp", "fp", "fn", "tn", "n_flagged")}})
    return pd.DataFrame(rows)


def operating_points(y_val: np.ndarray, scores_val: np.ndarray) -> dict[str, dict[str, Any]]:
    """Reference operating points on validation (for documenting the recall/precision trade-off)."""
    points: dict[str, dict[str, Any]] = {}
    for name, kwargs in (
        ("max_f1", {"criterion": "f1"}),
        ("max_f2", {"criterion": "f2"}),
        ("max_recall_at_precision_0.90", {"criterion": "recall_at_precision", "min_precision": 0.90}),
        ("max_recall_at_precision_0.50", {"criterion": "recall_at_precision", "min_precision": 0.50}),
    ):
        r = select_threshold(y_val, scores_val, **kwargs)
        m = compute_metrics(y_val, scores_val, r.threshold)
        points[name] = {
            "threshold": r.threshold,
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "f2": m["f2"],
            "fp": m["fp"],
            "fn": m["fn"],
            "tp": m["tp"],
            "note": r.note,
        }
    return points
