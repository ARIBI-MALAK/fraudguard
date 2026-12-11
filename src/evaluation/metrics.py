"""Classification metrics for highly imbalanced fraud detection.

Accuracy is deliberately NOT computed: with ~0.17% fraud, a model that never flags
anything is >99.8% accurate. The metrics here are the ones that matter:

* precision, recall, F1 (and F2, which weighs recall more) at a decision threshold
* PR-AUC (average precision) and ROC-AUC - threshold independent
* confusion counts TP / FP / TN / FN and the false positive rate

``scores`` are always "higher = more suspicious". They are class-1 probabilities for
supervised models and anomaly scores for Isolation Forest; they are not calibrated
probabilities of fraud.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

#: Metrics logged to MLflow for every evaluation (prefix + "_" + key).
METRIC_KEYS: tuple[str, ...] = (
    "precision", "recall", "f1", "f2", "pr_auc", "roc_auc", "fpr", "tp", "fp", "tn", "fn",
)


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """TP / FP / TN / FN for binary labels (1 = fraud)."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    return {
        "tp": int((y_true & y_pred).sum()),
        "fp": int((~y_true & y_pred).sum()),
        "tn": int((~y_true & ~y_pred).sum()),
        "fn": int((y_true & ~y_pred).sum()),
    }


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def fbeta(precision: float, recall: float, beta: float) -> float:
    """F-beta score; 0 when precision and recall are both 0."""
    b2 = beta * beta
    return _safe_div((1 + b2) * precision * recall, b2 * precision + recall)


def metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": fbeta(precision, recall, 1.0),
        "f2": fbeta(precision, recall, 2.0),
        "fpr": _safe_div(fp, fp + tn),
        **{k: int(v) for k, v in counts.items()},
    }


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    """All metrics for one evaluation: a row is flagged as fraud when ``score >= threshold``.

    PR-AUC and ROC-AUC do not depend on the threshold; they are NaN if ``y_true``
    contains only one class (they are undefined then).
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    if y_true.shape != scores.shape:
        raise ValueError(f"y_true and scores must have the same shape, got {y_true.shape} and {scores.shape}")
    if np.isnan(scores).any():
        raise ValueError("scores contain NaN")

    y_pred = scores >= threshold
    out: dict[str, Any] = metrics_from_counts(confusion_counts(y_true, y_pred))
    has_both = len(np.unique(y_true)) == 2
    out["pr_auc"] = float(average_precision_score(y_true, scores)) if has_both else float("nan")
    out["roc_auc"] = float(roc_auc_score(y_true, scores)) if has_both else float("nan")
    out["n"] = int(len(y_true))
    out["n_fraud"] = int(y_true.sum())
    out["n_flagged"] = int(y_pred.sum())
    out["threshold"] = float(threshold)
    return out


def metrics_to_log(metrics: dict[str, Any], prefix: str) -> dict[str, float]:
    """Select the MLflow-loggable metrics and prefix them (``train``, ``val``, ``test`` ...)."""
    return {f"{prefix}_{k}": float(metrics[k]) for k in METRIC_KEYS if k in metrics and not _is_nan(metrics[k])}


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and np.isnan(value)


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Percentile bootstrap CIs (resampling rows) for precision, recall, F1 and PR-AUC.

    With only ~70 fraud cases per evaluation set, point estimates are noisy; the CI
    shows how much. The threshold is held fixed (it was chosen on validation).
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples = {k: [] for k in ("precision", "recall", "f1", "pr_auc")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, sc = y_true[idx], scores[idx]
        if yt.sum() == 0:
            continue
        m = compute_metrics(yt, sc, threshold)
        for k in samples:
            samples[k].append(m[k])
    point = compute_metrics(y_true, scores, threshold)
    return {
        k: {
            "estimate": float(point[k]),
            "ci_low": float(np.percentile(v, 100 * alpha / 2)),
            "ci_high": float(np.percentile(v, 100 * (1 - alpha / 2))),
            "n_boot": len(v),
        }
        for k, v in samples.items()
    }
