"""Risk score (0-100) and risk levels.

HOW THE SCORE IS COMPUTED
    The model produces a raw score in [0, 1] (the class-1 output of ``predict_proba`` for
    Random Forest / XGBoost - a score, not a verified probability - or an anomaly score for
    Isolation Forest). The risk score is a *monotone,
    piecewise-linear rescaling* of that raw score through five anchor points that are
    calibrated on VALIDATION data:

        raw score:   s_min    s_medium    threshold    s_critical    s_max
        risk score:    0         25           50            75         100

    * ``threshold``   the decision threshold selected on validation (see
                      ``src.evaluation.thresholds``). It always maps to risk 50, so
                      "risk >= 50" is exactly "the model flags this transaction".
    * ``s_medium``    the highest raw score at which validation recall is still at least
                      ``medium_recall_target`` (default 95%) - below the decision
                      threshold; falls back to the midpoint between ``s_min`` and
                      ``threshold`` if no such lower score exists.
    * ``s_critical``  the lowest raw score above the threshold at which validation
                      precision reaches ``critical_precision_target`` (default 95%);
                      falls back to the midpoint between ``threshold`` and ``s_max``.

RISK LEVELS (boundaries configurable via ``level_bounds``)
    LOW [0, 25) | MEDIUM [25, 50) | HIGH [50, 75) | CRITICAL [75, 100]
    A transaction is predicted SUSPICIOUS when its level is HIGH or CRITICAL.

IMPORTANT - RISK SCORE IS NOT A PROBABILITY
    A risk score of 80 does NOT mean "80% chance of fraud". It is a rank-preserving
    rescaling for triage. No probability calibration is verified for ANY model, whatever
    its weighting strategy (class weighting, SMOTE or none): no reliability curve and no
    isotonic / Platt fit validated on held-out data was produced, and anomaly scores are
    not probabilities at all. Do not interpret the number as a likelihood.

DISPLAYED VALUE
    ``display_risk_score`` rounds to 2 decimals but never lets rounding cross a level
    boundary: a transaction that is NOT flagged is shown as at most 49.99, a flagged one
    as at least 50.00, and a value below 25 / 75 is never shown as 25.00 / 75.00. The
    decision itself is unchanged: raw score >= threshold.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_curve

LEVELS: tuple[str, ...] = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
DEFAULT_LEVEL_BOUNDS: tuple[float, float, float] = (25.0, 50.0, 75.0)
_EPS = 1e-9


@dataclass(frozen=True)
class RiskConfig:
    """Calibrated anchors of the raw-score -> risk-score mapping."""

    score_min: float
    score_medium: float
    threshold: float
    score_critical: float
    score_max: float
    level_bounds: tuple[float, float, float] = DEFAULT_LEVEL_BOUNDS
    calibrated_on: str = "validation"
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        anchors = (self.score_min, self.score_medium, self.threshold, self.score_critical, self.score_max)
        if not all(a < b for a, b in zip(anchors, anchors[1:])):
            raise ValueError(f"Risk anchors must be strictly increasing, got {anchors}")
        lo, mid, hi = self.level_bounds
        if not (0 < lo < mid < hi < 100) or abs(mid - 50.0) > 1e-9:
            raise ValueError(
                f"level_bounds must satisfy 0 < low < 50 < high < 100 (50 = decision threshold), got {self.level_bounds}"
            )

    @property
    def anchors(self) -> tuple[float, float, float, float, float]:
        return (self.score_min, self.score_medium, self.threshold, self.score_critical, self.score_max)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["level_bounds"] = list(self.level_bounds)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RiskConfig":
        d = dict(d)
        d["level_bounds"] = tuple(d.get("level_bounds", DEFAULT_LEVEL_BOUNDS))
        return cls(**d)


def calibrate_risk_config(
    y_val: np.ndarray,
    scores_val: np.ndarray,
    threshold: float,
    score_min: float = 0.0,
    score_max: float = 1.0,
    medium_recall_target: float = 0.95,
    critical_precision_target: float = 0.95,
    level_bounds: tuple[float, float, float] = DEFAULT_LEVEL_BOUNDS,
) -> RiskConfig:
    """Calibrate the anchors from VALIDATION labels and scores (never from test data)."""
    y_val = np.asarray(y_val).astype(int)
    scores_val = np.asarray(scores_val, dtype=float)
    if not score_min < threshold < score_max:
        raise ValueError(f"threshold {threshold} must lie strictly between score_min {score_min} and score_max {score_max}")

    precision, recall, thresholds = precision_recall_curve(y_val, scores_val)
    precision, recall = precision[:-1], recall[:-1]

    # s_medium: highest score keeping validation recall >= target, if it lies below the threshold.
    keeps_recall = thresholds[recall >= medium_recall_target]
    s_medium = float(keeps_recall.max()) if keeps_recall.size else float("nan")
    medium_source = "validation recall target"
    if not (score_min < s_medium < threshold):
        s_medium = (score_min + threshold) / 2.0
        medium_source = "midpoint fallback"

    # s_critical: lowest score above the threshold with validation precision >= target.
    above = (thresholds > threshold) & (precision >= critical_precision_target)
    s_critical = float(thresholds[above].min()) if above.any() else float("nan")
    critical_source = "validation precision target"
    if not (threshold < s_critical < score_max):
        s_critical = (threshold + score_max) / 2.0
        critical_source = "midpoint fallback"

    return RiskConfig(
        score_min=float(score_min),
        score_medium=s_medium,
        threshold=float(threshold),
        score_critical=s_critical,
        score_max=float(score_max),
        level_bounds=tuple(level_bounds),
        parameters={
            "medium_recall_target": medium_recall_target,
            "critical_precision_target": critical_precision_target,
            "medium_anchor_source": medium_source,
            "critical_anchor_source": critical_source,
        },
    )


def score_to_risk(scores: np.ndarray | float, config: RiskConfig) -> np.ndarray:
    """Map raw model scores to risk scores in [0, 100] (monotone non-decreasing)."""
    s = np.clip(np.asarray(scores, dtype=float), config.score_min, config.score_max)
    return np.interp(s, config.anchors, (0.0, 25.0, 50.0, 75.0, 100.0))


def display_risk_score(
    risk: float, flagged: bool, level_bounds: tuple[float, float, float] = DEFAULT_LEVEL_BOUNDS
) -> float:
    """Risk score rounded to 2 decimals without crossing a level boundary.

    Plain rounding would show 50.0 for a score just below the decision threshold (for example
    49.996 -> 50.0) next to a NORMAL decision. Here a value below a boundary stays below it, and
    the decision boundary (``level_bounds[1]``, always 50) is tied to ``flagged``: not flagged ->
    at most 49.99, flagged -> at least 50.00. ``flagged`` comes from the unchanged rule
    ``raw score >= threshold``.
    """
    shown = round(float(risk), 2)
    for bound in level_bounds:
        if risk < bound <= shown:
            shown = round(bound - 0.01, 2)
    decision_bound = level_bounds[1]
    if flagged:
        return max(shown, decision_bound)
    return min(shown, round(decision_bound - 0.01, 2))


def risk_to_level(risk: np.ndarray | float, config: RiskConfig | None = None) -> np.ndarray:
    """LOW / MEDIUM / HIGH / CRITICAL for risk scores (boundaries from ``config.level_bounds``)."""
    bounds = config.level_bounds if config is not None else DEFAULT_LEVEL_BOUNDS
    idx = np.searchsorted(np.asarray(bounds), np.asarray(risk, dtype=float), side="right")
    return np.array(LEVELS, dtype=object)[idx]


def is_suspicious(scores: np.ndarray | float, config: RiskConfig) -> np.ndarray:
    """The model's fraud decision: raw score >= the validated decision threshold."""
    return np.asarray(scores, dtype=float) >= config.threshold
