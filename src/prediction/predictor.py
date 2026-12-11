"""Score transactions with the saved final model.

Output per transaction
    prediction          "SUSPICIOUS" or "NORMAL" (model decision: raw score >= decision threshold)
    fraud_prediction    same decision as a boolean
    risk_score          0-100 rescaling of the model score (NOT a probability of fraud)
    risk_level          LOW / MEDIUM / HIGH / CRITICAL
    model_name, model_version, decision_threshold
    model_score         the raw model score (classifier output or anomaly score)
    score_type          what the raw score is - never a calibrated probability
    top_features        (optional) features that moved this prediction most, if supported

"SUSPICIOUS" means *the model estimates elevated risk*; it is not confirmed fraud.
``Class`` is never an input: it is ignored if present.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.config import get_settings
from src.models.persistence import load_final_model
from src.models.scoring import get_scores, score_type
from src.prediction.risk import RiskConfig, display_risk_score, is_suspicious, risk_to_level, score_to_risk

PREDICTION_SUSPICIOUS = "SUSPICIOUS"
PREDICTION_NORMAL = "NORMAL"

RISK_SCORE_NOTE = (
    "risk_score is a monotone rescaling of the model score for triage; it is not the probability of fraud."
)


class InvalidTransactionError(ValueError):
    """The transaction does not match the model's expected input schema."""


class FraudPredictor:
    """Loads the final model once and scores transactions with it."""

    def __init__(self, pipeline: Any, metadata: Mapping[str, Any]) -> None:
        self.pipeline = pipeline
        self.metadata = dict(metadata)
        self.feature_names: list[str] = list(metadata["feature_names"])
        self.risk_config = RiskConfig.from_dict(metadata["risk_config"])
        self.threshold = float(metadata["decision_threshold"]["value"])
        self.model_name: str = metadata["model_name"]
        self.model_version: str = metadata["model_version"]
        self.score_type: str = metadata.get("score_type") or score_type(pipeline)
        self._explainer: Any = None

    @classmethod
    def load(cls, model_dir: str | os.PathLike[str] | None = None) -> "FraudPredictor":
        pipeline, metadata = load_final_model(model_dir or get_settings().model_dir)
        return cls(pipeline, metadata)

    # --- input handling ---------------------------------------------------------------

    def _to_frame(self, data: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
        if isinstance(data, pd.DataFrame):
            frame = data
        elif isinstance(data, Mapping):
            frame = pd.DataFrame([data])
        else:
            frame = pd.DataFrame(list(data))
        if frame.empty:
            raise InvalidTransactionError("No transactions to score.")
        missing = [c for c in self.feature_names if c not in frame.columns]
        if missing:
            raise InvalidTransactionError(f"Missing required fields: {missing}")
        X = frame[self.feature_names]  # selects by name; 'Class' or any extra column is ignored
        try:
            X = X.astype("float64")
        except (ValueError, TypeError) as exc:
            raise InvalidTransactionError(f"All model fields must be numeric: {exc}") from exc
        if not np.isfinite(X.to_numpy()).all():
            raise InvalidTransactionError("Fields must not contain NaN or infinite values.")
        return X.reset_index(drop=True)

    # --- scoring ----------------------------------------------------------------------

    def score(self, data: Any) -> np.ndarray:
        """Raw model scores (higher = more suspicious)."""
        return get_scores(self.pipeline, self._to_frame(data))

    def predict(
        self,
        data: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        transaction_ids: Iterable[str] | None = None,
        explain: bool = False,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Score one or more transactions. ``explain=True`` adds the top contributing features."""
        X = self._to_frame(data)
        scores = get_scores(self.pipeline, X)
        risk = score_to_risk(scores, self.risk_config)
        levels = risk_to_level(risk, self.risk_config)
        flagged = is_suspicious(scores, self.risk_config)
        ids = list(transaction_ids) if transaction_ids is not None else [None] * len(X)
        if len(ids) != len(X):
            raise InvalidTransactionError("transaction_ids must have one entry per transaction.")

        contributions = self._contributions(X, top_k) if explain else [None] * len(X)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        results = []
        for i in range(len(X)):
            record = {
                "transaction_id": ids[i],
                "prediction": PREDICTION_SUSPICIOUS if flagged[i] else PREDICTION_NORMAL,
                "fraud_prediction": bool(flagged[i]),
                "risk_score": display_risk_score(float(risk[i]), bool(flagged[i]), self.risk_config.level_bounds),
                "risk_level": str(levels[i]),
                "model_name": self.model_name,
                "model_version": self.model_version,
                "decision_threshold": self.threshold,
                "model_score": float(scores[i]),
                "score_type": self.score_type,
                "scored_at": now,
                "note": RISK_SCORE_NOTE,
            }
            if explain:
                record["top_features"] = contributions[i]
            results.append(record)
        return results

    def _contributions(self, X: pd.DataFrame, top_k: int) -> list[list[dict[str, Any]] | None]:
        """Top contributing features (SHAP, tree models only); ``None`` per row if unsupported."""
        try:
            if self._explainer is None:
                from src.explainability.shap_explain import TreeContributionExplainer

                self._explainer = TreeContributionExplainer(self.pipeline)
            return self._explainer.top_contributions(X, k=top_k)
        except TypeError:  # e.g. Isolation Forest: not supported
            return [None] * len(X)
