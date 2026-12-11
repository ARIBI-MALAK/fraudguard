"""Shape of the document stored for each scored transaction."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping

#: Prediction fields copied into ``result`` (the predictor's other keys are not persisted).
RESULT_FIELDS = (
    "prediction",
    "fraud_prediction",
    "risk_score",
    "risk_level",
    "model_score",
    "score_type",
    "decision_threshold",
    "scored_at",
)


def build_prediction_document(
    *,
    transaction_id: str,
    request_id: str | None,
    transaction: Mapping[str, float],
    result: Mapping[str, Any],
    created_at: datetime,
) -> dict[str, Any]:
    """One document = the model inputs + the model output + which model produced it.

    ``transaction`` holds exactly the model's features (V1-V28, Amount). Fields the API
    ignores (``Time``) are not stored.
    """
    return {
        "transaction_id": transaction_id,
        "request_id": request_id,
        "created_at": created_at,
        "transaction": dict(transaction),
        "result": {key: result[key] for key in RESULT_FIELDS},
        "model": {"name": result["model_name"], "version": result["model_version"]},
    }
