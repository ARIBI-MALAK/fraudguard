"""Shape of the document stored for each scored transaction."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping

from database.review import build_initial_review

#: Fields kept in the internal Mongo ``result`` (technical fields stay in DB only).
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

#: Fields exposed in public API responses (no engine internals).
PUBLIC_RESULT_FIELDS = (
    "prediction",
    "fraud_prediction",
    "risk_score",
    "risk_level",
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
    """One document = inputs + analysis result + optional internal engine metadata + review.

    ``model`` is stored for technical traceability only and must never appear in public API
    responses. ``Class`` / ``Time`` are never stored.
    """
    prediction = str(result["prediction"])
    risk_level = str(result["risk_level"])
    return {
        "transaction_id": transaction_id,
        "request_id": request_id,
        "created_at": created_at,
        "source": "api",
        "transaction": dict(transaction),
        "result": {key: result[key] for key in RESULT_FIELDS},
        "model": {"name": result.get("model_name"), "version": result.get("model_version")},
        "review": build_initial_review(prediction, risk_level, now=created_at),
        "review_history": [],
    }
