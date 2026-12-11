"""POST /predict - score one transaction and store it."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request

from api.dependencies import get_predictor, get_repository
from api.schemas import ErrorOut, PredictionOut, TransactionIn
from database.documents import build_prediction_document
from database.mongo import TransactionRepository
from database.review import initial_review_status
from src.prediction.predictor import FraudPredictor

router = APIRouter(tags=["prediction"])


@router.post(
    "/predict",
    response_model=PredictionOut,
    summary="Score one transaction and store it in MongoDB",
    responses={
        409: {"model": ErrorOut, "description": "transaction_id already stored (nothing was written)."},
        422: {"model": ErrorOut, "description": "Invalid body: missing/unknown/non-numeric field."},
        503: {"model": ErrorOut, "description": "Database unavailable (prediction NOT recorded) or detection engine not loaded."},
    },
)
def predict(
    transaction: TransactionIn,  # type: ignore[valid-type]
    request: Request,
    predictor: FraudPredictor = Depends(get_predictor),
    repository: TransactionRepository = Depends(get_repository),
) -> PredictionOut:
    """Returns the analysis result and the initial human-review status.

    The response is only sent after MongoDB acknowledged the write. ``risk_score`` is a
    triage score, not a probability of fraud. Engine algorithm / version are never returned.
    """
    transaction_id = transaction.transaction_id or uuid.uuid4().hex
    features = transaction.features()
    result = predictor.predict(features, transaction_ids=[transaction_id])[0]
    document = build_prediction_document(
        transaction_id=transaction_id,
        request_id=getattr(request.state, "request_id", None),
        transaction=features,
        result=result,
        created_at=datetime.now(timezone.utc),
    )
    repository.insert(document)
    review_status = initial_review_status(str(result["prediction"]), str(result["risk_level"]))
    return PredictionOut(
        transaction_id=transaction_id,
        prediction=result["prediction"],
        fraud_prediction=bool(result["fraud_prediction"]),
        risk_score=float(result["risk_score"]),
        risk_level=result["risk_level"],
        scored_at=result["scored_at"],
        review_status=review_status,
        stored=True,
        note=result.get("note")
        or "risk_score is a monotone rescaling of the detection score for triage; it is not the probability of fraud.",
    )
