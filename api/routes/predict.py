"""POST /predict - score one transaction and store it."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request

from api.dependencies import get_predictor, get_repository
from api.schemas import ErrorOut, PredictionOut, TransactionIn
from database.documents import build_prediction_document
from database.mongo import TransactionRepository
from src.prediction.predictor import FraudPredictor

router = APIRouter(tags=["prediction"])


@router.post(
    "/predict",
    response_model=PredictionOut,
    summary="Score one transaction and store it in MongoDB",
    responses={
        409: {"model": ErrorOut, "description": "transaction_id already stored (nothing was written)."},
        422: {"model": ErrorOut, "description": "Invalid body: missing/unknown/non-numeric field."},
        503: {"model": ErrorOut, "description": "MongoDB unavailable (prediction NOT recorded) or model not loaded."},
    },
)
def predict(
    transaction: TransactionIn,  # type: ignore[valid-type]
    request: Request,
    predictor: FraudPredictor = Depends(get_predictor),
    repository: TransactionRepository = Depends(get_repository),
) -> PredictionOut:
    """Returns the decision, the 0-100 risk score and the risk level.

    The response is only sent after MongoDB acknowledged the write: a successful answer
    always means the transaction and its result are stored. ``risk_score`` is a rescaling
    of the model score for triage, not a probability of fraud.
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
    repository.insert(document)  # raises DuplicateTransactionError (409) / RepositoryUnavailableError (503)
    return PredictionOut(**{key: result[key] for key in PredictionOut.model_fields if key in result}, stored=True)
