"""External business fraud engine routes (D5.4) — no MongoDB, isolated from ULB ``/predict``."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request

from api.dependencies import get_external_engine
from api.errors import error_response
from api.schemas import ExternalFraudHealthOut, ExternalFraudPredictOut, ExternalFraudTransactionIn
from src.external_fraud.constants import ENGINE_BUSINESS_ID
from src.external_fraud.exceptions import (
    ExternalFraudInferenceError,
    FeatureContractError,
    InvalidTransactionError,
    MissingFieldError,
)
from src.external_fraud.inference import ExternalFraudInferenceEngine

logger = logging.getLogger("fraud_api")

router = APIRouter(prefix="/external-fraud", tags=["external-fraud"])


@router.get(
    "/health",
    response_model=ExternalFraudHealthOut,
    summary="External business fraud engine status (independent from GET /health)",
)
def external_health(request: Request) -> ExternalFraudHealthOut:
    engine = getattr(request.app.state, "external_engine", None)
    if engine is None:
        return ExternalFraudHealthOut(status="unavailable")
    try:
        if len(engine.feature_columns) <= 0:
            return ExternalFraudHealthOut(status="unavailable")
    except Exception:
        return ExternalFraudHealthOut(status="unavailable")
    return ExternalFraudHealthOut(status="healthy")


@router.post(
    "/predict",
    response_model=ExternalFraudPredictOut,
    summary="Score one raw external business transaction (not stored)",
    responses={
        422: {"description": "Invalid transaction body or business validation failure."},
        503: {"description": "External engine not loaded."},
        500: {"description": "Internal scoring error."},
    },
)
def external_predict(
    transaction: ExternalFraudTransactionIn,
    request: Request,
    engine: ExternalFraudInferenceEngine = Depends(get_external_engine),
) -> ExternalFraudPredictOut:
    """Runs D5.3 inference only — no persistence, no operational statistics."""
    try:
        result = engine.predict(transaction.model_dump())
    except (InvalidTransactionError, MissingFieldError) as exc:
        field = getattr(exc, "field", None) or "transaction"
        return error_response(  # type: ignore[return-value]
            request,
            422,
            "validation_error",
            "Invalid transaction data.",
            [{"field": field, "message": "invalid_value", "type": "value_error"}],
        )
    except ValueError as exc:
        msg = str(exc)
        if "datetime" in msg.lower() or "unrecognised" in msg.lower() or "date" in msg.lower():
            return error_response(  # type: ignore[return-value]
                request,
                422,
                "validation_error",
                "Invalid transaction timestamp or date field.",
                [{"field": "trans_date_trans_time", "message": "invalid_value", "type": "value_error"}],
            )
        logger.exception("External predict validation failure")
        return error_response(request, 422, "validation_error", "Invalid transaction data.")  # type: ignore[return-value]
    except FeatureContractError:
        logger.exception("External feature contract failure")
        return error_response(request, 500, "internal_error", "Internal server error.")  # type: ignore[return-value]
    except ExternalFraudInferenceError:
        logger.exception("External inference error")
        return error_response(request, 500, "internal_error", "Internal server error.")  # type: ignore[return-value]
    except Exception:
        logger.exception("External predict failed")
        return error_response(request, 500, "internal_error", "Internal server error.")  # type: ignore[return-value]

    return ExternalFraudPredictOut(
        prediction=result.prediction,  # type: ignore[arg-type]
        risk_score=result.risk_score,
        risk_level=result.risk_level,  # type: ignore[arg-type]
        engine=ENGINE_BUSINESS_ID,  # type: ignore[arg-type]
    )