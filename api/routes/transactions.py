"""GET /transactions and GET /transactions/{transaction_id} - read-only history."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query

from api.dependencies import get_repository
from api.errors import QueryValidationError
from api.schemas import ErrorOut, TransactionDetail, TransactionListOut
from database.mongo import TransactionRepository
from database.queries import DEFAULT_LIMIT, MAX_LIMIT, TransactionQuery, ensure_utc

router = APIRouter(tags=["transactions"])

SortOption = Literal[
    "created_at_desc",
    "created_at_asc",
    "risk_score_desc",
    "risk_score_asc",
    "amount_desc",
    "amount_asc",
]


@router.get(
    "/transactions",
    response_model=TransactionListOut,
    summary="List scored transactions (paginated, filtered)",
    responses={
        422: {"model": ErrorOut, "description": "Invalid query parameters."},
        503: {"model": ErrorOut, "description": "MongoDB unavailable."},
    },
)
def list_transactions(
    repository: Annotated[TransactionRepository, Depends(get_repository)],
    prediction: Literal["NORMAL", "SUSPICIOUS"] | None = None,
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] | None = None,
    min_risk_score: Annotated[float | None, Query(ge=0, le=100)] = None,
    max_risk_score: Annotated[float | None, Query(ge=0, le=100)] = None,
    min_amount: Annotated[float | None, Query(ge=0)] = None,
    max_amount: Annotated[float | None, Query(ge=0)] = None,
    from_utc: Annotated[datetime | None, Query(alias="from", description="UTC lower bound on created_at (inclusive).")] = None,
    to_utc: Annotated[datetime | None, Query(alias="to", description="UTC upper bound on created_at (inclusive).")] = None,
    q: Annotated[str | None, Query(min_length=1, max_length=64, description="Substring match on transaction_id.")] = None,
    sort: SortOption = "created_at_desc",
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TransactionListOut:
    if min_risk_score is not None and max_risk_score is not None and min_risk_score > max_risk_score:
        raise QueryValidationError("min_risk_score must be <= max_risk_score", "min_risk_score")
    if min_amount is not None and max_amount is not None and min_amount > max_amount:
        raise QueryValidationError("min_amount must be <= max_amount", "min_amount")
    if from_utc is not None and to_utc is not None and ensure_utc(from_utc) > ensure_utc(to_utc):
        raise QueryValidationError("'from' must be <= 'to'", "from")

    query = TransactionQuery(
        prediction=prediction,
        risk_level=risk_level,
        min_risk_score=min_risk_score,
        max_risk_score=max_risk_score,
        min_amount=min_amount,
        max_amount=max_amount,
        from_utc=from_utc,
        to_utc=to_utc,
        q=q,
        sort=sort,
        limit=limit,
        offset=offset,
    )
    items, total = repository.list_transactions(query)
    return TransactionListOut(items=items, total=total, limit=limit, offset=offset)


@router.get(
    "/transactions/{transaction_id}",
    response_model=TransactionDetail,
    summary="Get one stored transaction by id",
    responses={
        404: {"model": ErrorOut, "description": "Unknown transaction_id."},
        503: {"model": ErrorOut, "description": "MongoDB unavailable."},
    },
)
def get_transaction(
    transaction_id: str,
    repository: Annotated[TransactionRepository, Depends(get_repository)],
) -> TransactionDetail:
    return TransactionDetail.model_validate(repository.get_by_id(transaction_id))
