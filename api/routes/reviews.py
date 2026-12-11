"""Human-review endpoints: pending queue, decision submission, global history."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from api.dependencies import get_repository
from api.errors import QueryValidationError
from api.schemas import ErrorOut, ReviewDecisionIn, ReviewHistoryOut, TransactionDetail, TransactionListOut
from database.mongo import TransactionRepository
from database.queries import DEFAULT_LIMIT, MAX_LIMIT, TransactionQuery, ensure_utc

router = APIRouter(tags=["reviews"])


@router.get(
    "/reviews/pending",
    response_model=TransactionListOut,
    summary="Transactions awaiting human review",
    responses={503: {"model": ErrorOut}},
)
def list_pending_reviews(
    repository: Annotated[TransactionRepository, Depends(get_repository)],
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TransactionListOut:
    items, total = repository.list_transactions(
        TransactionQuery(review_status="PENDING_REVIEW", sort="created_at_desc", limit=limit, offset=offset)
    )
    slim = [{k: v for k, v in item.items() if k != "review_history"} for item in items]
    return TransactionListOut(items=slim, total=total, limit=limit, offset=offset)


@router.post(
    "/transactions/{transaction_id}/review",
    response_model=TransactionDetail,
    summary="Submit a human review decision",
    responses={
        404: {"model": ErrorOut},
        409: {"model": ErrorOut, "description": "Version conflict or final decision already recorded."},
        422: {"model": ErrorOut},
        503: {"model": ErrorOut},
    },
)
def submit_review(
    transaction_id: str,
    body: ReviewDecisionIn,
    repository: Annotated[TransactionRepository, Depends(get_repository)],
) -> TransactionDetail:
    updated = repository.submit_review(
        transaction_id,
        status=body.status,
        comment=body.comment,
        reviewer_id=body.reviewer_id,
        expected_version=body.expected_version,
    )
    return TransactionDetail.model_validate(updated)


@router.get(
    "/reviews/history",
    response_model=ReviewHistoryOut,
    summary="Global human-decision history",
    responses={422: {"model": ErrorOut}, 503: {"model": ErrorOut}},
)
def review_history(
    repository: Annotated[TransactionRepository, Depends(get_repository)],
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
    reviewer_id: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    to_status: Annotated[str | None, Query()] = None,
    from_utc: Annotated[datetime | None, Query(alias="from")] = None,
    to_utc: Annotated[datetime | None, Query(alias="to")] = None,
) -> ReviewHistoryOut:
    if to_status is not None and to_status not in {"PENDING_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "NOT_REQUIRED"}:
        raise QueryValidationError("Invalid to_status", "to_status")
    if from_utc is not None and to_utc is not None and ensure_utc(from_utc) > ensure_utc(to_utc):
        raise QueryValidationError("'from' must be <= 'to'", "from")
    items, total = repository.list_review_history(
        limit=limit,
        offset=offset,
        reviewer_id=reviewer_id,
        to_status=to_status,
        from_utc=from_utc,
        to_utc=to_utc,
    )
    return ReviewHistoryOut(items=items, total=total, limit=limit, offset=offset)
