"""Human review of External batch predictions (D6) — file store, no MongoDB."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from api.schemas import (
    DatasetExternalHumanReviewIn,
    DatasetExternalHumanReviewSubmitOut,
    DatasetExternalHumanReviewsOut,
    ErrorOut,
)
from src.config import get_settings
from src.external_fraud.human_review import list_external_human_reviews, submit_external_human_review

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.get(
    "/{dataset_id}/external-human-reviews",
    response_model=DatasetExternalHumanReviewsOut,
    summary="List External human-review queue (file store, not MongoDB)",
    responses={404: {"model": ErrorOut}},
)
def read_external_human_reviews(
    dataset_id: str,
    status: Annotated[
        str,
        Query(description="PENDING_REVIEW | CONFIRMED_FRAUD | FALSE_POSITIVE | ALL"),
    ] = "ALL",
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> DatasetExternalHumanReviewsOut:
    report = list_external_human_reviews(
        dataset_id,
        get_settings(),
        status_filter=status,
        offset=offset,
        limit=limit,
    )
    return DatasetExternalHumanReviewsOut.model_validate(report)


@router.post(
    "/{dataset_id}/external-human-reviews",
    response_model=DatasetExternalHumanReviewSubmitOut,
    status_code=201,
    summary="Submit an External human review decision (dataset folder only)",
    responses={
        404: {"model": ErrorOut},
        409: {"model": ErrorOut},
        422: {"model": ErrorOut},
    },
)
def create_external_human_review(
    dataset_id: str,
    body: DatasetExternalHumanReviewIn,
) -> DatasetExternalHumanReviewSubmitOut:
    result = submit_external_human_review(
        dataset_id,
        row_index=body.row_index,
        status=body.status,
        comment=body.comment,
        reviewer_id=body.reviewer_id,
        expected_version=body.expected_version,
        settings=get_settings(),
    )
    return DatasetExternalHumanReviewSubmitOut.model_validate(result)
