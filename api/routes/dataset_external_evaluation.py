"""Ground-truth evaluation of completed external batches (D5.7)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query
from fastapi.responses import Response

from api.schemas import (
    DatasetExternalEvaluationIn,
    DatasetExternalEvaluationOut,
    DatasetExternalLabelCandidatesOut,
    ErrorOut,
)
from src.config import get_settings
from src.external_fraud.evaluation import (
    detect_ground_truth_candidates,
    evaluation_export_bytes,
    read_external_evaluation,
    run_external_evaluation,
)

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.get(
    "/{dataset_id}/external-evaluation/labels",
    response_model=DatasetExternalLabelCandidatesOut,
    summary="Detect ground-truth candidate columns (not auto-trusted)",
    responses={404: {"model": ErrorOut}},
)
def read_evaluation_label_candidates(dataset_id: str) -> DatasetExternalLabelCandidatesOut:
    report = detect_ground_truth_candidates(dataset_id, get_settings())
    return DatasetExternalLabelCandidatesOut.model_validate(report)


@router.post(
    "/{dataset_id}/external-evaluation",
    response_model=DatasetExternalEvaluationOut,
    status_code=201,
    summary="Evaluate stored predictions against an explicit 0/1 ground-truth column",
    responses={404: {"model": ErrorOut}, 409: {"model": ErrorOut}, 422: {"model": ErrorOut}},
)
def create_external_evaluation(
    dataset_id: str,
    body: DatasetExternalEvaluationIn,
    force: Annotated[bool, Query(description="Archive previous evaluation and run again.")] = False,
) -> DatasetExternalEvaluationOut:
    report = run_external_evaluation(
        dataset_id,
        label_column=body.label_column,
        mapping=body.mapping,
        settings=get_settings(),
        force=force,
    )
    return DatasetExternalEvaluationOut.model_validate(report)


@router.get(
    "/{dataset_id}/external-evaluation",
    response_model=DatasetExternalEvaluationOut,
    summary="Read the last ground-truth evaluation report",
    responses={404: {"model": ErrorOut}},
)
def read_evaluation(dataset_id: str) -> DatasetExternalEvaluationOut:
    return DatasetExternalEvaluationOut.model_validate(
        read_external_evaluation(dataset_id, get_settings())
    )


@router.get(
    "/{dataset_id}/external-evaluation/export",
    summary="Download evaluation_report.json (no PII)",
    responses={404: {"model": ErrorOut}},
)
def export_evaluation(dataset_id: str) -> Response:
    payload = evaluation_export_bytes(dataset_id, get_settings())
    return Response(
        content=payload,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="{dataset_id}_external_evaluation.json"'
        },
    )
