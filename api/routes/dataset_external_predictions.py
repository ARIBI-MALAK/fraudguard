"""Batch external fraud predictions for imported datasets (D5.5)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from api.dependencies import get_external_engine
from api.schemas import (
    DatasetExternalAnalyticsOut,
    DatasetExternalAnalyticsResultsOut,
    DatasetExternalCompatibilityOut,
    DatasetExternalPredictionResultsOut,
    DatasetExternalPredictionStatusOut,
    ErrorOut,
)
from src.config import get_settings
from src.external_fraud.analytics import (
    AnalyticsFilters,
    analytics_report_json,
    compute_external_analytics,
    filtered_csv_bytes,
    list_analytics_rows,
)
from src.external_fraud.batch_inference import (
    ExternalBatchAlreadyCompletedError,
    ExternalBatchInProgressError,
    ExternalBatchNotFoundError,
    ExternalDatasetIncompatibleError,
    _predictions_path,
    batch_status_summary,
    get_or_assess_external_compatibility,
    list_prediction_rows,
    read_prediction_metadata,
    run_external_batch_prediction,
)
from src.external_fraud.inference import ExternalFraudInferenceEngine

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.get(
    "/{dataset_id}/external-compatibility",
    response_model=DatasetExternalCompatibilityOut,
    summary="Assess compatibility with the external business fraud engine",
    responses={
        404: {"model": ErrorOut},
        422: {"model": ErrorOut},
        503: {"model": ErrorOut},
    },
)
def read_external_compatibility(
    dataset_id: str,
    refresh: Annotated[
        bool,
        Query(description="When true, re-scan the CSV even if a saved report exists."),
    ] = False,
) -> DatasetExternalCompatibilityOut:
    report = get_or_assess_external_compatibility(dataset_id, get_settings(), refresh=refresh)
    return DatasetExternalCompatibilityOut.model_validate(report)


@router.get(
    "/{dataset_id}/external-predictions",
    response_model=DatasetExternalPredictionStatusOut,
    summary="External batch prediction status and statistics",
    responses={404: {"model": ErrorOut}, 503: {"model": ErrorOut}},
)
def read_external_predictions_status(dataset_id: str) -> DatasetExternalPredictionStatusOut:
    summary = batch_status_summary(dataset_id, get_settings())
    return DatasetExternalPredictionStatusOut.model_validate(summary)


@router.post(
    "/{dataset_id}/external-predictions",
    response_model=DatasetExternalPredictionStatusOut,
    status_code=201,
    summary="Run external batch fraud scoring on an imported compatible CSV",
    responses={
        404: {"model": ErrorOut},
        409: {"model": ErrorOut},
        422: {"model": ErrorOut},
        503: {"model": ErrorOut},
    },
)
def create_external_predictions(
    dataset_id: str,
    request: Request,
    engine: ExternalFraudInferenceEngine = Depends(get_external_engine),
    force: Annotated[
        bool,
        Query(
            description="When true, archive a completed run and score again. "
            "Never silently overwrites prior results."
        ),
    ] = False,
    chunk_size: Annotated[
        int,
        Query(ge=1, le=100_000, description="Rows processed per in-memory chunk."),
    ] = 2000,
) -> DatasetExternalPredictionStatusOut:
    _ = request
    run_external_batch_prediction(
        dataset_id,
        engine,
        get_settings(),
        chunk_size=chunk_size,
        force=force,
    )
    summary = batch_status_summary(dataset_id, get_settings())
    return DatasetExternalPredictionStatusOut.model_validate(summary)


@router.get(
    "/{dataset_id}/external-predictions/results",
    response_model=DatasetExternalPredictionResultsOut,
    summary="Paginated external prediction rows (no PII)",
    responses={404: {"model": ErrorOut}, 422: {"model": ErrorOut}},
)
def read_external_prediction_results(
    dataset_id: str,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> DatasetExternalPredictionResultsOut:
    page = list_prediction_rows(dataset_id, get_settings(), offset=offset, limit=limit)
    return DatasetExternalPredictionResultsOut.model_validate(page)


@router.get(
    "/{dataset_id}/external-predictions/export",
    summary="Download predictions CSV (row_index, prediction, risk_score, risk_level)",
    responses={404: {"model": ErrorOut}},
)
def export_external_predictions_csv(dataset_id: str) -> FileResponse:
    meta = read_prediction_metadata(dataset_id, get_settings())
    if meta.get("status") != "completed":
        raise ExternalBatchNotFoundError(dataset_id)
    path = _predictions_path(dataset_id, get_settings())
    if not path.is_file():
        raise ExternalBatchNotFoundError(dataset_id)
    return FileResponse(
        path,
        media_type="text/csv",
        filename=f"{dataset_id}_external_predictions.csv",
    )


def _analytics_filters(
    prediction: str | None,
    risk_level: str | None,
    category: str | None,
    merchant: str | None,
    amt_min: float | None,
    amt_max: float | None,
    score_min: int | None,
    score_max: int | None,
    merchant_min_volume: int,
) -> AnalyticsFilters:
    pred = prediction if prediction in {"FRAUD", "NON_FRAUD"} else None
    level = risk_level if risk_level in {"LOW", "MEDIUM", "HIGH", "CRITICAL"} else None
    return AnalyticsFilters(
        prediction=pred,
        risk_level=level,
        category=category or None,
        merchant=merchant or None,
        amt_min=amt_min,
        amt_max=amt_max,
        score_min=score_min,
        score_max=score_max,
        merchant_min_volume=merchant_min_volume,
    )


@router.get(
    "/{dataset_id}/external-predictions/analytics",
    response_model=DatasetExternalAnalyticsOut,
    summary="Aggregated analytics for a completed external batch (no re-scoring)",
    responses={404: {"model": ErrorOut}},
)
def read_external_prediction_analytics(
    dataset_id: str,
    prediction: Annotated[str | None, Query()] = None,
    risk_level: Annotated[str | None, Query()] = None,
    category: Annotated[str | None, Query()] = None,
    merchant: Annotated[str | None, Query()] = None,
    amt_min: Annotated[float | None, Query()] = None,
    amt_max: Annotated[float | None, Query()] = None,
    score_min: Annotated[int | None, Query(ge=0, le=100)] = None,
    score_max: Annotated[int | None, Query(ge=0, le=100)] = None,
    merchant_min_volume: Annotated[int, Query(ge=1, le=10_000)] = 3,
) -> DatasetExternalAnalyticsOut:
    report = compute_external_analytics(
        dataset_id,
        get_settings(),
        _analytics_filters(
            prediction,
            risk_level,
            category,
            merchant,
            amt_min,
            amt_max,
            score_min,
            score_max,
            merchant_min_volume,
        ),
    )
    return DatasetExternalAnalyticsOut.model_validate(report)


@router.get(
    "/{dataset_id}/external-predictions/analytics/rows",
    response_model=DatasetExternalAnalyticsResultsOut,
    summary="Paginated scored rows with safe context (category, merchant, amt)",
    responses={404: {"model": ErrorOut}},
)
def read_external_analytics_rows(
    dataset_id: str,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    prediction: Annotated[str | None, Query()] = None,
    risk_level: Annotated[str | None, Query()] = None,
    category: Annotated[str | None, Query()] = None,
    merchant: Annotated[str | None, Query()] = None,
    amt_min: Annotated[float | None, Query()] = None,
    amt_max: Annotated[float | None, Query()] = None,
    score_min: Annotated[int | None, Query(ge=0, le=100)] = None,
    score_max: Annotated[int | None, Query(ge=0, le=100)] = None,
) -> DatasetExternalAnalyticsResultsOut:
    page = list_analytics_rows(
        dataset_id,
        get_settings(),
        _analytics_filters(
            prediction, risk_level, category, merchant, amt_min, amt_max, score_min, score_max, 1
        ),
        offset=offset,
        limit=limit,
    )
    return DatasetExternalAnalyticsResultsOut.model_validate(page)


@router.get(
    "/{dataset_id}/external-predictions/analytics/export",
    summary="Download filtered scored rows (no PII)",
    responses={404: {"model": ErrorOut}},
)
def export_external_analytics_csv(
    dataset_id: str,
    prediction: Annotated[str | None, Query()] = None,
    risk_level: Annotated[str | None, Query()] = None,
    category: Annotated[str | None, Query()] = None,
    merchant: Annotated[str | None, Query()] = None,
    amt_min: Annotated[float | None, Query()] = None,
    amt_max: Annotated[float | None, Query()] = None,
    score_min: Annotated[int | None, Query(ge=0, le=100)] = None,
    score_max: Annotated[int | None, Query(ge=0, le=100)] = None,
) -> Response:
    payload, n = filtered_csv_bytes(
        dataset_id,
        get_settings(),
        _analytics_filters(
            prediction, risk_level, category, merchant, amt_min, amt_max, score_min, score_max, 1
        ),
    )
    headers = {
        "Content-Disposition": f'attachment; filename="{dataset_id}_external_analytics.csv"',
        "X-Export-Row-Count": str(n),
    }
    return Response(content=payload, media_type="text/csv", headers=headers)


@router.get(
    "/{dataset_id}/external-predictions/analytics/export-stats",
    summary="Download filtered aggregate statistics JSON (no PII)",
    responses={404: {"model": ErrorOut}},
)
def export_external_analytics_stats(
    dataset_id: str,
    prediction: Annotated[str | None, Query()] = None,
    risk_level: Annotated[str | None, Query()] = None,
    category: Annotated[str | None, Query()] = None,
    merchant: Annotated[str | None, Query()] = None,
    amt_min: Annotated[float | None, Query()] = None,
    amt_max: Annotated[float | None, Query()] = None,
    score_min: Annotated[int | None, Query(ge=0, le=100)] = None,
    score_max: Annotated[int | None, Query(ge=0, le=100)] = None,
    merchant_min_volume: Annotated[int, Query(ge=1, le=10_000)] = 3,
) -> JSONResponse:
    report = compute_external_analytics(
        dataset_id,
        get_settings(),
        _analytics_filters(
            prediction,
            risk_level,
            category,
            merchant,
            amt_min,
            amt_max,
            score_min,
            score_max,
            merchant_min_volume,
        ),
    )
    stats = {
        "dataset_id": dataset_id,
        "export_kind": "aggregate_statistics",
        "generated_at_utc": report["generated_at_utc"],
        "filters": report["filters"],
        "kpis": report["kpis"],
        "prediction_distribution": report["prediction_distribution"],
        "risk_level_distribution": report["risk_level_distribution"],
        "score_histogram": report["score_histogram"],
        "categories": report["categories"],
        "merchants": report["merchants"],
        "amounts": report["amounts"],
        "coverage": report["coverage"],
        "note": report["note"],
    }
    return JSONResponse(content=stats)


@router.get(
    "/{dataset_id}/external-predictions/analytics/export-report",
    summary="Download full analytical JSON report (no PII)",
    responses={404: {"model": ErrorOut}},
)
def export_external_analytics_report(
    dataset_id: str,
    prediction: Annotated[str | None, Query()] = None,
    risk_level: Annotated[str | None, Query()] = None,
    category: Annotated[str | None, Query()] = None,
    merchant: Annotated[str | None, Query()] = None,
    amt_min: Annotated[float | None, Query()] = None,
    amt_max: Annotated[float | None, Query()] = None,
    score_min: Annotated[int | None, Query(ge=0, le=100)] = None,
    score_max: Annotated[int | None, Query(ge=0, le=100)] = None,
    merchant_min_volume: Annotated[int, Query(ge=1, le=10_000)] = 3,
) -> JSONResponse:
    report = analytics_report_json(
        dataset_id,
        get_settings(),
        _analytics_filters(
            prediction,
            risk_level,
            category,
            merchant,
            amt_min,
            amt_max,
            score_min,
            score_max,
            merchant_min_volume,
        ),
    )
    return JSONResponse(content=report)