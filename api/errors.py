"""Uniform JSON errors.

Every error has the same shape::

    {"error": {"code": "...", "message": "...", "details": [...]}, "request_id": "..."}

Details never echo the submitted values, and internal exception text / stack traces /
connection strings are never sent to the client (they go to the server log).
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from database.mongo import DuplicateTransactionError, RepositoryUnavailableError, TransactionNotFoundError
from database.review import InvalidReviewTransitionError, ReviewConflictError
from src.data.imports import (
    DatasetDuplicateError,
    DatasetImportError,
    DatasetImportNotFoundError,
    DatasetStorageError,
)
from src.data.profiling import DatasetProfileError, DatasetProfileNotFoundError
from src.data.validation import DatasetValidationError, DatasetValidationNotFoundError
from src.external_fraud.batch_inference import (
    ExternalBatchAlreadyCompletedError,
    ExternalBatchInProgressError,
    ExternalBatchNotFoundError,
    ExternalDatasetIncompatibleError,
)
from src.external_fraud.evaluation import (
    ExternalEvaluationError,
    ExternalEvaluationExistsError,
    ExternalEvaluationInProgressError,
    ExternalEvaluationNotFoundError,
)
from src.external_fraud.human_review import (
    ExternalHumanReviewConflictError,
    ExternalHumanReviewError,
    ExternalHumanReviewNotFoundError,
)
from src.external_fraud.exceptions import InvalidTransactionError as ExternalInvalidTransactionError
from src.prediction.predictor import InvalidTransactionError

logger = logging.getLogger("fraud_api")


class ModelUnavailableError(Exception):
    """The model could not be loaded at startup."""


class ExternalEngineUnavailableError(Exception):
    """The external business fraud engine is not loaded or incompatible."""


class QueryValidationError(Exception):
    """Invalid combination of query parameters (HTTP 422)."""

    def __init__(self, message: str, field: str = "query") -> None:
        super().__init__(message)
        self.message = message
        self.field = field


def error_response(request: Request, status: int, code: str, message: str, details: list[dict] | None = None) -> JSONResponse:
    body: dict = {"code": code, "message": message}
    if details:
        body["details"] = details
    payload = {"error": body, "request_id": getattr(request.state, "request_id", None)}
    return JSONResponse(status_code=status, content=payload)


def _validation_details(exc: RequestValidationError) -> list[dict]:
    details = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", ()) if part != "body"]
        details.append({"field": ".".join(loc) or "body", "message": str(err.get("msg", "")), "type": str(err.get("type", ""))})
    return details


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(request, 422, "validation_error", "The request body is invalid.", _validation_details(exc))

    @app.exception_handler(InvalidTransactionError)
    async def _invalid_transaction(request: Request, exc: InvalidTransactionError) -> JSONResponse:
        return error_response(request, 422, "validation_error", str(exc))

    @app.exception_handler(ExternalInvalidTransactionError)
    async def _external_invalid_transaction(
        request: Request, exc: ExternalInvalidTransactionError
    ) -> JSONResponse:
        field = getattr(exc, "field", None) or "transaction"
        return error_response(
            request,
            422,
            "validation_error",
            "Invalid transaction data.",
            [{"field": field, "message": "invalid_value", "type": "value_error"}],
        )

    @app.exception_handler(ExternalEngineUnavailableError)
    async def _external_engine_down(request: Request, exc: ExternalEngineUnavailableError) -> JSONResponse:
        _ = exc
        return error_response(
            request,
            503,
            "external_engine_unavailable",
            "The external business fraud engine is not available.",
        )

    @app.exception_handler(QueryValidationError)
    async def _query_validation(request: Request, exc: QueryValidationError) -> JSONResponse:
        return error_response(
            request,
            422,
            "validation_error",
            exc.message,
            [{"field": exc.field, "message": exc.message, "type": "value_error"}],
        )

    @app.exception_handler(DuplicateTransactionError)
    async def _duplicate(request: Request, exc: DuplicateTransactionError) -> JSONResponse:
        return error_response(request, 409, "duplicate_transaction", f"transaction_id '{exc.transaction_id}' already exists. Nothing was stored.")

    @app.exception_handler(TransactionNotFoundError)
    async def _not_found(request: Request, exc: TransactionNotFoundError) -> JSONResponse:
        return error_response(request, 404, "transaction_not_found", f"transaction_id '{exc.transaction_id}' was not found.")

    @app.exception_handler(ReviewConflictError)
    async def _review_conflict(request: Request, exc: ReviewConflictError) -> JSONResponse:
        return error_response(request, 409, "review_conflict", exc.message)

    @app.exception_handler(InvalidReviewTransitionError)
    async def _review_invalid(request: Request, exc: InvalidReviewTransitionError) -> JSONResponse:
        return error_response(
            request,
            422,
            "validation_error",
            exc.message,
            [{"field": "status", "message": exc.message, "type": "value_error"}],
        )

    @app.exception_handler(RepositoryUnavailableError)
    async def _db_down(request: Request, exc: RepositoryUnavailableError) -> JSONResponse:
        # Keep a single code for all MongoDB outages (write or read).
        message = str(exc) if str(exc) else "MongoDB is not reachable."
        if "stored" in message.lower() or "store" in message.lower():
            message = "The transaction could not be stored in MongoDB. No prediction was recorded; retry later."
        elif "not reachable" in message.lower() or message == "down":
            message = "MongoDB is not reachable. Retry later."
        return error_response(request, 503, "database_unavailable", message)

    @app.exception_handler(ModelUnavailableError)
    async def _model_down(request: Request, exc: ModelUnavailableError) -> JSONResponse:
        return error_response(request, 503, "detection_engine_unavailable", "The detection engine is not available.")

    @app.exception_handler(DatasetImportError)
    async def _dataset_import(request: Request, exc: DatasetImportError) -> JSONResponse:
        return error_response(
            request,
            422,
            "validation_error",
            exc.message,
            [{"field": exc.field, "message": exc.message, "type": "value_error"}],
        )

    @app.exception_handler(DatasetDuplicateError)
    async def _dataset_duplicate(request: Request, exc: DatasetDuplicateError) -> JSONResponse:
        return error_response(
            request,
            409,
            "duplicate_dataset",
            exc.message,
            [
                {
                    "field": "sha256",
                    "message": f"Existing dataset_id={exc.dataset_id}",
                    "type": "value_error",
                }
            ],
        )

    @app.exception_handler(DatasetImportNotFoundError)
    async def _dataset_not_found(request: Request, exc: DatasetImportNotFoundError) -> JSONResponse:
        return error_response(
            request,
            404,
            "dataset_not_found",
            f"dataset_id '{exc.dataset_id}' was not found.",
        )

    @app.exception_handler(DatasetStorageError)
    async def _dataset_storage(request: Request, exc: DatasetStorageError) -> JSONResponse:
        return error_response(request, 503, "dataset_storage_unavailable", str(exc) or "Dataset storage is unavailable.")

    @app.exception_handler(DatasetProfileError)
    async def _dataset_profile(request: Request, exc: DatasetProfileError) -> JSONResponse:
        return error_response(
            request,
            422,
            "validation_error",
            exc.message,
            [{"field": exc.field, "message": exc.message, "type": "value_error"}],
        )

    @app.exception_handler(DatasetProfileNotFoundError)
    async def _dataset_profile_not_found(request: Request, exc: DatasetProfileNotFoundError) -> JSONResponse:
        return error_response(
            request,
            404,
            "dataset_profile_not_found",
            f"No profile report found for dataset_id '{exc.dataset_id}'. Run POST /datasets/{{id}}/profile first.",
        )

    @app.exception_handler(DatasetValidationError)
    async def _dataset_validation(request: Request, exc: DatasetValidationError) -> JSONResponse:
        return error_response(
            request,
            422,
            "validation_error",
            exc.message,
            [{"field": exc.field, "message": exc.message, "type": "value_error"}],
        )

    @app.exception_handler(DatasetValidationNotFoundError)
    async def _dataset_validation_not_found(request: Request, exc: DatasetValidationNotFoundError) -> JSONResponse:
        return error_response(
            request,
            404,
            "dataset_validation_not_found",
            f"No validation report found for dataset_id '{exc.dataset_id}'. Run POST /datasets/{{id}}/validate first.",
        )

    @app.exception_handler(ExternalDatasetIncompatibleError)
    async def _external_dataset_incompatible(
        request: Request, exc: ExternalDatasetIncompatibleError
    ) -> JSONResponse:
        return error_response(
            request,
            422,
            "external_dataset_incompatible",
            exc.message,
            exc.details or None,
        )

    @app.exception_handler(ExternalBatchInProgressError)
    async def _external_batch_in_progress(request: Request, exc: ExternalBatchInProgressError) -> JSONResponse:
        return error_response(
            request,
            409,
            "external_batch_in_progress",
            f"A batch prediction is already running for dataset_id '{exc.dataset_id}'.",
        )

    @app.exception_handler(ExternalBatchAlreadyCompletedError)
    async def _external_batch_completed(request: Request, exc: ExternalBatchAlreadyCompletedError) -> JSONResponse:
        msg = (
            f"Batch prediction already completed for dataset_id '{exc.dataset_id}'. "
            "Use force=true to archive the prior run and score again."
        )
        if exc.completed_at:
            msg = f"{msg} (completed at {exc.completed_at})"
        return error_response(request, 409, "external_batch_already_completed", msg)

    @app.exception_handler(ExternalBatchNotFoundError)
    async def _external_batch_not_found(request: Request, exc: ExternalBatchNotFoundError) -> JSONResponse:
        return error_response(
            request,
            404,
            "external_batch_not_found",
            f"No completed external batch prediction found for dataset_id '{exc.dataset_id}'.",
        )

    @app.exception_handler(ExternalEvaluationError)
    async def _external_evaluation_invalid(request: Request, exc: ExternalEvaluationError) -> JSONResponse:
        return error_response(
            request,
            422,
            "external_evaluation_invalid",
            exc.message,
            exc.details or None,
        )

    @app.exception_handler(ExternalEvaluationExistsError)
    async def _external_evaluation_exists(request: Request, exc: ExternalEvaluationExistsError) -> JSONResponse:
        return error_response(
            request,
            409,
            "external_evaluation_exists",
            f"An evaluation already exists for dataset_id '{exc.dataset_id}'. Use force=true to archive it.",
        )

    @app.exception_handler(ExternalEvaluationInProgressError)
    async def _external_evaluation_in_progress(
        request: Request, exc: ExternalEvaluationInProgressError
    ) -> JSONResponse:
        return error_response(
            request,
            409,
            "external_evaluation_in_progress",
            f"An evaluation is already running for dataset_id '{exc.dataset_id}'.",
        )

    @app.exception_handler(ExternalEvaluationNotFoundError)
    async def _external_evaluation_not_found(request: Request, exc: ExternalEvaluationNotFoundError) -> JSONResponse:
        return error_response(
            request,
            404,
            "external_evaluation_not_found",
            f"No ground-truth evaluation found for dataset_id '{exc.dataset_id}'.",
        )

    @app.exception_handler(ExternalHumanReviewError)
    async def _external_human_review_invalid(request: Request, exc: ExternalHumanReviewError) -> JSONResponse:
        return error_response(
            request,
            422,
            "external_human_review_invalid",
            exc.message,
            exc.details or None,
        )

    @app.exception_handler(ExternalHumanReviewNotFoundError)
    async def _external_human_review_not_found(
        request: Request, exc: ExternalHumanReviewNotFoundError
    ) -> JSONResponse:
        detail = f"No External review target for dataset_id '{exc.dataset_id}'"
        if exc.row_index is not None:
            detail += f" row_index={exc.row_index}"
        return error_response(request, 404, "external_human_review_not_found", detail + ".")

    @app.exception_handler(ExternalHumanReviewConflictError)
    async def _external_human_review_conflict(
        request: Request, exc: ExternalHumanReviewConflictError
    ) -> JSONResponse:
        return error_response(
            request,
            409,
            "external_human_review_conflict",
            exc.message,
            [{"field": "expected_version", "message": "conflict", "row_index": exc.row_index}],
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        codes = {404: "not_found", 405: "method_not_allowed"}
        return error_response(request, exc.status_code, codes.get(exc.status_code, "http_error"), str(exc.detail))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return error_response(request, 500, "internal_error", "Internal server error.")
