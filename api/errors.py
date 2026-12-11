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

from database.mongo import DuplicateTransactionError, RepositoryUnavailableError
from src.prediction.predictor import InvalidTransactionError

logger = logging.getLogger("fraud_api")


class ModelUnavailableError(Exception):
    """The model could not be loaded at startup."""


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

    @app.exception_handler(DuplicateTransactionError)
    async def _duplicate(request: Request, exc: DuplicateTransactionError) -> JSONResponse:
        return error_response(request, 409, "duplicate_transaction", f"transaction_id '{exc.transaction_id}' already exists. Nothing was stored.")

    @app.exception_handler(RepositoryUnavailableError)
    async def _db_down(request: Request, exc: RepositoryUnavailableError) -> JSONResponse:
        return error_response(request, 503, "database_unavailable", "The transaction could not be stored in MongoDB. No prediction was recorded; retry later.")

    @app.exception_handler(ModelUnavailableError)
    async def _model_down(request: Request, exc: ModelUnavailableError) -> JSONResponse:
        return error_response(request, 503, "model_unavailable", "The fraud model is not loaded.")

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        codes = {404: "not_found", 405: "method_not_allowed"}
        return error_response(request, exc.status_code, codes.get(exc.status_code, "http_error"), str(exc.detail))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return error_response(request, 500, "internal_error", "Internal server error.")
