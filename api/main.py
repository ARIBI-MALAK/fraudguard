"""FastAPI application.

Run (from the project root)::

    python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

The model is loaded ONCE at startup (``models/fraud_model.joblib``; nothing is retrained
or modified). MongoDB is contacted lazily: the API starts even if MongoDB is down, in which
case ``/health`` and ``/predict`` answer 503 until it is back.
"""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request

from api.errors import register_error_handlers
from api.routes import (
    dataset_external_evaluation,
    dataset_external_predictions,
    dataset_external_reviews,
    datasets,
    explain,
    external_fraud,
    guide,
    health,
    predict,
    reviews,
    scoring,
    stats,
    transactions,
)
from api.schemas import MODEL_FEATURES
from database.mongo import MongoTransactionRepository, TransactionRepository
from src.config import Settings, get_settings
from src.data.imports import DatasetStorageError, clean_imported_datasets
from src.external_fraud.inference import ExternalFraudInferenceEngine
from src.prediction.predictor import FraudPredictor

logger = logging.getLogger("fraud_api")
_EXTERNAL_ENGINE_UNSET = object()

DESCRIPTION = """
FraudGuard API: scores card transactions, stores them in MongoDB
(`fraud_detection_db.transactions`), exposes operational / historical statistics, and
supports human review of alerts.

* `risk_score` is a 0-100 triage score — **not a probability of fraud**.
* `SUSPICIOUS` means elevated risk estimated by the detection engine; it is not confirmed fraud.
* Public responses never expose detection-engine algorithm names, versions or MLflow ids.
"""


def _load_predictor(settings: Settings) -> FraudPredictor | None:
    try:
        predictor = FraudPredictor.load(settings.model_dir)
        if tuple(predictor.feature_names) != MODEL_FEATURES:
            raise ValueError("the model's features differ from the API schema (V1-V28, Amount)")
        logger.info("Model loaded: %s %s", predictor.model_name, predictor.model_version)
        return predictor
    except Exception:  # the API stays up so /health can report the problem
        logger.exception("The model could not be loaded")
        return None


def _load_external_engine() -> ExternalFraudInferenceEngine | None:
    try:
        engine = ExternalFraudInferenceEngine.load_default()
        logger.info(
            "External business fraud engine loaded (%s features)",
            len(engine.feature_columns),
        )
        return engine
    except Exception:
        logger.exception("External business fraud engine could not be loaded")
        return None


def _build_repository(settings: Settings) -> TransactionRepository | None:
    try:
        return MongoTransactionRepository(
            settings.mongodb_uri,
            settings.mongodb_db_name,
            settings.mongodb_collection,
            settings.mongodb_timeout_ms,
        )
    except Exception as exc:
        logger.error("MongoDB repository could not be configured: %s", type(exc).__name__)
        return None


def create_app(
    *,
    predictor: Any | None = None,
    repository: TransactionRepository | None = None,
    external_engine: Any | None | object = _EXTERNAL_ENGINE_UNSET,
    settings: Settings | None = None,
) -> FastAPI:
    """Build the app. ``predictor`` / ``repository`` can be injected (tests); otherwise they
    are created once at startup from the settings."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = settings or get_settings()
        # Once per API process start — never on module import and never per HTTP request.
        if cfg.dataset_imports_clean_on_startup:
            try:
                result = clean_imported_datasets(cfg)
                # Use uvicorn's logger so the message is visible in the process stdout.
                logging.getLogger("uvicorn.error").info(
                    "Dataset imports cleaned on startup (%s item(s) removed) under %s",
                    len(result.get("removed") or []),
                    result.get("imports_dir"),
                )
            except DatasetStorageError:
                logging.getLogger("uvicorn.error").exception(
                    "Dataset imports cleanup failed — refusing to start with an inconsistent imports tree"
                )
                raise
        app.state.predictor = predictor if predictor is not None else _load_predictor(cfg)
        if external_engine is _EXTERNAL_ENGINE_UNSET:
            app.state.external_engine = _load_external_engine()
        else:
            app.state.external_engine = external_engine
        owns_repository = repository is None
        app.state.repository = repository if repository is not None else _build_repository(cfg)
        try:
            yield
        finally:
            if owns_repository and app.state.repository is not None:
                app.state.repository.close()

    app = FastAPI(title="Financial Fraud Detection API", version="1.0.0", description=DESCRIPTION, lifespan=lifespan)

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(guide.router)
    app.include_router(predict.router)
    app.include_router(scoring.router)
    app.include_router(transactions.router)
    app.include_router(explain.router)
    app.include_router(reviews.router)
    app.include_router(stats.router)
    app.include_router(datasets.router)
    app.include_router(dataset_external_predictions.router)
    app.include_router(dataset_external_evaluation.router)
    app.include_router(dataset_external_reviews.router)
    app.include_router(external_fraud.router)
    return app


app = create_app()
