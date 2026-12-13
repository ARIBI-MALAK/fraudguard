"""FastAPI dependencies: the model and the repository live on ``app.state`` (set once at startup)."""

from __future__ import annotations

from fastapi import Request

from api.errors import ExternalEngineUnavailableError, ModelUnavailableError
from database.mongo import RepositoryUnavailableError, TransactionRepository
from src.external_fraud.inference import ExternalFraudInferenceEngine
from src.prediction.predictor import FraudPredictor


def get_predictor(request: Request) -> FraudPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise ModelUnavailableError()
    return predictor


def get_repository(request: Request) -> TransactionRepository:
    repository = getattr(request.app.state, "repository", None)
    if repository is None:
        raise RepositoryUnavailableError("MongoDB repository is not configured")
    return repository


def get_external_engine(request: Request) -> ExternalFraudInferenceEngine:
    engine = getattr(request.app.state, "external_engine", None)
    if engine is None:
        raise ExternalEngineUnavailableError()
    return engine