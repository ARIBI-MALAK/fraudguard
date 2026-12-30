"""Routes demandées par l'énoncé (sujet 07).

* ``POST /transactions/score`` - score une transaction (même logique que ``POST /predict``)
* ``POST /transactions/batch`` - score plusieurs transactions en une seule requête
* ``GET /alerts``              - liste les transactions jugées suspectes par le modèle

Une alerte est une transaction ``SUSPICIOUS`` : un signal du modèle, pas une fraude confirmée.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from api.dependencies import get_predictor, get_repository
from api.routes.predict import predict
from api.schemas import (
    ErrorOut,
    PredictionLabel,
    PredictionOut,
    ReviewStatus,
    RiskLevel,
    TransactionIn,
    TransactionListOut,
)
from database.documents import build_prediction_document
from database.mongo import DuplicateTransactionError, RepositoryUnavailableError, TransactionRepository
from database.queries import DEFAULT_LIMIT, MAX_LIMIT, TransactionQuery
from database.review import initial_review_status
from src.prediction.predictor import FraudPredictor

#: Nombre maximal de transactions par requête batch.
MAX_BATCH_SIZE = 500

router = APIRouter()


class BatchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transactions: Annotated[list[TransactionIn], Field(min_length=1, max_length=MAX_BATCH_SIZE)]  # type: ignore[valid-type]


class BatchItemOut(BaseModel):
    index: int = Field(description="Position de la transaction dans la requête (commence à 0).")
    transaction_id: str
    status: Literal["stored", "duplicate", "not_stored"] = Field(
        description="stored = scorée et enregistrée ; duplicate = identifiant déjà utilisé ; "
        "not_stored = base de données devenue indisponible."
    )
    # Le résultat n'est renseigné que si la transaction est bien enregistrée (comme /predict).
    prediction: PredictionLabel | None = None
    risk_score: float | None = Field(default=None, ge=0, le=100)
    risk_level: RiskLevel | None = None
    review_status: ReviewStatus | None = None


class BatchOut(BaseModel):
    total: int
    stored: int
    duplicates: int
    not_stored: int
    suspicious: int
    normal: int
    items: list[BatchItemOut]
    note: str = "risk_score is a 0-100 triage score; it is not the probability of fraud."


# Même fonction que /predict : les deux routes donnent toujours le même résultat.
router.add_api_route(
    "/transactions/score",
    predict,
    methods=["POST"],
    response_model=PredictionOut,
    tags=["prediction"],
    name="score_transaction",
    summary="Score one transaction and store it (same behaviour as /predict)",
    responses={409: {"model": ErrorOut}, 422: {"model": ErrorOut}, 503: {"model": ErrorOut}},
)


@router.post(
    "/transactions/batch",
    response_model=BatchOut,
    tags=["prediction"],
    summary=f"Score and store up to {MAX_BATCH_SIZE} transactions",
    responses={
        422: {"model": ErrorOut, "description": "At least one invalid transaction: nothing is scored or stored."},
        503: {"model": ErrorOut, "description": "Database unavailable or detection engine not loaded."},
    },
)
def score_batch(
    body: BatchIn,
    request: Request,
    predictor: Annotated[FraudPredictor, Depends(get_predictor)],
    repository: Annotated[TransactionRepository, Depends(get_repository)],
) -> BatchOut:
    """A duplicate identifier does not block the other transactions: see ``status`` of each item."""
    repository.ping()  # base indisponible -> 503 avant tout calcul

    ids = [t.transaction_id or uuid.uuid4().hex for t in body.transactions]
    features = [t.features() for t in body.transactions]
    results = predictor.predict(features, transaction_ids=ids)
    request_id = getattr(request.state, "request_id", None)

    items: list[BatchItemOut] = []
    database_up = True
    for index, (transaction_id, values, result) in enumerate(zip(ids, features, results)):
        status: Literal["stored", "duplicate", "not_stored"] = "not_stored"
        if database_up:
            document = build_prediction_document(
                transaction_id=transaction_id,
                request_id=request_id,
                transaction=values,
                result=result,
                created_at=datetime.now(timezone.utc),
            )
            try:
                repository.insert(document)
                status = "stored"
            except DuplicateTransactionError:
                status = "duplicate"
            except RepositoryUnavailableError:
                database_up = False  # inutile d'attendre un délai pour chaque ligne restante
        if status == "stored":
            items.append(
                BatchItemOut(
                    index=index,
                    transaction_id=transaction_id,
                    status=status,
                    prediction=result["prediction"],
                    risk_score=float(result["risk_score"]),
                    risk_level=result["risk_level"],
                    review_status=initial_review_status(str(result["prediction"]), str(result["risk_level"])),
                )
            )
        else:
            items.append(BatchItemOut(index=index, transaction_id=transaction_id, status=status))

    return BatchOut(
        total=len(items),
        stored=sum(i.status == "stored" for i in items),
        duplicates=sum(i.status == "duplicate" for i in items),
        not_stored=sum(i.status == "not_stored" for i in items),
        suspicious=sum(i.prediction == "SUSPICIOUS" for i in items),
        normal=sum(i.prediction == "NORMAL" for i in items),
        items=items,
    )


@router.get(
    "/alerts",
    response_model=TransactionListOut,
    tags=["alerts"],
    summary="List suspicious transactions (alerts)",
    responses={422: {"model": ErrorOut}, 503: {"model": ErrorOut}},
)
def list_alerts(
    repository: Annotated[TransactionRepository, Depends(get_repository)],
    risk_level: RiskLevel | None = None,
    review_status: ReviewStatus | None = None,
    sort: Literal["created_at_desc", "created_at_asc", "risk_score_desc", "risk_score_asc"] = "created_at_desc",
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TransactionListOut:
    """All alerts, including those already reviewed; use ``review_status`` to keep only pending ones."""
    items, total = repository.list_transactions(
        TransactionQuery(
            prediction="SUSPICIOUS",
            risk_level=risk_level,
            review_status=review_status,
            sort=sort,
            limit=limit,
            offset=offset,
        )
    )
    slim = [{k: v for k, v in item.items() if k != "review_history"} for item in items]
    return TransactionListOut(items=slim, total=total, limit=limit, offset=offset)
