"""GET /transactions/{transaction_id}/explanation - pourquoi cette note ?

Donne les caractéristiques qui ont le plus pesé dans la note d'une transaction déjà
enregistrée (valeurs SHAP). Lecture seule : ni la note ni la transaction ne changent.

Une contribution décrit le comportement du modèle, pas la cause d'une fraude.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from api.dependencies import get_predictor, get_repository
from api.schemas import MODEL_FEATURES, ErrorOut
from database.mongo import TransactionRepository
from src.prediction.predictor import FraudPredictor

router = APIRouter(tags=["explanation"])


class FeatureWeight(BaseModel):
    feature: str
    value: float = Field(description="Valeur de la caractéristique pour cette transaction.")
    direction: Literal["increases_risk", "decreases_risk"]
    contribution: float = Field(description="Poids signé dans la décision du modèle (sans unité, pas un pourcentage).")


class ExplanationOut(BaseModel):
    transaction_id: str
    supported: bool = Field(description="False si le modèle chargé ne permet pas cette explication.")
    total_features: int
    top_features: list[FeatureWeight]
    note: str = "Contributions describe the model's behaviour; they are not the cause of a fraud."


@router.get(
    "/transactions/{transaction_id}/explanation",
    response_model=ExplanationOut,
    summary="Explain the score of one stored transaction",
    responses={404: {"model": ErrorOut}, 422: {"model": ErrorOut}, 503: {"model": ErrorOut}},
)
def explain_transaction(
    transaction_id: str,
    predictor: Annotated[FraudPredictor, Depends(get_predictor)],
    repository: Annotated[TransactionRepository, Depends(get_repository)],
    limit: Annotated[int, Query(ge=1, le=len(MODEL_FEATURES))] = 5,
) -> ExplanationOut:
    stored = repository.get_by_id(transaction_id)
    result = predictor.predict(stored["transaction"], transaction_ids=[transaction_id], explain=True, top_k=limit)[0]
    top = result.get("top_features")
    return ExplanationOut(
        transaction_id=transaction_id,
        supported=top is not None,
        total_features=len(MODEL_FEATURES),
        top_features=top or [],
    )
