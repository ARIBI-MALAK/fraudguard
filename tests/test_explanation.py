"""GET /transactions/{id}/explanation : pourquoi cette note ?"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.prediction.predictor import FraudPredictor
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import client, payload, pipeline, repo  # noqa: F401 (fixtures pytest)


def test_unknown_transaction_is_404(client):
    assert client.get("/transactions/absent/explanation").status_code == 404


@pytest.mark.real_model
@pytest.mark.skipif(not Path("models/fraud_model.joblib").is_file(), reason="modèle absent")
def test_real_model_explains_a_stored_transaction():
    store = InMemoryTransactionRepository()
    with TestClient(create_app(predictor=FraudPredictor.load(), repository=store)) as c:
        body = payload(99.99, transaction_id="a", V14=-7.3, V10=-6.1, V12=-6.3, V4=4.2)
        scored = c.post("/predict", json=body).json()
        r = c.get("/transactions/a/explanation", params={"limit": 3})
        assert r.status_code == 200
        out = r.json()
        assert out["supported"] is True and out["total_features"] == 29
        weights = [abs(f["contribution"]) for f in out["top_features"]]
        assert len(weights) == 3 and weights == sorted(weights, reverse=True)
        assert all((f["contribution"] > 0) == (f["direction"] == "increases_risk") for f in out["top_features"])
        # Lecture seule : la note enregistrée ne change pas.
        assert c.get("/transactions/a").json()["result"]["risk_score"] == scored["risk_score"]
        assert c.get("/transactions/a/explanation", params={"limit": 0}).status_code == 422
