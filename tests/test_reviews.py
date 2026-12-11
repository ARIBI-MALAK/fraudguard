"""Phase B: human review, operational stats, public API confidentiality."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor, payload
from tests.test_api_reads import _doc


FORBIDDEN_PUBLIC = (
    "XGBoost",
    "xgb",
    "model_name",
    "model_version",
    "mlflow",
    "MLflow",
    "booster",
    "scale_pos_weight",
    "v-test",  # stub version must not leak via health/predict public fields
)


@pytest.fixture
def repo() -> InMemoryTransactionRepository:
    return InMemoryTransactionRepository()


@pytest.fixture
def client(repo):
    with TestClient(create_app(predictor=make_predictor(), repository=repo)) as c:
        yield c


def _assert_no_engine_leak(payload) -> None:
    text = json.dumps(payload)
    for token in ("model_name", "model_version", "XGBoost", "mlflow", "MLflow", "score_type", "model_score"):
        assert token not in text


# --- review status on create -----------------------------------------------------------------


def test_predict_sets_not_required_for_normal_low(client, repo):
    body = client.post("/predict", json=payload(12.5, transaction_id="n1")).json()
    assert body["review_status"] == "NOT_REQUIRED"
    assert repo.documents[0]["review"]["status"] == "NOT_REQUIRED"
    _assert_no_engine_leak(body)


def test_predict_sets_pending_for_suspicious(client, repo):
    body = client.post("/predict", json=payload(90.0, transaction_id="s1")).json()
    assert body["review_status"] == "PENDING_REVIEW"
    assert repo.documents[0]["review"]["status"] == "PENDING_REVIEW"


# --- decisions --------------------------------------------------------------------------------


def test_confirm_fraud_requires_comment_and_appends_history(client):
    client.post("/predict", json=payload(90.0, transaction_id="s-confirm"))
    pending = client.get("/reviews/pending").json()
    assert pending["total"] == 1
    version = pending["items"][0]["review"]["version"]

    bad = client.post(
        "/transactions/s-confirm/review",
        json={"status": "CONFIRMED_FRAUD", "comment": "x", "expected_version": version},
    )
    assert bad.status_code == 422

    ok = client.post(
        "/transactions/s-confirm/review",
        json={
            "status": "CONFIRMED_FRAUD",
            "comment": "Fraude confirmée après examen manuel.",
            "reviewer_id": "analyst-42",
            "expected_version": version,
        },
    )
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert body["review"]["status"] == "CONFIRMED_FRAUD"
    assert body["review"]["reviewer_id"] == "analyst-42"
    assert body["review"]["version"] == version + 1
    assert body["result"]["prediction"] == "SUSPICIOUS"  # automatic result unchanged
    assert len(body["review_history"]) == 1
    assert body["review_history"][0]["from_status"] == "PENDING_REVIEW"
    assert body["review_history"][0]["to_status"] == "CONFIRMED_FRAUD"
    _assert_no_engine_leak(body)
    assert client.get("/reviews/pending").json()["total"] == 0


def test_false_positive_and_keep_pending(client):
    client.post("/predict", json=payload(90.0, transaction_id="s-fp"))
    v1 = client.get("/transactions/s-fp").json()["review"]["version"]
    keep = client.post(
        "/transactions/s-fp/review",
        json={"status": "PENDING_REVIEW", "comment": "Besoin d'un second avis.", "expected_version": v1},
    )
    assert keep.status_code == 200
    assert keep.json()["review"]["status"] == "PENDING_REVIEW"
    assert len(keep.json()["review_history"]) == 1
    v2 = keep.json()["review"]["version"]
    fp = client.post(
        "/transactions/s-fp/review",
        json={"status": "FALSE_POSITIVE", "comment": "Comportement client habituel.", "expected_version": v2},
    )
    assert fp.status_code == 200
    assert fp.json()["review"]["status"] == "FALSE_POSITIVE"
    assert len(fp.json()["review_history"]) == 2


def test_default_reviewer_is_demo_analyst(client):
    client.post("/predict", json=payload(90.0, transaction_id="s-demo"))
    v = client.get("/transactions/s-demo").json()["review"]["version"]
    r = client.post(
        "/transactions/s-demo/review",
        json={"status": "FALSE_POSITIVE", "comment": "Faux positif démonstration.", "expected_version": v},
    )
    assert r.json()["review"]["reviewer_id"] == "demo-analyst"


def test_version_conflict_returns_409(client):
    client.post("/predict", json=payload(90.0, transaction_id="s-race"))
    v = client.get("/transactions/s-race").json()["review"]["version"]
    first = client.post(
        "/transactions/s-race/review",
        json={"status": "CONFIRMED_FRAUD", "comment": "Première décision valide ici.", "expected_version": v},
    )
    assert first.status_code == 200
    second = client.post(
        "/transactions/s-race/review",
        json={"status": "FALSE_POSITIVE", "comment": "Seconde décision concurrente.", "expected_version": v},
    )
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "review_conflict"
    # History still has exactly one final decision
    assert len(client.get("/transactions/s-race").json()["review_history"]) == 1


def test_final_decision_cannot_be_overwritten(client):
    client.post("/predict", json=payload(90.0, transaction_id="s-final"))
    v = client.get("/transactions/s-final").json()["review"]["version"]
    client.post(
        "/transactions/s-final/review",
        json={"status": "CONFIRMED_FRAUD", "comment": "Décision finale enregistrée.", "expected_version": v},
    )
    v2 = client.get("/transactions/s-final").json()["review"]["version"]
    again = client.post(
        "/transactions/s-final/review",
        json={"status": "FALSE_POSITIVE", "comment": "Tentative d'écrasement.", "expected_version": v2},
    )
    assert again.status_code == 409


def test_not_required_cannot_be_reviewed(client):
    client.post("/predict", json=payload(12.5, transaction_id="n-review"))
    v = client.get("/transactions/n-review").json()["review"]["version"]
    r = client.post(
        "/transactions/n-review/review",
        json={"status": "CONFIRMED_FRAUD", "comment": "Ne devrait pas passer.", "expected_version": v},
    )
    assert r.status_code == 422


def test_review_unknown_transaction_404(client):
    r = client.post(
        "/transactions/missing/review",
        json={"status": "CONFIRMED_FRAUD", "comment": "Introuvable mais commentaire ok.", "expected_version": 1},
    )
    assert r.status_code == 404


def test_review_invalid_body_422(client):
    client.post("/predict", json=payload(90.0, transaction_id="s-bad"))
    assert client.post("/transactions/s-bad/review", json={"status": "CLOSED", "expected_version": 1}).status_code == 422
    assert client.post("/transactions/s-bad/review", json={"comment": "x", "expected_version": 1}).status_code == 422


def test_review_history_endpoint(client):
    client.post("/predict", json=payload(90.0, transaction_id="s-hist"))
    v = client.get("/transactions/s-hist").json()["review"]["version"]
    client.post(
        "/transactions/s-hist/review",
        json={"status": "FALSE_POSITIVE", "comment": "Historique global à vérifier.", "reviewer_id": "rev-9", "expected_version": v},
    )
    hist = client.get("/reviews/history", params={"reviewer_id": "rev-9"}).json()
    assert hist["total"] == 1
    assert hist["items"][0]["transaction_id"] == "s-hist"
    assert hist["items"][0]["to_status"] == "FALSE_POSITIVE"
    _assert_no_engine_leak(hist)


# --- stats ------------------------------------------------------------------------------------


def test_operational_stats_separate_from_historical(client):
    client.post("/predict", json=payload(12.5, transaction_id="op-n"))
    client.post("/predict", json=payload(90.0, transaction_id="op-s"))
    v = client.get("/transactions/op-s").json()["review"]["version"]
    client.post(
        "/transactions/op-s/review",
        json={"status": "CONFIRMED_FRAUD", "comment": "Fraude confirmée pour stats.", "expected_version": v},
    )
    op = client.get("/stats/operational").json()
    assert op["total_received"] == 2
    assert op["pending_review"] == 0
    assert op["confirmed_fraud"] == 1
    assert op["not_required"] == 1
    assert op["source"] == "api_transactions"
    assert op["total_received"] != 284807
    _assert_no_engine_leak(op)

    hist = client.get("/stats/historical")
    if hist.status_code == 404:
        pytest.skip("historical aggregates not built (run scripts/build_historical_aggregates.py)")
    assert hist.status_code == 200, hist.text
    h = hist.json()
    assert h["totals"]["total_transactions"] == 284807
    assert h["totals"]["fraud_transactions"] == 492
    assert "ULB" in h["source"]["dataset"]
    assert h["totals"]["total_transactions"] != op["total_received"]
    _assert_no_engine_leak(h)


def test_historical_reads_cache_without_recompute(monkeypatch, client):
    import src.data.historical_aggregates as ha

    if not ha.aggregates_path().exists():
        pytest.skip("historical aggregates not built")
    calls = {"n": 0}
    original = ha.build_historical_aggregates

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(ha, "build_historical_aggregates", counted)
    assert client.get("/stats/historical").status_code == 200
    assert client.get("/stats/historical").status_code == 200
    assert calls["n"] == 0  # served from the cached JSON file


# --- confidentiality across public endpoints --------------------------------------------------


def test_public_endpoints_never_expose_engine_metadata(client):
    client.post("/predict", json=payload(90.0, transaction_id="leak-1"))
    endpoints = [
        client.get("/health"),
        client.get("/transactions"),
        client.get("/transactions/leak-1"),
        client.get("/stats/overview"),
        client.get("/stats/timeseries", params={"bucket": "hour"}),
        client.get("/stats/risk"),
        client.get("/stats/operational"),
        client.get("/reviews/pending"),
    ]
    for response in endpoints:
        assert response.status_code in {200, 503}
        text = response.text
        for token in ("XGBoost", "model_name", "model_version", "mlflow", "MLflow", "score_type"):
            assert token not in text
        assert "model_score" not in text or response.url.path.endswith("/stats/risk") is False
        # model_score must never appear in any public JSON
        assert "model_score" not in text


def test_list_filter_by_review_status(client):
    client.post("/predict", json=payload(12.5, transaction_id="f-n"))
    client.post("/predict", json=payload(90.0, transaction_id="f-s"))
    listed = client.get("/transactions", params={"review_status": "PENDING_REVIEW"}).json()
    assert listed["total"] == 1 and listed["items"][0]["transaction_id"] == "f-s"


def test_legacy_document_without_review_is_readable(client, repo):
    repo.insert(
        _doc(
            "legacy-1",
            amount=10.0,
            prediction="SUSPICIOUS",
            risk_level="HIGH",
            risk_score=70.0,
            created_at=datetime.now(timezone.utc),
        )
    )
    # Remove review if helper added none — _doc currently has no review key
    assert "review" not in repo.documents[0]
    detail = client.get("/transactions/legacy-1")
    assert detail.status_code == 200
    assert detail.json()["review"]["status"] == "PENDING_REVIEW"
    assert detail.json()["review"]["version"] == 1
