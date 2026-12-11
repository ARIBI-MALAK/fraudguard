"""Unit tests for the Phase 6 read endpoints (in-memory repository only)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor, payload


def _doc(
    tid: str,
    *,
    amount: float = 10.0,
    prediction: str = "NORMAL",
    risk_level: str = "LOW",
    risk_score: float = 10.0,
    created_at: datetime | None = None,
) -> dict:
    now = created_at or datetime.now(timezone.utc)
    return {
        "transaction_id": tid,
        "request_id": "req-" + tid,
        "created_at": now,
        "transaction": {**{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": amount},
        "result": {
            "prediction": prediction,
            "fraud_prediction": prediction == "SUSPICIOUS",
            "risk_score": risk_score,
            "risk_level": risk_level,
            "model_score": risk_score / 100.0,
            "score_type": "classifier_output_uncalibrated",
            "decision_threshold": 0.285,
            "scored_at": now.isoformat(timespec="seconds"),
        },
        "model": {"name": "stub", "version": "v-test"},
    }


@pytest.fixture
def repo() -> InMemoryTransactionRepository:
    repo = InMemoryTransactionRepository()
    base = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    repo.insert(_doc("n1", amount=12.5, prediction="NORMAL", risk_level="LOW", risk_score=5.0, created_at=base))
    repo.insert(_doc("n2", amount=40.0, prediction="NORMAL", risk_level="MEDIUM", risk_score=30.0, created_at=base + timedelta(hours=1)))
    repo.insert(_doc("s1", amount=90.0, prediction="SUSPICIOUS", risk_level="HIGH", risk_score=70.0, created_at=base + timedelta(hours=2)))
    repo.insert(_doc("s2", amount=200.0, prediction="SUSPICIOUS", risk_level="CRITICAL", risk_score=95.0, created_at=base + timedelta(hours=3)))
    return repo


@pytest.fixture
def client(repo):
    with TestClient(create_app(predictor=make_predictor(), repository=repo)) as c:
        yield c


# --- list / detail --------------------------------------------------------------------


def test_list_returns_paginated_summaries_without_features(client):
    r = client.get("/transactions", params={"limit": 2, "offset": 0, "sort": "created_at_desc"})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 4 and body["limit"] == 2 and body["offset"] == 0
    assert len(body["items"]) == 2
    assert body["items"][0]["transaction_id"] == "s2"
    assert "transaction" not in body["items"][0]
    assert body["items"][0]["amount"] == 200.0
    assert body["items"][0]["result"]["risk_level"] == "CRITICAL"


def test_list_filters_and_sort(client):
    r = client.get("/transactions", params={"prediction": "SUSPICIOUS", "sort": "risk_score_asc"})
    assert [i["transaction_id"] for i in r.json()["items"]] == ["s1", "s2"]
    r = client.get("/transactions", params={"risk_level": "LOW"})
    assert r.json()["total"] == 1 and r.json()["items"][0]["transaction_id"] == "n1"
    r = client.get("/transactions", params={"min_risk_score": 50, "max_amount": 100})
    assert [i["transaction_id"] for i in r.json()["items"]] == ["s1"]
    r = client.get("/transactions", params={"q": "s"})
    assert r.json()["total"] == 2


def test_list_rejects_invalid_filters(client):
    assert client.get("/transactions", params={"limit": 0}).status_code == 422
    assert client.get("/transactions", params={"limit": 101}).status_code == 422
    assert client.get("/transactions", params={"offset": -1}).status_code == 422
    assert client.get("/transactions", params={"sort": "nope"}).status_code == 422
    assert client.get("/transactions", params={"prediction": "FRAUD"}).status_code == 422
    assert client.get("/transactions", params={"min_risk_score": 80, "max_risk_score": 10}).status_code == 422
    assert client.get("/transactions", params={"from": "2026-12-11T00:00:00Z", "to": "2026-12-01T00:00:00Z"}).status_code == 422


def test_get_transaction_detail_and_404(client):
    r = client.get("/transactions/s1")
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == "s1"
    assert set(body["transaction"]) >= {"V1", "V28", "Amount"}
    assert body["transaction"]["Amount"] == 90.0
    missing = client.get("/transactions/unknown")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "transaction_not_found"


def test_reads_return_503_when_mongodb_is_down(client, repo):
    repo.available = False
    assert client.get("/transactions").status_code == 503
    assert client.get("/transactions/n1").status_code == 503
    assert client.get("/stats/overview").status_code == 503
    assert client.get("/stats/timeseries").status_code == 503
    assert client.get("/stats/risk").status_code == 503


# --- stats ----------------------------------------------------------------------------


def test_overview_kpis(client):
    body = client.get("/stats/overview").json()
    assert body["total_transactions"] == 4
    assert body["suspicious_count"] == 2 and body["normal_count"] == 2
    assert body["suspicious_rate"] == 0.5
    assert body["by_risk_level"] == {"LOW": 1, "MEDIUM": 1, "HIGH": 1, "CRITICAL": 1}
    assert body["avg_risk_score"] == pytest.approx(50.0)
    assert body["sum_amount"] == pytest.approx(342.5)


def test_overview_window_filter(client):
    body = client.get(
        "/stats/overview",
        params={"from": "2026-12-10T14:00:00+00:00", "to": "2026-12-10T16:00:00+00:00"},
    ).json()
    assert body["total_transactions"] == 2
    assert body["suspicious_count"] == 2


def test_timeseries_hourly(client):
    body = client.get(
        "/stats/timeseries",
        params={"bucket": "hour", "from": "2026-12-10T00:00:00Z", "to": "2026-12-11T00:00:00Z"},
    ).json()
    assert body["bucket"] == "hour"
    assert len(body["points"]) == 4
    assert body["points"][-1]["suspicious"] == 1
    assert body["points"][-1]["total"] == 1


def test_risk_distribution(client):
    body = client.get("/stats/risk").json()
    assert len(body["histogram"]) == 20
    assert sum(b["count"] for b in body["histogram"]) == 4
    assert body["by_prediction"] == {"NORMAL": 2, "SUSPICIOUS": 2}
    assert body["by_risk_level"]["CRITICAL"]["count"] == 1
    assert body["scatter_size"] == 4
    assert {p["transaction_id"] for p in body["amount_vs_risk"]} == {"n1", "n2", "s1", "s2"}


def test_empty_repository_returns_zeroed_stats():
    empty = InMemoryTransactionRepository()
    with TestClient(create_app(predictor=make_predictor(), repository=empty)) as c:
        overview = c.get("/stats/overview").json()
        assert overview["total_transactions"] == 0 and overview["by_risk_level"]["LOW"] == 0
        assert c.get("/transactions").json() == {"items": [], "total": 0, "limit": 25, "offset": 0}
        assert c.get("/stats/timeseries", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}).json()["points"] == []
        risk = c.get("/stats/risk").json()
        assert risk["sample_size"] == 0 and risk["scatter_size"] == 0


def test_predict_still_works_alongside_reads(client, repo):
    r = client.post("/predict", json=payload(15.0, transaction_id="new-1"))
    assert r.status_code == 200
    assert client.get("/transactions/new-1").status_code == 200
    assert client.get("/stats/overview").json()["total_transactions"] == 5
