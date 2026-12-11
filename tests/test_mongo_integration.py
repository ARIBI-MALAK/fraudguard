"""MongoDB integration tests - isolated in the throw-away database ``fraud_detection_db_test``.

Safety rules enforced here:
    * the database used is hard-coded to ``fraud_detection_db_test`` and a guard refuses to run if
      it were ever equal to the production database name or did not end in ``_test``;
    * only that database is ever dropped (never any other one, never the main one);
    * the tests are skipped automatically when MongoDB is not reachable.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from api.main import create_app
from api.schemas import MODEL_FEATURES
from database.mongo import (
    DuplicateTransactionError,
    MongoTransactionRepository,
    RepositoryUnavailableError,
    TransactionNotFoundError,
)
from database.queries import StatsWindow, TransactionQuery
from src.config import get_settings
from tests.test_api import make_predictor, payload

TEST_DB = "fraud_detection_db_test"
PRODUCTION_DB = "fraud_detection_db"

pytestmark = pytest.mark.mongo_integration


@pytest.fixture(scope="module")
def mongo_client():
    assert TEST_DB != PRODUCTION_DB and TEST_DB.endswith("_test") and TEST_DB != get_settings().mongodb_db_name
    client = MongoClient(get_settings().mongodb_uri, serverSelectionTimeoutMS=1500)
    try:
        client.admin.command("ping")
    except PyMongoError:
        client.close()
        pytest.skip("MongoDB is not reachable")
    yield client
    client.drop_database(TEST_DB)  # only the test database
    client.close()


@pytest.fixture
def repository(mongo_client):
    collection = f"transactions_{uuid.uuid4().hex[:8]}"  # fresh collection per test
    repo = MongoTransactionRepository(get_settings().mongodb_uri, TEST_DB, collection, timeout_ms=1500)
    yield repo
    mongo_client[TEST_DB].drop_collection(collection)
    repo.close()


def _doc(tid: str, amount: float = 1.0) -> dict:
    return {"transaction_id": tid, "transaction": {"Amount": amount}, "result": {"risk_level": "LOW"}}


def test_ping_and_database_name(repository):
    repository.ping()
    assert repository.database_name == TEST_DB


def test_insert_creates_the_unique_index_and_stores_the_document(repository, mongo_client):
    repository.insert(_doc("a", 5.0))
    coll = mongo_client[TEST_DB][repository.collection_name]
    assert coll.count_documents({}) == 1 and coll.find_one({"transaction_id": "a"})["transaction"]["Amount"] == 5.0
    assert coll.index_information()["uniq_transaction_id"]["unique"] is True


def test_duplicate_is_rejected_and_first_document_kept(repository, mongo_client):
    repository.insert(_doc("dup", 1.0))
    with pytest.raises(DuplicateTransactionError):
        repository.insert(_doc("dup", 2.0))
    coll = mongo_client[TEST_DB][repository.collection_name]
    assert coll.count_documents({"transaction_id": "dup"}) == 1
    assert coll.find_one({"transaction_id": "dup"})["transaction"]["Amount"] == 1.0


def test_caller_dict_is_not_mutated(repository):
    doc = _doc("m")
    repository.insert(doc)
    assert "_id" not in doc


def test_unreachable_server_raises_repository_unavailable():
    repo = MongoTransactionRepository("mongodb://127.0.0.1:1", TEST_DB, "x", timeout_ms=300)
    with pytest.raises(RepositoryUnavailableError):
        repo.ping()
    with pytest.raises(RepositoryUnavailableError):
        repo.insert(_doc("z"))
    repo.close()


def test_full_api_flow_against_mongodb(repository, mongo_client):
    app = create_app(predictor=make_predictor(), repository=repository)
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        ok = c.post("/predict", json=payload(90.0, transaction_id="it-1", Time=99.0))
        dup = c.post("/predict", json=payload(10.0, transaction_id="it-1"))
        bad = c.post("/predict", json=payload(Class=1))
    assert ok.status_code == 200 and dup.status_code == 409 and bad.status_code == 422
    coll = mongo_client[TEST_DB][repository.collection_name]
    assert coll.count_documents({}) == 1
    stored = coll.find_one({"transaction_id": "it-1"})
    assert list(stored["transaction"]) == list(MODEL_FEATURES) and "Time" not in stored
    assert stored["result"]["prediction"] == "SUSPICIOUS" and stored["model"]["name"] == "stub"
    assert stored["created_at"] is not None and stored["request_id"] == ok.headers["X-Request-ID"]


def _full_doc(tid: str, amount: float, prediction: str, risk_level: str, risk_score: float, created_at: datetime) -> dict:
    return {
        "transaction_id": tid,
        "request_id": "r-" + tid,
        "created_at": created_at,
        "transaction": {**{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": amount},
        "result": {
            "prediction": prediction,
            "fraud_prediction": prediction == "SUSPICIOUS",
            "risk_score": risk_score,
            "risk_level": risk_level,
            "model_score": 0.5,
            "score_type": "classifier_output_uncalibrated",
            "decision_threshold": 0.285,
            "scored_at": created_at.isoformat(timespec="seconds"),
        },
        "model": {"name": "stub", "version": "v-test"},
    }


def test_read_methods_and_aggregations(repository):
    base = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
    repository.insert(_full_doc("a", 10.0, "NORMAL", "LOW", 5.0, base))
    repository.insert(_full_doc("b", 80.0, "SUSPICIOUS", "HIGH", 70.0, base + timedelta(hours=1)))
    repository.insert(_full_doc("c", 150.0, "SUSPICIOUS", "CRITICAL", 90.0, base + timedelta(hours=2)))

    detail = repository.get_by_id("b")
    assert detail["transaction_id"] == "b" and detail["transaction"]["Amount"] == 80.0
    with pytest.raises(TransactionNotFoundError):
        repository.get_by_id("missing")

    items, total = repository.list_transactions(TransactionQuery(prediction="SUSPICIOUS", sort="risk_score_desc", limit=10))
    assert total == 2 and [i["transaction_id"] for i in items] == ["c", "b"]

    overview = repository.stats_overview(StatsWindow())
    assert overview["total_transactions"] == 3 and overview["suspicious_count"] == 2
    assert overview["by_risk_level"]["CRITICAL"] == 1

    series = repository.stats_timeseries(StatsWindow(from_utc=base, to_utc=base + timedelta(days=1)), "hour")
    assert len(series) == 3 and series[0]["total"] == 1

    risk = repository.stats_risk(StatsWindow())
    assert risk["sample_size"] == 3 and sum(b["count"] for b in risk["histogram"]) == 3
    assert risk["by_prediction"]["SUSPICIOUS"] == 2


def test_read_api_against_mongodb(repository):
    base = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)
    repository.insert(_full_doc("api-1", 11.0, "NORMAL", "LOW", 8.0, base))
    repository.insert(_full_doc("api-2", 99.0, "SUSPICIOUS", "HIGH", 66.0, base + timedelta(hours=2)))
    with TestClient(create_app(predictor=make_predictor(), repository=repository)) as c:
        listed = c.get("/transactions", params={"prediction": "SUSPICIOUS"})
        assert listed.status_code == 200 and listed.json()["total"] == 1
        detail = c.get("/transactions/api-2")
        assert detail.status_code == 200 and detail.json()["result"]["risk_level"] == "HIGH"
        assert c.get("/stats/overview").json()["total_transactions"] == 2
        ts = c.get("/stats/timeseries", params={"bucket": "hour", "from": "2026-12-10T00:00:00Z", "to": "2026-12-11T00:00:00Z"})
        assert ts.status_code == 200 and len(ts.json()["points"]) == 2
        assert c.get("/stats/risk").json()["scatter_size"] == 2
        assert c.get("/transactions/nope").status_code == 404


def _full_doc_with_review(tid: str, amount: float, prediction: str, risk_level: str, risk_score: float, created_at: datetime) -> dict:
    from database.documents import build_prediction_document

    return build_prediction_document(
        transaction_id=tid,
        request_id="r-" + tid,
        transaction={**{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": amount},
        result={
            "prediction": prediction,
            "fraud_prediction": prediction == "SUSPICIOUS",
            "risk_score": risk_score,
            "risk_level": risk_level,
            "model_score": 0.5,
            "score_type": "classifier_output_uncalibrated",
            "decision_threshold": 0.285,
            "scored_at": created_at.isoformat(timespec="seconds"),
            "model_name": "stub",
            "model_version": "v-test",
        },
        created_at=created_at,
    )


def test_review_flow_against_mongodb(repository):
    base = datetime(2026, 12, 11, 9, 0, tzinfo=timezone.utc)
    repository.insert(_full_doc_with_review("rev-1", 120.0, "SUSPICIOUS", "HIGH", 72.0, base))
    with TestClient(create_app(predictor=make_predictor(), repository=repository)) as c:
        pending = c.get("/reviews/pending")
        assert pending.status_code == 200 and pending.json()["total"] == 1
        assert "XGBoost" not in pending.text and "model_name" not in pending.text
        version = pending.json()["items"][0]["review"]["version"]
        decision = c.post(
            "/transactions/rev-1/review",
            json={
                "status": "CONFIRMED_FRAUD",
                "comment": "Fraude confirmée en intégration MongoDB.",
                "reviewer_id": "demo-analyst",
                "expected_version": version,
            },
        )
        assert decision.status_code == 200, decision.text
        body = decision.json()
        assert body["review"]["status"] == "CONFIRMED_FRAUD"
        assert len(body["review_history"]) == 1
        assert body["result"]["prediction"] == "SUSPICIOUS"
        conflict = c.post(
            "/transactions/rev-1/review",
            json={"status": "FALSE_POSITIVE", "comment": "Conflit attendu ici.", "expected_version": version},
        )
        assert conflict.status_code == 409
        op = c.get("/stats/operational").json()
        assert op["confirmed_fraud"] == 1 and op["total_received"] == 1
        hist = c.get("/reviews/history").json()
        assert hist["total"] == 1 and hist["items"][0]["to_status"] == "CONFIRMED_FRAUD"
