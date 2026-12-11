"""MongoDB integration tests - isolated in the throw-away database ``fraud_detection_db_test``.

Safety rules enforced here:
    * the database used is hard-coded to ``fraud_detection_db_test`` and a guard refuses to run if
      it were ever equal to the production database name or did not end in ``_test``;
    * only that database is ever dropped (never any other one, never the main one);
    * the tests are skipped automatically when MongoDB is not reachable.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from api.main import create_app
from api.schemas import MODEL_FEATURES
from database.mongo import DuplicateTransactionError, MongoTransactionRepository, RepositoryUnavailableError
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
