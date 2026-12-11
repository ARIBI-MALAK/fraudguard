"""API tests: FastAPI TestClient + a stub model + an in-memory repository.

No MongoDB, no real model, no dataset is needed here (the MongoDB integration tests live in
``test_mongo_integration.py`` and only ever use ``fraud_detection_db_test``).
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import create_app
from api.schemas import MODEL_FEATURES, TransactionIn
from database.mongo import MongoTransactionRepository, SYSTEM_DATABASES
from src.config import get_settings
from src.prediction.predictor import FraudPredictor
from src.prediction.risk import calibrate_risk_config
from tests.fake_repository import InMemoryTransactionRepository

THRESHOLD = 0.285


class StubPipeline:
    """Model stand-in: score = Amount / 100 (clipped to 0-1). Records what it is asked to score."""

    steps = [("model", object())]

    def __init__(self) -> None:
        self.seen_columns: list[list[str]] = []

    def predict_proba(self, X):
        self.seen_columns.append(list(X.columns))
        s = np.clip(X["Amount"].to_numpy(dtype=float) / 100.0, 0.0, 1.0)
        return np.column_stack([1 - s, s])


def make_predictor(pipeline: StubPipeline | None = None) -> FraudPredictor:
    y = np.array([0] * 90 + [1] * 10)
    scores = np.r_[np.linspace(0, 0.2, 90), np.linspace(0.3, 0.9, 10)]
    risk = calibrate_risk_config(y, scores, THRESHOLD)
    meta = {
        "model_name": "stub", "model_version": "v-test", "feature_names": list(MODEL_FEATURES),
        "risk_config": risk.to_dict(), "decision_threshold": {"value": THRESHOLD},
        "score_type": "classifier_output_uncalibrated",
    }
    return FraudPredictor(pipeline or StubPipeline(), meta)


def payload(amount: float = 12.5, **extra) -> dict:
    body = {f"V{i}": 0.1 * i for i in range(1, 29)}
    body["Amount"] = amount
    body.update(extra)
    return body


@pytest.fixture
def repo() -> InMemoryTransactionRepository:
    return InMemoryTransactionRepository()


@pytest.fixture
def pipeline() -> StubPipeline:
    return StubPipeline()


@pytest.fixture
def client(repo, pipeline):
    app = create_app(predictor=make_predictor(pipeline), repository=repo)
    with TestClient(app) as c:
        yield c


# --- /health ------------------------------------------------------------------------------


def test_health_ok_when_model_and_mongodb_are_up(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["api"]["status"] == "up"
    assert body["detection_engine"] == {"status": "up", "detail": {"ready": True}}
    assert body["database"]["status"] == "up"
    assert "name" not in body["detection_engine"].get("detail", {})
    assert "version" not in json.dumps(body)


def test_health_503_when_mongodb_is_down(client, repo):
    repo.available = False
    r = client.get("/health")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "unavailable"
    assert body["database"]["status"] == "down" and body["detection_engine"]["status"] == "up"


def test_health_503_when_model_is_not_loaded(repo, monkeypatch):
    monkeypatch.setattr(api_main, "_load_predictor", lambda settings: None)
    with TestClient(create_app(repository=repo)) as c:
        r = c.get("/health")
    assert r.status_code == 503
    assert r.json()["detection_engine"]["status"] == "down" and r.json()["database"]["status"] == "up"


def test_health_does_not_leak_connection_details(client, repo):
    repo.available = False
    text = client.get("/health").text
    assert "mongodb://" not in text and "Traceback" not in text


# --- /predict: success ---------------------------------------------------------------------


def test_predict_normal_transaction(client, repo):
    r = client.post("/predict", json=payload(12.5, transaction_id="tx-1"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["transaction_id"] == "tx-1"
    assert body["prediction"] == "NORMAL" and body["fraud_prediction"] is False
    assert 0 <= body["risk_score"] < 50 and body["risk_level"] in ("LOW", "MEDIUM")
    assert body["review_status"] == "NOT_REQUIRED" and body["stored"] is True
    assert "not the probability" in body["note"]
    assert "model_name" not in body and "model_version" not in body
    assert len(repo.documents) == 1


def test_predict_suspicious_transaction(client):
    body = client.post("/predict", json=payload(90.0)).json()
    assert body["prediction"] == "SUSPICIOUS" and body["fraud_prediction"] is True
    assert body["risk_score"] >= 50 and body["risk_level"] in ("HIGH", "CRITICAL")
    assert body["review_status"] == "PENDING_REVIEW"


def test_predict_decision_boundary_matches_threshold(client):
    below = client.post("/predict", json=payload(28.4)).json()   # score 0.284 < 0.285
    above = client.post("/predict", json=payload(28.6)).json()   # score 0.286 >= 0.285
    assert below["prediction"] == "NORMAL" and below["risk_score"] < 50
    assert above["prediction"] == "SUSPICIOUS" and above["risk_score"] >= 50


def test_predict_generates_a_transaction_id_when_missing(client, repo):
    body = client.post("/predict", json=payload()).json()
    assert len(body["transaction_id"]) == 32
    assert repo.documents[0]["transaction_id"] == body["transaction_id"]


def test_each_request_without_id_gets_its_own_id(client, repo):
    ids = {client.post("/predict", json=payload()).json()["transaction_id"] for _ in range(3)}
    assert len(ids) == 3 and len(repo.documents) == 3


def test_stored_document_content(client, repo):
    r = client.post("/predict", json=payload(90.0, transaction_id="tx-doc"))
    doc = repo.documents[0]
    assert doc["transaction_id"] == "tx-doc"
    assert doc["request_id"] == r.headers["X-Request-ID"]
    assert doc["created_at"].tzinfo is not None
    assert list(doc["transaction"]) == list(MODEL_FEATURES) and doc["transaction"]["Amount"] == 90.0
    assert doc["result"]["prediction"] == "SUSPICIOUS" and doc["result"]["risk_level"] == r.json()["risk_level"]
    assert doc["result"]["risk_score"] == r.json()["risk_score"] and doc["result"]["decision_threshold"] == THRESHOLD
    assert doc["model"] == {"name": "stub", "version": "v-test"}  # stored internally, never in public API
    assert doc["review"]["status"] == "PENDING_REVIEW" and doc["review"]["version"] == 1
    assert doc["review_history"] == []
    assert "Time" not in doc and "Time" not in doc["transaction"] and "Class" not in doc["transaction"]


def test_time_is_accepted_but_completely_ignored(client, repo):
    a = client.post("/predict", json=payload(40.0, transaction_id="with-time", Time=12345.0))
    b = client.post("/predict", json=payload(40.0, transaction_id="no-time"))
    assert a.status_code == 200 and b.status_code == 200
    for key in ("prediction", "risk_score", "risk_level", "review_status"):
        assert a.json()[key] == b.json()[key]
    assert "Time" not in json.dumps(repo.documents[0], default=str)


def test_time_accepts_null_and_any_value(client):
    assert client.post("/predict", json=payload(Time=None)).status_code == 200
    assert client.post("/predict", json=payload(Time=0)).status_code == 200


def test_model_receives_exactly_the_29_features(client, pipeline):
    client.post("/predict", json=payload(Time=5.0))
    assert pipeline.seen_columns == [list(MODEL_FEATURES)]
    assert len(MODEL_FEATURES) == 29 and MODEL_FEATURES[0] == "V1" and MODEL_FEATURES[-1] == "Amount"


def test_integers_are_valid_numbers(client):
    body = payload()
    body["V1"] = 0
    body["Amount"] = 25
    assert client.post("/predict", json=body).status_code == 200


def test_response_carries_a_request_id_header(client):
    assert len(client.get("/health").headers["X-Request-ID"]) == 32


# --- /predict: validation (422) --------------------------------------------------------------


def _fields(response) -> set[str]:
    return {d["field"] for d in response.json()["error"]["details"]}


def test_class_is_rejected(client, repo):
    r = client.post("/predict", json=payload(Class=1))
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error" and "Class" in _fields(r)
    assert repo.insert_calls == 0


def test_unknown_field_is_rejected(client):
    r = client.post("/predict", json=payload(foo="bar"))
    assert r.status_code == 422 and "foo" in _fields(r)


@pytest.mark.parametrize("missing", ["V1", "V14", "V28", "Amount"])
def test_missing_feature_is_rejected(client, repo, missing):
    body = payload()
    del body[missing]
    r = client.post("/predict", json=body)
    assert r.status_code == 422 and missing in _fields(r)
    assert repo.insert_calls == 0


def test_all_missing_features_are_listed(client):
    r = client.post("/predict", json={"transaction_id": "x"})
    assert _fields(r) == set(MODEL_FEATURES)


@pytest.mark.parametrize("bad", ["1.5", True, None, [1.0], {"a": 1}, ""])
def test_non_numeric_values_are_rejected(client, repo, bad):
    r = client.post("/predict", json=payload(V3=bad))
    assert r.status_code == 422 and "V3" in _fields(r)
    assert repo.insert_calls == 0


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_are_rejected(client, repo, literal):
    raw = json.dumps(payload()).replace('"V2": 0.2', f'"V2": {literal}')
    r = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and repo.insert_calls == 0


def test_out_of_range_and_negative_amount_are_rejected(client):
    assert client.post("/predict", json=payload(-0.01)).status_code == 422
    assert client.post("/predict", json=payload(V5=1e12)).status_code == 422
    assert client.post("/predict", json=payload(V5=-1e12)).status_code == 422
    assert client.post("/predict", json=payload(0.0)).status_code == 200  # zero is a valid amount


@pytest.mark.parametrize("bad_id", ["", "a b", "x" * 65, "id/with/slash", "é", 12, ["a"]])
def test_invalid_transaction_id_is_rejected(client, bad_id):
    r = client.post("/predict", json=payload(transaction_id=bad_id))
    assert r.status_code == 422 and "transaction_id" in _fields(r)


def test_invalid_json_and_empty_body_are_rejected(client, repo):
    r = client.post("/predict", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    assert client.post("/predict").status_code == 422
    assert client.post("/predict", json=[payload()]).status_code == 422
    assert repo.insert_calls == 0


def test_validation_errors_do_not_echo_submitted_values(client):
    secret = "SECRET-VALUE-123"
    r = client.post("/predict", json=payload(V1=secret, Class=secret))
    assert r.status_code == 422 and secret not in r.text


def test_transaction_schema_and_model_features_agree():
    fields = set(TransactionIn.model_fields)
    assert set(MODEL_FEATURES) <= fields and fields - set(MODEL_FEATURES) == {"transaction_id", "Time"}
    assert TransactionIn.model_fields["Time"].exclude is True


# --- /predict: duplicates ---------------------------------------------------------------------


def test_duplicate_transaction_id_returns_409_and_keeps_the_first_record(client, repo):
    first = client.post("/predict", json=payload(12.5, transaction_id="dup"))
    second = client.post("/predict", json=payload(90.0, transaction_id="dup"))
    assert first.status_code == 200
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "duplicate_transaction" and "dup" in second.json()["error"]["message"]
    assert len(repo.documents) == 1 and repo.documents[0]["transaction"]["Amount"] == 12.5  # not overwritten


def test_concurrent_duplicates_store_exactly_one(client, repo):
    barrier = threading.Barrier(8)

    def send(_):
        barrier.wait()
        return client.post("/predict", json=payload(transaction_id="race")).status_code

    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(send, range(8)))
    assert sorted(codes) == [200] + [409] * 7 and len(repo.documents) == 1


# --- /predict: MongoDB down, model missing, unexpected errors ----------------------------------------


def test_predict_returns_503_when_mongodb_is_down_and_stores_nothing(client, repo):
    repo.available = False
    r = client.post("/predict", json=payload(90.0, transaction_id="lost"))
    assert r.status_code == 503
    body = r.json()
    assert body["error"]["code"] == "database_unavailable" and "No prediction was recorded" in body["error"]["message"]
    assert "prediction" not in body and "risk_score" not in body  # no result is announced
    assert repo.documents == []
    repo.available = True  # outage over: the same id can now be stored (it was never recorded)
    assert client.post("/predict", json=payload(90.0, transaction_id="lost")).status_code == 200


def test_predict_returns_503_when_model_is_not_loaded(repo, monkeypatch):
    monkeypatch.setattr(api_main, "_load_predictor", lambda settings: None)
    with TestClient(create_app(repository=repo)) as c:
        r = c.post("/predict", json=payload())
    assert r.status_code == 503 and r.json()["error"]["code"] == "detection_engine_unavailable"
    assert repo.insert_calls == 0


def test_predict_returns_503_when_repository_is_not_configured():
    with TestClient(create_app(predictor=make_predictor())) as c:
        c.app.state.repository = None
        assert c.post("/predict", json=payload()).status_code == 503
        assert c.get("/health").status_code == 503


def test_unexpected_error_is_a_generic_500_without_internals(repo):
    class Boom(StubPipeline):
        def predict_proba(self, X):
            raise RuntimeError("secret internal path C:\\models\\x")

    app = create_app(predictor=make_predictor(Boom()), repository=repo)
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/predict", json=payload())
    assert r.status_code == 500
    assert r.json()["error"] == {"code": "internal_error", "message": "Internal server error."}
    assert "secret" not in r.text and "RuntimeError" not in r.text and repo.documents == []


def test_unknown_route_and_wrong_method_use_the_same_error_shape(client):
    r = client.get("/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    r = client.get("/predict")
    assert r.status_code == 405 and r.json()["error"]["code"] == "method_not_allowed"


def test_openapi_documents_core_and_read_endpoints(client):
    spec = client.get("/openapi.json").json()
    assert {"/health", "/predict", "/transactions", "/transactions/{transaction_id}",
            "/stats/overview", "/stats/timeseries", "/stats/risk",
            "/stats/operational", "/stats/historical",
            "/reviews/pending", "/reviews/history", "/transactions/{transaction_id}/review"} <= set(spec["paths"])
    assert {"409", "422", "503"} <= set(spec["paths"]["/predict"]["post"]["responses"])


# --- startup behaviour --------------------------------------------------------------------------


def test_model_is_loaded_exactly_once_at_startup(repo, monkeypatch):
    calls = []

    def fake_load(model_dir=None):
        calls.append(model_dir)
        return make_predictor()

    monkeypatch.setattr(api_main.FraudPredictor, "load", staticmethod(fake_load))
    with TestClient(create_app(repository=repo)) as c:
        assert len(calls) == 1  # loaded at startup, before any request
        for i in range(3):
            assert c.post("/predict", json=payload(transaction_id=f"t{i}")).status_code == 200
        c.get("/health")
    assert len(calls) == 1


def test_model_with_unexpected_features_is_refused(repo, monkeypatch):
    bad = make_predictor()
    bad.feature_names = ["V1", "Amount"]
    monkeypatch.setattr(api_main.FraudPredictor, "load", staticmethod(lambda model_dir=None: bad))
    with TestClient(create_app(repository=repo)) as c:
        assert c.get("/health").status_code == 503 and c.post("/predict", json=payload()).status_code == 503


def test_model_load_failure_does_not_crash_the_app(repo, monkeypatch):
    def broken(model_dir=None):
        raise FileNotFoundError("no model")

    monkeypatch.setattr(api_main.FraudPredictor, "load", staticmethod(broken))
    with TestClient(create_app(repository=repo)) as c:
        assert c.get("/health").json()["detection_engine"]["status"] == "down"


def test_injected_repository_is_not_closed_by_the_app_but_owned_one_is(repo, monkeypatch):
    with TestClient(create_app(predictor=make_predictor(), repository=repo)):
        pass
    assert repo.closed is False  # the caller owns an injected repository

    closed = []

    class Owned(InMemoryTransactionRepository):
        def close(self):
            closed.append(True)

    monkeypatch.setattr(api_main, "_build_repository", lambda settings: Owned())
    with TestClient(create_app(predictor=make_predictor())):
        pass
    assert closed == [True]


def test_unreachable_mongodb_gives_503_without_crashing(monkeypatch):
    """Real PyMongo client pointed at a closed local port: lazy connection, bounded timeout."""
    cfg = get_settings()
    unreachable = type(cfg)(**{**cfg.__dict__, "mongodb_uri": "mongodb://127.0.0.1:1", "mongodb_timeout_ms": 300})
    with TestClient(create_app(predictor=make_predictor(), settings=unreachable)) as c:
        assert c.get("/health").status_code == 503
        r = c.post("/predict", json=payload())
        assert r.status_code == 503 and r.json()["error"]["code"] == "database_unavailable"


# --- configuration / safety guards ---------------------------------------------------------------


def test_default_database_is_fraud_detection_db(monkeypatch):
    for var in ("MONGODB_DB_NAME", "MONGODB_COLLECTION", "MONGODB_TIMEOUT_MS", "API_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    s = get_settings()
    assert s.mongodb_db_name == "fraud_detection_db" and s.mongodb_collection == "transactions"
    assert s.mongodb_timeout_ms == 3000
    assert s.api_base_url == "http://127.0.0.1:8000"


@pytest.mark.parametrize("name", sorted(SYSTEM_DATABASES) + ["ADMIN", "", "  "])
def test_repository_refuses_system_or_empty_database_names(name):
    with pytest.raises(ValueError):
        MongoTransactionRepository("mongodb://127.0.0.1:1", name)


def test_api_module_never_reads_the_dataset():
    import pathlib

    sources = [p.read_text(encoding="utf-8") for folder in ("api", "database") for p in pathlib.Path(folder).rglob("*.py")]
    joined = "\n".join(sources)
    assert "creditcard" not in joined and "dataset_path" not in joined and "raw_data_dir" not in joined
    for forbidden in ("drop_database", "drop_collection", "delete_many", "delete_one", "update_one", "update_many", "list_database_names"):
        # find_one_and_update is allowed for atomic human-review writes; bare update_*/delete_* are not.
        assert forbidden not in joined


# --- real model (skipped if models/ is absent) ----------------------------------------------------


@pytest.mark.real_model
def test_real_model_end_to_end_through_the_api(repo):
    settings = get_settings()
    if not (settings.model_dir / "fraud_model.joblib").exists():
        pytest.skip("trained model not present")
    with TestClient(create_app(repository=repo)) as c:
        assert c.get("/health").status_code == 200
        zero = {f"V{i}": 0.0 for i in range(1, 29)}
        r = c.post("/predict", json={**zero, "Amount": 12.5, "transaction_id": "real-1"})
        assert r.status_code == 200
        body = r.json()
        assert "model_name" not in body and "model_version" not in body and "XGBoost" not in r.text
        assert body["prediction"] == "NORMAL" and body["risk_level"] == "LOW" and 0 <= body["risk_score"] < 25
        assert body["review_status"] == "NOT_REQUIRED"
        assert repo.documents[0]["model"]["name"] == "XGBoost"  # internal only
