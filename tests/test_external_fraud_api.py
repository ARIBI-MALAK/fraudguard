"""API tests for D5.4 external business fraud routes."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import create_app
from src.data.report import file_sha256
from src.external_fraud.constants import DEFAULT_MODEL_BUNDLE, DEFAULT_PREPROCESSOR_ARTIFACT
from src.external_fraud.inference import ExternalFraudInferenceEngine
from tests.test_api import make_predictor, payload
from tests.fake_repository import InMemoryTransactionRepository


def synthetic_external_payload(**overrides) -> dict:
    body = {
        "trans_date_trans_time": "2020-03-15 14:22:10",
        "amt": 25.0,
        "merchant": "fraud_Rippin, Kub and Mann",
        "category": "grocery_pos",
        "gender": "F",
        "state": "NC",
        "city_pop": 3495,
        "job": "Psychologist, counselling",
        "dob": "1988-03-09",
        "lat": 36.0788,
        "long": -81.1781,
        "merch_lat": 36.011293,
        "merch_long": -82.048315,
    }
    body.update(overrides)
    return body


@pytest.fixture(scope="module")
def real_external_engine() -> ExternalFraudInferenceEngine:
    if not Path(DEFAULT_MODEL_BUNDLE).is_file() or not Path(DEFAULT_PREPROCESSOR_ARTIFACT).is_file():
        pytest.skip("External fraud artefacts not on disk")
    return ExternalFraudInferenceEngine.load_default()


@pytest.fixture
def repo() -> InMemoryTransactionRepository:
    return InMemoryTransactionRepository()


@pytest.fixture
def ext_client(repo, real_external_engine):
    app = create_app(
        predictor=make_predictor(),
        repository=repo,
        external_engine=real_external_engine,
    )
    with TestClient(app) as c:
        yield c


@pytest.fixture
def ulb_client(repo):
    app = create_app(predictor=make_predictor(), repository=repo, external_engine=None)
    with TestClient(app) as c:
        yield c


def test_external_predict_valid(ext_client):
    r = ext_client.post("/external-fraud/predict", json=synthetic_external_payload())
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in {"FRAUD", "NON_FRAUD"}
    assert 0 <= body["risk_score"] <= 100
    assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert body["engine"] == "external_business_fraud"
    assert "threshold" not in body
    assert "dob" not in body and "lat" not in json.dumps(body)


def test_missing_required_field_422(ext_client):
    body = synthetic_external_payload()
    del body["merchant"]
    r = ext_client.post("/external-fraud/predict", json=body)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_negative_amount_422(ext_client):
    r = ext_client.post(
        "/external-fraud/predict", json=synthetic_external_payload(amt=-5.0)
    )
    assert r.status_code == 422


def test_invalid_date_422(ext_client):
    r = ext_client.post(
        "/external-fraud/predict",
        json=synthetic_external_payload(trans_date_trans_time="not-a-real-date"),
    )
    assert r.status_code == 422


def test_invalid_numeric_422(ext_client):
    r = ext_client.post(
        "/external-fraud/predict", json=synthetic_external_payload(city_pop="many")
    )
    assert r.status_code == 422


def test_f03_api_error_body_has_no_transaction_cells(ext_client):
    secret = "LEAK_CITY_POP_xyz"
    r = ext_client.post(
        "/external-fraud/predict",
        json=synthetic_external_payload(city_pop=secret),
    )
    assert r.status_code == 422
    dumped = json.dumps(r.json())
    assert secret not in dumped
    assert r.json()["error"]["code"] == "validation_error"

    r2 = ext_client.post(
        "/external-fraud/predict",
        json=synthetic_external_payload(merchant="   "),
    )
    assert r2.status_code == 422
    assert r2.json()["error"]["message"] == "Invalid transaction data."
    assert r2.json()["error"]["code"] == "validation_error"


def test_f03_invalid_date_api_does_not_echo_raw(ext_client):
    raw = "not-a-real-date-LEAK"
    r = ext_client.post(
        "/external-fraud/predict",
        json=synthetic_external_payload(trans_date_trans_time=raw),
    )
    assert r.status_code == 422
    assert raw not in json.dumps(r.json())


def test_forbidden_extra_field_422(ext_client):
    r = ext_client.post(
        "/external-fraud/predict",
        json={**synthetic_external_payload(), "cc_num": 999},
    )
    assert r.status_code == 422


def test_engine_unavailable_503(repo):
    app = create_app(predictor=make_predictor(), repository=repo, external_engine=None)
    with TestClient(app) as c:
        r = c.post("/external-fraud/predict", json=synthetic_external_payload())
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "external_engine_unavailable"


def test_internal_error_500_no_sensitive_data(repo, real_external_engine):
    broken = MagicMock(spec=ExternalFraudInferenceEngine)
    broken.feature_columns = real_external_engine.feature_columns
    broken.predict.side_effect = RuntimeError("secret internal detail")
    app = create_app(predictor=make_predictor(), repository=repo, external_engine=broken)
    with TestClient(app) as c:
        r = c.post("/external-fraud/predict", json=synthetic_external_payload())
        assert r.status_code == 500
        assert r.json()["error"]["code"] == "internal_error"
        assert "secret" not in r.text


def test_external_health_independent(ext_client, ulb_client):
    ext_h = ext_client.get("/external-fraud/health")
    ulb_h = ulb_client.get("/health")
    assert ext_h.status_code == 200
    assert ext_h.json()["status"] == "healthy"
    assert ext_h.json()["engine"] == "external_business_fraud"
    assert ulb_h.json()["status"] == "ok"
    assert ulb_client.get("/external-fraud/health").json()["status"] == "unavailable"


def test_no_mongo_write_on_external_predict(ext_client, repo):
    before = len(repo.documents)
    ext_client.post("/external-fraud/predict", json=synthetic_external_payload())
    assert len(repo.documents) == before


def test_ulb_predict_unchanged(ulb_client, repo):
    r = ulb_client.post("/predict", json=payload(12.5, transaction_id="ulb-d54"))
    assert r.status_code == 200
    assert r.json()["prediction"] == "NORMAL"
    assert len(repo.documents) == 1


def test_ulb_artifacts_unchanged():
    model = Path("models/fraud_model.joblib")
    meta = Path("models/model_metadata.json")
    if model.is_file():
        assert file_sha256(model) == "5960302f3885396ebfb8a6c573e41fe9e973170cbe890d00ca9548875de45587"
    if meta.is_file():
        assert file_sha256(meta) == "7a733d0918cb4ef321d88a01824993bfddb6007d893589f9b520bbd8a73d9d46"


def test_startup_load_external_monkeypatched(repo, monkeypatch):
    sentinel = object()
    monkeypatch.setattr(api_main, "_load_external_engine", lambda: sentinel)
    app = create_app(predictor=make_predictor(), repository=repo)
    with TestClient(app) as c:
        assert c.app.state.external_engine is sentinel