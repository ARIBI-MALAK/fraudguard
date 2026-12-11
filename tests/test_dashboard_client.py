"""Tests du client HTTP du Dashboard (sans Streamlit UI)."""

from __future__ import annotations

from datetime import datetime, timezone
from urllib.parse import urlparse

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from app.client.api_client import ApiClient, ApiError
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor, payload
from tests.test_api_reads import _doc


class _TestClientSession:
    """Adapte FastAPI TestClient (httpx) à l'interface minimale attendue par ApiClient (requests)."""

    def __init__(self, client: TestClient) -> None:
        self._client = client
        self.headers: dict[str, str] = {}

    def request(self, method: str, url: str, timeout=None, **kwargs):
        parsed = urlparse(url)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        headers = {**self.headers, **(kwargs.get("headers") or {})}
        return self._client.request(
            method,
            path,
            params=kwargs.get("params"),
            json=kwargs.get("json"),
            headers=headers,
        )


@pytest.fixture
def api_server():
    repo = InMemoryTransactionRepository()
    repo.insert(
        _doc(
            "d1",
            amount=12.5,
            prediction="NORMAL",
            risk_level="LOW",
            risk_score=4.0,
            created_at=datetime.now(timezone.utc),
        )
    )
    app = create_app(predictor=make_predictor(), repository=repo)
    with TestClient(app) as server:
        yield server, repo


def _client(server: TestClient) -> ApiClient:
    client = ApiClient(base_url="http://testserver")
    client.session = _TestClientSession(server)
    return client


def test_api_client_health_and_reads(api_server):
    server, _repo = api_server
    client = _client(server)
    health = client.health()
    assert health["status"] == "ok"
    listed = client.list_transactions({"limit": 10})
    assert listed["total"] == 1 and listed["items"][0]["transaction_id"] == "d1"
    detail = client.get_transaction("d1")
    assert detail["transaction"]["Amount"] == 12.5
    assert client.stats_overview()["total_transactions"] == 1
    assert "points" in client.stats_timeseries({"bucket": "day"})
    assert client.stats_risk()["sample_size"] == 1


def test_api_client_predict_and_errors(api_server):
    server, _repo = api_server
    client = _client(server)
    out = client.predict(payload(12.5, transaction_id="dash-1"))
    assert out["stored"] is True and out["transaction_id"] == "dash-1"
    with pytest.raises(ApiError) as exc:
        client.predict(payload(12.5, transaction_id="dash-1"))
    assert exc.value.status_code == 409 and exc.value.code == "duplicate_transaction"
    with pytest.raises(ApiError) as exc:
        client.get_transaction("missing")
    assert exc.value.status_code == 404


def test_api_client_connection_error():
    client = ApiClient(base_url="http://127.0.0.1:1", timeout=0.3)
    with pytest.raises(ApiError) as exc:
        client.health()
    assert exc.value.code in {"connection_error", "timeout", "network_error"}
