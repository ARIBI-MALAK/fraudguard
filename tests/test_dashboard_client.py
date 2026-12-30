"""Tests du client HTTP Dashboard (Phase C.2 — 3 pages, sans UI Streamlit)."""

from __future__ import annotations

import pathlib
import re
from urllib.parse import urlparse

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from app.client.api_client import ApiClient, ApiError
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor, payload


class _TestClientSession:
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
    app = create_app(predictor=make_predictor(), repository=repo)
    with TestClient(app) as server:
        yield server, repo


def _client(server: TestClient) -> ApiClient:
    client = ApiClient(base_url="http://testserver")
    client.session = _TestClientSession(server)
    return client


def _assert_clean(payload) -> None:
    text = str(payload).lower()
    for token in ("xgboost", "model_name", "model_version", "mlflow", "score_type", "model_score"):
        assert token not in text


def test_client_health_operational_and_transactions(api_server):
    server, _repo = api_server
    client = _client(server)
    health = client.health()
    assert health["status"] == "ok"
    assert health["detection_engine"]["status"] == "up"
    assert "database" in health and "api" in health
    _assert_clean(health)

    created = client.predict(payload(12.5, transaction_id="dash-n1"))
    assert created["review_status"] == "NOT_REQUIRED"
    _assert_clean(created)

    listed = client.list_transactions({"limit": 10})
    assert listed["total"] >= 1
    assert "model" not in listed["items"][0]
    _assert_clean(listed)

    detail = client.get_transaction("dash-n1")
    assert detail["review"]["status"] == "NOT_REQUIRED"
    _assert_clean(detail)

    op = client.stats_operational()
    assert op["total_received"] >= 1 and op["source"] == "api_transactions"
    assert "normal_analysis" in op and "suspicious_analysis" in op
    assert "pending_review" in op and "confirmed_fraud" in op and "false_positive" in op
    _assert_clean(op)


def test_client_review_flow_and_errors(api_server):
    server, _repo = api_server
    client = _client(server)
    out = client.predict(payload(90.0, transaction_id="dash-s1"))
    assert out["review_status"] == "PENDING_REVIEW"
    pending = client.list_pending_reviews({"limit": 20})
    assert pending["total"] >= 1
    version = client.get_transaction("dash-s1")["review"]["version"]

    updated = client.submit_review(
        "dash-s1",
        {
            "status": "FALSE_POSITIVE",
            "comment": "Faux positif validé depuis le client dashboard.",
            "reviewer_id": "demo-analyst",
            "expected_version": version,
        },
    )
    assert updated["review"]["status"] == "FALSE_POSITIVE"
    hist = client.list_review_history({"limit": 20})
    assert hist["total"] >= 1
    _assert_clean(updated)
    _assert_clean(hist)

    with pytest.raises(ApiError) as conflict:
        client.submit_review(
            "dash-s1",
            {
                "status": "CONFIRMED_FRAUD",
                "comment": "Doit échouer : décision finale déjà prise.",
                "expected_version": version,
            },
        )
    assert conflict.value.status_code == 409

    with pytest.raises(ApiError) as missing:
        client.get_transaction("absent")
    assert missing.value.status_code == 404

    with pytest.raises(ApiError) as invalid:
        client.submit_review("dash-s1", {"status": "CLOSED", "expected_version": 1})
    assert invalid.value.status_code == 422

    client.predict(payload(95.0, transaction_id="dash-s2"))
    version2 = client.get_transaction("dash-s2")["review"]["version"]
    with pytest.raises(ApiError) as short_comment:
        client.submit_review(
            "dash-s2",
            {
                "status": "CONFIRMED_FRAUD",
                "comment": "ok",
                "reviewer_id": "demo-analyst",
                "expected_version": version2,
            },
        )
    assert short_comment.value.status_code == 422


def test_client_historical_endpoint(api_server):
    server, _repo = api_server
    client = _client(server)
    try:
        hist = client.stats_historical()
    except ApiError as exc:
        if exc.status_code == 404:
            pytest.skip("historical aggregates missing")
        raise
    assert hist["totals"]["total_transactions"] == 284807
    assert hist["totals"]["fraud_transactions"] == 492
    _assert_clean(hist)


def test_client_connection_error():
    client = ApiClient(base_url="http://127.0.0.1:1", timeout=0.3)
    with pytest.raises(ApiError) as exc:
        client.health()
    assert exc.value.code in {"connection_error", "timeout", "network_error"}
    assert exc.value.is_unavailable


def test_client_pagination_and_filters(api_server):
    server, _repo = api_server
    client = _client(server)
    client.predict(payload(10.0, transaction_id="dash-p1"))
    client.predict(payload(80.0, transaction_id="dash-p2"))
    page = client.list_transactions({"limit": 1, "offset": 0, "sort": "created_at_desc"})
    assert page["limit"] == 1 and len(page["items"]) == 1
    filtered = client.list_transactions({"prediction": "SUSPICIOUS", "limit": 20})
    assert all(i["result"]["prediction"] == "SUSPICIOUS" for i in filtered["items"])
    pending = client.list_pending_reviews({"limit": 5, "offset": 0})
    assert "items" in pending and "total" in pending


def test_dashboard_page_structure():
    """Navigation : Accueil, Tableau de bord, Alertes, Historique, Analyser un fichier."""
    home = pathlib.Path("app/Home.py").read_text(encoding="utf-8")
    for title in ("Accueil", "Tableau de bord", "Alertes à vérifier", "Historique", "Analyser un fichier"):
        assert f'title="{title}"' in home
    assert "st.navigation" in home
    assert "render_dataset_analyzer" in home

    pages_dir = pathlib.Path("app/pages")
    if pages_dir.exists():
        page_py = [p for p in pages_dir.glob("*.py") if p.name != "__init__.py"]
        assert page_py == [], f"Anciennes pages Streamlit encore présentes: {page_py}"

    for name in ("accueil.py", "dashboard.py", "review.py", "historique.py", "dataset_analyzer.py"):
        assert (pathlib.Path("app/views") / name).exists()

    # Pas de formulaire / page de test de transaction
    for path in pathlib.Path("app").rglob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        assert "tester une transaction" not in text
        assert "tester_transaction" not in text


def test_dashboard_pages_import_without_mongo():
    forbidden = ("pymongo", "from database.mongo", "MongoClient", "fraud_detection_db")
    for path in pathlib.Path("app").rglob("*.py"):
        if path.name == "api_client.py":
            continue
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{path}: contient {token}"


def test_dashboard_ui_has_no_engine_leak_strings():
    leak = re.compile(
        r"xgboost|random\s*forest|mlflow|model_name|model_version|booster|scale_pos_weight|isolation\s*forest",
        re.I,
    )
    for path in pathlib.Path("app").rglob("*"):
        if path.suffix not in {".py", ".css"} or path.name == "ui.py":
            continue
        text = path.read_text(encoding="utf-8")
        match = leak.search(text)
        assert match is None, f"{path}: fuite technique '{match.group(0)}'"


def test_dashboard_views_import():
    import importlib

    for mod in (
        "app.views.dashboard",
        "app.views.review",
        "app.views.historique",
        "app.views.dataset_analyzer",
        "app.components.ui",
        "app.components.charts",
    ):
        importlib.import_module(mod)
