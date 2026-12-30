"""Phase D4 — Dataset Analyzer client API + structure UI Streamlit."""

from __future__ import annotations

import hashlib
import pathlib
from pathlib import Path
from urllib.parse import urlparse

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from app.client.api_client import ApiClient, ApiError
from src.config import Settings, get_settings
from src.data.schema import V_COLUMNS
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor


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
            files=kwargs.get("files"),
            data=kwargs.get("data"),
            headers=headers,
        )


def _settings(tmp_path: Path) -> Settings:
    base = get_settings()
    return Settings(
        dataset_path=base.dataset_path,
        raw_data_dir=base.raw_data_dir,
        processed_data_dir=base.processed_data_dir,
        synthetic_data_dir=base.synthetic_data_dir,
        model_dir=base.model_dir,
        reports_dir=base.reports_dir,
        random_seed=base.random_seed,
        mlruns_dir=base.mlruns_dir,
        mlflow_tracking_uri=base.mlflow_tracking_uri,
        mlflow_artifact_root=base.mlflow_artifact_root,
        mlflow_experiment_name=base.mlflow_experiment_name,
        mongodb_uri=base.mongodb_uri,
        mongodb_db_name=base.mongodb_db_name,
        mongodb_collection=base.mongodb_collection,
        mongodb_timeout_ms=base.mongodb_timeout_ms,
        api_base_url=base.api_base_url,
        dataset_imports_dir=tmp_path / "imports",
        dataset_max_upload_bytes=2_000_000,
        dataset_imports_clean_on_startup=False,
    )


@pytest.fixture
def api_server(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    monkeypatch.setenv("DATASET_IMPORTS_DIR", str(settings.dataset_imports_dir))
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.imports.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.profiling.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.validation.get_settings", lambda: settings)
    app = create_app(predictor=make_predictor(), repository=InMemoryTransactionRepository(), settings=settings)
    with TestClient(app) as server:
        yield server, settings


def _client(server: TestClient) -> ApiClient:
    client = ApiClient(base_url="http://testserver")
    client.session = _TestClientSession(server)
    return client


def _csv_simple() -> bytes:
    return b"Amount,merchant,Class\n10.5,ShopA,0\n20.0,ShopB,1\n"


def _csv_ulb_like() -> bytes:
    cols = list(V_COLUMNS) + ["Amount", "Class"]
    row = [str(0.01 * i) for i in range(1, 29)] + ["12.5", "0"]
    return (",".join(cols) + "\n" + ",".join(row) + "\n").encode("utf-8")


def test_client_list_empty(api_server):
    server, _ = api_server
    client = _client(server)
    listed = client.list_datasets()
    assert listed["total"] == 0
    assert listed["items"] == []


def test_client_limits_match_backend(api_server):
    server, settings = api_server
    client = _client(server)
    limits = client.get_dataset_limits()
    assert limits["max_upload_bytes"] == settings.dataset_max_upload_bytes
    assert limits["max_upload_mib"] == round(settings.dataset_max_upload_bytes / (1024 * 1024), 2)
    assert limits["chunk_size_bytes"] >= 1024


def test_analyzer_ui_displays_backend_limit():
    text = pathlib.Path("app/views/dataset_analyzer.py").read_text(encoding="utf-8")
    assert "get_dataset_limits" in text
    assert "max_upload_bytes" in text
    assert "max_upload_mib" in text or "Limite" in text
    # Must not hard-code a competing 200 MB marketing string without API
    assert "200 MB" not in text


def test_client_upload_success_and_list(api_server):
    server, _ = api_server
    client = _client(server)
    payload = _csv_simple()
    meta = client.upload_dataset("demo.csv", payload, "text/csv")
    assert meta["filename"] == "demo.csv"
    assert meta["row_count"] == 2
    assert meta["sha256"] == hashlib.sha256(payload).hexdigest()
    listed = client.list_datasets()
    assert listed["total"] == 1
    assert listed["items"][0]["dataset_id"] == meta["dataset_id"]
    detail = client.get_dataset(meta["dataset_id"])
    assert detail["dataset_id"] == meta["dataset_id"]


def test_client_upload_error_non_csv(api_server):
    server, _ = api_server
    client = _client(server)
    with pytest.raises(ApiError) as exc:
        client.upload_dataset("notes.txt", b"hello", "text/plain")
    assert exc.value.status_code == 422
    assert exc.value.is_validation


def test_client_upload_duplicate_409(api_server):
    server, _ = api_server
    client = _client(server)
    payload = _csv_simple()
    client.upload_dataset("a.csv", payload)
    with pytest.raises(ApiError) as exc:
        client.upload_dataset("b.csv", payload)
    assert exc.value.status_code == 409
    assert exc.value.code == "duplicate_dataset"
    assert exc.value.is_conflict


def test_client_profile_absent_then_create(api_server):
    server, _ = api_server
    client = _client(server)
    meta = client.upload_dataset("p.csv", _csv_simple())
    with pytest.raises(ApiError) as missing:
        client.get_dataset_profile(meta["dataset_id"])
    assert missing.value.status_code == 404
    assert missing.value.code == "dataset_profile_not_found"

    profile = client.create_dataset_profile(meta["dataset_id"], force=True)
    assert profile["dataset_id"] == meta["dataset_id"]
    assert "structure" in profile
    again = client.get_dataset_profile(meta["dataset_id"])
    assert again["generated_at_utc"] == profile["generated_at_utc"]

    regenerated = client.create_dataset_profile(meta["dataset_id"], force=True)
    assert regenerated["profile_version"] == profile["profile_version"]


def test_client_validation_absent_then_create(api_server):
    server, _ = api_server
    client = _client(server)
    meta = client.upload_dataset("v.csv", _csv_ulb_like())
    with pytest.raises(ApiError) as missing:
        client.get_dataset_validation(meta["dataset_id"])
    assert missing.value.status_code == 404
    assert missing.value.code == "dataset_validation_not_found"

    report = client.create_dataset_validation(meta["dataset_id"], force=True)
    assert report["compatibility_status"] in {"COMPATIBLE", "PARTIALLY_COMPATIBLE", "NOT_COMPATIBLE"}
    assert report["compatibility"]["scoring_allowed"] is False
    loaded = client.get_dataset_validation(meta["dataset_id"])
    assert loaded["analysed_at_utc"] == report["analysed_at_utc"]

    regenerated = client.create_dataset_validation(meta["dataset_id"], force=True)
    assert regenerated["validation_version"] == report["validation_version"]


def test_client_unknown_dataset(api_server):
    server, _ = api_server
    client = _client(server)
    with pytest.raises(ApiError) as exc:
        client.get_dataset("a" * 32)
    assert exc.value.status_code == 404
    assert exc.value.code == "dataset_not_found"

    with pytest.raises(ApiError) as exc2:
        client.create_dataset_profile("a" * 32)
    assert exc2.value.status_code == 404


def test_analyzer_view_has_no_mongo_or_scoring():
    text = pathlib.Path("app/views/dataset_analyzer.py").read_text(encoding="utf-8")
    for token in ("pymongo", "MongoClient", "fraud_detection_db", "from database"):
        assert token not in text
    assert "FraudPredictor" not in text
    assert ".predict(" not in text
    assert ".fit(" not in text
    assert "scoring_allowed" in text
    assert "MongoDB" in text
    assert "Review ULB" in text
    assert "Ground Truth" in text
    assert "create_dataset_external_human_review" in text


def test_analyzer_ui_three_step_workflow():
    text = pathlib.Path("app/views/dataset_analyzer.py").read_text(encoding="utf-8")
    for phrase in (
        "Import du dataset",
        "Historique des datasets récents",
        "Lancer la détection",
        "Validation humaine",
        "Importer et analyser",
        "Fraudes confirmées",
        "Faux positifs",
    ):
        assert phrase in text
    # Anciens onglets techniques retirés de la navigation principale
    for obsolete in (
        "Vue d'ensemble",
        "Qualité des données",
        "Analyse des labels",
        "Validation ULB (D3)",
        "Évaluation Ground Truth",
        "Recommandations",
    ):
        assert obsolete not in text
    assert "st.tabs" not in text
    # D6.1 — pas de navigation latérale redondante ; stepper horizontal seul
    assert "side_step_" not in text
    assert "Étapes Analyzer" not in text
    assert "analyzer_stepper_" in text
    assert "_bootstrap_after_refresh" in text
    assert "Non exécutée" in text
    assert "Terminée" in text
    # D6.2 — F5 sans restauration auto ; ouverture explicite
    assert 'pop("analyzer_selected_id"' in text or "analyzer_selected_id" in text
    assert "_clear_dataset_query_param" in text
    assert 'st.button("Ouvrir"' in text or 'st.button("Ouvrir",' in text
    assert "_restore_active_dataset" not in text
    assert 'query_params["dataset_id"] =' not in text
    assert "Aucun dataset actif" in text


def test_existing_pages_still_present():
    for name in ("dashboard.py", "review.py", "historique.py"):
        path = pathlib.Path("app/views") / name
        assert path.exists()
        text = path.read_text(encoding="utf-8")
        assert "def render_" in text
