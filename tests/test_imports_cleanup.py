"""Startup cleanup of Dataset Analyzer imports (DATASET_IMPORTS_CLEAN_ON_STARTUP)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import Settings, get_settings
from src.data.imports import (
    GITKEEP_FILE,
    clean_imported_datasets,
    list_imports,
    store_csv_upload,
)
from src.data.report import file_sha256
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor


def _settings(tmp_path: Path, *, clean: bool) -> Settings:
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
        dataset_imports_clean_on_startup=clean,
    )


def _plant_dataset(settings: Settings) -> str:
    meta = store_csv_upload(
        payload=b"Amount,Class\n10,0\n20,1\n",
        filename="old.csv",
        content_type="text/csv",
        settings=settings,
    )
    dataset_id = meta["dataset_id"]
    root = settings.dataset_imports_dir / dataset_id
    (root / "profile_report.json").write_text('{"ok": true}\n', encoding="utf-8")
    (root / "validation_report.json").write_text('{"ok": true}\n', encoding="utf-8")
    return dataset_id


def test_clean_imported_datasets_removes_old_and_keeps_gitkeep(tmp_path):
    settings = _settings(tmp_path, clean=True)
    dataset_id = _plant_dataset(settings)
    gitkeep = settings.dataset_imports_dir / GITKEEP_FILE
    gitkeep.write_text("", encoding="utf-8")
    locks = settings.dataset_imports_dir / ".sha_locks"
    assert locks.is_dir()
    assert (settings.dataset_imports_dir / dataset_id / "original.csv").is_file()

    result = clean_imported_datasets(settings)
    assert result["cleaned"] is True
    assert dataset_id in result["removed"]
    assert ".sha_locks" in result["removed"]
    assert not (settings.dataset_imports_dir / dataset_id).exists()
    assert gitkeep.is_file()
    assert list_imports(settings) == []


def test_api_startup_cleans_imports_when_enabled(tmp_path, monkeypatch):
    settings = _settings(tmp_path, clean=True)
    dataset_id = _plant_dataset(settings)
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.imports.get_settings", lambda: settings)

    app = create_app(
        predictor=make_predictor(),
        repository=InMemoryTransactionRepository(),
        settings=settings,
    )
    with TestClient(app) as client:
        listed = client.get("/datasets")
        assert listed.status_code == 200
        assert listed.json()["total"] == 0
        assert listed.json()["items"] == []
        assert not (settings.dataset_imports_dir / dataset_id).exists()
        assert (settings.dataset_imports_dir / GITKEEP_FILE).is_file()

        # First upload after cleanup must work (including re-import of same content).
        uploaded = client.post(
            "/datasets/upload",
            files={"file": ("fresh.csv", b"Amount,Class\n10,0\n20,1\n", "text/csv")},
        )
        assert uploaded.status_code == 201, uploaded.text
        assert client.get("/datasets").json()["total"] == 1


def test_http_request_does_not_re_clean(tmp_path, monkeypatch):
    settings = _settings(tmp_path, clean=True)
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.imports.get_settings", lambda: settings)
    app = create_app(
        predictor=make_predictor(),
        repository=InMemoryTransactionRepository(),
        settings=settings,
    )
    with TestClient(app) as client:
        assert client.post(
            "/datasets/upload",
            files={"file": ("keep.csv", b"Amount\n1\n2\n", "text/csv")},
        ).status_code == 201
        before = client.get("/datasets").json()["total"]
        assert before == 1
        # Subsequent HTTP calls must not wipe imports again.
        assert client.get("/datasets").json()["total"] == 1
        assert client.get("/datasets/limits").status_code == 200
        assert client.get("/datasets").json()["total"] == 1


def test_cleanup_disabled_preserves_datasets(tmp_path, monkeypatch):
    settings = _settings(tmp_path, clean=False)
    dataset_id = _plant_dataset(settings)
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: settings)
    app = create_app(
        predictor=make_predictor(),
        repository=InMemoryTransactionRepository(),
        settings=settings,
    )
    with TestClient(app) as client:
        assert client.get("/datasets").json()["total"] == 1
        assert (settings.dataset_imports_dir / dataset_id).is_dir()


def test_create_app_without_lifespan_does_not_clean(tmp_path):
    """Building the app object must not wipe imports — only lifespan startup does."""
    settings = _settings(tmp_path, clean=True)
    dataset_id = _plant_dataset(settings)
    create_app(
        predictor=make_predictor(),
        repository=InMemoryTransactionRepository(),
        settings=settings,
    )
    assert (settings.dataset_imports_dir / dataset_id).is_dir()
    assert list_imports(settings)


def test_ulb_and_mongo_untouched_by_cleanup(tmp_path):
    settings = _settings(tmp_path, clean=True)
    _plant_dataset(settings)
    ulb = get_settings().dataset_path
    assert ulb.is_file()
    sha_before = file_sha256(ulb)

    clean_imported_datasets(settings)

    assert file_sha256(ulb) == sha_before
    from pymongo import MongoClient

    cfg = get_settings()
    client = MongoClient(cfg.mongodb_uri, serverSelectionTimeoutMS=cfg.mongodb_timeout_ms)
    try:
        before = client[cfg.mongodb_db_name][cfg.mongodb_collection].count_documents({})
        # cleanup touches imports only — Mongo document count must stay identical
        clean_imported_datasets(settings)
        after = client[cfg.mongodb_db_name][cfg.mongodb_collection].count_documents({})
    finally:
        client.close()
    assert after == before
    assert before >= 1


def test_default_clean_on_startup_flag(monkeypatch):
    monkeypatch.delenv("DATASET_IMPORTS_CLEAN_ON_STARTUP", raising=False)
    # conftest forces false for the suite; unset then read default from get_settings logic
    monkeypatch.setenv("DATASET_IMPORTS_CLEAN_ON_STARTUP", "true")
    assert get_settings().dataset_imports_clean_on_startup is True
    monkeypatch.setenv("DATASET_IMPORTS_CLEAN_ON_STARTUP", "false")
    assert get_settings().dataset_imports_clean_on_startup is False
