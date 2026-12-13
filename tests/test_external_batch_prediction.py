"""D5.5 — external batch prediction on imported datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import Settings, get_settings
from src.external_fraud.batch_inference import (
    BATCH_LOCK_FILE,
    PREDICTIONS_CSV,
    ExternalBatchStorageError,
    external_predictions_dir,
    run_external_batch_prediction,
)
from src.external_fraud.dataset_compat import REASON_NEGATIVE_AMT
from src.external_fraud.constants import DEFAULT_MODEL_BUNDLE, DEFAULT_PREPROCESSOR_ARTIFACT, RAW_INFERENCE_COLUMNS
from src.external_fraud.inference import ExternalFraudInferenceEngine
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor
from src.data.report import file_sha256
from tests.test_datasets import _csv_bytes
from tests.test_external_fraud_api import synthetic_external_payload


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
        dataset_max_upload_bytes=5_000_000,
        dataset_imports_clean_on_startup=False,
    )


def _external_csv_bytes(rows: list[dict] | None = None) -> bytes:
    import io

    if rows is None:
        rows = [synthetic_external_payload()]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(RAW_INFERENCE_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: row[c] for c in RAW_INFERENCE_COLUMNS})
    return buf.getvalue().encode("utf-8")


@pytest.fixture(scope="module")
def real_external_engine() -> ExternalFraudInferenceEngine:
    if not Path(DEFAULT_MODEL_BUNDLE).is_file() or not Path(DEFAULT_PREPROCESSOR_ARTIFACT).is_file():
        pytest.skip("External fraud artefacts not on disk")
    return ExternalFraudInferenceEngine.load_default()


@pytest.fixture
def batch_client(tmp_path, monkeypatch, real_external_engine):
    settings = _settings(tmp_path)
    monkeypatch.setenv("DATASET_IMPORTS_DIR", str(settings.dataset_imports_dir))
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: settings)
    monkeypatch.setattr("api.routes.dataset_external_predictions.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.imports.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.profiling.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.validation.get_settings", lambda: settings)
    app = create_app(
        predictor=make_predictor(),
        repository=InMemoryTransactionRepository(),
        external_engine=real_external_engine,
        settings=settings,
    )
    with TestClient(app) as c:
        yield c, settings, real_external_engine


def _upload(client: TestClient, content: bytes) -> str:
    r = client.post(
        "/datasets/upload",
        files={"file": ("sample.csv", content, "text/csv")},
    )
    assert r.status_code == 201, r.text
    return r.json()["dataset_id"]


def test_ulb_csv_incompatible(batch_client):
    client, _, _ = batch_client
    ds = _upload(client, _csv_bytes())
    r = client.get(f"/datasets/{ds}/external-compatibility")
    assert r.status_code == 200
    body = r.json()
    assert body["scoring_allowed"] is False
    assert body["status"] == "INCOMPATIBLE"
    r2 = client.post(f"/datasets/{ds}/external-predictions")
    assert r2.status_code == 422
    assert r2.json()["error"]["code"] == "external_dataset_incompatible"


def test_compatible_batch_success(batch_client, real_external_engine):
    client, settings, engine = batch_client
    txn = synthetic_external_payload()
    ds = _upload(client, _external_csv_bytes([txn, {**txn, "amt": 1.0}]))
    compat = client.get(f"/datasets/{ds}/external-compatibility").json()
    assert compat["scoring_allowed"] is True

    r = client.post(f"/datasets/{ds}/external-predictions", params={"chunk_size": 1})
    assert r.status_code == 201, r.text
    summary = r.json()
    assert summary["batch"]["status"] == "completed"
    assert summary["batch"]["processed_rows"] == 2
    assert summary["batch"]["total_rows"] == 2

    pred_path = external_predictions_dir(ds, settings) / PREDICTIONS_CSV
    assert pred_path.is_file()
    text = pred_path.read_text(encoding="utf-8")
    assert "merchant" not in text and "dob" not in text

    single = engine.predict(txn)
    page = client.get(f"/datasets/{ds}/external-predictions/results", params={"offset": 0, "limit": 10})
    assert page.status_code == 200
    first = page.json()["items"][0]
    assert first["prediction"] == single.prediction
    assert first["risk_score"] == single.risk_score

    r_dup = client.post(f"/datasets/{ds}/external-predictions")
    assert r_dup.status_code == 409
    assert r_dup.json()["error"]["code"] == "external_batch_already_completed"

    r_force = client.post(f"/datasets/{ds}/external-predictions", params={"force": "true"})
    assert r_force.status_code == 201

    export = client.get(f"/datasets/{ds}/external-predictions/export")
    assert export.status_code == 200
    assert "row_index" in export.text


def test_empty_dataset_refused(batch_client):
    client, _, _ = batch_client
    header = ",".join(RAW_INFERENCE_COLUMNS)
    ds = _upload(client, (header + "\n").encode("utf-8"))
    compat = client.get(f"/datasets/{ds}/external-compatibility").json()
    assert compat["status"] == "EMPTY"
    r = client.post(f"/datasets/{ds}/external-predictions")
    assert r.status_code == 422


def test_invalid_row_in_sample_blocks_scoring(batch_client):
    client, _, _ = batch_client
    good = synthetic_external_payload()
    bad = {**good, "amt": -10.0}
    ds = _upload(client, _external_csv_bytes([bad]))
    compat = client.get(f"/datasets/{ds}/external-compatibility").json()
    assert compat["scoring_allowed"] is False


def test_predict_endpoint_unchanged(batch_client):
    client, _, _ = batch_client
    r = client.post("/external-fraud/predict", json=synthetic_external_payload())
    assert r.status_code == 200


def test_ulb_predict_unchanged(batch_client):
    client, _, _ = batch_client
    from tests.test_api import payload

    r = client.post("/predict", json=payload())
    assert r.status_code in {200, 201, 422}  # depends on predictor fixture; must not 500


def test_batch_module_chunk_parity(tmp_path, real_external_engine):
    settings = _settings(tmp_path)
    settings.dataset_imports_dir.mkdir(parents=True, exist_ok=True)
    from src.data.imports import store_csv_upload

    csv_path = tmp_path / "one.csv"
    csv_path.write_bytes(_external_csv_bytes())
    digest = file_sha256(csv_path)
    meta = store_csv_upload(
        source_path=csv_path,
        file_size=csv_path.stat().st_size,
        sha256=digest,
        filename="one.csv",
        content_type="text/csv",
        settings=settings,
    )
    ds = meta["dataset_id"]
    out = run_external_batch_prediction(ds, real_external_engine, settings, chunk_size=1)
    assert out["processed_rows"] == 1
    assert out["total_rows"] == 1

    pred_file = external_predictions_dir(ds, settings) / PREDICTIONS_CSV
    with pred_file.open(encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    assert set(row.keys()) == {"row_index", "prediction", "risk_score", "risk_level"}


def test_isolation_two_datasets(tmp_path, real_external_engine):
    settings = _settings(tmp_path)
    from src.data.imports import store_csv_upload

    ids = []
    for i in range(2):
        csv_path = tmp_path / f"d{i}.csv"
        csv_path.write_bytes(_external_csv_bytes([{**synthetic_external_payload(), "amt": float(i + 1)}]))
        digest = file_sha256(csv_path)
        meta = store_csv_upload(
            source_path=csv_path,
            file_size=csv_path.stat().st_size,
            sha256=digest,
            filename=f"d{i}.csv",
            content_type="text/csv",
            settings=settings,
        )
        ids.append(meta["dataset_id"])
    run_external_batch_prediction(ids[0], real_external_engine, settings)
    assert (external_predictions_dir(ids[0], settings) / PREDICTIONS_CSV).is_file()
    assert not (external_predictions_dir(ids[1], settings) / PREDICTIONS_CSV).exists()


def test_concurrent_batch_guard(batch_client):
    client, settings, _engine = batch_client
    ds = _upload(client, _external_csv_bytes())
    compat = client.get(f"/datasets/{ds}/external-compatibility").json()
    assert compat["scoring_allowed"] is True
    lock_dir = external_predictions_dir(ds, settings)
    lock_dir.mkdir(parents=True, exist_ok=True)
    (lock_dir / ".batch.lock").write_text(ds, encoding="utf-8")
    (lock_dir / "prediction_metadata.json").write_text(
        json.dumps({"status": "running", "dataset_id": ds}),
        encoding="utf-8",
    )
    r = client.post(f"/datasets/{ds}/external-predictions")
    assert r.status_code == 409


def test_full_scan_more_than_400_rows(batch_client):
    client, _, _ = batch_client
    base = synthetic_external_payload()
    rows = [{**base, "amt": float(i + 1)} for i in range(450)]
    ds = _upload(client, _external_csv_bytes(rows))
    compat = client.get(f"/datasets/{ds}/external-compatibility").json()
    assert compat["scan_complete"] is True
    assert compat["total_rows"] == 450
    assert compat["valid_rows"] == 450
    assert compat["scoring_allowed"] is True
    r = client.post(f"/datasets/{ds}/external-predictions", params={"chunk_size": 50})
    assert r.status_code == 201
    batch = r.json()["batch"]
    assert batch["total_rows"] == 450
    assert batch["processed_rows"] == 450
    assert batch["rows_skipped_invalid"] == 0
    assert batch["processed_rows"] == batch["fraud_predictions"] + batch["non_fraud_predictions"]
    assert sum(batch["risk_level_distribution"].values()) == 450
    assert batch["coverage"] == "full"


def test_invalid_row_after_line_400(batch_client):
    client, settings, _ = batch_client
    base = synthetic_external_payload()
    rows = [{**base, "amt": 10.0} for _ in range(400)]
    rows.append({**base, "amt": -1.0})
    rows.append({**base, "amt": 11.0})
    ds = _upload(client, _external_csv_bytes(rows))
    compat = client.get(f"/datasets/{ds}/external-compatibility").json()
    assert compat["scoring_allowed"] is True
    assert compat["invalid_rows"] == 1
    assert compat["valid_rows"] == 401
    assert REASON_NEGATIVE_AMT in compat["skip_reason_counts"]
    r = client.post(f"/datasets/{ds}/external-predictions")
    assert r.status_code == 201
    batch = r.json()["batch"]
    assert batch["total_rows"] == batch["processed_rows"] + batch["rows_skipped_invalid"]
    assert batch["rows_skipped_invalid"] == 1
    assert batch["processed_rows"] == 401
    assert batch["coverage"] == "valid_rows_only"
    meta = json.loads(
        (external_predictions_dir(ds, settings) / "prediction_metadata.json").read_text(encoding="utf-8")
    )
    assert "dob" not in json.dumps(meta)
    pred_text = (external_predictions_dir(ds, settings) / PREDICTIONS_CSV).read_text(encoding="utf-8")
    assert "merchant" not in pred_text
    assert "lat" not in pred_text


def test_multiple_error_types_same_csv(batch_client):
    client, _, _ = batch_client
    good = synthetic_external_payload()
    rows = [
        good,
        {**good, "amt": -3},
        {**good, "dob": "not-a-date"},
        {**good, "lat": 999},
        {**good, "merchant": ""},
    ]
    ds = _upload(client, _external_csv_bytes(rows))
    compat = client.get(f"/datasets/{ds}/external-compatibility").json()
    assert compat["status"] == "COMPATIBLE_WITH_INVALID_ROWS"
    assert compat["valid_rows"] == 1
    assert compat["invalid_rows"] == 4
    assert len(compat["skip_reason_counts"]) >= 3
    r = client.post(f"/datasets/{ds}/external-predictions")
    assert r.status_code == 201
    assert r.json()["batch"]["processed_rows"] == 1


def test_entirely_invalid_dataset(batch_client):
    client, _, _ = batch_client
    bad = {**synthetic_external_payload(), "amt": -1}
    ds = _upload(client, _external_csv_bytes([bad, {**bad, "amt": -2}]))
    compat = client.get(f"/datasets/{ds}/external-compatibility").json()
    assert compat["scoring_allowed"] is False
    assert compat["valid_rows"] == 0
    r = client.post(f"/datasets/{ds}/external-predictions")
    assert r.status_code == 422


def test_ulb_validation_does_not_gate_external(batch_client):
    client, _, _ = batch_client
    ds = _upload(client, _external_csv_bytes())
    d3 = client.post(f"/datasets/{ds}/validate")
    assert d3.status_code == 200
    ulb_ok = bool((d3.json().get("compatibility") or {}).get("scoring_allowed"))
    ext = client.get(f"/datasets/{ds}/external-compatibility").json()
    assert ext["scoring_allowed"] is True
    # External CSV is not the ULB PCA contract — D3 must not unlock/block External.
    assert ulb_ok is False
    scored = client.post(f"/datasets/{ds}/external-predictions")
    assert scored.status_code == 201

    ulb_ds = _upload(client, _csv_bytes())
    d3_ulb = client.post(f"/datasets/{ulb_ds}/validate")
    assert d3_ulb.status_code == 200
    ext_ulb = client.get(f"/datasets/{ulb_ds}/external-compatibility").json()
    assert ext_ulb["scoring_allowed"] is False
    blocked = client.post(f"/datasets/{ulb_ds}/external-predictions")
    assert blocked.status_code == 422


def test_chunk_failure_releases_lock_and_drops_partial(tmp_path, real_external_engine):
    settings = _settings(tmp_path)
    from src.data.imports import store_csv_upload

    rows = [synthetic_external_payload() for _ in range(8)]
    csv_path = tmp_path / "fail.csv"
    csv_path.write_bytes(_external_csv_bytes(rows))
    meta = store_csv_upload(
        source_path=csv_path,
        file_size=csv_path.stat().st_size,
        sha256=file_sha256(csv_path),
        filename="fail.csv",
        content_type="text/csv",
        settings=settings,
    )
    ds = meta["dataset_id"]
    n = {"i": 0}
    original = real_external_engine.predict

    def boom(txn):
        n["i"] += 1
        if n["i"] > 2:
            raise RuntimeError("synthetic chunk failure")
        return original(txn)

    with patch.object(real_external_engine, "predict", side_effect=boom):
        with pytest.raises(ExternalBatchStorageError):
            run_external_batch_prediction(ds, real_external_engine, settings, chunk_size=2)

    pred_dir = external_predictions_dir(ds, settings)
    assert not (pred_dir / PREDICTIONS_CSV).exists()
    assert not (pred_dir / "predictions.csv.tmp").exists()
    assert not (pred_dir / BATCH_LOCK_FILE).exists()
    stored = json.loads((pred_dir / "prediction_metadata.json").read_text(encoding="utf-8"))
    assert stored["status"] == "failed"
    assert stored["error_message"]
    blob = json.dumps(stored)
    assert "synthetic chunk failure" not in blob
    assert "1988-03-09" not in blob
    assert "Psychologist" not in blob


def _dead_pid() -> int:
    from src.external_fraud.file_lock import process_is_alive

    # pid<=0 is never a batch owner; also try a PID OpenProcess reports as absent.
    if process_is_alive(0) is False:
        return 0
    for pid in (1_000_000_007, 2_000_000_011):
        if process_is_alive(pid) is False:
            return pid
    pytest.skip("Cannot confirm a dead PID on this OS; orphan recovery is not claimed.")


def test_f01_live_process_lock_never_stolen(batch_client):
    import os

    client, settings, _ = batch_client
    ds = _upload(client, _external_csv_bytes())
    lock_dir = external_predictions_dir(ds, settings)
    lock_dir.mkdir(parents=True, exist_ok=True)
    (lock_dir / BATCH_LOCK_FILE).write_text(f"{ds}\npid={os.getpid()}\n", encoding="utf-8")
    (lock_dir / "prediction_metadata.json").write_text(
        json.dumps({"status": "running", "dataset_id": ds}),
        encoding="utf-8",
    )
    blocked = client.post(f"/datasets/{ds}/external-predictions")
    assert blocked.status_code == 409
    forced = client.post(f"/datasets/{ds}/external-predictions", params={"force": True})
    assert forced.status_code == 409
    assert (lock_dir / BATCH_LOCK_FILE).is_file()


def test_f01_orphan_lock_force_false_and_true(batch_client):
    client, settings, _ = batch_client
    ds = _upload(client, _external_csv_bytes())
    lock_dir = external_predictions_dir(ds, settings)
    lock_dir.mkdir(parents=True, exist_ok=True)
    dead = _dead_pid()
    (lock_dir / BATCH_LOCK_FILE).write_text(f"{ds}\npid={dead}\n", encoding="utf-8")
    (lock_dir / "prediction_metadata.json").write_text(
        json.dumps({"status": "running", "dataset_id": ds}),
        encoding="utf-8",
    )
    blocked = client.post(f"/datasets/{ds}/external-predictions")
    assert blocked.status_code == 409
    recovered = client.post(f"/datasets/{ds}/external-predictions", params={"force": True})
    assert recovered.status_code == 201, recovered.text
    assert recovered.json()["batch"]["status"] == "completed"
    assert not (lock_dir / BATCH_LOCK_FILE).is_file()