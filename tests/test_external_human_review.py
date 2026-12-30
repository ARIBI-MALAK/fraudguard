"""D6 — External human review (file store, isolated from Mongo ULB reviews)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import Settings, get_settings
from src.data.imports import store_csv_upload
from src.data.report import file_sha256
from src.external_fraud.batch_inference import (
    PREDICTION_METADATA,
    PREDICTIONS_CSV,
    external_predictions_dir,
)
from src.external_fraud.constants import DEFAULT_MODEL_BUNDLE, DEFAULT_PREPROCESSOR_ARTIFACT, RAW_INFERENCE_COLUMNS
from src.external_fraud.human_review import REVIEW_DIR, REVIEW_FILE, review_dir
from src.external_fraud.inference import ExternalFraudInferenceEngine
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor, payload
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


def _write_original(rows: list[dict]) -> bytes:
    fields = list(RAW_INFERENCE_COLUMNS)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: row[c] for c in RAW_INFERENCE_COLUMNS})
    return buf.getvalue().encode("utf-8")


def _plant_completed(tmp_path: Path, settings: Settings, rows: list[dict], predictions: list[dict]) -> str:
    csv_path = tmp_path / f"rev-{len(rows)}.csv"
    csv_path.write_bytes(_write_original(rows))
    meta = store_csv_upload(
        source_path=csv_path,
        file_size=csv_path.stat().st_size,
        sha256=file_sha256(csv_path),
        filename=csv_path.name,
        content_type="text/csv",
        settings=settings,
    )
    ds = meta["dataset_id"]
    pred_dir = external_predictions_dir(ds, settings)
    pred_dir.mkdir(parents=True, exist_ok=True)
    with (pred_dir / PREDICTIONS_CSV).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_index", "prediction", "risk_score", "risk_level"])
        writer.writeheader()
        for p in predictions:
            writer.writerow(p)
    (pred_dir / PREDICTION_METADATA).write_text(
        json.dumps(
            {
                "dataset_id": ds,
                "status": "completed",
                "total_rows": len(rows),
                "processed_rows": len(predictions),
                "rows_skipped_invalid": 0,
                "fraud_predictions": sum(1 for p in predictions if p["prediction"] == "FRAUD"),
                "non_fraud_predictions": sum(1 for p in predictions if p["prediction"] != "FRAUD"),
                "coverage": "full",
                "engine": "external_business_fraud",
                "threshold": 0.9145247042179108,
            }
        ),
        encoding="utf-8",
    )
    return ds


@pytest.fixture
def review_client(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    monkeypatch.setenv("DATASET_IMPORTS_DIR", str(settings.dataset_imports_dir))
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: settings)
    monkeypatch.setattr("api.routes.dataset_external_predictions.get_settings", lambda: settings)
    monkeypatch.setattr("api.routes.dataset_external_reviews.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.imports.get_settings", lambda: settings)
    engine = None
    if Path(DEFAULT_MODEL_BUNDLE).is_file() and Path(DEFAULT_PREPROCESSOR_ARTIFACT).is_file():
        engine = ExternalFraudInferenceEngine.load_default()
    app = create_app(
        predictor=make_predictor(),
        repository=InMemoryTransactionRepository(),
        external_engine=engine,
        settings=settings,
    )
    with TestClient(app) as c:
        yield c, settings, tmp_path


def _base_row(**over) -> dict:
    row = synthetic_external_payload()
    row.update(over)
    return row


def test_queue_includes_fraud_and_high_risk(review_client):
    client, settings, tmp_path = review_client
    rows = [
        _base_row(amt=1, merchant="m1"),
        _base_row(amt=2, merchant="m2"),
        _base_row(amt=3, merchant="m3"),
    ]
    preds = [
        {"row_index": 0, "prediction": "FRAUD", "risk_score": 90, "risk_level": "CRITICAL"},
        {"row_index": 1, "prediction": "NON_FRAUD", "risk_score": 80, "risk_level": "HIGH"},
        {"row_index": 2, "prediction": "NON_FRAUD", "risk_score": 10, "risk_level": "LOW"},
    ]
    ds = _plant_completed(tmp_path, settings, rows, preds)
    r = client.get(f"/datasets/{ds}/external-human-reviews")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"]["queue_total"] == 2
    assert body["summary"]["pending_review"] == 2
    indexes = {item["row_index"] for item in body["items"]}
    assert indexes == {0, 1}
    assert all(item.get("trans_date") for item in body["items"])


def test_final_decision_requires_comment_and_persists(review_client):
    client, settings, tmp_path = review_client
    rows = [_base_row(amt=11, merchant="shop")]
    preds = [{"row_index": 0, "prediction": "FRAUD", "risk_score": 92, "risk_level": "CRITICAL"}]
    ds = _plant_completed(tmp_path, settings, rows, preds)

    bad = client.post(
        f"/datasets/{ds}/external-human-reviews",
        json={"row_index": 0, "status": "CONFIRMED_FRAUD", "comment": "no"},
    )
    assert bad.status_code == 422

    ok = client.post(
        f"/datasets/{ds}/external-human-reviews",
        json={
            "row_index": 0,
            "status": "CONFIRMED_FRAUD",
            "comment": "Fraude confirmée après appel client.",
            "reviewer_id": "analyst-a",
            "expected_version": 0,
        },
    )
    assert ok.status_code == 201, ok.text
    path = review_dir(ds, settings) / REVIEW_FILE
    assert path.is_file()
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["decisions"]["0"]["status"] == "CONFIRMED_FRAUD"
    assert REVIEW_DIR in str(path)

    again = client.get(f"/datasets/{ds}/external-human-reviews", params={"status": "CONFIRMED_FRAUD"})
    assert again.status_code == 200
    assert again.json()["summary"]["confirmed_fraud"] == 1
    assert again.json()["items"][0]["comment"].startswith("Fraude confirmée")


def test_isolation_between_datasets(review_client):
    client, settings, tmp_path = review_client
    preds = [{"row_index": 0, "prediction": "FRAUD", "risk_score": 88, "risk_level": "CRITICAL"}]
    ds1 = _plant_completed(tmp_path, settings, [_base_row(amt=5.01)], preds)
    ds2 = _plant_completed(tmp_path, settings, [_base_row(amt=5.02)], preds)
    client.post(
        f"/datasets/{ds1}/external-human-reviews",
        json={"row_index": 0, "status": "FALSE_POSITIVE", "comment": "Client légitime connu."},
    )
    a = client.get(f"/datasets/{ds1}/external-human-reviews").json()
    b = client.get(f"/datasets/{ds2}/external-human-reviews").json()
    assert a["summary"]["false_positive"] == 1
    assert b["summary"]["pending_review"] == 1
    assert a["summary"]["false_positive"] != b["summary"]["false_positive"]


def test_ulb_predict_and_mongo_untouched(review_client):
    client, _, _ = review_client
    before = client.get("/stats/operational").json()["total_received"]
    r = client.post("/predict", json=payload())
    assert r.status_code in {200, 201, 422}
    # ULB path may store; External review path must not be involved
    ext = client.post("/external-fraud/predict", json=synthetic_external_payload())
    assert ext.status_code in {200, 503}
    # Creating External review endpoints without a dataset must 404, not write ULB reviews
    missing = client.get(f"/datasets/{'a' * 32}/external-human-reviews")
    assert missing.status_code == 404
    after_ops = client.get("/stats/operational").json()["total_received"]
    # At most +1 from the ULB /predict above (if accepted); External review did not inflate silently
    assert after_ops - before <= 1
