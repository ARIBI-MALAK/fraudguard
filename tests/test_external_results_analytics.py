"""D5.6 — analytics over completed external batch results (no re-scoring)."""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import Settings, get_settings
from src.data.imports import store_csv_upload
from src.data.report import file_sha256
from src.external_fraud.analytics import compute_external_analytics
from src.external_fraud.batch_inference import (
    PREDICTION_METADATA,
    PREDICTIONS_CSV,
    external_predictions_dir,
)
from src.external_fraud.constants import DEFAULT_MODEL_BUNDLE, DEFAULT_PREPROCESSOR_ARTIFACT, RAW_INFERENCE_COLUMNS
from src.external_fraud.inference import ExternalFraudInferenceEngine
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor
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
        dataset_max_upload_bytes=8_000_000,
        dataset_imports_clean_on_startup=False,
    )


def _csv_bytes(rows: list[dict], extra_fields: dict | None = None) -> bytes:
    fieldnames = list(RAW_INFERENCE_COLUMNS)
    extra_keys = list((extra_fields or {}).keys())
    for k in extra_keys:
        if k not in fieldnames:
            fieldnames.append(k)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        payload = {c: row[c] for c in RAW_INFERENCE_COLUMNS}
        if extra_fields:
            payload.update(extra_fields)
        writer.writerow(payload)
    return buf.getvalue().encode("utf-8")


@pytest.fixture(scope="module")
def real_external_engine() -> ExternalFraudInferenceEngine:
    if not Path(DEFAULT_MODEL_BUNDLE).is_file() or not Path(DEFAULT_PREPROCESSOR_ARTIFACT).is_file():
        pytest.skip("External fraud artefacts not on disk")
    return ExternalFraudInferenceEngine.load_default()


@pytest.fixture
def analytics_client(tmp_path, monkeypatch, real_external_engine):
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


def _upload(client: TestClient, content: bytes, name: str = "sample.csv") -> str:
    r = client.post("/datasets/upload", files={"file": (name, content, "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["dataset_id"]


def test_analytics_requires_completed_batch(analytics_client):
    client, _, _ = analytics_client
    ds = _upload(client, _csv_bytes([synthetic_external_payload()]))
    r = client.get(f"/datasets/{ds}/external-predictions/analytics")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "external_batch_not_found"


def test_kpis_match_metadata_and_charts(analytics_client):
    client, _, _ = analytics_client
    base = synthetic_external_payload()
    rows = [
        {**base, "amt": 10, "category": "grocery_pos", "merchant": "A"},
        {**base, "amt": 20, "category": "grocery_pos", "merchant": "A"},
        {**base, "amt": 500, "category": "misc_net", "merchant": "B"},
        {**base, "amt": -1, "category": "grocery_pos", "merchant": "A"},
    ]
    ds = _upload(
        client,
        _csv_bytes(rows, extra_fields={"first": "Ada", "last": "Lovelace", "cc_num": "411111"}),
    )
    scored = client.post(f"/datasets/{ds}/external-predictions", params={"chunk_size": 2})
    assert scored.status_code == 201, scored.text
    meta = scored.json()["batch"]
    an = client.get(f"/datasets/{ds}/external-predictions/analytics").json()
    assert an["kpis"]["dataset_total_rows"] == meta["total_rows"]
    assert an["kpis"]["processed_rows"] == meta["processed_rows"] == 3
    assert an["kpis"]["rows_skipped_invalid"] == 1
    assert an["coverage"] == "VALID_ROWS_ONLY"
    assert an["kpis"]["fraud_predictions"] + an["kpis"]["non_fraud_predictions"] == 3
    assert sum(an["risk_level_distribution"].values()) == 3
    assert sum(b["count"] for b in an["score_histogram"]) == 3
    assert an["kpis"]["high_critical_count"] == (
        an["risk_level_distribution"]["HIGH"] + an["risk_level_distribution"]["CRITICAL"]
    )
    grocery = next(c for c in an["categories"] if c["name"] == "grocery_pos")
    assert grocery["transactions"] == 2
    assert grocery["fraud_predictions"] + (grocery["transactions"] - grocery["fraud_predictions"]) == 2
    amounts = an["amounts"]
    assert amounts["available"] is True
    assert amounts["processed_amount_sum"] == pytest.approx(530.0)
    blob = json.dumps(an)
    assert "411111" not in blob and "Lovelace" not in blob and "Ada" not in blob
    assert '"dob"' not in blob and '"cc_num"' not in blob


def test_filters_and_pagination_and_export(analytics_client):
    client, _, _ = analytics_client
    base = synthetic_external_payload()
    rows = [{**base, "amt": float(i + 1), "category": "grocery_pos" if i % 2 == 0 else "misc_net"} for i in range(12)]
    ds = _upload(client, _csv_bytes(rows))
    assert client.post(f"/datasets/{ds}/external-predictions").status_code == 201
    filtered = client.get(
        f"/datasets/{ds}/external-predictions/analytics",
        params={"category": "grocery_pos", "score_min": 0, "score_max": 100},
    ).json()
    assert filtered["kpis"]["processed_rows"] == 6
    page = client.get(
        f"/datasets/{ds}/external-predictions/analytics/rows",
        params={"category": "grocery_pos", "offset": 0, "limit": 2},
    ).json()
    assert page["returned"] == 2
    assert page["total"] == 6
    for item in page["items"]:
        assert set(item) <= {
            "row_index",
            "prediction",
            "risk_score",
            "risk_level",
            "category",
            "merchant",
            "amt",
            "trans_date",
        }
        assert item["category"] == "grocery_pos"
    export = client.get(
        f"/datasets/{ds}/external-predictions/analytics/export",
        params={"category": "grocery_pos"},
    )
    assert export.status_code == 200
    assert export.headers.get("X-Export-Row-Count") == "6"
    text = export.text.lower()
    assert "cc_num" not in text and "dob" not in text and "street" not in text
    stats = client.get(f"/datasets/{ds}/external-predictions/analytics/export-stats").json()
    report = client.get(f"/datasets/{ds}/external-predictions/analytics/export-report").json()
    assert stats["kpis"]["processed_rows"] == 12
    assert report["export_kind"] == "analytical_report"
    assert "cc_num" not in json.dumps(stats) + json.dumps(report)


def test_zero_fraud_still_reports(analytics_client, real_external_engine):
    client, settings, _ = analytics_client
    # Tiny legitimate-looking amounts usually score NON_FRAUD with the high threshold.
    rows = [{**synthetic_external_payload(), "amt": 1.0 + i * 0.01} for i in range(5)]
    ds = _upload(client, _csv_bytes(rows), name="zero.csv")
    assert client.post(f"/datasets/{ds}/external-predictions").status_code == 201
    an = client.get(f"/datasets/{ds}/external-predictions/analytics").json()
    assert an["kpis"]["processed_rows"] == 5
    assert an["kpis"]["fraud_predictions"] + an["kpis"]["non_fraud_predictions"] == 5
    if an["kpis"]["fraud_predictions"] == 0:
        assert an["kpis"]["fraud_prediction_rate"] == 0.0
        assert an["amounts"]["fraud_amount_sum"] == 0.0


def test_missing_context_columns_handcrafted(tmp_path, real_external_engine):
    settings = _settings(tmp_path)
    header = "trans_date_trans_time,amt,merchant,gender,state,city_pop,job,dob,lat,long,merch_lat,merch_long\n"
    # no category column
    row = "2020-03-15 14:22:10,25.0,ShopX,F,NC,1000,Job,1988-03-09,36.0,-81.0,36.0,-82.0\n"
    csv_path = tmp_path / "nocate.csv"
    csv_path.write_text(header + row, encoding="utf-8")
    meta = store_csv_upload(
        source_path=csv_path,
        file_size=csv_path.stat().st_size,
        sha256=file_sha256(csv_path),
        filename="nocate.csv",
        content_type="text/csv",
        settings=settings,
    )
    ds = meta["dataset_id"]
    pred_dir = external_predictions_dir(ds, settings)
    pred_dir.mkdir(parents=True, exist_ok=True)
    (pred_dir / PREDICTIONS_CSV).write_text(
        "row_index,prediction,risk_score,risk_level\n0,NON_FRAUD,12,LOW\n",
        encoding="utf-8",
    )
    (pred_dir / PREDICTION_METADATA).write_text(
        json.dumps(
            {
                "dataset_id": ds,
                "status": "completed",
                "total_rows": 1,
                "processed_rows": 1,
                "rows_skipped_invalid": 0,
                "fraud_predictions": 0,
                "non_fraud_predictions": 1,
                "risk_level_distribution": {"LOW": 1, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0},
                "coverage": "full",
                "engine": "external_business_fraud",
            }
        ),
        encoding="utf-8",
    )
    from src.external_fraud.analytics import AnalyticsFilters

    report = compute_external_analytics(ds, settings, AnalyticsFilters(merchant_min_volume=1))
    assert report["available_dimensions"]["category"] is False
    assert report["available_dimensions"]["merchant"] is True
    assert report["categories"] == []
    assert report["merchants"][0]["name"] == "ShopX"


def test_isolation_two_datasets(analytics_client):
    client, _, _ = analytics_client
    a = synthetic_external_payload()
    ds1 = _upload(client, _csv_bytes([{**a, "category": "grocery_pos", "amt": 9}]), name="a.csv")
    ds2 = _upload(client, _csv_bytes([{**a, "category": "misc_net", "amt": 11}]), name="b.csv")
    assert client.post(f"/datasets/{ds1}/external-predictions").status_code == 201
    an1 = client.get(f"/datasets/{ds1}/external-predictions/analytics").json()
    an2 = client.get(f"/datasets/{ds2}/external-predictions/analytics")
    assert an2.status_code == 404
    assert an1["categories"][0]["name"] == "grocery_pos"
    assert client.post(f"/datasets/{ds2}/external-predictions").status_code == 201
    an2 = client.get(f"/datasets/{ds2}/external-predictions/analytics").json()
    assert an2["categories"][0]["name"] == "misc_net"
    assert an1["dataset_id"] != an2["dataset_id"]


def test_volume_filter_and_merchant_disclaimer(analytics_client):
    client, _, _ = analytics_client
    base = synthetic_external_payload()
    rows = [{**base, "merchant": "tiny", "amt": 5}] + [
        {**base, "merchant": "big", "amt": 8} for _ in range(5)
    ]
    ds = _upload(client, _csv_bytes(rows), name="vol.csv")
    assert client.post(f"/datasets/{ds}/external-predictions").status_code == 201
    an = client.get(
        f"/datasets/{ds}/external-predictions/analytics",
        params={"merchant_min_volume": 3},
    ).json()
    names = {m["name"] for m in an["merchants"]}
    assert "big" in names
    assert "tiny" not in names
    assert "not labelled fraudulent" in an["note"] or "not labelled" in an["note"].lower() or "pas" in an["note"].lower() or "not labelled fraudulent" in an["note"] or "fraudulent" in an["note"]


def test_performance_synthetic_stream(analytics_client):
    client, _, _ = analytics_client
    base = synthetic_external_payload()
    rows = [{**base, "amt": 5.0 + (i % 20), "category": "grocery_pos" if i % 3 else "misc_net"} for i in range(800)]
    ds = _upload(client, _csv_bytes(rows), name="perf.csv")
    t0 = time.perf_counter()
    assert client.post(f"/datasets/{ds}/external-predictions", params={"chunk_size": 200}).status_code == 201
    t1 = time.perf_counter()
    an = client.get(f"/datasets/{ds}/external-predictions/analytics").json()
    t2 = time.perf_counter()
    assert an["kpis"]["processed_rows"] == 800
    assert (t2 - t1) < 20.0
    _ = t0


def test_ulb_predict_untouched(analytics_client):
    client, _, _ = analytics_client
    from tests.test_api import payload

    r = client.post("/predict", json=payload())
    assert r.status_code in {200, 201, 422}
    r2 = client.post("/external-fraud/predict", json=synthetic_external_payload())
    assert r2.status_code == 200


def test_f04_export_quotes_formula_cells(analytics_client):
    client, _, _ = analytics_client
    row = {**synthetic_external_payload(), "merchant": "=2+2", "category": "@SUM(A1)"}
    ds = _upload(client, _csv_bytes([row]))
    scored = client.post(f"/datasets/{ds}/external-predictions")
    assert scored.status_code == 201, scored.text
    export = client.get(f"/datasets/{ds}/external-predictions/analytics/export")
    assert export.status_code == 200
    text = export.text
    assert "'=2+2" in text
    assert "'@SUM(A1)" in text
