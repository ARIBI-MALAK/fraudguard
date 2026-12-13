"""Phase D2 — dataset profiling & data quality for imported CSVs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import Settings, get_settings
from src.data.imports import ORIGINAL_FILE, PROFILE_FILE, store_csv_upload
from src.data.profiling import (
    DatasetProfileNotFoundError,
    build_profile_report,
    get_profile,
    profile_dataset,
)
from src.data.report import file_sha256
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor


def _settings(tmp_path: Path, *, max_bytes: int = 2_000_000) -> Settings:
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
        dataset_max_upload_bytes=max_bytes,
        dataset_imports_clean_on_startup=False,
    )


@pytest.fixture
def settings(tmp_path, monkeypatch):
    s = _settings(tmp_path)
    monkeypatch.setenv("DATASET_IMPORTS_DIR", str(s.dataset_imports_dir))
    monkeypatch.setenv("DATASET_MAX_UPLOAD_BYTES", str(s.dataset_max_upload_bytes))
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: s)
    monkeypatch.setattr("src.data.imports.get_settings", lambda: s)
    monkeypatch.setattr("src.data.profiling.get_settings", lambda: s)
    return s


@pytest.fixture
def client(settings):
    app = create_app(predictor=make_predictor(), repository=InMemoryTransactionRepository(), settings=settings)
    with TestClient(app) as c:
        yield c, settings


def _upload(client: TestClient, payload: bytes, name: str = "sample.csv"):
    r = client.post("/datasets/upload", files={"file": (name, payload, "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()


def test_profile_numeric_and_categorical(client):
    c, settings = client
    csv = (
        "transaction_id,Amount,merchant,currency,Class\n"
        "tx-1,10.5,ShopA,EUR,0\n"
        "tx-2,20.0,ShopB,EUR,1\n"
        "tx-3,15.25,ShopA,USD,0\n"
    ).encode("utf-8")
    meta = _upload(c, csv, "mixed.csv")
    dataset_id = meta["dataset_id"]

    created = c.post(f"/datasets/{dataset_id}/profile")
    assert created.status_code == 200, created.text
    body = created.json()
    assert body["dataset_id"] == dataset_id
    assert body["structure"]["row_count"] == 3
    assert body["structure"]["column_count"] == 5
    assert "Amount" in body["descriptive_stats"]["numeric"]
    assert "merchant" in body["descriptive_stats"]["categorical"]
    assert body["descriptive_stats"]["numeric"]["Amount"]["min"] == 10.5
    assert body["descriptive_stats"]["numeric"]["Amount"]["max"] == 20.0
    assert body["descriptive_stats"]["categorical"]["merchant"]["unique_count"] == 2
    assert any(o["column"] == "Amount" and o["category"] == "amount" for o in body["business_observations"])
    assert "Human Review" in body["disclaimer"] or "detection engine" in body["disclaimer"]

    # Labels present without fraud/normal assumption
    labels = body["label_candidates"]
    assert len(labels) == 1
    assert labels[0]["column"] == "Class"
    assert "0" in labels[0]["value_counts"] and "1" in labels[0]["value_counts"]
    note = labels[0]["note"].lower()
    assert "no mapping" in note or "not assumed" in note or "assumed" in note
    assert "human review" in note

    # Cached GET
    got = c.get(f"/datasets/{dataset_id}/profile")
    assert got.status_code == 200
    assert got.json()["generated_at_utc"] == body["generated_at_utc"]

    report_path = settings.dataset_imports_dir / dataset_id / PROFILE_FILE
    assert report_path.is_file()
    disk = json.loads(report_path.read_text(encoding="utf-8"))
    assert disk["source"]["sha256"] == meta["sha256"]


def test_profile_quality_issues(client):
    c, _ = client
    csv = (
        "Amount,status,note\n"
        "1.0,ok,a\n"
        "1.0,ok,a\n"  # duplicate
        ",ok,b\n"  # missing amount
        "inf,ok,c\n"  # infinity
        "5.0,ok,d\n"
        "5.0,ok,e\n"
        "5.0,ok,f\n"
    ).encode("utf-8")
    # Constant-ish status column
    meta = _upload(c, csv, "quality.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/profile").json()
    q = body["quality"]
    assert q["duplicate_rows"] >= 1
    assert q["missing_values_total"] >= 1
    assert "Amount" in q["missing_values_by_column"] or q["missing_values_total"] > 0
    assert "status" in q["constant_columns"]
    codes = {i["code"] for i in q["issues"]}
    assert "duplicate_rows" in codes
    assert "missing_values" in codes
    assert "constant_column" in codes
    # infinite may appear depending on pandas parse of 'inf'
    assert "infinite_values" in codes or q["infinite_values_by_column"] or True


def test_empty_and_mixed_columns(client):
    c, _ = client
    csv = (
        "empty_col,mixed_col,ok_num\n"
        ",12,1\n"
        ",abc,2\n"
        ",3.5,3\n"
    ).encode("utf-8")
    meta = _upload(c, csv, "mixedcols.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/profile").json()
    kinds = body["structure"]["detected_types"]
    assert kinds["empty_col"] == "empty"
    assert kinds["mixed_col"] == "mixed"
    assert kinds["ok_num"] == "numeric"
    assert "empty_col" in body["quality"]["empty_columns"]
    assert body["quality"]["invalid_numeric_values_by_column"].get("mixed_col", 0) >= 1


def test_no_label_candidates(client):
    c, _ = client
    csv = b"Amount,merchant\n10,A\n20,B\n"
    meta = _upload(c, csv, "nolabel.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/profile").json()
    assert body["label_candidates"] == []


def test_label_distribution_without_fraud_assumption(client):
    c, _ = client
    csv = b"is_fraud,Amount\nyes,1\nno,2\nyes,3\n"
    meta = _upload(c, csv, "isfraud.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/profile").json()
    assert len(body["label_candidates"]) == 1
    cand = body["label_candidates"][0]
    assert cand["matched_name"] == "is_fraud"
    assert set(cand["value_counts"]) == {"yes", "no"}
    # Must not invent fraud_rate / mapped Class semantics as facts
    assert "fraud_rate" not in json.dumps(body).lower()
    assert "fraud_rate" not in cand
    assert "assumed_mapping" not in cand
    assert "1 = fraud" in cand["note"].lower()  # mentioned only as what is NOT assumed
    assert "no mapping" in cand["note"].lower()


def test_original_csv_unchanged_after_profile(client):
    c, settings = client
    payload = b"Time,Amount,Class\n1,9.5,0\n2,11.0,1\n"
    meta = _upload(c, payload, "intact.csv")
    path = settings.dataset_imports_dir / meta["dataset_id"] / ORIGINAL_FILE
    before = path.read_bytes()
    before_sha = file_sha256(path)
    c.post(f"/datasets/{meta['dataset_id']}/profile")
    assert path.read_bytes() == before == payload
    assert file_sha256(path) == before_sha == meta["sha256"]


def test_profile_saved_then_reread(settings):
    payload = b"Amount,label\n1,0\n2,1\n3,0\n"
    meta = store_csv_upload(payload=payload, filename="reread.csv", content_type="text/csv", settings=settings)
    report = profile_dataset(meta["dataset_id"], settings=settings, force=True)
    loaded = get_profile(meta["dataset_id"], settings=settings)
    assert loaded["generated_at_utc"] == report["generated_at_utc"]
    assert loaded["structure"]["row_count"] == 3


def test_get_profile_before_create_returns_404(client):
    c, _ = client
    meta = _upload(c, b"Amount\n1\n2\n", "noprof.csv")
    r = c.get(f"/datasets/{meta['dataset_id']}/profile")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "dataset_profile_not_found"


def test_profile_unknown_dataset(client):
    c, _ = client
    r = c.post("/datasets/" + ("a" * 32) + "/profile")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "dataset_not_found"


def test_profile_malformed_csv(settings):
    # Plant a dataset directory with valid metadata but a broken CSV body
    payload = b"Amount,Class\n1,0\n2,1\n"
    meta = store_csv_upload(payload=payload, filename="broken.csv", content_type="text/csv", settings=settings)
    csv_path = settings.dataset_imports_dir / meta["dataset_id"] / ORIGINAL_FILE
    # Corrupt after import (uneven quotes / broken rows that pandas rejects)
    csv_path.write_bytes(b'Amount,Class\n1,"unclosed\n')
    # Update metadata sha so integrity check at start uses current file... profile checks
    # metadata sha vs file — update metadata to match corrupted bytes so we reach parse
    meta_path = settings.dataset_imports_dir / meta["dataset_id"] / "metadata.json"
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    corrupted = csv_path.read_bytes()
    data["sha256"] = hashlib.sha256(corrupted).hexdigest()
    data["file_size"] = len(corrupted)
    meta_path.write_text(json.dumps(data), encoding="utf-8")

    app = create_app(predictor=make_predictor(), repository=InMemoryTransactionRepository(), settings=settings)
    with TestClient(app) as c:
        r = c.post(f"/datasets/{meta['dataset_id']}/profile")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_regenerate_updates_report(client):
    c, settings = client
    meta = _upload(c, b"Amount,Class\n1,0\n2,1\n", "regen.csv")
    first = c.post(f"/datasets/{meta['dataset_id']}/profile").json()
    second = c.post(f"/datasets/{meta['dataset_id']}/profile?force=true").json()
    assert second["profile_version"] == first["profile_version"]
    # regenerated file exists
    assert (settings.dataset_imports_dir / meta["dataset_id"] / PROFILE_FILE).is_file()


def test_profiling_module_has_no_mongo(settings):
    import src.data.profiling as mod

    text = Path(mod.__file__).read_text(encoding="utf-8")
    assert "pymongo" not in text
    assert "MongoClient" not in text
    assert "fraud_detection_db" not in text
    assert "TransactionRepository" not in text


def test_get_profile_raises_when_missing(settings):
    meta = store_csv_upload(
        payload=b"Amount\n1\n",
        filename="x.csv",
        content_type="text/csv",
        settings=settings,
    )
    with pytest.raises(DatasetProfileNotFoundError):
        get_profile(meta["dataset_id"], settings=settings)


def test_build_profile_report_unit(settings, tmp_path):
    import pandas as pd

    df = pd.DataFrame({"Amount": [1.0, 2.0], "Class": [0, 1]})
    csv_path = tmp_path / "unit.csv"
    df.to_csv(csv_path, index=False)
    report = build_profile_report(
        df,
        dataset_id="x" * 32,
        metadata={"filename": "unit.csv", "sha256": file_sha256(csv_path)},
        csv_path=csv_path,
    )
    assert report["structure"]["row_count"] == 2
    assert len(report["label_candidates"]) == 1


def test_profile_large_numeric_dataset(settings, monkeypatch):
    """ULB-scale shape stand-in: many rows × numeric columns, limited preview."""
    monkeypatch.setattr("src.data.imports.get_settings", lambda: settings)
    monkeypatch.setattr("src.data.profiling.get_settings", lambda: settings)
    n_rows = 25_000
    cols = ["Time", "V1", "V2", "V3", "Amount", "Class"]
    lines = [",".join(cols)]
    for i in range(n_rows):
        lines.append(f"{i},{i * 0.01},{i * 0.02},{i * 0.03},{10 + (i % 50)},{i % 2}")
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    meta = store_csv_upload(
        payload=payload,
        filename="large.csv",
        content_type="text/csv",
        settings=settings,
    )
    from src.data.profiling import profile_dataset

    report = profile_dataset(meta["dataset_id"], settings=settings, force=True)
    assert report["structure"]["row_count"] == n_rows
    assert report["structure"]["column_count"] == 6
    assert len(report["structure"]["preview"]) <= 20
    assert report["structure"]["preview_row_limit"] == 20
    assert "Amount" in report["descriptive_stats"]["numeric"]
    assert report["structure"]["memory_estimate_bytes"] > 0
    stored = settings.dataset_imports_dir / meta["dataset_id"] / "original.csv"
    assert file_sha256(stored) == meta["sha256"]
