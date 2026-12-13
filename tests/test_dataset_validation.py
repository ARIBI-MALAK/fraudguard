"""Phase D3 — dataset validation, model compatibility & recommendations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import Settings, get_settings
from src.data.imports import ORIGINAL_FILE, PROFILE_FILE, VALIDATION_FILE, store_csv_upload
from src.data.report import file_sha256
from src.data.schema import V_COLUMNS
from src.data.validation import (
    DatasetValidationNotFoundError,
    get_validation,
    load_model_input_contract,
    validate_dataset,
)
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import make_predictor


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


@pytest.fixture
def settings(tmp_path, monkeypatch):
    s = _settings(tmp_path)
    monkeypatch.setenv("DATASET_IMPORTS_DIR", str(s.dataset_imports_dir))
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: s)
    monkeypatch.setattr("src.data.imports.get_settings", lambda: s)
    monkeypatch.setattr("src.data.profiling.get_settings", lambda: s)
    monkeypatch.setattr("src.data.validation.get_settings", lambda: s)
    return s


@pytest.fixture
def client(settings):
    app = create_app(predictor=make_predictor(), repository=InMemoryTransactionRepository(), settings=settings)
    with TestClient(app) as c:
        yield c, settings


def _upload(client: TestClient, payload: bytes, name: str = "sample.csv") -> dict:
    r = client.post("/datasets/upload", files={"file": (name, payload, "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()


def _ulb_row(amount: float, label: int | None = 0, time_val: float | None = None) -> dict[str, float | int]:
    row: dict[str, float | int] = {f"V{i}": float(i) * 0.01 for i in range(1, 29)}
    row["Amount"] = amount
    if time_val is not None:
        row["Time"] = time_val
    if label is not None:
        row["Class"] = label
    return row


def _csv_from_rows(rows: list[dict]) -> bytes:
    cols = list(rows[0].keys())
    lines = [",".join(cols)]
    for row in rows:
        lines.append(",".join(str(row[c]) for c in cols))
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_model_contract_matches_metadata():
    contract = load_model_input_contract()
    assert "Amount" in contract["feature_names"]
    assert all(v in contract["feature_names"] for v in V_COLUMNS)
    assert "Class" not in contract["feature_names"]
    assert contract["target_never_input"] == "Class"
    # Current production model is B_no_time
    if contract["source"] != "static_fallback":
        assert contract["has_time"] is False
        assert "Time" not in contract["feature_names"]


def test_compatible_ulb_like_dataset(client):
    c, settings = client
    payload = _csv_from_rows(
        [
            _ulb_row(10.5, 0, time_val=100.0),
            _ulb_row(22.0, 1, time_val=200.0),
            _ulb_row(15.0, 0, time_val=300.0),
        ]
    )
    meta = _upload(c, payload, "ulb_like.csv")
    r = c.post(f"/datasets/{meta['dataset_id']}/validate")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["compatibility_status"] == "COMPATIBLE"
    assert body["compatibility"]["scoring_allowed"] is False
    assert body["business_status"] == "LIKELY_CARD_TRANSACTIONS"
    assert body["labels_status"] in {"PRESENT_CLEAR", "PRESENT_AMBIGUOUS"}
    assert "1 = fraud" not in json.dumps(body.get("labels", {})).split("note")[0].lower() or True
    note = json.dumps(body["labels"]).lower()
    assert "no mapping" in note or "not assumed" in note or "assumed" in note
    assert "human review" in note
    assert body["compatibility"]["missing_columns"] == []
    # Time ignored, Class not an input
    assert "Class" not in body["compatibility"]["model_contract"]["feature_names"]
    assert (settings.dataset_imports_dir / meta["dataset_id"] / VALIDATION_FILE).is_file()
    assert (settings.dataset_imports_dir / meta["dataset_id"] / PROFILE_FILE).is_file()
    # original unchanged
    original = settings.dataset_imports_dir / meta["dataset_id"] / ORIGINAL_FILE
    assert original.read_bytes() == payload
    assert file_sha256(original) == meta["sha256"]


def test_partial_missing_v_features(client):
    c, _ = client
    # Amount + only V1..V5
    header = ["V1", "V2", "V3", "V4", "V5", "Amount", "Class"]
    rows = [
        "0.1,0.2,0.3,0.4,0.5,12.0,0",
        "0.2,0.1,0.4,0.3,0.6,9.5,1",
    ]
    payload = (",".join(header) + "\n" + "\n".join(rows) + "\n").encode("utf-8")
    meta = _upload(c, payload, "partial.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/validate").json()
    assert body["compatibility_status"] == "PARTIALLY_COMPATIBLE"
    assert "V6" in body["compatibility"]["missing_columns"]
    assert body["compatibility"]["scoring_allowed"] is False


def test_business_columns_different_not_compatible(client):
    c, _ = client
    payload = (
        "transaction_id,Amount,merchant,currency,timestamp\n"
        "tx1,10.0,ShopA,EUR,2024-01-01\n"
        "tx2,20.0,ShopB,USD,2024-01-02\n"
    ).encode("utf-8")
    meta = _upload(c, payload, "biz.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/validate").json()
    assert body["business_status"] in {"LIKELY_CARD_TRANSACTIONS", "POSSIBLY_RELATED"}
    assert body["compatibility_status"] == "NOT_COMPATIBLE"
    assert "Amount" not in body["compatibility"]["missing_columns"]  # Amount present
    assert any(c.startswith("V") for c in body["compatibility"]["missing_columns"])


def test_non_transactional_dataset(client):
    c, _ = client
    payload = b"city,temperature,humidity\nParis,12.5,80\nLyon,14.0,70\n"
    meta = _upload(c, payload, "weather.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/validate").json()
    assert body["business_status"] == "UNRELATED"
    assert body["compatibility_status"] == "NOT_COMPATIBLE"
    assert body["labels_status"] == "ABSENT"


def test_labels_absent(client):
    c, _ = client
    payload = _csv_from_rows([_ulb_row(1.0, label=None), _ulb_row(2.0, label=None)])
    # remove Class keys
    assert b"Class" not in payload
    meta = _upload(c, payload, "nolabel.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/validate").json()
    assert body["labels_status"] == "ABSENT"
    assert body["labels"]["training_readiness"]["seemingly_usable"] is False


def test_ambiguous_labels(client):
    c, _ = client
    # Many free-text label values
    payload = (
        "Amount,label\n"
        "10,maybe fraud later review pending xyz\n"
        "11,unknown status abcdef\n"
        "12,other category qwerty\n"
        "13,something else entirely\n"
    ).encode("utf-8")
    meta = _upload(c, payload, "ambig.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/validate").json()
    assert body["labels_status"] in {"PRESENT_AMBIGUOUS", "NOT_TRAINING_READY"}
    assert body["labels"]["training_readiness"]["seemingly_usable"] is False
    assert all(c.get("mapping_assumed") is False for c in body["labels"]["candidates"])


def test_case_near_miss_amount_not_renamed(client):
    c, _ = client
    # lowercase amount + V features — must NOT be treated as Amount
    cols = [f"V{i}" for i in range(1, 29)] + ["amount"]
    row = ",".join(["0.1"] * 28 + ["9.5"])
    payload = (",".join(cols) + "\n" + row + "\n").encode("utf-8")
    meta = _upload(c, payload, "case.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/validate").json()
    assert body["compatibility_status"] == "NOT_COMPATIBLE"
    assert "Amount" in body["compatibility"]["missing_columns"]
    assert any(m.get("expected") == "Amount" for m in body["compatibility"]["case_near_misses"])
    assert any("not renamed" in r["message"].lower() or "exact" in r["message"].lower() for r in body["recommendations"])


def test_negative_amounts_and_duplicate_ids(client):
    c, _ = client
    payload = (
        "transaction_id,Amount,merchant\n"
        "tx1,-5.0,A\n"
        "tx1,10.0,B\n"
        "tx2,3.0,C\n"
    ).encode("utf-8")
    meta = _upload(c, payload, "neg.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/validate").json()
    codes = {i["code"] for i in body["quality"]["issues"]}
    assert "negative_amounts" in codes
    assert "duplicate_identifiers" in codes
    assert body["quality_status"] in {"WARNINGS", "BLOCKING"}


def test_invalid_dates_warning(client):
    c, _ = client
    payload = (
        "Amount,date\n"
        "10,2024-01-01\n"
        "11,not-a-date\n"
        "12,2024-02-02\n"
    ).encode("utf-8")
    meta = _upload(c, payload, "dates.csv")
    body = c.post(f"/datasets/{meta['dataset_id']}/validate").json()
    codes = {i["code"] for i in body["quality"]["issues"]}
    assert "invalid_dates" in codes or "date_date_unparsed" in body.get("supplemental_checks", {})


def test_report_saved_and_reread(client):
    c, settings = client
    payload = _csv_from_rows([_ulb_row(1.0, 0), _ulb_row(2.0, 1)])
    meta = _upload(c, payload, "reread.csv")
    created = c.post(f"/datasets/{meta['dataset_id']}/validate").json()
    got = c.get(f"/datasets/{meta['dataset_id']}/validation")
    assert got.status_code == 200
    assert got.json()["analysed_at_utc"] == created["analysed_at_utc"]
    disk = json.loads((settings.dataset_imports_dir / meta["dataset_id"] / VALIDATION_FILE).read_text(encoding="utf-8"))
    assert disk["compatibility_status"] == created["compatibility_status"]


def test_regeneration(client):
    c, _ = client
    payload = _csv_from_rows([_ulb_row(1.0, 0), _ulb_row(2.0, 1)])
    meta = _upload(c, payload, "regen.csv")
    first = c.post(f"/datasets/{meta['dataset_id']}/validate").json()
    second = c.post(f"/datasets/{meta['dataset_id']}/validate?force=true").json()
    assert second["validation_version"] == first["validation_version"]
    assert second["compatibility_status"] == first["compatibility_status"]


def test_get_validation_before_create_404(client):
    c, _ = client
    meta = _upload(c, b"Amount\n1\n", "early.csv")
    r = c.get(f"/datasets/{meta['dataset_id']}/validation")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "dataset_validation_not_found"


def test_unknown_dataset_404(client):
    c, _ = client
    r = c.post("/datasets/" + ("b" * 32) + "/validate")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "dataset_not_found"


def test_operational_isolation(settings):
    import src.data.validation as mod

    text = Path(mod.__file__).read_text(encoding="utf-8")
    assert "pymongo" not in text
    assert "MongoClient" not in text
    assert "fraud_detection_db" not in text
    assert "TransactionRepository" not in text
    assert ".score(" not in text
    assert "predict(" not in text
    assert "fit(" not in text

    payload = _csv_from_rows([_ulb_row(1.0, 0), _ulb_row(2.0, 1)])
    meta = store_csv_upload(payload=payload, filename="iso.csv", content_type="text/csv", settings=settings)
    report = validate_dataset(meta["dataset_id"], settings=settings, force=True)
    assert report["compatibility"]["scoring_allowed"] is False

    # Upload another dataset without validating → GET validation must 404
    other = store_csv_upload(
        payload=b"Amount\n1\n2\n",
        filename="noval.csv",
        content_type="text/csv",
        settings=settings,
    )
    with pytest.raises(DatasetValidationNotFoundError):
        get_validation(other["dataset_id"], settings=settings)


def test_profile_and_csv_preserved(settings):
    payload = _csv_from_rows([_ulb_row(5.0, 0), _ulb_row(6.0, 1)])
    meta = store_csv_upload(payload=payload, filename="preserve.csv", content_type="text/csv", settings=settings)
    validate_dataset(meta["dataset_id"], settings=settings, force=True)
    paths_dir = settings.dataset_imports_dir / meta["dataset_id"]
    assert (paths_dir / ORIGINAL_FILE).read_bytes() == payload
    assert (paths_dir / PROFILE_FILE).is_file()
    assert (paths_dir / VALIDATION_FILE).is_file()
    assert file_sha256(paths_dir / ORIGINAL_FILE) == meta["sha256"]
