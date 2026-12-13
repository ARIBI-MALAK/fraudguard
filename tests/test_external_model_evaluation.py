"""D5.7 — ground-truth evaluation of stored external batch predictions."""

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
from src.external_fraud.evaluation import EVAL_DIR, EVAL_REPORT, EVAL_ROWS_CSV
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


def _write_original(rows: list[dict], extra: dict | None = None) -> bytes:
    fields = list(RAW_INFERENCE_COLUMNS) + ["is_fraud"]
    extra = extra or {}
    for k in extra:
        if k not in fields:
            fields.append(k)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        out = {c: row[c] for c in RAW_INFERENCE_COLUMNS}
        out["is_fraud"] = row.get("is_fraud", "")
        out.update(extra)
        writer.writerow(out)
    return buf.getvalue().encode("utf-8")


def _plant_completed(
    tmp_path: Path,
    settings: Settings,
    rows: list[dict],
    predictions: list[dict],
    extra: dict | None = None,
) -> str:
    csv_path = tmp_path / f"orig-{len(rows)}.csv"
    csv_path.write_bytes(_write_original(rows, extra))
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
                "rows_skipped_invalid": len(rows) - len(predictions),
                "fraud_predictions": sum(1 for p in predictions if p["prediction"] == "FRAUD"),
                "non_fraud_predictions": sum(1 for p in predictions if p["prediction"] != "FRAUD"),
                "coverage": "valid_rows_only" if len(predictions) < len(rows) else "full",
                "engine": "external_business_fraud",
                "threshold": 0.9145247042179108,
                "started_at": "2020-01-01T00:00:00+00:00",
                "completed_at": "2020-01-01T00:00:01+00:00",
            }
        ),
        encoding="utf-8",
    )
    return ds


@pytest.fixture
def eval_client(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    monkeypatch.setenv("DATASET_IMPORTS_DIR", str(settings.dataset_imports_dir))
    monkeypatch.setattr("api.routes.datasets.get_settings", lambda: settings)
    monkeypatch.setattr("api.routes.dataset_external_predictions.get_settings", lambda: settings)
    monkeypatch.setattr("api.routes.dataset_external_evaluation.get_settings", lambda: settings)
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


MAPPING = {"0": "NON_FRAUD", "1": "FRAUD"}


def test_no_batch_404(eval_client):
    client, settings, tmp_path = eval_client
    ds = _plant_completed(
        tmp_path,
        settings,
        [_base_row(is_fraud=0)],
        [],
    )
    # overwrite metadata as not completed
    pred_dir = external_predictions_dir(ds, settings)
    (pred_dir / PREDICTION_METADATA).write_text(json.dumps({"status": "running", "dataset_id": ds}), encoding="utf-8")
    r = client.get(f"/datasets/{ds}/external-evaluation/labels")
    assert r.status_code == 404


def test_manual_confusion_and_metrics(eval_client):
    client, settings, tmp_path = eval_client
    rows = [
        _base_row(is_fraud=1, amt=1),  # TP
        _base_row(is_fraud=0, amt=2),  # FP
        _base_row(is_fraud=0, amt=3),  # TN
        _base_row(is_fraud=1, amt=4),  # FN
    ]
    preds = [
        {"row_index": 0, "prediction": "FRAUD", "risk_score": 90, "risk_level": "CRITICAL"},
        {"row_index": 1, "prediction": "FRAUD", "risk_score": 80, "risk_level": "CRITICAL"},
        {"row_index": 2, "prediction": "NON_FRAUD", "risk_score": 10, "risk_level": "LOW"},
        {"row_index": 3, "prediction": "NON_FRAUD", "risk_score": 20, "risk_level": "LOW"},
    ]
    ds = _plant_completed(tmp_path, settings, rows, preds)
    pred_hash = file_sha256(external_predictions_dir(ds, settings) / PREDICTIONS_CSV)
    labels = client.get(f"/datasets/{ds}/external-evaluation/labels").json()
    assert any(c["column"] == "is_fraud" for c in labels["candidates"])
    r = client.post(
        f"/datasets/{ds}/external-evaluation",
        json={"label_column": "is_fraud", "mapping": MAPPING},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    cm = body["confusion_matrix"]
    assert cm == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
    assert body["metrics"]["precision"]["value"] == pytest.approx(0.5)
    assert body["metrics"]["recall"]["value"] == pytest.approx(0.5)
    assert body["metrics"]["accuracy"]["value"] == pytest.approx(0.5)
    assert body["metrics"]["specificity"]["value"] == pytest.approx(0.5)
    assert body["metrics"]["false_positive_rate"]["value"] == pytest.approx(0.5)
    assert body["metrics"]["pr_auc"]["status"] == "ok"
    assert body["metrics"]["roc_auc"]["status"] == "ok"
    assert body["alignment"]["evaluated_rows"] == 4
    risk = {r["risk_level"]: r for r in body["risk_level_evaluation"]}
    assert risk["CRITICAL"]["actual_fraud"] == 1
    assert risk["CRITICAL"]["total"] == 2
    assert risk["CRITICAL"]["actual_fraud_rate"] == pytest.approx(50.0)
    assert file_sha256(external_predictions_dir(ds, settings) / PREDICTIONS_CSV) == pred_hash
    blob = json.dumps(body)
    assert "cc_num" not in blob and "dob" not in blob
    export = client.get(f"/datasets/{ds}/external-evaluation/export")
    assert export.status_code == 200
    assert "4111" not in export.text


def test_invalid_mapping_and_column(eval_client):
    client, settings, tmp_path = eval_client
    ds = _plant_completed(
        tmp_path,
        settings,
        [_base_row(is_fraud=0), _base_row(is_fraud=1)],
        [
            {"row_index": 0, "prediction": "NON_FRAUD", "risk_score": 5, "risk_level": "LOW"},
            {"row_index": 1, "prediction": "FRAUD", "risk_score": 90, "risk_level": "CRITICAL"},
        ],
    )
    bad = client.post(
        f"/datasets/{ds}/external-evaluation",
        json={"label_column": "is_fraud", "mapping": {"yes": "FRAUD", "no": "NON_FRAUD"}},
    )
    assert bad.status_code == 422
    missing = client.post(
        f"/datasets/{ds}/external-evaluation",
        json={"label_column": "not_a_column", "mapping": MAPPING},
    )
    assert missing.status_code == 422


def test_missing_and_unknown_labels_excluded(eval_client):
    client, settings, tmp_path = eval_client
    rows = [
        _base_row(is_fraud=1, amt=1),
        _base_row(is_fraud="", amt=2),
        _base_row(is_fraud="yes", amt=3),
        _base_row(is_fraud=0, amt=4),
    ]
    preds = [
        {"row_index": i, "prediction": "NON_FRAUD", "risk_score": 10, "risk_level": "LOW"}
        for i in range(4)
    ]
    ds = _plant_completed(tmp_path, settings, rows, preds)
    body = client.post(
        f"/datasets/{ds}/external-evaluation",
        json={"label_column": "is_fraud", "mapping": MAPPING},
    ).json()
    assert body["alignment"]["evaluated_rows"] == 2
    assert body["alignment"]["excluded_missing_label"] == 1
    assert body["alignment"]["excluded_invalid_label"] == 1


def test_single_class_auc_unavailable(eval_client):
    client, settings, tmp_path = eval_client
    rows = [_base_row(is_fraud=0, amt=i) for i in range(4)]
    preds = [
        {"row_index": i, "prediction": "NON_FRAUD", "risk_score": 5, "risk_level": "LOW"}
        for i in range(4)
    ]
    ds = _plant_completed(tmp_path, settings, rows, preds)
    body = client.post(
        f"/datasets/{ds}/external-evaluation",
        json={"label_column": "is_fraud", "mapping": MAPPING},
    ).json()
    assert body["both_classes_present"] is False
    assert body["metrics"]["pr_auc"]["status"] == "unavailable"
    assert body["metrics"]["roc_auc"]["status"] == "unavailable"
    assert body["metrics"]["accuracy"]["status"] == "ok"


def test_alignment_scored_without_label_and_unscored_with_label(eval_client):
    client, settings, tmp_path = eval_client
    rows = [
        _base_row(is_fraud=1, amt=1),
        _base_row(is_fraud=0, amt=2),
        _base_row(is_fraud=1, amt=3),
    ]
    preds = [
        {"row_index": 0, "prediction": "FRAUD", "risk_score": 90, "risk_level": "CRITICAL"},
        # row 1 scored missing from predictions (unscored with label)
        {"row_index": 2, "prediction": "NON_FRAUD", "risk_score": 15, "risk_level": "LOW"},
    ]
    ds = _plant_completed(tmp_path, settings, rows, preds)
    body = client.post(
        f"/datasets/{ds}/external-evaluation",
        json={"label_column": "is_fraud", "mapping": MAPPING},
    ).json()
    assert body["alignment"]["scored_rows"] == 2
    assert body["alignment"]["evaluated_rows"] == 2
    assert body["alignment"]["unscored_with_valid_label"] == 1


def test_re_eval_archives_and_isolation(eval_client):
    client, settings, tmp_path = eval_client
    rows = [_base_row(is_fraud=0), _base_row(is_fraud=1)]
    preds = [
        {"row_index": 0, "prediction": "NON_FRAUD", "risk_score": 4, "risk_level": "LOW"},
        {"row_index": 1, "prediction": "FRAUD", "risk_score": 91, "risk_level": "CRITICAL"},
    ]
    ds1 = _plant_completed(tmp_path, settings, rows, preds)
    ds2 = _plant_completed(
        tmp_path,
        settings,
        [_base_row(is_fraud=0, amt=9), _base_row(is_fraud=0, amt=8)],
        [
            {"row_index": 0, "prediction": "NON_FRAUD", "risk_score": 1, "risk_level": "LOW"},
            {"row_index": 1, "prediction": "NON_FRAUD", "risk_score": 2, "risk_level": "LOW"},
        ],
    )
    r1 = client.post(f"/datasets/{ds1}/external-evaluation", json={"label_column": "is_fraud", "mapping": MAPPING})
    assert r1.status_code == 201
    again = client.post(f"/datasets/{ds1}/external-evaluation", json={"label_column": "is_fraud", "mapping": MAPPING})
    assert again.status_code == 409
    forced = client.post(
        f"/datasets/{ds1}/external-evaluation?force=true",
        json={"label_column": "is_fraud", "mapping": MAPPING},
    )
    assert forced.status_code == 201
    archives = list(import_paths_parent(settings, ds1))
    assert any(p.name.startswith("archive_eval_") for p in archives)
    r2 = client.post(f"/datasets/{ds2}/external-evaluation", json={"label_column": "is_fraud", "mapping": MAPPING})
    assert r2.status_code == 201
    assert r2.json()["alignment"]["evaluated_rows"] == 2
    assert client.get(f"/datasets/{ds1}/external-evaluation").json()["dataset_id"] == ds1


def import_paths_parent(settings, dataset_id):
    from src.data.imports import import_paths

    return list(import_paths(dataset_id, settings).dataset_dir.iterdir())


def test_pii_not_in_eval_csv(eval_client):
    client, settings, tmp_path = eval_client
    extra = {"first": "Ada", "last": "Lovelace", "cc_num": "4111111111111111", "dob": "1988-03-09"}
    rows = [_base_row(is_fraud=0), _base_row(is_fraud=1)]
    preds = [
        {"row_index": 0, "prediction": "NON_FRAUD", "risk_score": 3, "risk_level": "LOW"},
        {"row_index": 1, "prediction": "FRAUD", "risk_score": 88, "risk_level": "CRITICAL"},
    ]
    ds = _plant_completed(tmp_path, settings, rows, preds, extra=extra)
    client.post(f"/datasets/{ds}/external-evaluation", json={"label_column": "is_fraud", "mapping": MAPPING})
    from src.data.imports import import_paths

    csv_text = (import_paths(ds, settings).dataset_dir / EVAL_DIR / EVAL_ROWS_CSV).read_text(encoding="utf-8")
    assert "Ada" not in csv_text and "411111" not in csv_text and "Lovelace" not in csv_text
    assert "row_index" in csv_text


def test_ulb_endpoints_untouched(eval_client):
    client, _, _ = eval_client
    r = client.post("/predict", json=payload())
    assert r.status_code in {200, 201, 422}
    r2 = client.post("/external-fraud/predict", json=synthetic_external_payload())
    assert r2.status_code in {200, 503}


def _dead_pid() -> int:
    from src.external_fraud.file_lock import process_is_alive

    if process_is_alive(0) is False:
        return 0
    for pid in (1_000_000_007, 2_000_000_011):
        if process_is_alive(pid) is False:
            return pid
    pytest.skip("Cannot confirm a dead PID on this OS; orphan recovery is not claimed.")


def test_f02_eval_lock_blocks_same_dataset_not_other(eval_client):
    import os

    from src.external_fraud.evaluation import EVAL_LOCK, evaluation_dir

    client, settings, tmp_path = eval_client
    rows = [_base_row(is_fraud=0, amt=1), _base_row(is_fraud=1, amt=2)]
    preds = [
        {"row_index": 0, "prediction": "NON_FRAUD", "risk_score": 10, "risk_level": "LOW"},
        {"row_index": 1, "prediction": "FRAUD", "risk_score": 90, "risk_level": "CRITICAL"},
    ]
    ds_locked = _plant_completed(tmp_path, settings, rows, preds)
    ds_free = _plant_completed(
        tmp_path,
        settings,
        [_base_row(is_fraud=0, amt=3)],
        [{"row_index": 0, "prediction": "NON_FRAUD", "risk_score": 11, "risk_level": "LOW"}],
    )
    lock_dir = evaluation_dir(ds_locked, settings)
    lock_dir.mkdir(parents=True, exist_ok=True)
    (lock_dir / EVAL_LOCK).write_text(f"{ds_locked}\npid={os.getpid()}\n", encoding="utf-8")
    blocked = client.post(
        f"/datasets/{ds_locked}/external-evaluation",
        json={"label_column": "is_fraud", "mapping": MAPPING},
    )
    assert blocked.status_code == 409
    assert blocked.json()["error"]["code"] == "external_evaluation_in_progress"
    ok = client.post(
        f"/datasets/{ds_free}/external-evaluation",
        json={"label_column": "is_fraud", "mapping": MAPPING},
    )
    assert ok.status_code == 201, ok.text


def test_f02_eval_orphan_released_only_with_force(eval_client):
    from src.external_fraud.evaluation import EVAL_LOCK, evaluation_dir

    client, settings, tmp_path = eval_client
    ds = _plant_completed(
        tmp_path,
        settings,
        [_base_row(is_fraud=1, amt=1)],
        [{"row_index": 0, "prediction": "FRAUD", "risk_score": 91, "risk_level": "CRITICAL"}],
    )
    lock_dir = evaluation_dir(ds, settings)
    lock_dir.mkdir(parents=True, exist_ok=True)
    dead = _dead_pid()
    (lock_dir / EVAL_LOCK).write_text(f"{ds}\npid={dead}\n", encoding="utf-8")
    blocked = client.post(
        f"/datasets/{ds}/external-evaluation",
        json={"label_column": "is_fraud", "mapping": MAPPING},
    )
    assert blocked.status_code == 409
    recovered = client.post(
        f"/datasets/{ds}/external-evaluation",
        params={"force": True},
        json={"label_column": "is_fraud", "mapping": MAPPING},
    )
    assert recovered.status_code == 201, recovered.text
    assert not (lock_dir / EVAL_LOCK).is_file()


def test_f02_eval_releases_lock_on_exception(eval_client, monkeypatch):
    from src.external_fraud.evaluation import EVAL_LOCK, evaluation_dir, run_external_evaluation

    _client, settings, tmp_path = eval_client
    ds = _plant_completed(
        tmp_path,
        settings,
        [_base_row(is_fraud=0, amt=1)],
        [{"row_index": 0, "prediction": "NON_FRAUD", "risk_score": 5, "risk_level": "LOW"}],
    )
    lock_path = evaluation_dir(ds, settings) / EVAL_LOCK

    def _boom(*_a, **_k):
        raise RuntimeError("simulated evaluation failure")

    monkeypatch.setattr("src.external_fraud.evaluation._iter_aligned_pairs", _boom)
    with pytest.raises(RuntimeError, match="simulated"):
        run_external_evaluation(
            ds,
            label_column="is_fraud",
            mapping=MAPPING,
            settings=settings,
        )
    assert not lock_path.is_file()


def test_f05_hard_cap_before_metric_allocation(eval_client, monkeypatch):
    from src.external_fraud.evaluation import EVAL_LOCK, ExternalEvaluationError, evaluation_dir, run_external_evaluation

    _client, settings, tmp_path = eval_client
    monkeypatch.setattr("src.external_fraud.evaluation.MAX_EVALUATED_ROWS", 1)
    rows = [_base_row(is_fraud=0, amt=1), _base_row(is_fraud=1, amt=2)]
    preds = [
        {"row_index": 0, "prediction": "NON_FRAUD", "risk_score": 10, "risk_level": "LOW"},
        {"row_index": 1, "prediction": "FRAUD", "risk_score": 90, "risk_level": "CRITICAL"},
    ]
    ds = _plant_completed(tmp_path, settings, rows, preds)
    with pytest.raises(ExternalEvaluationError, match="maximum"):
        run_external_evaluation(
            ds,
            label_column="is_fraud",
            mapping=MAPPING,
            settings=settings,
        )
    assert not (evaluation_dir(ds, settings) / EVAL_LOCK).is_file()
    assert not (evaluation_dir(ds, settings) / EVAL_REPORT).is_file()
