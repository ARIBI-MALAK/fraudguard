"""Chunked batch scoring for imported CSV datasets (D5.5)."""

from __future__ import annotations

import csv
import json
import os
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import Settings, get_settings
from src.data.imports import DatasetImportNotFoundError, get_import, import_paths
from src.external_fraud.constants import ENGINE_BUSINESS_ID, RAW_INFERENCE_COLUMNS
from src.external_fraud.dataset_compat import (
    COMPATIBILITY_FILENAME,
    REASON_SCORING_ERROR,
    assess_external_csv_compatibility,
    classify_external_row,
)
from src.external_fraud.exceptions import ExternalFraudInferenceError
from src.external_fraud.file_lock import (
    can_clear_lock,
    lock_held_by_live_process,
    release_owner_lock,
    write_owner_lock,
)
from src.external_fraud.inference import ExternalFraudInferenceEngine

EXTERNAL_PREDICTIONS_DIR = "external_predictions"
PREDICTIONS_CSV = "predictions.csv"
PREDICTION_METADATA = "prediction_metadata.json"
BATCH_LOCK_FILE = ".batch.lock"
ARCHIVE_PREFIX = "archive_"

PREDICTION_CSV_COLUMNS = ("row_index", "prediction", "risk_score", "risk_level")
PREDICTIONS_TMP = "predictions.csv.tmp"

_STATUS_IDLE = "not_started"
_STATUS_RUNNING = "running"
_STATUS_COMPLETED = "completed"
_STATUS_FAILED = "failed"

_DEFAULT_CHUNK_SIZE = 2_000
_MAX_SAMPLE_ISSUES_IN_META = 25

_PROCESS_LOCK = threading.Lock()
_DATASET_LOCKS: dict[str, threading.Lock] = {}


class ExternalBatchInProgressError(Exception):
    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


class ExternalBatchAlreadyCompletedError(Exception):
    def __init__(self, dataset_id: str, *, completed_at: str | None = None) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id
        self.completed_at = completed_at


class ExternalDatasetIncompatibleError(Exception):
    def __init__(self, message: str, *, details: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or []


class ExternalBatchNotFoundError(Exception):
    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


class ExternalBatchStorageError(Exception):
    """Batch artefact read/write failure."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def external_predictions_dir(dataset_id: str, settings: Settings | None = None) -> Path:
    paths = import_paths(dataset_id, settings)
    return paths.dataset_dir / EXTERNAL_PREDICTIONS_DIR


def _lock_path(dataset_id: str, settings: Settings | None = None) -> Path:
    return external_predictions_dir(dataset_id, settings) / BATCH_LOCK_FILE


def _metadata_path(dataset_id: str, settings: Settings | None = None) -> Path:
    return external_predictions_dir(dataset_id, settings) / PREDICTION_METADATA


def _predictions_path(dataset_id: str, settings: Settings | None = None) -> Path:
    return external_predictions_dir(dataset_id, settings) / PREDICTIONS_CSV


def _compat_path(dataset_id: str, settings: Settings | None = None) -> Path:
    return import_paths(dataset_id, settings).dataset_dir / COMPATIBILITY_FILENAME


def _dataset_thread_lock(dataset_id: str) -> threading.Lock:
    with _PROCESS_LOCK:
        lock = _DATASET_LOCKS.get(dataset_id)
        if lock is None:
            lock = threading.Lock()
            _DATASET_LOCKS[dataset_id] = lock
        return lock


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExternalBatchStorageError(f"Could not read {path.name}") from exc


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        raise ExternalBatchStorageError(f"Could not write {path.name}") from exc


def get_or_assess_external_compatibility(
    dataset_id: str,
    settings: Settings | None = None,
    *,
    refresh: bool = False,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    try:
        meta = get_import(dataset_id, cfg)
    except DatasetImportNotFoundError:
        raise
    paths = import_paths(dataset_id, cfg)
    compat_path = _compat_path(dataset_id, cfg)
    if compat_path.is_file() and not refresh:
        report = _read_json(compat_path)
        stale = int(report.get("compatibility_version") or 0) < 2 or not report.get("scan_complete")
        if not stale:
            report.setdefault("dataset_id", dataset_id)
            return report

    report = assess_external_csv_compatibility(
        paths.original_csv,
        row_count_hint=int(meta.get("row_count") or 0),
    )
    report["dataset_id"] = dataset_id
    _write_json(compat_path, report)
    return report


def read_prediction_metadata(dataset_id: str, settings: Settings | None = None) -> dict[str, Any]:
    path = _metadata_path(dataset_id, settings)
    if not path.is_file():
        raise ExternalBatchNotFoundError(dataset_id)
    meta = _read_json(path)
    meta.setdefault("dataset_id", dataset_id)
    return meta


def _claim_batch_lock(lock_path: Path, dataset_id: str) -> None:
    try:
        write_owner_lock(lock_path, dataset_id)
    except FileExistsError as exc:
        raise ExternalBatchInProgressError(dataset_id) from exc
    except OSError as exc:
        raise ExternalBatchStorageError("Could not claim batch lock.") from exc


def _release_batch_lock(lock_path: Path) -> None:
    release_owner_lock(lock_path)


def _archive_previous(predictions_dir: Path) -> str | None:
    if not predictions_dir.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_name = f"{ARCHIVE_PREFIX}{stamp}"
    dest = predictions_dir.parent / archive_name
    # Move entire external_predictions tree to sibling archive folder.
    if predictions_dir.is_dir():
        shutil.move(str(predictions_dir), str(dest))
    return archive_name


def _canonicalise_counts(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep D5.5.1 names plus aliases used by the first D5.5 UI."""
    started = metadata.get("started_at") or metadata.get("prediction_started_at_utc")
    completed = metadata.get("completed_at") or metadata.get("prediction_completed_at_utc")
    total = int(metadata.get("total_rows") or metadata.get("total_rows_read") or 0)
    processed = int(metadata.get("processed_rows") or metadata.get("rows_scored") or 0)
    skipped = int(metadata.get("rows_skipped_invalid") or 0)
    fraud = int(metadata.get("fraud_predictions") or metadata.get("predictions_fraud") or 0)
    non_fraud = int(
        metadata.get("non_fraud_predictions") or metadata.get("predictions_non_fraud") or 0
    )
    dist = dict(
        metadata.get("risk_level_distribution")
        or metadata.get("risk_level_counts")
        or {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    )
    metadata["started_at"] = started
    metadata["completed_at"] = completed
    metadata["prediction_started_at_utc"] = started
    metadata["prediction_completed_at_utc"] = completed
    metadata["total_rows"] = total
    metadata["total_rows_read"] = total
    metadata["processed_rows"] = processed
    metadata["rows_scored"] = processed
    metadata["rows_skipped_invalid"] = skipped
    metadata["fraud_predictions"] = fraud
    metadata["predictions_fraud"] = fraud
    metadata["non_fraud_predictions"] = non_fraud
    metadata["predictions_non_fraud"] = non_fraud
    metadata["risk_level_distribution"] = dist
    metadata["risk_level_counts"] = dist
    if processed:
        metadata["fraud_percentage"] = round((fraud / processed) * 100.0, 4)
    else:
        metadata["fraud_percentage"] = 0.0
    return metadata


def _assert_count_invariants(metadata: dict[str, Any]) -> None:
    meta = _canonicalise_counts(metadata)
    total = int(meta["total_rows"])
    processed = int(meta["processed_rows"])
    skipped = int(meta["rows_skipped_invalid"])
    fraud = int(meta["fraud_predictions"])
    non_fraud = int(meta["non_fraud_predictions"])
    dist = meta["risk_level_distribution"]
    if total != processed + skipped:
        raise ExternalBatchStorageError("Counter invariant failed: total_rows != processed + skipped")
    if processed != fraud + non_fraud:
        raise ExternalBatchStorageError("Counter invariant failed: processed != fraud + non_fraud")
    if sum(int(v) for v in dist.values()) != processed:
        raise ExternalBatchStorageError("Counter invariant failed: risk levels != processed_rows")


def _initialise_metadata(
    dataset_id: str,
    engine: ExternalFraudInferenceEngine,
    *,
    chunk_size: int,
) -> dict[str, Any]:
    started = _utc_now()
    return _canonicalise_counts(
        {
            "dataset_id": dataset_id,
            "started_at": started,
            "completed_at": None,
            "engine": ENGINE_BUSINESS_ID,
            "experiment_id": engine._experiment_id,  # noqa: SLF001 — persisted audit field
            "encoding_version": engine._encoding_version,  # noqa: SLF001
            "threshold": engine.threshold,
            "feature_count": len(engine.feature_columns),
            "chunk_size": int(chunk_size),
            "status": _STATUS_RUNNING,
            "total_rows": 0,
            "processed_rows": 0,
            "rows_skipped_invalid": 0,
            "fraud_predictions": 0,
            "non_fraud_predictions": 0,
            "risk_level_distribution": {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0},
            "skip_reason_counts": {},
            "coverage": "pending",
            "row_errors": [],
            "error_message": None,
        }
    )


def _score_csv_chunks(
    csv_path: Path,
    engine: ExternalFraudInferenceEngine,
    predictions_path: Path,
    metadata: dict[str, Any],
    *,
    chunk_size: int,
) -> dict[str, Any]:
    metadata = _canonicalise_counts(dict(metadata))
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = predictions_path.parent / PREDICTIONS_TMP
    if tmp_path.exists():
        tmp_path.unlink()

    skip_reasons: dict[str, int] = dict(metadata.get("skip_reason_counts") or {})
    rows_in_chunk = 0

    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as out_handle:
            writer = csv.DictWriter(out_handle, fieldnames=PREDICTION_CSV_COLUMNS)
            writer.writeheader()

            with csv_path.open("r", encoding="utf-8-sig", newline="") as in_handle:
                reader = csv.DictReader(in_handle)
                columns = reader.fieldnames or []
                missing_cols = [c for c in RAW_INFERENCE_COLUMNS if c not in columns]
                if missing_cols:
                    raise ExternalDatasetIncompatibleError(
                        "CSV header no longer matches the external contract.",
                        details=[{"field": col, "message": "missing"} for col in missing_cols],
                    )

                for row_index, row in enumerate(reader):
                    if not row or not any(str(v).strip() for v in row.values() if v is not None):
                        continue
                    metadata["total_rows"] = int(metadata["total_rows"]) + 1
                    txn = {k: row.get(k) for k in RAW_INFERENCE_COLUMNS}
                    reason = classify_external_row(txn)
                    if reason:
                        metadata["rows_skipped_invalid"] = int(metadata["rows_skipped_invalid"]) + 1
                        skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                        errs = metadata["row_errors"]
                        if len(errs) < _MAX_SAMPLE_ISSUES_IN_META:
                            errs.append({"row_index": row_index, "reason": reason})
                        continue

                    try:
                        prediction = engine.predict(txn)
                    except ExternalFraudInferenceError:
                        metadata["rows_skipped_invalid"] = int(metadata["rows_skipped_invalid"]) + 1
                        skip_reasons[REASON_SCORING_ERROR] = skip_reasons.get(REASON_SCORING_ERROR, 0) + 1
                        continue
                    except Exception as exc:
                        raise ExternalBatchStorageError("Batch scoring failed during a chunk.") from exc

                    writer.writerow(
                        {
                            "row_index": row_index,
                            "prediction": prediction.prediction,
                            "risk_score": prediction.risk_score,
                            "risk_level": prediction.risk_level,
                        }
                    )
                    metadata["processed_rows"] = int(metadata["processed_rows"]) + 1
                    if prediction.prediction == "FRAUD":
                        metadata["fraud_predictions"] = int(metadata["fraud_predictions"]) + 1
                    else:
                        metadata["non_fraud_predictions"] = int(metadata["non_fraud_predictions"]) + 1
                    dist = metadata["risk_level_distribution"]
                    dist[prediction.risk_level] = int(dist.get(prediction.risk_level, 0)) + 1
                    rows_in_chunk += 1
                    if rows_in_chunk >= chunk_size:
                        out_handle.flush()
                        rows_in_chunk = 0

            out_handle.flush()
            os.fsync(out_handle.fileno())
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    metadata["skip_reason_counts"] = skip_reasons
    metadata = _canonicalise_counts(metadata)

    if metadata["processed_rows"] == 0:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        if metadata["total_rows"] == 0:
            raise ExternalDatasetIncompatibleError("Dataset has no data rows to score.")
        raise ExternalDatasetIncompatibleError(
            "No scorable rows: every data row failed external-engine validation.",
            details=metadata.get("row_errors") or [],
        )

    _assert_count_invariants(metadata)
    os.replace(tmp_path, predictions_path)

    skipped = int(metadata["rows_skipped_invalid"])
    metadata["coverage"] = "full" if skipped == 0 else "valid_rows_only"
    metadata["status"] = _STATUS_COMPLETED
    metadata["completed_at"] = _utc_now()
    return _canonicalise_counts(metadata)


def run_external_batch_prediction(
    dataset_id: str,
    engine: ExternalFraudInferenceEngine,
    settings: Settings | None = None,
    *,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    force: bool = False,
) -> dict[str, Any]:
    """Score ``original.csv`` for ``dataset_id``; results live under ``external_predictions/``."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    cfg = settings or get_settings()
    paths = import_paths(dataset_id, cfg)
    if not paths.original_csv.is_file():
        raise DatasetImportNotFoundError(dataset_id)

    compat = get_or_assess_external_compatibility(dataset_id, cfg)
    if not compat.get("scoring_allowed"):
        raise ExternalDatasetIncompatibleError(
            compat.get("summary") or "Dataset is not compatible with the external engine.",
            details=compat.get("issues") or [],
        )

    predictions_dir = external_predictions_dir(dataset_id, cfg)
    meta_path = _metadata_path(dataset_id, cfg)
    lock_path = _lock_path(dataset_id, cfg)

    if meta_path.is_file():
        existing = _read_json(meta_path)
        if existing.get("status") == _STATUS_COMPLETED and not force:
            raise ExternalBatchAlreadyCompletedError(
                dataset_id,
                completed_at=existing.get("prediction_completed_at_utc"),
            )
        if lock_path.is_file():
            if lock_held_by_live_process(lock_path):
                raise ExternalBatchInProgressError(dataset_id)
            if not can_clear_lock(force=force, lock_path=lock_path):
                raise ExternalBatchInProgressError(dataset_id)
            release_owner_lock(lock_path)

    thread_lock = _dataset_thread_lock(dataset_id)
    if not thread_lock.acquire(blocking=False):
        raise ExternalBatchInProgressError(dataset_id)

    archived: str | None = None
    try:
        if force and predictions_dir.exists():
            archived = _archive_previous(predictions_dir)

        predictions_dir.mkdir(parents=True, exist_ok=True)
        _claim_batch_lock(lock_path, dataset_id)

        metadata = _initialise_metadata(dataset_id, engine, chunk_size=chunk_size)
        if archived:
            metadata["previous_run_archived_as"] = archived
        _write_json(meta_path, metadata)

        try:
            metadata = _score_csv_chunks(
                paths.original_csv,
                engine,
                _predictions_path(dataset_id, cfg),
                metadata,
                chunk_size=chunk_size,
            )
            _write_json(meta_path, metadata)
        except Exception as exc:
            metadata = _canonicalise_counts(metadata)
            metadata["status"] = _STATUS_FAILED
            metadata["completed_at"] = _utc_now()
            if isinstance(exc, ExternalDatasetIncompatibleError):
                metadata["error_message"] = exc.message
            else:
                metadata["error_message"] = "Batch scoring failed; partial results were discarded."
            _write_json(meta_path, metadata)
            pred_path = _predictions_path(dataset_id, cfg)
            tmp_path = predictions_dir / PREDICTIONS_TMP
            for leftover in (pred_path, tmp_path):
                try:
                    leftover.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
    finally:
        _release_batch_lock(lock_path)
        thread_lock.release()

    return metadata


def list_prediction_rows(
    dataset_id: str,
    settings: Settings | None = None,
    *,
    offset: int = 0,
    limit: int = 50,
) -> dict[str, Any]:
    if offset < 0 or limit < 1:
        raise ValueError("offset must be >= 0 and limit >= 1")
    meta = read_prediction_metadata(dataset_id, settings)
    if meta.get("status") != _STATUS_COMPLETED:
        raise ExternalBatchNotFoundError(dataset_id)
    path = _predictions_path(dataset_id, settings)
    if not path.is_file():
        raise ExternalBatchNotFoundError(dataset_id)

    rows: list[dict[str, Any]] = []
    total = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if total >= offset and len(rows) < limit:
                rows.append(
                    {
                        "row_index": int(row["row_index"]),
                        "prediction": row["prediction"],
                        "risk_score": int(row["risk_score"]),
                        "risk_level": row["risk_level"],
                    }
                )
            total += 1

    return {
        "dataset_id": dataset_id,
        "items": rows,
        "offset": offset,
        "limit": limit,
        "returned": len(rows),
        "total": total,
        "note": (
            "Predictions are model outputs (FRAUD / NON_FRAUD), not human-confirmed labels. "
            "This page lists scored (valid) rows only; skipped invalid rows are counted in metadata."
        ),
    }


def batch_status_summary(dataset_id: str, settings: Settings | None = None) -> dict[str, Any]:
    """Compatibility + optional prediction metadata for the API/UI."""
    cfg = settings or get_settings()
    compat = get_or_assess_external_compatibility(dataset_id, cfg)
    out: dict[str, Any] = {
        "dataset_id": dataset_id,
        "compatibility": compat,
        "batch": {"status": _STATUS_IDLE},
    }
    meta_path = _metadata_path(dataset_id, cfg)
    if meta_path.is_file():
        meta = _canonicalise_counts(_read_json(meta_path))
        out["batch"] = {
            "status": meta.get("status", _STATUS_IDLE),
            "started_at": meta.get("started_at"),
            "completed_at": meta.get("completed_at"),
            "prediction_started_at_utc": meta.get("started_at"),
            "prediction_completed_at_utc": meta.get("completed_at"),
            "total_rows": meta.get("total_rows"),
            "total_rows_read": meta.get("total_rows"),
            "processed_rows": meta.get("processed_rows"),
            "rows_scored": meta.get("processed_rows"),
            "rows_skipped_invalid": meta.get("rows_skipped_invalid"),
            "fraud_predictions": meta.get("fraud_predictions"),
            "predictions_fraud": meta.get("fraud_predictions"),
            "non_fraud_predictions": meta.get("non_fraud_predictions"),
            "predictions_non_fraud": meta.get("non_fraud_predictions"),
            "fraud_percentage": meta.get("fraud_percentage"),
            "risk_level_distribution": meta.get("risk_level_distribution"),
            "risk_level_counts": meta.get("risk_level_distribution"),
            "skip_reason_counts": meta.get("skip_reason_counts") or {},
            "coverage": meta.get("coverage"),
            "chunk_size": meta.get("chunk_size"),
            "engine": meta.get("engine"),
            "experiment_id": meta.get("experiment_id"),
            "error_message": meta.get("error_message"),
        }
    lock_path = _lock_path(dataset_id, cfg)
    if lock_path.is_file() and out["batch"].get("status") != _STATUS_COMPLETED:
        out["batch"]["status"] = _STATUS_RUNNING
    return out