"""Ground-truth evaluation of completed external batch predictions (D5.7).

Compares stored predictions to a user-selected binary label column.
Does not train, rescore, or modify ``predictions.csv``.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import Settings, get_settings
from src.data.imports import import_paths
from src.evaluation.metrics import confusion_counts, fbeta
from src.external_fraud.batch_inference import (
    ExternalBatchNotFoundError,
    _canonicalise_counts,
    _predictions_path,
    read_prediction_metadata,
)
from src.external_fraud.constants import ENGINE_BUSINESS_ID, RISK_LEVELS
from src.external_fraud.file_lock import (
    can_clear_lock,
    lock_held_by_live_process,
    release_owner_lock,
    write_owner_lock,
)

EVAL_DIR = "external_evaluation"
EVAL_REPORT = "evaluation_report.json"
EVAL_ROWS_CSV = "evaluation_rows.csv"
EVAL_LOCK = ".evaluation.lock"
ARCHIVE_PREFIX = "archive_eval_"

CANDIDATE_NAMES = ("is_fraud", "Class", "fraud", "label", "target")
CANDIDATE_NAMES_LOWER = {n.lower() for n in CANDIDATE_NAMES}

REQUIRED_MAPPING = {"0": "NON_FRAUD", "1": "FRAUD"}
MAX_VALUE_KEYS = 30
MIN_EVALUATED_ROWS = 1
# Hard cap so metrics stay exact without unbounded RAM (D5.9 F-05).
MAX_EVALUATED_ROWS = 50_000

# Ranking score for AUC = persisted risk_score / 100 (discretised). Not raw predict_proba.
SCORE_NOTE = (
    "PR-AUC and ROC-AUC use the persisted ranking index risk_score/100 "
    "(integer 0–100 from the completed batch), not a re-computed model probability "
    "and not the binary prediction. The decision threshold is the one already used "
    "to produce stored FRAUD/NON_FRAUD labels; it is not re-tuned."
)


class ExternalEvaluationError(Exception):
    def __init__(self, message: str, *, details: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or []


class ExternalEvaluationNotFoundError(Exception):
    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


class ExternalEvaluationExistsError(Exception):
    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


class ExternalEvaluationInProgressError(Exception):
    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


class ExternalEvaluationStorageError(Exception):
    """Evaluation artefact I/O failure."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def evaluation_dir(dataset_id: str, settings: Settings | None = None) -> Path:
    return import_paths(dataset_id, settings).dataset_dir / EVAL_DIR


def _report_path(dataset_id: str, settings: Settings | None = None) -> Path:
    return evaluation_dir(dataset_id, settings) / EVAL_REPORT


def _rows_path(dataset_id: str, settings: Settings | None = None) -> Path:
    return evaluation_dir(dataset_id, settings) / EVAL_ROWS_CSV


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        raise ExternalEvaluationStorageError(f"Could not write {path.name}") from exc


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExternalEvaluationStorageError(f"Could not read {path.name}") from exc


def _require_completed_batch(dataset_id: str, settings: Settings | None) -> dict[str, Any]:
    meta = _canonicalise_counts(read_prediction_metadata(dataset_id, settings))
    if meta.get("status") != "completed":
        raise ExternalBatchNotFoundError(dataset_id)
    if not _predictions_path(dataset_id, settings).is_file():
        raise ExternalBatchNotFoundError(dataset_id)
    return meta


def _normalise_mapping(mapping: dict[str, Any] | None) -> dict[str, str]:
    if not mapping:
        raise ExternalEvaluationError(
            "An explicit binary mapping is required: 0 → NON_FRAUD, 1 → FRAUD.",
            details=[{"field": "mapping", "message": "missing"}],
        )
    normalised: dict[str, str] = {}
    for key, value in mapping.items():
        normalised[str(key).strip()] = str(value).strip().upper().replace(" ", "_")
    if normalised.get("0") != "NON_FRAUD" or normalised.get("1") != "FRAUD":
        raise ExternalEvaluationError(
            "Only the validated mapping 0=NON_FRAUD and 1=FRAUD is accepted. "
            "Ambiguous encodings (yes/no, true/false, fraud/legitimate) are refused.",
            details=[{"field": "mapping", "message": "unsupported", "received": normalised}],
        )
    extra = {k: v for k, v in normalised.items() if k not in {"0", "1"}}
    if extra:
        raise ExternalEvaluationError(
            "Mapping may only define 0 and 1.",
            details=[{"field": "mapping", "message": "extra_keys"}],
        )
    return dict(REQUIRED_MAPPING)


def parse_binary_label(raw: Any) -> str | None:
    """Return '0', '1', 'missing', or 'invalid' (never PII)."""
    if raw is None:
        return "missing"
    text = str(raw).strip()
    if text == "" or text.lower() in {"nan", "nat", "none", "null"}:
        return "missing"
    if text in {"0", "1"}:
        return text
    try:
        num = float(text)
    except (TypeError, ValueError):
        return "invalid"
    if num == 0.0:
        return "0"
    if num == 1.0:
        return "1"
    return "invalid"


def _is_candidate_header(name: str) -> bool:
    return name.lower() in CANDIDATE_NAMES_LOWER


def detect_ground_truth_candidates(
    dataset_id: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Scan CSV header + value distributions for label-like columns. No auto-trust."""
    cfg = settings or get_settings()
    _require_completed_batch(dataset_id, cfg)
    original = import_paths(dataset_id, cfg).original_csv
    columns: list[str] = []
    candidates: list[dict[str, Any]] = []

    with original.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        matched = [c for c in columns if _is_candidate_header(c)]
        near = [
            {"expected": name, "found": col}
            for name in CANDIDATE_NAMES
            for col in columns
            if col != name and col.lower() == name.lower()
        ]
        counters: dict[str, dict[str, int]] = {c: {} for c in matched}
        extra_unique: dict[str, int] = {c: 0 for c in matched}
        rows_seen = 0
        for row in reader:
            if not row or not any(str(v).strip() for v in row.values() if v is not None):
                continue
            rows_seen += 1
            for col in matched:
                parsed = parse_binary_label(row.get(col))
                key = parsed if parsed in {"0", "1", "missing", "invalid"} else "invalid"
                bucket = counters[col]
                if key in {"0", "1", "missing"} or len(bucket) < MAX_VALUE_KEYS:
                    bucket[key] = bucket.get(key, 0) + 1
                else:
                    extra_unique[col] += 1

    for col in matched:
        counts = counters[col]
        n0 = int(counts.get("0") or 0)
        n1 = int(counts.get("1") or 0)
        missing = int(counts.get("missing") or 0)
        invalid = int(counts.get("invalid") or 0) + extra_unique[col]
        binary_ok = n0 + n1 > 0 and invalid == 0
        candidates.append(
            {
                "column": col,
                "value_counts": {
                    "0": n0,
                    "1": n1,
                    "missing": missing,
                    "invalid": invalid,
                },
                "binary_01_compatible": binary_ok and missing + n0 + n1 == n0 + n1 + missing,
                "both_classes_present": n0 > 0 and n1 > 0,
                "note": (
                    "Candidate only — not automatically used. "
                    "Evaluation requires an explicit 0=NON_FRAUD / 1=FRAUD mapping."
                ),
            }
        )

    return {
        "dataset_id": dataset_id,
        "columns": columns,
        "candidate_names_considered": list(CANDIDATE_NAMES),
        "candidates": candidates,
        "case_near_misses": near,
        "rows_scanned": rows_seen,
        "required_mapping": dict(REQUIRED_MAPPING),
        "note": (
            "A column named is_fraud is not assumed reliable. "
            "The user must select a column and confirm the 0/1 mapping. "
            "Labels are never used as model features."
        ),
    }


def _iter_aligned_pairs(
    dataset_id: str,
    label_column: str,
    settings: Settings | None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cfg = settings or get_settings()
    original = import_paths(dataset_id, cfg).original_csv
    pred_path = _predictions_path(dataset_id, cfg)
    stats = {
        "scored_rows": 0,
        "valid_labels_in_file": 0,
        "evaluated_rows": 0,
        "excluded_missing_label": 0,
        "excluded_invalid_label": 0,
        "unscored_with_valid_label": 0,
    }
    pairs: list[dict[str, Any]] = []

    with pred_path.open("r", encoding="utf-8", newline="") as pred_handle:
        pred_reader = csv.DictReader(pred_handle)
        next_pred = next(pred_reader, None)
        with original.open("r", encoding="utf-8-sig", newline="") as orig_handle:
            orig_reader = csv.DictReader(orig_handle)
            header = list(orig_reader.fieldnames or [])
            if label_column not in header:
                raise ExternalEvaluationError(
                    f"Ground-truth column {label_column!r} does not exist.",
                    details=[{"field": "label_column", "message": "not_found"}],
                )
            for row_index, orig in enumerate(orig_reader):
                parsed = parse_binary_label(orig.get(label_column))
                has_valid = parsed in {"0", "1"}
                if has_valid:
                    stats["valid_labels_in_file"] += 1

                while next_pred is not None:
                    try:
                        target = int(next_pred["row_index"])
                    except (TypeError, ValueError):
                        next_pred = next(pred_reader, None)
                        continue
                    if target < row_index:
                        next_pred = next(pred_reader, None)
                        continue
                    break

                is_scored = next_pred is not None and int(next_pred["row_index"]) == row_index
                if is_scored:
                    pred_row = next_pred
                    next_pred = next(pred_reader, None)
                    stats["scored_rows"] += 1
                    if parsed == "missing":
                        stats["excluded_missing_label"] += 1
                        continue
                    if parsed == "invalid":
                        stats["excluded_invalid_label"] += 1
                        continue
                    pairs.append(
                        {
                            "row_index": row_index,
                            "y_true": int(parsed),
                            "prediction": pred_row["prediction"],
                            "y_pred": 1 if pred_row["prediction"] == "FRAUD" else 0,
                            "risk_score": int(pred_row["risk_score"]),
                            "risk_level": pred_row["risk_level"],
                            "ranking_score": int(pred_row["risk_score"]) / 100.0,
                        }
                    )
                    stats["evaluated_rows"] += 1
                    if stats["evaluated_rows"] > MAX_EVALUATED_ROWS:
                        raise ExternalEvaluationError(
                            f"Evaluation exceeds the maximum of {MAX_EVALUATED_ROWS} aligned rows.",
                            details=[{"field": "evaluated_rows", "message": "too_large"}],
                        )
                elif has_valid:
                    stats["unscored_with_valid_label"] += 1

    return pairs, stats


def _metric_or_unavailable(value: float | None, available: bool) -> dict[str, Any]:
    if not available or value is None or (isinstance(value, float) and np.isnan(value)):
        return {"value": None, "status": "unavailable"}
    return {"value": float(value), "status": "ok"}


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return float(num / den)


def run_external_evaluation(
    dataset_id: str,
    *,
    label_column: str,
    mapping: dict[str, Any],
    settings: Settings | None = None,
    force: bool = False,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    batch = _require_completed_batch(dataset_id, cfg)
    mapping_ok = _normalise_mapping(mapping)
    if not label_column or not str(label_column).strip():
        raise ExternalEvaluationError("label_column is required.")

    report_path = _report_path(dataset_id, cfg)
    eval_root = evaluation_dir(dataset_id, cfg)
    lock_path = eval_root / EVAL_LOCK
    if report_path.is_file() and not force:
        raise ExternalEvaluationExistsError(dataset_id)

    if lock_path.is_file() and (
        lock_held_by_live_process(lock_path) or not can_clear_lock(force=force, lock_path=lock_path)
    ):
        raise ExternalEvaluationInProgressError(dataset_id)

    archived = None
    if force and eval_root.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archived = f"{ARCHIVE_PREFIX}{stamp}"
        dest = eval_root.parent / archived
        shutil.move(str(eval_root), str(dest))

    eval_root.mkdir(parents=True, exist_ok=True)
    try:
        write_owner_lock(lock_path, dataset_id)
    except FileExistsError as exc:
        raise ExternalEvaluationInProgressError(dataset_id) from exc

    try:
        return _run_external_evaluation_locked(
            dataset_id,
            label_column=label_column,
            mapping_ok=mapping_ok,
            cfg=cfg,
            batch=batch,
            archived=archived,
            report_path=report_path,
        )
    finally:
        release_owner_lock(lock_path)


def _run_external_evaluation_locked(
    dataset_id: str,
    *,
    label_column: str,
    mapping_ok: dict[str, str],
    cfg: Settings,
    batch: dict[str, Any],
    archived: str | None,
    report_path: Path,
) -> dict[str, Any]:
    pairs, stats = _iter_aligned_pairs(dataset_id, str(label_column).strip(), cfg)
    evaluated = stats["evaluated_rows"]
    if evaluated < MIN_EVALUATED_ROWS:
        raise ExternalEvaluationError(
            "Not enough scored rows with valid 0/1 labels to evaluate.",
            details=[{"field": "evaluated_rows", "message": str(evaluated)}],
        )

    y_true = np.array([p["y_true"] for p in pairs], dtype=int)
    y_pred = np.array([p["y_pred"] for p in pairs], dtype=int)
    ranking = np.array([p["ranking_score"] for p in pairs], dtype=float)
    counts = confusion_counts(y_true, y_pred)
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    fpr = _safe_div(fp, fp + tn)
    accuracy = _safe_div(tp + tn, evaluated)
    f1 = fbeta(precision or 0.0, recall or 0.0, 1.0) if precision is not None and recall is not None else None
    f2 = fbeta(precision or 0.0, recall or 0.0, 2.0) if precision is not None and recall is not None else None
    if precision is None or recall is None:
        f1 = None
        f2 = None
    elif precision == 0.0 and recall == 0.0:
        f1 = 0.0
        f2 = 0.0

    both_classes = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, ranking)) if both_classes else None
    roc_auc = float(roc_auc_score(y_true, ranking)) if both_classes else None

    risk_rows = []
    for level in RISK_LEVELS:
        subset = [p for p in pairs if p["risk_level"] == level]
        n = len(subset)
        actual_fraud = sum(p["y_true"] for p in subset)
        actual_non = n - actual_fraud
        risk_rows.append(
            {
                "risk_level": level,
                "total": n,
                "actual_fraud": int(actual_fraud),
                "actual_non_fraud": int(actual_non),
                "actual_fraud_rate": round((actual_fraud / n) * 100.0, 4) if n else None,
            }
        )

    scored = max(int(batch.get("processed_rows") or stats["scored_rows"]), stats["scored_rows"])
    coverage = round((evaluated / scored) * 100.0, 4) if scored else 0.0

    report = {
        "dataset_id": dataset_id,
        "batch_reference": {
            "engine": batch.get("engine") or ENGINE_BUSINESS_ID,
            "started_at": batch.get("started_at"),
            "completed_at": batch.get("completed_at"),
            "experiment_id": batch.get("experiment_id"),
            "threshold": batch.get("threshold"),
            "coverage": batch.get("coverage"),
        },
        "generated_at_utc": _utc_now(),
        "label_column": str(label_column).strip(),
        "mapping": mapping_ok,
        "status": "completed",
        "alignment": {
            "scored_rows": stats["scored_rows"],
            "valid_labels_in_file": stats["valid_labels_in_file"],
            "evaluated_rows": evaluated,
            "excluded_missing_label": stats["excluded_missing_label"],
            "excluded_invalid_label": stats["excluded_invalid_label"],
            "unscored_with_valid_label": stats["unscored_with_valid_label"],
            "evaluation_coverage_pct": coverage,
        },
        "confusion_matrix": counts,
        "metrics": {
            "precision": _metric_or_unavailable(precision, precision is not None),
            "recall": _metric_or_unavailable(recall, recall is not None),
            "f1": _metric_or_unavailable(f1, f1 is not None),
            "f2": _metric_or_unavailable(f2, f2 is not None),
            "accuracy": _metric_or_unavailable(accuracy, accuracy is not None),
            "specificity": _metric_or_unavailable(specificity, specificity is not None),
            "false_positive_rate": _metric_or_unavailable(fpr, fpr is not None),
            "pr_auc": _metric_or_unavailable(pr_auc, both_classes),
            "roc_auc": _metric_or_unavailable(roc_auc, both_classes),
        },
        "both_classes_present": both_classes,
        "risk_level_evaluation": risk_rows,
        "previous_run_archived_as": archived,
        "score_note": SCORE_NOTE,
        "limits": [
            "Evaluation uses only scored rows with valid 0/1 labels aligned on row_index.",
            "Ground-truth labels are never used as model features.",
            "The stored binary prediction is compared as-is; the decision threshold is not re-optimised.",
            "PR-AUC / ROC-AUC use risk_score/100 from predictions.csv (discretised ranking), not raw predict_proba.",
            "Accuracy is a secondary indicator on imbalanced fraud data.",
            "Risk level is an engine output, not proof of fraud.",
            f"At most {MAX_EVALUATED_ROWS} scored labelled rows can be evaluated in one run (exact metrics).",
        ],
        "note": (
            "FRAUD/NON_FRAUD are model predictions. Ground truth is the selected CSV column "
            "after explicit 0/1 mapping. This report is not a confirmed fraud decision."
        ),
    }

    tmp_csv = _rows_path(dataset_id, cfg).with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["row_index", "y_true", "y_pred", "prediction", "risk_score", "risk_level"],
        )
        writer.writeheader()
        for p in pairs:
            writer.writerow(
                {
                    "row_index": p["row_index"],
                    "y_true": p["y_true"],
                    "y_pred": p["y_pred"],
                    "prediction": p["prediction"],
                    "risk_score": p["risk_score"],
                    "risk_level": p["risk_level"],
                }
            )
    os.replace(tmp_csv, _rows_path(dataset_id, cfg))
    _write_json(report_path, report)
    return report


def read_external_evaluation(dataset_id: str, settings: Settings | None = None) -> dict[str, Any]:
    path = _report_path(dataset_id, settings)
    if not path.is_file():
        raise ExternalEvaluationNotFoundError(dataset_id)
    return _read_json(path)


def evaluation_export_bytes(dataset_id: str, settings: Settings | None = None) -> bytes:
    report = read_external_evaluation(dataset_id, settings)
    return json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
