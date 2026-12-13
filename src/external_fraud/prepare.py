"""Orchestrate external fraud data preparation (no ML training)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.report import file_sha256
from src.external_fraud.constants import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RARE_MIN_COUNT,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VALIDATION_FRACTION,
    EXCLUDED_COLUMNS,
    FAIRNESS_PROTOCOL_SETS,
    FEATURE_MANIFEST_FILE,
    FORBIDDEN_ORDINAL_CODE_COLUMNS,
    FREQUENCY_CATEGORICAL_COLUMNS,
    IDENTIFIER_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    ONEHOT_CATEGORICAL_COLUMNS,
    PII_COLUMNS,
    PREPROCESSING_METADATA_FILE,
    PREPROCESSOR_FILE,
    RAW_READ_COLUMNS,
    SPLIT_METADATA_FILE,
    TARGET_COLUMN,
    TARGET_LABEL_MAP,
    TEST_FEATURES_FILE,
    TEST_LABELS_FILE,
    TRAIN_FEATURES_FILE,
    TRAIN_LABELS_FILE,
    VALIDATION_FEATURES_FILE,
    VALIDATION_LABELS_FILE,
)
from src.external_fraud.features import derive_engineered_frame
from src.external_fraud.fit_stats import TrainFitAccumulator
from src.external_fraud.preprocessor import ExternalFraudPreprocessor
from src.external_fraud.splitting import (
    assert_no_temporal_overlap,
    determine_temporal_cut,
    iter_raw_chunks,
    split_metadata_dict,
)


class _ParquetSplitWriter:
    """Append feature/label rows to a parquet file in streaming fashion."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._writer: pq.ParquetWriter | None = None
        self.rows = 0

    def write(self, frame: pd.DataFrame) -> None:
        if frame.empty:
            return
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(self.path, table.schema)
        self._writer.write_table(table)
        self.rows += len(frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def run_external_preparation(
    train_csv: str | os.PathLike[str] = DEFAULT_TRAIN_CSV,
    test_csv: str | os.PathLike[str] = DEFAULT_TEST_CSV,
    output_dir: str | os.PathLike[str] = DEFAULT_OUTPUT_DIR,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    rare_min_count: int = DEFAULT_RARE_MIN_COUNT,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Prepare train/validation/test feature artefacts from the external CSVs.

    The official ``fraudTest.csv`` is never used for fitting. ``fraudTrain.csv`` is
    cut chronologically into train + validation. Sources are read-only.
    """
    train_path = Path(train_csv)
    test_path = Path(test_csv)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not train_path.is_file():
        raise FileNotFoundError(train_path)
    if not test_path.is_file():
        raise FileNotFoundError(test_path)

    sha_train_before = file_sha256(train_path)
    sha_test_before = file_sha256(test_path)

    cut = determine_temporal_cut(
        str(train_path),
        validation_fraction=validation_fraction,
        chunk_size=chunk_size,
    )

    # --- Pass 1: accumulate train-only fit statistics -------------------------
    accumulator = TrainFitAccumulator(rare_min_count=rare_min_count)
    for raw in iter_raw_chunks(str(train_path), chunk_size=chunk_size):
        engineered = derive_engineered_frame(raw)
        train_part = engineered[engineered["trans_ts"] < cut.validation_start_epoch]
        accumulator.update(train_part)

    preprocessor = accumulator.to_preprocessor()

    # --- Pass 2: transform fraudTrain → train / validation artefacts ----------
    writers = {
        "train_features": _ParquetSplitWriter(out_dir / TRAIN_FEATURES_FILE),
        "validation_features": _ParquetSplitWriter(out_dir / VALIDATION_FEATURES_FILE),
        "train_labels": _ParquetSplitWriter(out_dir / TRAIN_LABELS_FILE),
        "validation_labels": _ParquetSplitWriter(out_dir / VALIDATION_LABELS_FILE),
        "test_features": _ParquetSplitWriter(out_dir / TEST_FEATURES_FILE),
        "test_labels": _ParquetSplitWriter(out_dir / TEST_LABELS_FILE),
    }

    train_ts_min = train_ts_max = None
    val_ts_min = val_ts_max = None
    train_fraud = validation_fraud = 0
    train_rows = validation_rows = 0

    for raw in iter_raw_chunks(str(train_path), chunk_size=chunk_size):
        engineered = derive_engineered_frame(raw)
        is_val = engineered["trans_ts"] >= cut.validation_start_epoch
        for split_name, mask in (("train", ~is_val), ("validation", is_val)):
            part = engineered.loc[mask]
            if part.empty:
                continue
            features = preprocessor.transform(part)
            labels = pd.DataFrame({TARGET_COLUMN: part[TARGET_COLUMN].astype("int64")})
            _assert_feature_contract(features, preprocessor.feature_columns_)

            ts_min = int(part["trans_ts"].min())
            ts_max = int(part["trans_ts"].max())
            fraud_sum = int(part[TARGET_COLUMN].sum())
            n = len(part)

            if split_name == "train":
                writers["train_features"].write(features)
                writers["train_labels"].write(labels)
                train_ts_min = ts_min if train_ts_min is None else min(train_ts_min, ts_min)
                train_ts_max = ts_max if train_ts_max is None else max(train_ts_max, ts_max)
                train_fraud += fraud_sum
                train_rows += n
            else:
                writers["validation_features"].write(features)
                writers["validation_labels"].write(labels)
                val_ts_min = ts_min if val_ts_min is None else min(val_ts_min, ts_min)
                val_ts_max = ts_max if val_ts_max is None else max(val_ts_max, ts_max)
                validation_fraud += fraud_sum
                validation_rows += n

    # --- Pass 3: transform fraudTest (fit never sees these rows) --------------
    test_ts_min = test_ts_max = None
    test_fraud = test_rows = 0
    for raw in iter_raw_chunks(str(test_path), chunk_size=chunk_size):
        engineered = derive_engineered_frame(raw)
        features = preprocessor.transform(engineered)
        labels = pd.DataFrame({TARGET_COLUMN: engineered[TARGET_COLUMN].astype("int64")})
        _assert_feature_contract(features, preprocessor.feature_columns_)
        writers["test_features"].write(features)
        writers["test_labels"].write(labels)
        ts_min = int(engineered["trans_ts"].min())
        ts_max = int(engineered["trans_ts"].max())
        test_ts_min = ts_min if test_ts_min is None else min(test_ts_min, ts_min)
        test_ts_max = ts_max if test_ts_max is None else max(test_ts_max, ts_max)
        test_fraud += int(engineered[TARGET_COLUMN].sum())
        test_rows += len(engineered)

    for w in writers.values():
        w.close()

    assert_no_temporal_overlap(train_ts_max, val_ts_min, val_ts_max, test_ts_min)

    sha_train_after = file_sha256(train_path)
    sha_test_after = file_sha256(test_path)
    if sha_train_before != sha_train_after or sha_test_before != sha_test_after:
        raise RuntimeError("Source CSV SHA-256 changed during preparation — aborting")

    preprocessor_path = out_dir / PREPROCESSOR_FILE
    preprocessor.save(str(preprocessor_path))

    train_fraud_rate = (train_fraud / train_rows) if train_rows else 0.0
    validation_fraud_rate = (validation_fraud / validation_rows) if validation_rows else 0.0
    test_fraud_rate = (test_fraud / test_rows) if test_rows else 0.0

    split_meta = split_metadata_dict(
        cut,
        train_rows=train_rows,
        validation_rows=validation_rows,
        test_rows=test_rows,
        train_ts_min=train_ts_min,
        train_ts_max=train_ts_max,
        validation_ts_min=val_ts_min,
        validation_ts_max=val_ts_max,
        test_ts_min=test_ts_min,
        test_ts_max=test_ts_max,
        train_csv=str(train_path).replace("\\", "/"),
        test_csv=str(test_path).replace("\\", "/"),
        train_fraud_rate=train_fraud_rate,
        validation_fraud_rate=validation_fraud_rate,
        test_fraud_rate=test_fraud_rate,
    )
    split_meta["source_sha256"] = {
        "fraudTrain.csv": sha_train_after,
        "fraudTest.csv": sha_test_after,
    }
    split_meta["generated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    feature_cols = list(preprocessor.feature_columns_)
    n_features = len(feature_cols)
    # Dense float64 estimate for the largest split (train).
    est_train_bytes = int(train_rows) * n_features * 8
    feature_manifest = {
        "generated_at_utc": split_meta["generated_at_utc"],
        "encoding_version": "d5_1_1_onehot_freq",
        "allowed_features": feature_cols,
        "n_features": n_features,
        "numeric_base_features": list(NUMERIC_FEATURE_COLUMNS),
        "onehot_sources": list(ONEHOT_CATEGORICAL_COLUMNS),
        "frequency_sources": list(FREQUENCY_CATEGORICAL_COLUMNS),
        "forbidden_ordinal_codes": list(FORBIDDEN_ORDINAL_CODE_COLUMNS),
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "pii_columns": list(PII_COLUMNS),
        "identifier_columns": list(IDENTIFIER_COLUMNS),
        "raw_read_columns": list(RAW_READ_COLUMNS),
        "target": {
            "column": TARGET_COLUMN,
            "mapping": {str(k): v for k, v in TARGET_LABEL_MAP.items()},
            "storage": "int64 0/1 in *_labels.parquet",
        },
        "derived": {
            "hour_dayofweek_month": "from trans_date_trans_time",
            "distance_client_merchant": "haversine_km(lat/long, merch_lat/merch_long)",
            "age": "years from dob to trans_date_trans_time; dob not retained",
            "onehot": "gender/category/state → 0/1 columns source__level (train vocab + __UNKNOWN__)",
            "merchant_freq_job_freq": "train relative frequency after rare collapse (no ordinal codes)",
        },
        "memory_estimate": {
            "dtype_assumption": "float64 dense",
            "train_rows": train_rows,
            "n_features": n_features,
            "train_matrix_bytes_approx": est_train_bytes,
            "train_matrix_mib_approx": round(est_train_bytes / (1024 * 1024), 2),
        },
        "fairness_protocol": {
            "sets": list(FAIRNESS_PROTOCOL_SETS),
            "note": (
                "D5.2 should train FULL vs NO_AGE_GENDER (drop age + gender__*); "
                "age/gender are retained in artefacts — not auto-removed in D5.1.1"
            ),
            "columns": {
                name: preprocessor.fairness_columns(name) for name in FAIRNESS_PROTOCOL_SETS
            },
        },
        "unix_time": "excluded (redundant with calendar features; shifted epoch)",
        "bias_notes": [
            "gender, age, state, job, city_pop are demographic / geographic proxies — "
            "monitor disparate impact before production use",
            "merchant prefix 'fraud_' is synthetic naming, not a label leak",
        ],
    }

    prep_meta = {
        "generated_at_utc": split_meta["generated_at_utc"],
        "preprocessor_file": PREPROCESSOR_FILE,
        "rare_min_count": rare_min_count,
        "chunk_size": chunk_size,
        "validation_fraction": validation_fraction,
        "preprocessor": preprocessor.describe(),
        "artefacts": {
            "train_features": TRAIN_FEATURES_FILE,
            "validation_features": VALIDATION_FEATURES_FILE,
            "test_features": TEST_FEATURES_FILE,
            "train_labels": TRAIN_LABELS_FILE,
            "validation_labels": VALIDATION_LABELS_FILE,
            "test_labels": TEST_LABELS_FILE,
            "feature_manifest": FEATURE_MANIFEST_FILE,
            "preprocessing_metadata": PREPROCESSING_METADATA_FILE,
            "split_metadata": SPLIT_METADATA_FILE,
        },
        "regeneration": {
            "command": (
                "python scripts/prepare_external_fraud.py "
                f"--train {train_path.as_posix()} --test {test_path.as_posix()} "
                f"--out {out_dir.as_posix()} --validation-fraction {validation_fraction} "
                f"--rare-min-count {rare_min_count} --chunk-size {chunk_size}"
            )
        },
        "source_sha256_unchanged": True,
    }

    _write_json(out_dir / SPLIT_METADATA_FILE, split_meta)
    _write_json(out_dir / FEATURE_MANIFEST_FILE, feature_manifest)
    _write_json(out_dir / PREPROCESSING_METADATA_FILE, prep_meta)

    return {
        "output_dir": str(out_dir),
        "split_metadata": split_meta,
        "feature_manifest": feature_manifest,
        "preprocessing_metadata": prep_meta,
        "rows": {
            "train": train_rows,
            "validation": validation_rows,
            "test": test_rows,
        },
    }


def _assert_feature_contract(
    features: pd.DataFrame,
    expected_columns: tuple[str, ...] | list[str],
) -> None:
    if list(features.columns) != list(expected_columns):
        raise AssertionError(
            f"Feature columns mismatch:\n got={list(features.columns)}\n"
            f"expected={list(expected_columns)}"
        )
    banned = (
        set(EXCLUDED_COLUMNS)
        | {TARGET_COLUMN}
        | set(PII_COLUMNS)
        | set(IDENTIFIER_COLUMNS)
        | set(FORBIDDEN_ORDINAL_CODE_COLUMNS)
    )
    overlap = banned.intersection(features.columns)
    if overlap:
        raise AssertionError(f"Forbidden columns present in features: {sorted(overlap)}")
    # One-hot columns must be binary {0,1}.
    for col in features.columns:
        if "__" in col:
            uniq = set(pd.unique(features[col]))
            if not uniq.issubset({0, 1}):
                raise AssertionError(f"One-hot column {col} has non-binary values: {uniq}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
