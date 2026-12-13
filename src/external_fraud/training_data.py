"""Load and verify D5.1.1 external fraud artefacts for training (no CSV re-prep)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.external_fraud.constants import (
    FORBIDDEN_ORDINAL_CODE_COLUMNS,
    PII_COLUMNS,
    TARGET_COLUMN,
    TARGET_LABEL_MAP,
    fairness_feature_columns,
)
from src.external_fraud.training_constants import (
    EXPECTED_ENCODING_VERSION,
    EXPECTED_N_FEATURES_FULL,
    EXPECTED_N_FEATURES_NO_AGE_GENDER,
)


@dataclass
class ExternalTrainingData:
    """In-memory views of prepared artefacts (sources on disk unchanged)."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    feature_columns_full: list[str]
    feature_columns_no_age_gender: list[str]
    feature_manifest: dict[str, Any]
    preprocessing_metadata: dict[str, Any]
    split_metadata: dict[str, Any]
    processed_dir: Path

    @property
    def scale_pos_weight(self) -> float:
        n_pos = int(self.y_train.sum())
        n_neg = int(len(self.y_train) - n_pos)
        if n_pos <= 0:
            raise ValueError("No positive (fraud) labels in train — cannot compute scale_pos_weight")
        return float(n_neg) / float(n_pos)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_xy(
    features_path: Path,
    labels_path: Path,
    expected_columns: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    X = pd.read_parquet(features_path)
    y_df = pd.read_parquet(labels_path)
    if list(X.columns) != expected_columns:
        raise ValueError(
            f"Feature column mismatch in {features_path.name}:\n"
            f" got={list(X.columns)[:5]}… ({len(X.columns)})\n"
            f" expected first={expected_columns[:5]}… ({len(expected_columns)})"
        )
    if list(y_df.columns) != [TARGET_COLUMN]:
        raise ValueError(f"Labels in {labels_path.name} must be single column {TARGET_COLUMN}")
    if len(X) != len(y_df):
        raise ValueError(f"Row count mismatch {features_path.name}: X={len(X)} y={len(y_df)}")
    y = y_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    unexpected = sorted(set(np.unique(y)) - {0, 1})
    if unexpected:
        raise ValueError(f"Unexpected label values in {labels_path.name}: {unexpected}")
    banned = set(PII_COLUMNS) | {TARGET_COLUMN} | set(FORBIDDEN_ORDINAL_CODE_COLUMNS)
    overlap = banned.intersection(X.columns)
    if overlap:
        raise ValueError(f"Forbidden columns in features {features_path.name}: {sorted(overlap)}")
    return X, y


def load_external_training_data(processed_dir: str | Path) -> ExternalTrainingData:
    """Load parquet artefacts and verify D5.1.1 contract."""
    root = Path(processed_dir)
    if not root.is_dir():
        raise FileNotFoundError(root)

    feature_manifest = _read_json(root / "feature_manifest.json")
    preprocessing_metadata = _read_json(root / "preprocessing_metadata.json")
    split_metadata = _read_json(root / "split_metadata.json")

    encoding = feature_manifest.get("encoding_version") or preprocessing_metadata.get(
        "preprocessor", {}
    ).get("encoding_version")
    if encoding != EXPECTED_ENCODING_VERSION:
        raise ValueError(
            f"Expected encoding_version={EXPECTED_ENCODING_VERSION!r}, got {encoding!r}"
        )

    full_cols = list(feature_manifest["allowed_features"])
    if len(full_cols) != EXPECTED_N_FEATURES_FULL:
        raise ValueError(
            f"Expected {EXPECTED_N_FEATURES_FULL} FULL features, got {len(full_cols)}"
        )
    no_demo_cols = fairness_feature_columns(full_cols, "NO_AGE_GENDER")
    if len(no_demo_cols) != EXPECTED_N_FEATURES_NO_AGE_GENDER:
        raise ValueError(
            f"Expected {EXPECTED_N_FEATURES_NO_AGE_GENDER} NO_AGE_GENDER features, "
            f"got {len(no_demo_cols)}"
        )

    mapping = feature_manifest.get("target", {}).get("mapping", {})
    if mapping.get("0") != TARGET_LABEL_MAP[0] or mapping.get("1") != TARGET_LABEL_MAP[1]:
        raise ValueError(f"Target mapping mismatch: {mapping}")

    X_train, y_train = _load_xy(
        root / "train_features.parquet", root / "train_labels.parquet", full_cols
    )
    X_val, y_val = _load_xy(
        root / "validation_features.parquet", root / "validation_labels.parquet", full_cols
    )
    X_test, y_test = _load_xy(
        root / "test_features.parquet", root / "test_labels.parquet", full_cols
    )

    # Split sizes should match split_metadata when present.
    rows = split_metadata.get("rows", {})
    for key, n in (("train", len(X_train)), ("validation", len(X_val)), ("test", len(X_test))):
        expected = rows.get(key)
        if expected is not None and int(expected) != n:
            raise ValueError(f"split_metadata rows[{key}]={expected} but loaded {n}")

    return ExternalTrainingData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_columns_full=full_cols,
        feature_columns_no_age_gender=no_demo_cols,
        feature_manifest=feature_manifest,
        preprocessing_metadata=preprocessing_metadata,
        split_metadata=split_metadata,
        processed_dir=root,
    )


def matrix_float32(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Copy selected columns to a contiguous float32 matrix (artefacts untouched)."""
    return np.ascontiguousarray(frame.loc[:, columns].to_numpy(dtype=np.float32))
