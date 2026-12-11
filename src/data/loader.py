"""Loader for the real ULB Credit Card Fraud dataset.

The loader is strictly read-only: the CSV is opened for reading and never
modified. It does not clean, de-duplicate or transform anything - it only loads
and validates. Quality problems (missing values, duplicates...) are reported by
:mod:`src.data.quality`, and any cleaning is a separate, explicit decision.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from src.config import get_settings
from src.data.schema import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    DatasetError,
    DatasetNotFoundError,
    DatasetSchemaError,
    Issue,
    assert_valid_schema,
    check_columns,
)

DOWNLOAD_HELP = (
    "To get the dataset:\n"
    "  1. Open https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (free Kaggle account needed).\n"
    "  2. Download and extract 'creditcard.csv' (about 150 MB).\n"
    "  3. Place it at: {path}\n"
    "Alternatively set DATASET_PATH in your .env file to its location."
)


def resolve_dataset_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Return the dataset path: the given one, or DATASET_PATH from the settings."""
    return Path(path) if path is not None else get_settings().dataset_path


def load_dataset(
    path: str | os.PathLike[str] | None = None,
    validate: bool = True,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load the ULB dataset from CSV into a DataFrame.

    Args:
        path: CSV location. Defaults to ``DATASET_PATH`` (``data/raw/creditcard.csv``).
        validate: Check the schema (columns, dtypes, Class values) after loading.
        nrows: Read only the first N rows (handy for quick tests).

    Raises:
        DatasetNotFoundError: the file does not exist.
        DatasetSchemaError: the columns/dtypes/Class values are invalid.
        DatasetError: the file is empty, unreadable or not a valid CSV.
    """
    csv_path = resolve_dataset_path(path)

    if not csv_path.exists():
        raise DatasetNotFoundError(
            f"Dataset file not found: {csv_path}\n" + DOWNLOAD_HELP.format(path=csv_path)
        )
    if not csv_path.is_file():
        raise DatasetError(f"Dataset path is not a file: {csv_path}")
    if csv_path.stat().st_size == 0:
        raise DatasetError(f"Dataset file is empty (0 bytes): {csv_path}")

    # 1) Cheap header check first, so a wrong file fails fast with a clear message.
    if validate:
        try:
            header = pd.read_csv(csv_path, nrows=0)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            raise DatasetError(f"Could not read '{csv_path}' as CSV: {exc}") from exc
        header_issues = check_columns(list(header.columns))
        if header_issues:
            raise DatasetSchemaError(header_issues, source=str(csv_path))

    # 2) Full read.
    try:
        df = pd.read_csv(csv_path, nrows=nrows)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DatasetError(f"Could not read '{csv_path}' as CSV: {exc}") from exc

    # 3) Full schema validation (dtypes, Class values, empty data).
    if validate:
        assert_valid_schema(df, source=str(csv_path))

    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a loaded dataset into input features ``X`` and target ``y``.

    ``X`` contains exactly ``FEATURE_COLUMNS`` (Time, V1..V28, Amount) in that
    order. The ``Class`` column is returned only as ``y`` and can never leak into ``X``.
    """
    missing = [c for c in [*FEATURE_COLUMNS, TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise DatasetSchemaError(
            [Issue("missing_columns", f"Missing required columns: {missing}")]
        )
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    assert TARGET_COLUMN not in X.columns  # safety net against target leakage
    return X, y
