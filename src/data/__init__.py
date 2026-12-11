"""Data layer: loading, schema validation, quality checks, synthetic data."""

from src.data.loader import load_dataset, split_features_target
from src.data.quality import QualityReport, check_data_quality
from src.data.schema import (
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    DatasetError,
    DatasetNotFoundError,
    DatasetSchemaError,
    validate_schema,
)
from src.data.synthetic import generate_synthetic_transactions, to_api_payloads

__all__ = [
    "EXPECTED_COLUMNS",
    "FEATURE_COLUMNS",
    "TARGET_COLUMN",
    "DatasetError",
    "DatasetNotFoundError",
    "DatasetSchemaError",
    "QualityReport",
    "check_data_quality",
    "generate_synthetic_transactions",
    "load_dataset",
    "split_features_target",
    "to_api_payloads",
    "validate_schema",
]
