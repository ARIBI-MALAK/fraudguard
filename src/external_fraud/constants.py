"""Explicit feature contract for the external fraud engine (D5.1 / D5.1.1).

D5.1.1 removes artificial integer ordinal codes for categoricals.
Low-cardinality fields are one-hot encoded; high-cardinality merchant/job use
frequency features only (no numeric category codes).
"""

from __future__ import annotations

from typing import Final

# --- Paths (relative to project root) -------------------------------------------

DEFAULT_TRAIN_CSV: Final[str] = "data/raw/external/fraudTrain.csv"
DEFAULT_TEST_CSV: Final[str] = "data/raw/external/fraudTest.csv"
DEFAULT_OUTPUT_DIR: Final[str] = "data/processed/external_fraud"

# --- Target --------------------------------------------------------------------

TARGET_COLUMN: Final[str] = "is_fraud"

# Explicit mapping verified against observed values {0, 1} in D5.0.
# Unexpected values must raise — never silently coerce.
TARGET_LABEL_MAP: Final[dict[int, str]] = {
    0: "NON_FRAUDE",
    1: "FRAUDE",
}
TARGET_VALUE_NON_FRAUD: Final[int] = 0
TARGET_VALUE_FRAUD: Final[int] = 1
ALLOWED_TARGET_VALUES: Final[frozenset[int]] = frozenset(TARGET_LABEL_MAP.keys())

# --- Columns never used as model features --------------------------------------

PII_COLUMNS: Final[tuple[str, ...]] = (
    "first",
    "last",
    "street",
    "dob",  # used only to derive age, then discarded
)

IDENTIFIER_COLUMNS: Final[tuple[str, ...]] = (
    "Unnamed: 0",
    "trans_num",
    "cc_num",  # sensitive identifier — never used raw
)

TEMPORAL_RAW_COLUMNS: Final[tuple[str, ...]] = (
    "trans_date_trans_time",  # source for hour/dayofweek/month only
    "unix_time",  # intentionally unused (redundant + skewed epoch — see report)
)

GEO_RAW_COLUMNS: Final[tuple[str, ...]] = (
    "lat",
    "long",
    "merch_lat",
    "merch_long",  # used only to derive distance_client_merchant
)

UNUSED_RAW_COLUMNS: Final[tuple[str, ...]] = (
    "city",
    "zip",
)

EXCLUDED_COLUMNS: Final[tuple[str, ...]] = (
    TARGET_COLUMN,
    *PII_COLUMNS,
    *IDENTIFIER_COLUMNS,
    *TEMPORAL_RAW_COLUMNS,
    *GEO_RAW_COLUMNS,
    *UNUSED_RAW_COLUMNS,
)

# --- Columns read from CSV (minimal set for streaming prep) --------------------

RAW_READ_COLUMNS: Final[tuple[str, ...]] = (
    "trans_date_trans_time",
    "merchant",
    "category",
    "amt",
    "gender",
    "state",
    "lat",
    "long",
    "city_pop",
    "job",
    "dob",
    "merch_lat",
    "merch_long",
    TARGET_COLUMN,
)

# Raw business fields required at inference time (no label, no optional PII extras).
RAW_INFERENCE_COLUMNS: Final[tuple[str, ...]] = tuple(
    c for c in RAW_READ_COLUMNS if c != TARGET_COLUMN
)

# Neutral business identifier returned in API-style dicts (no internal model family).
ENGINE_BUSINESS_ID: Final[str] = "external_business_fraud"

# Risk level boundaries on integer risk_score = round(raw_score * 100).
# LOW [0,25) | MEDIUM [25,50) | HIGH [50,75) | CRITICAL [75,100]
RISK_LEVEL_BOUNDARIES: Final[tuple[int, int, int]] = (25, 50, 75)
RISK_LEVELS: Final[tuple[str, ...]] = ("LOW", "MEDIUM", "HIGH", "CRITICAL")

DEFAULT_MODEL_BUNDLE: Final[str] = "models/external_fraud/external_fraud_model.joblib"
DEFAULT_PREPROCESSOR_ARTIFACT: Final[str] = "data/processed/external_fraud/preprocessor.joblib"
DEFAULT_MODEL_METADATA: Final[str] = "models/external_fraud/external_model_metadata.json"

# --- Numeric / frequency features (fixed names) --------------------------------

NUMERIC_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "amt",
    "city_pop",
    "hour",
    "dayofweek",
    "month",
    "distance_client_merchant",
    "age",
    "merchant_freq",
    "job_freq",
)

# One-hot sources (low cardinality). Column names become ``{col}__{level}``.
ONEHOT_CATEGORICAL_COLUMNS: Final[tuple[str, ...]] = (
    "gender",
    "category",
    "state",
)

# High cardinality: frequency encoding only — no integer codes, no dense one-hot.
FREQUENCY_CATEGORICAL_COLUMNS: Final[tuple[str, ...]] = (
    "merchant",
    "job",
)

# All raw categorical fields touched by the preprocessor.
CATEGORICAL_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    *ONEHOT_CATEGORICAL_COLUMNS,
    *FREQUENCY_CATEGORICAL_COLUMNS,
)

# Forbidden residual names from the D5.1 ordinal scheme (must never reappear).
FORBIDDEN_ORDINAL_CODE_COLUMNS: Final[tuple[str, ...]] = (
    "gender_code",
    "category_code",
    "state_code",
    "merchant_code",
    "job_code",
)

# Base numeric columns always present; one-hot columns are appended at fit time.
# ``ALLOWED_FEATURE_COLUMNS`` remains the numeric/freq core for documentation;
# the fitted preprocessor exposes the full dynamic list via ``feature_columns_``.
ALLOWED_FEATURE_COLUMNS: Final[tuple[str, ...]] = NUMERIC_FEATURE_COLUMNS

# Fairness evaluation subsets for D5.2 (documented; not applied automatically).
FAIRNESS_DROP_COLUMNS_PREFIXES: Final[tuple[str, ...]] = (
    "age",
    "gender__",
)
FAIRNESS_PROTOCOL_SETS: Final[tuple[str, ...]] = (
    "FULL",  # all prepared features
    "NO_AGE_GENDER",  # drop age + gender__* one-hots
)

# --- Encoding hyper-parameters (fit on train only) -----------------------------

RARE_CATEGORY_TOKEN: Final[str] = "__RARE__"
UNKNOWN_CATEGORY_TOKEN: Final[str] = "__UNKNOWN__"
ONEHOT_SEPARATOR: Final[str] = "__"
DEFAULT_RARE_MIN_COUNT: Final[int] = 50
DEFAULT_VALIDATION_FRACTION: Final[float] = 0.15
DEFAULT_CHUNK_SIZE: Final[int] = 100_000
DEFAULT_RANDOM_SEED: Final[int] = 42

# Artefact filenames
TRAIN_FEATURES_FILE: Final[str] = "train_features.parquet"
VALIDATION_FEATURES_FILE: Final[str] = "validation_features.parquet"
TEST_FEATURES_FILE: Final[str] = "test_features.parquet"
TRAIN_LABELS_FILE: Final[str] = "train_labels.parquet"
VALIDATION_LABELS_FILE: Final[str] = "validation_labels.parquet"
TEST_LABELS_FILE: Final[str] = "test_labels.parquet"
FEATURE_MANIFEST_FILE: Final[str] = "feature_manifest.json"
PREPROCESSING_METADATA_FILE: Final[str] = "preprocessing_metadata.json"
SPLIT_METADATA_FILE: Final[str] = "split_metadata.json"
PREPROCESSOR_FILE: Final[str] = "preprocessor.joblib"


def onehot_column_name(source: str, level: str) -> str:
    """Stable one-hot column name ``source__level`` (sanitised)."""
    safe_level = str(level).replace(ONEHOT_SEPARATOR, "_")
    return f"{source}{ONEHOT_SEPARATOR}{safe_level}"


def fairness_feature_columns(all_columns: list[str] | tuple[str, ...], set_name: str) -> list[str]:
    """Return column subset for a fairness protocol variant (no mutation of artefacts)."""
    cols = list(all_columns)
    if set_name == "FULL":
        return cols
    if set_name == "NO_AGE_GENDER":
        return [
            c
            for c in cols
            if c != "age" and not c.startswith("gender__")
        ]
    raise ValueError(f"Unknown fairness set: {set_name!r}; expected one of {FAIRNESS_PROTOCOL_SETS}")
