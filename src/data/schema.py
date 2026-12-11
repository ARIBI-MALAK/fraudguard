"""Schema definition and validation for the ULB Credit Card Fraud dataset.

The dataset has 31 columns:

* ``Time``     - seconds elapsed since the first transaction in the dataset
* ``V1..V28``  - anonymised numeric features (PCA components)
* ``Amount``   - transaction amount
* ``Class``    - target label: 0 = normal, 1 = fraud

``Class`` is the *target*. It is never part of the model input features, so the
feature list (``FEATURE_COLUMNS``) is kept separate from the target.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# --- Column definitions ----------------------------------------------------------

V_COLUMNS: list[str] = [f"V{i}" for i in range(1, 29)]

#: Model input columns, in the exact order expected by the model.
FEATURE_COLUMNS: list[str] = ["Time", *V_COLUMNS, "Amount"]

TARGET_COLUMN: str = "Class"

#: All columns of the real dataset.
EXPECTED_COLUMNS: list[str] = [*FEATURE_COLUMNS, TARGET_COLUMN]

VALID_CLASS_VALUES: tuple[int, ...] = (0, 1)

#: Columns that only exist in synthetic demo data. Finding one in a file that is
#: supposed to be the real dataset means the two have been mixed up.
SYNTHETIC_MARKER_COLUMNS: tuple[str, ...] = ("is_synthetic", "synthetic_profile")


# --- Validation results ----------------------------------------------------------


@dataclass(frozen=True)
class Issue:
    """A single problem found while validating or checking a dataset.

    ``severity`` is ``"error"`` (dataset unusable as-is) or ``"warning"``
    (worth knowing about, but not blocking).
    """

    code: str
    message: str
    severity: str = "error"

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "severity": self.severity, "message": self.message}


class DatasetError(Exception):
    """Base class for all dataset problems."""


class DatasetNotFoundError(DatasetError):
    """The dataset file does not exist."""


class DatasetSchemaError(DatasetError):
    """The dataset exists but does not match the expected schema."""

    def __init__(self, issues: list[Issue], source: str | None = None) -> None:
        self.issues = issues
        where = f" in '{source}'" if source else ""
        details = "\n".join(f"  - [{i.code}] {i.message}" for i in issues)
        super().__init__(f"Dataset schema validation failed{where}:\n{details}")


# --- Validation ------------------------------------------------------------------


def _is_numeric(series: pd.Series) -> bool:
    """True for int/float columns. Booleans are deliberately not accepted."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def check_columns(columns: list[str], require_target: bool = True) -> list[Issue]:
    """Check column *names* only (cheap - works on a header read without data)."""
    issues: list[Issue] = []
    present = set(columns)

    required = EXPECTED_COLUMNS if require_target else FEATURE_COLUMNS
    missing = [c for c in required if c not in present]
    if missing:
        issues.append(Issue("missing_columns", f"Missing required columns: {missing}"))

    allowed = set(EXPECTED_COLUMNS)
    unexpected = [c for c in columns if c not in allowed]
    synthetic_markers = [c for c in unexpected if c in SYNTHETIC_MARKER_COLUMNS]
    if synthetic_markers:
        issues.append(
            Issue(
                "synthetic_data_detected",
                f"Columns {synthetic_markers} only exist in SYNTHETIC demo data. "
                "Synthetic data must never be used as the real ULB dataset.",
            )
        )
    other_unexpected = [c for c in unexpected if c not in SYNTHETIC_MARKER_COLUMNS]
    if other_unexpected:
        issues.append(Issue("unexpected_columns", f"Unexpected columns: {other_unexpected}"))

    return issues


def validate_schema(df: pd.DataFrame, require_target: bool = True) -> list[Issue]:
    """Validate a DataFrame against the ULB schema and return all issues found.

    Checks: required/unexpected columns, numeric dtypes, invalid ``Class`` values
    and an empty dataset. Column order is not enforced (columns are selected by
    name). An empty list means the schema is valid.
    """
    issues = check_columns(list(df.columns), require_target=require_target)

    if len(df) == 0:
        issues.append(Issue("empty_dataset", "The dataset contains no rows."))

    # Data types: every expected column that is present must be numeric.
    columns_to_check = EXPECTED_COLUMNS if require_target else FEATURE_COLUMNS
    non_numeric: set[str] = set()
    for col in columns_to_check:
        if col not in df.columns:
            continue
        series = df[col]
        if _is_numeric(series):
            continue
        non_numeric.add(col)
        coerced = pd.to_numeric(series, errors="coerce")
        bad_mask = coerced.isna() & series.notna()
        examples = series[bad_mask].astype(str).unique()[:3].tolist()
        issues.append(
            Issue(
                "invalid_dtype",
                f"Column '{col}' must be numeric but has dtype '{series.dtype}' "
                f"({int(bad_mask.sum())} non-numeric values, e.g. {examples}).",
            )
        )

    # Target values: only 0 and 1 are valid.
    if TARGET_COLUMN in df.columns and TARGET_COLUMN not in non_numeric:
        target = df[TARGET_COLUMN]
        invalid = ~target.isin(VALID_CLASS_VALUES)
        if invalid.any():
            n_nan = int(target.isna().sum())
            bad_values = sorted(target[invalid & target.notna()].unique().tolist())[:10]
            issues.append(
                Issue(
                    "invalid_class_values",
                    f"'{TARGET_COLUMN}' must contain only {list(VALID_CLASS_VALUES)}; "
                    f"found {int(invalid.sum())} invalid entries "
                    f"(other values: {bad_values}, missing: {n_nan}).",
                )
            )

    return issues


def assert_valid_schema(
    df: pd.DataFrame, require_target: bool = True, source: str | None = None
) -> None:
    """Raise :class:`DatasetSchemaError` if the DataFrame schema is invalid."""
    issues = validate_schema(df, require_target=require_target)
    if issues:
        raise DatasetSchemaError(issues, source=source)
