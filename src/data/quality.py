"""Data quality checks for the ULB dataset.

Everything here is *read-only reporting*. Nothing is dropped, imputed or
modified - in particular duplicate rows are only counted and reported. Whether
to remove them is a decision for the preprocessing phase, made with the numbers
in front of us.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.data.schema import (
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    VALID_CLASS_VALUES,
    Issue,
    validate_schema,
)


@dataclass
class QualityReport:
    """Result of :func:`check_data_quality`."""

    n_rows: int
    n_columns: int
    issues: list[Issue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def is_valid(self) -> bool:
        """True when there are no blocking errors (warnings are allowed)."""
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "is_valid": self.is_valid,
            "issues": [i.to_dict() for i in self.issues],
            "stats": self.stats,
        }


def _numeric_expected_columns(df: pd.DataFrame) -> list[str]:
    """Expected columns that are present and numeric (safe for numeric checks)."""
    return [
        c
        for c in EXPECTED_COLUMNS
        if c in df.columns
        and pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
    ]


def check_data_quality(df: pd.DataFrame) -> QualityReport:
    """Run all quality checks and return a :class:`QualityReport`.

    Blocking problems (schema errors, invalid Class values) are errors. Everything
    else (missing values, duplicates, infinities, negative amounts, single-class
    data) is a warning.
    """
    report = QualityReport(n_rows=len(df), n_columns=df.shape[1])
    report.issues.extend(validate_schema(df))
    stats = report.stats

    # --- Missing values (all columns that are present) ---
    missing = df.isna().sum()
    missing_nonzero = {str(c): int(n) for c, n in missing.items() if n > 0}
    stats["missing_values_total"] = int(missing.sum())
    stats["missing_values_by_column"] = missing_nonzero
    if missing_nonzero:
        report.issues.append(
            Issue(
                "missing_values",
                f"{stats['missing_values_total']} missing values in "
                f"{len(missing_nonzero)} column(s): {missing_nonzero}",
                "warning",
            )
        )

    # --- Duplicate rows (reported only, never removed) ---
    duplicated = df.duplicated(keep="first")
    n_dup = int(duplicated.sum())
    stats["duplicate_rows"] = n_dup
    stats["duplicate_rows_pct"] = round(100 * n_dup / len(df), 4) if len(df) else 0.0
    if TARGET_COLUMN in df.columns:
        stats["duplicate_rows_by_class"] = {
            str(k): int(v) for k, v in df.loc[duplicated, TARGET_COLUMN].value_counts(dropna=False).items()
        }
    if n_dup:
        report.issues.append(
            Issue(
                "duplicate_rows",
                f"{n_dup} duplicate rows ({stats['duplicate_rows_pct']}%) "
                "(counted after the first occurrence; NOT removed).",
                "warning",
            )
        )

    # --- Numeric sanity: infinities, negative Time/Amount ---
    numeric_cols = _numeric_expected_columns(df)
    if numeric_cols:
        values = df[numeric_cols].to_numpy(dtype="float64", na_value=np.nan)
        inf_by_col = {
            col: int(n)
            for col, n in zip(numeric_cols, np.isinf(values).sum(axis=0))
            if n > 0
        }
        stats["infinite_values_by_column"] = inf_by_col
        if inf_by_col:
            report.issues.append(
                Issue("infinite_values", f"Infinite values found: {inf_by_col}", "warning")
            )
    for col in ("Time", "Amount"):
        if col in numeric_cols:
            n_neg = int((df[col] < 0).sum())
            stats[f"negative_{col.lower()}_count"] = n_neg
            if n_neg:
                report.issues.append(
                    Issue(f"negative_{col.lower()}", f"{n_neg} rows with negative {col}.", "warning")
                )

    # --- Target distribution (only over valid 0/1 values) ---
    if TARGET_COLUMN in df.columns:
        valid_target = df.loc[df[TARGET_COLUMN].isin(VALID_CLASS_VALUES), TARGET_COLUMN]
        counts = {int(k): int(v) for k, v in valid_target.value_counts().items()}
        n_normal = counts.get(0, 0)
        n_fraud = counts.get(1, 0)
        stats["class_counts"] = {"0": n_normal, "1": n_fraud}
        total_valid = n_normal + n_fraud
        stats["fraud_rate_pct"] = round(100 * n_fraud / total_valid, 4) if total_valid else None
        stats["imbalance_ratio_normal_per_fraud"] = (
            round(n_normal / n_fraud, 2) if n_fraud else None
        )
        if total_valid and (n_normal == 0 or n_fraud == 0):
            report.issues.append(
                Issue(
                    "single_class",
                    "Only one class is present; a classifier cannot be trained or evaluated.",
                    "warning",
                )
            )

    stats["feature_columns_present"] = [c for c in FEATURE_COLUMNS if c in df.columns]
    return report
