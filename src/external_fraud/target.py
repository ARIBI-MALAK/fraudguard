"""Target validation and explicit fraud / non-fraud mapping."""

from __future__ import annotations

import pandas as pd

from src.external_fraud.constants import (
    ALLOWED_TARGET_VALUES,
    TARGET_COLUMN,
    TARGET_LABEL_MAP,
    TARGET_VALUE_FRAUD,
    TARGET_VALUE_NON_FRAUD,
)


class TargetError(ValueError):
    """Raised when ``is_fraud`` contains unexpected values."""


def validate_target_series(series: pd.Series) -> pd.Series:
    """Ensure every value is in {0, 1}; return int64 series of 0/1 labels.

    Mapping (explicit, documented):
      * ``0`` → NON_FRAUDE (stored as integer ``0``)
      * ``1`` → FRAUDE (stored as integer ``1``)
    """
    if series.name not in (None, TARGET_COLUMN):
        # name may be None after selection; still validate values
        pass
    cleaned = pd.to_numeric(series, errors="coerce")
    if cleaned.isna().any():
        bad = int(cleaned.isna().sum())
        raise TargetError(f"{TARGET_COLUMN} contains {bad} non-numeric / null value(s)")
    as_int = cleaned.astype("int64")
    unexpected = sorted(set(as_int.unique()) - set(ALLOWED_TARGET_VALUES))
    if unexpected:
        raise TargetError(
            f"{TARGET_COLUMN} has unexpected value(s) {unexpected}; "
            f"allowed={sorted(ALLOWED_TARGET_VALUES)} "
            f"({TARGET_VALUE_NON_FRAUD}=NON_FRAUDE, {TARGET_VALUE_FRAUD}=FRAUDE)"
        )
    return as_int


def label_name(value: int) -> str:
    """Human-readable name for a validated target integer."""
    try:
        return TARGET_LABEL_MAP[int(value)]
    except KeyError as exc:
        raise TargetError(f"Unknown target value: {value}") from exc
