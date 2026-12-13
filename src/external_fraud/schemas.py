"""Input contract for raw external fraud transactions (D5.3)."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from src.external_fraud.constants import RAW_INFERENCE_COLUMNS
from src.external_fraud.exceptions import InvalidTransactionError, MissingFieldError

# Extra CSV export fields that must not be passed to inference (``dob`` is required input).
FORBIDDEN_INFERENCE_INPUT: frozenset[str] = frozenset(
    {
        "first",
        "last",
        "street",
        "cc_num",
        "trans_num",
        "Unnamed: 0",
        "is_fraud",
        "city",
        "zip",
        "unix_time",
    }
)


def raw_transaction_field_docs() -> dict[str, str]:
    """Human-readable contract for documentation."""
    return {
        "trans_date_trans_time": "Transaction timestamp (YYYY-MM-DD HH:MM:SS).",
        "amt": "Transaction amount (>= 0).",
        "merchant": "Merchant label (used for merchant_freq after rare/unknown handling).",
        "category": "Spending category (one-hot with __UNKNOWN__ fallback).",
        "gender": "Cardholder gender code (typically F or M; other → __UNKNOWN__).",
        "state": "US state code (one-hot with __UNKNOWN__ fallback).",
        "city_pop": "City population integer.",
        "job": "Job title (used for job_freq after rare/unknown handling).",
        "dob": "Date of birth YYYY-MM-DD (required to compute age; never returned or logged).",
        "lat": "Customer latitude (WGS84).",
        "long": "Customer longitude (WGS84).",
        "merch_lat": "Merchant latitude (WGS84).",
        "merch_long": "Merchant longitude (WGS84).",
    }


def validate_raw_transaction(transaction: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalise one raw business transaction."""
    extra_forbidden = FORBIDDEN_INFERENCE_INPUT.intersection(transaction.keys())
    if extra_forbidden:
        raise InvalidTransactionError(
            f"Forbidden fields in transaction input: {sorted(extra_forbidden)}",
            field="body",
        )

    missing = [f for f in RAW_INFERENCE_COLUMNS if f not in transaction]
    if missing:
        raise MissingFieldError(f"Missing required fields: {missing}")

    record = {k: transaction[k] for k in RAW_INFERENCE_COLUMNS}

    try:
        amt = float(record["amt"])
    except (TypeError, ValueError) as exc:
        raise InvalidTransactionError("Invalid amt", field="amt") from exc
    if amt < 0:
        raise InvalidTransactionError("amt must be >= 0", field="amt")
    record["amt"] = amt

    for num_col in ("city_pop", "lat", "long", "merch_lat", "merch_long"):
        try:
            record[num_col] = float(record[num_col])
        except (TypeError, ValueError) as exc:
            raise InvalidTransactionError(f"Invalid {num_col}", field=num_col) from exc

    for str_col in (
        "trans_date_trans_time",
        "merchant",
        "category",
        "gender",
        "state",
        "job",
        "dob",
    ):
        value = record[str_col]
        if value is None or (isinstance(value, float) and pd.isna(value)):
            raise InvalidTransactionError(f"{str_col} cannot be null", field=str_col)
        record[str_col] = str(value).strip()
        if not record[str_col]:
            raise InvalidTransactionError(f"{str_col} cannot be empty", field=str_col)

    return record


def raw_transaction_to_frame(transaction: Mapping[str, Any]) -> pd.DataFrame:
    """Validate and wrap a single transaction as a one-row DataFrame."""
    record = validate_raw_transaction(transaction)
    return pd.DataFrame([record])