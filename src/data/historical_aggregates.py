"""One-shot historical aggregates for the ULB credit-card dataset.

The original CSV is only **read**. Aggregates are stored under ``data/processed/`` and
served by ``GET /stats/historical`` without recomputing on every request.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PROJECT_ROOT, get_settings
from src.data.report import file_sha256
from src.data.schema import TARGET_COLUMN

AGGREGATES_FILE = "historical_aggregates.json"
AGGREGATES_VERSION = 1


def aggregates_path() -> Path:
    return get_settings().processed_data_dir / AGGREGATES_FILE


def build_historical_aggregates(csv_path: Path | None = None) -> dict[str, Any]:
    """Compute aggregates from the original dataset (read-only)."""
    path = Path(csv_path) if csv_path else get_settings().dataset_path
    if not path.exists():
        raise FileNotFoundError(f"Historical dataset not found: {path}")

    source_sha = file_sha256(path)
    # Only the columns needed for aggregates — never used as model input here.
    df = pd.read_csv(path, usecols=["Time", "Amount", TARGET_COLUMN])
    n_total = int(len(df))
    n_fraud = int((df[TARGET_COLUMN] == 1).sum())
    n_normal = n_total - n_fraud
    amount = df["Amount"]
    fraud_amount = df.loc[df[TARGET_COLUMN] == 1, "Amount"]
    normal_amount = df.loc[df[TARGET_COLUMN] == 0, "Amount"]

    # Time in the ULB dataset is seconds elapsed from the first transaction.
    hours = (df["Time"] // 3600).astype(int)
    by_hour = (
        df.assign(hour=hours)
        .groupby("hour", sort=True)
        .agg(total=(TARGET_COLUMN, "size"), fraud=(TARGET_COLUMN, "sum"))
        .reset_index()
    )
    timeseries = [
        {"hour_bucket": int(row.hour), "total": int(row.total), "fraud": int(row.fraud), "normal": int(row.total - row.fraud)}
        for row in by_hour.itertuples(index=False)
    ]

    payload = {
        "aggregates_version": AGGREGATES_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "dataset": "ULB Credit Card Fraud Detection",
            "path": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path),
            "sha256": source_sha,
            "label_column": TARGET_COLUMN,
            "label_note": "Class is a historical dataset label, not a human analyst decision and not a model input.",
        },
        "totals": {
            "total_transactions": n_total,
            "normal_transactions": n_normal,
            "fraud_transactions": n_fraud,
            "fraud_rate": (n_fraud / n_total) if n_total else 0.0,
        },
        "amount": {
            "mean": float(amount.mean()),
            "median": float(amount.median()),
            "sum": float(amount.sum()),
            "mean_fraud": float(fraud_amount.mean()) if len(fraud_amount) else None,
            "mean_normal": float(normal_amount.mean()) if len(normal_amount) else None,
            "sum_fraud": float(fraud_amount.sum()) if len(fraud_amount) else 0.0,
            "sum_normal": float(normal_amount.sum()) if len(normal_amount) else 0.0,
        },
        "timeseries_by_hour": timeseries,
    }
    return payload


def save_historical_aggregates(payload: dict[str, Any], path: Path | None = None) -> Path:
    out = path or aggregates_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_historical_aggregates(*, regenerate_if_missing: bool = False) -> dict[str, Any]:
    """Load cached aggregates. Optionally build them once if the file is absent."""
    path = aggregates_path()
    if not path.exists():
        if not regenerate_if_missing:
            raise FileNotFoundError(
                f"Historical aggregates not found at {path}. "
                "Run: python scripts/build_historical_aggregates.py"
            )
        payload = build_historical_aggregates()
        save_historical_aggregates(payload, path)
        return payload

    payload = json.loads(path.read_text(encoding="utf-8"))
    csv_path = get_settings().dataset_path
    if csv_path.exists():
        current_sha = file_sha256(csv_path)
        stored_sha = ((payload.get("source") or {}).get("sha256"))
        if stored_sha and stored_sha != current_sha:
            raise ValueError(
                "Historical aggregates SHA-256 does not match the current dataset file. "
                "Regenerate with: python scripts/build_historical_aggregates.py --force"
            )
    if int(payload.get("aggregates_version") or 0) != AGGREGATES_VERSION:
        raise ValueError(
            f"Unsupported aggregates_version={payload.get('aggregates_version')}. "
            "Regenerate with: python scripts/build_historical_aggregates.py --force"
        )
    return payload
