"""Synthetic transaction generator - FOR APPLICATION / API TESTING ONLY.

Important rules, enforced in code:

* Synthetic data is generated from simple, hand-chosen random distributions. It
  is NOT derived from, sampled from or fitted to the real ULB dataset.
* Synthetic rows have **no ``Class`` column**. Nothing here is ever "real fraud"
  or a ground-truth label.
* Every row carries ``is_synthetic = True`` and a ``synthetic_profile``:
  ``"typical"`` or ``"anomalous"``. "Anomalous" only means "generated with
  unusual values so that a model may flag it" - it is not a fraud label.
* Synthetic files are written to ``data/synthetic/`` only, and writing into
  ``data/raw/`` (or over ``creditcard.csv``) is refused.
* Synthetic data must never be used to compute model evaluation metrics.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import get_settings
from src.data.schema import FEATURE_COLUMNS, TARGET_COLUMN, V_COLUMNS

PROFILE_TYPICAL = "typical"
PROFILE_ANOMALOUS = "anomalous"

#: Extra (non-feature) columns added to synthetic frames.
SYNTHETIC_METADATA_COLUMNS: list[str] = ["is_synthetic", "synthetic_profile"]

#: Length of the time axis of the real dataset is two days; we use the same unit (seconds).
_TWO_DAYS_SECONDS = 172_800.0


def generate_synthetic_transactions(
    n: int = 100,
    anomalous_fraction: float = 0.1,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Generate ``n`` synthetic transactions with the ULB feature schema.

    Args:
        n: Number of transactions (must be >= 1).
        anomalous_fraction: Share of rows generated with the "anomalous" profile (0..1).
        seed: Random seed for reproducibility (``None`` for non-deterministic).

    Returns:
        DataFrame with columns ``Time, V1..V28, Amount`` (the model input schema)
        plus ``is_synthetic`` and ``synthetic_profile``. There is no ``Class`` column.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}")
    if not 0.0 <= anomalous_fraction <= 1.0:
        raise ValueError(f"anomalous_fraction must be between 0 and 1, got {anomalous_fraction!r}")

    rng = np.random.default_rng(seed)
    n = int(n)

    n_anomalous = int(round(n * anomalous_fraction))
    is_anomalous = np.zeros(n, dtype=bool)
    is_anomalous[rng.choice(n, size=n_anomalous, replace=False)] = True

    # V1..V28: standard-normal noise. Anomalous rows get a larger spread and a
    # random shift on a handful of components, so they look "unusual" by construction.
    v = rng.normal(0.0, 1.0, size=(n, len(V_COLUMNS)))
    if n_anomalous:
        shifted = rng.choice(len(V_COLUMNS), size=6, replace=False)
        signs = rng.choice([-1.0, 1.0], size=(n_anomalous, shifted.size))
        v[is_anomalous] *= 1.8
        v[np.ix_(is_anomalous, shifted)] += signs * rng.uniform(2.0, 5.0, size=signs.shape)

    # Amount: log-normal (many small, few large); anomalous rows skew larger.
    amount = rng.lognormal(mean=3.5, sigma=1.2, size=n)
    amount[is_anomalous] = rng.lognormal(mean=5.5, sigma=1.0, size=n_anomalous)
    amount = np.round(amount, 2)

    # Time: seconds in [0, 2 days), sorted so it resembles a transaction stream.
    time = np.round(np.sort(rng.uniform(0.0, _TWO_DAYS_SECONDS, size=n)), 0)

    df = pd.DataFrame(v, columns=V_COLUMNS)
    df.insert(0, "Time", time)
    df["Amount"] = amount
    df = df[FEATURE_COLUMNS].copy()
    df["is_synthetic"] = True
    df["synthetic_profile"] = np.where(is_anomalous, PROFILE_ANOMALOUS, PROFILE_TYPICAL)

    assert TARGET_COLUMN not in df.columns  # synthetic data never carries a label
    return df


def to_api_payloads(df: pd.DataFrame) -> list[dict]:
    """Convert synthetic rows into JSON-ready dicts for the scoring API.

    Each payload has exactly the model input fields (Time, V1..V28, Amount) plus
    ``"is_synthetic": True``, so the stored transaction is always labelled as
    synthetic. ``Class`` is never included.
    """
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing feature columns: {missing}")
    payloads: list[dict] = []
    for row in df[FEATURE_COLUMNS].to_dict(orient="records"):
        row = {k: float(v) for k, v in row.items()}
        row["is_synthetic"] = True
        payloads.append(row)
    return payloads


def save_synthetic_dataset(df: pd.DataFrame, path: str | os.PathLike[str] | None = None) -> Path:
    """Write synthetic data to CSV, defaulting to ``data/synthetic/synthetic_transactions.csv``.

    Refuses to write into ``data/raw/`` or to a file named ``creditcard.csv`` so the
    real dataset can never be overwritten or polluted.
    """
    settings = get_settings()
    out = Path(path) if path is not None else settings.synthetic_data_dir / "synthetic_transactions.csv"
    out = out.resolve()

    raw_dir = settings.raw_data_dir.resolve()
    if out.name.lower() == "creditcard.csv" or raw_dir in out.parents:
        raise ValueError(
            f"Refusing to write synthetic data to '{out}': synthetic data must stay "
            "separate from the real dataset (use data/synthetic/)."
        )
    if "is_synthetic" not in df.columns or not bool(df["is_synthetic"].all()):
        raise ValueError("Only frames marked is_synthetic=True can be saved as synthetic data.")

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out
