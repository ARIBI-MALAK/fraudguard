"""Derive intermediate engineered columns from raw external CSV chunks.

Raw PII / identifiers are never written into the returned frame. ``dob`` is
consumed only to compute ``age`` and is dropped before return.

``trans_ts`` is stored as int64 UTC epoch seconds (never as datetime64) to avoid
Windows pandas crashes when inferring datetime dtypes.
"""

from __future__ import annotations

from calendar import timegm
from datetime import datetime, timezone

import pandas as pd

from src.external_fraud.constants import RAW_INFERENCE_COLUMNS, RAW_READ_COLUMNS, TARGET_COLUMN
from src.external_fraud.datetime_safe import parse_datetime_value, try_parse_datetime_series
from src.external_fraud.geo import haversine_km
from src.external_fraud.target import validate_target_series


def datetime_to_epoch(value: datetime) -> int:
    """Naive datetime → UTC epoch seconds via ``timegm`` (stable ordering)."""
    return int(timegm(value.timetuple()))


def epoch_to_datetime(epoch: int) -> datetime:
    """Return a naive UTC datetime (comparable, JSON-friendly)."""
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).replace(tzinfo=None)


def _engineer_core(raw: pd.DataFrame) -> pd.DataFrame:
    """Shared D5.1.1 feature derivation (training and inference)."""
    parsed = [parse_datetime_value(v) for v in raw["trans_date_trans_time"].tolist()]
    epochs = [datetime_to_epoch(t) for t in parsed]

    out = pd.DataFrame(
        {
            "trans_ts": epochs,
            "amt": pd.to_numeric(raw["amt"], errors="coerce").astype("float64").to_numpy(),
            "city_pop": pd.to_numeric(raw["city_pop"], errors="coerce")
            .astype("float64")
            .to_numpy(),
            "hour": [int(t.hour) for t in parsed],
            "dayofweek": [int(t.weekday()) for t in parsed],
            "month": [int(t.month) for t in parsed],
        },
        index=raw.index.copy(),
    )
    out["hour"] = out["hour"].astype("int16")
    out["dayofweek"] = out["dayofweek"].astype("int16")
    out["month"] = out["month"].astype("int16")
    out["trans_ts"] = out["trans_ts"].astype("int64")

    lat = pd.to_numeric(raw["lat"], errors="coerce").to_numpy(dtype="float64")
    lon = pd.to_numeric(raw["long"], errors="coerce").to_numpy(dtype="float64")
    mlat = pd.to_numeric(raw["merch_lat"], errors="coerce").to_numpy(dtype="float64")
    mlon = pd.to_numeric(raw["merch_long"], errors="coerce").to_numpy(dtype="float64")
    out["distance_client_merchant"] = haversine_km(lat, lon, mlat, mlon)

    dob = try_parse_datetime_series(raw["dob"]).tolist()

    def _age_years(ts: datetime, birth: datetime | None) -> float:
        if birth is None:
            return float("nan")
        return (ts - birth).days / 365.25

    out["age"] = pd.to_numeric(
        [_age_years(ts, birth) for ts, birth in zip(parsed, dob)],
        errors="coerce",
    ).astype("float64")

    for col in ("merchant", "category", "gender", "state", "job"):
        out[col] = [None if pd.isna(v) else str(v) for v in raw[col].tolist()]

    forbidden = {
        "first",
        "last",
        "street",
        "dob",
        "cc_num",
        "trans_num",
        "Unnamed: 0",
        "unix_time",
        "lat",
        "long",
        "merch_lat",
        "merch_long",
        "city",
        "zip",
        TARGET_COLUMN,
    }
    leaked = forbidden.intersection(out.columns)
    if leaked:
        raise RuntimeError(f"PII/ID leakage into engineered frame: {sorted(leaked)}")

    return out


def derive_engineered_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Build intermediate columns used by the preprocessor (training pipeline)."""
    missing = [c for c in RAW_READ_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"CSV chunk missing required columns: {missing}")
    out = _engineer_core(raw)
    out[TARGET_COLUMN] = validate_target_series(raw[TARGET_COLUMN]).to_numpy()
    return out


def derive_engineered_frame_for_inference(raw: pd.DataFrame) -> pd.DataFrame:
    """Same engineering as D5.1.1 without requiring ``is_fraud`` (inference only)."""
    missing = [c for c in RAW_INFERENCE_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Transaction missing required columns: {missing}")
    return _engineer_core(raw)