"""Windows-safe datetime parsing.

Pandas 2.2.x on some Windows / Python 3.13 builds fatally crashes inside
vectorised ``pd.to_datetime`` / datetime64 construction. This module parses
timestamps with the standard library and keeps them as Python ``datetime``
objects in ``object`` dtype Series — enough for chronological splits and
calendar feature extraction without touching the broken path.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

import pandas as pd

_KNOWN_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
)


def parse_datetime_value(value: object) -> datetime:
    """Parse one scalar timestamp; raise ``ValueError`` on failure."""
    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo else value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise ValueError("null datetime")
    text = str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none"}:
        raise ValueError(f"null datetime: {value!r}")
    # Handle optional fractional seconds: 2020-01-01 12:00:00.123
    if "." in text and text.count(":") >= 2:
        head, frac = text.split(".", 1)
        text_main = head
        try:
            return datetime.strptime(text_main, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            pass
    for fmt in _KNOWN_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognised datetime: {value!r}")


def parse_datetime_series(values: Iterable[object] | pd.Series) -> pd.Series:
    """Return object-dtype Series of ``datetime`` (no datetime64)."""
    parsed = [parse_datetime_value(v) for v in values]
    return pd.Series(parsed, dtype=object)


def try_parse_datetime_series(values: Iterable[object] | pd.Series) -> pd.Series:
    """Like ``parse_datetime_series`` but invalid / null → ``None``."""

    def _one(v: object) -> datetime | None:
        try:
            return parse_datetime_value(v)
        except (ValueError, TypeError):
            return None

    return pd.Series([_one(v) for v in values], dtype=object)
