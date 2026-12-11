"""Feature configurations and target separation.

Two feature configurations are prepared so that a later phase can evaluate whether
``Time`` carries useful predictive information. This module does NOT decide which
one is better.

* ``A_with_time`` : Time, V1..V28, Amount   (30 features)
* ``B_no_time``   : V1..V28, Amount         (29 features)

``Class`` is the target and can never be part of the features.
"""

from __future__ import annotations

import pandas as pd

from src.data.schema import FEATURE_COLUMNS, TARGET_COLUMN, V_COLUMNS

CONFIG_A = "A_with_time"
CONFIG_B = "B_no_time"

FEATURE_CONFIGS: dict[str, list[str]] = {
    CONFIG_A: list(FEATURE_COLUMNS),
    CONFIG_B: [*V_COLUMNS, "Amount"],
}

#: Columns that are scaled with StandardScaler (when present in the configuration).
SCALED_COLUMNS: tuple[str, ...] = ("Time", "Amount")


def get_feature_columns(config: str) -> list[str]:
    """Return the ordered list of input columns for a feature configuration."""
    try:
        return list(FEATURE_CONFIGS[config])
    except KeyError:
        raise ValueError(
            f"Unknown feature configuration '{config}'. Choose from {list(FEATURE_CONFIGS)}."
        ) from None


def select_features(df: pd.DataFrame, config: str) -> pd.DataFrame:
    """Return a copy of ``df`` restricted to the columns of ``config`` (no ``Class``)."""
    columns = get_feature_columns(config)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing feature columns required by '{config}': {missing}")
    X = df[columns].copy()
    assert TARGET_COLUMN not in X.columns  # the target can never leak into the features
    return X


def separate_target(df: pd.DataFrame) -> pd.Series:
    """Return the target column (``Class``) as an int Series."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"DataFrame has no '{TARGET_COLUMN}' column.")
    return df[TARGET_COLUMN].astype("int64").copy()


def prepare_xy(df: pd.DataFrame, config: str) -> tuple[pd.DataFrame, pd.Series]:
    """Split a labelled DataFrame into features ``X`` (for ``config``) and target ``y``."""
    return select_features(df, config), separate_target(df)
