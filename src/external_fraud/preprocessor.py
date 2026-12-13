"""Train-only categorical / numeric preprocessing for the external fraud engine.

D5.1.1 representation:
  * ``gender`` / ``category`` / ``state`` → dense one-hot (0/1), no ordinal codes
  * ``merchant`` / ``job`` → frequency features only (after rare collapse)
  * No target encoding; fit exclusively on the temporal train split
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.external_fraud.constants import (
    DEFAULT_RARE_MIN_COUNT,
    FORBIDDEN_ORDINAL_CODE_COLUMNS,
    FREQUENCY_CATEGORICAL_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    ONEHOT_CATEGORICAL_COLUMNS,
    RARE_CATEGORY_TOKEN,
    UNKNOWN_CATEGORY_TOKEN,
    fairness_feature_columns,
    onehot_column_name,
)


@dataclass
class ExternalFraudPreprocessor:
    """Serializable preprocessor fitted on train engineered rows only."""

    rare_min_count: int = DEFAULT_RARE_MIN_COUNT
    # Train vocabularies
    onehot_levels_: dict[str, list[str]] = field(default_factory=dict)
    frequent_values_: dict[str, list[str]] = field(default_factory=dict)
    merchant_freq_: dict[str, float] = field(default_factory=dict)
    job_freq_: dict[str, float] = field(default_factory=dict)
    age_median_: float = 0.0
    n_train_rows_: int = 0
    feature_columns_: tuple[str, ...] = NUMERIC_FEATURE_COLUMNS
    encoding_version_: str = "d5_1_1_onehot_freq"
    fitted_: bool = False

    # Backward-compat aliases cleared on fit (old ordinal artefacts must not linger).
    category_levels_: dict[str, list[str]] = field(default_factory=dict)
    category_to_code_: dict[str, dict[str, int]] = field(default_factory=dict)

    _RARE_COLS = FREQUENCY_CATEGORICAL_COLUMNS
    _ONEHOT_COLS = ONEHOT_CATEGORICAL_COLUMNS

    def fit(self, engineered_train: pd.DataFrame) -> ExternalFraudPreprocessor:
        if engineered_train.empty:
            raise ValueError("Cannot fit preprocessor on empty train frame")

        self.n_train_rows_ = int(len(engineered_train))
        age = pd.to_numeric(engineered_train["age"], errors="coerce")
        self.age_median_ = float(age.median()) if age.notna().any() else 0.0

        self.onehot_levels_.clear()
        self.frequent_values_.clear()
        self.category_levels_.clear()
        self.category_to_code_.clear()

        for col in self._ONEHOT_COLS:
            series = engineered_train[col]
            counts = pd.Series(series).dropna().astype(str).value_counts()
            frequent = sorted(str(k) for k in counts.index)
            self.frequent_values_[col] = frequent
            levels = sorted(set(frequent) | {UNKNOWN_CATEGORY_TOKEN})
            self.onehot_levels_[col] = levels
            self.category_levels_[col] = levels  # metadata mirror

        for col in self._RARE_COLS:
            series = engineered_train[col]
            counts = pd.Series(series).dropna().astype(str).value_counts()
            frequent = sorted(str(k) for k, v in counts.items() if int(v) >= self.rare_min_count)
            self.frequent_values_[col] = frequent
            levels = sorted(set(frequent) | {RARE_CATEGORY_TOKEN, UNKNOWN_CATEGORY_TOKEN})
            self.category_levels_[col] = levels

        merchant_norm = self._normalise_category(engineered_train["merchant"], "merchant")
        job_norm = self._normalise_category(engineered_train["job"], "job")
        n = float(self.n_train_rows_)
        self.merchant_freq_ = {
            str(k): float(v) / n for k, v in merchant_norm.value_counts().items()
        }
        self.job_freq_ = {str(k): float(v) / n for k, v in job_norm.value_counts().items()}

        self.feature_columns_ = tuple(self._build_feature_columns())
        self.encoding_version_ = "d5_1_1_onehot_freq"
        self.fitted_ = True
        return self

    def transform(self, engineered: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("Preprocessor must be fit on train before transform")

        n = len(engineered)
        age = pd.to_numeric(engineered["age"], errors="coerce").fillna(self.age_median_)
        merchant_norm = self._normalise_category(engineered["merchant"], "merchant")
        job_norm = self._normalise_category(engineered["job"], "job")

        data: dict[str, np.ndarray | pd.Series] = {
            "amt": pd.to_numeric(engineered["amt"], errors="coerce").astype("float64").to_numpy(),
            "city_pop": pd.to_numeric(engineered["city_pop"], errors="coerce")
            .astype("float64")
            .to_numpy(),
            "hour": engineered["hour"].astype("int16").to_numpy(),
            "dayofweek": engineered["dayofweek"].astype("int16").to_numpy(),
            "month": engineered["month"].astype("int16").to_numpy(),
            "distance_client_merchant": pd.to_numeric(
                engineered["distance_client_merchant"], errors="coerce"
            )
            .astype("float64")
            .to_numpy(),
            "age": age.astype("float64").to_numpy(),
            "merchant_freq": merchant_norm.map(
                lambda v: self.merchant_freq_.get(str(v), 0.0)
            )
            .astype("float64")
            .to_numpy(),
            "job_freq": job_norm.map(lambda v: self.job_freq_.get(str(v), 0.0))
            .astype("float64")
            .to_numpy(),
        }

        for col in self._ONEHOT_COLS:
            tokens = self._normalise_category(engineered[col], col).tolist()
            for level in self.onehot_levels_[col]:
                name = onehot_column_name(col, level)
                data[name] = np.asarray([1 if t == level else 0 for t in tokens], dtype=np.uint8)

        features = pd.DataFrame(data, index=engineered.index)
        features = features.loc[:, list(self.feature_columns_)]
        self._assert_no_ordinal_codes(features)
        if len(features) != n:
            raise RuntimeError("Feature row count mismatch after transform")
        return features

    def fit_transform(self, engineered_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(engineered_train).transform(engineered_train)

    def fairness_columns(self, set_name: str) -> list[str]:
        """Column subset for fairness protocol (FULL / NO_AGE_GENDER)."""
        if not self.fitted_:
            raise RuntimeError("Preprocessor must be fit before fairness_columns")
        return fairness_feature_columns(self.feature_columns_, set_name)

    def _build_feature_columns(self) -> list[str]:
        cols: list[str] = [
            "amt",
            "city_pop",
            "hour",
            "dayofweek",
            "month",
            "distance_client_merchant",
            "age",
        ]
        for source in self._ONEHOT_COLS:
            for level in self.onehot_levels_[source]:
                cols.append(onehot_column_name(source, level))
        cols.extend(["merchant_freq", "job_freq"])
        return cols

    def _normalise_category(
        self,
        series: pd.Series,
        col: str,
        fitted_vocab: bool = True,
    ) -> pd.Series:
        """Map raw values to train vocabulary tokens."""
        frequent = set(self.frequent_values_.get(col, []))
        rare_enabled = col in self._RARE_COLS
        _ = fitted_vocab

        def _map(v: Any) -> str:
            if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
                return UNKNOWN_CATEGORY_TOKEN
            s = str(v)
            if s in frequent:
                return s
            if rare_enabled:
                return RARE_CATEGORY_TOKEN
            return UNKNOWN_CATEGORY_TOKEN

        return pd.Series([_map(v) for v in series.tolist()], index=series.index, dtype=object)

    @staticmethod
    def _assert_no_ordinal_codes(features: pd.DataFrame) -> None:
        bad = [c for c in FORBIDDEN_ORDINAL_CODE_COLUMNS if c in features.columns]
        if bad:
            raise AssertionError(f"Artificial ordinal code columns present: {bad}")

    def describe(self) -> dict[str, Any]:
        onehot_dims = {k: len(v) for k, v in self.onehot_levels_.items()}
        return {
            "fitted": self.fitted_,
            "encoding_version": self.encoding_version_,
            "n_train_rows": self.n_train_rows_,
            "rare_min_count": self.rare_min_count,
            "age_median": self.age_median_,
            "n_features": len(self.feature_columns_),
            "feature_columns": list(self.feature_columns_),
            "onehot_n_levels": onehot_dims,
            "onehot_n_columns": int(sum(onehot_dims.values())),
            "frequent_n_values": {k: len(v) for k, v in self.frequent_values_.items()},
            "fairness_sets": {
                name: self.fairness_columns(name) if self.fitted_ else []
                for name in ("FULL", "NO_AGE_GENDER")
            },
            "encoding": {
                "strategy": (
                    "D5.1.1: one-hot (0/1) for gender/category/state with train levels + "
                    f"{UNKNOWN_CATEGORY_TOKEN}; merchant/job → frequency only after rare "
                    f"collapse (count < {self.rare_min_count} or unseen → {RARE_CATEGORY_TOKEN}); "
                    "no integer ordinal codes; no target encoding; age NaN → train median"
                ),
                "rejected_ordinal_codes": list(FORBIDDEN_ORDINAL_CODE_COLUMNS),
                "xgboost_native_categorical": (
                    "Not used in artefacts: would require model-specific dtype handling "
                    "and is not portable to sklearn RandomForestClassifier; one-hot + freq "
                    "is the shared dense representation for XGBoost and RF."
                ),
                "sparse_onehot_merchant_job": (
                    "Rejected for stored artefacts: ~1 170 extra dense columns would inflate "
                    "parquet ~15×; frequency encoding preserves signal without artificial order."
                ),
                "unix_time_decision": (
                    "Excluded: calendar features (hour, dayofweek, month) already capture "
                    "seasonality; unix_time is redundant and uses a shifted epoch."
                ),
            },
        }

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> ExternalFraudPreprocessor:
        obj = joblib.load(path)
        if not isinstance(obj, ExternalFraudPreprocessor):
            raise TypeError(f"Expected ExternalFraudPreprocessor, got {type(obj)}")
        if getattr(obj, "encoding_version_", "") != "d5_1_1_onehot_freq":
            # Old D5.1 ordinal preprocessors must be refit.
            raise TypeError(
                f"Incompatible preprocessor encoding_version="
                f"{getattr(obj, 'encoding_version_', None)!r}; regenerate with D5.1.1"
            )
        return obj
