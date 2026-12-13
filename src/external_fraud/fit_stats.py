"""Streaming accumulation of train-only statistics for the preprocessor."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.external_fraud.constants import (
    DEFAULT_RARE_MIN_COUNT,
    FREQUENCY_CATEGORICAL_COLUMNS,
    ONEHOT_CATEGORICAL_COLUMNS,
    RARE_CATEGORY_TOKEN,
    UNKNOWN_CATEGORY_TOKEN,
)
from src.external_fraud.preprocessor import ExternalFraudPreprocessor


@dataclass
class TrainFitAccumulator:
    """Incrementally collect train statistics without retaining full frames."""

    rare_min_count: int = DEFAULT_RARE_MIN_COUNT
    n_rows: int = 0
    counts: dict[str, Counter[str]] = field(
        default_factory=lambda: {
            "gender": Counter(),
            "category": Counter(),
            "state": Counter(),
            "merchant": Counter(),
            "job": Counter(),
        }
    )
    _age_chunks: list[np.ndarray] = field(default_factory=list)

    def update(self, engineered_train_chunk: pd.DataFrame) -> None:
        if engineered_train_chunk.empty:
            return
        self.n_rows += int(len(engineered_train_chunk))
        for col in self.counts:
            series = engineered_train_chunk[col]
            vc = pd.Series(series).dropna().astype(str).value_counts()
            self.counts[col].update({str(k): int(v) for k, v in vc.items()})
        ages = pd.to_numeric(engineered_train_chunk["age"], errors="coerce").to_numpy()
        ages = ages[np.isfinite(ages)]
        if len(ages):
            self._age_chunks.append(ages.astype(np.float64, copy=False))

    def to_preprocessor(self) -> ExternalFraudPreprocessor:
        if self.n_rows <= 0:
            raise ValueError("No train rows accumulated for fitting")

        age_median = (
            float(np.median(np.concatenate(self._age_chunks))) if self._age_chunks else 0.0
        )

        prep = ExternalFraudPreprocessor(rare_min_count=self.rare_min_count)
        prep.n_train_rows_ = self.n_rows
        prep.age_median_ = age_median
        prep.frequent_values_.clear()
        prep.onehot_levels_.clear()
        prep.category_levels_.clear()
        prep.category_to_code_.clear()

        for col in ONEHOT_CATEGORICAL_COLUMNS:
            frequent = sorted(self.counts[col].keys())
            prep.frequent_values_[col] = frequent
            levels = sorted(set(frequent) | {UNKNOWN_CATEGORY_TOKEN})
            prep.onehot_levels_[col] = levels
            prep.category_levels_[col] = levels

        for col in FREQUENCY_CATEGORICAL_COLUMNS:
            frequent = sorted(
                k for k, v in self.counts[col].items() if int(v) >= self.rare_min_count
            )
            prep.frequent_values_[col] = frequent
            levels = sorted(set(frequent) | {RARE_CATEGORY_TOKEN, UNKNOWN_CATEGORY_TOKEN})
            prep.category_levels_[col] = levels

        prep.merchant_freq_ = self._freq_map_for_col("merchant", prep)
        prep.job_freq_ = self._freq_map_for_col("job", prep)
        prep.feature_columns_ = tuple(prep._build_feature_columns())
        prep.encoding_version_ = "d5_1_1_onehot_freq"
        prep.fitted_ = True
        return prep

    def _freq_map_for_col(self, col: str, prep: ExternalFraudPreprocessor) -> dict[str, float]:
        n = float(self.n_rows)
        frequent = set(prep.frequent_values_[col])
        rare_enabled = col in FREQUENCY_CATEGORICAL_COLUMNS
        agg: Counter[str] = Counter()
        for raw_value, count in self.counts[col].items():
            if raw_value in frequent:
                token = raw_value
            elif rare_enabled:
                token = RARE_CATEGORY_TOKEN
            else:
                token = UNKNOWN_CATEGORY_TOKEN
            agg[token] += int(count)
        return {k: float(v) / n for k, v in agg.items()}
