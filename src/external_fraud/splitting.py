"""Chronological train / validation split of fraudTrain (test file untouched)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterator

import pandas as pd

from src.external_fraud.constants import DEFAULT_CHUNK_SIZE, DEFAULT_VALIDATION_FRACTION, RAW_READ_COLUMNS
from src.external_fraud.datetime_safe import parse_datetime_value
from src.external_fraud.features import datetime_to_epoch, epoch_to_datetime


@dataclass(frozen=True)
class TemporalCut:
    """Inclusive validation start epoch (rows with ``trans_ts >= cut`` → validation)."""

    validation_start_epoch: int
    validation_fraction_requested: float
    n_train_source_rows: int
    n_rows_before_cut: int
    n_rows_at_or_after_cut: int

    @property
    def validation_start(self) -> datetime:
        return epoch_to_datetime(self.validation_start_epoch)


def iter_raw_chunks(
    csv_path: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    usecols: tuple[str, ...] = RAW_READ_COLUMNS,
) -> Iterator[pd.DataFrame]:
    """Stream CSV rows with the minimal column set."""
    reader = pd.read_csv(csv_path, usecols=list(usecols), chunksize=chunk_size)
    for chunk in reader:
        yield chunk


def determine_temporal_cut(
    train_csv: str,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> TemporalCut:
    """Find a chronological cut on ``fraudTrain`` so ~``validation_fraction`` rows are validation.

    Uses ``trans_date_trans_time`` only (not ``unix_time``). No shuffle.
    Rows with epoch ``>= validation_start_epoch`` become validation; earlier rows are train.
    """
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be in (0, 0.5)")

    epochs: list[int] = []
    for chunk in iter_raw_chunks(train_csv, chunk_size=chunk_size, usecols=("trans_date_trans_time",)):
        for value in chunk["trans_date_trans_time"].tolist():
            epochs.append(datetime_to_epoch(parse_datetime_value(value)))

    n = len(epochs)
    if n < 10:
        raise ValueError(f"fraudTrain too small for temporal split: n={n}")

    ordered = sorted(epochs)
    cut_index = int(n * (1.0 - validation_fraction))
    cut_index = min(max(cut_index, 1), n - 1)
    validation_start_epoch = int(ordered[cut_index])

    n_before = sum(1 for t in epochs if t < validation_start_epoch)
    n_after = n - n_before
    return TemporalCut(
        validation_start_epoch=validation_start_epoch,
        validation_fraction_requested=float(validation_fraction),
        n_train_source_rows=n,
        n_rows_before_cut=n_before,
        n_rows_at_or_after_cut=n_after,
    )


def assert_no_temporal_overlap(
    train_max_epoch: int | None,
    validation_min_epoch: int | None,
    validation_max_epoch: int | None,
    test_min_epoch: int | None,
) -> None:
    """Raise if train/validation/test time ranges overlap incorrectly."""
    if train_max_epoch is not None and validation_min_epoch is not None:
        if train_max_epoch >= validation_min_epoch:
            raise AssertionError(
                "Train/validation temporal overlap: "
                f"train_max={epoch_to_datetime(train_max_epoch)} >= "
                f"val_min={epoch_to_datetime(validation_min_epoch)}"
            )
    if validation_max_epoch is not None and test_min_epoch is not None:
        if validation_max_epoch >= test_min_epoch:
            raise AssertionError(
                "Validation/test temporal overlap: "
                f"val_max={epoch_to_datetime(validation_max_epoch)} >= "
                f"test_min={epoch_to_datetime(test_min_epoch)}"
            )


def split_metadata_dict(
    cut: TemporalCut,
    *,
    train_rows: int,
    validation_rows: int,
    test_rows: int,
    train_ts_min: int | None,
    train_ts_max: int | None,
    validation_ts_min: int | None,
    validation_ts_max: int | None,
    test_ts_min: int | None,
    test_ts_max: int | None,
    train_csv: str,
    test_csv: str,
    train_fraud_rate: float,
    validation_fraud_rate: float,
    test_fraud_rate: float,
) -> dict[str, Any]:
    return {
        "method": "chronological_cut_on_fraudTrain",
        "shuffle": False,
        "test_source": "fraudTest.csv preserved intact as final holdout",
        "validation_fraction_requested": cut.validation_fraction_requested,
        "validation_start": cut.validation_start.isoformat(sep=" "),
        "validation_start_epoch": cut.validation_start_epoch,
        "sources": {"train_csv": train_csv, "test_csv": test_csv},
        "rows": {
            "fraudTrain_total": cut.n_train_source_rows,
            "train": train_rows,
            "validation": validation_rows,
            "test": test_rows,
        },
        "date_ranges": {
            "train": {"min": _iso(train_ts_min), "max": _iso(train_ts_max)},
            "validation": {"min": _iso(validation_ts_min), "max": _iso(validation_ts_max)},
            "test": {"min": _iso(test_ts_min), "max": _iso(test_ts_max)},
        },
        "fraud_rates": {
            "train": train_fraud_rate,
            "validation": validation_fraud_rate,
            "test": test_fraud_rate,
        },
        "anti_leakage": {
            "no_global_shuffle": True,
            "no_train_test_mix": True,
            "preprocessing_fit_on": "train_only",
            "test_never_used_in_fit_or_selection": True,
        },
    }


def _iso(epoch: int | None) -> str | None:
    if epoch is None:
        return None
    return epoch_to_datetime(int(epoch)).isoformat(sep=" ")
