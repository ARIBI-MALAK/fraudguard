"""Tests for D5.1 / D5.1.1 external fraud data preparation (isolated from ULB)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.report import file_sha256
from src.external_fraud.constants import (
    FORBIDDEN_ORDINAL_CODE_COLUMNS,
    IDENTIFIER_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    PII_COLUMNS,
    RARE_CATEGORY_TOKEN,
    TARGET_COLUMN,
    TARGET_LABEL_MAP,
    UNKNOWN_CATEGORY_TOKEN,
    fairness_feature_columns,
    onehot_column_name,
)
from src.external_fraud.features import derive_engineered_frame
from src.external_fraud.prepare import run_external_preparation
from src.external_fraud.preprocessor import ExternalFraudPreprocessor
from src.external_fraud.splitting import assert_no_temporal_overlap, determine_temporal_cut
from src.external_fraud.target import TargetError, label_name, validate_target_series


def _mini_row(
    i: int,
    *,
    ts: str,
    is_fraud: int = 0,
    merchant: str = "fraud_Shop_A",
    job: str = "Engineer",
    category: str = "grocery_pos",
    gender: str = "F",
    state: str = "NY",
    amt: float = 10.0,
    dob: str = "1990-01-15",
) -> dict:
    return {
        "Unnamed: 0": i,
        "trans_date_trans_time": ts,
        "cc_num": 1000 + (i % 7),
        "merchant": merchant,
        "category": category,
        "amt": amt,
        "first": "Ada",
        "last": "Lovelace",
        "gender": gender,
        "street": "1 Fake Street",
        "city": "Testville",
        "state": state,
        "zip": 10001,
        "lat": 40.7,
        "long": -74.0,
        "city_pop": 10000 + i,
        "job": job,
        "dob": dob,
        "trans_num": f"tx_{i:05d}",
        "unix_time": 1_300_000_000 + i,
        "merch_lat": 40.71,
        "merch_long": -74.01,
        "is_fraud": is_fraud,
    }


def _write_pair(tmp_path: Path, n_train: int = 40, n_test: int = 12) -> tuple[Path, Path]:
    """Build tiny chronological train/test CSVs mimicking the external schema."""
    train_rows = []
    for i in range(n_train):
        day = 1 + (i % 28)
        if i < int(n_train * 0.85):
            ts = f"2020-01-{day:02d} {i % 24:02d}:00:00"
        else:
            ts = f"2020-03-{min(day, 28):02d} {i % 24:02d}:00:00"
        train_rows.append(
            _mini_row(
                i,
                ts=ts,
                is_fraud=1 if i % 17 == 0 else 0,
                merchant=f"fraud_Shop_{i % 5}",
                job=f"Job_{i % 8}" if i % 11 else "RareJob",
                amt=5.0 + i,
            )
        )
    test_rows = [
        _mini_row(
            10_000 + i,
            ts=f"2020-06-{(i % 28) + 1:02d} {i % 24:02d}:00:00",
            is_fraud=1 if i % 5 == 0 else 0,
            merchant="fraud_Shop_NEW" if i == 0 else f"fraud_Shop_{i % 5}",
            job="BrandNewJob" if i == 1 else f"Job_{i % 8}",
        )
        for i in range(n_test)
    ]
    train_path = tmp_path / "fraudTrain.csv"
    test_path = tmp_path / "fraudTest.csv"
    pd.DataFrame(train_rows).to_csv(train_path, index=False)
    pd.DataFrame(test_rows).to_csv(test_path, index=False)
    return train_path, test_path


@pytest.fixture
def prepared(tmp_path: Path):
    train_path, test_path = _write_pair(tmp_path)
    out = tmp_path / "processed"
    sha_train = file_sha256(train_path)
    sha_test = file_sha256(test_path)
    result = run_external_preparation(
        train_csv=train_path,
        test_csv=test_path,
        output_dir=out,
        validation_fraction=0.15,
        rare_min_count=3,
        chunk_size=10,
    )
    return {
        "result": result,
        "out": out,
        "train_path": train_path,
        "test_path": test_path,
        "sha_train": sha_train,
        "sha_test": sha_test,
    }


# --- Target -------------------------------------------------------------------


def test_target_mapping_names():
    assert label_name(0) == "NON_FRAUDE"
    assert label_name(1) == "FRAUDE"
    assert TARGET_LABEL_MAP == {0: "NON_FRAUDE", 1: "FRAUDE"}


def test_target_rejects_unexpected_values():
    with pytest.raises(TargetError, match="unexpected"):
        validate_target_series(pd.Series([0, 1, 2], name=TARGET_COLUMN))


def test_target_rejects_nulls():
    with pytest.raises(TargetError):
        validate_target_series(pd.Series([0, None, 1], name=TARGET_COLUMN))


# --- Feature derivation / PII -------------------------------------------------


def test_engineered_frame_excludes_pii_and_ids(tmp_path: Path):
    train_path, _ = _write_pair(tmp_path, n_train=5, n_test=2)
    raw = pd.read_csv(train_path)
    eng = derive_engineered_frame(raw)
    for col in (*PII_COLUMNS, *IDENTIFIER_COLUMNS, "unix_time", "lat", "long", "city", "zip"):
        assert col not in eng.columns
    assert "age" in eng.columns
    assert "distance_client_merchant" in eng.columns
    assert "hour" in eng.columns
    assert TARGET_COLUMN in eng.columns


def test_features_artefacts_exclude_target_and_pii(prepared):
    out = prepared["out"]
    manifest = json.loads((out / "feature_manifest.json").read_text(encoding="utf-8"))
    expected = manifest["allowed_features"]
    for name in ("train_features", "validation_features", "test_features"):
        feats = pd.read_parquet(out / f"{name}.parquet")
        assert list(feats.columns) == expected
        assert TARGET_COLUMN not in feats.columns
        for col in (*PII_COLUMNS, *IDENTIFIER_COLUMNS, *FORBIDDEN_ORDINAL_CODE_COLUMNS):
            assert col not in feats.columns


def test_labels_contain_only_target(prepared):
    out = prepared["out"]
    for name in ("train_labels", "validation_labels", "test_labels"):
        labels = pd.read_parquet(out / f"{name}.parquet")
        assert list(labels.columns) == [TARGET_COLUMN]
        assert set(labels[TARGET_COLUMN].unique()).issubset({0, 1})


# --- Temporal split / leakage -------------------------------------------------


def test_temporal_split_no_overlap(prepared):
    from datetime import datetime

    from src.external_fraud.features import datetime_to_epoch

    meta = json.loads((prepared["out"] / "split_metadata.json").read_text(encoding="utf-8"))

    def _epoch(text: str) -> int:
        return datetime_to_epoch(datetime.strptime(text, "%Y-%m-%d %H:%M:%S"))

    train_max = _epoch(meta["date_ranges"]["train"]["max"])
    val_min = _epoch(meta["date_ranges"]["validation"]["min"])
    val_max = _epoch(meta["date_ranges"]["validation"]["max"])
    test_min = _epoch(meta["date_ranges"]["test"]["min"])
    assert train_max < val_min
    assert val_max < test_min
    assert_no_temporal_overlap(train_max, val_min, val_max, test_min)


def test_row_counts_match_split_metadata(prepared):
    out = prepared["out"]
    meta = json.loads((out / "split_metadata.json").read_text(encoding="utf-8"))
    assert len(pd.read_parquet(out / "train_features.parquet")) == meta["rows"]["train"]
    assert len(pd.read_parquet(out / "validation_features.parquet")) == meta["rows"]["validation"]
    assert len(pd.read_parquet(out / "test_features.parquet")) == meta["rows"]["test"]
    assert meta["rows"]["train"] + meta["rows"]["validation"] == meta["rows"]["fraudTrain_total"]


def test_sources_unchanged(prepared):
    assert file_sha256(prepared["train_path"]) == prepared["sha_train"]
    assert file_sha256(prepared["test_path"]) == prepared["sha_test"]


# --- Encoding D5.1.1 (no artificial ordinal order) ----------------------------


def test_no_ordinal_code_columns_in_artefacts(prepared):
    out = prepared["out"]
    for name in ("train_features", "validation_features", "test_features"):
        feats = pd.read_parquet(out / f"{name}.parquet")
        for col in FORBIDDEN_ORDINAL_CODE_COLUMNS:
            assert col not in feats.columns


def test_onehot_columns_are_binary(prepared):
    feats = pd.read_parquet(prepared["out"] / "train_features.parquet")
    onehots = [c for c in feats.columns if "__" in c]
    assert onehots, "expected gender__/category__/state__ one-hot columns"
    for col in onehots:
        assert set(feats[col].unique()).issubset({0, 1})


def test_encoding_stable_across_splits(prepared):
    out = prepared["out"]
    train = pd.read_parquet(out / "train_features.parquet")
    val = pd.read_parquet(out / "validation_features.parquet")
    test = pd.read_parquet(out / "test_features.parquet")
    assert list(train.columns) == list(val.columns) == list(test.columns)


def test_unknown_categories_onehot_and_freq():
    train = pd.DataFrame(
        {
            "amt": [1.0, 2.0, 3.0, 4.0],
            "city_pop": [100, 100, 100, 100],
            "hour": [1, 2, 3, 4],
            "dayofweek": [0, 1, 2, 3],
            "month": [1, 1, 1, 1],
            "distance_client_merchant": [1.0, 1.0, 1.0, 1.0],
            "age": [30.0, 31.0, 32.0, 33.0],
            "gender": ["F", "M", "F", "M"],
            "category": ["a", "a", "b", "b"],
            "state": ["NY", "NY", "CA", "CA"],
            "merchant": ["m1", "m1", "m1", "m_rare"],
            "job": ["j1", "j1", "j1", "j_rare"],
        }
    )
    prep = ExternalFraudPreprocessor(rare_min_count=2).fit(train)
    assert RARE_CATEGORY_TOKEN in prep.category_levels_["merchant"]
    assert "merchant_code" not in prep.feature_columns_
    assert onehot_column_name("category", "a") in prep.feature_columns_

    unseen = train.iloc[:1].copy()
    unseen["merchant"] = "never_seen_merchant"
    unseen["job"] = "never_seen_job"
    unseen["category"] = "brand_new_cat"
    out = prep.transform(unseen)

    # Unseen category → UNKNOWN one-hot = 1, known levels = 0
    assert int(out[onehot_column_name("category", UNKNOWN_CATEGORY_TOKEN)].iloc[0]) == 1
    assert int(out[onehot_column_name("category", "a")].iloc[0]) == 0
    assert int(out[onehot_column_name("category", "b")].iloc[0]) == 0
    # Unseen merchant/job → RARE frequency bucket
    assert float(out["merchant_freq"].iloc[0]) == pytest.approx(
        prep.merchant_freq_.get(RARE_CATEGORY_TOKEN, 0.0)
    )
    assert float(out["job_freq"].iloc[0]) == pytest.approx(
        prep.job_freq_.get(RARE_CATEGORY_TOKEN, 0.0)
    )


def test_onehot_does_not_impose_numeric_order():
    """Swapping alphabetic level order must not change the one-hot pattern for a row."""
    train = pd.DataFrame(
        {
            "amt": [1.0, 2.0],
            "city_pop": [10, 10],
            "hour": [1, 2],
            "dayofweek": [0, 1],
            "month": [1, 1],
            "distance_client_merchant": [1.0, 1.0],
            "age": [30.0, 31.0],
            "gender": ["F", "M"],
            "category": ["zebra", "apple"],
            "state": ["NY", "CA"],
            "merchant": ["m1", "m1"],
            "job": ["j1", "j1"],
        }
    )
    prep = ExternalFraudPreprocessor(rare_min_count=1).fit(train)
    row = prep.transform(train.iloc[[0]])
    # Active one-hot for category is zebra, not a scalar code that could be ordered.
    assert int(row[onehot_column_name("category", "zebra")].iloc[0]) == 1
    assert int(row[onehot_column_name("category", "apple")].iloc[0]) == 0
    assert all(c not in row.columns for c in FORBIDDEN_ORDINAL_CODE_COLUMNS)


def test_transform_before_fit_raises():
    prep = ExternalFraudPreprocessor()
    with pytest.raises(RuntimeError, match="fit"):
        prep.transform(
            pd.DataFrame(
                {
                    "amt": [1.0],
                    "city_pop": [1.0],
                    "hour": [1],
                    "dayofweek": [1],
                    "month": [1],
                    "distance_client_merchant": [1.0],
                    "age": [20.0],
                    "gender": ["F"],
                    "category": ["a"],
                    "state": ["NY"],
                    "merchant": ["m"],
                    "job": ["j"],
                }
            )
        )


def test_preprocessor_fit_stats_match_train_only(prepared):
    meta = json.loads(
        (prepared["out"] / "preprocessing_metadata.json").read_text(encoding="utf-8")
    )
    assert meta["preprocessor"]["fitted"] is True
    assert meta["preprocessor"]["encoding_version"] == "d5_1_1_onehot_freq"
    assert meta["preprocessor"]["n_train_rows"] == prepared["result"]["rows"]["train"]
    assert meta["preprocessor"]["n_train_rows"] < (
        prepared["result"]["rows"]["train"]
        + prepared["result"]["rows"]["validation"]
        + prepared["result"]["rows"]["test"]
    )


def test_fairness_sets_documented(prepared):
    manifest = json.loads(
        (prepared["out"] / "feature_manifest.json").read_text(encoding="utf-8")
    )
    assert "FULL" in manifest["fairness_protocol"]["sets"]
    assert "NO_AGE_GENDER" in manifest["fairness_protocol"]["sets"]
    full = manifest["fairness_protocol"]["columns"]["FULL"]
    reduced = manifest["fairness_protocol"]["columns"]["NO_AGE_GENDER"]
    assert "age" in full and "age" not in reduced
    assert any(c.startswith("gender__") for c in full)
    assert not any(c.startswith("gender__") for c in reduced)
    # age/gender still present in stored artefacts (not auto-dropped)
    feats = pd.read_parquet(prepared["out"] / "train_features.parquet")
    assert "age" in feats.columns
    assert any(c.startswith("gender__") for c in feats.columns)
    assert fairness_feature_columns(feats.columns, "NO_AGE_GENDER") == reduced


# --- Reproducibility ----------------------------------------------------------


def test_preparation_reproducible(tmp_path: Path):
    train_path, test_path = _write_pair(tmp_path)
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    kwargs = dict(
        train_csv=train_path,
        test_csv=test_path,
        validation_fraction=0.15,
        rare_min_count=3,
        chunk_size=10,
    )
    run_external_preparation(output_dir=out1, **kwargs)
    run_external_preparation(output_dir=out2, **kwargs)
    for name in (
        "train_features.parquet",
        "validation_features.parquet",
        "test_features.parquet",
        "train_labels.parquet",
        "validation_labels.parquet",
        "test_labels.parquet",
    ):
        a = pd.read_parquet(out1 / name)
        b = pd.read_parquet(out2 / name)
        pd.testing.assert_frame_equal(a, b)


def test_manifests_exist(prepared):
    out = prepared["out"]
    for name in (
        "feature_manifest.json",
        "preprocessing_metadata.json",
        "split_metadata.json",
        "preprocessor.joblib",
    ):
        assert (out / name).is_file()
    manifest = json.loads((out / "feature_manifest.json").read_text(encoding="utf-8"))
    assert manifest["encoding_version"] == "d5_1_1_onehot_freq"
    assert set(NUMERIC_FEATURE_COLUMNS).issubset(set(manifest["allowed_features"]))
    assert "dob" in manifest["pii_columns"]
    assert manifest["target"]["mapping"]["0"] == "NON_FRAUDE"


def test_determine_temporal_cut_fraction(tmp_path: Path):
    train_path, _ = _write_pair(tmp_path, n_train=100, n_test=5)
    cut = determine_temporal_cut(str(train_path), validation_fraction=0.2, chunk_size=25)
    assert cut.n_train_source_rows == 100
    assert cut.n_rows_at_or_after_cut > 0
    assert cut.n_rows_before_cut > 0
    assert cut.n_rows_before_cut + cut.n_rows_at_or_after_cut == 100
