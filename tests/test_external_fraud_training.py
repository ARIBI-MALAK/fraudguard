"""Tests for D5.2 External Fraud training (isolated from ULB)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.report import file_sha256
from src.external_fraud.constants import TARGET_COLUMN, fairness_feature_columns
from src.external_fraud.train_run import (
    ExperimentResult,
    evaluate_final_on_test,
    run_external_training,
    select_final_configuration,
)
from src.external_fraud.training_constants import (
    EXPECTED_ENCODING_VERSION,
    FINAL_METADATA_FILE,
    FINAL_MODEL_FILE,
)
from src.external_fraud.training_data import load_external_training_data
from src.external_fraud.training_models import experiment_spec, predict_scores


def _make_processed(tmp_path: Path, n_train: int = 400, n_val: int = 120, n_test: int = 100) -> Path:
    """Tiny D5.1.1-compatible artefact bundle for unit tests."""
    rng = np.random.default_rng(0)
    # Minimal FULL feature set shaped like production (numeric + a few one-hots).
    base = [
        "amt",
        "city_pop",
        "hour",
        "dayofweek",
        "month",
        "distance_client_merchant",
        "age",
    ]
    onehots = [
        "gender__F",
        "gender__M",
        "gender___UNKNOWN_",
        "category__a",
        "category__b",
        "category___UNKNOWN_",
        "state__NY",
        "state__CA",
        "state___UNKNOWN_",
    ]
    freqs = ["merchant_freq", "job_freq"]
    # Pad to keep NO_AGE_GENDER meaningful; production uses 79 — tests use a compact set.
    cols = base + onehots + freqs

    def _frame(n: int, fraud_rate: float = 0.08) -> tuple[pd.DataFrame, pd.DataFrame]:
        X = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
        X["hour"] = rng.integers(0, 24, size=n)
        X["dayofweek"] = rng.integers(0, 7, size=n)
        X["month"] = rng.integers(1, 13, size=n)
        X["age"] = rng.uniform(18, 80, size=n)
        X["gender__F"] = 0
        X["gender__M"] = 0
        gender = rng.integers(0, 2, size=n)
        X.loc[gender == 0, "gender__F"] = 1
        X.loc[gender == 1, "gender__M"] = 1
        for c in onehots:
            if c.startswith("gender__"):
                continue
            X[c] = (rng.random(n) > 0.7).astype(float)
        y = (rng.random(n) < fraud_rate).astype(np.int64)
        # Make fraud a bit separable on amt for stable metrics.
        X.loc[y == 1, "amt"] = X.loc[y == 1, "amt"] + 3.0
        return X, pd.DataFrame({TARGET_COLUMN: y})

    root = tmp_path / "processed"
    root.mkdir()
    Xtr, ytr = _frame(n_train)
    Xva, yva = _frame(n_val)
    Xte, yte = _frame(n_test)
    for name, X, y in (
        ("train", Xtr, ytr),
        ("validation", Xva, yva),
        ("test", Xte, yte),
    ):
        X.to_parquet(root / f"{name}_features.parquet", index=False)
        y.to_parquet(root / f"{name}_labels.parquet", index=False)

    no_demo = fairness_feature_columns(cols, "NO_AGE_GENDER")
    manifest = {
        "encoding_version": EXPECTED_ENCODING_VERSION,
        "allowed_features": cols,
        "n_features": len(cols),
        "target": {"column": TARGET_COLUMN, "mapping": {"0": "NON_FRAUDE", "1": "FRAUDE"}},
        "pii_columns": ["first", "last", "street", "dob"],
        "fairness_protocol": {
            "sets": ["FULL", "NO_AGE_GENDER"],
            "columns": {"FULL": cols, "NO_AGE_GENDER": no_demo},
        },
    }
    # Override expected counts for this tiny fixture by patching via monkeypatch in tests
    # that call load — here we store true compact sizes; load_external_training_data
    # checks EXPECTED_N_FEATURES_FULL=79. For unit tests we monkeypatch constants.
    (root / "feature_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "preprocessing_metadata.json").write_text(
        json.dumps({"preprocessor": {"encoding_version": EXPECTED_ENCODING_VERSION}}),
        encoding="utf-8",
    )
    (root / "split_metadata.json").write_text(
        json.dumps(
            {
                "rows": {"train": n_train, "validation": n_val, "test": n_test},
                "anti_leakage": {"preprocessing_fit_on": "train_only"},
            }
        ),
        encoding="utf-8",
    )
    return root


@pytest.fixture
def tiny_processed(tmp_path, monkeypatch):
    root = _make_processed(tmp_path)
    cols = json.loads((root / "feature_manifest.json").read_text(encoding="utf-8"))[
        "allowed_features"
    ]
    no_demo = fairness_feature_columns(cols, "NO_AGE_GENDER")
    monkeypatch.setattr(
        "src.external_fraud.training_data.EXPECTED_N_FEATURES_FULL", len(cols)
    )
    monkeypatch.setattr(
        "src.external_fraud.training_data.EXPECTED_N_FEATURES_NO_AGE_GENDER", len(no_demo)
    )
    # Speed up RF/XGB in tests
    monkeypatch.setattr(
        "src.external_fraud.training_models.XGB_PARAMS",
        {
            "n_estimators": 20,
            "max_depth": 3,
            "learning_rate": 0.2,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "n_jobs": 1,
            "random_state": 0,
        },
    )
    monkeypatch.setattr(
        "src.external_fraud.training_models.RF_PARAMS",
        {
            "n_estimators": 15,
            "max_depth": 6,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "n_jobs": 1,
            "random_state": 0,
        },
    )
    return root


def test_experiment_spec_parsing():
    assert experiment_spec("XGB_FULL")["feature_set"] == "FULL"
    assert experiment_spec("RF_NO_AGE_GENDER")["family"] == "random_forest"


def test_load_verifies_encoding_and_labels(tiny_processed):
    data = load_external_training_data(tiny_processed)
    assert data.feature_manifest["encoding_version"] == EXPECTED_ENCODING_VERSION
    assert set(np.unique(data.y_train)).issubset({0, 1})
    assert TARGET_COLUMN not in data.X_train.columns
    assert "first" not in data.X_train.columns
    assert list(data.X_train.columns) == list(data.X_val.columns) == list(data.X_test.columns)


def test_select_prefers_higher_pr_auc():
    a = ExperimentResult(
        experiment_id="A",
        family="xgboost",
        feature_set="FULL",
        status="success",
        metrics_validation={"pr_auc": 0.4, "f2": 0.3, "precision": 0.5, "recall": 0.4, "fp": 10},
        threshold={"threshold": 0.2},
        feature_columns=["amt"],
        n_features=1,
    )
    b = ExperimentResult(
        experiment_id="B",
        family="random_forest",
        feature_set="FULL",
        status="success",
        metrics_validation={"pr_auc": 0.6, "f2": 0.25, "precision": 0.4, "recall": 0.5, "fp": 20},
        threshold={"threshold": 0.3},
        feature_columns=["amt"],
        n_features=1,
    )
    sel = select_final_configuration([a, b])
    assert sel["selected_experiment_id"] == "B"
    assert sel["selected_before_test"] is True


def test_full_training_pipeline_tiny(tiny_processed, tmp_path):
    out = tmp_path / "models_ext"
    ulb = Path("models/fraud_model.joblib")
    meta = Path("models/model_metadata.json")
    sha_m = file_sha256(ulb) if ulb.is_file() else None
    sha_j = file_sha256(meta) if meta.is_file() else None

    result = run_external_training(
        processed_dir=tiny_processed, model_dir=out, seed=0, skip_test=False
    )
    assert result["selection"]["selected_experiment_id"] in {
        "XGB_FULL",
        "XGB_NO_AGE_GENDER",
        "RF_FULL",
        "RF_NO_AGE_GENDER",
    }
    assert (out / FINAL_MODEL_FILE).is_file()
    meta_payload = json.loads((out / FINAL_METADATA_FILE).read_text(encoding="utf-8"))
    assert "threshold" in meta_payload
    assert meta_payload["threshold_selected_on"] == "validation"
    assert meta_payload["n_features"] == len(meta_payload["feature_columns"])
    assert result["test_metrics"] is not None

    bundle = joblib.load(out / FINAL_MODEL_FILE)
    assert list(bundle["feature_columns"]) == meta_payload["feature_columns"]
    data = load_external_training_data(tiny_processed)
    X = data.X_val.loc[:, bundle["feature_columns"]].to_numpy(dtype=np.float32)
    s1 = predict_scores(bundle["model"], X)
    s2 = predict_scores(bundle["model"], X)
    np.testing.assert_allclose(s1, s2)

    if sha_m is not None:
        assert file_sha256(ulb) == sha_m
    if sha_j is not None:
        assert file_sha256(meta) == sha_j


def test_test_eval_does_not_change_threshold(tiny_processed, tmp_path):
    out = tmp_path / "models_ext2"
    result = run_external_training(
        processed_dir=tiny_processed, model_dir=out, seed=1, skip_test=True
    )
    frozen_thr = float(result["selection"]["threshold"])
    data = load_external_training_data(tiny_processed)
    bundle = joblib.load(out / FINAL_MODEL_FILE)
    test = evaluate_final_on_test(
        model=bundle["model"],
        feature_columns=bundle["feature_columns"],
        threshold=frozen_thr,
        data=data,
    )
    assert test["threshold"] == frozen_thr
    assert test["evaluated_once"] is True
