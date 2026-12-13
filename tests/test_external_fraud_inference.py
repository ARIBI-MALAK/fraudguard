"""Tests for D5.3 external fraud inference engine."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.data.report import file_sha256
from src.external_fraud.constants import (
    DEFAULT_MODEL_BUNDLE,
    DEFAULT_PREPROCESSOR_ARTIFACT,
    ENGINE_BUSINESS_ID,
    PII_COLUMNS,
    RAW_INFERENCE_COLUMNS,
)
from src.external_fraud.exceptions import (
    ArtifactError,
    InvalidTransactionError,
    MissingFieldError,
)
from src.external_fraud.features import derive_engineered_frame_for_inference
from src.external_fraud.inference import (
    ExternalFraudInferenceEngine,
    parity_pipeline_predict,
    raw_score_to_display,
    raw_score_to_risk_level,
)
from src.external_fraud.preprocessor import ExternalFraudPreprocessor
from src.external_fraud.schemas import raw_transaction_to_frame, validate_raw_transaction
from src.external_fraud.training_models import predict_scores


@pytest.fixture(scope="module")
def engine() -> ExternalFraudInferenceEngine:
    bundle = Path(DEFAULT_MODEL_BUNDLE)
    prep = Path(DEFAULT_PREPROCESSOR_ARTIFACT)
    if not bundle.is_file() or not prep.is_file():
        pytest.skip("D5.2 / D5.1.1 artefacts not present on disk")
    return ExternalFraudInferenceEngine.load_default()


@pytest.fixture(scope="module")
def valid_transaction(engine) -> dict:
  # Use a merchant known to the train preprocessor when possible.
    prep = engine._preprocessor  # noqa: SLF001 — test fixture
    merchants = prep.frequent_values_.get("merchant") or []
    merchant = merchants[0] if merchants else "fraud_Rippin, Kub and Mann"
    return {
        "trans_date_trans_time": "2020-03-15 14:22:10",
        "merchant": merchant,
        "category": "grocery_pos",
        "amt": 25.0,
        "gender": "F",
        "state": "NC",
        "city_pop": 3495,
        "job": "Psychologist, counselling",
        "dob": "1988-03-09",
        "lat": 36.0788,
        "long": -81.1781,
        "merch_lat": 36.011293,
        "merch_long": -82.048315,
    }


def test_load_bundle_and_preprocessor(engine):
    assert len(engine.feature_columns) == 79
    assert engine.threshold == pytest.approx(0.9145247042179108)
    assert engine._experiment_id == "XGB_FULL"  # noqa: SLF001


def test_missing_field_rejected():
    base = {k: "x" for k in RAW_INFERENCE_COLUMNS}
    base["amt"] = 10.0
    base["city_pop"] = 1000
    base["lat"] = base["long"] = base["merch_lat"] = base["merch_long"] = 1.0
    base["dob"] = "1990-01-01"
    base["trans_date_trans_time"] = "2020-01-01 00:00:00"
    del base["merchant"]
    with pytest.raises(MissingFieldError):
        validate_raw_transaction(base)


def test_negative_amount_rejected(valid_transaction):
    tx = dict(valid_transaction)
    tx["amt"] = -1.0
    with pytest.raises(InvalidTransactionError, match="amt"):
        validate_raw_transaction(tx)


def test_forbidden_pii_rejected(valid_transaction):
    tx = dict(valid_transaction)
    tx["cc_num"] = 123
    with pytest.raises(InvalidTransactionError, match="Forbidden"):
        validate_raw_transaction(tx)


def test_unknown_category_handled(engine, valid_transaction):
    tx = dict(valid_transaction)
    tx["category"] = "category_never_seen_in_train_xyz"
    result = engine.predict(tx)
    assert result.prediction in {"FRAUD", "NON_FRAUD"}
    assert 0 <= result.risk_score <= 100


def test_seventy_nine_features_exact_order(engine, valid_transaction):
    feats = engine.transform_features(valid_transaction)
    assert len(feats.columns) == 79
    assert list(feats.columns) == engine.feature_columns


def test_risk_score_and_threshold(engine, valid_transaction):
    result = engine.predict(valid_transaction)
    feats = engine.transform_features(valid_transaction)
    raw = engine.raw_model_score(feats)
    assert result.risk_score == raw_score_to_display(raw)
    if raw >= engine.threshold:
        assert result.prediction == "FRAUD"
    else:
        assert result.prediction == "NON_FRAUD"
    assert result.risk_level == raw_score_to_risk_level(result.risk_score)


def test_output_has_no_pii(valid_transaction, engine):
    result = engine.predict(valid_transaction)
    payload = json.dumps(result.to_dict())
    for token in ("dob", "cc_num", "Psychologist", "36.0788", "Banks", "street"):
        assert token not in payload
    for col in PII_COLUMNS:
        assert col not in result.to_dict()


def test_parity_with_d5_1_1_pipeline(engine, valid_transaction):
    frame = raw_transaction_to_frame(valid_transaction)
    engineered = derive_engineered_frame_for_inference(frame)
    features = engine._preprocessor.transform(engineered)  # noqa: SLF001
    X = np.ascontiguousarray(features.loc[:, engine.feature_columns].to_numpy(dtype=np.float32))
    direct = float(predict_scores(engine._model, X)[0])  # noqa: SLF001
    via_engine = engine.raw_model_score(features)
    assert direct == pytest.approx(via_engine, rel=1e-6)
    parity = parity_pipeline_predict(
        valid_transaction,
        model=engine._model,  # noqa: SLF001
        preprocessor=engine._preprocessor,  # noqa: SLF001
        feature_columns=engine.feature_columns,
        threshold=engine.threshold,
    )
    assert parity.risk_score == engine.predict(valid_transaction).risk_score


def test_reproducibility(engine, valid_transaction):
    a = engine.predict(valid_transaction)
    b = engine.predict(valid_transaction)
    assert a.to_dict() == b.to_dict()


def test_engine_business_id(valid_transaction, engine):
    assert engine.predict(valid_transaction).engine == ENGINE_BUSINESS_ID


def test_ulb_artifacts_unchanged():
    ulb_model = Path("models/fraud_model.joblib")
    ulb_meta = Path("models/model_metadata.json")
    if not ulb_model.is_file():
        pytest.skip("ULB model not present")
    assert file_sha256(ulb_model) == "5960302f3885396ebfb8a6c573e41fe9e973170cbe890d00ca9548875de45587"
    if ulb_meta.is_file():
        assert file_sha256(ulb_meta) == "7a733d0918cb4ef321d88a01824993bfddb6007d893589f9b520bbd8a73d9d46"


def test_bundle_without_preprocessor_raises(tmp_path):
    bundle = joblib.load(DEFAULT_MODEL_BUNDLE)
    joblib.dump(bundle, tmp_path / "only_model.joblib")
    with pytest.raises(ArtifactError, match="Preprocessor"):
        ExternalFraudInferenceEngine.load(
            bundle_path=tmp_path / "only_model.joblib",
            preprocessor_path=tmp_path / "missing_preprocessor.joblib",
        )