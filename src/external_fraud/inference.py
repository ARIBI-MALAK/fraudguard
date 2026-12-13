"""Local inference for the external business fraud engine (D5.3).

Loads the D5.2 ``external_fraud_model.joblib`` bundle plus the D5.1.1
``preprocessor.joblib`` (not embedded in the model bundle). Reuses
``derive_engineered_frame_for_inference`` and ``ExternalFraudPreprocessor``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from src.external_fraud.constants import (
    DEFAULT_MODEL_BUNDLE,
    DEFAULT_MODEL_METADATA,
    DEFAULT_PREPROCESSOR_ARTIFACT,
    ENGINE_BUSINESS_ID,
    PII_COLUMNS,
    RISK_LEVEL_BOUNDARIES,
    RISK_LEVELS,
)
from src.external_fraud.training_constants import (
    EXPECTED_ENCODING_VERSION,
    EXPECTED_N_FEATURES_FULL,
)
from src.external_fraud.exceptions import (
    ArtifactError,
    FeatureContractError,
    InvalidTransactionError,
)
from src.external_fraud.features import derive_engineered_frame_for_inference
from src.external_fraud.preprocessor import ExternalFraudPreprocessor
from src.external_fraud.schemas import raw_transaction_to_frame, validate_raw_transaction

def raw_score_to_risk_level(risk_score: int) -> str:
    """Map integer risk_score to LOW / MEDIUM / HIGH / CRITICAL."""
    low, mid, high = RISK_LEVEL_BOUNDARIES
    if risk_score < low:
        return RISK_LEVELS[0]
    if risk_score < mid:
        return RISK_LEVELS[1]
    if risk_score < high:
        return RISK_LEVELS[2]
    return RISK_LEVELS[3]


def raw_score_to_display(risk_score: float) -> int:
    """Integer 0-100 ranking index from raw model score (not calibrated probability)."""
    return int(np.clip(round(float(risk_score) * 100.0), 0, 100))


@dataclass(frozen=True)
class ExternalFraudPrediction:
    prediction: str  # FRAUD | NON_FRAUD
    risk_score: int
    risk_level: str
    threshold: float
    engine: str
    score_note: str = (
        "risk_score is round(raw_model_score * 100); a ranking index, not a calibrated "
        "probability of fraud."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.prediction,
            "risk_score": self.risk_score,
            "risk_level": self.risk_level,
            "threshold": self.threshold,
            "engine": self.engine,
            "score_note": self.score_note,
        }


class ExternalFraudInferenceEngine:
    """Score one raw business transaction through the D5.1.1 → D5.2 pipeline."""

    def __init__(
        self,
        model: Any,
        preprocessor: ExternalFraudPreprocessor,
        feature_columns: list[str],
        threshold: float,
        *,
        experiment_id: str,
        encoding_version: str,
        engine_id: str = ENGINE_BUSINESS_ID,
    ) -> None:
        if not preprocessor.fitted_:
            raise ArtifactError("Preprocessor is not fitted")
        if getattr(preprocessor, "encoding_version_", None) != EXPECTED_ENCODING_VERSION:
            raise ArtifactError(
                f"Incompatible preprocessor encoding "
                f"{getattr(preprocessor, 'encoding_version_', None)!r}"
            )
        if list(feature_columns) != list(preprocessor.feature_columns_):
            raise FeatureContractError("feature_columns disagree with preprocessor")
        if len(feature_columns) != EXPECTED_N_FEATURES_FULL:
            raise FeatureContractError(
                f"Expected {EXPECTED_N_FEATURES_FULL} features, got {len(feature_columns)}"
            )
        self._model = model
        self._preprocessor = preprocessor
        self._feature_columns = list(feature_columns)
        self._threshold = float(threshold)
        self._experiment_id = experiment_id
        self._encoding_version = encoding_version
        self._engine_id = engine_id

    @property
    def feature_columns(self) -> list[str]:
        return list(self._feature_columns)

    @property
    def threshold(self) -> float:
        return self._threshold

    @classmethod
    def load(
        cls,
        bundle_path: str | Path = DEFAULT_MODEL_BUNDLE,
        preprocessor_path: str | Path = DEFAULT_PREPROCESSOR_ARTIFACT,
        metadata_path: str | Path | None = DEFAULT_MODEL_METADATA,
    ) -> ExternalFraudInferenceEngine:
        bundle_path = Path(bundle_path)
        preprocessor_path = Path(preprocessor_path)
        if not bundle_path.is_file():
            raise ArtifactError(f"Model bundle not found: {bundle_path}")
        if not preprocessor_path.is_file():
            raise ArtifactError(
                f"Preprocessor artefact not found: {preprocessor_path} "
                "(required; not embedded in external_fraud_model.joblib)"
            )

        bundle = joblib.load(bundle_path)
        for key in ("model", "feature_columns", "threshold", "experiment_id", "encoding_version"):
            if key not in bundle:
                raise ArtifactError(f"Bundle missing key: {key}")

        preprocessor = ExternalFraudPreprocessor.load(str(preprocessor_path))
        encoding = bundle["encoding_version"]
        if encoding != EXPECTED_ENCODING_VERSION:
            raise ArtifactError(f"Bundle encoding_version={encoding!r} incompatible")

        if metadata_path is not None:
            meta_file = Path(metadata_path)
            if meta_file.is_file():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                meta_thr = float(meta.get("threshold", bundle["threshold"]))
                bundle_thr = float(bundle["threshold"])
                if abs(meta_thr - bundle_thr) > 1e-9:
                    raise ArtifactError(
                        f"threshold mismatch bundle={bundle_thr} metadata={meta_thr}"
                    )

        return cls(
            model=bundle["model"],
            preprocessor=preprocessor,
            feature_columns=list(bundle["feature_columns"]),
            threshold=float(bundle["threshold"]),
            experiment_id=str(bundle["experiment_id"]),
            encoding_version=str(encoding),
        )

    @classmethod
    def load_default(cls) -> ExternalFraudInferenceEngine:
        return cls.load()

    def transform_features(self, transaction: Mapping[str, Any]) -> pd.DataFrame:
        """Raw transaction → 79 model features (D5.1.1 path, no PII retained)."""
        frame = raw_transaction_to_frame(transaction)
        engineered = derive_engineered_frame_for_inference(frame)
        features = self._preprocessor.transform(engineered)
        self._assert_feature_matrix(features)
        return features

    def raw_model_score(self, features: pd.DataFrame) -> float:
        X = np.ascontiguousarray(features.loc[:, self._feature_columns].to_numpy(dtype=np.float32))
        proba = self._model.predict_proba(X)
        return float(proba[0, 1])

    def predict(self, transaction: Mapping[str, Any]) -> ExternalFraudPrediction:
        """Score one validated raw transaction."""
        validate_raw_transaction(transaction)
        features = self.transform_features(transaction)
        raw = self.raw_model_score(features)
        flagged = raw >= self._threshold
        risk_score = raw_score_to_display(raw)
        prediction = "FRAUD" if flagged else "NON_FRAUD"
        return ExternalFraudPrediction(
            prediction=prediction,
            risk_score=risk_score,
            risk_level=raw_score_to_risk_level(risk_score),
            threshold=self._threshold,
            engine=self._engine_id,
        )

    def _assert_feature_matrix(self, features: pd.DataFrame) -> None:
        if list(features.columns) != self._feature_columns:
            raise FeatureContractError(
                f"Feature order mismatch.\n got={list(features.columns)}\n"
                f"expected={self._feature_columns}"
            )
        banned = set(PII_COLUMNS) | {"is_fraud", "cc_num", "trans_num", "dob"}
        if banned.intersection(features.columns):
            raise FeatureContractError("PII or label leaked into feature matrix")
        for col in features.columns:
            if "__" in col:
                uniq = set(pd.unique(features[col]))
                if not uniq.issubset({0, 1}):
                    raise FeatureContractError(f"One-hot column {col} not binary: {uniq}")


def parity_pipeline_predict(
    transaction: Mapping[str, Any],
    *,
    model: Any,
    preprocessor: ExternalFraudPreprocessor,
    feature_columns: list[str],
    threshold: float,
) -> ExternalFraudPrediction:
    """Reference path using the same public helpers (for tests)."""
    engine = ExternalFraudInferenceEngine(
        model=model,
        preprocessor=preprocessor,
        feature_columns=feature_columns,
        threshold=threshold,
        experiment_id="parity",
        encoding_version=EXPECTED_ENCODING_VERSION,
    )
    return engine.predict(transaction)