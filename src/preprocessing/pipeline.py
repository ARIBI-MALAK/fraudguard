"""Reusable scikit-learn preprocessing pipeline.

* ``Time`` and ``Amount`` (when present in the configuration) are scaled with
  ``StandardScaler``.
* ``V1..V28`` are passed through unchanged (they are already PCA components).
* The pipeline is fitted on TRAINING data only. Validation / test data are only
  ever transformed with the training statistics.
* Input and output are pandas DataFrames, so column names are preserved. This
  works unchanged with Random Forest and XGBoost (tree models do not need scaling,
  but scaling does not hurt them, and the same features can feed other models).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.schema import TARGET_COLUMN
from src.preprocessing.features import SCALED_COLUMNS, get_feature_columns

PREPROCESSOR_FILE = "preprocessor.joblib"
CONFIG_FILE = "preprocessing_config.json"


def build_preprocessor(config: str) -> Pipeline:
    """Create an UNFITTED preprocessing pipeline for a feature configuration."""
    columns = get_feature_columns(config)
    scaled = [c for c in columns if c in SCALED_COLUMNS]
    unchanged = [c for c in columns if c not in SCALED_COLUMNS]

    column_transformer = ColumnTransformer(
        transformers=[
            ("scale_time_amount", StandardScaler(), scaled),
            ("keep_v_features", "passthrough", unchanged),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    return Pipeline([("preprocess", column_transformer)])


def fit_preprocessor(X_train: pd.DataFrame, config: str) -> Pipeline:
    """Fit the preprocessing pipeline on TRAINING features only."""
    if TARGET_COLUMN in X_train.columns:
        raise ValueError(f"'{TARGET_COLUMN}' must not be part of the features passed to the preprocessor.")
    expected = get_feature_columns(config)
    if list(X_train.columns) != expected:
        raise ValueError(
            f"Columns do not match configuration '{config}'.\n  expected: {expected}\n  got: {list(X_train.columns)}"
        )
    pipeline = build_preprocessor(config)
    pipeline.fit(X_train)
    return pipeline


def get_feature_names_out(pipeline: Pipeline) -> list[str]:
    """Names (and order) of the columns produced by the fitted pipeline."""
    return [str(n) for n in pipeline.named_steps["preprocess"].get_feature_names_out()]


def describe_preprocessor(
    pipeline: Pipeline, config: str, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """JSON-serialisable description of a FITTED preprocessor (the saved configuration)."""
    ct: ColumnTransformer = pipeline.named_steps["preprocess"]
    scaler: StandardScaler = ct.named_transformers_["scale_time_amount"]
    scaled_cols = [str(c) for c in scaler.feature_names_in_]
    info: dict[str, Any] = {
        "feature_config": config,
        "input_columns": get_feature_columns(config),
        "scaled_columns": scaled_cols,
        "unchanged_columns": [c for c in get_feature_columns(config) if c not in scaled_cols],
        "output_feature_names": get_feature_names_out(pipeline),
        "scaler": {
            "type": "StandardScaler",
            "mean": {c: float(m) for c, m in zip(scaled_cols, scaler.mean_)},
            "scale": {c: float(s) for c, s in zip(scaled_cols, scaler.scale_)},
            "n_samples_seen": int(scaler.n_samples_seen_),
        },
        "fitted_on": "training split only",
        "sklearn_version": sklearn.__version__,
    }
    if extra:
        info.update(extra)
    return info


def save_preprocessor(
    pipeline: Pipeline,
    out_dir: str | os.PathLike[str],
    config: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Save the fitted pipeline (joblib) and its configuration/feature names (JSON)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pipeline_path = out / PREPROCESSOR_FILE
    config_path = out / CONFIG_FILE
    joblib.dump(pipeline, pipeline_path)
    config_path.write_text(
        json.dumps(describe_preprocessor(pipeline, config, extra), indent=2), encoding="utf-8"
    )
    return {"pipeline": pipeline_path, "config": config_path}


def load_preprocessor(directory: str | os.PathLike[str]) -> Pipeline:
    """Load a fitted preprocessing pipeline saved by :func:`save_preprocessor`."""
    path = Path(directory) / PREPROCESSOR_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"No saved preprocessor at {path}. Run 'python scripts/prepare_data.py' first."
        )
    return joblib.load(path)
