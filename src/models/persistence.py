"""Save / reload the final model and its metadata in ``models/``.

Files
    fraud_model.joblib    full scikit-learn Pipeline: preprocessor + model. It takes RAW
                          features (Time, V1..V28, Amount - or the configuration without Time)
                          and returns scores through ``src.models.scoring.get_scores``.
    model_metadata.json   version, threshold, risk-score calibration, feature names,
                          hyper-parameters, validation/test metrics, MLflow ids and library
                          versions - everything needed to reload and audit the model.

SECURITY NOTE: joblib/pickle files can execute code when loaded. Only load model files
you created yourself.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Mapping

import joblib

from src.models.specs import STRATEGY_CLASS_WEIGHT, scenario_label

MODEL_FILE = "fraud_model.joblib"
METADATA_FILE = "model_metadata.json"

#: Duplicate scenario -> explicit policy name stored in the metadata.
DUPLICATES_POLICY = {"A_keep_all": "keep_all", "B_dedup": "dedup"}


def save_final_model(pipeline: Any, metadata: dict[str, Any], model_dir: str | os.PathLike[str]) -> dict[str, Path]:
    out = Path(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / MODEL_FILE
    meta_path = out / METADATA_FILE
    joblib.dump(pipeline, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return {"model": model_path, "metadata": meta_path}


def clarify_metadata(
    metadata: Mapping[str, Any],
    run_params: Mapping[str, Any],
    split_assignment_sha256: str,
    amendment: str | None = None,
    amended_utc: str | None = None,
) -> dict[str, Any]:
    """Return a copy of ``metadata`` with explicit, unambiguous description of the training setup.

    Only descriptive fields are added or corrected. The model, its threshold, the risk-score
    calibration and every metric are copied unchanged.

    * ``has_time`` / ``duplicates_policy`` / ``scenario_label``: the scenario letter (A/B, duplicates)
      and the feature-configuration letter (``A_with_time`` / ``B_no_time``) are independent.
    * ``class_weighting``: the weighting that was *actually applied*. ``spw_power`` is a hyper-parameter
      of the class-weight strategy only; with strategy ``none`` the effective ``scale_pos_weight`` is 1.0
      and ``spw_power`` is removed from ``hyperparameters`` so that it cannot be misread.
    * ``split_assignment_sha256``: SHA-256 of the saved split table.
    """
    out = copy.deepcopy(dict(metadata))
    strategy = out["imbalance_strategy"]
    applied_weighting = strategy == STRATEGY_CLASS_WEIGHT

    hyper = dict(out.get("hyperparameters", {}))
    if not applied_weighting:
        hyper.pop("spw_power", None)  # not applied when the strategy is not class_weight
    out["hyperparameters"] = hyper

    weighting: dict[str, Any] = {"strategy": strategy, "spw_power_applied": applied_weighting}
    if "scale_pos_weight" in run_params:
        weighting["scale_pos_weight"] = float(run_params["scale_pos_weight"])
    if "class_weight" in run_params:
        weighting["class_weight"] = str(run_params["class_weight"])
    out["class_weighting"] = weighting

    out["has_time"] = "Time" in out["feature_names"]
    out["duplicates_policy"] = DUPLICATES_POLICY[out["dataset_scenario"]]
    out["scenario_label"] = scenario_label(out["dataset_scenario"])
    out["feature_config_note"] = (
        f"feature_config '{out['feature_config']}' lists the input features ({len(out['feature_names'])}); its letter is "
        "independent of the duplicate scenario letter (A = keep duplicates, B = remove them)."
    )
    out["split_assignment_sha256"] = split_assignment_sha256

    if amendment:
        out.setdefault("metadata_amendments", []).append(
            {"utc": amended_utc, "description": amendment, "model_file_changed": False, "threshold_changed": False}
        )
    return out


def load_final_model(model_dir: str | os.PathLike[str]) -> tuple[Any, dict[str, Any]]:
    """Return ``(pipeline, metadata)``; raises a helpful error if the model has not been created."""
    out = Path(model_dir)
    model_path, meta_path = out / MODEL_FILE, out / METADATA_FILE
    missing = [p.name for p in (model_path, meta_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {out}. Train and evaluate first: "
            "python scripts/train.py; python scripts/compare_models.py; python scripts/evaluate.py"
        )
    return joblib.load(model_path), json.loads(meta_path.read_text(encoding="utf-8"))
