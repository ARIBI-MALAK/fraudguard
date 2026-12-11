"""Load the Phase-3 splits and preprocessors for modelling.

Two deliberately separate entry points:

* :func:`load_experiment_data` - **training** and **validation** data only. This is
  everything model training, hyper-parameter choice, threshold selection and model
  selection are allowed to see.
* :func:`load_test_features` - the **test** rows. Used only by ``scripts/evaluate.py``
  after the final model and its threshold have been frozen on validation.

The Phase-3 splits and fitted preprocessors are reused as they are; nothing is re-split.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from src.data.schema import TARGET_COLUMN
from src.preprocessing.features import get_feature_columns
from src.preprocessing.pipeline import load_preprocessor
from src.preprocessing.prepare import load_assignment, load_prepared_split, preprocessor_dir
from src.preprocessing.splitting import SCENARIO_DEDUP, split_row_positions


@dataclass
class ExperimentData:
    """Training + validation data for one (scenario, feature configuration).

    ``X_*`` are already transformed by the preprocessor fitted on this scenario's
    training split. ``X_val_common`` / ``y_val_common`` are the de-duplicated validation
    rows (scenario B's validation set) transformed with THIS scenario's preprocessor: every
    scenario/configuration is also scored on these identical transactions so they can be
    compared fairly.
    """

    scenario: str
    feature_config: str
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_val_common: pd.DataFrame
    y_val_common: pd.Series
    preprocessor: Pipeline
    preprocessor_path: Path
    raw_feature_columns: list[str]
    raw_example: pd.DataFrame  # a few RAW validation rows (input example for logged models)

    @property
    def sizes(self) -> dict[str, int]:
        return {
            "n_train": len(self.X_train),
            "n_train_fraud": int(self.y_train.sum()),
            "n_val": len(self.X_val),
            "n_val_fraud": int(self.y_val.sum()),
            "n_val_common": len(self.X_val_common),
            "n_val_common_fraud": int(self.y_val_common.sum()),
        }


def load_experiment_data(
    df: pd.DataFrame,
    processed_dir: str | os.PathLike[str],
    scenario: str,
    feature_config: str,
) -> ExperimentData:
    """Load train + validation (+ the common de-duplicated validation set). NEVER the test split."""
    X_train, y_train = load_prepared_split(df, processed_dir, "train", scenario, feature_config)
    X_val, y_val = load_prepared_split(df, processed_dir, "validation", scenario, feature_config)
    if scenario == SCENARIO_DEDUP:
        X_common, y_common = X_val, y_val  # already the de-duplicated rows
    else:
        X_common, y_common = load_prepared_split(
            df, processed_dir, "validation", SCENARIO_DEDUP, feature_config, preprocessor_scenario=scenario
        )
    pre_dir = preprocessor_dir(processed_dir, scenario, feature_config)
    raw_val, _ = load_prepared_split(df, processed_dir, "validation", scenario, feature_config, transform=False)
    return ExperimentData(
        scenario=scenario,
        feature_config=feature_config,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_val_common=X_common,
        y_val_common=y_common,
        preprocessor=load_preprocessor(pre_dir),
        preprocessor_path=pre_dir,
        raw_feature_columns=get_feature_columns(feature_config),
        raw_example=raw_val.head(3).copy(),
    )


def load_raw_split(
    df: pd.DataFrame,
    processed_dir: str | os.PathLike[str],
    split: str,
    scenario: str,
    feature_config: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Untransformed feature rows + labels of a split (for scoring with a full Pipeline)."""
    assignment = load_assignment(processed_dir)
    if len(assignment) != len(df):
        raise ValueError(f"Dataset has {len(df)} rows but the saved split was made for {len(assignment)} rows.")
    rows = df.iloc[split_row_positions(assignment, split, scenario)]
    X = rows[get_feature_columns(feature_config)].copy()
    y = rows[TARGET_COLUMN].astype("int64").copy()
    return X, y


def load_test_features(
    df: pd.DataFrame,
    processed_dir: str | os.PathLike[str],
    scenario: str,
    feature_config: str,
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """RAW test rows (``own`` = the scenario's own test set, ``common`` = de-duplicated test rows).

    Only for the final evaluation after model + threshold selection. The returned features
    are untransformed; the saved full pipeline (preprocessor + model) transforms them.
    """
    own = load_raw_split(df, processed_dir, "test", scenario, feature_config)
    common = load_raw_split(df, processed_dir, "test", SCENARIO_DEDUP, feature_config)
    return {"own": own, "common": common}


def verify_inputs(df: pd.DataFrame, processed_dir: str | os.PathLike[str], source_csv: str | os.PathLike[str] | None = None) -> dict:
    """Sanity checks before any long experiment: split table, preprocessors and (optionally) CSV hash."""
    import json

    from src.data.report import file_sha256
    from src.preprocessing.features import FEATURE_CONFIGS
    from src.preprocessing.prepare import METADATA_FILE
    from src.preprocessing.splitting import SCENARIOS

    processed_dir = Path(processed_dir)
    meta_path = processed_dir / METADATA_FILE
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found. Run 'python scripts/prepare_data.py' (Phase 3) first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assignment = load_assignment(processed_dir)
    problems: list[str] = []
    if len(assignment) != len(df):
        problems.append(f"split table has {len(assignment)} rows, dataset has {len(df)}")
    if not meta.get("verification", {}).get("passed", False):
        problems.append("saved split verification did not pass")
    for scenario in SCENARIOS:
        for config in FEATURE_CONFIGS:
            if not (preprocessor_dir(processed_dir, scenario, config) / "preprocessor.joblib").exists():
                problems.append(f"missing preprocessor for {scenario}/{config}")
    sha_ok = None
    if source_csv is not None and meta.get("source_csv"):
        sha_ok = file_sha256(source_csv) == meta["source_csv"]["sha256"]
        if not sha_ok:
            problems.append("raw CSV hash differs from the one used to build the split")
    split_hash_ok = None  # older split metadata has no table hash: nothing to compare
    if meta.get("split_assignment_sha256"):
        split_hash_ok = file_sha256(processed_dir / meta.get("assignment_file", "split_assignment.csv.gz")) == meta["split_assignment_sha256"]
        if not split_hash_ok:
            problems.append("split table hash differs from the one recorded in split_metadata.json (split table modified?)")
    if problems:
        raise RuntimeError("Input verification failed:\n  - " + "\n  - ".join(problems))
    return {
        "rows": int(len(df)),
        "split_seed": meta["random_seed"],
        "split_method": meta["split_method"],
        "split_verification_passed": True,
        "csv_hash_matches_split": sha_ok,
        "split_table_hash_matches": split_hash_ok,
        "source_sha256": (meta.get("source_csv") or {}).get("sha256"),
    }
