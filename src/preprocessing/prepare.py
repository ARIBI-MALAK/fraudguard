"""End-to-end data preparation: split -> verify -> fit preprocessors -> save artifacts.

Artifacts written to ``data/processed/`` (the raw CSV is never touched):

    split_assignment.csv.gz            one row per CSV row: row_id, group_id, split, kept_in_dedup
    split_metadata.json                seed, method, split statistics, verification, limitations
    scenario_<A|B>_.../features_<A|B>_.../preprocessor.joblib
    scenario_<A|B>_.../features_<A|B>_.../preprocessing_config.json   (scaler stats, feature names)

To avoid storing duplicate copies of a 150 MB dataset, the processed *data* is not
written out: the split table plus the raw CSV fully define every split, and the
fitted preprocessors define the scaling. Use :func:`load_prepared_split` to get
ready-to-use ``X`` / ``y`` for any (scenario, feature configuration, split).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn

from src.data.report import file_sha256
from src.preprocessing.features import FEATURE_CONFIGS, prepare_xy
from src.preprocessing.pipeline import (
    describe_preprocessor,
    fit_preprocessor,
    load_preprocessor,
    save_preprocessor,
)
from src.preprocessing.splitting import (
    DEFAULT_FRACTIONS,
    SCENARIOS,
    SPLIT_NAMES,
    build_split_assignment,
    split_row_positions,
    summarize_splits,
    verify_split,
)

ASSIGNMENT_FILE = "split_assignment.csv.gz"
METADATA_FILE = "split_metadata.json"

SCENARIO_DESCRIPTIONS = {
    "A_keep_all": "Keep every original row (duplicates stay, but identical feature records are kept inside one split).",
    "B_dedup": "Experimental: remove exact duplicate rows (keep the first occurrence); same split assignment as A.",
}


def preprocessor_dir(processed_dir: str | os.PathLike[str], scenario: str, config: str) -> Path:
    """Folder holding the fitted preprocessor for (scenario, feature configuration)."""
    return Path(processed_dir) / f"scenario_{scenario}" / f"features_{config}"


def run_preparation(
    df: pd.DataFrame,
    processed_dir: str | os.PathLike[str],
    seed: int = 42,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
    method: str = "cumulative",
    source_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run the whole preparation and return the metadata dict (also saved as JSON)."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Group-aware stratified split + independent verification.
    assignment = build_split_assignment(df, seed=seed, fractions=fractions, method=method)
    verification = verify_split(df, assignment, fractions=fractions)
    summary = summarize_splits(df, assignment)

    # 2) Fit preprocessors on TRAINING rows only - one per (scenario, feature configuration).
    preprocessors: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        train_df = df.iloc[split_row_positions(assignment, "train", scenario)]
        for config in FEATURE_CONFIGS:
            X_train, _ = prepare_xy(train_df, config)
            pipeline = fit_preprocessor(X_train, config)
            folder = preprocessor_dir(out_dir, scenario, config)
            extra = {
                "duplicate_scenario": scenario,
                "duplicate_scenario_description": SCENARIO_DESCRIPTIONS[scenario],
                "n_training_rows": int(len(X_train)),
                "random_seed": seed,
            }
            save_preprocessor(pipeline, folder, config, extra=extra)
            preprocessors.append(
                {
                    "scenario": scenario,
                    "feature_config": config,
                    "path": str(folder),
                    "n_training_rows": int(len(X_train)),
                    "n_output_features": len(describe_preprocessor(pipeline, config)["output_feature_names"]),
                }
            )

    # 3) Save the split table and the metadata.
    assignment.to_csv(out_dir / ASSIGNMENT_FILE, index=False, compression="gzip")
    metadata: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_csv": None,
        "n_rows": int(len(df)),
        "random_seed": seed,
        "fractions": dict(zip(SPLIT_NAMES, fractions)),
        "split_method": method,
        "group_definition": "rows with identical Time, V1..V28 and Amount (Class excluded)",
        "scenarios": SCENARIO_DESCRIPTIONS,
        "feature_configs": FEATURE_CONFIGS,
        "split_summary": summary,
        "verification": verification,
        "preprocessors": preprocessors,
        "assignment_file": ASSIGNMENT_FILE,
        "split_assignment_sha256": file_sha256(out_dir / ASSIGNMENT_FILE),  # integrity of the saved split table
        "library_versions": {"pandas": pd.__version__, "scikit_learn": sklearn.__version__},
    }
    if source_path is not None:
        metadata["source_csv"] = {"path": str(source_path), "sha256": file_sha256(source_path)}
    (out_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_assignment(processed_dir: str | os.PathLike[str]) -> pd.DataFrame:
    """Load the saved split table."""
    path = Path(processed_dir) / ASSIGNMENT_FILE
    if not path.exists():
        raise FileNotFoundError(f"No split table at {path}. Run 'python scripts/prepare_data.py' first.")
    assignment = pd.read_csv(path)
    assignment["split"] = pd.Categorical(assignment["split"], categories=list(SPLIT_NAMES))
    return assignment


def load_prepared_split(
    df: pd.DataFrame,
    processed_dir: str | os.PathLike[str],
    split: str,
    scenario: str,
    config: str,
    transform: bool = True,
    preprocessor_scenario: str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` for one split of one (scenario, feature configuration).

    ``df`` must be the unmodified dataset the split was created from (same row order);
    its length is checked. With ``transform=True`` the features are scaled using the
    preprocessor that was fitted on the TRAINING split of that scenario.

    ``preprocessor_scenario`` (default: same as ``scenario``) lets you select the ROWS of
    one scenario but transform them with the preprocessor fitted for another. It is used
    to evaluate a scenario-A model on the de-duplicated (scenario-B) rows, so that models
    from both scenarios can be compared on the very same transactions.
    """
    assignment = load_assignment(processed_dir)
    if len(assignment) != len(df):
        raise ValueError(
            f"Dataset has {len(df)} rows but the saved split was made for {len(assignment)} rows. "
            "Re-run 'python scripts/prepare_data.py'."
        )
    rows = df.iloc[split_row_positions(assignment, split, scenario)]
    X, y = prepare_xy(rows, config)
    if transform:
        pipeline = load_preprocessor(preprocessor_dir(processed_dir, preprocessor_scenario or scenario, config))
        X = pipeline.transform(X)
    return X, y
