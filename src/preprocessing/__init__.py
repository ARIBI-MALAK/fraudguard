"""Preprocessing: feature configurations, scaling pipeline, group-aware splitting."""

from src.preprocessing.features import (
    CONFIG_A,
    CONFIG_B,
    FEATURE_CONFIGS,
    get_feature_columns,
    prepare_xy,
    select_features,
    separate_target,
)
from src.preprocessing.pipeline import (
    build_preprocessor,
    fit_preprocessor,
    load_preprocessor,
    save_preprocessor,
)
from src.preprocessing.splitting import (
    SCENARIO_DEDUP,
    SCENARIO_KEEP_ALL,
    SPLIT_NAMES,
    build_split_assignment,
    compute_group_ids,
    verify_split,
)

__all__ = [
    "CONFIG_A",
    "CONFIG_B",
    "FEATURE_CONFIGS",
    "SCENARIO_DEDUP",
    "SCENARIO_KEEP_ALL",
    "SPLIT_NAMES",
    "build_preprocessor",
    "build_split_assignment",
    "compute_group_ids",
    "fit_preprocessor",
    "get_feature_columns",
    "load_preprocessor",
    "prepare_xy",
    "save_preprocessor",
    "select_features",
    "separate_target",
    "verify_split",
]
