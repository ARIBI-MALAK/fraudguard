"""Experiment definitions: model families, hyper-parameter grids and run naming.

The grids are intentionally small - a handful of reasonable configurations per model,
chosen to keep every fit fast on a laptop (Random Forest ~30-60 s, XGBoost a few
seconds). Hyper-parameters are chosen on VALIDATION data only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FAMILY_RF = "random_forest"
FAMILY_XGB = "xgboost"
FAMILY_IF = "isolation_forest"
FAMILIES = (FAMILY_RF, FAMILY_XGB, FAMILY_IF)
SUPERVISED_FAMILIES = (FAMILY_RF, FAMILY_XGB)

# Class-imbalance strategies
STRATEGY_CLASS_WEIGHT = "class_weight"        # RF: class_weight; XGB: scale_pos_weight (from training data)
STRATEGY_NONE = "none"                        # no imbalance handling (baseline)
STRATEGY_SMOTE = "smote"                      # SMOTE on the TRAINING data only (complementary experiment)
STRATEGY_UNSUPERVISED = "unsupervised"        # Isolation Forest: labels are not used for fitting

SHORT_FAMILY = {FAMILY_RF: "RF", FAMILY_XGB: "XGB", FAMILY_IF: "IF"}

#: SMOTE settings (training data only): minority raised to 10% of the majority count.
SMOTE_SAMPLING_STRATEGY = 0.1
SMOTE_K_NEIGHBORS = 5


@dataclass(frozen=True)
class ModelSpec:
    """One model configuration to train."""

    family: str
    config_id: str
    params: dict[str, Any] = field(default_factory=dict)
    strategy: str = STRATEGY_CLASS_WEIGHT

    def with_strategy(self, strategy: str) -> "ModelSpec":
        return ModelSpec(self.family, self.config_id, dict(self.params), strategy)


# --- Hyper-parameter grids ----------------------------------------------------------

RF_GRID = [
    ModelSpec(FAMILY_RF, "rf_d8", {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 5}),
    ModelSpec(FAMILY_RF, "rf_d12", {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 3}),
    ModelSpec(FAMILY_RF, "rf_d16", {"n_estimators": 200, "max_depth": 16, "min_samples_leaf": 2}),
]

# spw_power: scale_pos_weight = (n_negative / n_positive) ** spw_power, from TRAINING labels.
XGB_GRID = [
    ModelSpec(FAMILY_XGB, "xgb_d3_lr10", {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.10, "min_child_weight": 1, "spw_power": 1.0}),
    ModelSpec(FAMILY_XGB, "xgb_d4_lr05", {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "min_child_weight": 1, "spw_power": 1.0}),
    ModelSpec(FAMILY_XGB, "xgb_d6_lr05", {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05, "min_child_weight": 5, "spw_power": 1.0}),
    ModelSpec(FAMILY_XGB, "xgb_d4_lr05_sqrtw", {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "min_child_weight": 1, "spw_power": 0.5}),
]

IF_GRID = [
    ModelSpec(FAMILY_IF, "if_n100_s256", {"n_estimators": 100, "max_samples": 256}, STRATEGY_UNSUPERVISED),
    ModelSpec(FAMILY_IF, "if_n300_s256", {"n_estimators": 300, "max_samples": 256}, STRATEGY_UNSUPERVISED),
    ModelSpec(FAMILY_IF, "if_n200_s2048", {"n_estimators": 200, "max_samples": 2048}, STRATEGY_UNSUPERVISED),
]

GRIDS = {FAMILY_RF: RF_GRID, FAMILY_XGB: XGB_GRID, FAMILY_IF: IF_GRID}


def candidate_specs(family: str, quick: bool = False) -> list[ModelSpec]:
    """Grid for a family. ``quick`` shrinks everything for a fast smoke run (NOT for real results)."""
    grid = GRIDS[family]
    if not quick:
        return list(grid)
    first = grid[0]
    params = dict(first.params)
    if "n_estimators" in params:
        params["n_estimators"] = 30 if family == FAMILY_RF else 60
    return [ModelSpec(first.family, first.config_id + "_quick", params, first.strategy)]


# --- Naming ------------------------------------------------------------------------


def scenario_label(scenario: str) -> str:
    """'A_keep_all' -> 'A'."""
    return scenario.split("_", 1)[0]


def features_label(feature_config: str) -> str:
    """'A_with_time' -> 'with_time', 'B_no_time' -> 'no_time'."""
    return feature_config.split("_", 1)[1]


def run_name(spec: ModelSpec, scenario: str, feature_config: str) -> str:
    """Identifiable MLflow run name: model | scenario | time | imbalance strategy | config."""
    return " | ".join(
        [
            SHORT_FAMILY[spec.family],
            f"scenario {scenario_label(scenario)}",
            features_label(feature_config),
            spec.strategy,
            spec.config_id,
        ]
    )
