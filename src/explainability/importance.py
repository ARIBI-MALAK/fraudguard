"""Feature importance: native (RF / XGBoost) and permutation importance.

IMPORTANT - what these numbers do and do not mean
    V1..V28 are anonymised PCA components. An importance value says how much the *model*
    relies on a component, not what that component means financially. No business meaning
    should be attached to a V-feature name. ``Time`` (seconds since the first transaction
    of the dataset) and ``Amount`` are the only features with a direct interpretation.

    * Native importance is model-specific: Random Forest = mean decrease in impurity,
      XGBoost = total gain. It is computed on training and can favour features with many
      split points.
    * Permutation importance is computed on VALIDATION data (never test): the drop in
      average precision when one feature's values are shuffled.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def native_importance(estimator: Any, feature_names: Sequence[str]) -> pd.DataFrame | None:
    """Normalised native importance (sums to 1), or ``None`` if the model has none (Isolation Forest)."""
    feature_names = list(feature_names)
    if hasattr(estimator, "get_booster"):  # XGBoost: total gain per feature
        gain = estimator.get_booster().get_score(importance_type="gain")
        values = np.array([gain.get(name, 0.0) for name in feature_names], dtype=float)
        kind = "xgboost_gain"
    elif hasattr(estimator, "feature_importances_"):  # Random Forest: mean decrease in impurity
        values = np.asarray(estimator.feature_importances_, dtype=float)
        kind = "mean_decrease_impurity"
    else:
        return None
    total = values.sum()
    values = values / total if total > 0 else values
    out = pd.DataFrame({"feature": feature_names, "importance": values, "kind": kind})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def permutation_importance_table(
    estimator: Any,
    X_val: pd.DataFrame,
    y_val: pd.Series | np.ndarray,
    n_repeats: int = 3,
    seed: int = 42,
    n_jobs: int = 1,
    max_normal_rows: int | None = None,
) -> pd.DataFrame:
    """Permutation importance measured as the drop in average precision (PR-AUC) on validation.

    ``max_normal_rows`` optionally keeps all fraud rows but only a random sample of normal
    rows to speed things up (the PR-AUC *level* then differs from the full-set value, but
    the ranking of features stays meaningful). ``None`` uses every validation row.
    """
    y = pd.Series(np.asarray(y_val).astype(int), index=X_val.index)
    X = X_val
    if max_normal_rows is not None and (y == 0).sum() > max_normal_rows:
        rng = np.random.default_rng(seed)
        normal_idx = rng.choice(y.index[y == 0].to_numpy(), size=max_normal_rows, replace=False)
        keep = np.sort(np.concatenate([y.index[y == 1].to_numpy(), normal_idx]))
        X, y = X.loc[keep], y.loc[keep]
    result = permutation_importance(
        estimator, X, y, scoring="average_precision", n_repeats=n_repeats, random_state=seed, n_jobs=n_jobs
    )
    out = pd.DataFrame(
        {
            "feature": list(X.columns),
            "importance": result.importances_mean,
            "std": result.importances_std,
        }
    )
    out["n_rows"] = len(X)
    out["n_repeats"] = n_repeats
    return out.sort_values("importance", ascending=False).reset_index(drop=True)
