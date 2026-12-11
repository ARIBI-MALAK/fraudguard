"""SHAP-based explanations for tree models (Random Forest and XGBoost).

SHAP values describe how each feature moved one prediction away from the model's average
output. They are expressed in the model's own output units (log-odds for XGBoost,
class-1 probability for Random Forest) - not in money and not as a probability of
fraud. V1..V28 are anonymised PCA components, so a contribution says "the model reacted
to component Vk", nothing more.

Isolation Forest is not supported (SHAP's TreeExplainer targets supervised tree models).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def supports_shap(model: Any) -> bool:
    return hasattr(model, "get_booster") or hasattr(model, "estimators_") and hasattr(model, "predict_proba")


def _class1_values(values: Any) -> np.ndarray:
    """Normalise SHAP output to an array (n_rows, n_features) for the fraud class."""
    arr = values.values if hasattr(values, "values") else values
    if isinstance(arr, list):  # old SHAP API: one array per class
        arr = arr[1]
    arr = np.asarray(arr)
    if arr.ndim == 3:  # (n, features, classes)
        arr = arr[:, :, 1]
    return arr


def compute_shap_values(model: Any, X: pd.DataFrame) -> np.ndarray:
    """SHAP values (n_rows, n_features) for the fraud class of a fitted tree model."""
    import shap

    if not supports_shap(model):
        raise TypeError(f"SHAP TreeExplainer is not supported for {type(model).__name__}")
    explainer = shap.TreeExplainer(model)
    return _class1_values(explainer(X, check_additivity=False))


def shap_sample(X: pd.DataFrame, y: pd.Series, n_normal: int = 1500, seed: int = 42) -> pd.DataFrame:
    """All fraud rows + a random sample of normal rows (SHAP on 40k+ rows would be slow)."""
    y = pd.Series(np.asarray(y).astype(int), index=X.index)
    rng = np.random.default_rng(seed)
    normal = y.index[y == 0].to_numpy()
    take = rng.choice(normal, size=min(n_normal, len(normal)), replace=False)
    keep = np.sort(np.concatenate([y.index[y == 1].to_numpy(), take]))
    return X.loc[keep]


def mean_abs_shap_table(values: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    out = pd.DataFrame({"feature": feature_names, "importance": np.abs(values).mean(axis=0)})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def save_shap_summary_plot(values: np.ndarray, X: pd.DataFrame, path: str | Path, title: str) -> Path:
    """SHAP beeswarm summary plot saved as PNG."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import shap

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(values, X, show=False, max_display=15)
    fig = plt.gcf()
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


class TreeContributionExplainer:
    """Per-transaction top contributing features for a fitted (preprocessor + tree model) pipeline."""

    def __init__(self, pipeline: Any) -> None:
        import shap

        self.preprocess = pipeline.steps[0][1]
        self.model = pipeline.steps[-1][1]
        if not supports_shap(self.model):
            raise TypeError(f"Contributions are not supported for {type(self.model).__name__}")
        self.explainer = shap.TreeExplainer(self.model)

    def top_contributions(self, X_raw: pd.DataFrame, k: int = 5) -> list[list[dict[str, Any]]]:
        """For each row, the ``k`` features with the largest absolute SHAP contribution."""
        X = self.preprocess.transform(X_raw)
        values = _class1_values(self.explainer(X, check_additivity=False))
        out: list[list[dict[str, Any]]] = []
        for i in range(len(X)):
            order = np.argsort(-np.abs(values[i]))[:k]
            out.append(
                [
                    {
                        "feature": str(X.columns[j]),
                        "contribution": float(values[i, j]),
                        "direction": "increases_risk" if values[i, j] > 0 else "decreases_risk",
                        "value": float(X_raw.iloc[i][X.columns[j]]),
                    }
                    for j in order
                ]
            )
        return out
