"""Evaluation charts: confusion matrices, PR curves, metric comparisons, importances.

Charts use matplotlib's object-oriented ``Figure`` API (no pyplot state), so they are
safe in scripts, tests and MLflow logging regardless of the active backend.
Every function saves a PNG and returns the path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score, precision_recall_curve

NORMAL_COLOR = "#2b7bba"
FRAUD_COLOR = "#d62728"
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def _save(fig: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    return path


def plot_confusion_matrix(counts: dict[str, int], title: str, path: str | Path) -> Path:
    """Confusion matrix with raw counts and row-normalised percentages."""
    cm = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    fig = Figure(figsize=(5.2, 4.4))
    ax = fig.subplots()
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]:,}\n({row_pct[i, j]:.1f}% of row)", ha="center", va="center",
                    color="white" if row_pct[i, j] > 55 else "black", fontsize=10)
    ax.set_xticks([0, 1], ["Predicted normal", "Predicted fraud"])
    ax.set_yticks([0, 1], ["Actual normal", "Actual fraud"])
    ax.set_title(title, fontsize=10)
    return _save(fig, path)


def plot_precision_recall_curves(
    curves: Sequence[tuple[str, np.ndarray, np.ndarray]],
    path: str | Path,
    title: str = "Precision-Recall curves",
    operating_points: Sequence[tuple[float, float]] | None = None,
) -> Path:
    """PR curves for several (label, y_true, scores) entries, with the no-skill baseline."""
    fig = Figure(figsize=(7.5, 5.5))
    ax = fig.subplots()
    base = None
    for i, (label, y, s) in enumerate(curves):
        y = np.asarray(y)
        p, r, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        ax.plot(r, p, color=PALETTE[i % len(PALETTE)], label=f"{label} (AP={ap:.3f})", linewidth=1.6)
        base = float(y.mean())
    if base is not None:
        ax.axhline(base, color="grey", linestyle=":", label=f"no-skill ({base:.4f})")
    if operating_points:
        for i, (r, p) in enumerate(operating_points):
            ax.scatter([r], [p], color=PALETTE[i % len(PALETTE)], zorder=5, s=45, edgecolor="black")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.03)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_metric_comparison(df: pd.DataFrame, path: str | Path, label_col: str = "label",
                           metrics: Sequence[str] = ("precision", "recall", "f1"),
                           title: str = "Precision / Recall / F1") -> Path:
    """Grouped bars of precision, recall and F1 per model/configuration."""
    n = len(df)
    fig = Figure(figsize=(max(7, 0.9 * n + 3), 5))
    ax = fig.subplots()
    width = 0.8 / len(metrics)
    x = np.arange(n)
    for i, m in enumerate(metrics):
        ax.bar(x + i * width - 0.4 + width / 2, df[m], width=width, label=m.capitalize(), color=PALETTE[i])
    ax.set_xticks(x, df[label_col], rotation=40, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title, fontsize=11)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def plot_pr_auc_comparison(df: pd.DataFrame, path: str | Path, label_col: str = "label",
                           value_col: str = "pr_auc", title: str = "PR-AUC (average precision)",
                           color_col: str | None = None) -> Path:
    """Horizontal bar chart of PR-AUC, best at the top."""
    d = df.sort_values(value_col, ascending=True)
    fig = Figure(figsize=(9, max(3.5, 0.32 * len(d) + 1.5)))
    ax = fig.subplots()
    if color_col:
        cats = list(dict.fromkeys(d[color_col]))
        colors = [PALETTE[cats.index(c) % len(PALETTE)] for c in d[color_col]]
    else:
        colors = NORMAL_COLOR
    bars = ax.barh(d[label_col], d[value_col], color=colors)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in d[value_col]], padding=3, fontsize=8)
    if color_col:
        from matplotlib.patches import Patch

        ax.legend(handles=[Patch(color=PALETTE[i % len(PALETTE)], label=str(c)) for i, c in enumerate(cats)],
                  loc="lower right", fontsize=8, title=color_col)
    ax.set_xlim(0, max(1.0, float(d[value_col].max()) * 1.1))
    ax.set_xlabel("PR-AUC")
    ax.set_title(title, fontsize=11)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, path)


def plot_feature_importance(df: pd.DataFrame, title: str, path: str | Path,
                            value_col: str = "importance", top_n: int = 20,
                            error_col: str | None = None) -> Path:
    """Horizontal bars of the ``top_n`` most important features (df has 'feature' + value_col)."""
    d = df.sort_values(value_col, ascending=False).head(top_n).iloc[::-1]
    fig = Figure(figsize=(7.5, max(3.5, 0.28 * len(d) + 1.5)))
    ax = fig.subplots()
    ax.barh(d["feature"], d[value_col], xerr=d[error_col] if error_col else None, color=NORMAL_COLOR)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(value_col.replace("_", " "))
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, path)


def plot_threshold_study(study: pd.DataFrame, chosen: float, path: str | Path,
                         title: str = "Precision / Recall / F1 vs threshold (validation)") -> Path:
    fig = Figure(figsize=(8, 4.8))
    ax = fig.subplots()
    for col, color in (("precision", PALETTE[0]), ("recall", PALETTE[3]), ("f1", PALETTE[2]), ("f2", PALETTE[1])):
        ax.plot(study["threshold"], study[col], label=col.upper() if col.startswith("f") else col.capitalize(), color=color)
    ax.axvline(chosen, color="black", linestyle="--", label=f"chosen = {chosen:.4g}")
    ax.set_xlabel("Decision threshold on the model score")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.03)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return _save(fig, path)
