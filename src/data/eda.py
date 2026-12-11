"""Exploratory data analysis helpers.

Two kinds of functions:

* ``compute_*`` / ``eda_results`` - calculate statistics from the DataFrame
  (nothing is hard-coded; everything is derived from the actual data).
* ``plot_*`` - draw one chart each. They return the matplotlib figure and, when
  ``save_to`` is given, save it as PNG.

The notebook ``notebooks/01_eda.ipynb`` and ``scripts/run_eda.py`` both use these
functions, so the notebook and the saved reports always agree.

EDA is descriptive only: no model is trained and no data is modified or dropped.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.schema import FEATURE_COLUMNS, TARGET_COLUMN, V_COLUMNS
from src.preprocessing.splitting import compute_group_ids

NORMAL_COLOR = "#2b7bba"
FRAUD_COLOR = "#d62728"
SECONDS_PER_HOUR = 3600.0


def use_headless_backend() -> None:
    """Use the non-interactive Agg backend (for scripts; notebooks keep their inline backend)."""
    matplotlib.use("Agg", force=True)


def _finish(fig: plt.Figure, save_to: str | os.PathLike[str] | None) -> plt.Figure:
    fig.tight_layout()
    if save_to is not None:
        path = Path(save_to)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig


# ======================================================================================
# Statistics
# ======================================================================================


def compute_overview(df: pd.DataFrame) -> dict[str, Any]:
    dtype_counts = df.dtypes.astype(str).value_counts()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 1),
        "dtype_counts": {k: int(v) for k, v in dtype_counts.items()},
    }


def compute_class_stats(df: pd.DataFrame) -> dict[str, Any]:
    counts = df[TARGET_COLUMN].value_counts()
    normal, fraud = int(counts.get(0, 0)), int(counts.get(1, 0))
    total = normal + fraud
    return {
        "normal": normal,
        "fraud": fraud,
        "fraud_pct": round(100 * fraud / total, 4),
        "normal_pct": round(100 * normal / total, 4),
        "normal_per_fraud": round(normal / fraud, 2) if fraud else None,
        "one_fraud_every_n_transactions": round(total / fraud, 1) if fraud else None,
    }


def compute_describe(df: pd.DataFrame) -> pd.DataFrame:
    """``describe()`` for every column (transposed: one row per column)."""
    return df.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T


def compute_amount_stats(df: pd.DataFrame) -> dict[str, Any]:
    def stats(s: pd.Series) -> dict[str, float]:
        return {
            "count": int(s.count()),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "median": float(s.median()),
            "p75": float(s.quantile(0.75)),
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
        }

    out = {"overall": stats(df["Amount"])}
    for label, cls in (("normal", 0), ("fraud", 1)):
        out[label] = stats(df.loc[df[TARGET_COLUMN] == cls, "Amount"])
    out["zero_amount_rows"] = int((df["Amount"] == 0).sum())
    out["zero_amount_fraud_rows"] = int(((df["Amount"] == 0) & (df[TARGET_COLUMN] == 1)).sum())
    out["skewness"] = float(df["Amount"].skew())
    return out


def compute_time_stats(df: pd.DataFrame, n_bins: int = 8) -> dict[str, Any]:
    """Time statistics, plus fraud rate in equal-width time bins (Time = seconds since first transaction)."""
    t = df["Time"]
    edges = np.linspace(t.min(), t.max() + 1e-9, n_bins + 1)
    bins = pd.cut(t, bins=edges, include_lowest=True, right=False)
    table = df.groupby(bins, observed=False)[TARGET_COLUMN].agg(rows="size", fraud="sum")
    table["fraud_pct"] = (100 * table["fraud"] / table["rows"]).round(4)
    return {
        "min_seconds": float(t.min()),
        "max_seconds": float(t.max()),
        "span_hours": round(float((t.max() - t.min()) / SECONDS_PER_HOUR), 2),
        "bins": [
            {
                "from_hour": round(float(iv.left) / SECONDS_PER_HOUR, 1),
                "to_hour": round(float(iv.right) / SECONDS_PER_HOUR, 1),
                "rows": int(row["rows"]),
                "fraud": int(row["fraud"]),
                "fraud_pct": float(row["fraud_pct"]),
            }
            for iv, row in table.iterrows()
        ],
    }


def compute_feature_separation(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive class separation per feature.

    ``std_mean_diff`` = (mean_fraud - mean_normal) / pooled standard deviation. It is
    a descriptive statistic only (not a model, not feature selection). Sorted by
    absolute value, largest first.
    """
    normal = df[df[TARGET_COLUMN] == 0]
    fraud = df[df[TARGET_COLUMN] == 1]
    rows = []
    for col in FEATURE_COLUMNS:
        n0, n1 = len(normal), len(fraud)
        v0, v1 = normal[col].var(), fraud[col].var()
        pooled = np.sqrt(((n0 - 1) * v0 + (n1 - 1) * v1) / (n0 + n1 - 2))
        rows.append(
            {
                "feature": col,
                "mean_normal": normal[col].mean(),
                "mean_fraud": fraud[col].mean(),
                "std_mean_diff": (fraud[col].mean() - normal[col].mean()) / pooled if pooled else 0.0,
            }
        )
    out = pd.DataFrame(rows)
    return out.reindex(out["std_mean_diff"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def compute_correlations(df: pd.DataFrame) -> dict[str, Any]:
    corr = df[[*FEATURE_COLUMNS, TARGET_COLUMN]].corr()
    with_class = corr[TARGET_COLUMN].drop(TARGET_COLUMN)
    top_class = with_class.reindex(with_class.abs().sort_values(ascending=False).index).head(10)

    features = corr.drop(index=TARGET_COLUMN, columns=TARGET_COLUMN)
    upper = features.where(np.triu(np.ones(features.shape, dtype=bool), k=1))
    pairs = upper.stack().rename("corr").reset_index()
    pairs.columns = ["feature_1", "feature_2", "corr"]
    top_pairs = pairs.reindex(pairs["corr"].abs().sort_values(ascending=False).index).head(5)

    v_corr = corr.loc[V_COLUMNS, V_COLUMNS].to_numpy()
    v_off_diag = np.abs(v_corr[~np.eye(len(V_COLUMNS), dtype=bool)])
    return {
        "matrix": corr,
        "top_with_class": {k: round(float(v), 4) for k, v in top_class.items()},
        "top_feature_pairs": [
            {"a": r.feature_1, "b": r.feature_2, "corr": round(float(r.corr), 4)}
            for r in top_pairs.itertuples()
        ],
        "max_abs_corr_among_v_features": float(v_off_diag.max()),
    }


def compute_missing(df: pd.DataFrame) -> dict[str, Any]:
    missing = df.isna().sum()
    return {
        "total_missing": int(missing.sum()),
        "columns_with_missing": {str(c): int(n) for c, n in missing.items() if n > 0},
        "rows_with_any_missing": int(df.isna().any(axis=1).sum()),
    }


def compute_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Duplicate analysis (reported only - nothing is removed)."""
    dup_mask = df.duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    by_class = df.loc[dup_mask, TARGET_COLUMN].value_counts()
    class_counts = df[TARGET_COLUMN].value_counts()

    group_ids = compute_group_ids(df[FEATURE_COLUMNS])
    sizes = np.bincount(group_ids)
    multi = sizes > 1
    # Do identical feature records ever carry different labels?
    label_min = pd.Series(df[TARGET_COLUMN].to_numpy()).groupby(group_ids).min()
    label_max = pd.Series(df[TARGET_COLUMN].to_numpy()).groupby(group_ids).max()
    conflicting = int((label_min != label_max).sum())

    size_dist = pd.Series(sizes[multi]).value_counts().sort_index()
    return {
        "duplicate_rows": n_dup,
        "duplicate_pct": round(100 * n_dup / len(df), 4),
        "duplicates_normal": int(by_class.get(0, 0)),
        "duplicates_fraud": int(by_class.get(1, 0)),
        "fraud_removed_pct_of_all_fraud": round(100 * int(by_class.get(1, 0)) / int(class_counts.get(1, 1)), 4),
        "normal_removed_pct_of_all_normal": round(100 * int(by_class.get(0, 0)) / int(class_counts.get(0, 1)), 4),
        "feature_only_duplicate_rows": int(df.duplicated(subset=FEATURE_COLUMNS, keep="first").sum()),
        "distinct_feature_records": int(len(sizes)),
        "groups_with_multiple_rows": int(multi.sum()),
        "rows_in_multi_row_groups": int(sizes[multi].sum()),
        "largest_group_size": int(sizes.max()),
        "group_size_distribution": {int(k): int(v) for k, v in size_dist.items()},
        "groups_with_conflicting_labels": conflicting,
        "fraud_rate_after_removal_pct": round(
            100 * (int(class_counts.get(1, 0)) - int(by_class.get(1, 0))) / (len(df) - n_dup), 4
        ),
    }


def compute_outliers(df: pd.DataFrame, iqr_factor: float = 1.5) -> pd.DataFrame:
    """Per-feature outlier rates using Tukey fences (fences computed on ALL rows).

    Outliers are only *reported*. They are not removed: in fraud detection the
    unusual transactions are frequently exactly the ones of interest.
    """
    is_fraud = df[TARGET_COLUMN].to_numpy() == 1
    rows = []
    for col in FEATURE_COLUMNS:
        s = df[col]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outlier = ((s < q1 - iqr_factor * iqr) | (s > q3 + iqr_factor * iqr)).to_numpy()
        rows.append(
            {
                "feature": col,
                "outlier_pct_all": 100 * outlier.mean(),
                "outlier_pct_normal": 100 * outlier[~is_fraud].mean(),
                "outlier_pct_fraud": 100 * outlier[is_fraud].mean(),
            }
        )
    out = pd.DataFrame(rows)
    out["fraud_minus_normal_pp"] = out["outlier_pct_fraud"] - out["outlier_pct_normal"]
    return out


def eda_results(df: pd.DataFrame) -> dict[str, Any]:
    """Compute every EDA statistic and return one JSON-serialisable dict."""
    describe = compute_describe(df)
    separation = compute_feature_separation(df)
    corr = compute_correlations(df)
    outliers = compute_outliers(df)
    v_stats = describe.loc[V_COLUMNS]

    return {
        "overview": compute_overview(df),
        "class": compute_class_stats(df),
        "describe_time_amount": describe.loc[["Time", "Amount"]].round(4).to_dict(orient="index"),
        "v_features_summary": {
            "mean_range": [float(v_stats["mean"].min()), float(v_stats["mean"].max())],
            "std_range": [float(v_stats["std"].min()), float(v_stats["std"].max())],
            "min_overall": float(v_stats["min"].min()),
            "max_overall": float(v_stats["max"].max()),
        },
        "amount": compute_amount_stats(df),
        "time": compute_time_stats(df),
        "feature_separation_top10": separation.head(10).round(4).to_dict(orient="records"),
        "feature_separation_all": separation.round(4).to_dict(orient="records"),
        "correlations": {k: v for k, v in corr.items() if k != "matrix"},
        "missing": compute_missing(df),
        "duplicates": compute_duplicates(df),
        "outliers_top10_by_fraud_rate": outliers.sort_values("outlier_pct_fraud", ascending=False)
        .head(10)
        .round(3)
        .to_dict(orient="records"),
        "outliers_summary": {
            "mean_outlier_pct_normal": round(float(outliers["outlier_pct_normal"].mean()), 3),
            "mean_outlier_pct_fraud": round(float(outliers["outlier_pct_fraud"].mean()), 3),
            "features_where_fraud_outlier_rate_higher": int((outliers["fraud_minus_normal_pp"] > 0).sum()),
            "n_features": int(len(outliers)),
            "method": "Tukey fences (1.5 x IQR) computed on all rows",
        },
    }


# ======================================================================================
# Charts
# ======================================================================================


def plot_class_distribution(df: pd.DataFrame, save_to=None) -> plt.Figure:
    stats = compute_class_stats(df)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, log in zip(axes, (False, True)):
        bars = ax.bar(["Normal (0)", "Fraud (1)"], [stats["normal"], stats["fraud"]], color=[NORMAL_COLOR, FRAUD_COLOR])
        ax.bar_label(bars, labels=[f"{stats['normal']:,}", f"{stats['fraud']:,}"], padding=3)
        if log:
            ax.set_yscale("log")
        ax.set_title("Class distribution" + (" (log scale)" if log else " (linear scale)"))
        ax.set_ylabel("Transactions")
    fig.suptitle(f"Fraud = {stats['fraud_pct']}% of transactions  |  {stats['normal_per_fraud']} normal per fraud", y=1.02)
    return _finish(fig, save_to)


def plot_amount_distribution(df: pd.DataFrame, save_to=None) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    log_amount = np.log10(df["Amount"] + 1)
    bins = np.linspace(0, log_amount.max(), 50)
    for cls, color, label in ((0, NORMAL_COLOR, "Normal"), (1, FRAUD_COLOR, "Fraud")):
        axes[0].hist(log_amount[df[TARGET_COLUMN] == cls], bins=bins, density=True, alpha=0.55, color=color, label=label)
    axes[0].set_xlabel("log10(Amount + 1)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Amount distribution (log scale, normalised per class)")
    axes[0].legend()

    plot_df = df.assign(log_amount=log_amount, Class=df[TARGET_COLUMN].map({0: "Normal", 1: "Fraud"}))
    sns.boxplot(data=plot_df, x="Class", y="log_amount", hue="Class",
                palette={"Normal": NORMAL_COLOR, "Fraud": FRAUD_COLOR}, ax=axes[1], legend=False)
    axes[1].set_title("Amount by class (log scale)")
    axes[1].set_ylabel("log10(Amount + 1)")

    axes[2].hist(df["Amount"].clip(upper=df["Amount"].quantile(0.99)), bins=60, color="#6b6b6b")
    axes[2].set_title("Amount, clipped at 99th percentile")
    axes[2].set_xlabel("Amount")
    axes[2].set_yscale("log")
    return _finish(fig, save_to)


def plot_time_distribution(df: pd.DataFrame, save_to=None) -> plt.Figure:
    hours = df["Time"] / SECONDS_PER_HOUR
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].hist(hours, bins=48, color="#6b6b6b")
    axes[0].set_title("Transactions over time")
    axes[0].set_xlabel("Hours since first transaction")
    axes[0].set_ylabel("Transactions")

    bins = np.linspace(0, hours.max(), 49)
    for cls, color, label in ((0, NORMAL_COLOR, "Normal"), (1, FRAUD_COLOR, "Fraud")):
        axes[1].hist(hours[df[TARGET_COLUMN] == cls], bins=bins, density=True, alpha=0.55, color=color, label=label)
    axes[1].set_title("Time distribution by class (normalised)")
    axes[1].set_xlabel("Hours since first transaction")
    axes[1].legend()

    time_bins = compute_time_stats(df, n_bins=16)["bins"]
    labels = [f"{b['from_hour']:.0f}-{b['to_hour']:.0f}" for b in time_bins]
    axes[2].bar(labels, [b["fraud_pct"] for b in time_bins], color=FRAUD_COLOR)
    axes[2].set_title("Fraud rate per time bin")
    axes[2].set_xlabel("Hours since first transaction")
    axes[2].set_ylabel("Fraud %")
    axes[2].tick_params(axis="x", rotation=60)
    return _finish(fig, save_to)


def plot_feature_distributions(df: pd.DataFrame, save_to=None) -> plt.Figure:
    """Per-class density of V1..V28 (central 99% range, normalised per class)."""
    fig, axes = plt.subplots(7, 4, figsize=(16, 20))
    for ax, col in zip(axes.ravel(), V_COLUMNS):
        lo, hi = df[col].quantile([0.005, 0.995])
        bins = np.linspace(lo, hi, 50)
        for cls, color in ((0, NORMAL_COLOR), (1, FRAUD_COLOR)):
            ax.hist(df.loc[df[TARGET_COLUMN] == cls, col].clip(lo, hi), bins=bins,
                    density=True, alpha=0.55, color=color)
        ax.set_title(col, fontsize=10)
        ax.tick_params(labelsize=8)
    fig.suptitle("V1-V28 distributions: normal (blue) vs fraud (red), central 99% range", y=1.001, fontsize=13)
    return _finish(fig, save_to)


def plot_feature_separation(df: pd.DataFrame, save_to=None) -> plt.Figure:
    sep = compute_feature_separation(df)
    fig, ax = plt.subplots(figsize=(9, 8))
    colors = [FRAUD_COLOR if v > 0 else NORMAL_COLOR for v in sep["std_mean_diff"]]
    ax.barh(sep["feature"][::-1], sep["std_mean_diff"][::-1], color=colors[::-1])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("(mean fraud - mean normal) / pooled std")
    ax.set_title("Class separation per feature (descriptive, not a model)")
    return _finish(fig, save_to)


def plot_correlation_heatmap(df: pd.DataFrame, save_to=None) -> plt.Figure:
    corr = compute_correlations(df)["matrix"]
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={"width_ratios": [3, 1.2]})
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True, ax=axes[0],
                cbar_kws={"shrink": 0.7}, xticklabels=True, yticklabels=True)
    axes[0].set_title("Correlation matrix (features and Class)")
    axes[0].tick_params(labelsize=7)

    with_class = corr[TARGET_COLUMN].drop(TARGET_COLUMN)
    with_class = with_class.reindex(with_class.abs().sort_values().index)
    axes[1].barh(with_class.index, with_class.values,
                 color=[FRAUD_COLOR if v > 0 else NORMAL_COLOR for v in with_class.values])
    axes[1].set_title("Correlation with Class")
    axes[1].tick_params(labelsize=7)
    return _finish(fig, save_to)


def plot_duplicates(df: pd.DataFrame, save_to=None) -> plt.Figure:
    dup = compute_duplicates(df)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    bars = axes[0].bar(["Normal (0)", "Fraud (1)"], [dup["duplicates_normal"], dup["duplicates_fraud"]],
                       color=[NORMAL_COLOR, FRAUD_COLOR])
    axes[0].bar_label(bars, padding=3)
    axes[0].set_title("Exact duplicate rows by Class")
    axes[0].set_ylabel("Duplicate rows (after first occurrence)")

    sizes = dup["group_size_distribution"]
    bars = axes[1].bar([str(k) for k in sizes], list(sizes.values()), color="#6b6b6b")
    axes[1].bar_label(bars, padding=2, fontsize=8)
    axes[1].set_title("Identical-record groups: rows per group (groups > 1 row)")
    axes[1].set_xlabel("Rows in group")
    axes[1].set_ylabel("Number of groups")
    return _finish(fig, save_to)


def plot_outliers(df: pd.DataFrame, save_to=None) -> plt.Figure:
    out = compute_outliers(df).sort_values("outlier_pct_fraud", ascending=False)
    x = np.arange(len(out))
    fig, ax = plt.subplots(figsize=(15, 4.8))
    ax.bar(x - 0.2, out["outlier_pct_normal"], width=0.4, color=NORMAL_COLOR, label="Normal")
    ax.bar(x + 0.2, out["outlier_pct_fraud"], width=0.4, color=FRAUD_COLOR, label="Fraud")
    ax.set_xticks(x)
    ax.set_xticklabels(out["feature"], rotation=60, fontsize=8)
    ax.set_ylabel("% of rows outside 1.5 x IQR fences")
    ax.set_title("Outlier rate per feature, by class (reported, not removed)")
    ax.legend()
    return _finish(fig, save_to)


#: Chart name -> (function, file name). Used by the script and the notebook.
CHARTS = {
    "class_distribution": (plot_class_distribution, "class_distribution.png"),
    "amount_distribution": (plot_amount_distribution, "amount_distribution.png"),
    "time_distribution": (plot_time_distribution, "time_distribution.png"),
    "feature_distributions": (plot_feature_distributions, "feature_distributions.png"),
    "feature_separation": (plot_feature_separation, "feature_separation.png"),
    "correlation_heatmap": (plot_correlation_heatmap, "correlation_heatmap.png"),
    "duplicates": (plot_duplicates, "duplicates.png"),
    "outliers": (plot_outliers, "outliers.png"),
}
