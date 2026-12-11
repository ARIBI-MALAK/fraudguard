"""Build and render a data quality report for a loaded dataset.

Every number in the report is computed from the DataFrame passed in; nothing is
hard-coded or estimated.
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.quality import check_data_quality
from src.data.schema import TARGET_COLUMN


def file_sha256(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file (read-only). Used to prove the original CSV was not modified."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _describe(series: pd.Series) -> dict[str, float]:
    d = series.describe(percentiles=[0.25, 0.5, 0.75, 0.99])
    return {str(k): float(v) for k, v in d.items()}


def build_report(df: pd.DataFrame, source_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Compute a full data-quality profile of ``df`` as a JSON-serialisable dict."""
    quality = check_data_quality(df)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": None,
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 1),
        "quality": quality.to_dict(),
    }

    if source_path is not None:
        p = Path(source_path)
        report["source"] = {
            "path": str(p),
            "size_bytes": p.stat().st_size,
            "sha256": file_sha256(p),
            "last_modified": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(
                timespec="seconds"
            ),
        }

    # Descriptive statistics for Time and Amount (only if numeric).
    summaries: dict[str, Any] = {}
    for col in ("Time", "Amount"):
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            summaries[col] = _describe(df[col])
    report["numeric_summary"] = summaries

    # Amount by class - descriptive only.
    if "Amount" in df.columns and TARGET_COLUMN in df.columns and quality.is_valid:
        by_class = df.groupby(TARGET_COLUMN)["Amount"].agg(["count", "mean", "median", "max"])
        report["amount_by_class"] = {
            str(k): {m: float(v) for m, v in row.items()} for k, row in by_class.iterrows()
        }

    # A few duplicate row indices as examples (rows are NOT removed).
    dup_mask = df.duplicated(keep="first")
    report["duplicate_row_examples_index"] = [int(i) for i in df.index[dup_mask][:5]]
    return report


def render_markdown(report: dict[str, Any]) -> str:
    """Render the report dict as a concise Markdown document."""
    q = report["quality"]
    s = q["stats"]
    lines: list[str] = ["# Data Quality Report - ULB Credit Card Fraud Dataset", ""]
    lines.append(f"_Generated (UTC): {report['generated_at_utc']}_  ")
    lines.append(
        "_All figures below are computed from the actual CSV. The file was opened read-only; "
        "no rows were removed or changed._"
    )
    lines.append("")

    src = report.get("source")
    if src:
        lines += [
            "## Source file",
            f"- Path: `{src['path']}`",
            f"- Size: {src['size_bytes']:,} bytes",
            f"- SHA-256: `{src['sha256']}`",
            f"- Last modified (UTC): {src['last_modified']}",
            "",
        ]

    lines += [
        "## Structure",
        f"- Rows: **{report['shape']['rows']:,}**",
        f"- Columns: **{report['shape']['columns']}**",
        f"- In-memory size: {report['memory_mb']} MB",
    ]
    dtype_counts: dict[str, int] = {}
    for t in report["dtypes"].values():
        dtype_counts[t] = dtype_counts.get(t, 0) + 1
    lines.append("- Data types: " + ", ".join(f"{n} x {t}" for t, n in dtype_counts.items()))
    lines.append("")

    lines += ["## Validation result", f"- Schema valid / no blocking errors: **{q['is_valid']}**"]
    errors = [i for i in q["issues"] if i["severity"] == "error"]
    warnings = [i for i in q["issues"] if i["severity"] == "warning"]
    lines.append(f"- Errors: {len(errors)}")
    for i in errors:
        lines.append(f"  - [{i['code']}] {i['message']}")
    lines.append(f"- Warnings: {len(warnings)}")
    for i in warnings:
        lines.append(f"  - [{i['code']}] {i['message']}")
    lines.append("")

    lines += [
        "## Missing values",
        f"- Total missing values: **{s.get('missing_values_total', 'n/a')}**",
    ]
    if s.get("missing_values_by_column"):
        for col, n in s["missing_values_by_column"].items():
            lines.append(f"  - {col}: {n}")
    lines.append("")

    lines += [
        "## Duplicate rows (reported only, NOT removed)",
        f"- Duplicate rows (after first occurrence): **{s.get('duplicate_rows', 'n/a'):,}** "
        f"({s.get('duplicate_rows_pct', 'n/a')}% of rows)",
    ]
    if s.get("duplicate_rows_by_class"):
        lines.append(
            "- Duplicates by Class: "
            + ", ".join(f"Class {k}: {v}" for k, v in s["duplicate_rows_by_class"].items())
        )
    if report.get("duplicate_row_examples_index"):
        lines.append(f"- Example duplicate row indices: {report['duplicate_row_examples_index']}")
    lines.append("")

    if "class_counts" in s:
        cc = s["class_counts"]
        lines += [
            "## Target distribution (Class)",
            f"- Class 0 (normal): **{cc['0']:,}**",
            f"- Class 1 (fraud): **{cc['1']:,}**",
            f"- Fraud rate: **{s['fraud_rate_pct']}%**",
            f"- Imbalance: {s['imbalance_ratio_normal_per_fraud']} normal transactions per fraud",
            "",
        ]

    if report.get("numeric_summary"):
        lines += ["## Time and Amount summary", "", "| stat | " + " | ".join(report["numeric_summary"]) + " |"]
        lines.append("|---|" + "---|" * len(report["numeric_summary"]))
        stat_names = next(iter(report["numeric_summary"].values())).keys()
        for stat in stat_names:
            row = [f"{report['numeric_summary'][c][stat]:,.2f}" for c in report["numeric_summary"]]
            lines.append(f"| {stat} | " + " | ".join(row) + " |")
        lines.append("")

    if report.get("amount_by_class"):
        lines += ["## Amount by class", "", "| Class | count | mean | median | max |", "|---|---|---|---|---|"]
        for k, v in report["amount_by_class"].items():
            lines.append(
                f"| {k} | {int(v['count']):,} | {v['mean']:,.2f} | {v['median']:,.2f} | {v['max']:,.2f} |"
            )
        lines.append("")

    lines += [
        "## Other checks",
        f"- Infinite values: {s.get('infinite_values_by_column') or 'none'}",
        f"- Negative Time rows: {s.get('negative_time_count', 'n/a')}",
        f"- Negative Amount rows: {s.get('negative_amount_count', 'n/a')}",
        "",
    ]
    return "\n".join(lines)
