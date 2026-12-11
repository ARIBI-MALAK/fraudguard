"""Tiny markdown table helper shared by the report scripts (no ``tabulate`` dependency)."""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Columns holding counts: shown as integers even when pandas stored them as floats.
COUNT_COLUMNS = {"tp", "fp", "tn", "fn", "TP", "FP", "TN", "FN", "transactions", "frauds", "n_flagged"}


def md_table(df: pd.DataFrame, floats: int = 4) -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table."""

    def fmt(value, column: str) -> str:
        if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
            return ""
        if column in COUNT_COLUMNS and isinstance(value, (int, float, np.integer, np.floating)):
            return f"{int(value):,}"
        if isinstance(value, (float, np.floating)):
            return f"{value:.{floats}f}"
        return str(value)

    columns = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in columns) + " |", "|" + "---|" * len(columns)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v, c) for v, c in zip(row, columns)) + " |")
    return "\n".join(lines)
