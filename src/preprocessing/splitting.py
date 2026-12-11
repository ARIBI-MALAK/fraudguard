"""Group-aware, stratified train / validation / test splitting.

Why groups?
    The ULB dataset contains exact duplicate rows. If copies of the same transaction
    end up in both the training and the test set, the model is evaluated on records
    it has already seen and the metrics are inflated. To prevent that, rows with
    IDENTICAL FEATURE VALUES (Time, V1..V28, Amount - the label is deliberately
    excluded) form a *group*, and a group is never split across train/val/test. This
    holds even if two identical feature records carried different labels.

Why stratified?
    Fraud is ~0.17% of the data, so a plain random split could leave a split with
    very few frauds. Splits are stratified so each one keeps (almost) the same
    fraud rate.

Two methods are available:
    ``"cumulative"`` (default) - fast, seeded, exact. Groups are shuffled within two
        strata (groups containing fraud / groups without fraud) and cut at the
        requested cumulative proportions.
    ``"sgkf"`` - scikit-learn's ``StratifiedGroupKFold`` with 20 folds that are
        merged into train/val/test. Works, but on this dataset (~284k mostly
        single-row groups) it took ~5 minutes in our measurements.

Nothing here modifies the data; the result is a row -> split assignment table.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.schema import FEATURE_COLUMNS, TARGET_COLUMN

SPLIT_NAMES: tuple[str, str, str] = ("train", "validation", "test")
DEFAULT_FRACTIONS: tuple[float, float, float] = (0.70, 0.15, 0.15)

SCENARIO_KEEP_ALL = "A_keep_all"
SCENARIO_DEDUP = "B_dedup"
SCENARIOS: tuple[str, str] = (SCENARIO_KEEP_ALL, SCENARIO_DEDUP)

#: Default tolerance: each split's fraud rate may deviate at most 10% (relative)
#: from the overall fraud rate before we flag a stratification limitation.
DEFAULT_STRATIFICATION_TOLERANCE = 0.10


# --- Groups ----------------------------------------------------------------------


def compute_group_ids(X: pd.DataFrame) -> np.ndarray:
    """Return one integer group id per row; rows with identical feature values share an id.

    Exact (no hashing): each column is factorized and the codes are combined one
    column at a time, re-compressing after every step to avoid integer overflow.
    Pass the FEATURES only - never the ``Class`` column.
    """
    if TARGET_COLUMN in X.columns:
        raise ValueError(f"Group ids must be computed from features only, not '{TARGET_COLUMN}'.")
    key = np.zeros(len(X), dtype=np.int64)
    for column in X.columns:
        codes, uniques = pd.factorize(X[column], use_na_sentinel=False)
        key = key * max(len(uniques), 1) + codes
        key, _ = pd.factorize(key)
    return np.asarray(key, dtype=np.int64)


# --- Assignment methods ----------------------------------------------------------


def _validate_fractions(fractions: tuple[float, ...]) -> None:
    if len(fractions) != 3 or any(f <= 0 for f in fractions) or abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must be three positive numbers summing to 1, got {fractions}")


def _assign_cumulative(
    group_ids: np.ndarray, y: np.ndarray, fractions: tuple[float, ...], seed: int
) -> np.ndarray:
    """Return the split index (0/1/2) of every GROUP using stratified cumulative cuts."""
    n_groups = int(group_ids.max()) + 1
    rows_per_group = np.bincount(group_ids, minlength=n_groups).astype(float)
    fraud_per_group = np.bincount(group_ids, weights=y, minlength=n_groups)
    has_fraud = fraud_per_group > 0

    rng = np.random.default_rng(seed)
    cuts = np.cumsum(fractions)[:-1]
    split_of_group = np.zeros(n_groups, dtype=np.int8)

    # Stratum 1 is balanced on FRAUD rows, stratum 2 on total rows.
    for mask, weights in ((has_fraud, fraud_per_group), (~has_fraud, rows_per_group)):
        ids = np.flatnonzero(mask)
        if ids.size == 0:
            continue
        ids = rng.permutation(ids)
        w = weights[ids]
        midpoints = np.cumsum(w) - w / 2.0  # where each group sits along the cumulative axis
        split_of_group[ids] = np.searchsorted(cuts * w.sum(), midpoints, side="right")
    return split_of_group


def _assign_sgkf(
    group_ids: np.ndarray, y: np.ndarray, fractions: tuple[float, ...], seed: int, n_folds: int = 20
) -> np.ndarray:
    """Return the split index of every GROUP using StratifiedGroupKFold folds."""
    fold_counts = [round(f * n_folds) for f in fractions]
    if sum(fold_counts) != n_folds or any(
        abs(c / n_folds - f) > 1e-9 for c, f in zip(fold_counts, fractions)
    ):
        raise ValueError(f"fractions {fractions} cannot be expressed with {n_folds} folds")

    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    dummy_X = np.zeros((len(y), 1))
    fold_of_row = np.full(len(y), -1, dtype=np.int64)
    for fold, (_, test_idx) in enumerate(splitter.split(dummy_X, y, group_ids)):
        fold_of_row[test_idx] = fold

    # Folds are shuffled (seeded) and dealt out: first train, then validation, then test.
    fold_order = np.random.default_rng(seed).permutation(n_folds)
    split_of_fold = np.empty(n_folds, dtype=np.int8)
    start = 0
    for split_idx, count in enumerate(fold_counts):
        split_of_fold[fold_order[start : start + count]] = split_idx
        start += count

    n_groups = int(group_ids.max()) + 1
    split_of_group = np.zeros(n_groups, dtype=np.int8)
    split_of_group[group_ids] = split_of_fold[fold_of_row]
    return split_of_group


def build_split_assignment(
    df: pd.DataFrame,
    seed: int = 42,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
    method: str = "cumulative",
) -> pd.DataFrame:
    """Create the row -> split assignment table for a labelled dataset.

    Returns a DataFrame (one row per input row, in input order) with columns:

    * ``row_id``          position of the row in the loaded CSV
    * ``group_id``        id of the identical-features group
    * ``split``           ``train`` / ``validation`` / ``test``
    * ``kept_in_dedup``   False for exact duplicate rows that scenario B removes
                          (every copy after the first occurrence)
    """
    _validate_fractions(tuple(fractions))
    if method not in ("cumulative", "sgkf"):
        raise ValueError(f"Unknown split method '{method}'. Use 'cumulative' or 'sgkf'.")
    if len(df) == 0:
        raise ValueError("Cannot split an empty dataset.")

    y = df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    group_ids = compute_group_ids(df[FEATURE_COLUMNS])

    assign = _assign_cumulative if method == "cumulative" else _assign_sgkf
    split_of_group = assign(group_ids, y, tuple(fractions), seed)
    split_idx = split_of_group[group_ids]

    return pd.DataFrame(
        {
            "row_id": np.arange(len(df), dtype=np.int64),
            "group_id": group_ids,
            "split": pd.Categorical.from_codes(split_idx, categories=list(SPLIT_NAMES)),
            "kept_in_dedup": ~df.duplicated(keep="first").to_numpy(),
        }
    )


# --- Selecting rows --------------------------------------------------------------


def split_row_positions(assignment: pd.DataFrame, split: str, scenario: str = SCENARIO_KEEP_ALL) -> np.ndarray:
    """Positions (row ids) belonging to ``split`` under the given duplicate scenario."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split '{split}'. Choose from {SPLIT_NAMES}.")
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from {SCENARIOS}.")
    mask = assignment["split"].to_numpy() == split
    if scenario == SCENARIO_DEDUP:
        mask &= assignment["kept_in_dedup"].to_numpy()
    return assignment["row_id"].to_numpy()[mask]


# --- Statistics & verification ---------------------------------------------------


def summarize_splits(df: pd.DataFrame, assignment: pd.DataFrame) -> dict[str, Any]:
    """Row / normal / fraud counts and fraud % per split, for both duplicate scenarios."""
    y = df[TARGET_COLUMN].to_numpy()
    out: dict[str, Any] = {}
    for scenario in SCENARIOS:
        per_split: dict[str, dict[str, float]] = {}
        for split in SPLIT_NAMES:
            pos = split_row_positions(assignment, split, scenario)
            n = int(len(pos))
            fraud = int(y[pos].sum())
            per_split[split] = {
                "rows": n,
                "normal": n - fraud,
                "fraud": fraud,
                "fraud_pct": round(100 * fraud / n, 4) if n else 0.0,
            }
        total_rows = sum(s["rows"] for s in per_split.values())
        total_fraud = sum(s["fraud"] for s in per_split.values())
        out[scenario] = {
            "splits": per_split,
            "total": {
                "rows": total_rows,
                "normal": total_rows - total_fraud,
                "fraud": total_fraud,
                "fraud_pct": round(100 * total_fraud / total_rows, 4) if total_rows else 0.0,
            },
        }

    # What scenario B removes, per split and per class.
    removed: dict[str, dict[str, int]] = {}
    drop = ~assignment["kept_in_dedup"].to_numpy()
    for split in SPLIT_NAMES:
        in_split = assignment["split"].to_numpy() == split
        removed_rows = in_split & drop
        n_removed_fraud = int(y[removed_rows].sum())
        removed[split] = {
            "removed_rows": int(removed_rows.sum()),
            "removed_normal": int(removed_rows.sum()) - n_removed_fraud,
            "removed_fraud": n_removed_fraud,
        }
    removed["total"] = {k: sum(removed[s][k] for s in SPLIT_NAMES) for k in removed["train"]}
    out["scenario_B_removed_rows"] = removed

    sizes = np.bincount(assignment["group_id"].to_numpy())
    out["groups"] = {
        "n_groups": int(len(sizes)),
        "n_groups_with_multiple_rows": int((sizes > 1).sum()),
        "rows_in_multi_row_groups": int(sizes[sizes > 1].sum()),
        "largest_group_size": int(sizes.max()),
    }
    return out


def verify_split(
    df: pd.DataFrame,
    assignment: pd.DataFrame,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
    tolerance: float = DEFAULT_STRATIFICATION_TOLERANCE,
) -> dict[str, Any]:
    """Independently verify a split assignment.

    HARD checks (``passed``): every row assigned once, no group in more than one
    split, and - checked a second, independent way via row hashes - no identical
    feature record shared between two splits.

    SOFT check (``stratification_ok``): each split's fraud rate is within
    ``tolerance`` (relative) of the overall fraud rate, in both scenarios. When it
    fails, ``limitations`` explains it - nothing is silently relaxed.
    """
    _validate_fractions(tuple(fractions))
    limitations: list[str] = []
    split_values = assignment["split"].to_numpy()

    all_rows_assigned = bool(
        len(assignment) == len(df)
        and assignment["split"].notna().all()
        and (assignment["row_id"].to_numpy() == np.arange(len(df))).all()
    )

    # Check 1: group ids - each group must live in exactly one split.
    codes = assignment["split"].cat.codes.to_numpy()
    groups = assignment["group_id"].to_numpy()
    n_groups = int(groups.max()) + 1
    g_min = np.full(n_groups, np.iinfo(np.int8).max, dtype=np.int16)
    g_max = np.full(n_groups, -1, dtype=np.int16)
    np.minimum.at(g_min, groups, codes)
    np.maximum.at(g_max, groups, codes)
    groups_crossing = int((g_min != g_max).sum())

    # Check 2: independent - hash every feature record and intersect the splits.
    row_hash = pd.util.hash_pandas_object(df[FEATURE_COLUMNS], index=False).to_numpy()
    hashes = {s: set(row_hash[split_values == s].tolist()) for s in SPLIT_NAMES}
    overlaps = {
        f"{a}_vs_{b}": len(hashes[a] & hashes[b])
        for i, a in enumerate(SPLIT_NAMES)
        for b in SPLIT_NAMES[i + 1 :]
    }
    identical_records_shared = int(sum(overlaps.values()))

    passed = all_rows_assigned and groups_crossing == 0 and identical_records_shared == 0

    # Soft check: stratification and split sizes.
    summary = summarize_splits(df, assignment)
    strat: dict[str, dict[str, float]] = {}
    stratification_ok = True
    for scenario in SCENARIOS:
        total = summary[scenario]["total"]
        overall_rate = total["fraud"] / total["rows"] if total["rows"] else 0.0
        strat[scenario] = {}
        for split, expected_fraction in zip(SPLIT_NAMES, fractions):
            s = summary[scenario]["splits"][split]
            rate = s["fraud"] / s["rows"] if s["rows"] else 0.0
            deviation = abs(rate - overall_rate) / overall_rate if overall_rate else 0.0
            size_fraction = s["rows"] / total["rows"] if total["rows"] else 0.0
            strat[scenario][split] = {
                "fraud_rate_relative_deviation": round(deviation, 4),
                "size_fraction": round(size_fraction, 4),
                "target_size_fraction": expected_fraction,
            }
            if deviation > tolerance:
                stratification_ok = False
                limitations.append(
                    f"Scenario {scenario}, split '{split}': fraud rate deviates "
                    f"{deviation:.1%} from the overall rate (tolerance {tolerance:.0%})."
                )
            if s["fraud"] == 0:
                stratification_ok = False
                limitations.append(f"Scenario {scenario}, split '{split}' contains no fraud cases.")

    return {
        "passed": passed,
        "all_rows_assigned": all_rows_assigned,
        "groups_crossing_splits": groups_crossing,
        "identical_feature_records_shared_between_splits": identical_records_shared,
        "pairwise_overlap_by_row_hash": overlaps,
        "stratification_ok": stratification_ok,
        "stratification_tolerance": tolerance,
        "stratification_detail": strat,
        "limitations": limitations,
    }
