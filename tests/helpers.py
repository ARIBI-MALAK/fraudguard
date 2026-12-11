"""Test helpers: small random frames that follow the ULB schema.

These are TEST FIXTURES only - random numbers, not real data and never presented as such.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import EXPECTED_COLUMNS, FEATURE_COLUMNS


def make_frame(n: int = 3000, n_fraud: int = 150, seed: int = 0, with_duplicates: bool = True) -> pd.DataFrame:
    """Random frame with ``n`` unique rows (``n_fraud`` of them fraud).

    With ``with_duplicates=True`` the following are appended:
      * 40 exact duplicates of random rows (some are fraud rows),
      * one group of 18 identical copies of one row (like the largest real group),
      * one pair of rows with IDENTICAL features but DIFFERENT labels (conflicting labels).
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    df["Time"] = np.sort(rng.uniform(0, 172_800, size=n)).round(0)
    df["Amount"] = rng.uniform(1, 500, size=n).round(2)
    df["Class"] = 0
    fraud_rows = rng.choice(n, size=n_fraud, replace=False)
    df.loc[fraud_rows, "Class"] = 1
    df = df[EXPECTED_COLUMNS]

    if with_duplicates:
        fraud_idx = df.index[df["Class"] == 1].to_numpy()
        normal_idx = df.index[df["Class"] == 0].to_numpy()
        dup_idx = np.concatenate([rng.choice(fraud_idx, 8, replace=False), rng.choice(normal_idx, 32, replace=False)])
        big_group = pd.concat([df.loc[[normal_idx[0]]]] * 18)
        conflict = df.loc[[normal_idx[1]]].copy()
        conflict["Class"] = 1  # same features as normal_idx[1] but labelled fraud
        df = pd.concat([df, df.loc[dup_idx], big_group, conflict], ignore_index=True)
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # shuffle row order
    return df


def make_learnable_frame(n: int = 1500, n_fraud: int = 90, seed: int = 0, with_duplicates: bool = True) -> pd.DataFrame:
    """Like ``make_frame`` but fraud rows are shifted on V1-V3, so a model can actually learn them.

    TEST FIXTURE: synthetic numbers, never presented as real fraud.
    """
    df = make_frame(n=n, n_fraud=n_fraud, seed=seed, with_duplicates=with_duplicates)
    df.loc[df["Class"] == 1, ["V1", "V2", "V3"]] += 3.0
    return df
